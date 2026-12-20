//! Project folder envelope (`project.json` schema 1), safe paths, folders, variants, and atomic I/O.
//!
//! Layout under `<projects>/<folder>/<slug>/`:
//! - `project.json`            (kernel envelope only, `schema: 1`)
//! - `data/<owner>/...`        (kind-owned and plugin-owned project files)
//! - `variants/<vid>/<owner>/` (created only when `kind.uses_variants == true`)
//! - `.polysprite/`            (hidden bookkeeping: undo, trash, versions, tmp, lock)

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::errors::{KernelError, KernelResult, TOO_DEEP};

pub const PROJECT_FILE: &str = "project.json";
pub const PROJECT_SCHEMA: u32 = 1;
pub const HIDDEN_DIR: &str = ".polysprite";
pub(crate) const INITIAL_DOC_HASH: &str = "initial-doc.sha256";
pub const DELETED_DIR: &str = ".deleted";
pub const FROM_SUFFIX: &str = ".from";
pub const LOCK_FILE: &str = "lock.json";
pub const MAX_DEPTH: usize = 12;
pub const MAX_PATH: usize = 260;
pub const PATH_ROOM: usize = 120;
pub const MAX_NAME_LEN: usize = 80;
pub const RETRY_MS: &[u64] = &[50, 100, 200, 300, 500, 500, 750, 1000];

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// -------------------------------------------------------------------------------------------------
// Atomic I/O, timestamps, link detection, and platform helpers

/// Current UTC time as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn utc_now_iso() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (y, m, d, hh, mm, ss) = unix_secs_to_ymd_hms(dur.as_secs());
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

pub fn project_modified_at(dir: &Path) -> Option<SystemTime> {
    fs::metadata(dir.join(PROJECT_FILE)).ok()?.modified().ok()
}

pub(crate) fn project_modified_iso(dir: &Path) -> Option<String> {
    let dur = project_modified_at(dir)?.duration_since(UNIX_EPOCH).ok()?;
    let (y, m, d, hh, mm, ss) = unix_secs_to_ymd_hms(dur.as_secs());
    let ns = dur.subsec_nanos();
    Some(format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{ns:09}Z"))
}

/// Current UTC timestamp token (`YYYYMMDD-HHMMSS-mmm`).
pub fn utc_now_id() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (y, m, d, hh, mm, ss) = unix_secs_to_ymd_hms(dur.as_secs());
    let ms = dur.subsec_millis();
    format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}-{ms:03}")
}

/// UTC ISO 8601 with milliseconds for a Unix time in milliseconds.
pub fn iso_from_unix_ms(ms: u64) -> String {
    let (y, m, d, hh, mm, ss) = unix_secs_to_ymd_hms(ms / 1000);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{:03}Z", ms % 1000)
}

/// Howard Hinnant civil-from-days conversion (UTC).
fn unix_secs_to_ymd_hms(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = (rem / 3600) as u32;
    let mm = ((rem % 3600) / 60) as u32;
    let ss = (rem % 60) as u32;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m, d, hh, mm, ss)
}

/// True when `path` is a symlink or (on Windows) a junction / reparse point.
pub fn is_link(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Mark a dot-prefixed directory hidden on Windows Explorer.
pub fn hide_dir_on_windows(path: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{SetFileAttributesW, FILE_ATTRIBUTE_HIDDEN};
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        unsafe {
            SetFileAttributesW(wide.as_ptr(), FILE_ATTRIBUTE_HIDDEN);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

/// True when this process is not constrained by the legacy 260-code-unit Windows path limit.
pub fn long_paths_enabled() -> bool {
    #[cfg(not(windows))]
    {
        true
    }
    #[cfg(windows)]
    {
        false
    }
}

pub fn default_max_folder_path() -> usize {
    if long_paths_enabled() {
        32_000
    } else {
        MAX_PATH - PATH_ROOM
    }
}

pub fn unique_tmp_path(path: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("tmp");
    let tmp_name = format!(".{name}.{pid}.{seq}.tmp");
    match path.parent() {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    }
}

/// Rename with Windows AV/handle-busy retry backoff.
pub fn retry_rename(src: &Path, dst: &Path) -> KernelResult<()> {
    let mut last_err = None;
    for (idx, &delay) in RETRY_MS.iter().enumerate() {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(KernelError::from_io(&e, Some(dst), None));
            }
            Err(e) => {
                last_err = Some(e);
                if idx + 1 < RETRY_MS.len() {
                    thread::sleep(Duration::from_millis(delay));
                }
            }
        }
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(e) => {
            let err = last_err.unwrap_or(e);
            if crate::errors::is_path_too_long(&err, Some(dst)) {
                return Err(KernelError::path_too_long(TOO_DEEP));
            }
            Err(KernelError::busy(format!(
                "Couldn't move {}: a file in it is in use ({err}). Close it and try again.",
                src.file_name().and_then(|s| s.to_str()).unwrap_or("item")
            )))
        }
    }
}

/// Crash-safe atomic byte write: unique sibling tmp file -> write -> flush -> sync_all -> rename.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> KernelResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| KernelError::from_io(&e, Some(parent), None))?;
        }
    }
    let tmp = unique_tmp_path(path);
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(KernelError::from_io(&e, Some(path), None));
    }
    if let Err(e) = retry_rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Crash-safe atomic pretty UTF-8 JSON write.
pub fn atomic_write_json(path: &Path, val: &Value) -> KernelResult<()> {
    let bytes = serde_json::to_vec_pretty(val)
        .map_err(|e| KernelError::internal(format!("Failed to encode JSON: {e}")))?;
    atomic_write_bytes(path, &bytes)
}

// -------------------------------------------------------------------------------------------------
// Name & path validation

/// True when `segment` is a reserved Windows device name (with or without an extension).
pub fn is_reserved_windows_name(segment: &str) -> bool {
    let stem = segment.split('.').next().unwrap_or("");
    let upper = stem.to_ascii_uppercase();
    matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.as_bytes()[3].is_ascii_digit())
}

/// Clean and validate a single project or folder name (keeps case and spaces, safe on Windows).
pub fn clean_name(raw: &str) -> KernelResult<String> {
    if raw.chars().any(|c| (c as u32) < 0x20) {
        return Err(KernelError::bad_request(
            "Use a name without / \\ : * ? \" < > | that doesn't start with a dot.",
        )
        .with_field("name"));
    }
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_end_matches(['.', ' ']);
    let bad_sym = |c: char| matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*');
    if trimmed.is_empty()
        || trimmed.starts_with('.')
        || trimmed.chars().any(bad_sym)
        || is_reserved_windows_name(trimmed)
    {
        return Err(KernelError::bad_request(
            "Use a name without / \\ : * ? \" < > | that doesn't start with a dot.",
        )
        .with_field("name"));
    }
    if trimmed.chars().count() > MAX_NAME_LEN {
        return Err(
            KernelError::bad_request("Use a name of at most 80 symbols.").with_field("name"),
        );
    }
    Ok(trimmed.to_string())
}

/// Clean and validate a `/` relative project or folder path inside `<projects>/`.
pub fn clean_path(raw: &str, field: &str) -> KernelResult<String> {
    if raw.is_empty() {
        return Err(KernelError::bad_request(
            "Give a place in the projects folder, with / between names: Folder/Project.",
        )
        .with_field(field));
    }
    let parts: Vec<&str> = raw.split('/').collect();
    if parts.len() > MAX_DEPTH || parts.iter().any(|p| p.is_empty()) {
        return Err(KernelError::bad_request(
            "Give a place in the projects folder, with / between names: Folder/Project.",
        )
        .with_field(field));
    }
    let mut cleaned = Vec::with_capacity(parts.len());
    for part in parts {
        let c = clean_name(part).map_err(|e| KernelError::bad_request(e.message).with_field(field))?;
        cleaned.push(c);
    }
    Ok(cleaned.join("/"))
}

/// Validate a variant id (`^[a-z0-9][a-z0-9_-]{0,63}$`).
pub fn clean_variant_id(raw: &str) -> KernelResult<String> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    let valid = !bytes.is_empty()
        && bytes.len() <= 64
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        && !is_reserved_windows_name(s);
    if !valid {
        return Err(KernelError::bad_request(format!(
            "Invalid variant id '{raw}': use lowercase letters, digits, '-' or '_'."
        ))
        .with_field("variant"));
    }
    Ok(s.to_string())
}

/// Convert an owner tag (such as `"plugin:my-tool"` or `"core"`) into a safe folder segment.
pub fn clean_owner_segment(raw: &str) -> KernelResult<String> {
    let stripped = raw.strip_prefix("plugin:").unwrap_or(raw).trim();
    let bytes = stripped.as_bytes();
    let valid = !bytes.is_empty()
        && bytes.len() <= 64
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        && !is_reserved_windows_name(stripped);
    if !valid {
        return Err(KernelError::bad_request(format!(
            "Invalid storage owner '{raw}'."
        ))
        .with_field("owner"));
    }
    Ok(stripped.to_string())
}

/// Validate a workspace-relative POSIX file path (no leading `/`, no `..`, no `:`, no `\`, no dotfiles).
pub fn safe_rel_posix(raw: &str) -> KernelResult<Vec<String>> {
    checked_rel_posix(raw, false)
}

fn checked_rel_posix(raw: &str, allow_hidden: bool) -> KernelResult<Vec<String>> {
    if raw.is_empty()
        || raw.starts_with('/')
        || raw.ends_with('/')
        || raw.contains('\\')
        || raw.contains(':')
        || raw.contains('\0')
    {
        return Err(KernelError::bad_request(format!(
            "Path '{raw}' must be a relative POSIX path inside the project."
        )));
    }
    let mut parts = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || (!allow_hidden && seg.starts_with('.'))
            || seg.ends_with(['.', ' '])
            || seg.chars().any(|c| (c as u32) < 0x20 || matches!(c, '<' | '>' | '"' | '|' | '?' | '*'))
            || is_reserved_windows_name(seg)
        {
            return Err(KernelError::bad_request(format!(
                "Path '{raw}' contains an unsafe segment '{seg}'."
            )));
        }
        parts.push(seg.to_string());
    }
    Ok(parts)
}

pub fn parent_rel(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some((parent, _)) => parent,
        None => "",
    }
}

pub fn name_of_rel(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some((_, leaf)) => leaf,
        None => path,
    }
}

// -------------------------------------------------------------------------------------------------
// Project envelope (`project.json`, schema: 1)

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectDoc {
    pub schema: u32,
    pub kind: String,
    pub title: String,
    pub untitled: bool,
    pub created: String,
    pub updated: String,
    #[serde(default)]
    pub active_variant: Option<String>,
    #[serde(default)]
    pub data: Map<String, Value>,
    #[serde(default)]
    pub ext: Map<String, Value>,
}

impl ProjectDoc {
    pub fn new(kind: impl Into<String>, title: impl Into<String>, untitled: bool, uses_variants: bool) -> Self {
        let now = utc_now_iso();
        Self {
            schema: PROJECT_SCHEMA,
            kind: kind.into(),
            title: title.into(),
            untitled,
            created: now.clone(),
            updated: now,
            active_variant: if uses_variants {
                Some("default".to_string())
            } else {
                None
            },
            data: Map::new(),
            ext: Map::new(),
        }
    }
}

/// Read `project.json` from `project_dir`, preserving unknown `kind` values verbatim.
pub fn read_doc(project_dir: &Path) -> KernelResult<ProjectDoc> {
    let path = project_dir.join(PROJECT_FILE);
    if is_link(&path) {
        return Err(KernelError::bad_request("project.json cannot be a link."));
    }
    let raw = fs::read_to_string(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            KernelError::not_found("Project metadata (project.json) is missing.")
        } else {
            KernelError::from_io(&e, Some(&path), None)
        }
    })?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| {
        KernelError::bad_request(format!("Project metadata (project.json) is missing or damaged: {e}"))
    })?;
    let Some(obj) = val.as_object() else {
        return Err(KernelError::bad_request(
            "Project metadata (project.json) is missing or damaged: expected a JSON object.",
        ));
    };
    let schema = obj
        .get("schema")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| KernelError::bad_request("project.json is missing integer 'schema'."))?;
    if schema != PROJECT_SCHEMA as u64 {
        return Err(KernelError::bad_request(format!(
            "Unsupported project.json schema {schema}; expected {PROJECT_SCHEMA}."
        )));
    }
    let kind = obj
        .get("kind")
        .and_then(|v| v.as_str())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| KernelError::bad_request("project.json is missing a non-empty 'kind'."))?
        .to_string();
    let title = obj
        .get("title")
        .and_then(|v| v.as_str())
        .ok_or_else(|| KernelError::bad_request("project.json is missing string 'title'."))?
        .to_string();
    let untitled = obj
        .get("untitled")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let created = obj
        .get("created")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let updated = obj
        .get("updated")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let active_variant = match obj.get("active_variant") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(KernelError::bad_request(
                "project.json 'active_variant' must be a string or null.",
            ));
        }
    };
    let data = match obj.get("data") {
        None => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err(KernelError::bad_request("project.json 'data' must be an object.")),
    };
    let ext = match obj.get("ext") {
        None => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err(KernelError::bad_request("project.json 'ext' must be an object.")),
    };
    Ok(ProjectDoc {
        schema: PROJECT_SCHEMA,
        kind,
        title,
        untitled,
        created,
        updated,
        active_variant,
        data,
        ext,
    })
}

/// Write `project.json` atomically, refreshing `doc.updated`.
pub fn write_doc(project_dir: &Path, doc: &mut ProjectDoc) -> KernelResult<()> {
    doc.schema = PROJECT_SCHEMA;
    doc.updated = utc_now_iso();
    let val = serde_json::to_value(&*doc)
        .map_err(|e| KernelError::internal(format!("Failed to serialize project.json: {e}")))?;
    atomic_write_json(&project_dir.join(PROJECT_FILE), &val)
}

/// Ensure `<project>/variants/<vid>/` exists when `uses_variants` is true.
pub fn ensure_variant(
    project_dir: &Path,
    doc: &mut ProjectDoc,
    vid: &str,
    uses_variants: bool,
) -> KernelResult<PathBuf> {
    if !uses_variants {
        return Err(KernelError::bad_request(
            "This project kind does not use variants.",
        ));
    }
    let clean_vid = clean_variant_id(vid)?;
    let variants_root = project_dir.join("variants");
    if is_link(&variants_root) {
        return Err(KernelError::bad_request("variants folder cannot be a link."));
    }
    let vdir = variants_root.join(&clean_vid);
    if is_link(&vdir) {
        return Err(KernelError::bad_request("Variant folder cannot be a link."));
    }
    fs::create_dir_all(&vdir).map_err(|e| KernelError::from_io(&e, Some(&vdir), None))?;
    if doc.active_variant.is_none() {
        doc.active_variant = Some(clean_vid);
    }
    Ok(vdir)
}

/// Delete variant `vid` (its folder) and pick another active variant when it was active. Run it
/// inside an Undo transaction: the transaction's snapshot is what makes the delete undoable.
pub fn delete_variant(project_dir: &Path, doc: &mut ProjectDoc, vid: &str) -> KernelResult<Vec<String>> {
    let vdir = project_dir.join("variants").join(vid);
    if is_link(&vdir) || !vdir.is_dir() {
        return Err(KernelError::not_found(format!("Variant '{vid}' not found.")).with_field("id"));
    }
    fs::remove_dir_all(&vdir).map_err(|e| KernelError::from_io(&e, Some(&vdir), None))?;
    let remaining = list_variants(project_dir);
    if doc.active_variant.as_deref() == Some(vid) {
        doc.active_variant = remaining.first().cloned();
    }
    write_doc(project_dir, doc)?;
    Ok(remaining)
}

/// Rename variant `old_id` to `new_id`, following it with the active variant.
pub fn rename_variant(project_dir: &Path, doc: &mut ProjectDoc, old_id: &str, new_id: &str) -> KernelResult<()> {
    let src = project_dir.join("variants").join(old_id);
    let dst = project_dir.join("variants").join(new_id);
    if is_link(&src) || !src.is_dir() {
        return Err(KernelError::not_found(format!("Variant '{old_id}' not found.")).with_field("old_id"));
    }
    if dst.exists() || is_link(&dst) {
        return Err(KernelError::bad_request(format!("Variant '{new_id}' already exists.")).with_field("new_id"));
    }
    retry_rename(&src, &dst)?;
    if doc.active_variant.as_deref() == Some(old_id) {
        doc.active_variant = Some(new_id.to_string());
    }
    write_doc(project_dir, doc)
}

/// Sorted list of valid variant directories under `<project>/variants/`.
pub fn list_variants(project_dir: &Path) -> Vec<String> {
    let variants_root = project_dir.join("variants");
    if !variants_root.is_dir() || is_link(&variants_root) {
        return Vec::new();
    }
    let mut out = BTreeSet::new();
    if let Ok(entries) = fs::read_dir(&variants_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if is_link(&p) || !p.is_dir() {
                continue;
            }
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if !name.starts_with('.') && clean_variant_id(name).is_ok() {
                    out.insert(name.to_string());
                }
            }
        }
    }
    out.into_iter().collect()
}

// -------------------------------------------------------------------------------------------------
// Project lockfile (`.polysprite/lock.json`)

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LockRecord {
    pid: u32,
    started: Option<u64>,
}

fn process_started(pid: u32) -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        const STILL_ACTIVE: u32 = 259;
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            let mut code: u32 = 0;
            let mut creation = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let mut exit = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let mut kernel = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let mut user = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let ok = GetExitCodeProcess(h, &mut code) != 0
                && code == STILL_ACTIVE
                && GetProcessTimes(h, &mut creation, &mut exit, &mut kernel, &mut user) != 0;
            CloseHandle(h);
            if !ok {
                return None;
            }
            Some(((creation.dwHighDateTime as u64) << 32) | (creation.dwLowDateTime as u64))
        }
    }
    #[cfg(target_os = "linux")]
    {
        let txt = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let after = txt.rsplit_once(')')?.1;
        after.split_whitespace().nth(19)?.parse::<u64>().ok()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = pid;
        None
    }
}

fn my_lock() -> LockRecord {
    let pid = std::process::id();
    LockRecord {
        pid,
        started: process_started(pid),
    }
}

fn read_lock(project_dir: &Path) -> Option<LockRecord> {
    let p = project_dir.join(HIDDEN_DIR).join(LOCK_FILE);
    let txt = fs::read_to_string(&p).ok()?;
    serde_json::from_str::<LockRecord>(&txt).ok()
}

fn lock_alive(lock: &LockRecord) -> bool {
    match lock.started {
        Some(expected) => process_started(lock.pid) == Some(expected),
        None => false,
    }
}

/// Refuse (`409 in_use`) if another live window holds this project open.
pub fn check_free(project_dir: &Path) -> KernelResult<()> {
    let Some(lock) = read_lock(project_dir) else {
        return Ok(());
    };
    if lock == my_lock() {
        return Ok(());
    }
    if lock_alive(&lock) {
        let name = project_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("This project");
        return Err(KernelError::in_use(format!(
            "{name} is open in another Polysprite window. Close it there first."
        ))
        .with_field("name"));
    }
    Ok(())
}

pub fn claim_lock(project_dir: &Path) -> KernelResult<()> {
    check_free(project_dir)?;
    let hidden = project_dir.join(HIDDEN_DIR);
    fs::create_dir_all(&hidden).map_err(|e| KernelError::from_io(&e, Some(&hidden), None))?;
    hide_dir_on_windows(&hidden);
    let val = serde_json::to_value(my_lock()).unwrap();
    atomic_write_json(&hidden.join(LOCK_FILE), &val)
}

/// Tests: mark `project_dir` as open in the live process `pid` (another window).
#[cfg(test)]
pub(crate) fn write_lock_for(project_dir: &Path, pid: u32) {
    let rec = LockRecord {
        pid,
        started: process_started(pid),
    };
    let hidden = project_dir.join(HIDDEN_DIR);
    fs::create_dir_all(&hidden).unwrap();
    atomic_write_json(&hidden.join(LOCK_FILE), &serde_json::to_value(rec).unwrap()).unwrap();
}

pub fn release_lock(project_dir: &Path) {
    if read_lock(project_dir).as_ref() == Some(&my_lock()) {
        let _ = fs::remove_file(project_dir.join(HIDDEN_DIR).join(LOCK_FILE));
    }
}

fn has_only_initial_files(project_dir: &Path) -> std::io::Result<bool> {
    let envelope = project_dir.join(PROJECT_FILE);
    let bookkeeping = project_dir.join(HIDDEN_DIR);
    let marker = bookkeeping.join(INITIAL_DOC_HASH);
    let lock = bookkeeping.join(LOCK_FILE);
    let mut dirs = vec![project_dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if is_link(&path) {
                return Ok(false);
            }
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(path);
            } else if !kind.is_file() || (path != envelope && path != marker && path != lock) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn is_initial_reservation(dir: &Path, doc: &ProjectDoc) -> bool {
    if !doc.untitled {
        return false;
    }
    let hidden = dir.join(HIDDEN_DIR);
    let marker = hidden.join(INITIAL_DOC_HASH);
    let lock = hidden.join(LOCK_FILE);
    if is_link(&hidden) || is_link(&marker) || is_link(&lock) {
        return false;
    }
    let initial = if marker.is_file() {
        crate::undo::project_is_initial(dir)
    } else {
        read_lock(dir).is_some() && doc.created == doc.updated && doc.active_variant.is_none()
            && doc.ext.is_empty() && doc.data.iter().all(|(key, value)| key == "variants"
                && value.as_object().is_some_and(Map::is_empty))
    };
    initial && has_only_initial_files(dir).unwrap_or(false)
}

// -------------------------------------------------------------------------------------------------
// ProjectStore: create / open / save / rename / move / duplicate / delete / folders

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Project,
    Folder,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalkEntry {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub kind: EntryKind,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenedProject {
    pub rel_path: String,
    pub dir: PathBuf,
    pub doc: ProjectDoc,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenameOutcome {
    pub old_path: String,
    pub new_path: String,
    pub name: String,
    pub taken: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveOutcome {
    pub old_path: String,
    pub new_path: String,
    pub name: String,
    pub taken: bool,
    pub moved: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateOutcome {
    pub name: String,
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteOutcome {
    pub path: String,
    pub token: String,
    pub projects_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndeleteOutcome {
    pub name: String,
    pub path: String,
    pub kind: EntryKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderOutcome {
    pub name: String,
    pub path: String,
    pub taken: bool,
}

#[derive(Clone, Debug)]
pub struct ProjectStore {
    root: Arc<RwLock<PathBuf>>,
    pub max_folder_path: usize,
}

impl ProjectStore {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root: Arc::new(RwLock::new(root)),
            max_folder_path: default_max_folder_path(),
        }
    }

    pub fn with_max_folder_path(mut self, max_len: usize) -> Self {
        self.max_folder_path = max_len;
        self
    }

    pub fn root_path(&self) -> PathBuf {
        self.root.read().unwrap().clone()
    }

    /// Call while changing the open project under the project switch guard.
    pub fn set_root_path(&self, root: PathBuf) {
        *self.root.write().unwrap() = root;
    }

    fn canonical_root(&self) -> KernelResult<PathBuf> {
        let root = self.root_path();
        if !root.exists() {
            fs::create_dir_all(&root).map_err(|e| KernelError::from_io(&e, Some(&root), None))?;
        }
        if is_link(&root) {
            return Err(KernelError::bad_request("The projects folder is a link."));
        }
        fs::canonicalize(&root).map_err(|e| KernelError::from_io(&e, Some(&root), None))
    }

    /// Resolve a relative POSIX path inside `<projects>/`, refusing `..`, links, and escapes.
    pub fn resolve(&self, rel_path: &str, field: &str) -> KernelResult<PathBuf> {
        let rel = clean_path(rel_path, field)?;
        let base = self.canonical_root()?;
        let mut p = base.clone();
        for part in rel.split('/') {
            p.push(part);
            if is_link(&p) {
                return Err(KernelError::bad_request(format!(
                    "{part} is a linked folder. Copy its files into the projects folder first."
                ))
                .with_field(field));
            }
        }
        if let Ok(resolved) = fs::canonicalize(&p) {
            if !resolved.starts_with(&base) {
                return Err(
                    KernelError::bad_request("That's outside the projects folder.")
                        .with_field(field),
                );
            }
        }
        Ok(p)
    }

    /// Relative POSIX path of `abs_path` under `<projects>/`.
    pub fn path_of(&self, abs_path: &Path) -> String {
        if let Ok(rel) = abs_path.strip_prefix(&self.root_path()) {
            return to_posix(rel);
        }
        if let Ok(base) = fs::canonicalize(&self.root_path()) {
            if let Ok(rel) = abs_path.strip_prefix(&base) {
                return to_posix(rel);
            }
            if let Ok(resolved) = fs::canonicalize(abs_path) {
                if let Ok(rel) = resolved.strip_prefix(&base) {
                    return to_posix(rel);
                }
            }
        }
        abs_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    }

    /// Check path depth and length for nested projects (top-level projects are always allowed).
    pub fn check_length(&self, abs_path: &Path, field: &str) -> KernelResult<()> {
        let rel = self.path_of(abs_path);
        if rel.contains('/') {
            let depth = rel.split('/').count();
            let path_len = display_path_len(abs_path);
            if path_len > self.max_folder_path || depth > MAX_DEPTH {
                return Err(KernelError::path_too_long(TOO_DEEP).with_field(field));
            }
        }
        Ok(())
    }

    /// Resolve an existing project folder (`<projects>/<rel_path>/project.json`).
    pub fn project_folder(&self, rel_path: &str) -> KernelResult<PathBuf> {
        let cleaned = clean_path(rel_path, "project")?;
        let p = self.resolve(&cleaned, "project")?;
        if !p.join(PROJECT_FILE).is_file() {
            return Err(KernelError::not_found(format!(
                "There's no project called '{cleaned}'."
            ))
            .with_field("project"));
        }
        Ok(p)
    }

    /// Resolve a folder place (`""` = root projects dir; rejects projects and paths inside projects).
    pub fn user_folder_place(&self, rel_folder: &str, field: &str) -> KernelResult<PathBuf> {
        if rel_folder.is_empty() {
            return self.canonical_root();
        }
        let cleaned = clean_path(rel_folder, field)?;
        let p = self.resolve(&cleaned, field)?;
        let base = self.canonical_root()?;
        let mut cursor = p.as_path();
        while cursor != base {
            let saved = cursor.join(PROJECT_FILE).is_file();
            let hidden = cursor.join(HIDDEN_DIR);
            let reserved = !is_link(&hidden) && !is_link(&hidden.join(LOCK_FILE))
                && read_lock(cursor).is_some_and(|lock| lock_alive(&lock))
                && (!saved || read_doc(cursor).is_ok_and(|doc| doc.untitled));
            if saved || reserved {
                let name = cursor
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("that");
                let kind = if reserved { "new project" } else { "project" };
                return Err(
                    KernelError::bad_request(format!("{name} is a {kind}, not a folder."))
                        .with_field(field),
                );
            }
            let Some(parent) = cursor.parent() else {
                break;
            };
            cursor = parent;
        }
        if !p.is_dir() {
            return Err(
                KernelError::not_found(format!("There's no folder called '{cleaned}'."))
                    .with_field(field),
            );
        }
        Ok(p)
    }

    /// Resolve one of the user's folders (never the projects root itself).
    pub fn user_folder(&self, rel_folder: &str) -> KernelResult<PathBuf> {
        Self::check_folder_source(rel_folder)?;
        self.user_folder_place(rel_folder, "folder")
    }

    pub(crate) fn check_folder_source(path: &str) -> KernelResult<()> {
        if path.is_empty() {
            return Err(KernelError::bad_request(
                "Pick one of your folders, not the projects folder itself.",
            ).with_field("folder"));
        }
        Ok(())
    }

    /// Pick `base_name` or `base_name 2`, `3`, ... free inside `where_folder`.
    /// Passing `own` lets a project or folder keep or re-case its own name.
    pub fn unique_name(
        &self,
        base_name: &str,
        own: Option<&Path>,
        where_folder: &str,
    ) -> KernelResult<String> {
        let base_dir = self.user_folder_place(where_folder, "folder")?;
        let own_lower = own
            .and_then(|o| o.file_name())
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase());
        let mut n: usize = 1;
        loop {
            let candidate = if n == 1 {
                base_name.to_string()
            } else {
                format!("{base_name} {n}")
            };
            if own_lower.as_deref() == Some(candidate.to_lowercase().as_str()) {
                return Ok(candidate);
            }
            let p = base_dir.join(&candidate);
            if !p.exists() && !is_link(&p) {
                return Ok(candidate);
            }
            n += 1;
        }
    }

    /// Walk all projects and user folders (case-folded A-Z, skipping dotfiles and links, bounded depth).
    pub fn walk(&self) -> Vec<WalkEntry> {
        let mut out = Vec::new();
        let Ok(base) = self.canonical_root() else {
            return out;
        };
        walk_dir(&base, "", 1, &mut out);
        out
    }

    /// List projects and folders visible to users and plugins.
    pub fn walk_visible(&self) -> Vec<WalkEntry> {
        self.walk().into_iter().filter(|entry| {
            if entry.kind == EntryKind::Folder {
                return true;
            }
            let hidden = entry.abs_path.join(HIDDEN_DIR);
            if is_link(&hidden) || !(hidden.join(INITIAL_DOC_HASH).is_file() || hidden.join(LOCK_FILE).is_file()) {
                return true;
            }
            !read_doc(&entry.abs_path).is_ok_and(|doc| is_initial_reservation(&entry.abs_path, &doc))
        }).collect()
    }

    /// Return all projects strictly inside `dir` (skipping dotfiles and links).
    pub fn projects_inside(&self, dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        collect_projects_inside(dir, 1, &mut out);
        out
    }

    /// Create a new project folder with `project.json` (`schema: 1`) and `data/` (plus `variants/default/` when `uses_variants`).
    pub fn create(
        &self,
        kind: &str,
        uses_variants: bool,
        title: Option<&str>,
        folder: &str,
    ) -> KernelResult<OpenedProject> {
        self.create_with_data(kind, uses_variants, title, folder, Map::new())
    }

    pub(crate) fn create_with_data(
        &self,
        kind: &str,
        uses_variants: bool,
        title: Option<&str>,
        folder: &str,
        data: Map<String, Value>,
    ) -> KernelResult<OpenedProject> {
        let kind_trimmed = kind.trim();
        if kind_trimmed.is_empty() {
            return Err(KernelError::bad_request("Project kind cannot be empty.").with_field("kind"));
        }
        let parent_dir = self.user_folder_place(folder, "folder")?;
        let (desired_title, untitled) = match title.map(|s| s.trim()).filter(|s| !s.is_empty()) {
            Some(t) => (clean_name(t)?, false),
            None => (clean_name(&format!("Untitled {kind_trimmed}"))?, true),
        };
        let slug = self.unique_name(&desired_title, None, folder)?;
        let dest = parent_dir.join(&slug);
        self.check_length(&dest, "folder")?;

        let title = if untitled { slug.clone() } else { desired_title };
        let mut doc = ProjectDoc::new(kind_trimmed, title, untitled, uses_variants);
        doc.data = data;
        fs::create_dir_all(dest.join("data"))
            .map_err(|e| KernelError::from_io(&e, Some(&dest), None))?;
        if uses_variants {
            let vdir = dest.join("variants").join("default");
            fs::create_dir_all(&vdir).map_err(|e| KernelError::from_io(&e, Some(&vdir), None))?;
        }
        let initialize = (|| {
            write_doc(&dest, &mut doc)?;
            if untitled {
                let initial = dest.join(PROJECT_FILE);
                let hash = crate::models::sha256_file(&initial)?;
                let hidden = dest.join(HIDDEN_DIR);
                fs::create_dir_all(&hidden)
                    .map_err(|error| KernelError::from_io(&error, Some(&hidden), None))?;
                hide_dir_on_windows(&hidden);
                atomic_write_bytes(&hidden.join(INITIAL_DOC_HASH), hash.as_bytes())?;
            }
            Ok(())
        })();
        if let Err(e) = initialize {
            let _ = fs::remove_dir_all(&dest);
            return Err(e);
        }
        let rel_path = self.path_of(&dest);
        Ok(OpenedProject {
            rel_path,
            dir: dest,
            doc,
        })
    }

    /// Open an existing project by its relative path, preserving unknown `kind` verbatim.
    pub fn open(&self, rel_path: &str) -> KernelResult<OpenedProject> {
        let dir = self.project_folder(rel_path)?;
        self.check_length(&dir, "project")?;
        check_free(&dir)?;
        let doc = read_doc(&dir)?;
        let actual_rel = self.path_of(&dir);
        Ok(OpenedProject {
            rel_path: actual_rel,
            dir,
            doc,
        })
    }

    /// Save updated metadata back to `project.json`.
    pub fn save(&self, project_dir: &Path, doc: &mut ProjectDoc) -> KernelResult<()> {
        write_doc(project_dir, doc)
    }

    /// Universal `project.title` update + folder rename across every `ProjectKind`.
    pub fn set_title(&self, rel_path: &str, new_title: &str) -> KernelResult<RenameOutcome> {
        self.rename(rel_path, new_title)
    }

    /// Rename a project folder and update `project.json`'s `title` and `untitled = false`.
    pub fn rename(&self, rel_path: &str, new_name: &str) -> KernelResult<RenameOutcome> {
        self.rename_title(rel_path, new_name, true)
    }

    pub(crate) fn follow_title(&self, rel_path: &str, new_name: &str) -> KernelResult<RenameOutcome> {
        self.rename_title(rel_path, new_name, false)
    }

    fn rename_title(&self, rel_path: &str, new_name: &str, by_user: bool) -> KernelResult<RenameOutcome> {
        let cleaned_name = clean_name(new_name)?;
        let src = self.project_folder(rel_path)?;
        check_free(&src)?;
        let old_rel = self.path_of(&src);
        let parent = parent_rel(&old_rel).to_string();
        let unique = self.unique_name(&cleaned_name, Some(&src), &parent)?;
        let taken = unique != cleaned_name;
        let dst = src.parent().unwrap_or(&self.root_path()).join(&unique);
        self.check_length(&dst, "name")?;

        let mut original = read_doc(&src)?;
        let mut doc = original.clone();
        doc.title = unique.clone();
        if by_user {
            doc.untitled = false;
        }

        write_doc(&src, &mut doc)?;
        if src != dst {
            if let Err(error) = rename_case_safe(&src, &dst) {
                write_doc(&src, &mut original)?;
                return Err(error);
            }
        }
        let new_rel = self.path_of(&dst);
        Ok(RenameOutcome {
            old_path: old_rel,
            new_path: new_rel,
            name: unique,
            taken,
        })
    }

    /// Move a project into `dest_folder` (`""` = top level of `<projects>/`).
    pub fn move_project(&self, rel_path: &str, dest_folder: &str) -> KernelResult<MoveOutcome> {
        let src = self.project_folder(rel_path)?;
        check_free(&src)?;
        let dst_parent = self.user_folder_place(dest_folder, "to")?;
        let old_rel = self.path_of(&src);
        let current_parent = parent_rel(&old_rel);
        let target_parent_rel = if dest_folder.is_empty() {
            String::new()
        } else {
            self.path_of(&dst_parent)
        };
        let src_name = src
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Project")
            .to_string();
        if current_parent.eq_ignore_ascii_case(&target_parent_rel) {
            return Ok(MoveOutcome {
                old_path: old_rel.clone(),
                new_path: old_rel,
                name: src_name,
                taken: false,
                moved: false,
            });
        }
        let unique = self.unique_name(&src_name, None, &target_parent_rel)?;
        let taken = unique != src_name;
        let dst = dst_parent.join(&unique);
        self.check_length(&dst, "to")?;
        retry_rename(&src, &dst)?;
        let new_rel = self.path_of(&dst);
        Ok(MoveOutcome {
            old_path: old_rel,
            new_path: new_rel,
            name: unique,
            taken,
            moved: true,
        })
    }

    /// Duplicate a project next to itself (skipping `.polysprite/` and all dotfiles; refusing links).
    pub fn duplicate(&self, rel_path: &str) -> KernelResult<DuplicateOutcome> {
        let src = self.project_folder(rel_path)?;
        let old_rel = self.path_of(&src);
        let parent = parent_rel(&old_rel).to_string();
        let src_name = src.file_name().and_then(|s| s.to_str()).unwrap_or("Project");
        let truncated: String = src_name.chars().take(75).collect();
        let copy_base = clean_name(&format!("{truncated} copy"))?;
        let unique = self.unique_name(&copy_base, None, &parent)?;
        let dst = src.parent().unwrap_or(&self.root_path()).join(&unique);
        self.check_length(&dst, "name")?;

        if let Err(e) = copy_project_tree(&src, &dst) {
            let _ = fs::remove_dir_all(&dst);
            return Err(e);
        }
        let mut doc = read_doc(&dst)?;
        let now = utc_now_iso();
        doc.title = unique.clone();
        doc.untitled = false;
        doc.created = now.clone();
        doc.updated = now;
        write_doc(&dst, &mut doc)?;

        Ok(DuplicateOutcome {
            name: unique,
            path: self.path_of(&dst),
        })
    }

    /// Export a project under the first available name in the exports directory.
    pub fn export_zip(&self, rel_path: &str, exports_dir: &Path) -> KernelResult<PathBuf> {
        let folder = self.project_folder(rel_path)?;
        let name = folder.file_name().and_then(|v| v.to_str()).unwrap_or("Project");
        write_project_archive(&folder, name, exports_dir, |temp| {
            let mut index = 1;
            loop {
                let leaf = if index == 1 { format!("{name}.zip") } else { format!("{name} {index}.zip") };
                let dest = exports_dir.join(leaf);
                match fs::hard_link(temp, &dest) {
                    Ok(()) => return Ok(dest),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => index += 1,
                    Err(e) => return Err(archive_io(e)),
                }
            }
        })
    }

    /// Export to a path selected by the host's native Save As dialog.
    pub fn export_zip_to(&self, rel_path: &str, dest: &Path) -> KernelResult<PathBuf> {
        let folder = self.project_folder(rel_path)?;
        let name = folder.file_name().and_then(|v| v.to_str()).unwrap_or("Project");
        let parent = dest.parent().ok_or_else(|| KernelError::bad_request("Choose where to save the project."))?;
        write_project_archive(&folder, name, parent, |temp| {
            retry_rename(temp, dest)?;
            Ok(dest.to_owned())
        })
    }

    pub fn import_zip(&self, input: impl Read + Seek, fallback: &str, where_: &str) -> KernelResult<String> {
        let parent = self.user_folder_place(where_, "folder")?;
        let mut archive = zip::ZipArchive::new(input).map_err(|_| bad_project_zip("it isn't a .zip file."))?;
        if archive.len() > PROJECT_ARCHIVE_FILES {
            return Err(bad_project_zip(format!("it has more than {PROJECT_ARCHIVE_FILES} files.")));
        }
        let mut files = BTreeMap::new();
        let mut names = HashSet::new();
        let mut central_headers = Vec::new();
        let mut total: u64 = 0;
        for index in 0..archive.len() {
            let entry = archive.by_index_raw(index).map_err(|_| bad_project_zip("it isn't a .zip file."))?;
            let name = entry.name();
            let parts = checked_rel_posix(name.trim_end_matches('/'), true)
                .map_err(|_| bad_project_zip(format!("'{name}' points outside the project.")))?;
            if entry.is_symlink() {
                return Err(bad_project_zip(format!("'{name}' is a link.")));
            }
            central_headers.push((entry.central_header_start(), name.to_owned()));
            if entry.encrypted() {
                return Err(bad_project_zip("it's password-protected."));
            }
            if entry.is_dir() {
                continue;
            }
            let rel = parts.join("/");
            check_project_archive_type(&rel)?;
            total = total.saturating_add(entry.size());
            if total > PROJECT_ARCHIVE_BYTES {
                return Err(bad_project_zip("it's too large."));
            }
            if parts.iter().any(|p| p.starts_with('.') || p == "__MACOSX") {
                continue;
            }
            if !names.insert(rel.to_lowercase()) {
                return Err(bad_project_zip("two files in it have the same name."));
            }
            files.insert(rel, index);
        }
        let (prefix, base) = if files.contains_key(PROJECT_FILE) {
            (String::new(), fallback.to_owned())
        } else {
            let top = files.keys().next().and_then(|f| f.split_once('/')).map(|(top, _)| top)
                .ok_or_else(|| bad_project_zip(format!("it has no {PROJECT_FILE}.")))?;
            let prefix = format!("{top}/");
            if !files.contains_key(&format!("{prefix}{PROJECT_FILE}")) || !files.keys().all(|p| p.starts_with(&prefix)) {
                return Err(bad_project_zip(format!("it has no {PROJECT_FILE}.")));
            }
            (prefix, top.to_owned())
        };
        let mut input = archive.into_inner();
        for (offset, name) in central_headers {
            // Read the raw Unix mode bits even when the entry declares a different creator OS.
            const EXTERNAL_ATTRIBUTES: u64 = 38;
            let mut attributes = [0; 4];
            input.seek(SeekFrom::Start(offset + EXTERNAL_ATTRIBUTES))
                .and_then(|_| input.read_exact(&mut attributes))
                .map_err(|_| bad_project_zip("it isn't a .zip file."))?;
            if (u32::from_le_bytes(attributes) >> 16) & 0o170000 == 0o120000 {
                return Err(bad_project_zip(format!("'{name}' is a link.")));
            }
        }
        let mut archive = zip::ZipArchive::new(input).map_err(|_| bad_project_zip("it isn't a .zip file."))?;
        self.import_archive(&parent, &base, |stage| {
            for (rel, index) in files {
                let mut entry = archive.by_index(index).map_err(|_| bad_project_zip("it isn't a .zip file."))?;
                let expected = entry.size();
                let mut output = archive_output(stage, &rel[prefix.len()..])?;
                let size = std::io::copy(&mut entry.by_ref().take(expected + 1), &mut output).map_err(archive_io)?;
                if size != expected {
                    return Err(bad_project_zip(format!("'{rel}' differs from its declared size.")));
                }
            }
            Ok(())
        })
    }

    pub fn import_folder(&self, folder: &Path, where_: &str) -> KernelResult<String> {
        let parent = self.user_folder_place(where_, "folder")?;
        if is_link(folder) {
            return Err(bad_project_zip("the project folder is a link."));
        }
        if !folder.join(PROJECT_FILE).is_file() {
            return Err(bad_project_zip(format!("the folder has no {PROJECT_FILE}.")));
        }
        let files = archive_tree(folder)?;
        let name = folder.file_name().and_then(|v| v.to_str()).unwrap_or("Imported project");
        self.import_archive(&parent, name, |stage| {
            let mut remaining = PROJECT_ARCHIVE_BYTES;
            for (rel, path) in files {
                check_project_archive_type(&rel)?;
                let mut output = archive_output(stage, &rel)?;
                let mut input = File::open(path).map_err(archive_io)?.take(remaining + 1);
                let count = std::io::copy(&mut input, &mut output).map_err(archive_io)?;
                remaining = remaining.checked_sub(count).ok_or_else(|| bad_project_zip("it's too large."))?;
            }
            Ok(())
        })
    }

    fn import_archive(
        &self, parent: &Path, name: &str, extract: impl FnOnce(&Path) -> KernelResult<()>,
    ) -> KernelResult<String> {
        let stage = unique_tmp_path(&parent.join("importing"));
        fs::create_dir(&stage).map_err(archive_io)?;
        let result = (|| {
            extract(&stage)?;
            read_doc(&stage).map_err(|_| bad_project_zip(format!("its {PROJECT_FILE} is damaged.")))?;
            let name = clean_name(name).unwrap_or_else(|_| "Imported project".to_owned());
            let dest = parent.join(self.unique_name(&name, None, &self.path_of(parent))?);
            self.check_length(&dest, "folder")?;
            retry_rename(&stage, &dest)?;
            Ok(self.path_of(&dest))
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&stage);
        }
        result
    }

    pub fn delete(&self, rel_path: &str) -> KernelResult<DeleteOutcome> {
        let src = self.project_folder(rel_path)?;
        check_free(&src)?;
        let old_rel = self.path_of(&src);
        let token = self.move_to_deleted(&src, &old_rel)?;
        Ok(DeleteOutcome {
            path: old_rel,
            token,
            projects_count: 1,
        })
    }

    /// Move a scratch project we still own to the recoverable project trash.
    pub(crate) fn discard_initial_project(&self, rel_path: &str, expected: &Path) -> KernelResult<bool> {
        let src = self.project_folder(rel_path)?;
        if src != expected
            || read_lock(&src).as_ref() != Some(&my_lock())
            || !crate::undo::project_is_initial(&src)
            || !has_only_initial_files(&src).unwrap_or(false)
        {
            return Ok(false);
        }
        let trash = self.canonical_root()?.join(DELETED_DIR);
        let token = self.move_to_deleted(&src, rel_path)?;
        release_lock(&trash.join(token));
        Ok(true)
    }

    /// Move untouched scratch projects whose owning window ended to the recoverable trash.
    pub fn discard_stale_initial_projects(&self) -> KernelResult<()> {
        for entry in self.walk().into_iter().filter(|entry| entry.kind == EntryKind::Project) {
            let Ok(dir) = self.project_folder(&entry.rel_path) else { continue; };
            let hidden = dir.join(HIDDEN_DIR);
            if is_link(&hidden) || is_link(&hidden.join(LOCK_FILE)) {
                continue;
            }
            let Some(lock) = read_lock(&dir) else { continue; };
            if lock.started.is_none() || lock_alive(&lock) {
                continue;
            }
            let Ok(doc) = read_doc(&dir) else { continue; };
            if is_initial_reservation(&dir, &doc) && read_lock(&dir).as_ref() == Some(&lock) {
                self.move_to_deleted(&dir, &entry.rel_path)?;
            }
        }
        Ok(())
    }

    /// Create a user folder under `parent_folder` (`""` = root).
    pub fn create_folder(&self, parent_folder: &str, name: &str) -> KernelResult<FolderOutcome> {
        let cleaned = clean_name(name)?;
        let parent_dir = self.user_folder_place(parent_folder, "parent")?;
        let parent_rel_str = if parent_folder.is_empty() {
            String::new()
        } else {
            self.path_of(&parent_dir)
        };
        let unique = self.unique_name(&cleaned, None, &parent_rel_str)?;
        let taken = unique != cleaned;
        let dst = parent_dir.join(&unique);
        self.check_length(&dst, "name")?;
        fs::create_dir_all(&dst).map_err(|e| KernelError::from_io(&e, Some(&dst), None))?;
        Ok(FolderOutcome {
            name: unique,
            path: self.path_of(&dst),
            taken,
        })
    }

    /// Rename one of the user's folders, checking locks and path lengths of all projects inside.
    pub fn rename_folder(&self, folder_path: &str, new_name: &str) -> KernelResult<RenameOutcome> {
        let cleaned = clean_name(new_name)?;
        let src = self.user_folder(folder_path)?;
        let inside = self.projects_inside(&src);
        for proj in &inside {
            check_free(proj)?;
        }
        let old_rel = self.path_of(&src);
        let parent = parent_rel(&old_rel).to_string();
        let unique = self.unique_name(&cleaned, Some(&src), &parent)?;
        let taken = unique != cleaned;
        let dst = src.parent().unwrap_or(&self.root_path()).join(&unique);
        self.check_length(&dst, "name")?;
        for proj in &inside {
            if let Ok(sub) = proj.strip_prefix(&src) {
                self.check_length(&dst.join(sub), "name")?;
            }
        }
        if src != dst {
            rename_case_safe(&src, &dst)?;
        }
        Ok(RenameOutcome {
            old_path: old_rel,
            new_path: self.path_of(&dst),
            name: unique,
            taken,
        })
    }

    /// Move one of the user's folders into `dest_folder`.
    pub fn move_folder(&self, folder_path: &str, dest_folder: &str) -> KernelResult<MoveOutcome> {
        let src = self.user_folder(folder_path)?;
        let dst_parent = self.user_folder_place(dest_folder, "to")?;
        let source_dir = fs::canonicalize(&src).map_err(|e| KernelError::from_io(&e, Some(&src), None))?;
        let target_dir = fs::canonicalize(&dst_parent)
            .map_err(|e| KernelError::from_io(&e, Some(&dst_parent), None))?;
        if target_dir.starts_with(&source_dir) {
            return Err(
                KernelError::bad_request("A folder can't go into itself.").with_field("to"),
            );
        }
        let inside = self.projects_inside(&src);
        for proj in &inside {
            check_free(proj)?;
        }
        let old_rel = self.path_of(&src);
        let target_parent_rel = if dest_folder.is_empty() {
            String::new()
        } else {
            self.path_of(&dst_parent)
        };
        let src_name = src
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Folder")
            .to_string();
        if parent_rel(&old_rel).eq_ignore_ascii_case(&target_parent_rel) {
            return Ok(MoveOutcome {
                old_path: old_rel.clone(),
                new_path: old_rel,
                name: src_name,
                taken: false,
                moved: false,
            });
        }
        let unique = self.unique_name(&src_name, None, &target_parent_rel)?;
        let taken = unique != src_name;
        let dst = dst_parent.join(&unique);
        self.check_length(&dst, "to")?;
        for proj in &inside {
            if let Ok(sub) = proj.strip_prefix(&src) {
                self.check_length(&dst.join(sub), "to")?;
            }
        }
        retry_rename(&src, &dst)?;
        Ok(MoveOutcome {
            old_path: old_rel,
            new_path: self.path_of(&dst),
            name: unique,
            taken,
            moved: true,
        })
    }

    /// Soft-delete a user folder and its contents into `<projects>/.deleted/`.
    pub fn delete_folder(&self, folder_path: &str) -> KernelResult<DeleteOutcome> {
        let src = self.user_folder(folder_path)?;
        let inside = self.projects_inside(&src);
        for proj in &inside {
            check_free(proj)?;
        }
        let old_rel = self.path_of(&src);
        let token = self.move_to_deleted(&src, &old_rel)?;
        Ok(DeleteOutcome {
            path: old_rel,
            token,
            projects_count: inside.len(),
        })
    }

    fn move_to_deleted(&self, src: &Path, old_rel: &str) -> KernelResult<String> {
        let base = self.canonical_root()?;
        let bin = base.join(DELETED_DIR);
        if is_link(&bin) {
            return Err(KernelError::bad_request("The project's trash folder cannot be a link."));
        }
        if !bin.is_dir() {
            fs::create_dir_all(&bin).map_err(|e| KernelError::from_io(&e, Some(&bin), None))?;
            hide_dir_on_windows(&bin);
        }
        let name = src
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("item");
        let mut token = format!("{} {name}", utc_now_id());
        let mut n = 1usize;
        while bin.join(&token).exists() {
            n += 1;
            token = format!("{}-{n} {name}", utc_now_id());
        }
        let origin = parent_rel(old_rel).to_string();
        retry_rename(src, &bin.join(&token))?;
        let _ = fs::write(bin.join(format!("{token}{FROM_SUFFIX}")), origin.as_bytes());
        Ok(token)
    }

    /// Restore a deleted project or folder from `<projects>/.deleted/<token>`.
    pub fn undelete(&self, token: &str) -> KernelResult<UndeleteOutcome> {
        let gone = || {
            KernelError::not_found("That isn't there to put back any more.").with_field("token")
        };
        let raw_name = deleted_token_name(token).ok_or_else(gone)?;
        let base = self.canonical_root()?;
        let bin = base.join(DELETED_DIR);
        let src = bin.join(token);
        if src.parent() != Some(bin.as_path()) || is_link(&src) || !src.is_dir() {
            return Err(KernelError::not_found(
                "That isn't there to put back any more.",
            )
            .with_field("token"));
        }
        let kind = if src.join(PROJECT_FILE).is_file() {
            EntryKind::Project
        } else {
            EntryKind::Folder
        };
        let base_name = clean_name(raw_name)?;
        let from_file = bin.join(format!("{token}{FROM_SUFFIX}"));
        let mut where_folder = fs::read_to_string(&from_file)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|w| !w.is_empty() && self.user_folder_place(w, "folder").is_ok())
            .unwrap_or_default();

        let mut unique = self.unique_name(&base_name, None, &where_folder)?;
        if !where_folder.is_empty() {
            let cand_parent = self.user_folder_place(&where_folder, "folder")?;
            let cand_dst = cand_parent.join(&unique);
            let fits = if kind == EntryKind::Project {
                self.check_length(&cand_dst, "name").is_ok()
            } else {
                self.check_length(&cand_dst, "name").is_ok()
                    && self.projects_inside(&src).iter().all(|p| {
                        p.strip_prefix(&src)
                            .map(|sub| self.check_length(&cand_dst.join(sub), "name").is_ok())
                            .unwrap_or(true)
                    })
            };
            if !fits {
                where_folder.clear();
                unique = self.unique_name(&base_name, None, "")?;
            }
        }
        let dst = self.user_folder_place(&where_folder, "folder")?.join(&unique);
        retry_rename(&src, &dst)?;
        let _ = fs::remove_file(&from_file);
        Ok(UndeleteOutcome {
            name: unique,
            path: self.path_of(&dst),
            kind,
        })
    }

    /// Permanently remove `<projects>/.deleted/` entries (safe against links/junctions).
    pub fn empty_deleted(&self) -> KernelResult<()> {
        self.dispose_deleted(|_| false)
    }

    /// Empty the previous session's trash, preferring the platform recycle bin when available.
    pub fn dispose_deleted(&self, recycle: impl Fn(&Path) -> bool) -> KernelResult<()> {
        let base = self.canonical_root()?;
        let bin = base.join(DELETED_DIR);
        if !bin.is_dir() || is_link(&bin) {
            return Ok(());
        }
        if let Ok(entries) = fs::read_dir(&bin) {
            for entry in entries.flatten() {
                let p = entry.path();
                if is_link(&p) {
                    let _ = fs::remove_file(&p).or_else(|_| fs::remove_dir(&p));
                } else if p.is_dir() {
                    if !recycle(&p) {
                        let _ = fs::remove_dir_all(&p);
                    }
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        let _ = fs::remove_dir(&bin);
        Ok(())
    }
}

/// The name inside a `.deleted` token that `move_to_deleted` made (`YYYYMMDD-HHMMSS-mmm[-n] <name>`), or
/// `None` for anything else: a token is never a path, a drive (`C:x`) or a `.from` note.
/// A gallery's on-disk pictures and its ordered index in the open project document.
pub struct ResultGallery<'a> {
    dir: &'a Path,
    key: String,
}

#[derive(Serialize, Deserialize)]
struct DeletedResult {
    key: String,
    index: usize,
    record: Value,
}

impl<'a> ResultGallery<'a> {
    pub fn new(dir: &'a Path, owner: &str, name: &str) -> KernelResult<Self> {
        if !result_segment(owner, true) || !result_segment(name, false) {
            return Err(KernelError::not_found(format!("There's no results strip '{owner}/{name}'.")));
        }
        Ok(Self { dir, key: format!("{owner}/{name}") })
    }

    fn rows(&self, doc: &ProjectDoc) -> Vec<Value> {
        doc.data.get("results").and_then(|all| all.get(&self.key)).and_then(Value::as_array)
            .cloned().unwrap_or_default()
    }

    fn add_url(&self, mut record: Value) -> Value {
        if let Some(fields) = record.as_object_mut() {
            let id = fields.get("id").and_then(Value::as_str).unwrap_or("");
            let url = format!("/api/lite/results/{}/{id}/image", self.key);
            fields.remove("file");
            fields.insert("url".into(), json!(url));
        }
        record
    }

    pub fn list(&self, doc: &ProjectDoc) -> Vec<Value> {
        self.rows(doc).into_iter().rev()
            .filter(|row| row["id"].as_str().is_some_and(|id| result_segment(id, true)))
            .map(|row| self.add_url(row)).collect()
    }

    fn picture_path(&self, id: &str) -> KernelResult<PathBuf> {
        if !result_segment(id, true) {
            return Err(result_missing(id));
        }
        let rel = format!("results/{}/{id}.png", self.key);
        Self::checked_path(self.dir, &rel)
    }

    fn checked_path(root: &Path, rel: &str) -> KernelResult<PathBuf> {
        let mut path = root.to_path_buf();
        for part in safe_rel_posix(rel)? {
            path.push(part);
            if is_link(&path) {
                return Err(KernelError::forbidden("A result file or folder is a link."));
            }
        }
        Ok(path)
    }

    fn save_rows(&self, doc: &mut ProjectDoc, rows: Vec<Value>) -> KernelResult<()> {
        let mut next = doc.clone();
        let mut index = next.data.get("results").and_then(Value::as_object).cloned().unwrap_or_default();
        index.insert(self.key.clone(), Value::Array(rows));
        next.data.insert("results".into(), Value::Object(index));
        write_doc(self.dir, &mut next)?;
        *doc = next;
        Ok(())
    }

    pub fn image(&self, doc: &ProjectDoc, id: &str) -> KernelResult<(PathBuf, Value)> {
        let path = self.picture_path(id)?;
        let record = self.rows(doc).into_iter().find(|row| row["id"] == id)
            .ok_or_else(|| result_missing(id))?;
        if !path.is_file() {
            return Err(result_missing(id));
        }
        Ok((path, record))
    }

    pub fn add(&self, doc: &mut ProjectDoc, png: &[u8], label: &str, settings: Value) -> KernelResult<Value> {
        let (width, height) = image::ImageReader::with_format(
            std::io::Cursor::new(png), image::ImageFormat::Png,
        ).into_dimensions().map_err(|_| KernelError::bad_request("A result's picture must be PNG."))?;
        let id = format!("r{}{:x}", utc_now_id().replace(['-', '_'], "").to_ascii_lowercase(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed));
        let path = self.picture_path(&id)?;
        let default_label = self.key.split_once('/').unwrap().1.replace('_', " ");
        let label: String = if label.is_empty() { &default_label } else { label }.chars().take(80).collect();
        let record = json!({
            "id": id, "label": label, "settings": settings, "created_at": utc_now_iso(),
            "file": format!("results/{}/{id}.png", self.key), "width": width, "height": height,
        });
        atomic_write_bytes(&path, png)?;
        let mut rows = self.rows(doc);
        rows.push(record.clone());
        if let Err(error) = self.save_rows(doc, rows) {
            let _ = fs::remove_file(path);
            return Err(error);
        }
        Ok(self.add_url(record))
    }

    pub fn delete(&self, doc: &mut ProjectDoc, id: &str, epoch: u64) -> KernelResult<String> {
        let (path, record) = self.image(doc, id)?;
        let mut rows = self.rows(doc);
        let index = rows.iter().position(|row| row["id"] == id).ok_or_else(|| result_missing(id))?;
        rows.remove(index);
        let token = format!("{epoch}-{}-{}", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed));
        let (trash, sidecar) = self.trash_paths(&token, epoch)?;
        let entry = DeletedResult { key: self.key.clone(), index, record };
        atomic_write_json(&sidecar, &serde_json::to_value(entry).map_err(|e| KernelError::internal(e.to_string()))?)?;
        if let Err(error) = retry_rename(&path, &trash) {
            let _ = fs::remove_file(sidecar);
            return Err(error);
        }
        if let Err(error) = self.save_rows(doc, rows) {
            retry_rename(&trash, &path)?;
            let _ = fs::remove_file(sidecar);
            return Err(error);
        }
        Ok(token)
    }

    pub fn restore(&self, doc: &mut ProjectDoc, token: &str, epoch: u64) -> KernelResult<String> {
        let (trash, sidecar) = self.trash_paths(token, epoch)?;
        let missing = || KernelError::not_found("That deleted result is no longer available.");
        let entry: DeletedResult = serde_json::from_slice(&fs::read(&sidecar).map_err(|_| missing())?)
            .map_err(|_| missing())?;
        if entry.key != self.key {
            return Err(missing());
        }
        let id = entry.record["id"].as_str().ok_or_else(missing)?.to_owned();
        let path = self.picture_path(&id)?;
        let mut rows = self.rows(doc);
        if path.exists() || rows.iter().any(|row| row["id"] == id) {
            return Err(KernelError::bad_request(format!("Result '{id}' is already there.")).with_status(409));
        }
        fs::create_dir_all(path.parent().unwrap()).map_err(archive_io)?;
        retry_rename(&trash, &path)?;
        rows.insert(entry.index.min(rows.len()), entry.record);
        if let Err(error) = self.save_rows(doc, rows) {
            retry_rename(&path, &trash)?;
            return Err(error);
        }
        let _ = fs::remove_file(sidecar);
        Ok(id)
    }

    fn trash_paths(&self, token: &str, epoch: u64) -> KernelResult<(PathBuf, PathBuf)> {
        if !token.starts_with(&format!("{epoch}-{}-", std::process::id())) || token.len() > 64
            || !token.bytes().all(|c| c.is_ascii_digit() || c == b'-')
        {
            return Err(KernelError::not_found("That deleted result is no longer available."));
        }
        let hidden = self.dir.join(HIDDEN_DIR);
        if is_link(&hidden) {
            return Err(KernelError::forbidden("The project's bookkeeping folder is a link."));
        }
        let path = format!("result-trash/{token}");
        Ok((
            Self::checked_path(&hidden, &format!("{path}.png"))?,
            Self::checked_path(&hidden, &format!("{path}.json"))?,
        ))
    }
}

pub(crate) fn result_segment(value: &str, hyphen: bool) -> bool {
    !value.is_empty() && value.len() <= 64
        && !is_reserved_windows_name(value)
        && value.bytes().enumerate().all(|(i, c)| c.is_ascii_lowercase() || c.is_ascii_digit()
            || (i > 0 && (c == b'_' || (hyphen && c == b'-'))))
}

fn result_missing(id: &str) -> KernelError {
    KernelError::not_found(format!("There's no result '{id}'."))
}

const PROJECT_ARCHIVE_FILES: usize = 20_000;
const PROJECT_ARCHIVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

fn archive_io(error: std::io::Error) -> KernelError {
    KernelError::from_io(&error, None, None)
}

fn bad_project_zip(message: impl std::fmt::Display) -> KernelError {
    KernelError::bad_request(format!("This isn't a project Polysprite can import: {message}"))
}

fn check_project_archive_type(rel: &str) -> KernelResult<()> {
    if crate::storage::is_never_type(rel) {
        return Err(bad_project_zip(format!("it has a program or script ('{}').", name_of_rel(rel))));
    }
    Ok(())
}

fn archive_output(stage: &Path, rel: &str) -> KernelResult<File> {
    let path = stage.join(rel);
    fs::create_dir_all(path.parent().unwrap()).map_err(archive_io)?;
    fs::OpenOptions::new().create_new(true).write(true).open(path).map_err(archive_io)
}

fn write_project_archive(
    folder: &Path,
    name: &str,
    parent: &Path,
    publish: impl FnOnce(&Path) -> KernelResult<PathBuf>,
) -> KernelResult<PathBuf> {
    if is_link(parent) {
        return Err(KernelError::forbidden("The exports folder is a link."));
    }
    fs::create_dir_all(parent).map_err(archive_io)?;
    let temp = unique_tmp_path(&parent.join("project.zip"));
    let result = (|| {
        let file = fs::OpenOptions::new().create_new(true).write(true).open(&temp).map_err(archive_io)?;
        let mut zip = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .compression_level(Some(6))
            .large_file(true);
        for (rel, path) in archive_tree(folder)? {
            zip.start_file(format!("{name}/{rel}"), options)
                .map_err(|e| KernelError::internal(e.to_string()))?;
            std::io::copy(&mut File::open(path).map_err(archive_io)?, &mut zip).map_err(archive_io)?;
        }
        zip.finish().map_err(|e| KernelError::internal(e.to_string()))?.sync_all().map_err(archive_io)?;
        publish(&temp)
    })();
    let _ = fs::remove_file(&temp);
    result
}

fn archive_tree(folder: &Path) -> KernelResult<BTreeMap<String, PathBuf>> {
    let mut pending = vec![folder.to_path_buf()];
    let mut files = BTreeMap::new();
    let mut names = HashSet::new();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).map_err(archive_io)? {
            let entry = entry.map_err(archive_io)?;
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let path = entry.path();
            let rel = to_posix(path.strip_prefix(folder).unwrap());
            safe_rel_posix(&rel)?;
            if is_link(&path) {
                return Err(bad_project_zip(format!("'{rel}' is a link.")));
            }
            let kind = entry.file_type().map_err(archive_io)?;
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() {
                if files.len() >= PROJECT_ARCHIVE_FILES {
                    return Err(bad_project_zip(format!("it has more than {PROJECT_ARCHIVE_FILES} files.")));
                }
                if !names.insert(rel.to_lowercase()) {
                    return Err(bad_project_zip("two files in it have the same name."));
                }
                files.insert(rel, path);
            }
        }
    }
    Ok(files)
}

fn deleted_token_name(token: &str) -> Option<&str> {
    let (stamp, name) = token.split_once(' ')?;
    let b = stamp.as_bytes();
    let base_ok = b.len() >= 19
        && b[8] == b'-'
        && b[15] == b'-'
        && b[..19]
            .iter()
            .enumerate()
            .all(|(i, c)| i == 8 || i == 15 || c.is_ascii_digit());
    if !base_ok {
        return None;
    }
    let suffix_ok = match &stamp[19..] {
        "" => true,
        rest => {
            rest.len() > 1 && rest.starts_with('-') && rest[1..].bytes().all(|c| c.is_ascii_digit())
        }
    };
    if !suffix_ok || name.ends_with(FROM_SUFFIX) {
        return None;
    }
    match clean_name(name) {
        Ok(clean) if clean == name => Some(name),
        _ => None,
    }
}

/// Rename a directory safely even on case-insensitive filesystems (Windows) for case-only renames.
fn rename_case_safe(src: &Path, dst: &Path) -> KernelResult<()> {
    let same_ci = src
        .to_string_lossy()
        .eq_ignore_ascii_case(&dst.to_string_lossy());
    if same_ci && src != dst {
        let hop = unique_tmp_path(dst);
        retry_rename(src, &hop)?;
        if let Err(e) = retry_rename(&hop, dst) {
            let _ = retry_rename(&hop, src);
            return Err(e);
        }
        return Ok(());
    }
    retry_rename(src, dst)
}

fn copy_project_tree(src: &Path, dst: &Path) -> KernelResult<()> {
    fs::create_dir_all(dst).map_err(|e| KernelError::from_io(&e, Some(dst), None))?;
    let entries = fs::read_dir(src).map_err(|e| KernelError::from_io(&e, Some(src), None))?;
    for entry in entries {
        let entry = entry.map_err(|e| KernelError::from_io(&e, Some(src), None))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let p = entry.path();
        if is_link(&p) {
            return Err(KernelError::bad_request(
                "The project contains a linked file or folder. Copy its files into the project first.",
            ));
        }
        let target = dst.join(&name);
        if p.is_dir() {
            copy_project_tree(&p, &target)?;
        } else if p.is_file() {
            fs::copy(&p, &target).map_err(|e| KernelError::from_io(&e, Some(&target), None))?;
        }
    }
    Ok(())
}

fn walk_dir(dir: &Path, rel: &str, depth: usize, out: &mut Vec<WalkEntry>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            Some((name, e.path()))
        })
        .collect();
    entries.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));

    for (name, p) in entries {
        if name.starts_with('.') || is_link(&p) || !p.is_dir() {
            continue;
        }
        let path = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        if p.join(PROJECT_FILE).is_file() {
            out.push(WalkEntry {
                rel_path: path,
                abs_path: p,
                kind: EntryKind::Project,
            });
        } else {
            out.push(WalkEntry {
                rel_path: path.clone(),
                abs_path: p.clone(),
                kind: EntryKind::Folder,
            });
            if depth < MAX_DEPTH {
                walk_dir(&p, &path, depth + 1, out);
            }
        }
    }
}

fn collect_projects_inside(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            Some((name, e.path()))
        })
        .collect();
    entries.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    for (name, p) in entries {
        if name.starts_with('.') || is_link(&p) || !p.is_dir() {
            continue;
        }
        if p.join(PROJECT_FILE).is_file() {
            out.push(p);
        } else if depth < MAX_DEPTH {
            collect_projects_inside(&p, depth + 1, out);
        }
    }
}

fn to_posix(p: &Path) -> String {
    p.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn display_path_len(p: &Path) -> usize {
    let s = p.to_string_lossy();
    let trimmed = s.strip_prefix(r"\\?\").unwrap_or(&s);
    trimmed.chars().count()
}

/// Normalize path separators to `/` for error messages or metadata.
pub fn to_posix_string(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;

    fn temp_store(tag: &str) -> (PathBuf, ProjectStore) {
        let dir = std::env::temp_dir().join(format!(
            "ps_proj_{tag}_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let root = dir.join("projects");
        fs::create_dir_all(&root).unwrap();
        (dir, ProjectStore::new(root).with_max_folder_path(2000))
    }

    #[test]
    fn result_gallery_restore_is_bound_to_the_open_epoch() {
        let (root, store) = temp_store("result");
        let mut opened = store.create("map", false, Some("Map"), "").unwrap();
        let gallery = ResultGallery::new(&opened.dir, "fixture", "sheets").unwrap();
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgba8(2, 3).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let result = gallery.add(&mut opened.doc, png.get_ref(), "Kept", json!({"variant": "base"})).unwrap();
        let id = result["id"].as_str().unwrap();
        assert_eq!(result["width"], 2);
        assert_eq!(result["height"], 3);
        assert_eq!(gallery.list(&opened.doc), vec![result.clone()]);
        let (path, _) = gallery.image(&opened.doc, id).unwrap();
        assert_eq!(&fs::read(&path).unwrap(), png.get_ref());
        let token = gallery.delete(&mut opened.doc, id, 7).unwrap();
        assert!(!path.exists());
        assert!(gallery.list(&opened.doc).is_empty());
        assert!(gallery.restore(&mut opened.doc, &token, 8).is_err());
        assert_eq!(gallery.restore(&mut opened.doc, &token, 7).unwrap(), id);
        assert!(gallery.restore(&mut opened.doc, &token, 7).is_err());
        assert_eq!(gallery.list(&read_doc(&opened.dir).unwrap()), vec![result]);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn project_archive_round_trip_omits_history_and_refuses_unsafe_entries() {
        let (root, store) = temp_store("archive");
        let project = store.create("map", false, Some("Map"), "").unwrap();
        fs::create_dir_all(project.dir.join(".history")).unwrap();
        fs::write(project.dir.join(".history/marker"), "private").unwrap();
        fs::write(project.dir.join("notes.txt"), "saved").unwrap();

        let export = store.export_zip(&project.rel_path, &root.join("archives")).unwrap();
        let import = store.import_zip(File::open(export).unwrap(), "Imported", "").unwrap();
        assert_ne!(project.rel_path, import);
        let restored = store.project_folder(&import).unwrap();
        assert_eq!(read_doc(&restored).unwrap(), project.doc);
        assert_eq!(fs::read_to_string(restored.join("notes.txt")).unwrap(), "saved");
        assert!(!restored.join(".history").exists());
        assert_eq!(store.walk().iter().filter(|item| item.kind == EntryKind::Project).count(), 2);

        let chosen = root.join("Selected Name.zip");
        fs::write(&chosen, b"old archive").unwrap();
        assert_eq!(store.export_zip_to(&project.rel_path, &chosen).unwrap(), chosen);
        let mut archive = zip::ZipArchive::new(File::open(&chosen).unwrap()).unwrap();
        assert!(archive.by_name("Map/notes.txt").is_ok());
        drop(archive);

        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        zip.start_file("project.json", options).unwrap();
        zip.write_all(&serde_json::to_vec(&project.doc).unwrap()).unwrap();
        for hidden in [".DS_Store", ".history/marker", "__MACOSX/._project.json"] {
            zip.start_file(hidden, options).unwrap();
            zip.write_all(b"metadata").unwrap();
        }
        let mut input = zip.finish().unwrap();
        input.set_position(0);
        let imported = store.import_zip(input, "Hidden Metadata", "").unwrap();
        let dir = store.project_folder(&imported).unwrap();
        assert_eq!(read_doc(&dir).unwrap(), project.doc);
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);

        for bad in [
            "../outside.txt", "sub/file.exe", "sub/file.msix", "CON.txt", ".history/../outside.txt",
            ".hidden/file.url", "__MACOSX/._file.scf",
        ] {
            let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
            let options = zip::write::SimpleFileOptions::default();
            zip.start_file("project.json", options).unwrap();
            zip.write_all(&serde_json::to_vec(&project.doc).unwrap()).unwrap();
            zip.start_file(bad, options).unwrap();
            zip.write_all(b"blocked").unwrap();
            let mut input = zip.finish().unwrap();
            input.set_position(0);
            assert!(store.import_zip(input, "Invalid", "").is_err(), "{bad}");
        }
        assert!(!root.join("outside.txt").exists());
        assert_eq!(store.walk().iter().filter(|item| item.kind == EntryKind::Project).count(), 3);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn clean_name_and_path_reject_unsafe_inputs() {
        assert_eq!(clean_name("  My  Knight ").unwrap(), "My Knight");
        assert_eq!(clean_name("Dr. Kat.").unwrap(), "Dr. Kat");
        for bad in [
            "",
            ".hidden",
            "..",
            "a/b",
            "a\\b",
            "a:b",
            "a?b",
            "con",
            "CON.txt",
            "nul",
            "COM1",
            "lpt9.json",
            "tab\there",
            &"a".repeat(81),
        ] {
            assert!(clean_name(bad).is_err(), "expected error for {bad:?}");
        }

        assert_eq!(
            clean_path(" Enemies / Undead/Knight ", "project").unwrap(),
            "Enemies/Undead/Knight"
        );
        let too_deep = vec!["a"; MAX_DEPTH + 1].join("/");
        for bad in [
            "",
            "..",
            "Enemies/../..",
            "Enemies\\Undead",
            "C:/Windows",
            "/Enemies",
            "Enemies//Knight",
            "Enemies/",
            ".deleted/x",
            "con/Knight",
            &too_deep,
        ] {
            let e = clean_path(bad, "project").unwrap_err();
            assert_eq!(e.code, ErrorCode::BadRequest, "bad={bad:?}");
            assert_eq!(e.extra["field"], "project");
        }
    }

    #[test]
    fn create_open_preserves_unknown_kind_and_respects_uses_variants() {
        let (tmp, store) = temp_store("kind");
        // Kind without variants: no `variants/` directory created.
        let p1 = store.create("custom_board", false, Some("Arena"), "").unwrap();
        assert_eq!(p1.doc.schema, 1);
        assert_eq!(p1.doc.kind, "custom_board");
        assert_eq!(p1.doc.title, "Arena");
        assert!(!p1.doc.untitled);
        assert_eq!(p1.doc.active_variant, None);
        assert!(p1.dir.join("data").is_dir());
        assert!(!p1.dir.join("variants").exists());

        // Reopen preserves unknown kind verbatim without coercion.
        let reopened = store.open("Arena").unwrap();
        assert_eq!(reopened.doc.kind, "custom_board");
        assert_eq!(reopened.doc.active_variant, None);

        // Kind with variants creates `variants/default/`.
        let p2 = store.create("hero_kit", true, Some("Knight"), "").unwrap();
        assert_eq!(p2.doc.active_variant.as_deref(), Some("default"));
        assert!(p2.dir.join("variants/default").is_dir());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rename_move_duplicate_delete_and_undelete_in_folders() {
        let (tmp, store) = temp_store("ops");
        store.create_folder("", "Heroes").unwrap();
        store.create_folder("Heroes", "Guild").unwrap();

        let p = store.create("unit", true, Some("Knight"), "Heroes").unwrap();
        fs::write(p.dir.join("data/note.txt"), b"hello").unwrap();
        fs::create_dir_all(p.dir.join(".polysprite/versions")).unwrap();
        fs::write(p.dir.join(".polysprite/versions/secret.json"), b"{}").unwrap();

        // Universal title rename keeps folder and project.json synced.
        let r1 = store.set_title("Heroes/Knight", "Sir Knight").unwrap();
        assert_eq!(r1.new_path, "Heroes/Sir Knight");
        assert!(!r1.taken);
        assert_eq!(store.open("Heroes/Sir Knight").unwrap().doc.title, "Sir Knight");

        // Case-only rename does not append " 2".
        let r2 = store.rename("Heroes/Sir Knight", "sir knight").unwrap();
        assert_eq!(r2.name, "sir knight");
        assert!(!r2.taken);

        // Duplicate skips `.polysprite/` and appends "copy".
        let dup = store.duplicate("Heroes/sir knight").unwrap();
        assert_eq!(dup.path, "Heroes/sir knight copy");
        let dup_dir = store.project_folder(&dup.path).unwrap();
        assert!(dup_dir.join("data/note.txt").is_file());
        assert!(!dup_dir.join(".polysprite").exists());

        // Move project to subfolder and handle taken names.
        store.create("unit", false, Some("sir knight"), "Heroes/Guild").unwrap();
        let mv = store.move_project("Heroes/sir knight", "Heroes/Guild").unwrap();
        assert!(mv.moved && mv.taken);
        assert_eq!(mv.new_path, "Heroes/Guild/sir knight 2");

        // Delete & undelete puts project back in its original folder.
        let del = store.delete("Heroes/Guild/sir knight 2").unwrap();
        assert!(store.open("Heroes/Guild/sir knight 2").is_err());
        let und = store.undelete(&del.token).unwrap();
        assert_eq!(und.path, "Heroes/Guild/sir knight 2");
        assert_eq!(und.kind, EntryKind::Project);
        assert!(store.open("Heroes/Guild/sir knight 2").is_ok());

        // Double undelete fails 404.
        assert_eq!(store.undelete(&del.token).unwrap_err().code, ErrorCode::NotFound);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nested_path_too_long_rejected_while_top_level_allowed() {
        let (tmp, mut store) = temp_store("depth");
        store.create_folder("", "Deep").unwrap();
        let p = store.create("unit", false, Some("A"), "Deep").unwrap();
        let cur_len = display_path_len(&p.dir);
        store.max_folder_path = cur_len + 1;

        let err = store.rename("Deep/A", "Much Longer Name").unwrap_err();
        assert_eq!(err.code, ErrorCode::PathTooLong);
        assert_eq!(err.message, TOO_DEEP);

        // Top-level projects remain allowed even if max_folder_path is very small.
        store.max_folder_path = 10;
        let top = store.create("unit", false, Some("Top Level Project"), "").unwrap();
        assert_eq!(top.rel_path, "Top Level Project");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn folder_cannot_move_into_itself_or_project() {
        let (tmp, store) = temp_store("folder_guard");
        store.create_folder("", "A").unwrap();
        store.create_folder("A", "B").unwrap();
        store.create("unit", false, Some("P"), "A").unwrap();

        assert!(store.move_folder("A", "A").is_err());
        assert!(store.move_folder("A", "A/B").is_err());
        assert!(store.move_folder("A/B", "A/P").is_err());
        assert!(store.rename_folder("A/P", "X").is_err());
        assert!(store.delete_folder("").is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn walk_bounds_depth_skips_nested_inside_project_and_rejects_damaged_doc() {
        let (tmp, store) = temp_store("walk_depth");
        // Build MAX_DEPTH nested folders; project at depth MAX_DEPTH fits, depth MAX_DEPTH+1 does not.
        let mut cur = store.root_path();
        for i in 0..MAX_DEPTH {
            cur = cur.join(format!("f{i}"));
        }
        let fits_dir = cur.parent().unwrap().join("Fits");
        fs::create_dir_all(&fits_dir).unwrap();
        let mut doc = ProjectDoc::new("unit", "Fits", false, false);
        write_doc(&fits_dir, &mut doc).unwrap();

        let too_deep = cur.join("TooDeep");
        fs::create_dir_all(&too_deep).unwrap();
        write_doc(&too_deep, &mut doc).unwrap();

        // Nested project inside Fits must not be walked into.
        let inner = fits_dir.join("Inner");
        fs::create_dir_all(&inner).unwrap();
        write_doc(&inner, &mut doc).unwrap();

        let walked_projects: Vec<String> = store
            .walk()
            .into_iter()
            .filter(|e| e.kind == EntryKind::Project)
            .map(|e| e.rel_path)
            .collect();
        assert_eq!(walked_projects.len(), 1);
        assert!(walked_projects[0].ends_with("/Fits"));

        // Damaged project.json fails cleanly on open.
        let broken = store.root_path().join("Broken");
        fs::create_dir_all(&broken).unwrap();
        fs::write(broken.join(PROJECT_FILE), b"[]").unwrap();
        assert_eq!(store.open("Broken").unwrap_err().code, ErrorCode::BadRequest);
        fs::write(
            broken.join(PROJECT_FILE),
            br#"{"schema": 99, "kind": "unit", "title": "Bad"}"#,
        )
        .unwrap();
        assert_eq!(store.open("Broken").unwrap_err().code, ErrorCode::BadRequest);

        // Lockfile lifecycle: own lock ok, stale dead lock ok.
        let p = store.create("unit", false, Some("Locked"), "").unwrap();
        claim_lock(&p.dir).unwrap();
        assert!(check_free(&p.dir).is_ok());
        release_lock(&p.dir);
        assert!(!p.dir.join(HIDDEN_DIR).join(LOCK_FILE).exists());

        // Stale lock with bogus start time does not block.
        fs::create_dir_all(p.dir.join(HIDDEN_DIR)).unwrap();
        fs::write(
            p.dir.join(HIDDEN_DIR).join(LOCK_FILE),
            serde_json::json!({"pid": std::process::id(), "started": 1}).to_string(),
        )
        .unwrap();
        assert!(check_free(&p.dir).is_ok());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn undelete_accepts_only_tokens_it_made() {
        let (tmp, store) = temp_store("undelete_token");
        // A folder outside the bin that a drive-relative or nested token would reach.
        let outside = tmp.join("Program Files");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(store.root_path().join(DELETED_DIR).join("sub").join("x")).unwrap();
        for bad in [
            "C:Program Files",
            "20261211-101010-123 C:x",
            "20261211-101010-123 a:b",
            "x 20261211",
            "2026121-101010-123 Item",
            "20261211-101010-123-x Item",
            "20261211-101010-123  Item",
            "20261211-101010-123 .hidden",
            "20261211-101010-123 Item.from",
            "sub x",
        ] {
            assert_eq!(store.undelete(bad).unwrap_err().code, ErrorCode::NotFound, "{bad}");
        }
        assert!(outside.is_dir());

        store.create("unit", false, Some("Item"), "").unwrap();
        let first = store.delete("Item").unwrap();
        store.create("unit", false, Some("Item"), "").unwrap();
        let second = store.delete("Item").unwrap();
        assert_eq!(store.undelete(&first.token).unwrap().path, "Item");
        assert_eq!(store.undelete(&second.token).unwrap().path, "Item 2");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn undelete_falls_back_to_top_level_when_origin_folder_gone() {
        let (tmp, store) = temp_store("undelete_fallback");
        store.create_folder("", "Group").unwrap();
        store.create("unit", false, Some("Item"), "Group").unwrap();

        let del_item = store.delete("Group/Item").unwrap();
        let del_group = store.delete_folder("Group").unwrap();

        // Origin folder is gone -> restores at top level!
        let restored = store.undelete(&del_item.token).unwrap();
        assert_eq!(restored.path, "Item");
        assert_eq!(restored.kind, EntryKind::Project);

        // Bad tokens rejected 404.
        assert_eq!(
            store
                .undelete(&format!("{}{}", del_group.token, FROM_SUFFIX))
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        assert_eq!(
            store.undelete("../../escape").unwrap_err().code,
            ErrorCode::NotFound
        );

        let restored_group = store.undelete(&del_group.token).unwrap();
        assert_eq!(restored_group.path, "Group");
        assert_eq!(restored_group.kind, EntryKind::Folder);

        store.empty_deleted().unwrap();
        assert!(!store.root_path().join(DELETED_DIR).exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(windows)]
    #[test]
    fn windows_junctions_are_refused_by_resolve_and_skipped_by_walk() {
        let (tmp, store) = temp_store("junction");
        store.create_folder("", "Safe").unwrap();
        let outside = tmp.join("elsewhere");
        fs::create_dir_all(&outside).unwrap();
        let mut doc = ProjectDoc::new("unit", "Stolen", false, false);
        let stolen = outside.join("Stolen");
        fs::create_dir_all(&stolen).unwrap();
        write_doc(&stolen, &mut doc).unwrap();

        let link = store.root_path().join("Safe").join("Link");
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link.to_string_lossy(),
                &outside.to_string_lossy(),
            ])
            .status()
            .expect("mklink");
        assert!(status.success(), "mklink /J failed");

        assert!(is_link(&link));
        assert!(store.resolve("Safe/Link", "project").is_err());
        assert!(store.resolve("Safe/Link/Stolen", "project").is_err());
        assert!(!store
            .walk()
            .iter()
            .any(|e| e.rel_path.contains("Stolen") || e.rel_path.contains("Link")));

        // Remove only the junction, never the target!
        fs::remove_dir(&link).unwrap();
        assert!(stolen.join(PROJECT_FILE).is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
