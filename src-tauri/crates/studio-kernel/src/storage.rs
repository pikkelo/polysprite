//! Storage brokers (`projectData`, `variantData`, `me.data`, `exports`), file-type policy,
//! incremental quota accounting, Mark-of-the-Web (NTFS `Zone.Identifier`), and safe zip rebuilding.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::blobs::{BlobHandle, BlobStore};
use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::project::{
    atomic_write_bytes, clean_owner_segment, clean_variant_id, is_link, is_reserved_windows_name,
    retry_rename, unique_tmp_path,
};

pub const MB: u64 = 1024 * 1024;
pub const PROJECT_DATA_MAX_TOTAL: u64 = 1024 * MB; // 1 GiB
pub const PROJECT_DATA_MAX_FILE: u64 = 128 * MB;
pub const PROJECT_DATA_MAX_FILES: usize = 5_000;

pub const PLUGIN_DATA_MAX_TOTAL: u64 = 256 * MB;
pub const PLUGIN_DATA_MAX_FILE: u64 = 32 * MB;
pub const PLUGIN_DATA_MAX_FILES: usize = 2_000;

pub const EXPORTS_MAX_FILE: u64 = 512 * MB;

pub const ZONE_IDENTIFIER: &str = "[ZoneTransfer]\r\nZoneId=3\r\n";

// -------------------------------------------------------------------------------------------------
// File-type allowlist & denylist

pub const DATA_TYPES: &[&str] = &[
    // images and textures
    ".png", ".gif", ".webp", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".psd", ".ico",
    ".aseprite", ".ase", ".apng", ".avif", ".qoi", ".exr", ".hdr", ".dds", ".ktx", ".ktx2",
    ".basis", ".kra", ".ora", ".xcf",
    // 3D interchange & geometry (not .blend: can carry embedded scripts)
    ".gltf", ".bin", ".obj", ".mtl", ".fbx", ".bvh", ".dae", ".vox", ".ply", ".stl", ".usd",
    ".usda", ".usdc", ".usdz", ".3mf", ".abc", ".3ds", ".vrm",
    // text and structured data
    ".json", ".txt", ".csv", ".tsv", ".xml", ".yaml", ".yml", ".toml", ".md", ".log",
    // palettes and color tables
    ".gpl", ".pal", ".act", ".cube",
    // audio and video
    ".ogg", ".wav", ".mp3", ".flac", ".aif", ".aiff", ".opus", ".m4a", ".mp4", ".webm",
    // fonts
    ".ttf", ".otf", ".woff", ".woff2",
];

/// Web, script, and shader text files allowed loose in `projectData` / `variantData`.
pub const PROJECT_SCRIPT_TYPES: &[&str] = &[
    ".html", ".htm", ".css", ".js", ".mjs", ".svg", ".lua", ".glsl", ".wgsl", ".json", ".txt",
    ".md", ".toml", ".yaml", ".yml",
];

/// Loose files that MUST carry Windows Mark-of-the-Web (`ZoneId=3`) on disk.
pub const LOOSE_MARK_REQUIRED: &[&str] = &[".js", ".mjs", ".html", ".htm", ".svg", ".xml"];

pub const ARCHIVE_TYPES: &[&str] = &[".zip"];
pub const PRIVATE_TYPES: &[&str] = &[".dat"];

pub const WEB_TYPES: &[&str] = &[
    ".html",
    ".htm",
    ".css",
    ".js",
    ".mjs",
    ".wasm",
    ".svg",
    ".webmanifest",
];

pub const ENGINE_TYPES: &[&str] = &[
    ".gd",
    ".gdshader",
    ".tscn",
    ".tres",
    ".godot",
    ".import",
    ".cs",
    ".shader",
    ".hlsl",
    ".glsl",
    ".wgsl",
    ".cginc",
    ".anim",
    ".controller",
    ".mat",
    ".prefab",
    ".meta",
    ".asset",
    ".lua",
    ".script",
    ".go",
    ".collection",
    ".tilesource",
    ".atlas",
    ".tmx",
    ".tsx",
    ".ldtk",
    ".plist",
];

/// Strictly forbidden everywhere (loose files, archives, extra type lists).
pub const NEVER_TYPES: &[&str] = &[
    // programs, installers, packages
    ".exe",
    ".com",
    ".scr",
    ".pif",
    ".msi",
    ".msp",
    ".msix",
    ".msixbundle",
    ".appx",
    ".appxbundle",
    ".application",
    ".appref-ms",
    ".gadget",
    ".diagcab",
    ".cpl",
    ".msc",
    ".jar",
    ".jnlp",
    ".app",
    // native libraries & drivers
    ".dll",
    ".ocx",
    ".sys",
    ".drv",
    ".so",
    ".dylib",
    ".node",
    ".pyd",
    // host scripts
    ".bat",
    ".cmd",
    ".ps1",
    ".psm1",
    ".psd1",
    ".ps1xml",
    ".psc1",
    ".vb",
    ".vbs",
    ".vbe",
    ".jse",
    ".wsf",
    ".wsh",
    ".wsc",
    ".sct",
    ".hta",
    ".py",
    ".pyw",
    ".pyc",
    ".pyo",
    ".pyz",
    ".sh",
    // shortcuts & shell files
    ".lnk",
    ".url",
    ".website",
    ".scf",
    ".settingcontent-ms",
    ".library-ms",
    ".search-ms",
    ".searchconnector-ms",
    ".reg",
    ".inf",
    ".chm",
    // macro documents & add-ins
    ".docm",
    ".dotm",
    ".xlsm",
    ".xltm",
    ".xlam",
    ".xll",
    ".pptm",
    ".potm",
    ".ppsm",
    ".ppam",
    ".iqy",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Data,
    Archive,
    Private,
    Web,
    Engine,
    Never,
}

/// Lowercase final extension of `name` (`""` when none).
pub fn ext_of(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stripped = base.trim_matches('.');
    match stripped.rsplit_once('.') {
        Some((_, ext)) if !ext.is_empty() => format!(".{}", ext.to_ascii_lowercase()),
        _ => String::new(),
    }
}

pub fn is_never_type(name: &str) -> bool {
    let ext = ext_of(name);
    !ext.is_empty() && NEVER_TYPES.contains(&ext.as_str())
}

pub fn kind_of_with_extra(name: &str, extra_data_types: &HashSet<String>) -> FileKind {
    let ext = ext_of(name);
    let s = ext.as_str();
    if s.is_empty() || NEVER_TYPES.contains(&s) {
        return FileKind::Never;
    }
    if DATA_TYPES.contains(&s) || extra_data_types.contains(s) {
        return FileKind::Data;
    }
    if ARCHIVE_TYPES.contains(&s) {
        return FileKind::Archive;
    }
    if PRIVATE_TYPES.contains(&s) {
        return FileKind::Private;
    }
    if WEB_TYPES.contains(&s) {
        return FileKind::Web;
    }
    if ENGINE_TYPES.contains(&s) {
        return FileKind::Engine;
    }
    FileKind::Never
}

pub fn kind_of(name: &str) -> FileKind {
    kind_of_with_extra(name, &HashSet::new())
}

pub fn type_problem_with_extra(
    name: &str,
    allow_private: bool,
    allow_project_scripts: bool,
    in_zip: bool,
    extra_data_types: &HashSet<String>,
) -> Option<&'static str> {
    let ext = ext_of(name);
    if NEVER_TYPES.contains(&ext.as_str()) {
        return Some(
            "is a kind of file plugins never write (programs, scripts, shortcuts and installers)",
        );
    }
    let kind = kind_of_with_extra(name, extra_data_types);
    match kind {
        FileKind::Data => None,
        FileKind::Archive => {
            if in_zip {
                Some("is a zip inside a zip; plugins write only one level of zip")
            } else {
                None
            }
        }
        FileKind::Private => {
            if allow_private && !in_zip {
                None
            } else {
                Some("is a private cache file, only for a plugin's own data folder")
            }
        }
        FileKind::Web | FileKind::Engine => {
            if in_zip {
                None
            } else if allow_project_scripts && PROJECT_SCRIPT_TYPES.contains(&ext.as_str()) {
                None
            } else {
                Some("can only go inside a .zip or project data workspace")
            }
        }
        FileKind::Never => Some(
            "isn't an allowed file type (pictures, models, text and data, palettes, sound, fonts and zips)",
        ),
    }
}

pub fn type_problem(name: &str, allow_private: bool, allow_project_scripts: bool, in_zip: bool) -> Option<&'static str> {
    type_problem_with_extra(name, allow_private, allow_project_scripts, in_zip, &HashSet::new())
}

fn refuse(name: &str, why: &str) -> KernelError {
    KernelError::forbidden(format!("'{name}' {why}.")).with_field("name")
}

// -------------------------------------------------------------------------------------------------
// Zip entry checker & rebuilder (`rebuild_zip`)

pub fn zip_entry_problem_with_extra(
    name: &str,
    extra_data_types: &HashSet<String>,
) -> Option<&'static str> {
    if name.is_empty()
        || name.len() > 255
        || name.starts_with('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
    {
        return Some("isn't a name a zip can hold safely (folders with /, no .. or drive)");
    }
    let is_dir = name.ends_with('/');
    let trimmed = name.trim_end_matches('/');
    if trimmed.is_empty() {
        return Some("isn't a name a zip can hold safely (folders with /, no .. or drive)");
    }
    for seg in trimmed.split('/') {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.ends_with(['.', ' '])
            || is_reserved_windows_name(seg)
            || seg.chars().any(|c| (c as u32) < 0x20 || matches!(c, '\u{202a}'..='\u{202e}'))
        {
            return Some("isn't a name a zip can hold safely (folders with /, no .. or drive)");
        }
    }
    if is_dir {
        return None;
    }
    type_problem_with_extra(name, false, false, true, extra_data_types)
}

pub fn zip_entry_problem(name: &str) -> Option<&'static str> {
    zip_entry_problem_with_extra(name, &HashSet::new())
}

/// Validate all entry names in a zip; returns `true` if any entry is a web or engine file.
pub fn check_zip_entries_with_extra<'a>(
    names: impl IntoIterator<Item = &'a str>,
    extra_data_types: &HashSet<String>,
) -> KernelResult<bool> {
    let mut has_code = false;
    for n in names {
        if let Some(why) = zip_entry_problem_with_extra(n, extra_data_types) {
            let short: String = n.chars().take(120).collect();
            return Err(refuse(
                &short,
                &format!("can't go in a zip a plugin writes: it {why}"),
            ));
        }
        if matches!(
            kind_of_with_extra(n, extra_data_types),
            FileKind::Web | FileKind::Engine
        ) {
            has_code = true;
        }
    }
    Ok(has_code)
}

pub fn check_zip_entries<'a>(names: impl IntoIterator<Item = &'a str>) -> KernelResult<bool> {
    check_zip_entries_with_extra(names, &HashSet::new())
}

/// Verify that the local file header at `header_start` begins with `PK\x03\x04` and has exact filename bytes.
fn verify_local_header(archive_bytes: &[u8], header_start: u64, expected_name: &str) -> bool {
    let Ok(off) = usize::try_from(header_start) else {
        return false;
    };
    if off + 30 > archive_bytes.len() {
        return false;
    }
    if &archive_bytes[off..off + 4] != b"PK\x03\x04" {
        return false;
    }
    let name_len = u16::from_le_bytes([archive_bytes[off + 26], archive_bytes[off + 27]]) as usize;
    let name_end = off + 30 + name_len;
    if name_end > archive_bytes.len() {
        return false;
    }
    &archive_bytes[off + 30..name_end] == expected_name.as_bytes()
}

/// Rebuild a `.zip` from scratch using only verified entries.
/// Returns `(rebuilt_zip_bytes, contains_web_or_engine_files)`.
pub fn rebuild_zip_with_types(
    name: &str,
    data: &[u8],
    limit: u64,
    extra_data_types: &HashSet<String>,
) -> KernelResult<(Vec<u8>, bool)> {
    let mut archive = ZipArchive::new(Cursor::new(data))
        .map_err(|_| refuse(name, "isn't a zip file"))?;

    let count = archive.len();
    let mut seen_lower = HashSet::with_capacity(count);
    let mut declared_total: u64 = 0;
    let mut has_code = false;

    for idx in 0..count {
        let entry = archive
            .by_index_raw(idx)
            .map_err(|_| refuse(name, "isn't a zip file that reads back as it says"))?;
        if entry.encrypted() {
            return Err(refuse(name, "is password-protected"));
        }
        let raw_name = entry.name().to_string();
        if !verify_local_header(data, entry.header_start(), &raw_name) {
            return Err(refuse(name, "isn't a zip file that reads back as it says"));
        }
        let is_sym = entry.is_symlink()
            || entry
                .unix_mode()
                .map(|m| (m & 0o170000) == 0o120000)
                .unwrap_or(false);
        if is_sym {
            return Err(refuse(name, "contains a symbolic link"));
        }
        if !seen_lower.insert(raw_name.to_ascii_lowercase()) {
            return Err(refuse(name, "holds two files with the same name"));
        }
        if let Some(why) = zip_entry_problem_with_extra(&raw_name, extra_data_types) {
            return Err(refuse(
                &raw_name,
                &format!("can't go in a zip a plugin writes: it {why}"),
            ));
        }
        if matches!(
            kind_of_with_extra(&raw_name, extra_data_types),
            FileKind::Web | FileKind::Engine
        ) {
            has_code = true;
        }
        declared_total = declared_total.saturating_add(entry.size());
        if declared_total > limit {
            return Err(refuse(
                name,
                &format!("would unpack to more than {} MB", (limit / MB).max(1)),
            ));
        }
    }

    let mut out_buf = Cursor::new(Vec::new());
    let mut actual_total: u64 = 0;
    {
        let mut writer = ZipWriter::new(&mut out_buf);
        for idx in 0..count {
            let mut entry = archive
                .by_index(idx)
                .map_err(|_| refuse(name, "isn't a zip file that reads back as it says"))?;
            let entry_name = entry.name().to_string();
            let comp = match entry.compression() {
                CompressionMethod::Stored => CompressionMethod::Stored,
                _ => CompressionMethod::Deflated,
            };
            let mut opts = SimpleFileOptions::default().compression_method(comp);
            if let Some(dt) = entry.last_modified() {
                opts = opts.last_modified_time(dt);
            }
            if entry.is_dir() {
                writer
                    .add_directory(&entry_name, opts)
                    .map_err(|_| refuse(name, "couldn't be rebuilt safely"))?;
                continue;
            }
            let remaining = limit.saturating_sub(actual_total);
            let mut body = Vec::new();
            let read_n = entry
                .by_ref()
                .take(remaining.saturating_add(1))
                .read_to_end(&mut body)
                .map_err(|_| refuse(name, "isn't a zip file that reads back as it says"))?;
            actual_total = actual_total.saturating_add(read_n as u64);
            if actual_total > limit {
                return Err(refuse(
                    name,
                    &format!("would unpack to more than {} MB", (limit / MB).max(1)),
                ));
            }
            writer
                .start_file(&entry_name, opts)
                .map_err(|_| refuse(name, "couldn't be rebuilt safely"))?;
            writer
                .write_all(&body)
                .map_err(|_| refuse(name, "couldn't be rebuilt safely"))?;
        }
        writer
            .finish()
            .map_err(|_| refuse(name, "couldn't be rebuilt safely"))?;
    }
    Ok((out_buf.into_inner(), has_code))
}

pub fn rebuild_zip(name: &str, data: &[u8], limit: u64) -> KernelResult<(Vec<u8>, bool)> {
    rebuild_zip_with_types(name, data, limit, &HashSet::new())
}

// -------------------------------------------------------------------------------------------------
// Windows Mark-of-the-Web (NTFS `Zone.Identifier` ADS)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotwMode {
    /// Use the host OS behavior: write NTFS `:Zone.Identifier` on Windows.
    System,
    /// Simulate a non-NTFS drive (e.g. FAT/exFAT) where Zone.Identifier cannot be written.
    SimulateUnsupported,
}

/// Apply Windows Mark-of-the-Web (`ZoneId=3`) to `path`.
/// Returns `Ok(true)` if marked, `Ok(false)` if not supported on this filesystem/platform.
pub fn mark_of_the_web(path: &Path, mode: MotwMode) -> bool {
    if mode == MotwMode::SimulateUnsupported {
        return false;
    }
    #[cfg(windows)]
    {
        let mut ads = path.as_os_str().to_os_string();
        ads.push(":Zone.Identifier");
        let ads_path = PathBuf::from(ads);
        match File::create(&ads_path) {
            Ok(mut f) => f.write_all(ZONE_IDENTIFIER.as_bytes()).is_ok(),
            Err(_) => false,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

/// True when `name` requires Mark-of-the-Web (either loose script/web/xml or a zip holding web/engine files).
pub fn must_mark(name: &str, zip_has_code: bool) -> bool {
    if zip_has_code {
        return true;
    }
    let ext = ext_of(name);
    LOOSE_MARK_REQUIRED.contains(&ext.as_str())
}

fn write_marked(
    path: &Path,
    data: &[u8],
    must: bool,
    mode: MotwMode,
    what: &str,
    exclusive: bool,
) -> KernelResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| KernelError::from_io(&e, Some(parent), None))?;
    }
    let tmp = unique_tmp_path(path);
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(KernelError::from_io(&e, Some(path), None));
    }

    let marked = mark_of_the_web(&tmp, mode);
    let enforce_mark = cfg!(windows) || mode == MotwMode::SimulateUnsupported;
    if !marked && must && enforce_mark {
        let _ = fs::remove_file(&tmp);
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file");
        return Err(KernelError::forbidden(format!(
            "'{file_name}' can't be saved in {what}: Windows can't mark files there as downloaded (NTFS required)."
        ))
        .with_field("name"));
    }

    if exclusive {
        return publish_exclusive(&tmp, path);
    }
    if let Err(e) = retry_rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn publish_exclusive(staged: &Path, path: &Path) -> KernelResult<()> {
    // Publish a completed file and its mark as one directory entry on the same volume.
    let result = fs::hard_link(staged, path);
    let _ = fs::remove_file(staged);
    result.map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            KernelError::new(ErrorCode::Conflict, format!("'{name}' is already there. Choose another name."))
        } else {
            KernelError::from_io(&e, Some(path), None)
        }
    })
}

// -------------------------------------------------------------------------------------------------
// Broker with incremental `(total_bytes, file_count)` accounting

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FileStat {
    pub size: u64,
    pub modified: f64,
}

#[derive(Clone, Debug)]
struct UsageCache {
    total_bytes: u64,
    file_count: usize,
    sizes: HashMap<String, u64>,
}

/// Safe named file broker enforcing allowlists, path hygiene, MOTW, and incremental quotas.
#[derive(Debug)]
pub struct Broker {
    pub root: PathBuf,
    /// The folder the app itself made (the project folder, the data folder, the exports folder):
    /// every folder from here down to a file must be a real folder, never a link or junction.
    pub anchor: PathBuf,
    pub what: String,
    pub max_file: u64,
    pub max_total: Option<u64>,
    pub max_files: Option<usize>,
    pub flat: bool,
    pub allow_private: bool,
    pub allow_project_scripts: bool,
    pub mark_all: bool,
    pub mark_loose_scripts: bool,
    pub motw_mode: MotwMode,
    untyped_reads: bool,
    extra_data_types: HashSet<String>,
    usage_cache: Mutex<Option<UsageCache>>,
    scan_count: AtomicUsize,
}

impl Broker {
    pub(crate) fn packaged_files(folder: &Path) -> Self {
        let mut broker = Self::exports(folder).with_limits(32 * MB, None, None);
        broker.what = "plugin package".into();
        broker.flat = false;
        broker.untyped_reads = true;
        broker
    }

    /// `<project>/data/<owner>/` — 1 GiB total, 128 MiB/file, 5,000 files, web/script/shader text allowed with MOTW.
    pub fn project_data(project_dir: &Path, owner: &str) -> KernelResult<Self> {
        let owner_seg = clean_owner_segment(owner)?;
        Ok(Self {
            root: project_dir.join("data").join(owner_seg),
            anchor: project_dir.to_path_buf(),
            what: "project data".into(),
            max_file: PROJECT_DATA_MAX_FILE,
            max_total: Some(PROJECT_DATA_MAX_TOTAL),
            max_files: Some(PROJECT_DATA_MAX_FILES),
            flat: false,
            allow_private: true,
            allow_project_scripts: true,
            mark_all: false,
            mark_loose_scripts: true,
            motw_mode: MotwMode::System,
            untyped_reads: false,
            extra_data_types: HashSet::new(),
            usage_cache: Mutex::new(None),
            scan_count: AtomicUsize::new(0),
        })
    }

    /// `<project>/variants/<vid>/<owner>/` — only permitted on kinds with `uses_variants == true`.
    pub fn variant_data(
        project_dir: &Path,
        vid: &str,
        owner: &str,
        uses_variants: bool,
    ) -> KernelResult<Self> {
        if !uses_variants {
            return Err(KernelError::bad_request(
                "This project kind does not use variants.",
            ));
        }
        let clean_vid = clean_variant_id(vid)?;
        let owner_seg = clean_owner_segment(owner)?;
        Ok(Self {
            root: project_dir.join("variants").join(clean_vid).join(owner_seg),
            anchor: project_dir.to_path_buf(),
            what: "variant data".into(),
            max_file: PROJECT_DATA_MAX_FILE,
            max_total: Some(PROJECT_DATA_MAX_TOTAL),
            max_files: Some(PROJECT_DATA_MAX_FILES),
            flat: false,
            allow_private: true,
            allow_project_scripts: true,
            mark_all: false,
            mark_loose_scripts: true,
            motw_mode: MotwMode::System,
            untyped_reads: false,
            extra_data_types: HashSet::new(),
            usage_cache: Mutex::new(None),
            scan_count: AtomicUsize::new(0),
        })
    }

    /// `<data>/plugin-data/<plugin>/` (`me.data`) — 256 MiB total, 32 MiB/file, 2,000 files.
    pub fn plugin_data(data_dir: &Path, plugin: &str) -> KernelResult<Self> {
        let seg = clean_owner_segment(plugin)?;
        Ok(Self {
            root: data_dir.join("plugin-data").join(seg),
            anchor: data_dir.to_path_buf(),
            what: "plugin data".into(),
            max_file: PLUGIN_DATA_MAX_FILE,
            max_total: Some(PLUGIN_DATA_MAX_TOTAL),
            max_files: Some(PLUGIN_DATA_MAX_FILES),
            flat: false,
            allow_private: true,
            allow_project_scripts: false,
            mark_all: false,
            mark_loose_scripts: false,
            motw_mode: MotwMode::System,
            untyped_reads: false,
            extra_data_types: HashSet::new(),
            usage_cache: Mutex::new(None),
            scan_count: AtomicUsize::new(0),
        })
    }

    /// `<exports>/` — flat, 512 MiB/file, Mark-of-the-Web on all writes.
    pub fn exports(exports_dir: &Path) -> Self {
        Self {
            root: exports_dir.to_path_buf(),
            anchor: exports_dir.to_path_buf(),
            what: "exports".into(),
            max_file: EXPORTS_MAX_FILE,
            max_total: None,
            max_files: None,
            flat: true,
            allow_private: false,
            allow_project_scripts: false,
            mark_all: true,
            mark_loose_scripts: true,
            motw_mode: MotwMode::System,
            untyped_reads: false,
            extra_data_types: HashSet::new(),
            usage_cache: Mutex::new(None),
            scan_count: AtomicUsize::new(0),
        }
    }

    /// Allow additional domain-registered safe data extensions (never overlapping `NEVER_TYPES`).
    pub fn with_extra_data_types(
        mut self,
        exts: impl IntoIterator<Item = String>,
    ) -> KernelResult<Self> {
        for raw in exts {
            let norm = if raw.starts_with('.') {
                raw.to_ascii_lowercase()
            } else {
                format!(".{}", raw.to_ascii_lowercase())
            };
            if norm.len() < 2
                || !norm[1..].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                || NEVER_TYPES.contains(&norm.as_str())
            {
                return Err(KernelError::forbidden(format!(
                    "Extension '{raw}' cannot be added to allowed data types."
                )));
            }
            self.extra_data_types.insert(norm);
        }
        Ok(self)
    }

    pub fn with_motw_mode(mut self, mode: MotwMode) -> Self {
        self.motw_mode = mode;
        self
    }

    pub fn with_limits(
        mut self,
        max_file: u64,
        max_total: Option<u64>,
        max_files: Option<usize>,
    ) -> Self {
        self.max_file = max_file;
        self.max_total = max_total;
        self.max_files = max_files;
        self
    }

    pub fn scan_count(&self) -> usize {
        self.scan_count.load(Ordering::Relaxed)
    }

    pub fn invalidate_cache(&self) {
        *self.usage_cache.lock().unwrap() = None;
    }

    // -- names & paths ---------------------------------------------------------------------------

    fn bad_name(&self, name: &str, why: &str) -> KernelError {
        let short: String = name.chars().take(120).collect();
        KernelError::bad_request(format!("'{short}' {why}.")).with_field("name")
    }

    pub fn check_name(&self, name: &str) -> KernelResult<Vec<String>> {
        if !is_valid_broker_name(name) {
            return Err(self.bad_name(
                name,
                "isn't a file name a plugin can use: letters, digits, '.', '_' and '-', up to 4 folders deep joined by '/'",
            ));
        }
        let parts: Vec<String> = name.split('/').map(String::from).collect();
        if self.flat && parts.len() > 1 {
            return Err(self.bad_name(
                name,
                &format!("has a folder in it; {} take plain file names", self.what),
            ));
        }
        for p in &parts {
            if is_reserved_windows_name(p) || p.ends_with('.') {
                return Err(self.bad_name(name, "isn't a name Windows allows"));
            }
        }
        if !self.untyped_reads {
            if let Some(why) = type_problem_with_extra(
                name,
                self.allow_private,
                self.allow_project_scripts,
                false,
                &self.extra_data_types,
            ) {
                return Err(refuse(name, why));
            }
        }
        Ok(parts)
    }

    /// True when the root, or any folder between the anchor and it, is a link or junction.
    fn root_is_linked(&self) -> bool {
        if is_link(&self.anchor) {
            return true;
        }
        let Ok(below) = self.root.strip_prefix(&self.anchor) else {
            return true;
        };
        let mut here = self.anchor.clone();
        for part in below.components() {
            here.push(part);
            if is_link(&here) {
                return true;
            }
        }
        false
    }

    pub fn resolve_path(&self, name: &str) -> KernelResult<PathBuf> {
        let parts = self.check_name(name)?;
        if self.root_is_linked() {
            return Err(self.bad_name(name, "is in a linked folder"));
        }
        let mut here = self.root.clone();
        for p in parts {
            here.push(p);
            if is_link(&here) {
                return Err(self.bad_name(name, "goes through a link"));
            }
        }
        Ok(here)
    }

    // -- reading ---------------------------------------------------------------------------------

    pub fn list(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.root.is_dir() || self.root_is_linked() {
            return out;
        }
        self.walk_allowed(&self.root, "", &mut |rel, _path| {
            out.push(rel.to_string());
        });
        out.sort();
        out
    }

    fn walk_allowed(&self, dir: &Path, rel: &str, visit: &mut impl FnMut(&str, &Path)) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<(String, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().to_str()?.to_string();
                Some((n, e.path()))
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, p) in entries {
            if name.starts_with('.') || is_link(&p) {
                continue;
            }
            let cur = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            if p.is_dir() {
                if !self.flat {
                    self.walk_allowed(&p, &cur, visit);
                }
            } else if p.is_file() && self.check_name(&cur).is_ok() {
                visit(&cur, &p);
            }
        }
    }

    pub fn exists(&self, name: &str) -> KernelResult<bool> {
        Ok(self.resolve_path(name)?.is_file())
    }

    pub fn stat(&self, name: &str) -> KernelResult<FileStat> {
        let p = self.resolve_path(name)?;
        let meta = fs::metadata(&p).map_err(|_| {
            KernelError::not_found(format!("There's no file '{name}' in {}.", self.what))
                .with_field("name")
        })?;
        if !meta.is_file() {
            return Err(
                KernelError::not_found(format!("There's no file '{name}' in {}.", self.what))
                    .with_field("name"),
            );
        }
        let modified = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        Ok(FileStat {
            size: meta.len(),
            modified,
        })
    }

    pub fn read(&self, name: &str) -> KernelResult<Vec<u8>> {
        let p = self.resolve_path(name)?;
        let meta = fs::metadata(&p).map_err(|_| {
            KernelError::not_found(format!("There's no file '{name}' in {}.", self.what))
                .with_field("name")
        })?;
        if !meta.is_file() {
            return Err(
                KernelError::not_found(format!("There's no file '{name}' in {}.", self.what))
                    .with_field("name"),
            );
        }
        if meta.len() > self.max_file {
            return Err(self.bad_name(
                name,
                &format!("is bigger than {} MB", (self.max_file / MB).max(1)),
            ));
        }
        fs::read(&p).map_err(|e| KernelError::from_io(&e, Some(&p), None))
    }

    pub fn read_text(&self, name: &str) -> KernelResult<String> {
        let bytes = self.read(name)?;
        String::from_utf8(bytes).map_err(|_| self.bad_name(name, "isn't UTF-8 text"))
    }

    pub fn read_blob(&self, name: &str, blobs: &mut BlobStore) -> KernelResult<BlobHandle> {
        let bytes = self.read(name)?;
        blobs.insert(bytes)
    }

    // -- incremental usage & writing -------------------------------------------------------------

    fn ensure_usage_locked<'a>(&self, guard: &'a mut Option<UsageCache>) -> &'a mut UsageCache {
        if guard.is_none() {
            self.scan_count.fetch_add(1, Ordering::Relaxed);
            let mut total_bytes = 0u64;
            let mut sizes = HashMap::new();
            if self.root.is_dir() && !self.root_is_linked() {
                self.walk_allowed(&self.root, "", &mut |rel, p| {
                    if let Ok(meta) = fs::metadata(p) {
                        let len = meta.len();
                        total_bytes = total_bytes.saturating_add(len);
                        sizes.insert(rel.to_string(), len);
                    }
                });
            }
            let file_count = sizes.len();
            *guard = Some(UsageCache {
                total_bytes,
                file_count,
                sizes,
            });
        }
        guard.as_mut().unwrap()
    }

    pub fn usage(&self) -> (u64, usize) {
        let mut guard = self.usage_cache.lock().unwrap();
        let cache = self.ensure_usage_locked(&mut guard);
        (cache.total_bytes, cache.file_count)
    }

    pub fn write(&self, name: &str, data: &[u8]) -> KernelResult<String> {
        self.write_file(name, data, false)?;
        Ok(name.to_owned())
    }

    pub fn write_new(&self, name: &str, data: &[u8]) -> KernelResult<serde_json::Value> {
        let (path, bytes) = self.write_file(name, data, true)?;
        Ok(serde_json::json!({
            "file": name, "path": crate::project::to_posix_string(&path),
            "folder": crate::project::to_posix_string(&self.root), "bytes": bytes,
        }))
    }

    fn write_file(&self, name: &str, data: &[u8], exclusive: bool) -> KernelResult<(PathBuf, u64)> {
        if self.untyped_reads {
            return Err(KernelError::forbidden("Plugin package files are read-only."));
        }
        let p = self.resolve_path(name)?;
        if data.len() as u64 > self.max_file {
            return Err(self.bad_name(
                name,
                &format!("would be bigger than {} MB", (self.max_file / MB).max(1)),
            ));
        }
        if p.is_dir() {
            return Err(self.bad_name(name, "is a folder"));
        }

        let mut owned: Option<Vec<u8>> = None;
        let mut zip_has_code = false;
        if kind_of_with_extra(name, &self.extra_data_types) == FileKind::Archive {
            let (rebuilt, code) =
                rebuild_zip_with_types(name, data, self.max_file, &self.extra_data_types)?;
            if rebuilt.len() as u64 > self.max_file {
                return Err(self.bad_name(
                    name,
                    &format!("would be bigger than {} MB", (self.max_file / MB).max(1)),
                ));
            }
            owned = Some(rebuilt);
            zip_has_code = code;
        }
        let payload = owned.as_deref().unwrap_or(data);
        let new_len = payload.len() as u64;

        let mut guard = self.usage_cache.lock().unwrap();
        if self.max_total.is_some() || self.max_files.is_some() {
            let cache = self.ensure_usage_locked(&mut guard);
            let old_size = cache.sizes.get(name).copied();
            if let Some(max_files) = self.max_files {
                if old_size.is_none() && cache.file_count + 1 > max_files {
                    return Err(KernelError::bad_request(format!(
                        "{} already hold {max_files} files.",
                        self.what
                    )));
                }
            }
            if let Some(max_total) = self.max_total {
                let projected = cache
                    .total_bytes
                    .saturating_sub(old_size.unwrap_or(0))
                    .saturating_add(new_len);
                if projected > max_total {
                    return Err(KernelError::bad_request(format!(
                        "{} would come to more than {} MB.",
                        self.what,
                        (max_total / MB).max(1)
                    )));
                }
            }
        }

        let ext = ext_of(name);
        let loose_needs_mark =
            self.mark_loose_scripts && LOOSE_MARK_REQUIRED.contains(&ext.as_str());
        if self.mark_all || loose_needs_mark {
            let must = must_mark(name, zip_has_code);
            write_marked(&p, payload, must, self.motw_mode, &self.what, exclusive)?;
        } else if exclusive {
            let staged = unique_tmp_path(&p);
            atomic_write_bytes(&staged, payload)?;
            publish_exclusive(&staged, &p)?;
        } else {
            atomic_write_bytes(&p, payload)?;
        }

        if let Some(cache) = guard.as_mut() {
            if let Some(old) = cache.sizes.insert(name.to_string(), new_len) {
                cache.total_bytes = cache
                    .total_bytes
                    .saturating_sub(old)
                    .saturating_add(new_len);
            } else {
                cache.file_count += 1;
                cache.total_bytes = cache.total_bytes.saturating_add(new_len);
            }
        }
        Ok((p, new_len))
    }

    pub fn write_text(&self, name: &str, text: &str) -> KernelResult<String> {
        self.write(name, text.as_bytes())
    }

    pub fn write_blob(
        &self,
        name: &str,
        handle: &BlobHandle,
        blobs: &BlobStore,
    ) -> KernelResult<String> {
        let bytes = blobs.get_handle(handle)?;
        self.write(name, bytes)
    }

    pub fn delete(&self, name: &str) -> KernelResult<bool> {
        if self.untyped_reads {
            return Err(KernelError::forbidden("Plugin package files are read-only."));
        }
        let p = self.resolve_path(name)?;
        if !p.is_file() {
            return Ok(false);
        }
        let mut guard = self.usage_cache.lock().unwrap();
        let disk_size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        fs::remove_file(&p).map_err(|e| KernelError::from_io(&e, Some(&p), None))?;
        if let Some(cache) = guard.as_mut() {
            if let Some(old) = cache.sizes.remove(name) {
                cache.file_count = cache.file_count.saturating_sub(1);
                cache.total_bytes = cache.total_bytes.saturating_sub(old);
            } else {
                cache.total_bytes = cache.total_bytes.saturating_sub(disk_size);
            }
        }
        // Remove newly emptied directories inside `self.root`.
        let mut parent = p.parent();
        while let Some(dir) = parent {
            if dir == self.root || !dir.starts_with(&self.root) {
                break;
            }
            if fs::remove_dir(dir).is_err() {
                break;
            }
            parent = dir.parent();
        }
        Ok(true)
    }
}

/// One `Broker` per storage folder, so every write to a folder goes through one usage count and one
/// lock: the quota check and the write are atomic across callers, and the folder is scanned once.
/// The host keeps one cache for the app's lifetime. Drop entries when the files can change behind
/// the brokers' backs: `invalidate_under(<project>)` on project open, switch, undo and restore, and
/// `clear()` when plugins reload (their extra data types may change).
#[derive(Debug, Default)]
pub struct BrokerCache {
    brokers: Mutex<HashMap<PathBuf, Arc<Broker>>>,
}

impl BrokerCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// The cached broker for `make()`'s folder, made (and kept) on first use. `make` names the folder
    /// (a project and owner, a variant and owner, a plugin) and applies any extra data types.
    pub fn get_or_create(&self, make: impl FnOnce() -> KernelResult<Broker>) -> KernelResult<Arc<Broker>> {
        let made = make()?;
        let mut brokers = self.brokers.lock().unwrap_or_else(|e| e.into_inner());
        Ok(Arc::clone(brokers.entry(made.root.clone()).or_insert_with(|| Arc::new(made))))
    }

    /// Forget every broker for a folder under `prefix` (a project folder after it was opened, switched
    /// to, undone or restored).
    pub fn invalidate_under(&self, prefix: &Path) {
        let mut brokers = self.brokers.lock().unwrap_or_else(|e| e.into_inner());
        brokers.retain(|root, _| !root.starts_with(prefix));
    }

    pub fn clear(&self) {
        self.brokers.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// 1 to 4 `/`-separated segments, each `^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$`.
pub fn is_valid_broker_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let parts: Vec<&str> = name.split('/').collect();
    if parts.is_empty() || parts.len() > 4 {
        return false;
    }
    for part in parts {
        let b = part.as_bytes();
        if b.is_empty() || b.len() > 100 || !b[0].is_ascii_alphanumeric() {
            return false;
        }
        if !b
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ps_store_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut z = ZipWriter::new(&mut buf);
            for (name, body) in entries {
                z.start_file(*name, SimpleFileOptions::default()).unwrap();
                z.write_all(body).unwrap();
            }
            z.finish().unwrap();
        }
        buf.into_inner()
    }

    #[test]
    fn hostile_names_and_runnable_types_refused_everywhere() {
        let root = temp_dir("hostile");
        let proj = Broker::project_data(&root, "plugin:editor").unwrap();
        let plug = Broker::plugin_data(&root, "plugin:editor").unwrap();
        let exp = Broker::exports(&root.join("exports"));
        let mz = b"MZ\x90\x00\x03\x00";

        let never_names = [
            "payload.exe",
            "setup.msi",
            "go.bat",
            "run.cmd",
            "x.com",
            "s.ps1",
            "x.vbs",
            "x.jse",
            "x.wsf",
            "x.hta",
            "shortcut.lnk",
            "site.url",
            "screen.scr",
            "lib.dll",
            "x.cpl",
            "x.reg",
            "app.jar",
            "autorun.inf",
            "macro.docm",
            "sheet.xlsm",
            "deck.pptm",
            "script.py",
            "run.sh",
            "x.pyd",
            "a.png.exe",
            "image.png.bat",
            "doc.txt.lnk",
        ];
        for name in never_names {
            assert!(proj.write(name, mz).is_err(), "proj allowed {name}");
            assert!(plug.write(name, mz).is_err(), "plug allowed {name}");
            assert!(exp.write(name, mz).is_err(), "exp allowed {name}");
        }

        // Safe extension behind scary prefix stays data.
        assert_eq!(proj.write("a.exe.png", mz).unwrap(), "a.exe.png");

        // Reserved Windows device names, trailing dots/spaces, ADS, path escapes, hidden, RTLO, long names.
        for bad in [
            "CON.png",
            "NUL",
            "PRN.txt",
            "AUX.json",
            "COM1.png",
            "LPT1.bin",
            "a.png.",
            "a.png ",
            "dir./a.png",
            "name.png:evil.exe",
            "a.png::$DATA",
            "../escape.png",
            "sub/../x.png",
            "C:/abs.png",
            "/abs.png",
            ".hidden.png",
            "sub/.hidden.png",
            "photo\u{202e}gnp.exe",
            &format!("{}.png", "a".repeat(200)),
        ] {
            assert!(proj.write(bad, b"x").is_err(), "accepted bad name {bad:?}");
        }

        // Exports is flat; private cache `.dat` rejected in exports.
        assert!(exp.write("sub/x.png", b"x").is_err());
        assert!(exp.write("cache.dat", b"x").is_err());
        assert!(plug.write("cache.dat", b"x").is_ok());
        // Loose `.js` refused in `me.data` and `exports`.
        assert!(plug.write("app.js", b"1+1").is_err());
        assert!(exp.write("app.js", b"1+1").is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn project_data_allows_web_and_shader_files_with_motw_and_refuses_non_ntfs() {
        let root = temp_dir("motw");
        let proj = Broker::project_data(&root, "plugin:web").unwrap();

        for name in [
            "index.html",
            "app.js",
            "mod.mjs",
            "style.css",
            "icon.svg",
            "logic.lua",
            "fx.glsl",
            "fx.wgsl",
            "data.json",
            "notes.md",
            "cfg.toml",
            "cfg.yaml",
        ] {
            assert_eq!(proj.write(name, b"// ok").unwrap(), name);
        }

        #[cfg(windows)]
        {
            for marked in ["index.html", "app.js", "mod.mjs", "icon.svg"] {
                let ads = format!("{}:Zone.Identifier", proj.root.join(marked).display());
                let txt = fs::read_to_string(&ads).expect("Zone.Identifier ADS must exist on NTFS");
                assert!(txt.contains("ZoneId=3"), "missing ZoneId=3 on {marked}");
            }
        }

        // Simulate non-NTFS drive: loose script/html/svg/xml MUST be refused, leaving no file.
        let non_ntfs = Broker::project_data(&root, "plugin:web2")
            .unwrap()
            .with_motw_mode(MotwMode::SimulateUnsupported);
        for marked in ["a.js", "a.mjs", "a.html", "a.htm", "a.svg", "a.xml"] {
            let err = non_ntfs.write(marked, b"code").unwrap_err();
            assert_eq!(err.code, ErrorCode::Forbidden, "must refuse {marked}");
            assert!(!non_ntfs.root.join(marked).exists());
        }
        // Plain CSS/JSON/PNG still write without requiring MOTW in projectData.
        assert!(non_ntfs.write("plain.json", b"{}").is_ok());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn incremental_usage_avoids_per_write_directory_scans() {
        let root = temp_dir("inc");
        let broker = Broker::project_data(&root, "plugin:fast")
            .unwrap()
            .with_limits(1024, Some(2048), Some(10));

        for i in 0..8 {
            broker
                .write(&format!("f{i}.bin"), &vec![0u8; 100])
                .unwrap();
        }
        assert_eq!(broker.scan_count(), 1, "must scan directory only once");
        assert_eq!(broker.usage(), (800, 8));

        // Overwriting existing file adjusts bytes without incrementing count.
        broker.write("f0.bin", &vec![1u8; 250]).unwrap();
        assert_eq!(broker.usage(), (950, 8));
        assert_eq!(broker.scan_count(), 1);

        // Deleting decrements both bytes and count incrementally.
        assert!(broker.delete("f0.bin").unwrap());
        assert_eq!(broker.usage(), (700, 7));
        assert_eq!(broker.scan_count(), 1);

        // Exceeding max_total is refused cleanly without changing usage.
        broker.write("big1.bin", &vec![2u8; 800]).unwrap();
        assert_eq!(broker.usage(), (1500, 8));
        assert!(broker.write("big2.bin", &vec![3u8; 700]).is_err());
        assert_eq!(broker.usage(), (1500, 8));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn variant_broker_requires_uses_variants_and_integrates_with_blobs() {
        let root = temp_dir("variant_blob");
        assert!(Broker::variant_data(&root, "default", "plugin:a", false).is_err());
        let vb = Broker::variant_data(&root, "default", "plugin:a", true).unwrap();

        let mut blobs = BlobStore::new();
        let h = blobs.insert(b"binary payload".to_vec()).unwrap();
        vb.write_blob("mesh.bin", &h, &blobs).unwrap();
        let h2 = vb.read_blob("mesh.bin", &mut blobs).unwrap();
        assert_eq!(blobs.get_handle(&h2).unwrap(), b"binary payload");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn zip_rebuilder_rejects_hostile_archives_and_marks_web_zips() {
        let root = temp_dir("zip");
        let exp = Broker::exports(&root.join("exports"));

        // Runnable entry inside zip refused.
        let bad_zip = make_zip(&[("ok.txt", b"hi"), ("EVIL.EXE", b"mz")]);
        assert!(exp.write("bad.zip", &bad_zip).is_err());

        // Nested zip refused.
        let inner = make_zip(&[("a.png", b"png")]);
        let nested = make_zip(&[("inner.zip", &inner)]);
        assert!(exp.write("nested.zip", &nested).is_err());

        // Path escape entry refused.
        let esc = make_zip(&[("../escape.png", b"x")]);
        assert!(exp.write("esc.zip", &esc).is_err());

        // Tampered local file header rejected.
        let good = make_zip(&[("a.png", b"x")]);
        let mut tampered = good.clone();
        if let Some(pos) = tampered.windows(5).position(|w| w == b"a.png") {
            tampered[pos..pos + 5].copy_from_slice(b"b.pn\0");
        }
        assert!(rebuild_zip("t.zip", &tampered, EXPORTS_MAX_FILE).is_err());

        // Clean pure-data zip -> code=false; web/engine zip -> code=true + MOTW.
        let data_zip = make_zip(&[("a.png", b"png"), ("meta.json", b"{}")]);
        assert!(!rebuild_zip("d.zip", &data_zip, EXPORTS_MAX_FILE).unwrap().1);

        let web_zip = make_zip(&[("index.html", b"<b>hi</b>"), ("a.png", b"png")]);
        assert!(rebuild_zip("w.zip", &web_zip, EXPORTS_MAX_FILE).unwrap().1);
        exp.write("site.zip", &web_zip).unwrap();

        #[cfg(windows)]
        {
            let ads = format!("{}:Zone.Identifier", exp.root.join("site.zip").display());
            let txt = fs::read_to_string(&ads).expect("exports web zip must have MOTW");
            assert!(txt.contains("ZoneId=3"));
        }

        // Non-NTFS refuses web zip in exports.
        let exp_non_ntfs = Broker::exports(&root.join("exports2"))
            .with_motw_mode(MotwMode::SimulateUnsupported);
        assert_eq!(
            exp_non_ntfs.write("site.zip", &web_zip).unwrap_err().code,
            ErrorCode::Forbidden
        );
        assert!(exp_non_ntfs.write("data.zip", &data_zip).is_ok());

        // Case-insensitive duplicates, desktop.ini, symlink entry, and zip-bomb limit refused.
        let dup_zip = make_zip(&[("a.png", b"1"), ("A.PNG", b"2")]);
        assert!(rebuild_zip("dup.zip", &dup_zip, EXPORTS_MAX_FILE).is_err());

        let ini_zip = make_zip(&[("desktop.ini", b"[.ShellClassInfo]")]);
        assert!(rebuild_zip("ini.zip", &ini_zip, EXPORTS_MAX_FILE).is_err());

        let mut sym_buf = Cursor::new(Vec::new());
        {
            let mut z = ZipWriter::new(&mut sym_buf);
            z.add_symlink("link.png", "../../outside", SimpleFileOptions::default())
                .unwrap();
            z.finish().unwrap();
        }
        assert!(rebuild_zip("sym.zip", &sym_buf.into_inner(), EXPORTS_MAX_FILE).is_err());

        let bomb_zip = make_zip(&[("big.txt", &vec![b'x'; 2048])]);
        assert!(rebuild_zip("bomb.zip", &bomb_zip, 512).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn extra_data_types_allow_custom_safe_formats_but_never_runnables() {
        let root = temp_dir("extra_types");
        let b = Broker::project_data(&root, "plugin:custom")
            .unwrap()
            .with_extra_data_types(vec![".meshbin".into()])
            .unwrap();
        assert_eq!(b.write("asset.meshbin", b"mesh-bytes").unwrap(), "asset.meshbin");
        assert_eq!(b.read("asset.meshbin").unwrap(), b"mesh-bytes");

        // Trying to add a NEVER_TYPES extension is strictly forbidden.
        for bad in [".exe", "dll", ".bat", ".py", ".ps1", ".lnk"] {
            assert_eq!(
                Broker::project_data(&root, "plugin:custom")
                    .unwrap()
                    .with_extra_data_types(vec![bad.into()])
                    .unwrap_err()
                    .code,
                ErrorCode::Forbidden,
                "bad={bad}"
            );
        }

        // Delete prunes empty intermediate folders while keeping root intact.
        b.write("sub/deep/item.json", b"{}").unwrap();
        assert!(b.delete("sub/deep/item.json").unwrap());
        assert!(!b.root.join("sub").exists());
        assert!(b.root.is_dir());

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    fn junction(link: &Path, target: &Path) {
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J", &link.to_string_lossy(), &target.to_string_lossy()])
            .stdout(std::process::Stdio::null())
            .status()
            .expect("mklink");
        assert!(status.success(), "mklink /J failed");
    }

    #[cfg(windows)]
    #[test]
    fn links_above_the_storage_folder_are_refused() {
        let tmp = temp_dir("anchor_links");
        let outside = tmp.join("outside");
        fs::create_dir_all(&outside).unwrap();

        // <project>/data is a junction.
        let project = tmp.join("proj");
        fs::create_dir_all(&project).unwrap();
        junction(&project.join("data"), &outside);
        let b = Broker::project_data(&project, "plugin:demo").unwrap();
        assert!(b.write("a.txt", b"x").is_err());
        assert!(b.read("a.txt").is_err());
        assert!(b.list().is_empty());

        // <project>/variants/<vid> is a junction.
        let project2 = tmp.join("proj2");
        fs::create_dir_all(project2.join("variants")).unwrap();
        junction(&project2.join("variants").join("v1"), &outside);
        let b = Broker::variant_data(&project2, "v1", "plugin:demo", true).unwrap();
        assert!(b.write("a.txt", b"x").is_err());

        // <data>/plugin-data is a junction.
        let data = tmp.join("data");
        fs::create_dir_all(&data).unwrap();
        junction(&data.join("plugin-data"), &outside);
        let b = Broker::plugin_data(&data, "demo").unwrap();
        assert!(b.write("a.txt", b"x").is_err());

        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0, "a write went through a link");
        for link in [project.join("data"), project2.join("variants").join("v1"), data.join("plugin-data")] {
            let _ = fs::remove_dir(&link);
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cached_brokers_share_one_count_and_one_quota() {
        let tmp = temp_dir("broker_cache");
        let cache = BrokerCache::new();
        let make = || -> KernelResult<Broker> {
            Ok(Broker::project_data(&tmp, "plugin:demo")?.with_limits(1024, Some(10), Some(100)))
        };
        let a = cache.get_or_create(make).unwrap();
        let b = cache.get_or_create(make).unwrap();
        assert!(Arc::ptr_eq(&a, &b), "two callers got two brokers for one folder");

        // Twenty writers race for a 10-byte quota: exactly ten one-byte files land.
        let handles: Vec<_> = (0..20)
            .map(|i| {
                let cache_b = cache.get_or_create(make).unwrap();
                std::thread::spawn(move || cache_b.write(&format!("f{i}.txt"), b"x").is_ok())
            })
            .collect();
        let ok = handles.into_iter().map(|h| h.join().unwrap()).filter(|ok| *ok).count();
        assert_eq!(ok, 10);
        assert_eq!(a.usage(), (10, 10));
        assert_eq!(a.scan_count(), 1, "the folder was scanned more than once");

        // Opening a project again drops its brokers; other folders' brokers stay.
        let elsewhere = temp_dir("broker_cache_other");
        let other = cache.get_or_create(|| Broker::plugin_data(&elsewhere, "demo")).unwrap();
        cache.invalidate_under(&tmp);
        let c = cache.get_or_create(make).unwrap();
        assert!(!Arc::ptr_eq(&a, &c));
        let o2 = cache.get_or_create(|| Broker::plugin_data(&elsewhere, "demo")).unwrap();
        assert!(Arc::ptr_eq(&other, &o2));
        let _ = fs::remove_dir_all(&elsewhere);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn where_marking_fails_a_plugins_code_never_reaches_exports() {
        // On a FAT, exFAT or network
        // drive plain data is saved unmarked, but an export holding engine code is refused and leaves nothing.
        let root = temp_dir("zip_unmarkable");
        let exports = root.join("exports");
        let exp = Broker::exports(&exports).with_motw_mode(MotwMode::SimulateUnsupported);
        let notes = make_zip(&[("a.png", b"png"), ("notes.json", b"{}")]);
        exp.write("first.zip", &notes).unwrap();
        let code = make_zip(&[("a.png", b"png"), ("scripts/player.gd", b"extends Node")]);
        let refused = exp.write("second.zip", &code).unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
        assert!(refused.message.contains("can't"), "{}", refused.message);
        let left: Vec<_> = fs::read_dir(&exports).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("first.zip")], "only the first export, and no temp file");
        let _ = fs::remove_dir_all(&root);
    }
}
