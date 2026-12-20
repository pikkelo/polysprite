//! Sandboxed plugin ONNX runner (`POST /onnx/run` and `POST /onnx/generate`).
//!
//! Shares the worker's single ONNX Runtime environment (`ort_env::ensure_ort_env`) and
//! session builder (`ort_env::make_session`). A model runs on the best backend it may use (a vendor
//! runtime's GPU, WebGPU, the CPU); one that fails to load or run moves to the next.
//! Enforces strict path containment, symlink rejection, pre-load protobuf `external_data`
//! inspection, and 512 MB tensor payload caps.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use half::f16;
use ort::session::{RunOptions, Session, SessionInputValue, SessionInputs};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use serde::Deserialize;

use super::ort_env::{self, Backend};
use super::sd_ffi::LiveProgress;

/// Hard cap on total decoded input tensor bytes and total output tensor bytes per call.
pub const MAX_TENSOR_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of plugin ONNX sessions kept warm in memory at once.
const MAX_CACHED_SESSIONS: usize = 2;

static PLUGIN_SESSIONS: Mutex<Vec<(PathBuf, Backend, Session)>> = Mutex::new(Vec::new());
/// GPU backends that failed for a model (to load or to run) while a later backend worked: not tried again for that
/// model while the worker lives.
static FAILED_BACKENDS: Mutex<Vec<(PathBuf, Backend)>> = Mutex::new(Vec::new());
static MODELS_ROOT_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);
static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct OnnxError {
    pub status: u16,
    pub message: String,
}

impl OnnxError {
    pub fn bad_req(msg: impl Into<String>) -> Self {
        Self { status: 400, message: msg.into() }
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self { status: 500, message: msg.into() }
    }
}

#[derive(Deserialize)]
pub struct TensorJson {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_b64: String,
}

#[derive(Deserialize)]
pub struct OnnxRunJson {
    pub model_path: String,
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default)]
    pub inputs: HashMap<String, TensorJson>,
}

#[derive(Deserialize)]
pub struct OnnxGenJson {
    pub model_path: String,
    #[serde(default = "default_device")]
    pub device: String,
    pub prompt_ids: Vec<i64>,
    #[serde(default)]
    pub eos_token_ids: Vec<i64>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub rep_penalty: f32,
    #[serde(default = "default_seed")]
    pub seed: i64,
}

fn default_device() -> String { "auto".to_string() }
fn default_max_tokens() -> usize { 420 }
fn default_temperature() -> f32 { 0.75 }
fn default_top_p() -> f32 { 0.9 }
fn default_rep_penalty() -> f32 { 1.08 }
fn default_seed() -> i64 { -1 }

/// Drop all cached plugin ONNX sessions and the loaded model accelerator. Returns whether any was loaded.
pub fn unload_sessions() -> bool {
    let mut guard = PLUGIN_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    let had = !guard.is_empty();
    guard.clear();
    super::accel::unload() || had
}

pub fn sessions_loaded() -> bool {
    super::accel::loaded()
        || PLUGIN_SESSIONS
            .try_lock()
            .map(|g| !g.is_empty())
            .unwrap_or(true)
}

/// Human-readable detail for `/health` `loaded["onnx_plugin"]` (e.g. `"tiny_lm"`).
pub fn loaded_detail() -> Option<String> {
    let guard = PLUGIN_SESSIONS.try_lock().ok()?;
    if guard.is_empty() {
        return None;
    }
    let names: Vec<String> = guard
        .iter()
        .map(|(p, _, _)| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string()
        })
        .collect();
    Some(names.join(", "))
}

/// Update the live models-root override (forwarded by `InferClient` when settings change).
pub fn set_models_root_override(dir: Option<PathBuf>) {
    let mut guard = MODELS_ROOT_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = dir.filter(|p| !p.as_os_str().is_empty());
}

fn live_models_root() -> Option<PathBuf> {
    if let Ok(g) = MODELS_ROOT_OVERRIDE.lock() {
        if let Some(ref p) = *g {
            return Some(p.clone());
        }
    }
    non_empty_env("POLYSPRITE_MODELS_ROOT")
}

pub fn uses_gpu(device: &str) -> bool {
    !std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|s| s.trim() == "-1")
        && matches!(device.trim().to_ascii_lowercase().as_str(), "" | "auto" | "gpu" | "webgpu")
}

fn non_empty_env(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn discover_data_dir() -> PathBuf {
    if let Some(d) = non_empty_env("POLYSPRITE_DATA_DIR") {
        return d;
    }
    if let Some(r) = non_empty_env("POLYSPRITE_ROOT") {
        return r.join("data");
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("data")
}

fn discover_models_dir(data_dir: &Path) -> PathBuf {
    if let Some(mr) = live_models_root() {
        let is_models_leaf = mr
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("models"))
            .unwrap_or(false);
        if is_models_leaf
            || (mr.join("plugins").is_dir() && !mr.join("models").join("plugins").is_dir())
        {
            return mr;
        }
        return mr.join("models");
    }
    data_dir.join("models")
}

fn allowed_canonical_roots(data_dir: &Path, models_dir: &Path) -> Vec<PathBuf> {
    let mut raw_roots: Vec<PathBuf> = Vec::new();
    raw_roots.push(models_dir.join("plugins"));
    if let Some(mr) = live_models_root() {
        raw_roots.push(mr.join("plugins"));
        raw_roots.push(mr.join("models").join("plugins"));
    }
    raw_roots.push(data_dir.join("models").join("plugins"));
    if let Some(pmd) = non_empty_env("POLYSPRITE_PLUGIN_MODELS_DIR") {
        raw_roots.push(pmd);
    }
    raw_roots.push(data_dir.join("plugin-data"));

    let mut out: Vec<PathBuf> = Vec::new();
    for r in raw_roots {
        if let Ok(canon) = fs::canonicalize(&r) {
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
    }
    out
}

/// Resolve and validate a plugin ONNX model path:
/// - Expands `@models/<rel>` (preferring `POLYSPRITE_PLUGIN_MODELS_DIR` when `<rel>` starts with `plugins/`).
/// - Rejects UNC/device prefixes, `..` traversal, `:` in relative segments, and symlinks.
/// - Confirms the canonical path lies inside an allowed plugin model or plugin-data root.
pub fn resolve_model_path(raw: &str) -> Result<PathBuf, OnnxError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(OnnxError::bad_req("Invalid empty model_path."));
    }
    if trimmed.starts_with("\\\\") || trimmed.starts_with("//") {
        return Err(OnnxError::bad_req("UNC or network paths are not allowed for ONNX models."));
    }

    let data_dir = discover_data_dir();
    let models_dir = discover_models_dir(&data_dir);
    let plugin_models_dir = non_empty_env("POLYSPRITE_PLUGIN_MODELS_DIR");

    let candidate = if let Some(rel) = trimmed
        .strip_prefix("@models/")
        .or_else(|| trimmed.strip_prefix("@models\\"))
    {
        if rel.is_empty()
            || rel.starts_with('/')
            || rel.starts_with('\\')
            || rel.contains(':')
            || rel.contains('\0')
        {
            return Err(OnnxError::bad_req("Invalid @models relative path."));
        }
        let mut parts: Vec<&str> = Vec::new();
        for seg in rel.split(['/', '\\']) {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." || seg.contains(':') {
                return Err(OnnxError::bad_req("Path traversal is not allowed in model_path."));
            }
            parts.push(seg);
        }
        if parts.is_empty() {
            return Err(OnnxError::bad_req("Invalid @models path."));
        }
        if parts[0].eq_ignore_ascii_case("plugins") && parts.len() >= 2 {
            let mut sub = PathBuf::new();
            for s in &parts[1..] {
                sub.push(s);
            }
            if let Some(pmd) = &plugin_models_dir {
                pmd.join(sub)
            } else {
                models_dir.join("plugins").join(sub)
            }
        } else {
            let mut sub = PathBuf::new();
            for s in &parts {
                sub.push(s);
            }
            models_dir.join(sub)
        }
    } else {
        let p = Path::new(trimmed);
        if !p.is_absolute() {
            return Err(OnnxError::bad_req(
                "model_path must start with @models/ or be an absolute path inside plugin models.",
            ));
        }
        for c in p.components() {
            if matches!(c, Component::ParentDir) {
                return Err(OnnxError::bad_req("Path traversal is not allowed in model_path."));
            }
        }
        p.to_path_buf()
    };

    let meta = fs::symlink_metadata(&candidate).map_err(|_| {
        OnnxError::bad_req(format!("ONNX model file not found: {}", trimmed))
    })?;
    if meta.file_type().is_symlink() {
        return Err(OnnxError::bad_req("Symlinked ONNX model files are not allowed."));
    }
    if !meta.is_file() {
        return Err(OnnxError::bad_req("ONNX model path must be a regular file."));
    }

    let canon = fs::canonicalize(&candidate).map_err(|e| {
        OnnxError::bad_req(format!("Cannot resolve ONNX model path: {}", e))
    })?;
    let roots = allowed_canonical_roots(&data_dir, &models_dir);
    let matched_root = roots.iter().find(|r| canon.starts_with(r)).cloned().ok_or_else(|| {
        OnnxError::bad_req("ONNX model path is outside allowed plugin model directories.")
    })?;

    // Reject symlinks on any intermediate directory between the allowed root and the target file.
    let mut cur = candidate.as_path();
    loop {
        let cur_meta = fs::symlink_metadata(cur).map_err(|e| {
            OnnxError::bad_req(format!("Cannot inspect path component: {}", e))
        })?;
        if cur_meta.file_type().is_symlink() {
            return Err(OnnxError::bad_req("Symlinked directory in ONNX model path is not allowed."));
        }
        if let Ok(cur_canon) = fs::canonicalize(cur) {
            if cur_canon == matched_root {
                break;
            }
        }
        match cur.parent() {
            Some(parent) if parent != cur => cur = parent,
            _ => break,
        }
    }

    Ok(canon)
}

// --- Pre-load ONNX protobuf wire-format scanner (`external_data` guard) ---

pub(crate) fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val: u64 = 0;
    let mut shift: u32 = 0;
    for _ in 0..10 {
        if *pos >= buf.len() {
            return Err("truncated protobuf varint".to_string());
        }
        let b = buf[*pos];
        *pos += 1;
        if shift == 63 && b > 1 {
            return Err("overflow in protobuf varint".to_string());
        }
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err("overflow in protobuf varint".to_string())
}

pub(crate) enum PbField<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Other,
}

pub(crate) fn next_pb_field<'a>(buf: &'a [u8], pos: &mut usize) -> Result<Option<(u32, PbField<'a>)>, String> {
    if *pos >= buf.len() {
        return Ok(None);
    }
    let tag = read_varint(buf, pos)?;
    if tag > u32::MAX.into() {
        return Err("invalid protobuf tag".to_string());
    }
    let field_num = (tag >> 3) as u32;
    let wire_type = (tag & 0x7) as u8;
    if field_num == 0 {
        return Err("invalid protobuf field number 0".to_string());
    }
    match wire_type {
        0 => Ok(Some((field_num, PbField::Varint(read_varint(buf, pos)?)))),
        1 => {
            if buf.len() - *pos < 8 {
                return Err("truncated protobuf fixed64".to_string());
            }
            *pos += 8;
            Ok(Some((field_num, PbField::Other)))
        }
        2 => {
            let len = usize::try_from(read_varint(buf, pos)?).map_err(|_| "protobuf length overflow")?;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| "protobuf length overflow".to_string())?;
            if end > buf.len() {
                return Err("truncated protobuf length-delimited field".to_string());
            }
            let slice = &buf[*pos..end];
            *pos = end;
            Ok(Some((field_num, PbField::Bytes(slice))))
        }
        5 => {
            if buf.len() - *pos < 4 {
                return Err("truncated protobuf fixed32".to_string());
            }
            *pos += 4;
            Ok(Some((field_num, PbField::Other)))
        }
        _ => Err(format!("unsupported protobuf wire type {}", wire_type)),
    }
}

fn parse_string_string_entry(buf: &[u8]) -> Result<(&str, &str), String> {
    let mut pos = 0;
    let (mut key, mut val) = (None, None);
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        let slot = match field {
            1 => &mut key,
            2 => &mut val,
            _ => continue,
        };
        let PbField::Bytes(b) = value else {
            return Err("invalid ONNX external_data entry".into());
        };
        if slot.replace(std::str::from_utf8(b).map_err(|_| "invalid utf-8 in external_data")?).is_some() {
            return Err("duplicate field in ONNX external_data entry".into());
        }
    }
    Ok((key.ok_or("missing external_data key")?, val.ok_or("missing external_data value")?))
}

// Open the canonical directory without following replacement links in any component.
#[cfg(unix)]
fn open_model_file(dir: &Path, name: &std::ffi::OsStr) -> io::Result<fs::File> {
    use rustix::fs::{openat, Mode, OFlags};
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut parent = fs::File::open("/")?;
    for component in dir.components() {
        if let Component::Normal(part) = component {
            parent = openat(&parent, part, flags | OFlags::DIRECTORY, Mode::empty())?.into();
        }
    }
    Ok(openat(&parent, name, flags | OFlags::NONBLOCK, Mode::empty())?.into())
}

#[cfg(windows)]
fn open_model_file(dir: &Path, name: &std::ffi::OsStr) -> io::Result<fs::File> {
    use std::ffi::OsString;
    use std::os::windows::{ffi::OsStringExt, fs::{MetadataExt, OpenOptionsExt}, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        GetFinalPathNameByHandleW, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
    };

    let file = fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(dir.join(name))?;
    if file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::other("linked ONNX file"));
    }
    // Verify the object that was opened. A parent junction might change between path lookup and open.
    let mut path = vec![0u16; 256];
    loop {
        // The file owns a live handle and path is writable for the supplied number of u16 elements.
        let n = unsafe { GetFinalPathNameByHandleW(file.as_raw_handle(), path.as_mut_ptr(), path.len() as u32, 0) };
        if n == 0 {
            return Err(io::Error::last_os_error());
        }
        if (n as usize) < path.len() {
            let actual = PathBuf::from(OsString::from_wide(&path[..n as usize]));
            if actual.parent() != Some(dir) {
                return Err(io::Error::other("ONNX file is outside its model directory"));
            }
            return Ok(file);
        }
        path.resize(n as usize + 1, 0);
    }
}

fn open_regular_file(dir: &Path, name: &std::ffi::OsStr) -> io::Result<(fs::File, usize)> {
    let f = open_model_file(dir, name)?;
    let meta = f.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::other("expected a regular file"));
    }
    Ok((f, usize::try_from(meta.len()).map_err(io::Error::other)?))
}

/// A checked model file, mapped read-only instead of copied onto the heap: ORT makes its own copy while
/// the session is created, and mapped pages can be dropped by the OS. On Windows the open handle denies
/// writing, renaming and deleting, so ORT reads the bytes that were checked. On Unix a process that can
/// write the models folder could still change them; it controls the model in any case.
#[derive(Debug)]
pub(crate) struct MappedFile {
    map: Option<memmap2::Mmap>,
    _file: fs::File,
}

impl MappedFile {
    fn open(dir: &Path, name: &std::ffi::OsStr) -> io::Result<Self> {
        let (file, len) = open_regular_file(dir, name)?;
        // An empty file can't be mapped.
        // SAFETY: the map is read-only and never outlives the open handle kept beside it (see above).
        let map = if len == 0 { None } else { Some(unsafe { memmap2::Mmap::map(&file)? }) };
        Ok(Self { map, _file: file })
    }
}

impl std::ops::Deref for MappedFile {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.map.as_deref().unwrap_or(&[])
    }
}

fn read_weights(dir: &Path, name: &str) -> Result<MappedFile, String> {
    MappedFile::open(dir, name.as_ref()).map_err(|e| format!("Cannot read ONNX weights {:?}: {}", name, e))
}

struct ExternalData<'a> {
    dir: &'a Path,
    files: HashMap<String, MappedFile>,
}

fn scan_tensor_proto(buf: &[u8], external: &mut ExternalData<'_>) -> Result<(), String> {
    let mut pos = 0;
    let mut data_location = None;
    let mut entries = HashMap::new();
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        match (field, value) {
            (14, PbField::Varint(v)) if data_location.replace(v).is_none() && v <= 1 => {}
            (13, PbField::Bytes(entry)) => {
                let (k, v) = parse_string_string_entry(entry)?;
                if !matches!(k, "location" | "offset" | "length" | "checksum") || entries.insert(k, v).is_some() {
                    return Err("Unsupported or repeated ONNX external_data key".into());
                }
            }
            (13 | 14, _) => return Err("Invalid ONNX external_data metadata".into()),
            _ => {}
        }
    }
    if data_location != Some(1) {
        return if entries.is_empty() { Ok(()) } else { Err("Unexpected ONNX external_data metadata".into()) };
    }
    let loc = *entries.get("location").ok_or("Missing ONNX external_data location")?;
    if loc.is_empty() || loc == "." || loc.contains("..") || loc.contains(['/', '\\', ':', '\0']) {
        return Err(format!("Disallowed ONNX external_data location: {:?}", loc));
    }
    let file = match external.files.entry(loc.to_owned()) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            e.insert(read_weights(external.dir, loc)?)
        }
    };
    let get_size = |key| -> Result<usize, String> {
        entries.get(key).map_or(Ok(0), |v| v.parse::<usize>().map_err(|_| format!("Invalid ONNX tensor {}", key)))
    };
    let offset = get_size("offset")?;
    let length = get_size("length")?;
    if offset > file.len() || length > file.len() - offset {
        return Err("ONNX external tensor exceeds its weights file".into());
    }
    Ok(())
}

fn scan_sparse_tensor_proto(buf: &[u8], external: &mut ExternalData<'_>) -> Result<(), String> {
    let mut pos = 0;
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        if let (1 | 2, PbField::Bytes(t)) = (field, value) {
            scan_tensor_proto(t, external)?;
        }
    }
    Ok(())
}

fn scan_attribute_proto(
    buf: &[u8],
    external: &mut ExternalData<'_>,
    depth: usize,
) -> Result<(), String> {
    if depth > 8 {
        return Err("ONNX subgraph nesting depth exceeded".to_string());
    }
    let mut pos = 0;
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        if let PbField::Bytes(b) = value {
            match field {
                5 | 10 => scan_tensor_proto(b, external)?,
                6 | 11 => scan_graph_proto(b, external, depth + 1)?,
                22 | 23 => scan_sparse_tensor_proto(b, external)?,
                _ => {}
            }
        }
    }
    Ok(())
}

fn scan_node_proto(
    buf: &[u8],
    external: &mut ExternalData<'_>,
    depth: usize,
) -> Result<(), String> {
    let mut pos = 0;
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        if let (5, PbField::Bytes(attr)) = (field, value) {
            scan_attribute_proto(attr, external, depth)?;
        }
    }
    Ok(())
}

fn scan_graph_proto(
    buf: &[u8],
    external: &mut ExternalData<'_>,
    depth: usize,
) -> Result<(), String> {
    let mut pos = 0;
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        if let PbField::Bytes(b) = value {
            match field {
                1 => scan_node_proto(b, external, depth)?,
                5 => scan_tensor_proto(b, external)?,
                15 => scan_sparse_tensor_proto(b, external)?,
                _ => {}
            }
        }
    }
    Ok(())
}

fn read_external_data(bytes: &[u8], canon_dir: &Path) -> Result<HashMap<String, MappedFile>, String> {
    let mut external = ExternalData { dir: canon_dir, files: HashMap::new() };
    let mut pos = 0;
    while let Some((field, value)) = next_pb_field(bytes, &mut pos)? {
        let PbField::Bytes(message) = value else { continue };
        match field {
            7 => scan_graph_proto(message, &mut external, 0)?,
            // ModelProto.training_info (20): TrainingInfoProto has an initialization and an algorithm graph.
            // Field 14 is metadata_props (plain key/value strings), which holds no tensors.
            20 => {
                let mut p = 0;
                while let Some((part, value)) = next_pb_field(message, &mut p)? {
                    if let (1 | 2, PbField::Bytes(graph)) = (part, value) {
                        scan_graph_proto(graph, &mut external, 0)?;
                    }
                }
            }
            // Model-local functions carry nodes and default attribute values.
            25 => {
                let mut p = 0;
                while let Some((part, value)) = next_pb_field(message, &mut p)? {
                    match (part, value) {
                        (7, PbField::Bytes(node)) => scan_node_proto(node, &mut external, 0)?,
                        (11, PbField::Bytes(attr)) => scan_attribute_proto(attr, &mut external, 0)?,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(external.files)
}

pub(crate) struct OnnxModel {
    pub bytes: MappedFile,
    pub sidecars: HashMap<String, MappedFile>,
}

impl OnnxModel {
    /// The caller supplies the already resolved model directory. Never reopen it by a new canonical name.
    pub fn read(path: &Path) -> Result<Self, String> {
        let dir = path.parent().ok_or("Missing ONNX model directory")?;
        let name = path.file_name().ok_or("Missing ONNX model filename")?;
        let bytes = MappedFile::open(dir, name).map_err(|e| format!("Open ONNX model: {}", e))?;
        if bytes.len() > i32::MAX as usize {
            return Err("ONNX protobuf exceeds the 2 GiB model size limit".into());
        }
        let sidecars = read_external_data(&bytes, dir)?;
        Ok(Self { bytes, sidecars })
    }

    /// Hand ORT the checked weights files by name. ORT reads them while the session is created, so the
    /// maps only have to outlive the builder's commit.
    pub fn add_external_weights(&self, builder: &mut ort::session::builder::SessionBuilder) -> Result<(), String> {
        use ort::AsPointer;
        if self.sidecars.is_empty() {
            return Ok(());
        }
        let mut names = Vec::with_capacity(self.sidecars.len());
        let mut buffers = Vec::with_capacity(self.sidecars.len());
        let mut lengths = Vec::with_capacity(self.sidecars.len());
        for (name, file) in &self.sidecars {
            #[cfg(windows)]
            let os_name: Vec<ort::sys::os_char> = name.encode_utf16().chain([0]).collect();
            #[cfg(not(windows))]
            let os_name: Vec<ort::sys::os_char> = name.bytes().map(|b| b as ort::sys::os_char).chain([0]).collect();
            names.push(os_name);
            buffers.push(file.as_ptr().cast_mut().cast::<std::ffi::c_char>());
            lengths.push(file.len());
        }
        let name_ptrs: Vec<*const ort::sys::os_char> = names.iter().map(|n| n.as_ptr()).collect();
        // SAFETY: every array has one entry per file and outlives the call; checked names hold no NUL. ORT only
        // reads the buffers, and `self` keeps them mapped until the caller has committed the session.
        let status = unsafe {
            (ort::api().AddExternalInitializersFromMemory)(
                builder.ptr_mut(),
                name_ptrs.as_ptr(),
                buffers.as_ptr(),
                lengths.as_ptr(),
                name_ptrs.len(),
            )
        };
        // SAFETY: the status was just returned by the ORT API.
        unsafe { ort::error::Error::result_from_status(status) }.map_err(|e| format!("load external ONNX weights: {}", e))
    }
}

// --- Session management ---

fn model_name(canon_path: &Path) -> &str {
    canon_path.file_name().and_then(|s| s.to_str()).unwrap_or("model")
}

/// The backends a request may use, best first. `cpu` keeps the model on the CPU, `webgpu` skips a vendor runtime,
/// `auto` and `gpu` take the best one there is. Backends that failed for the model, before or earlier in this call
/// (`skip`), are left out; the CPU is always last.
fn candidate_backends(env: &ort::environment::Environment, canon_path: &Path, device: &str, skip: &[Backend]) -> Vec<Backend> {
    let no_gpu = std::env::var("CUDA_VISIBLE_DEVICES").map(|v| v.trim() == "-1").unwrap_or(false);
    let mut list = match device.trim().to_ascii_lowercase().as_str() {
        _ if no_gpu => vec![Backend::Cpu],
        "" | "auto" | "gpu" if ort_env::has_vendor_gpu(env) => vec![Backend::Vendor, Backend::WebGpu, Backend::Cpu],
        "" | "auto" | "gpu" | "webgpu" => vec![Backend::WebGpu, Backend::Cpu],
        _ => vec![Backend::Cpu],
    };
    let failed = FAILED_BACKENDS.lock().unwrap_or_else(|e| e.into_inner());
    list.retain(|b| *b == Backend::Cpu || !(skip.contains(b) || failed.iter().any(|(p, f)| p == canon_path && f == b)));
    list
}

/// Remember the backends that failed for a model, once a later one has worked for it.
fn remember_failed(canon_path: &Path, failed: &[Backend]) {
    let mut list = FAILED_BACKENDS.lock().unwrap_or_else(|e| e.into_inner());
    for b in failed {
        if !list.iter().any(|(p, f)| p == canon_path && f == b) {
            list.push((canon_path.to_path_buf(), *b));
        }
    }
}

/// A session on the best backend the request may use: the cached one when it is on that backend, else a new one.
/// A GPU backend whose session fails to build is added to `failed` and the next one is tried.
fn take_or_load_session(canon_path: &Path, device: &str, failed: &mut Vec<Backend>) -> Result<(Session, Backend), OnnxError> {
    let env = ort_env::ensure_ort_env().map_err(OnnxError::internal)?;
    let candidates = candidate_backends(env, canon_path, device, failed);
    {
        let mut cache = PLUGIN_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = cache.iter().position(|(p, b, _)| p == canon_path && *b == candidates[0]) {
            let (_, backend, sess) = cache.remove(idx);
            return Ok((sess, backend));
        }
    }

    let model = OnnxModel::read(canon_path).map_err(OnnxError::bad_req)?;
    for backend in candidates {
        match ort_env::make_session(env, canon_path, &model, backend) {
            Ok(sess) => return Ok((sess, backend)),
            Err(e) if backend == Backend::Cpu => return Err(OnnxError::internal(e)),
            Err(e) => {
                eprintln!("[ONNX-PLUGIN] {:?} session failed for {} ({}); trying the next backend", backend, model_name(canon_path), e);
                failed.push(backend);
            }
        }
    }
    Err(OnnxError::internal("No ONNX Runtime backend could load the model."))
}

fn put_session(canon_path: PathBuf, backend: Backend, sess: Session) {
    let mut cache = PLUGIN_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    cache.retain(|(p, _, _)| p != &canon_path);
    while cache.len() >= MAX_CACHED_SESSIONS {
        cache.remove(0);
    }
    cache.push((canon_path, backend, sess));
}

// --- Tensor marshaling for /onnx/run ---

fn elem_byte_size(dtype: &str) -> Result<usize, OnnxError> {
    match dtype {
        "float32" | "int32" => Ok(4),
        "float16" => Ok(2),
        "int64" => Ok(8),
        "uint8" | "bool" => Ok(1),
        other => Err(OnnxError::bad_req(format!("Unsupported ONNX dtype: {:?}", other))),
    }
}

fn decode_tensor(name: &str, tj: &TensorJson, total_bytes: &mut usize) -> Result<DynValue, OnnxError> {
    let dtype = tj.dtype.trim().to_ascii_lowercase();
    let esize = elem_byte_size(&dtype)?;
    let elems = tj
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| OnnxError::bad_req(format!("Shape overflow on input {:?}", name)))?;
    let expected = elems
        .checked_mul(esize)
        .ok_or_else(|| OnnxError::bad_req(format!("Byte size overflow on input {:?}", name)))?;

    let new_total = total_bytes
        .checked_add(expected)
        .ok_or_else(|| OnnxError::bad_req("Total input tensor size overflow."))?;
    if new_total > MAX_TENSOR_BYTES {
        return Err(OnnxError::bad_req("Input tensors exceed 512 MB limit."));
    }

    let raw = base64::engine::general_purpose::STANDARD
        .decode(tj.data_b64.trim())
        .map_err(|e| OnnxError::bad_req(format!("Invalid base64 on input {:?}: {}", name, e)))?;
    if raw.len() != expected {
        return Err(OnnxError::bad_req(format!(
            "Input {:?} byte length mismatch: got {}, expected {} for {:?} {:?}",
            name,
            raw.len(),
            expected,
            dtype,
            tj.shape
        )));
    }
    *total_bytes = new_total;

    let shape = tj.shape.clone();
    let val = match dtype.as_str() {
        "float32" => {
            let v: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Tensor::from_array((shape, v.into_boxed_slice()))
                .map_err(|e| OnnxError::bad_req(e.to_string()))?
                .into_dyn()
        }
        "float16" => {
            let v: Vec<f16> = raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]))
                .collect();
            Tensor::from_array((shape, v.into_boxed_slice()))
                .map_err(|e| OnnxError::bad_req(e.to_string()))?
                .into_dyn()
        }
        "int64" => {
            let v: Vec<i64> = raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            Tensor::from_array((shape, v.into_boxed_slice()))
                .map_err(|e| OnnxError::bad_req(e.to_string()))?
                .into_dyn()
        }
        "int32" => {
            let v: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Tensor::from_array((shape, v.into_boxed_slice()))
                .map_err(|e| OnnxError::bad_req(e.to_string()))?
                .into_dyn()
        }
        "uint8" => Tensor::from_array((shape, raw.into_boxed_slice()))
            .map_err(|e| OnnxError::bad_req(e.to_string()))?
            .into_dyn(),
        "bool" => {
            let v: Vec<bool> = raw.into_iter().map(|b| b != 0).collect();
            Tensor::from_array((shape, v.into_boxed_slice()))
                .map_err(|e| OnnxError::bad_req(e.to_string()))?
                .into_dyn()
        }
        _ => unreachable!(),
    };
    Ok(val)
}

fn encode_tensor(
    name: &str,
    val: &DynValue,
    total_bytes: &mut usize,
) -> Result<serde_json::Value, OnnxError> {
    let ty = match val.dtype() {
        ValueType::Tensor { ty, .. } => *ty,
        other => {
            return Err(OnnxError::internal(format!(
                "Output {:?} is not a tensor ({:?})",
                name, other
            )));
        }
    };

    let (dtype_str, shape, bytes): (&str, Vec<i64>, Vec<u8>) = match ty {
        TensorElementType::Float32 => {
            let (sh, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| OnnxError::internal(format!("extract {:?}: {}", name, e)))?;
            let nbytes = data.len().saturating_mul(4);
            check_out_cap(total_bytes, nbytes)?;
            let mut out = Vec::with_capacity(nbytes);
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
            ("float32", sh.iter().copied().collect(), out)
        }
        TensorElementType::Float16 => {
            let (sh, data) = val
                .try_extract_tensor::<f16>()
                .map_err(|e| OnnxError::internal(format!("extract {:?}: {}", name, e)))?;
            let nbytes = data.len().saturating_mul(2);
            check_out_cap(total_bytes, nbytes)?;
            let mut out = Vec::with_capacity(nbytes);
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
            ("float16", sh.iter().copied().collect(), out)
        }
        TensorElementType::Int64 => {
            let (sh, data) = val
                .try_extract_tensor::<i64>()
                .map_err(|e| OnnxError::internal(format!("extract {:?}: {}", name, e)))?;
            let nbytes = data.len().saturating_mul(8);
            check_out_cap(total_bytes, nbytes)?;
            let mut out = Vec::with_capacity(nbytes);
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
            ("int64", sh.iter().copied().collect(), out)
        }
        TensorElementType::Int32 => {
            let (sh, data) = val
                .try_extract_tensor::<i32>()
                .map_err(|e| OnnxError::internal(format!("extract {:?}: {}", name, e)))?;
            let nbytes = data.len().saturating_mul(4);
            check_out_cap(total_bytes, nbytes)?;
            let mut out = Vec::with_capacity(nbytes);
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
            ("int32", sh.iter().copied().collect(), out)
        }
        TensorElementType::Uint8 => {
            let (sh, data) = val
                .try_extract_tensor::<u8>()
                .map_err(|e| OnnxError::internal(format!("extract {:?}: {}", name, e)))?;
            check_out_cap(total_bytes, data.len())?;
            ("uint8", sh.iter().copied().collect(), data.to_vec())
        }
        TensorElementType::Bool => {
            let (sh, data) = val
                .try_extract_tensor::<bool>()
                .map_err(|e| OnnxError::internal(format!("extract {:?}: {}", name, e)))?;
            check_out_cap(total_bytes, data.len())?;
            let out: Vec<u8> = data.iter().map(|&b| if b { 1 } else { 0 }).collect();
            ("bool", sh.iter().copied().collect(), out)
        }
        other => {
            return Err(OnnxError::internal(format!(
                "Unsupported output dtype {:?} on {:?}",
                other, name
            )));
        }
    };

    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(serde_json::json!({
        "dtype": dtype_str,
        "shape": shape,
        "data_b64": b64,
    }))
}

fn check_out_cap(total_bytes: &mut usize, add: usize) -> Result<(), OnnxError> {
    let next = total_bytes
        .checked_add(add)
        .ok_or_else(|| OnnxError::internal("Output tensor size overflow."))?;
    if next > MAX_TENSOR_BYTES {
        return Err(OnnxError::internal("Output tensors exceed 512 MB limit."));
    }
    *total_bytes = next;
    Ok(())
}

fn run_options() -> Result<RunOptions, OnnxError> {
    RunOptions::new().map_err(|e| OnnxError::internal(format!("ONNX run options: {}", e)))
}

/// Run `f` while a watcher sets ONNX Runtime's terminate flag on `opts` as soon as `cancel` is set, so a
/// long run stops mid-graph (the run then fails, and the caller reports it as interrupted).
fn with_cancel<T>(cancel: &AtomicBool, opts: &RunOptions, f: impl FnOnce() -> T) -> T {
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                if cancel.load(Ordering::Relaxed) {
                    let _ = opts.terminate();
                    return;
                }
                std::thread::park_timeout(Duration::from_millis(25));
            }
        });
        let out = f();
        done.store(true, Ordering::Release);
        watcher.thread().unpark();
        out
    })
}

/// Run a single ONNX forward pass (`POST /onnx/run`).
pub fn run_onnx(
    req: OnnxRunJson,
    paint_cancel: &Arc<AtomicBool>,
    progress: &Arc<Mutex<LiveProgress>>,
) -> Result<serde_json::Value, OnnxError> {
    if paint_cancel.load(Ordering::Relaxed) {
        return Ok(serde_json::json!({ "ok": true, "interrupted": true }));
    }
    let canon_path = resolve_model_path(&req.model_path)?;
    // A model with a native accelerator skips ONNX Runtime.
    if let Some(out) = super::accel::run(&canon_path, &req.device, &req.inputs) {
        if paint_cancel.load(Ordering::Relaxed) {
            return Ok(serde_json::json!({ "ok": true, "interrupted": true }));
        }
        return Ok(out);
    }
    let _ = ort_env::ensure_ort_env().map_err(OnnxError::internal)?;
    if let Ok(mut g) = progress.lock() {
        g.set_fraction(0.1, "Loading ONNX model");
    }
    let opts = run_options()?;
    let mut failed = Vec::new();
    loop {
        let mut total_in = 0usize;
        let mut feed = Vec::with_capacity(req.inputs.len());
        for (name, tj) in &req.inputs {
            let val = decode_tensor(name, tj, &mut total_in)?;
            feed.push((name.clone(), SessionInputValue::from(val)));
        }
        if paint_cancel.load(Ordering::Relaxed) {
            return Ok(serde_json::json!({ "ok": true, "interrupted": true }));
        }

        let (mut sess, backend) = take_or_load_session(&canon_path, &req.device, &mut failed)?;
        if let Ok(mut g) = progress.lock() {
            g.set_fraction(0.4, "Running ONNX model");
        }
        let run_res = with_cancel(paint_cancel, &opts, || -> Result<_, OnnxError> {
            let outputs = sess
                .run_with_options(SessionInputs::from(feed), &opts)
                .map_err(|e| OnnxError::internal(format!("ONNX run failed: {}", e)))?;
            let mut total_out = 0usize;
            let mut out_map = serde_json::Map::new();
            for (name, val) in outputs.iter() {
                out_map.insert(name.to_string(), encode_tensor(name, &val, &mut total_out)?);
            }
            Ok(serde_json::json!({ "outputs": out_map }))
        });
        if paint_cancel.load(Ordering::Relaxed) {
            put_session(canon_path, backend, sess);
            return Ok(serde_json::json!({ "ok": true, "interrupted": true }));
        }
        match run_res {
            Err(e) if backend != Backend::Cpu => {
                eprintln!("[ONNX-PLUGIN] {:?} run failed for {} ({}); trying the next backend",
                    backend, model_name(&canon_path), e.message);
                failed.push(backend);
            }
            res => {
                if res.is_ok() {
                    remember_failed(&canon_path, &failed);
                    if let Ok(mut g) = progress.lock() {
                        g.set_fraction(1.0, "Done");
                    }
                }
                put_session(canon_path, backend, sess);
                return res;
            }
        }
    }
}

// --- Autoregressive causal-LM generation (`POST /onnx/generate`) ---

struct SplitMix64(u64);

impl SplitMix64 {
    fn from_seed(seed: i64) -> Self {
        let s = if seed >= 0 {
            seed as u64
        } else {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x1234_5678);
            let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
            nanos ^ ((std::process::id() as u64) << 32) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        };
        Self(s.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn argmax_f64(scores: &[f64]) -> i64 {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i64
}

fn sample_next_token(
    logits: &[f32],
    generated: &[i64],
    rng: &mut SplitMix64,
    temperature: f32,
    top_p: f32,
    rep_penalty: f32,
) -> i64 {
    if logits.is_empty() {
        return 0;
    }
    let mut scores: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
    if rep_penalty > 1.0 && !generated.is_empty() {
        let start = generated.len().saturating_sub(96);
        let mut seen: HashSet<usize> = HashSet::new();
        for &tid in &generated[start..] {
            if tid >= 0 && (tid as usize) < scores.len() {
                seen.insert(tid as usize);
            }
        }
        let rp = rep_penalty as f64;
        for idx in seen {
            if scores[idx] < 0.0 {
                scores[idx] *= rp;
            } else {
                scores[idx] /= rp;
            }
        }
    }
    if temperature <= 0.02 {
        return argmax_f64(&scores);
    }

    let inv_t = 1.0 / (temperature as f64);
    let mut max_s = f64::NEG_INFINITY;
    for s in &mut scores {
        *s *= inv_t;
        if s.is_finite() && *s > max_s {
            max_s = *s;
        }
    }
    if !max_s.is_finite() {
        return argmax_f64(&logits.iter().map(|&v| v as f64).collect::<Vec<_>>());
    }

    let mut probs: Vec<f64> = Vec::with_capacity(scores.len());
    let mut sum = 0.0f64;
    for &s in &scores {
        let p = if s.is_finite() { (s - max_s).exp() } else { 0.0 };
        probs.push(p);
        sum += p;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return argmax_f64(&scores);
    }
    for p in &mut probs {
        *p /= sum;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut cum = 0.0f64;
        let mut keep_n = 0usize;
        let top_p64 = top_p as f64;
        for &idx in &order {
            cum += probs[idx];
            keep_n += 1;
            if cum >= top_p64 {
                break;
            }
        }
        let kept = &order[..keep_n.max(1)];
        let sub_sum: f64 = kept.iter().map(|&i| probs[i]).sum();
        let target = rng.next_f64() * sub_sum;
        let mut acc = 0.0f64;
        for &idx in kept {
            acc += probs[idx];
            if acc >= target {
                return idx as i64;
            }
        }
        return *kept.last().unwrap() as i64;
    }

    let target = rng.next_f64();
    let mut acc = 0.0f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= target {
            return idx as i64;
        }
    }
    (probs.len() - 1) as i64
}

fn read_hf_kv_dims(onnx_path: &Path) -> (Option<usize>, Option<usize>) {
    // Hugging Face packages can put config.json beside the graph or one directory above it.
    const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
    let data_dir = discover_data_dir();
    let roots = allowed_canonical_roots(&data_dir, &discover_models_dir(&data_dir));
    for dir in onnx_path.ancestors().skip(1).take(2) {
        if !roots.iter().any(|root| dir.starts_with(root)) {
            continue;
        }
        let Ok(file) = open_model_file(dir, "config.json".as_ref()) else { continue };
        if !file.metadata().is_ok_and(|m| m.is_file() && m.len() <= MAX_CONFIG_BYTES) {
            continue;
        }
        let mut bytes = Vec::new();
        if file.take(MAX_CONFIG_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > MAX_CONFIG_BYTES {
            continue;
        }
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { continue };
        let n_attn = v.get("num_attention_heads").and_then(|x| x.as_u64()).map(|x| x as usize);
        let n_kv = v
            .get("num_key_value_heads")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .or(n_attn);
        let hidden = v.get("hidden_size").and_then(|x| x.as_u64()).map(|x| x as usize);
        let head_dim = v
            .get("head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .or_else(|| match (hidden, n_attn) {
                (Some(h), Some(a)) if a > 0 => Some(h / a),
                _ => None,
            });
        if n_kv.is_some() || head_dim.is_some() {
            return (n_kv, head_dim);
        }
    }
    (None, None)
}

fn make_int_tensor(
    ty: TensorElementType,
    shape: [usize; 2],
    vals: &[i64],
) -> Result<DynValue, OnnxError> {
    match ty {
        TensorElementType::Int32 => {
            let v: Vec<i32> = vals.iter().map(|&x| x as i32).collect();
            Ok(Tensor::from_array((shape, v.into_boxed_slice()))
                .map_err(|e| OnnxError::internal(e.to_string()))?
                .into_dyn())
        }
        _ => Ok(Tensor::from_array((shape, vals.to_vec().into_boxed_slice()))
            .map_err(|e| OnnxError::internal(e.to_string()))?
            .into_dyn()),
    }
}

fn make_empty_kv_tensor(ty: TensorElementType, shape: Vec<usize>) -> Result<DynValue, OnnxError> {
    let elems: usize = shape.iter().product();
    match ty {
        TensorElementType::Float16 => Ok(
            Tensor::from_array((shape, vec![f16::ZERO; elems].into_boxed_slice()))
                .map_err(|e| OnnxError::internal(e.to_string()))?
                .into_dyn(),
        ),
        _ => Ok(
            Tensor::from_array((shape, vec![0.0f32; elems].into_boxed_slice()))
                .map_err(|e| OnnxError::internal(e.to_string()))?
                .into_dyn(),
        ),
    }
}

fn extract_last_logits(val: &DynValue) -> Result<Vec<f32>, OnnxError> {
    let ty = match val.dtype() {
        ValueType::Tensor { ty, .. } => *ty,
        other => return Err(OnnxError::internal(format!("logits is not a tensor ({:?})", other))),
    };
    match ty {
        TensorElementType::Float32 => {
            let (sh, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| OnnxError::internal(format!("extract logits f32: {}", e)))?;
            let vocab = *sh.last().unwrap_or(&0) as usize;
            if vocab == 0 || data.len() < vocab {
                return Err(OnnxError::internal("empty logits tensor"));
            }
            let seq = if sh.len() >= 2 { sh[sh.len() - 2].max(1) as usize } else { 1 };
            let off = (seq - 1) * vocab;
            Ok(data[off..off + vocab].to_vec())
        }
        TensorElementType::Float16 => {
            let (sh, data) = val
                .try_extract_tensor::<f16>()
                .map_err(|e| OnnxError::internal(format!("extract logits f16: {}", e)))?;
            let vocab = *sh.last().unwrap_or(&0) as usize;
            if vocab == 0 || data.len() < vocab {
                return Err(OnnxError::internal("empty logits tensor"));
            }
            let seq = if sh.len() >= 2 { sh[sh.len() - 2].max(1) as usize } else { 1 };
            let off = (seq - 1) * vocab;
            Ok(data[off..off + vocab].iter().map(|x| x.to_f32()).collect())
        }
        other => Err(OnnxError::internal(format!("Unsupported logits dtype {:?}", other))),
    }
}

/// Run an autoregressive causal-LM generation loop (`POST /onnx/generate`).
pub fn generate_onnx(
    req: OnnxGenJson,
    paint_cancel: &Arc<AtomicBool>,
    progress: &Arc<Mutex<LiveProgress>>,
) -> Result<serde_json::Value, OnnxError> {
    if req.prompt_ids.is_empty() {
        return Err(OnnxError::bad_req("prompt_ids must not be empty."));
    }
    let canon_path = resolve_model_path(&req.model_path)?;
    let max_tokens = req.max_tokens.min(4096);
    let eos: HashSet<i64> = req.eos_token_ids.iter().copied().collect();

    let mut failed: Vec<Backend> = Vec::new();
    let (mut sess, backend) = take_or_load_session(&canon_path, &req.device, &mut failed)?;
    let opts = run_options()?;
    let gen_res = with_cancel(paint_cancel, &opts, || -> Result<serde_json::Value, OnnxError> {
        let mut input_ids_ty = TensorElementType::Int64;
        let mut attn_mask_ty: Option<TensorElementType> = None;
        let mut pos_ids_ty: Option<TensorElementType> = None;
        let mut kv_specs: Vec<(String, TensorElementType, Vec<i64>)> = Vec::new();
        let mut all_input_names: HashSet<String> = HashSet::new();

        for inp in sess.inputs() {
            let name = inp.name().to_string();
            all_input_names.insert(name.clone());
            let (ty, shape) = match inp.dtype() {
                ValueType::Tensor { ty, shape, .. } => (*ty, shape.iter().copied().collect::<Vec<i64>>()),
                _ => continue,
            };
            if name == "input_ids" {
                input_ids_ty = ty;
            } else if name == "attention_mask" {
                attn_mask_ty = Some(ty);
            } else if name == "position_ids" {
                pos_ids_ty = Some(ty);
            } else if name.starts_with("past_key_values.") {
                kv_specs.push((name, ty, shape));
            }
        }

        let logits_out_name: String = sess
            .outputs()
            .iter()
            .find(|o| o.name() == "logits")
            .or_else(|| sess.outputs().first())
            .map(|o| o.name().to_string())
            .ok_or_else(|| OnnxError::internal("ONNX model has no outputs."))?;

        let has_kv = !kv_specs.is_empty();
        let mut past_kv: HashMap<String, DynValue> = HashMap::new();
        if has_kv {
            let (cfg_kv_heads, cfg_head_dim) = read_hf_kv_dims(&canon_path);
            for (name, ty, shape) in &kv_specs {
                let init_shape: Vec<usize> = if shape.len() == 4 {
                    let d0 = if shape[0] > 0 { shape[0] as usize } else { 1 };
                    let d1 = if shape[1] > 0 {
                        shape[1] as usize
                    } else {
                        cfg_kv_heads.unwrap_or(1)
                    };
                    let d2 = 0usize;
                    let d3 = if shape[3] > 0 {
                        shape[3] as usize
                    } else {
                        cfg_head_dim.unwrap_or(64)
                    };
                    vec![d0, d1, d2, d3]
                } else {
                    shape
                        .iter()
                        .enumerate()
                        .map(|(idx, &d)| {
                            if d >= 0 {
                                d as usize
                            } else if idx + 2 == shape.len() {
                                0
                            } else {
                                1
                            }
                        })
                        .collect()
                };
                past_kv.insert(name.clone(), make_empty_kv_tensor(*ty, init_shape)?);
            }
        }

        let mut rng = SplitMix64::from_seed(req.seed);
        let mut all_ids = req.prompt_ids.clone();
        let mut generated: Vec<i64> = Vec::new();
        let mut interrupted = false;

        for step in 0..max_tokens {
            if paint_cancel.load(Ordering::Relaxed) {
                interrupted = true;
                break;
            }
            if step % 8 == 0 {
                if let Ok(mut g) = progress.lock() {
                    g.set_step(step, max_tokens, "Generating tokens");
                }
            }

            let mut feed: Vec<(String, SessionInputValue<'static>)> = Vec::with_capacity(4 + past_kv.len());
            let total_len = all_ids.len();
            if has_kv && step > 0 {
                let cur = [*all_ids.last().unwrap()];
                feed.push((
                    "input_ids".to_string(),
                    SessionInputValue::from(make_int_tensor(input_ids_ty, [1, 1], &cur)?),
                ));
                if let Some(mty) = attn_mask_ty {
                    let mask = vec![1i64; total_len];
                    feed.push((
                        "attention_mask".to_string(),
                        SessionInputValue::from(make_int_tensor(mty, [1, total_len], &mask)?),
                    ));
                }
                if let Some(pty) = pos_ids_ty {
                    let pos = [(total_len - 1) as i64];
                    feed.push((
                        "position_ids".to_string(),
                        SessionInputValue::from(make_int_tensor(pty, [1, 1], &pos)?),
                    ));
                }
            } else {
                feed.push((
                    "input_ids".to_string(),
                    SessionInputValue::from(make_int_tensor(input_ids_ty, [1, total_len], &all_ids)?),
                ));
                if let Some(mty) = attn_mask_ty {
                    let mask = vec![1i64; total_len];
                    feed.push((
                        "attention_mask".to_string(),
                        SessionInputValue::from(make_int_tensor(mty, [1, total_len], &mask)?),
                    ));
                }
                if let Some(pty) = pos_ids_ty {
                    let pos: Vec<i64> = (0..total_len as i64).collect();
                    feed.push((
                        "position_ids".to_string(),
                        SessionInputValue::from(make_int_tensor(pty, [1, total_len], &pos)?),
                    ));
                }
            }

            if has_kv {
                for (k, v) in past_kv.drain() {
                    if all_input_names.contains(&k) {
                        feed.push((k, SessionInputValue::from(v)));
                    }
                }
            }

            let outputs = match sess.run_with_options(SessionInputs::from(feed), &opts) {
                Ok(outputs) => outputs,
                Err(_) if paint_cancel.load(Ordering::Relaxed) => {
                    interrupted = true;
                    break;
                }
                Err(e) => return Err(OnnxError::internal(format!("ONNX generate step {}: {}", step, e))),
            };

            let mut next_logits: Option<Vec<f32>> = None;
            for (out_name, val) in outputs.into_iter() {
                if out_name == logits_out_name && next_logits.is_none() {
                    next_logits = Some(extract_last_logits(&val)?);
                } else if has_kv {
                    if let Some(rest) = out_name.strip_prefix("present.") {
                        past_kv.insert(format!("past_key_values.{}", rest), val);
                    }
                }
            }
            let logits = next_logits.ok_or_else(|| {
                OnnxError::internal(format!("Missing logits output {:?}", logits_out_name))
            })?;

            let next_id = sample_next_token(
                &logits,
                &generated,
                &mut rng,
                req.temperature,
                req.top_p,
                req.rep_penalty,
            );
            if eos.contains(&next_id) {
                break;
            }
            generated.push(next_id);
            all_ids.push(next_id);
        }

        if let Ok(mut g) = progress.lock() {
            g.set_step(generated.len(), max_tokens.max(1), "Done");
        }
        Ok(serde_json::json!({
            "token_ids": generated,
            "steps": generated.len(),
            "interrupted": interrupted,
        }))
    });
    if gen_res.is_ok() {
        remember_failed(&canon_path, &failed);
    }
    put_session(canon_path, backend, sess);
    gen_res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pb_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn pb_tag(field: u32, wire: u8, out: &mut Vec<u8>) {
        pb_varint(((field as u64) << 3) | (wire as u64), out);
    }

    fn pb_bytes(field: u32, data: &[u8], out: &mut Vec<u8>) {
        pb_tag(field, 2, out);
        pb_varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }

    fn pb_int(field: u32, val: u64, out: &mut Vec<u8>) {
        pb_tag(field, 0, out);
        pb_varint(val, out);
    }

    fn pb_value_info(name: &str, elem_type: u64, dims: &[Option<i64>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for (idx, d) in dims.iter().enumerate() {
            let mut dim = Vec::new();
            match d {
                Some(v) => pb_int(1, *v as u64, &mut dim),
                None => pb_bytes(2, format!("d{}", idx).as_bytes(), &mut dim),
            }
            pb_bytes(1, &dim, &mut shape);
        }
        let mut tensor_ty = Vec::new();
        pb_int(1, elem_type, &mut tensor_ty);
        pb_bytes(2, &shape, &mut tensor_ty);

        let mut ty = Vec::new();
        pb_bytes(1, &tensor_ty, &mut ty);

        let mut vi = Vec::new();
        pb_bytes(1, name.as_bytes(), &mut vi);
        pb_bytes(2, &ty, &mut vi);
        vi
    }

    /// Build a minimal valid opset-13 ONNX model: `logits = Gather(table[8, 8], input_ids, axis=0)`.
    /// Row `i` puts logit `10.0` at `(i + 1) % 8`, so greedy decoding advances `i -> i + 1`.
    fn build_synthetic_opset13_lm(external_loc: Option<&str>) -> Vec<u8> {
        let mut table_tensor = Vec::new();
        pb_int(1, 8, &mut table_tensor);
        pb_int(1, 8, &mut table_tensor);
        pb_int(2, 1, &mut table_tensor); // FLOAT
        pb_bytes(8, b"table", &mut table_tensor);

        if let Some(loc) = external_loc {
            let mut entry = Vec::new();
            pb_bytes(1, b"location", &mut entry);
            pb_bytes(2, loc.as_bytes(), &mut entry);
            pb_bytes(13, &entry, &mut table_tensor);
            pb_int(14, 1, &mut table_tensor); // EXTERNAL
        } else {
            let mut raw = Vec::with_capacity(8 * 8 * 4);
            for row in 0..8usize {
                for col in 0..8usize {
                    let val: f32 = if col == (row + 1) % 8 { 10.0 } else { 0.0 };
                    raw.extend_from_slice(&val.to_le_bytes());
                }
            }
            pb_bytes(9, &raw, &mut table_tensor);
        }

        let mut attr = Vec::new();
        pb_bytes(1, b"axis", &mut attr);
        pb_int(3, 0, &mut attr); // i = 0
        pb_int(20, 2, &mut attr); // INT

        let mut node = Vec::new();
        pb_bytes(1, b"table", &mut node);
        pb_bytes(1, b"input_ids", &mut node);
        pb_bytes(2, b"logits", &mut node);
        pb_bytes(3, b"gather0", &mut node);
        pb_bytes(4, b"Gather", &mut node);
        pb_bytes(5, &attr, &mut node);

        let mut graph = Vec::new();
        pb_bytes(1, &node, &mut graph);
        pb_bytes(2, b"tiny_lm", &mut graph);
        pb_bytes(5, &table_tensor, &mut graph);
        pb_bytes(11, &pb_value_info("input_ids", 7, &[Some(1), None]), &mut graph); // INT64
        pb_bytes(12, &pb_value_info("logits", 1, &[Some(1), None, Some(8)]), &mut graph); // FLOAT

        let mut opset = Vec::new();
        pb_bytes(1, b"", &mut opset);
        pb_int(2, 13, &mut opset);

        let mut model = Vec::new();
        pb_int(1, 7, &mut model); // ir_version = 7
        pb_bytes(7, &graph, &mut model);
        pb_bytes(8, &opset, &mut model);
        model
    }

    #[test]
    fn external_data_guard_blocks_traversal_and_allows_same_dir_file() {
        let dir = std::env::temp_dir().join(format!(
            "polysprite_onnx_ext_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let dir = fs::canonicalize(dir).unwrap();
        let bad_parent = build_synthetic_opset13_lm(Some("../secret"));
        let err = read_external_data(&bad_parent, &dir).unwrap_err();
        assert!(err.contains("Disallowed"), "expected rejection, got: {}", err);

        let bad_slash = build_synthetic_opset13_lm(Some("sub/weights.bin"));
        assert!(read_external_data(&bad_slash, &dir).is_err());

        let bad_drive = build_synthetic_opset13_lm(Some("C:secret.bin"));
        assert!(read_external_data(&bad_drive, &dir).is_err());

        let good_missing = build_synthetic_opset13_lm(Some("weights.bin"));
        assert!(read_external_data(&good_missing, &dir).is_err());

        fs::write(dir.join("weights.bin"), vec![0u8; 8 * 8 * 4]).unwrap();
        assert!(read_external_data(&good_missing, &dir).is_ok());

        let inline_only = build_synthetic_opset13_lm(None);
        assert!(read_external_data(&inline_only, &dir).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn worker_model_load_checks_external_data_before_creating_a_session() {
        let root = std::env::temp_dir().join(format!("ps_onnx_model_load_{}", std::process::id()));
        let model_dir = root.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        let model_dir = model_dir.canonicalize().unwrap();
        let path = model_dir.join("model.onnx");
        fs::write(root.join("weights.bin"), [0; 8 * 8 * 4]).unwrap();
        fs::write(&path, build_synthetic_opset13_lm(Some("../weights.bin"))).unwrap();

        let err = OnnxModel::read(&path).err().expect("outside sidecar must be refused");
        assert!(err.contains("Disallowed ONNX external_data location"), "{err}");

        fs::write(model_dir.join("weights.bin"), [0; 8 * 8 * 4]).unwrap();
        fs::write(&path, build_synthetic_opset13_lm(Some("weights.bin"))).unwrap();
        assert!(OnnxModel::read(&path).unwrap().sidecars.contains_key("weights.bin"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reads_named_sidecars_in_functions_and_training_graphs() {
        fn nested(fields: &[u32], mut contents: Vec<u8>) -> Vec<u8> {
            for &field in fields.iter().rev() {
                let mut wrapper = Vec::new();
                pb_bytes(field, &contents, &mut wrapper);
                contents = wrapper;
            }
            contents
        }

        let dir = std::env::temp_dir().join(format!("ps_onnx_functions_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dir = fs::canonicalize(dir).unwrap();
        let mut bytes = Vec::new();
        for (i, fields) in [&[25, 7, 5, 5][..], &[25, 11, 5], &[20, 1, 5], &[20, 2, 5]].iter().enumerate() {
            let name = format!("weights-{}.bin", i);
            fs::write(dir.join(&name), [i as u8]).unwrap();
            let mut location = Vec::new();
            pb_bytes(1, b"location", &mut location);
            pb_bytes(2, name.as_bytes(), &mut location);
            let mut tensor = Vec::new();
            pb_bytes(13, &location, &mut tensor);
            pb_int(14, 1, &mut tensor);
            bytes.extend(nested(fields, tensor));
        }
        let sidecars = read_external_data(&bytes, &dir).unwrap();
        assert_eq!(sidecars.len(), 4);
        for i in 0..4 {
            assert_eq!(&*sidecars[&format!("weights-{}.bin", i)], &[i]);
        }
        drop(sidecars);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn metadata_props_are_not_read_as_graphs() {
        // ModelProto.metadata_props (14) as written by onnxruntime.quantization: {"onnx.infer": "onnxruntime.quant"}.
        let mut entry = Vec::new();
        pb_bytes(1, b"onnx.infer", &mut entry);
        pb_bytes(2, b"onnxruntime.quant", &mut entry);
        let mut bytes = Vec::new();
        pb_int(1, 8, &mut bytes);
        pb_bytes(14, &entry, &mut bytes);
        let dir = fs::canonicalize(std::env::temp_dir()).unwrap();
        assert!(read_external_data(&bytes, &dir).unwrap().is_empty());
    }

    #[test]
    fn evaluates_validated_snapshot_with_external_weights() {
        let env = match ort_env::ensure_ort_env() {
            Ok(env) => env,
            Err(_) if std::env::var_os("POLYSPRITE_ORT_DIR").is_none() => return,
            Err(e) => panic!("configured ONNX Runtime must load for the CPU regression: {}", e),
        };
        let dir = std::env::temp_dir().join(format!("ps_onnx_snapshot_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dir = fs::canonicalize(dir).unwrap();
        let path = dir.join("tiny.onnx");
        let weights = dir.join("table.bin");
        let mut table = Vec::new();
        for i in 0..64 {
            table.extend_from_slice(&(i as f32).to_le_bytes());
        }
        fs::write(&weights, table).unwrap();
        fs::write(&path, build_synthetic_opset13_lm(Some("table.bin"))).unwrap();
        let model = OnnxModel::read(&path).unwrap();
        // The checked files stay as they were until the session is built.
        #[cfg(windows)]
        for file in [&path, &weights] {
            assert!(fs::OpenOptions::new().write(true).open(file).is_err());
            assert!(fs::remove_file(file).is_err());
        }
        let mut session = ort_env::make_session(env, &path, &model, Backend::Cpu).unwrap();
        drop(model);
        fs::remove_file(&path).unwrap();
        fs::remove_file(weights).unwrap();
        let ids = Tensor::from_array(([1usize, 1], vec![2i64])).unwrap();
        let outputs = session.run(ort::inputs![ids]).unwrap();
        let (_, logits) = outputs["logits"].try_extract_tensor::<f32>().unwrap();
        assert_eq!(logits, &[16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0]);
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn onnx_run_and_generate_work_on_synthetic_opset13_model() {
        // Skip only if onnxruntime shared library isn't available in test environment.
        if ort_env::ensure_ort_env().is_err() {
            return;
        }
        let base = std::env::temp_dir().join(format!(
            "polysprite_onnx_run_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let model_dir = base.join("language").join("writer");
        fs::create_dir_all(&model_dir).unwrap();
        let onnx_path = model_dir.join("tiny_lm.onnx");
        fs::write(&onnx_path, build_synthetic_opset13_lm(None)).unwrap();

        std::env::set_var("POLYSPRITE_PLUGIN_MODELS_DIR", &base);

        // 1. Test /onnx/run via @models/plugins/...
        let prompt: [i64; 3] = [1, 0, 3];
        let mut raw_ids = Vec::new();
        for x in prompt {
            raw_ids.extend_from_slice(&x.to_le_bytes());
        }
        let mut inputs = HashMap::new();
        inputs.insert(
            "input_ids".to_string(),
            TensorJson {
                dtype: "int64".to_string(),
                shape: vec![1, 3],
                data_b64: base64::engine::general_purpose::STANDARD.encode(&raw_ids),
            },
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Mutex::new(LiveProgress::default()));
        let out = run_onnx(
            OnnxRunJson {
                model_path: "@models/plugins/language/writer/tiny_lm.onnx".to_string(),
                device: "cpu".to_string(),
                inputs,
            },
            &cancel,
            &progress,
        )
        .expect("run_onnx succeeded");

        let logits_obj = &out["outputs"]["logits"];
        assert_eq!(logits_obj["dtype"], "float32");
        assert_eq!(logits_obj["shape"], serde_json::json!([1, 3, 8]));
        let logits_bytes = base64::engine::general_purpose::STANDARD
            .decode(logits_obj["data_b64"].as_str().unwrap())
            .unwrap();
        let logits_f32: Vec<f32> = logits_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Last token was 3, so row 3 peaks at col 4 (= 10.0)
        assert!((logits_f32[2 * 8 + 4] - 10.0).abs() < 1e-4);
        assert!(sessions_loaded());

        // A failed run keeps its session cached, like a successful one.
        let bad_run = run_onnx(
            OnnxRunJson {
                model_path: "@models/plugins/language/writer/tiny_lm.onnx".to_string(),
                device: "cpu".to_string(),
                inputs: HashMap::new(), // missing required input_ids -> sess.run error
            },
            &cancel,
            &progress,
        );
        assert!(bad_run.is_err());
        assert!(sessions_loaded(), "a failed ONNX run keeps its session");

        // Pre-cancelled /onnx/run returns interrupted without running.
        cancel.store(true, Ordering::Relaxed);
        let cancelled_out = run_onnx(
            OnnxRunJson {
                model_path: "@models/plugins/language/writer/tiny_lm.onnx".to_string(),
                device: "cpu".to_string(),
                inputs: HashMap::new(),
            },
            &cancel,
            &progress,
        )
        .expect("cancelled run_onnx returns ok interrupted");
        assert_eq!(cancelled_out["interrupted"], true);
        cancel.store(false, Ordering::Relaxed);

        // 2. Test /onnx/generate (greedy: 3 -> 4 -> 5 -> 6(EOS))
        let gen = generate_onnx(
            OnnxGenJson {
                model_path: "@models/plugins/language/writer/tiny_lm.onnx".to_string(),
                device: "cpu".to_string(),
                prompt_ids: vec![1, 0, 3],
                eos_token_ids: vec![6],
                max_tokens: 10,
                temperature: 0.0,
                top_p: 0.9,
                rep_penalty: 1.0,
                seed: 42,
            },
            &cancel,
            &progress,
        )
        .expect("generate_onnx succeeded");

        assert_eq!(gen["token_ids"], serde_json::json!([4, 5]));
        assert_eq!(gen["steps"], 2);
        assert_eq!(gen["interrupted"], false);

        // A cancel during a run sets ONNX Runtime's terminate flag, so the run stops with an error.
        let canon = resolve_model_path("@models/plugins/language/writer/tiny_lm.onnx").unwrap();
        let (mut sess, backend) = take_or_load_session(&canon, "cpu", &mut Vec::new()).unwrap();
        let opts = run_options().unwrap();
        let stop = AtomicBool::new(true);
        let stopped = with_cancel(&stop, &opts, || {
            std::thread::sleep(Duration::from_millis(100));
            let ids = Tensor::from_array(([1usize, 3], vec![1i64, 0, 3])).unwrap();
            sess.run_with_options(ort::inputs![ids], &opts).map(|_| ())
        });
        assert!(stopped.is_err());
        // Without a cancel the watcher leaves the run alone and returns promptly.
        let opts = run_options().unwrap();
        let go = AtomicBool::new(false);
        let t0 = std::time::Instant::now();
        let ran = with_cancel(&go, &opts, || {
            let ids = Tensor::from_array(([1usize, 3], vec![1i64, 0, 3])).unwrap();
            sess.run_with_options(ort::inputs![ids], &opts).map(|_| ())
        });
        assert!(ran.is_ok());
        assert!(t0.elapsed() < Duration::from_secs(5));
        put_session(canon, backend, sess);

        assert!(unload_sessions());
        assert!(!unload_sessions());

        let _ = fs::remove_dir_all(&base);
    }
}
