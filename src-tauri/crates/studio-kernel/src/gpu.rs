//! Domain-agnostic GPU worker transport, blob-aware marshalling, and ONNX tensor bridge.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use futures_util::future::BoxFuture;
use futures_util::{Stream, StreamExt};
use polysprite_plugin_engine::{NdBuffer, NdDtype};
use serde_json::{json, Map, Value};

use crate::blobs::{BlobHandle, BlobStore};
use crate::errors::{KernelError, KernelResult};
use crate::project::is_link;

/// Shared cancellation flag checked by long-running GPU, ONNX, LLM, and job work.
pub type CancelToken = Arc<AtomicBool>;
pub type GpuTurn = Arc<tokio::sync::OwnedMutexGuard<()>>;

/// Progress callback `(fraction_0_to_1, stage_label)`.
pub type ProgressFn = Arc<dyn Fn(f32, &str) + Send + Sync>;

/// Raw worker response body (either buffered bytes or an incremental async chunk stream).
pub enum RawWorkerBody {
    Bytes(Vec<u8>),
    Stream(Pin<Box<dyn Stream<Item = KernelResult<Vec<u8>>> + Send>>),
}

/// Raw HTTP-like response returned by `GpuTransport::call_raw`.
pub struct RawWorkerResponse {
    pub status: u16,
    pub content_type: String,
    pub body: RawWorkerBody,
}

impl RawWorkerResponse {
    pub fn from_bytes(status: u16, content_type: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            status,
            content_type: content_type.into(),
            body: RawWorkerBody::Bytes(bytes),
        }
    }

    pub fn from_stream(
        status: u16,
        content_type: impl Into<String>,
        stream: Pin<Box<dyn Stream<Item = KernelResult<Vec<u8>>> + Send>>,
    ) -> Self {
        Self {
            status,
            content_type: content_type.into(),
            body: RawWorkerBody::Stream(stream),
        }
    }

    pub async fn into_bytes(self) -> KernelResult<Vec<u8>> {
        match self.body {
            RawWorkerBody::Bytes(b) => Ok(b),
            RawWorkerBody::Stream(mut s) => {
                let mut out = Vec::new();
                while let Some(chunk) = s.next().await {
                    out.extend_from_slice(&chunk?);
                }
                Ok(out)
            }
        }
    }
}

/// Abstract transport to the local GPU worker process.
///
/// Implemented by the desktop host over `InferClient` and by unit tests with mocks,
/// keeping `polysprite-studio-kernel` completely decoupled from the host executable.
pub trait GpuTransport: Send + Sync {
    fn health(&self) -> BoxFuture<'_, KernelResult<Value>>;

    fn call_json(
        &self,
        endpoint: &str,
        body: Value,
        cancel: CancelToken,
        progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<Value>>;

    fn hold_turn(&self, _cancel: CancelToken) -> BoxFuture<'_, KernelResult<Option<GpuTurn>>> {
        Box::pin(async { Ok(None) })
    }

    fn call_json_held(
        &self, endpoint: &str, body: Value, cancel: CancelToken,
        progress: Option<ProgressFn>, _turn: GpuTurn,
    ) -> BoxFuture<'_, KernelResult<Value>> {
        self.call_json(endpoint, body, cancel, progress)
    }

    fn call_raw(
        &self,
        endpoint: &str,
        body: Value,
        cancel: CancelToken,
        progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<RawWorkerResponse>>;

    fn unload(&self) -> BoxFuture<'_, KernelResult<Value>> {
        Box::pin(async { Ok(json!({ "ok": true })) })
    }

    fn interrupt(&self) -> BoxFuture<'_, KernelResult<()>> {
        Box::pin(async { Ok(()) })
    }

    fn vram_info(&self) -> Value {
        json!({
            "available": false,
            "total_mb": 0,
            "free_mb": 0,
        })
    }

    fn set_memory_tier(&self, _tier: &Value) -> KernelResult<Value> {
        Err(KernelError::unavailable("GPU memory settings are unavailable."))
    }

    fn models_root(&self) -> PathBuf;

    fn is_busy(&self) -> bool {
        false
    }

    /// Worker endpoints plugins may call through `ctx.gpu.call`: inference routes only, never the
    /// worker's control routes (configuration, unload, cancel, progress, language model). The host
    /// that knows the worker lists them; a transport that lists none lets plugins call nothing.
    fn plugin_endpoints(&self) -> Vec<String> {
        Vec::new()
    }
}

pub fn is_worker_oom(message: &str) -> bool {
    let text = message.to_ascii_lowercase();
    ["out of memory", "out of gpu memory", "outofmemoryerror", "vram full",
        "cudnn_status_alloc_failed", "vk_error_out_of_device_memory", "out of device memory",
        "webgpu error scope failed", "[invalid buffer", "ran out of gpu memory"]
        .iter().any(|phrase| text.contains(phrase))
}

/// Default fallback GPU transport when no worker is attached (headless tests / CPU-only runs).
pub struct UnavailableGpuTransport {
    models_root: PathBuf,
}

impl UnavailableGpuTransport {
    pub fn new(models_root: PathBuf) -> Self {
        Self { models_root }
    }
}

impl GpuTransport for UnavailableGpuTransport {
    fn health(&self) -> BoxFuture<'_, KernelResult<Value>> {
        Box::pin(async {
            Ok(json!({
                "ready": false,
                "status": "unavailable",
            }))
        })
    }

    fn call_json(
        &self,
        endpoint: &str,
        _body: Value,
        _cancel: CancelToken,
        _progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<Value>> {
        let ep = endpoint.to_string();
        Box::pin(async move {
            Err(KernelError::unavailable(format!(
                "GPU worker is not attached for endpoint '{ep}'."
            )))
        })
    }

    fn call_raw(
        &self,
        endpoint: &str,
        _body: Value,
        _cancel: CancelToken,
        _progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<RawWorkerResponse>> {
        let ep = endpoint.to_string();
        Box::pin(async move {
            Err(KernelError::unavailable(format!(
                "GPU worker is not attached for endpoint '{ep}'."
            )))
        })
    }

    fn models_root(&self) -> PathBuf {
        self.models_root.clone()
    }
}

// -------------------------------------------------------------------------------------------------
// Safe worker endpoint & model path validation

/// Worker routes no plugin request may reach, whatever the host lists: they configure, unload, cancel
/// or report on the worker, or drive the language model the kernel owns.
const CONTROL_ENDPOINTS: &[&str] = &["/health", "/config", "/progress", "/cancel", "/unload", "/shutdown"];
const CONTROL_PREFIXES: &[&str] = &["/progress/", "/llm/", "/llm"];

fn is_control_endpoint(ep: &str) -> bool {
    CONTROL_ENDPOINTS.contains(&ep) || CONTROL_PREFIXES.iter().any(|p| ep.starts_with(p))
}

/// Validate the shape of a worker endpoint a plugin names (must start with `/`, no `..`, no
/// query/host injection) and refuse the worker's control routes.
pub fn validate_worker_endpoint(endpoint: &str) -> KernelResult<String> {
    let ep = endpoint.trim();
    if !ep.starts_with('/')
        || ep.starts_with("//")
        || ep.contains("..")
        || ep.contains('\\')
        || ep.contains('?')
        || ep.contains('#')
        || ep.chars().any(|c| c.is_whitespace() || (c as u32) < 0x20)
    {
        return Err(KernelError::bad_request(format!(
            "Invalid worker endpoint '{endpoint}'."
        )));
    }
    if is_control_endpoint(ep) {
        return Err(KernelError::forbidden(format!(
            "Plugins can't call the GPU worker's '{}'.",
            short(ep, 80)
        )));
    }
    Ok(ep.to_string())
}

/// The endpoint a plugin's `gpu.call` may reach: one the transport lists in `plugin_endpoints()`.
pub fn plugin_endpoint(gpu: &dyn GpuTransport, endpoint: &str) -> KernelResult<String> {
    let ep = validate_worker_endpoint(endpoint)?;
    let mut allowed = gpu.plugin_endpoints();
    if !allowed.iter().any(|a| a == &ep) {
        allowed.sort();
        let list = if allowed.is_empty() {
            "none".to_string()
        } else {
            allowed.join(", ")
        };
        return Err(KernelError::forbidden(format!(
            "Plugins can't call the GPU worker's '{}' (only {list}).",
            short(&ep, 80)
        )));
    }
    Ok(ep)
}

fn short(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Body keys holding free text (a prompt or style words may start with "/" or name a folder).
const TEXT_KEYS: &[&str] = &["prompt", "negative", "base_prompt", "negative_prompt", "words", "data_b64"];

/// Suffixes of body keys that name a file or folder the worker reads or writes.
const PATH_KEY_WORDS: &[&str] = &["path", "paths", "dir", "dirs", "file", "files", "root", "folder", "bin"];

fn is_text_key(key: Option<&str>) -> bool {
    key.map(|k| TEXT_KEYS.contains(&k.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// A key the worker treats as a file or folder: `*_path`, `*_dir`, `*_file`, `*_root`, `*_bin`,
/// their plurals, or any `out_*` key.
pub fn is_path_key(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    if k == "out" || k.starts_with("out_") {
        return true;
    }
    PATH_KEY_WORDS
        .iter()
        .any(|w| k == *w || k.ends_with(&format!("_{w}")))
}

/// A string that names a place on disk: a drive (`C:\\`, `C:` drive-relative), a leading slash or
/// backslash (rooted or UNC), `@models/`, a home `~`, or a `..` segment.
pub fn is_pathlike(s: &str) -> bool {
    let t = s.trim();
    let b = t.as_bytes();
    if b.is_empty() {
        return false;
    }
    if b[0] == b'/' || b[0] == b'\\' || b[0] == b'~' {
        return true;
    }
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return true;
    }
    if b.len() >= 7 && b[..7].eq_ignore_ascii_case(b"@models") {
        return true;
    }
    t.split(['/', '\\']).any(|seg| seg.trim() == "..")
}

fn refuse_named_file(field: Option<&str>, value: &str) -> KernelError {
    let what = field
        .map(str::to_string)
        .unwrap_or_else(|| short(value, 40));
    let mut err = KernelError::bad_request(format!(
        "The request names a file ('{what}'); plugins give models as $model: references and \
         pictures and outputs as $blob_file / $out_file / $out_dir."
    ));
    if let Some(f) = field {
        err = err.with_field(f.to_string());
    }
    err
}

/// Refuse a plain string a plugin wrote where the worker would read it as a file or folder.
fn check_plain_string(field: Option<&str>, s: &str) -> KernelResult<()> {
    if is_text_key(field) {
        return Ok(());
    }
    let named_by_key = field.map(is_path_key).unwrap_or(false) && !s.trim().is_empty();
    if is_pathlike(s) || named_by_key {
        return Err(refuse_named_file(field, s));
    }
    Ok(())
}

/// Refuse any file or folder a plugin names directly in plain JSON options (no `$` tokens here).
pub fn check_plain_options(val: &Value, field: Option<&str>, depth: usize) -> KernelResult<()> {
    if depth > MAX_REQUEST_DEPTH {
        return Err(KernelError::bad_request("The request is nested too deep."));
    }
    match val {
        Value::String(s) => check_plain_string(field, s),
        Value::Array(arr) => arr
            .iter()
            .try_for_each(|v| check_plain_options(v, field, depth + 1)),
        Value::Object(map) => map
            .iter()
            .try_for_each(|(k, v)| check_plain_options(v, Some(k.as_str()), depth + 1)),
        _ => Ok(()),
    }
}

/// A worker answer without paths: strings that name a place on disk, or that sit under a file or
/// folder key, come back as `null`, so no worker or temp path reaches the plugin.
pub fn scrub_response_paths(val: Value, field: Option<&str>) -> Value {
    match val {
        Value::String(s) => {
            if is_text_key(field) {
                return Value::String(s);
            }
            let by_key = field.map(is_path_key).unwrap_or(false);
            if is_pathlike(&s) || by_key {
                Value::Null
            } else {
                Value::String(s)
            }
        }
        Value::Array(arr) => Value::Array(
            arr.into_iter()
                .map(|v| scrub_response_paths(v, field))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, v)| {
                    let next = if k == "$out_blobs" {
                        v
                    } else {
                        scrub_response_paths(v, Some(k.as_str()))
                    };
                    (k, next)
                })
                .collect(),
        ),
        other => other,
    }
}

const MAX_REQUEST_DEPTH: usize = 32;

/// Resolve a relative model path under `models_root`. The reference itself stays inside: no `..`, hidden or
/// empty segments, absolute paths, drive letters or UNC shares. Links in the models folder are followed: only
/// the user makes them (plugins can't create links), e.g. a junction to models moved to another drive.
pub fn resolve_model_path(models_root: &Path, raw: &str) -> KernelResult<PathBuf> {
    let rel = raw.strip_prefix("$model:").unwrap_or(raw).trim();
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.starts_with('\\')
        || rel.contains(':')
        || rel.contains('\0')
    {
        return Err(KernelError::bad_request(
            "Model path must be a relative path inside the models folder.",
        ));
    }
    let normalized = rel.replace('\\', "/");
    let mut joined = models_root.to_path_buf();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.starts_with('.') {
            return Err(KernelError::bad_request(
                "Model path cannot contain '..', empty, or hidden segments.",
            ));
        }
        joined.push(seg);
    }

    if !joined.exists() {
        return Err(missing_model(&normalized));
    }
    // The worker refuses paths starting with `\\` as network paths, so send `F:\...`, not `\\?\F:\...`.
    std::fs::canonicalize(&joined)
        .map(|path| clean_abs_path(&path))
        .map_err(|e| KernelError::from_io(&e, Some(&joined), None))
}

/// A `$model:` file that isn't there, naming the plugin whose models hold it (`plugins/<name>/...`).
fn missing_model(rel: &str) -> KernelError {
    let mut parts = rel.split('/');
    let owner = match (parts.next(), parts.next()) {
        (Some("plugins"), Some(name)) if parts.next().is_some() => Some(name),
        _ => None,
    };
    KernelError::not_found(match owner {
        Some(name) => format!(
            "The model file '{rel}' isn't downloaded. It comes with the '{name}' plugin's models: download them in Models first."
        ),
        None => format!("The model file '{rel}' isn't downloaded. Download it in Models first."),
    })
}

/// A body key the worker writes to: `out`, `out_*`, `output*` or `*_out`.
fn is_output_key(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    k == "out" || k.starts_with("out_") || k.starts_with("output") || k.ends_with("_out")
}

// -------------------------------------------------------------------------------------------------
// Blob-aware JSON marshalling for GPU payloads & responses

/// Default threshold above which returned base64 binary fields are stored in `BlobStore`
/// as `{"$blob": id}` instead of crossing back into JS as giant strings (64 KiB).
pub const DEFAULT_RESPONSE_BLOB_THRESHOLD: usize = 64 * 1024;

static GPU_CALL_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validate a temporary file extension strictly against `^\.[a-z0-9]{1,8}$`.
pub fn sanitize_temp_ext(raw: &str) -> KernelResult<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    let ok = bytes.len() >= 2
        && bytes.len() <= 9
        && bytes[0] == b'.'
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit());
    if !ok {
        return Err(KernelError::bad_request(format!(
            "Invalid temp file extension '{raw}': expected '.' followed by 1 to 8 lowercase letters or digits."
        )));
    }
    Ok(trimmed.to_string())
}

fn clean_abs_path(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    #[cfg(windows)]
    {
        // Drop the verbatim prefix of a local path; a `\\?\UNC\` network path stays as it is.
        let s = abs.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\").filter(|rest| !rest.starts_with(r"UNC\")) {
            return PathBuf::from(stripped);
        }
    }
    abs
}

/// Scoped RAII temp directory `<data_dir>/tmp/gpu-call-<seq>/` cleaned up automatically on `Drop`.
pub struct GpuTempDir {
    path: PathBuf,
}

impl GpuTempDir {
    pub fn create_under(data_dir: &Path) -> KernelResult<Self> {
        let tmp_root = clean_abs_path(&data_dir.join("tmp"));
        fs::create_dir_all(&tmp_root)
            .map_err(|e| KernelError::from_io(&e, Some(&tmp_root), None))?;
        if is_link(&tmp_root) {
            return Err(KernelError::forbidden("Temp directory cannot be a link."));
        }
        for _ in 0..64 {
            let seq = GPU_CALL_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = tmp_root.join(format!("gpu-call-{seq}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(KernelError::from_io(&e, Some(&dir), None)),
            }
        }
        Err(KernelError::internal(
            "Could not allocate a unique temporary directory for worker call.",
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for GpuTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct OutFileEntry {
    key: String,
    path: PathBuf,
}

struct OutDirEntry {
    key: String,
    path: PathBuf,
}

/// Holds lazily created RAII temp workspace and output file/dir bindings for a single worker call.
pub struct GpuCallTempScope {
    data_dir: PathBuf,
    temp_dir: Option<GpuTempDir>,
    in_seq: usize,
    out_seq: usize,
    dir_seq: usize,
    out_files: Vec<OutFileEntry>,
    out_dirs: Vec<OutDirEntry>,
}

impl GpuCallTempScope {
    pub fn new(data_dir: PathBuf) -> Self {
        Self {
            data_dir,
            temp_dir: None,
            in_seq: 0,
            out_seq: 0,
            dir_seq: 0,
            out_files: Vec::new(),
            out_dirs: Vec::new(),
        }
    }

    pub fn temp_dir_path(&self) -> Option<&Path> {
        self.temp_dir.as_ref().map(GpuTempDir::path)
    }

    fn ensure_dir(&mut self) -> KernelResult<&Path> {
        if self.temp_dir.is_none() {
            self.temp_dir = Some(GpuTempDir::create_under(&self.data_dir)?);
        }
        Ok(self.temp_dir.as_ref().unwrap().path())
    }

    fn write_input_blob(&mut self, bytes: &[u8], ext: &str) -> KernelResult<PathBuf> {
        let ext = sanitize_temp_ext(ext)?;
        let idx = self.in_seq;
        self.in_seq += 1;
        let path = self.ensure_dir()?.join(format!("in_{idx}{ext}"));
        if is_link(&path) {
            return Err(KernelError::forbidden("Refused to write linked temp file."));
        }
        fs::write(&path, bytes).map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
        Ok(path)
    }

    fn alloc_output_file(&mut self, key: String, ext: &str) -> KernelResult<PathBuf> {
        let ext = sanitize_temp_ext(ext)?;
        let idx = self.out_seq;
        self.out_seq += 1;
        let path = self.ensure_dir()?.join(format!("out_{idx}{ext}"));
        self.out_files.push(OutFileEntry {
            key,
            path: path.clone(),
        });
        Ok(path)
    }

    fn alloc_output_dir(&mut self, key: String) -> KernelResult<PathBuf> {
        let idx = self.dir_seq;
        self.dir_seq += 1;
        let path = self.ensure_dir()?.join(format!("dir_{idx}"));
        fs::create_dir_all(&path).map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
        self.out_dirs.push(OutDirEntry {
            key,
            path: path.clone(),
        });
        Ok(path)
    }

    /// Read any worker-created output files and directories into `blobs`, returning the
    /// `"$out_blobs"` map (or `None` when no `$out_file` / `$out_dir` markers were used).
    pub fn collect_outputs(&self, blobs: &mut BlobStore) -> KernelResult<Option<Map<String, Value>>> {
        if self.out_files.is_empty() && self.out_dirs.is_empty() {
            return Ok(None);
        }
        let mut out_blobs = Map::new();
        for entry in &self.out_files {
            if entry.path.is_file() && !is_link(&entry.path) {
                let handle = blobs.from_file(&entry.path)?;
                out_blobs.insert(entry.key.clone(), handle.to_value());
            }
        }
        for entry in &self.out_dirs {
            if !entry.path.is_dir() || is_link(&entry.path) {
                continue;
            }
            let rd = fs::read_dir(&entry.path)
                .map_err(|e| KernelError::from_io(&e, Some(&entry.path), None))?;
            let mut files: Vec<(String, PathBuf)> = Vec::new();
            for item in rd.flatten() {
                let p = item.path();
                if is_link(&p) || !p.is_file() {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if name.starts_with('.') {
                    continue;
                }
                files.push((name.to_string(), p));
            }
            files.sort_by(|a, b| a.0.cmp(&b.0));
            let mut dir_map = Map::new();
            for (name, p) in files {
                let handle = blobs.from_file(&p)?;
                dir_map.insert(name, handle.to_value());
            }
            out_blobs.insert(entry.key.clone(), Value::Object(dir_map));
        }
        Ok(Some(out_blobs))
    }
}

fn extract_blob_id(val: &Value) -> KernelResult<String> {
    if let Some(handle) = BlobHandle::from_value(val) {
        return Ok(handle.id);
    }
    if let Some(id) = val.as_str() {
        if !id.is_empty() {
            return Ok(id.to_string());
        }
    }
    Err(KernelError::bad_request(
        "Expected a blob handle ({$blob: id}) or blob id string.",
    ))
}

/// Walk a JSON payload replacing:
/// - `{"$blob": id}` -> standard base64 string of the blob's bytes
/// - `{"$blob_data_url": id, "mime"?: "..."}` -> `data:<mime>;base64,...`
/// - `"$model:<rel>"` -> validated absolute path string inside `models_root`
///
/// Any other string that names a file or folder (see [`is_pathlike`], [`is_path_key`]) is refused:
/// the worker only ever reads and writes paths the kernel produced from `$` tokens.
pub fn marshal_request_value(
    val: &Value,
    blobs: &BlobStore,
    models_root: &Path,
) -> KernelResult<Value> {
    marshal_request_inner(val, None, None, 0, blobs, models_root, None)
}

/// Walk a JSON payload like [`marshal_request_value`] while also resolving temp-file markers:
/// - `{"$blob_file": {"$blob": "<id>"} | "<id>", "ext"?: ".png"}` -> `<tmp>/in_<n><ext>`
/// - `{"$out_file": ".png" | {"ext": ".png", "key"?: "out"}}` -> `<tmp>/out_<n><ext>`
/// - `{"$out_dir": "views" | {"key": "views"} | true}` -> `<tmp>/dir_<n>`
/// - `"$model:<rel>"` -> validated absolute path string inside `models_root` everywhere in the tree.
pub fn marshal_request_with_temp(
    val: &Value,
    blobs: &BlobStore,
    models_root: &Path,
    temp_scope: &mut GpuCallTempScope,
) -> KernelResult<Value> {
    marshal_request_inner(val, None, None, 0, blobs, models_root, Some(temp_scope))
}

/// `parent_key` names default output keys (`key_<idx>` inside arrays); `field` is the nearest object
/// key, which decides whether a plain string would be read as a file.
fn marshal_request_inner(
    val: &Value,
    parent_key: Option<&str>,
    field: Option<&str>,
    depth: usize,
    blobs: &BlobStore,
    models_root: &Path,
    mut temp_scope: Option<&mut GpuCallTempScope>,
) -> KernelResult<Value> {
    if depth > MAX_REQUEST_DEPTH {
        return Err(KernelError::bad_request("The request is nested too deep."));
    }
    if let Some(handle) = BlobHandle::from_value(val) {
        let bytes = blobs.get_handle(&handle)?;
        return Ok(Value::String(B64.encode(bytes)));
    }
    match val {
        Value::String(s) => {
            if s.starts_with("$model:") {
                if field.map(is_output_key).unwrap_or(false) {
                    let f = field.unwrap_or_default().to_string();
                    return Err(KernelError::bad_request(format!(
                        "'{f}' is an output: a $model: file is only ever read. Write outputs to $out_file / $out_dir."
                    ))
                    .with_field(f));
                }
                let p = resolve_model_path(models_root, s)?;
                Ok(Value::String(p.to_string_lossy().into_owned()))
            } else {
                check_plain_string(field, s)?;
                Ok(Value::String(s.clone()))
            }
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let child_key = parent_key.map(|pk| format!("{pk}_{idx}"));
                let next = marshal_request_inner(
                    item,
                    child_key.as_deref(),
                    field,
                    depth + 1,
                    blobs,
                    models_root,
                    temp_scope.as_deref_mut(),
                )?;
                out.push(next);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            if let Some(id) = map.get("$blob_data_url").and_then(|v| v.as_str()) {
                let mime = map
                    .get("mime")
                    .and_then(|v| v.as_str())
                    .unwrap_or("image/png");
                let bytes = blobs.get(id)?;
                return Ok(Value::String(format!("data:{mime};base64,{}", B64.encode(bytes))));
            }
            if let Some(bf_val) = map.get("$blob_file") {
                let scope = temp_scope.ok_or_else(|| {
                    KernelError::bad_request("$blob_file requires a temp-scoped worker call.")
                })?;
                let id = extract_blob_id(bf_val)?;
                let ext = map.get("ext").and_then(|v| v.as_str()).unwrap_or(".bin");
                let bytes = blobs.get(&id)?;
                let path = scope.write_input_blob(bytes, ext)?;
                return Ok(Value::String(path.to_string_lossy().into_owned()));
            }
            if let Some(of_val) = map.get("$out_file") {
                let scope = temp_scope.ok_or_else(|| {
                    KernelError::bad_request("$out_file requires a temp-scoped worker call.")
                })?;
                let (ext, explicit_key) = match of_val {
                    Value::String(ext_s) => (
                        ext_s.as_str(),
                        map.get("key")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    ),
                    Value::Object(spec) => (
                        spec.get("ext").and_then(|v| v.as_str()).unwrap_or(".bin"),
                        spec.get("key")
                            .or_else(|| map.get("key"))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    ),
                    Value::Bool(true) | Value::Null => (
                        ".bin",
                        map.get("key")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    ),
                    _ => {
                        return Err(KernelError::bad_request(
                            "$out_file must be an extension string (e.g. '.png') or { ext, key? }.",
                        ));
                    }
                };
                let key = explicit_key
                    .or_else(|| parent_key.map(str::to_string))
                    .unwrap_or_else(|| format!("out_{}", scope.out_seq));
                let path = scope.alloc_output_file(key, ext)?;
                return Ok(Value::String(path.to_string_lossy().into_owned()));
            }
            if let Some(od_val) = map.get("$out_dir") {
                let scope = temp_scope.ok_or_else(|| {
                    KernelError::bad_request("$out_dir requires a temp-scoped worker call.")
                })?;
                let explicit_key = match od_val {
                    Value::String(k) => {
                        let t = k.trim();
                        if t.is_empty() {
                            None
                        } else {
                            Some(t.to_string())
                        }
                    }
                    Value::Object(spec) => spec
                        .get("key")
                        .or_else(|| map.get("key"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    Value::Bool(true) | Value::Null => map
                        .get("key")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    _ => {
                        return Err(KernelError::bad_request(
                            "$out_dir must be a key string, true, or { key }.",
                        ));
                    }
                };
                let key = explicit_key
                    .or_else(|| parent_key.map(str::to_string))
                    .unwrap_or_else(|| format!("dir_{}", scope.dir_seq));
                let path = scope.alloc_output_dir(key)?;
                return Ok(Value::String(path.to_string_lossy().into_owned()));
            }
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let next = marshal_request_inner(
                    v,
                    Some(k.as_str()),
                    Some(k.as_str()),
                    depth + 1,
                    blobs,
                    models_root,
                    temp_scope.as_deref_mut(),
                )?;
                out.insert(k.clone(), next);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

/// Metadata from the checked response, reduced to diagnostic JSON.
pub fn diagnostic_result(value: &Value) -> Option<Value> {
    match value {
        Value::Object(fields) => {
            if fields.keys().any(|key| key.starts_with('$')) && !fields.contains_key("$out_blobs") {
                return None;
            }
            Some(Value::Object(fields.iter().filter_map(|(key, value)| {
                if key.starts_with(['$', '_']) || is_path_key(key) || is_pathlike(key)
                    || key.contains(['/', '\\']) || key.ends_with("_b64")
                {
                    return None;
                }
                diagnostic_result(value).map(|value| (key.clone(), value))
            }).collect()))
        }
        Value::Array(items) => Some(Value::Array(items.iter().filter_map(diagnostic_result).collect())),
        Value::String(text) if is_pathlike(text) || text.contains(['/', '\\']) => None,
        other => Some(other.clone()),
    }
}

/// Execute a plugin's JSON worker call: only an endpoint the transport lists for plugins, with scoped
/// zero-copy blob/temp-file marshalling, path refusal, a path-free answer, and automatic RAII
/// temp-directory cleanup under `<data_dir>/tmp/gpu-call-<seq>/`.
pub async fn call_json(
    gpu: &dyn GpuTransport,
    endpoint: &str,
    raw_body: &Value,
    blobs: &Mutex<BlobStore>,
    data_dir: &Path,
    cancel: CancelToken,
    progress: Option<ProgressFn>,
    model_dir: Option<PathBuf>,
) -> KernelResult<(Value, f64)> {
    call_json_for_turn(gpu, endpoint, raw_body, blobs, data_dir, cancel, progress, model_dir, None).await
}

pub(crate) async fn call_json_for_turn(
    gpu: &dyn GpuTransport, endpoint: &str, raw_body: &Value, blobs: &Mutex<BlobStore>,
    data_dir: &Path, cancel: CancelToken, progress: Option<ProgressFn>,
    model_dir: Option<PathBuf>, turn: Option<GpuTurn>,
) -> KernelResult<(Value, f64)> {
    let ep = plugin_endpoint(gpu, endpoint)?;
    let models_root = gpu.models_root();
    let mut temp_scope = GpuCallTempScope::new(data_dir.to_path_buf());
    let marshalled = {
        let guard = blobs.lock().unwrap();
        if let Some(dir) = model_dir {
            let mut raw_body = raw_body.clone();
            raw_body["model_dir"] = Value::Null;
            let mut body = marshal_request_with_temp(&raw_body, &guard, &models_root, &mut temp_scope)?;
            body["model_dir"] = Value::String(dir.to_string_lossy().into_owned());
            body
        } else {
            marshal_request_with_temp(raw_body, &guard, &models_root, &mut temp_scope)?
        }
    };
    let started = std::time::Instant::now();
    let call = match turn {
        Some(turn) => gpu.call_json_held(&ep, marshalled, cancel, progress, turn),
        None => gpu.call_json(&ep, marshalled, cancel, progress),
    };
    let resp = call.await.map_err(|mut error| {
        error.message = crate::plugins::host::scrub_worker_paths(&error.message);
        error
    })?;
    let elapsed_s = started.elapsed().as_secs_f64();
    let mut guard = blobs.lock().unwrap();
    let unmarshalled = unmarshal_response_value(resp, &mut guard, DEFAULT_RESPONSE_BLOB_THRESHOLD)?;
    let mut mapped = scrub_response_paths(unmarshalled, None);
    if let Some(out_blobs) = temp_scope.collect_outputs(&mut guard)? {
        match &mut mapped {
            Value::Object(map) => {
                map.insert("$out_blobs".into(), Value::Object(out_blobs));
            }
            _ => {
                mapped = json!({
                    "value": mapped,
                    "$out_blobs": out_blobs,
                });
            }
        }
    }
    drop(guard);
    drop(temp_scope);
    Ok((mapped, elapsed_s))
}

/// Convert large returned binary fields (`*_b64`, `image_b64`, `png_b64`, `mesh_b64`, `data_b64`,
/// `bytes_b64`, or explicit `{"$b64": "..."}` objects) into `{"$blob": id}` handles inside `blobs`.
pub fn unmarshal_response_value(
    val: Value,
    blobs: &mut BlobStore,
    threshold_bytes: usize,
) -> KernelResult<Value> {
    match val {
        Value::Object(map) => {
            if map.len() == 1 {
                if let Some(b64) = map.get("$b64").and_then(|v| v.as_str()) {
                    let bytes = B64
                        .decode(b64)
                        .map_err(|e| KernelError::internal(format!("Invalid base64 from worker: {e}")))?;
                    let handle = blobs.insert(bytes)?;
                    return Ok(handle.to_value());
                }
            }
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if is_binary_b64_key(&k) {
                    if let Some(s) = v.as_str() {
                        if s.len() >= threshold_bytes || k.ends_with("_b64") {
                            if let Ok(bytes) = B64.decode(s) {
                                let handle = blobs.insert(bytes)?;
                                let blob_key = k
                                    .strip_suffix("_b64")
                                    .map(|stem| format!("{stem}_blob"))
                                    .unwrap_or_else(|| k.clone());
                                out.insert(blob_key, handle.to_value());
                                continue;
                            }
                        }
                    }
                }
                out.insert(k, unmarshal_response_value(v, blobs, threshold_bytes)?);
            }
            Ok(Value::Object(out))
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(unmarshal_response_value(item, blobs, threshold_bytes)?);
            }
            Ok(Value::Array(out))
        }
        other => Ok(other),
    }
}

fn is_binary_b64_key(key: &str) -> bool {
    key.ends_with("_b64") || key == "b64_json"
}

// -------------------------------------------------------------------------------------------------
// ONNX Tensor Bridge (Contract C1: all 11 NdDtype variants)

/// Encode an `NdBuffer` into worker ONNX Contract C1 wire format:
/// `{"dtype": "<dtype>", "shape": [...], "data_b64": "<base64>"}`.
pub fn nd_to_onnx_tensor(buf: &NdBuffer) -> Value {
    json!({
        "dtype": buf.dtype.as_str(),
        "shape": buf.shape,
        "data_b64": B64.encode(&buf.data),
    })
}

/// Decode a worker ONNX Contract C1 tensor object back into a validated `NdBuffer`.
pub fn onnx_tensor_to_nd(val: &Value) -> KernelResult<NdBuffer> {
    let obj = val
        .as_object()
        .ok_or_else(|| KernelError::internal("ONNX output tensor must be a JSON object."))?;
    let dtype_str = obj
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| KernelError::internal("ONNX output tensor missing 'dtype'."))?;
    let dtype = NdDtype::parse(dtype_str).ok_or_else(|| {
        KernelError::internal(format!("Unsupported ONNX output dtype '{dtype_str}'."))
    })?;
    let shape_arr = obj
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::internal("ONNX output tensor missing 'shape'."))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for d in shape_arr {
        let dim = d
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| KernelError::internal("ONNX output shape contains invalid dimension."))?;
        shape.push(dim);
    }
    let data_b64 = obj
        .get("data_b64")
        .and_then(|v| v.as_str())
        .ok_or_else(|| KernelError::internal("ONNX output tensor missing 'data_b64'."))?;
    let raw = B64
        .decode(data_b64)
        .map_err(|e| KernelError::internal(format!("Invalid ONNX base64 tensor bytes: {e}")))?;
    NdBuffer::new(dtype, shape, raw).map_err(KernelError::internal)
}

/// Validate an ONNX model path stays strictly inside `models_root` and ends in `.onnx`.
pub fn resolve_onnx_model_path(models_root: &Path, model: &str) -> KernelResult<PathBuf> {
    let path = resolve_model_path(models_root, model)?;
    let is_onnx = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("onnx"))
        .unwrap_or(false);
    if !is_onnx {
        return Err(KernelError::bad_request(
            "ONNX model path must point to a .onnx file inside the models folder.",
        ));
    }
    Ok(path)
}

/// Run a single-pass `/onnx/run` inference call with validated model sandboxing and all-11-dtype support.
pub async fn onnx_run(
    gpu: &dyn GpuTransport,
    model_rel: &str,
    inputs: &HashMap<String, NdBuffer>,
    outputs_wanted: Option<&[String]>,
    device: Option<&str>,
    cancel: CancelToken,
    progress: Option<ProgressFn>,
) -> KernelResult<HashMap<String, NdBuffer>> {
    if cancel.load(Ordering::SeqCst) {
        return Err(KernelError::cancelled("Stopped."));
    }
    let model_path = resolve_onnx_model_path(&gpu.models_root(), model_rel)?;
    let mut encoded_inputs = Map::new();
    for (name, buf) in inputs {
        encoded_inputs.insert(name.clone(), nd_to_onnx_tensor(buf));
    }
    let mut payload = Map::new();
    payload.insert(
        "model_path".into(),
        Value::String(model_path.to_string_lossy().into_owned()),
    );
    payload.insert("inputs".into(), Value::Object(encoded_inputs));
    if let Some(outs) = outputs_wanted {
        payload.insert("outputs".into(), json!(outs));
    }
    if let Some(dev) = device {
        check_plain_string(Some("device"), dev)?;
        payload.insert("device".into(), Value::String(dev.to_string()));
    }

    let resp = gpu
        .call_json("/onnx/run", Value::Object(payload), cancel, progress)
        .await?;
    decode_onnx_outputs(&resp)
}

/// Run an iterative `/onnx/generate` inference call (autoregressive / kv-cached ONNX models).
pub async fn onnx_generate(
    gpu: &dyn GpuTransport,
    model_rel: &str,
    inputs: &HashMap<String, NdBuffer>,
    options: &Map<String, Value>,
    cancel: CancelToken,
    progress: Option<ProgressFn>,
) -> KernelResult<Value> {
    if cancel.load(Ordering::SeqCst) {
        return Err(KernelError::cancelled("Stopped."));
    }
    let opts_value = Value::Object(options.clone());
    check_plain_options(&opts_value, None, 0)?;
    let model_path = resolve_onnx_model_path(&gpu.models_root(), model_rel)?;
    let mut encoded_inputs = Map::new();
    for (name, buf) in inputs {
        encoded_inputs.insert(name.clone(), nd_to_onnx_tensor(buf));
    }
    let mut payload = options.clone();
    payload.insert(
        "model_path".into(),
        Value::String(model_path.to_string_lossy().into_owned()),
    );
    payload.insert("inputs".into(), Value::Object(encoded_inputs));
    let resp = gpu
        .call_json("/onnx/generate", Value::Object(payload), cancel, progress)
        .await?;
    if was_interrupted(&resp) {
        return Err(KernelError::cancelled("Stopped."));
    }
    Ok(scrub_response_paths(resp, None))
}

/// The worker answers `{"interrupted": true}` when Stop reached it mid-run.
fn was_interrupted(resp: &Value) -> bool {
    resp.get("interrupted").and_then(|v| v.as_bool()) == Some(true)
}

fn decode_onnx_outputs(resp: &Value) -> KernelResult<HashMap<String, NdBuffer>> {
    if was_interrupted(resp) {
        return Err(KernelError::cancelled("Stopped."));
    }
    let outputs_obj = resp
        .get("outputs")
        .and_then(|v| v.as_object())
        .or_else(|| resp.as_object())
        .ok_or_else(|| KernelError::internal("ONNX worker returned malformed outputs."))?;
    let mut out = HashMap::with_capacity(outputs_obj.len());
    for (name, val) in outputs_obj {
        if val.is_object() && val.get("dtype").is_some() && val.get("data_b64").is_some() {
            out.insert(name.clone(), onnx_tensor_to_nd(val)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use polysprite_plugin_engine::ALL_DTYPES;
    use crate::errors::ErrorCode;

    #[test]
    fn onnx_roundtrip_covers_all_11_dtypes() {
        for &dtype in ALL_DTYPES {
            let item_sz = dtype.item_size();
            let raw: Vec<u8> = (0..(6 * item_sz)).map(|i| (i as u8).wrapping_mul(17)).collect();
            let buf = NdBuffer::new(dtype, vec![2, 3], raw.clone()).unwrap();
            let wire = nd_to_onnx_tensor(&buf);
            assert_eq!(wire["dtype"], dtype.as_str());
            assert_eq!(wire["shape"], json!([2, 3]));
            let back = onnx_tensor_to_nd(&wire).unwrap();
            assert_eq!(back, buf);
        }
    }

    #[test]
    fn model_path_sandboxing_blocks_escapes_and_non_onnx() {
        let root = std::env::temp_dir().join(format!("ps_models_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("seg")).unwrap();
        std::fs::write(root.join("seg").join("net.onnx"), b"fake").unwrap();

        assert!(resolve_onnx_model_path(&root, "seg/net.onnx").is_ok());
        assert!(resolve_onnx_model_path(&root, "$model:seg/net.onnx").is_ok());
        assert!(resolve_onnx_model_path(&root, "../evil.onnx").is_err());
        assert!(resolve_onnx_model_path(&root, "/abs/net.onnx").is_err());
        assert!(resolve_onnx_model_path(&root, "seg/net.bin").is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn model_refs_stay_relative_and_follow_the_users_links() {
        let base = std::env::temp_dir().join(format!("ps_models_inside_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("models");
        std::fs::create_dir_all(root.join("plugins").join("painter").join("net")).unwrap();
        std::fs::write(root.join("plugins/painter/net/w.bin"), b"w").unwrap();
        std::fs::write(base.join("secret.bin"), b"s").unwrap();

        // Another plugin's model files are readable inputs.
        let ok = resolve_model_path(&root, "$model:plugins/painter/net/w.bin").unwrap();
        assert!(ok.starts_with(clean_abs_path(&std::fs::canonicalize(&root).unwrap())));
        // The worker refuses `\\`-prefixed paths as network paths: a local model never gets the verbatim prefix.
        assert!(!ok.to_string_lossy().starts_with(r"\\"), "{}", ok.display());
        for bad in [
            "$model:../secret.bin",
            "$model:plugins/../../secret.bin",
            "$model:/secret.bin",
            "$model:\\secret.bin",
            "$model:C:/secret.bin",
            "$model:plugins/./painter/net/w.bin",
            "$model:",
        ] {
            assert!(resolve_model_path(&root, bad).is_err(), "{bad} must be refused");
        }
        // A link the user made in the models folder is followed, e.g. a junction to models on another drive.
        let moved = base.join("other-drive").join("painter");
        std::fs::create_dir_all(&moved).unwrap();
        std::fs::write(moved.join("v.bin"), b"v").unwrap();
        #[cfg(windows)]
        let linked = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(root.join("plugins").join("moved"))
            .arg(&moved)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&moved, root.join("plugins").join("moved")).is_ok();
        assert!(linked, "the test makes a junction in the models folder");
        let got = resolve_model_path(&root, "$model:plugins/moved/v.bin").unwrap();
        assert_eq!(got, clean_abs_path(&std::fs::canonicalize(moved.join("v.bin")).unwrap()));
        assert!(resolve_model_path(&root, "$model:plugins/moved/../../secret.bin").is_err());
        let _ = std::fs::remove_dir(root.join("plugins").join("moved"));

        // A missing file names the plugin whose models hold it.
        let err = resolve_model_path(&root, "$model:plugins/painter/net/missing.bin").unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains("'painter' plugin"), "{}", err.message);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_model_ref_is_never_an_output_path() {
        let base = std::env::temp_dir().join(format!("ps_models_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("plugins/painter")).unwrap();
        std::fs::write(base.join("plugins/painter/w.bin"), b"w").unwrap();
        let store = BlobStore::new();
        let ok = marshal_request_value(&json!({ "dit_path": "$model:plugins/painter/w.bin" }), &store, &base);
        assert!(ok.is_ok(), "an input model path is fine");
        for key in ["out", "out_path", "output", "output_dir", "mesh_out"] {
            let body = json!({ "nested": [{ key: "$model:plugins/painter/w.bin" }] });
            let err = marshal_request_value(&body, &store, &base).unwrap_err();
            assert_eq!(err.code, ErrorCode::BadRequest, "{key}");
            assert!(err.message.contains("only ever read"), "{key}: {}", err.message);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn blob_marshalling_resolves_and_extracts() {
        let root = std::env::temp_dir().join(format!("ps_blob_gpu_{}", std::process::id()));
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub").join("net.onnx"), b"onnx").unwrap();
        let mut store = BlobStore::new();
        let h = store.insert(vec![1u8, 2, 3, 4]).unwrap();
        let req = json!({
            "image": h.to_value(),
            "model": "$model:sub/net.onnx",
        });
        let marshalled = marshal_request_value(&req, &store, &root).unwrap();
        assert_eq!(marshalled["image"], B64.encode([1u8, 2, 3, 4]));
        assert!(marshalled["model"].as_str().unwrap().ends_with("net.onnx"));

        let resp = json!({
            "image_b64": B64.encode([9u8, 8, 7, 6]),
            "ok": true,
        });
        let unmarshalled = unmarshal_response_value(resp, &mut store, 1).unwrap();
        let out_handle = BlobHandle::from_value(&unmarshalled["image_blob"]).unwrap();
        assert_eq!(store.get_handle(&out_handle).unwrap(), &[9u8, 8, 7, 6]);
    }

    struct TempCaptureGpu {
        models_root: PathBuf,
        captured: Mutex<Vec<(String, Value)>>,
        fail_call: AtomicBool,
    }

    impl GpuTransport for TempCaptureGpu {
        fn health(&self) -> BoxFuture<'_, KernelResult<Value>> {
            Box::pin(async { Ok(json!({ "ok": true })) })
        }

        fn call_json(
            &self,
            endpoint: &str,
            body: Value,
            _cancel: CancelToken,
            _progress: Option<ProgressFn>,
        ) -> BoxFuture<'_, KernelResult<Value>> {
            let ep = endpoint.to_string();
            let should_fail = self.fail_call.load(Ordering::SeqCst);
            self.captured.lock().unwrap().push((ep.clone(), body.clone()));
            Box::pin(async move {
                if should_fail {
                    return Err(KernelError::internal("simulated worker failure"));
                }
                if ep == "/worker/process" {
                    let in_a = fs::read(body["image_path"].as_str().unwrap()).unwrap();
                    let in_b = fs::read(body["extra_path"].as_str().unwrap()).unwrap();
                    let mut combined = in_a;
                    combined.extend_from_slice(&in_b);
                    fs::write(body["out_path"].as_str().unwrap(), &combined).unwrap();
                    fs::write(body["mesh_path"].as_str().unwrap(), b"MESH_BYTES").unwrap();
                    let dir = PathBuf::from(body["out_dir"].as_str().unwrap());
                    fs::write(dir.join("view_b.png"), b"VIEW_B").unwrap();
                    fs::write(dir.join("view_a.png"), b"VIEW_A").unwrap();
                    return Ok(json!({ "ok": true }));
                }
                if ep == "/onnx/run" {
                    return Ok(json!({ "outputs": body["inputs"] }));
                }
                Ok(json!({ "ok": true, "echo_model_path": body["model_path"] }))
            })
        }

        fn call_raw(
            &self,
            _endpoint: &str,
            _body: Value,
            _cancel: CancelToken,
            _progress: Option<ProgressFn>,
        ) -> BoxFuture<'_, KernelResult<RawWorkerResponse>> {
            Box::pin(async { Err(KernelError::not_found("unused")) })
        }

        fn models_root(&self) -> PathBuf {
            self.models_root.clone()
        }

        fn plugin_endpoints(&self) -> Vec<String> {
            vec!["/worker/process".into(), "/worker/echo".into(), "/config".into()]
        }
    }

    fn capture_gpu(root: &Path) -> TempCaptureGpu {
        TempCaptureGpu {
            models_root: root.to_path_buf(),
            captured: Mutex::new(Vec::new()),
            fail_call: AtomicBool::new(false),
        }
    }

    #[tokio::test]
    async fn plugin_calls_reach_only_listed_inference_endpoints() {
        let root = std::env::temp_dir().join(format!("ps_gpu_allow_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let gpu = capture_gpu(&root);
        let blobs = Mutex::new(BlobStore::new());
        let cancel: CancelToken = Arc::new(AtomicBool::new(false));
        let body = json!({ "steps": 4 });

        let ok = call_json(&gpu, "/worker/echo", &body, &blobs, &root, Arc::clone(&cancel), None, None).await;
        assert!(ok.is_ok(), "{ok:?}");

        // Not listed by the transport.
        let err = call_json(&gpu, "/worker/other", &body, &blobs, &root, Arc::clone(&cancel), None, None)
            .await
            .unwrap_err();
        assert_eq!(err.status, 403);
        assert!(err.message.contains("Plugins can't call the GPU worker's '/worker/other'"), "{}", err.message);
        assert!(err.message.contains("/worker/echo"), "{}", err.message);

        // Control routes are refused even when a transport lists one by mistake.
        for ep in ["/config", "/unload", "/cancel", "/progress", "/progress/preview", "/llm/load", "/llm/generate", "/health"] {
            let err = call_json(&gpu, ep, &body, &blobs, &root, Arc::clone(&cancel), None, None)
                .await
                .unwrap_err();
            assert_eq!(err.status, 403, "{ep}");
            assert!(validate_worker_endpoint(ep).is_err(), "{ep}");
        }
        // Nothing reached the worker but the allowed call.
        let calls = gpu.captured.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "/worker/echo");

        // A transport that lists nothing lets plugins call nothing.
        let none = UnavailableGpuTransport::new(root.clone());
        let err = plugin_endpoint(&none, "/worker/echo").unwrap_err();
        assert!(err.message.contains("(only none)"), "{}", err.message);
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn plugin_bodies_never_name_files_and_answers_carry_no_paths() {
        let root = std::env::temp_dir().join(format!("ps_gpu_paths_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let gpu = capture_gpu(&root);
        let blobs = Mutex::new(BlobStore::new());
        let cancel: CancelToken = Arc::new(AtomicBool::new(false));

        let refused = [
            json!({ "out_path": "C:\\Windows\\evil.png" }),
            json!({ "anything": "C:\\Windows\\System32" }),
            json!({ "anything": "C:Windows" }),
            json!({ "anything": "/etc/passwd" }),
            json!({ "anything": "\\\\server\\share\\x" }),
            json!({ "anything": "\\\\?\\C:\\x" }),
            json!({ "anything": "@models/plugins/other/x.onnx" }),
            json!({ "anything": "weights/../../x" }),
            json!({ "anything": "~/x" }),
            json!({ "out_path": "relative.png" }),
            json!({ "out_paths": ["a.png"] }),
            json!({ "model_dir": "shape" }),
            json!({ "latent_bin": "x.bin" }),
            json!({ "out_mesh": "x" }),
            json!({ "nested": { "deep": [{ "image_path": "x.png" }] } }),
            json!({ "loras": [{ "path": "x.safetensors", "strength": 1.0 }] }),
        ];
        for body in refused {
            let err = call_json(&gpu, "/worker/echo", &body, &blobs, &root, Arc::clone(&cancel), None, None)
                .await
                .unwrap_err();
            assert_eq!(err.status, 400, "{body}");
            assert!(err.message.contains("The request names a file"), "{}", err.message);
        }
        assert!(gpu.captured.lock().unwrap().is_empty(), "a refused body reached the worker");

        // Free text, plain values, empty path keys and tokens pass.
        let fine = json!({
            "prompt": "/a man with C:\\ on his shirt, ../ stairs",
            "negative": "~bad",
            "sampler": "euler_a",
            "preview_tae_path": "",
            "skeleton_path": null,
            "steps": 6,
        });
        let (resp, _) = call_json(&gpu, "/worker/echo", &fine, &blobs, &root, Arc::clone(&cancel), None, None)
            .await
            .unwrap();
        assert_eq!(resp["ok"], true);

        // Answers come back without paths.
        let scrubbed = scrub_response_paths(
            json!({
                "out_path": "C:\\tmp\\gpu-call-1\\out_0.png",
                "where": "/home/x",
                "info": { "model_dir": "rel", "note": "fine" },
                "text": "hello",
                "prompt": "/keep",
                "list": ["C:\\a", "b"],
            }),
            None,
        );
        assert_eq!(scrubbed["out_path"], Value::Null);
        assert_eq!(scrubbed["where"], Value::Null);
        assert_eq!(scrubbed["info"]["model_dir"], Value::Null);
        assert_eq!(scrubbed["info"]["note"], "fine");
        assert_eq!(scrubbed["text"], "hello");
        assert_eq!(scrubbed["prompt"], "/keep");
        assert_eq!(scrubbed["list"], json!([null, "b"]));
        let _ = fs::remove_dir_all(&root);
    }

    struct OnnxGpu {
        models_root: PathBuf,
        captured: Mutex<Vec<Value>>,
        answer: Value,
    }

    impl GpuTransport for OnnxGpu {
        fn health(&self) -> BoxFuture<'_, KernelResult<Value>> {
            Box::pin(async { Ok(json!({ "ok": true })) })
        }
        fn call_json(
            &self,
            _endpoint: &str,
            body: Value,
            _cancel: CancelToken,
            _progress: Option<ProgressFn>,
        ) -> BoxFuture<'_, KernelResult<Value>> {
            self.captured.lock().unwrap().push(body);
            let answer = self.answer.clone();
            Box::pin(async move { Ok(answer) })
        }
        fn call_raw(
            &self,
            _endpoint: &str,
            _body: Value,
            _cancel: CancelToken,
            _progress: Option<ProgressFn>,
        ) -> BoxFuture<'_, KernelResult<RawWorkerResponse>> {
            Box::pin(async { Err(KernelError::not_found("unused")) })
        }
        fn models_root(&self) -> PathBuf {
            self.models_root.clone()
        }
    }

    #[tokio::test]
    async fn onnx_sends_device_and_maps_interrupted_to_stopped() {
        let root = std::env::temp_dir().join(format!("ps_onnx_dev_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("nets")).unwrap();
        fs::write(root.join("nets").join("tiny.onnx"), b"onnx").unwrap();
        let cancel: CancelToken = Arc::new(AtomicBool::new(false));
        let inputs: HashMap<String, NdBuffer> = HashMap::new();

        let gpu = OnnxGpu {
            models_root: root.clone(),
            captured: Mutex::new(Vec::new()),
            answer: json!({ "ok": true, "interrupted": true }),
        };
        let err = onnx_run(&gpu, "nets/tiny.onnx", &inputs, None, Some("cpu"), Arc::clone(&cancel), None)
            .await
            .unwrap_err();
        assert_eq!(err.code, crate::errors::ErrorCode::Cancelled);
        let sent = gpu.captured.lock().unwrap()[0].clone();
        assert_eq!(sent["device"], "cpu");
        assert!(sent.get("provider").is_none());

        let err = onnx_generate(&gpu, "nets/tiny.onnx", &inputs, &Map::new(), Arc::clone(&cancel), None)
            .await
            .unwrap_err();
        assert_eq!(err.code, crate::errors::ErrorCode::Cancelled);

        // Generate options cannot name files either.
        let mut opts = Map::new();
        opts.insert("cache_dir".into(), json!("C:\\x"));
        let err = onnx_generate(&gpu, "nets/tiny.onnx", &inputs, &opts, Arc::clone(&cancel), None)
            .await
            .unwrap_err();
        assert_eq!(err.status, 400);
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn onnx_run_and_generate_send_model_path_key() {
        let root = std::env::temp_dir().join(format!("ps_onnx_key_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("nets")).unwrap();
        fs::write(root.join("nets").join("tiny.onnx"), b"onnx").unwrap();

        let gpu = TempCaptureGpu {
            models_root: root.clone(),
            captured: Mutex::new(Vec::new()),
            fail_call: AtomicBool::new(false),
        };
        let mut inputs = HashMap::new();
        inputs.insert(
            "x".into(),
            NdBuffer::new(NdDtype::Float32, vec![1], 1.0f32.to_le_bytes().to_vec()).unwrap(),
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let outs = onnx_run(&gpu, "nets/tiny.onnx", &inputs, None, None, Arc::clone(&cancel), None)
            .await
            .unwrap();
        assert_eq!(outs, inputs);

        let gen_res = onnx_generate(
            &gpu,
            "nets/tiny.onnx",
            &inputs,
            &Map::new(),
            Arc::clone(&cancel),
            None,
        )
        .await
        .unwrap();
        // The worker saw the model path; the plugin's answer carries none.
        assert!(gen_res["echo_model_path"].is_null());

        let calls = gpu.captured.lock().unwrap();
        assert_eq!(calls.len(), 2);
        for (_, payload) in calls.iter() {
            assert!(payload.get("model_path").and_then(|v| v.as_str()).is_some());
            assert!(payload.get("model").is_none());
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn call_json_temp_file_blob_bridge_roundtrips_and_cleans_up() {
        let root = std::env::temp_dir().join(format!("ps_gpu_tmp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let data_dir = root.join("data");
        let models_root = data_dir.join("models");
        fs::create_dir_all(models_root.join("weights")).unwrap();
        fs::write(models_root.join("weights").join("net.bin"), b"w").unwrap();

        let gpu = TempCaptureGpu {
            models_root: models_root.clone(),
            captured: Mutex::new(Vec::new()),
            fail_call: AtomicBool::new(false),
        };
        let blobs = Mutex::new(BlobStore::new());
        let (h_a, h_b) = {
            let mut g = blobs.lock().unwrap();
            (
                g.insert(b"IMG_A".to_vec()).unwrap(),
                g.insert(b"EXTRA_B".to_vec()).unwrap(),
            )
        };

        let raw_body = json!({
            "models": {
                "main": "$model:weights/net.bin",
                "extras": ["$model:weights/net.bin"]
            },
            "image_path": { "$blob_file": h_a.to_value(), "ext": ".png" },
            "extra_path": { "$blob_file": h_b.id },
            "out_path": { "$out_file": ".png" },
            "mesh_path": { "$out_file": { "ext": ".dat", "key": "mesh_out" } },
            "out_dir": { "$out_dir": "views" },
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let (resp, _) = call_json(
            &gpu,
            "/worker/process",
            &raw_body,
            &blobs,
            &data_dir,
            Arc::clone(&cancel),
            None,
            None,
        )
        .await
        .unwrap();

        // Check worker received resolved model paths and temp paths.
        let captured_body = gpu.captured.lock().unwrap()[0].1.clone();
        assert!(captured_body["models"]["main"]
            .as_str()
            .unwrap()
            .ends_with("net.bin"));
        assert!(captured_body["models"]["extras"][0]
            .as_str()
            .unwrap()
            .ends_with("net.bin"));
        let sent_out_path = PathBuf::from(captured_body["out_path"].as_str().unwrap());
        let temp_call_dir = sent_out_path.parent().unwrap().to_path_buf();
        // RAII Drop must have removed the temp call directory already.
        assert!(
            !temp_call_dir.exists(),
            "temp call directory should be cleaned up on Drop: {:?}",
            temp_call_dir
        );

        // Verify $out_blobs contents in BlobStore.
        let out_blobs = resp["$out_blobs"].as_object().unwrap();
        let out_img_h = BlobHandle::from_value(&out_blobs["out_path"]).unwrap();
        let mesh_h = BlobHandle::from_value(&out_blobs["mesh_out"]).unwrap();
        let views_obj = out_blobs["views"].as_object().unwrap();
        let view_keys: Vec<&String> = views_obj.keys().collect();
        assert_eq!(view_keys, vec!["view_a.png", "view_b.png"]);
        let va_h = BlobHandle::from_value(&views_obj["view_a.png"]).unwrap();
        let vb_h = BlobHandle::from_value(&views_obj["view_b.png"]).unwrap();
        {
            let g = blobs.lock().unwrap();
            assert_eq!(g.get_handle(&out_img_h).unwrap(), b"IMG_AEXTRA_B");
            assert_eq!(g.get_handle(&mesh_h).unwrap(), b"MESH_BYTES");
            assert_eq!(g.get_handle(&va_h).unwrap(), b"VIEW_A");
            assert_eq!(g.get_handle(&vb_h).unwrap(), b"VIEW_B");
        }

        // Invalid extension rejected cleanly before calling worker.
        let bad_ext = json!({ "out_path": { "$out_file": "../evil" } });
        assert!(
            call_json(&gpu, "/worker/process", &bad_ext, &blobs, &data_dir, Arc::clone(&cancel), None, None)
                .await
                .is_err()
        );
        let upper_ext = json!({ "out_path": { "$out_file": ".PNG" } });
        assert!(
            call_json(&gpu, "/worker/process", &upper_ext, &blobs, &data_dir, Arc::clone(&cancel), None, None)
                .await
                .is_err()
        );

        // Error path ALSO cleans up the RAII temp directory.
        gpu.fail_call.store(true, Ordering::SeqCst);
        let err_res = call_json(
            &gpu,
            "/worker/process",
            &json!({ "out_path": { "$out_file": ".png" } }),
            &blobs,
            &data_dir,
            cancel,
            None,
            None,
        )
        .await;
        assert!(err_res.is_err());
        let remaining: Vec<_> = fs::read_dir(data_dir.join("tmp"))
            .unwrap()
            .flatten()
            .collect();
        assert!(remaining.is_empty(), "expected empty tmp dir after error Drop");

        let _ = fs::remove_dir_all(&root);
    }
}
