//! Unified LLM transport (`builtin`, `llama_cpp`, `openai_compatible`), GBNF grammar
//! generator, and backend-aware eviction.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use url::Url;

use crate::blobs::{BlobHandle, BlobStore};
use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::gpu::{CancelToken, GpuTransport, RawWorkerBody};
use crate::models::{ModelItem, ModelRegistry, Sampling};
use crate::project::is_link;
use crate::KernelState;
use crate::registry::jschema;
use crate::settings::{SettingSpec, SettingsManager};

const SETTINGS_KEY: &str = "llm.config";
const API_KEY_SECRET: &str = "llm.api_key";
const API_KEY_ENDPOINT: &str = "llm.api_key_endpoint";

pub(crate) fn register_settings(settings: &SettingsManager) {
    for (key, kind, title, default, secret) in [
        (SETTINGS_KEY, "object", "Language model", json!({
            "default": "", "tasks": {}, "temperatures": {},
            "endpoint": {"endpoint": "", "endpoint_type": "llama_cpp", "models": [], "local_llm_evict": "auto"},
        }), false),
        ("llm.generation", "object", "Language model generation", json!({
            "n_ctx": 8192,
        }), false),
        (API_KEY_SECRET, "string", "Language model API key", json!(""), true),
        (API_KEY_ENDPOINT, "string", "Language model API key endpoint", json!(""), true),
    ] {
        settings.register_spec(SettingSpec::kernel(key, kind, title, default, secret))
            .expect("valid language model setting");
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct ModelSettings {
    default: String,
    tasks: BTreeMap<String, String>,
    /// The temperature the user chose for a model, by model key; a model without one uses its own default.
    temperatures: BTreeMap<String, f64>,
    endpoint: EndpointSettings,
}

#[derive(Clone, Deserialize, Serialize)]
struct EndpointSettings {
    endpoint: String,
    endpoint_type: EndpointType,
    models: Vec<String>,
    local_llm_evict: String,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelSettingsPatch {
    default: Option<String>,
    tasks: Option<BTreeMap<String, String>>,
    /// Model key to temperature; null clears the model's choice.
    temperatures: Option<BTreeMap<String, Value>>,
    endpoint: Option<String>,
    endpoint_type: Option<String>,
    api_key: Option<String>,
    local_llm_evict: Option<String>,
}

pub(crate) const HAS_BUILTIN: bool = cfg!(feature = "llm");

fn require_builtin() -> KernelResult<()> {
    if HAS_BUILTIN {
        Ok(())
    } else {
        Err(KernelError::unavailable("This build has no built-in language engine."))
    }
}

fn valid_model_key(key: &str) -> bool {
    key == "off" || (key.len() > 2 && key.chars().count() <= 300 &&
        (key.starts_with("e:") || HAS_BUILTIN && key.starts_with("b:")) && key.trim() == key)
}

fn valid_temperature(value: f64) -> bool {
    (0.0..=2.0).contains(&value)
}

fn endpoint_key(settings: &SettingsManager, endpoint: &str) -> Option<String> {
    if endpoint.is_empty() {
        None
    } else {
        settings.get_bound_secret(API_KEY_SECRET, API_KEY_ENDPOINT, endpoint)
    }
}

impl ModelSettings {
    /// An unset default model is `default_key`, the built-in model the plugins declare as the default.
    fn load(settings: &SettingsManager, default_key: &str) -> KernelResult<Self> {
        let default = settings.specs().into_iter()
            .find(|s| s.key == SETTINGS_KEY && s.owner == "kernel")
            .and_then(|s| serde_json::from_value::<Self>(s.default).ok())
            .ok_or_else(|| KernelError::unavailable("Language model settings are unavailable."))?;
        let mut out = default;
        out.default = default_key.into();
        let Some(raw) = settings.get(SETTINGS_KEY) else { return Ok(out) };
        if let Some(key) = raw["default"].as_str().filter(|key| valid_model_key(key)) {
            out.default = key.into();
        }
        if let Some(tasks) = raw["tasks"].as_object() {
            out.tasks = tasks.iter().filter_map(|(task, val)| {
                val.as_str().filter(|key| valid_model_key(key)).map(|key| (task.clone(), key.into()))
            }).collect();
        }
        if let Some(temperatures) = raw["temperatures"].as_object() {
            out.temperatures = temperatures.iter()
                .filter_map(|(key, val)| val.as_f64().filter(|n| valid_temperature(*n) && valid_model_key(key))
                    .map(|n| (key.clone(), n)))
                .collect();
        }
        let ep = &raw["endpoint"];
        if let Some(url) = ep["endpoint"].as_str() {
            if let Ok(url) = normalize_endpoint_url(url) {
                out.endpoint.endpoint = url;
            }
        }
        if let Some(kind) = ep["endpoint_type"].as_str().and_then(external_type) {
            out.endpoint.endpoint_type = kind;
        }
        if let Some(models) = ep["models"].as_array() {
            out.endpoint.models = models.iter().filter_map(Value::as_str)
                .filter(|name| !name.trim().is_empty()).take(200).map(str::to_owned).collect();
        }
        if let Some(mode @ ("auto" | "off")) = ep["local_llm_evict"].as_str() {
            out.endpoint.local_llm_evict = mode.into();
        }
        Ok(out)
    }

    fn key(&self, task: &str) -> &str {
        self.tasks.get(task).unwrap_or(&self.default)
    }

    fn save(self, settings: &SettingsManager, mut patch: Map<String, Value>) -> KernelResult<()> {
        patch.insert(SETTINGS_KEY.into(), json!(self));
        settings.update(patch)?;
        Ok(())
    }

    fn update(mut self, settings: &SettingsManager, patch: ModelSettingsPatch) -> KernelResult<()> {
        if patch.default.iter().chain(patch.tasks.iter().flat_map(|tasks| tasks.values())).any(|key| key.starts_with("b:")) {
            require_builtin()?;
        }
        if let Some(key) = patch.default {
            if !valid_model_key(&key) {
                return Err(KernelError::bad_request("Invalid default language model."));
            }
            self.default = key;
        }
        for (task, key) in patch.tasks.into_iter().flatten() {
            if key == "default" {
                self.tasks.remove(&task);
            } else if valid_model_key(&key) {
                self.tasks.insert(task, key);
            } else {
                return Err(KernelError::bad_request("Invalid task language model."));
            }
        }
        for (key, value) in patch.temperatures.into_iter().flatten() {
            if !valid_model_key(&key) {
                return Err(KernelError::bad_request("Invalid language model for temperature."));
            }
            match value.as_f64() {
                _ if value.is_null() => { self.temperatures.remove(&key); }
                Some(n) if valid_temperature(n) => { self.temperatures.insert(key, n); }
                _ => return Err(KernelError::bad_request("temperature must be between 0 and 2, or null.")),
            }
        }
        let ep = &mut self.endpoint;
        if let Some(kind) = patch.endpoint_type {
            ep.endpoint_type = external_type(&kind).ok_or_else(|| {
                KernelError::bad_request("endpoint_type must be one of: llama_cpp, openai_compatible.")
            })?;
        }
        let mut endpoint_changed = false;
        if let Some(raw) = patch.endpoint {
            let endpoint = if raw.trim().is_empty() { String::new() } else { normalize_endpoint_url(&raw)? };
            endpoint_changed = endpoint != ep.endpoint;
            if endpoint_changed {
                ep.models.clear();
                ep.endpoint = endpoint;
            }
        }
        if let Some(mode) = patch.local_llm_evict {
            if !matches!(mode.as_str(), "auto" | "off") {
                return Err(KernelError::bad_request("local_llm_evict must be one of: auto, off."));
            }
            ep.local_llm_evict = mode;
        }
        let mut secrets = Map::new();
        if endpoint_changed || patch.api_key.is_some() {
            let key = patch.api_key.as_deref().unwrap_or("").trim();
            if !key.is_empty() && ep.endpoint.is_empty() {
                return Err(KernelError::bad_request("Set the endpoint before saving its API key."));
            }
            // A settings form may echo the display mask. It may never rebind the old key.
            if key.starts_with("••••") {
                if endpoint_changed {
                    secrets.insert(API_KEY_SECRET.into(), json!(""));
                    secrets.insert(API_KEY_ENDPOINT.into(), json!(""));
                }
            } else {
                secrets.insert(API_KEY_SECRET.into(), json!(key));
                secrets.insert(API_KEY_ENDPOINT.into(), json!(if key.is_empty() { "" } else { &ep.endpoint }));
            }
        }
        self.save(settings, secrets)
    }
}

fn external_type(kind: &str) -> Option<EndpointType> {
    match kind {
        "llama_cpp" => Some(EndpointType::LlamaCpp),
        "openai_compatible" => Some(EndpointType::OpenAiCompatible),
        _ => None,
    }
}

/// Supported language model backend transports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointType {
    Builtin,
    LlamaCpp,
    #[serde(rename = "openai_compatible")]
    OpenAiCompatible,
}

impl Default for EndpointType {
    fn default() -> Self {
        Self::Builtin
    }
}

impl EndpointType {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "llama_cpp" | "llamacpp" | "llama.cpp" => Self::LlamaCpp,
            "openai_compatible" | "openai" | "external" => Self::OpenAiCompatible,
            _ => Self::Builtin,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::LlamaCpp => "llama_cpp",
            Self::OpenAiCompatible => "openai_compatible",
        }
    }
}

/// Active language model runtime configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LlmConfig {
    pub endpoint_type: EndpointType,
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub builtin_model: String,
    pub evict_local: bool,
}

impl LlmConfig {
    pub fn builtin(id: String) -> Self {
        Self {
            endpoint_type: EndpointType::Builtin,
            url: String::new(),
            model: String::new(),
            api_key: None,
            builtin_model: id,
            evict_local: true,
        }
    }
}

pub(crate) struct ModelSelection {
    pub key: String,
    pub source: &'static str,
    pub name: String,
    pub reason: String,
    pub vision: bool,
    cfg: ModelSettings,
    model: Option<BuiltinLlmModel>,
    api_key: Option<String>,
}

impl ModelSelection {
    pub(crate) fn public_key(&self) -> String {
        crate::plugins::host::scrub_paths(&self.key)
    }

    pub(crate) fn as_public(&self) -> Value {
        let key = self.public_key();
        let name = if self.source == "endpoint" { key.strip_prefix("e:").unwrap_or(&key) } else { &self.name };
        json!({ "ok": self.reason.is_empty(), "key": key, "source": self.source,
            "name": name, "reason": self.reason })
    }

    pub(crate) fn config(&self) -> KernelResult<LlmConfig> {
        if !self.reason.is_empty() {
            return Err(KernelError::unavailable(&self.reason));
        }
        if let Some(model) = &self.model {
            return Ok(LlmConfig::builtin(model.id.clone()));
        }
        Ok(LlmConfig {
            endpoint_type: self.cfg.endpoint.endpoint_type,
            url: self.cfg.endpoint.endpoint.clone(),
            model: self.key.strip_prefix("e:").unwrap_or("").to_owned(),
            api_key: self.api_key.clone(),
            builtin_model: String::new(),
            evict_local: self.cfg.endpoint.local_llm_evict == "auto",
        })
    }


    /// What this model samples with when the caller names nothing: the user's temperature for it, else what its
    /// declaration recommends. A value nobody chose stays out of the request, so the model's server decides.
    pub(crate) fn sampling(&self, models: &ModelRegistry) -> Sampling {
        let declared = self.model.as_ref().and_then(|m| declared_sampling(models, &m.id)).unwrap_or_default();
        Sampling { temperature: self.cfg.temperatures.get(&self.key).copied().or(declared.temperature), ..declared }
    }
}

/// The sampling declared by the plugin model installed in folder `id` under `llm/`.
fn declared_sampling(models: &ModelRegistry, id: &str) -> Option<Sampling> {
    models.list().into_iter()
        .find(|item| item.group == "llm" && model_folder(item) == id)
        .and_then(|item| item.sampling)
}

/// The folder under `llm/` a declared model lives in; it is the model's id in the built-in list.
fn model_folder(item: &ModelItem) -> &str {
    item.dir.rsplit('/').next().unwrap_or_default()
}

/// The built-in model the plugins declare as the app's own.
pub(crate) struct AppModel {
    id: String,
    name: String,
}

impl AppModel {
    fn key(&self) -> String { format!("b:{}", self.id) }
}

fn model_name(key: &str, model: Option<&BuiltinLlmModel>, app: Option<&AppModel>) -> String {
    if key == "off" {
        return "Off".into();
    }
    if let Some(model) = model {
        return model.name.clone();
    }
    let id = key.get(2..).unwrap_or(key);
    match app {
        Some(app) if key.starts_with("b:") && id == app.id => app.name.clone(),
        _ => id.into(),
    }
}

/// Normalize and validate an external OpenAI-compatible or llama.cpp base URL.
///
/// Strips trailing `/chat/completions`, defaults an empty path to `/v1`, and rejects
/// non-http(s) schemes, embedded credentials, query strings, fragments, and whitespace.
pub fn normalize_endpoint_url(raw: &str) -> KernelResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(KernelError::bad_request("Endpoint URL is required.").with_field("endpoint"));
    }
    if trimmed.chars().any(|c| c.is_whitespace() || (c as u32) < 0x20) {
        return Err(KernelError::bad_request("Endpoint URL cannot contain whitespace or control codes.")
            .with_field("endpoint"));
    }
    let parsed = Url::parse(trimmed).map_err(|_| {
        KernelError::bad_request("Invalid endpoint URL.").with_field("endpoint")
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(
            KernelError::bad_request("Endpoint URL must start with http:// or https://.")
                .with_field("endpoint"),
        );
    }
    let embedded_credentials = trimmed.split_once("://")
        .and_then(|(_, rest)| rest.split(['/', '?', '#']).next())
        .is_some_and(|authority| authority.contains('@'));
    if embedded_credentials || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(KernelError::bad_request(
            "Endpoint URL cannot include embedded username or password credentials.",
        )
        .with_field("endpoint"));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(KernelError::bad_request(
            "Endpoint URL cannot include query parameters or fragments.",
        )
        .with_field("endpoint"));
    }
    if parsed.host_str().map(|h| h.is_empty()).unwrap_or(true) {
        return Err(KernelError::bad_request("Endpoint URL must include a host.")
            .with_field("endpoint"));
    }

    let mut path = parsed.path().trim_end_matches('/').to_string();
    if path.to_ascii_lowercase().ends_with("/chat/completions") {
        path.truncate(path.len() - "/chat/completions".len());
    } else if path.is_empty() {
        path = "/v1".to_string();
    }
    let mut out = parsed.clone();
    out.set_path(&path);
    Ok(out.to_string().trim_end_matches('/').to_string())
}

/// True when `raw_url` points to a loopback address (`127.0.0.1`, `localhost`, `::1`).
pub fn is_loopback_url(raw_url: &str) -> bool {
    let Ok(parsed) = Url::parse(raw_url) else {
        return false;
    };
    match parsed.host_str() {
        Some("localhost") | Some("127.0.0.1") | Some("::1") | Some("[::1]") => true,
        Some(h) => h
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false),
        None => false,
    }
}

/// Compute server origin root (scheme + host + port) from an API base URL.
/// One endpoint model's key in `LlmService::vision`.
fn vision_key(base_url: &str, model: &str) -> String {
    format!("{}\n{}", base_url.trim_end_matches('/'), model.trim())
}

fn origin_root(base_url: &str) -> KernelResult<String> {
    let parsed = Url::parse(base_url)
        .map_err(|e| KernelError::bad_request(format!("Invalid language model URL: {e}")))?;
    let host = parsed
        .host_str()
        .ok_or_else(|| KernelError::bad_request("URL is missing a host."))?;
    match parsed.port() {
        Some(p) => Ok(format!("{}://{host}:{p}", parsed.scheme())),
        None => Ok(format!("{}://{host}", parsed.scheme())),
    }
}

/// An installed GGUF and its optional image reader. Paths sent to the UI are relative.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BuiltinLlmModel {
    pub id: String,
    pub key: String,
    pub name: String,
    #[serde(rename = "path")]
    pub relative_path: String,
    #[serde(skip)]
    pub path: PathBuf,
    #[serde(skip)]
    pub size_bytes: u64,
    pub size_mb: u64,
    #[serde(skip)]
    pub mmproj_path: Option<PathBuf>,
    pub vision: bool,
    pub format: Option<&'static str>,
    pub problem: &'static str,
    pub app: bool,
}

fn ggufs(folder: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(folder).into_iter().flatten().flatten()
        .map(|entry| entry.path())
        .filter(|p| p.is_file() && !is_link(p) && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .collect();
    files.sort_by_cached_key(|p| p.file_name().unwrap().to_string_lossy().to_lowercase());
    files
}

fn gguf_name(path: &Path) -> &str {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("")
}

fn is_mmproj(path: &Path) -> bool {
    gguf_name(path).to_ascii_lowercase().starts_with("mmproj")
}

fn split_part(name: &str) -> Option<(&str, &str, &str)> {
    let (stem, _) = name.rsplit_once('.')?;
    let split = stem.to_ascii_lowercase().rfind("-of-")?;
    let before = &stem[..split];
    let total = &stem[split + 4..];
    let (prefix, part) = before.rsplit_once('-')?;
    (part.len() == 5 && total.len() == 5 &&
        part.bytes().chain(total.bytes()).all(|b| b.is_ascii_digit()))
        .then_some((prefix, part, total))
}

fn model_file(path: &Path) -> bool {
    !is_mmproj(path) && split_part(gguf_name(path)).is_none_or(|(_, part, _)| part == "00001")
}

fn file_bytes(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn describe_model(root: &Path, path: &Path, files: &[PathBuf], mmproj: Option<&Path>, declared: Option<&AppModel>) -> BuiltinLlmModel {
    let folder = path.parent().unwrap();
    let grouped = folder != root;
    let id = gguf_name(if grouped { folder } else { path }).to_owned();
    let app = declared.is_some_and(|app| app.id == id);
    let size_bytes = match split_part(gguf_name(path)) {
        Some((stem, _, total)) => files.iter()
            .filter(|p| split_part(gguf_name(p)).is_some_and(|(s, _, t)| s == stem && t == total))
            .fold(0u64, |size, p| size.saturating_add(file_bytes(p))),
        None => file_bytes(path),
    }.saturating_add(mmproj.map(file_bytes).unwrap_or(0));
    let metadata = gguf_metadata(path);
    let title = metadata.as_ref().ok().and_then(|m| m.get("general.name"))
        .filter(|name| !name.is_empty());
    let name = if let Some(app) = declared.filter(|_| app) { app.name.clone() } else if let Some(name) = title { name.clone() } else if grouped {
        id.clone()
    } else {
        path.file_stem().unwrap().to_string_lossy().into_owned()
    };
    let mut format = metadata.as_ref().ok().and_then(gguf_chat_format);
    let mut problem = if metadata.is_err() {
        "This file can't be read."
    } else if format.is_none() {
        "Unknown chat format"
    } else {
        ""
    };
    if grouped && files.iter().filter(|p| model_file(p)).take(2).count() > 1 {
        problem = "More than one model in this folder";
        format = None;
    }
    BuiltinLlmModel {
        key: format!("b:{id}"),
        id,
        name,
        relative_path: format!("models/llm/{}", path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/")),
        path: path.to_owned(),
        size_bytes,
        size_mb: (size_bytes as f64 / 1048576.0).round_ties_even() as u64,
        mmproj_path: mmproj.map(Path::to_owned),
        vision: mmproj.is_some(),
        format,
        problem,
        app,
    }
}

/// Scan one level under the model root and pair an image reader only within a model folder.
pub(crate) fn list_builtin_models(models_root: &Path, app: Option<&AppModel>) -> Vec<BuiltinLlmModel> {
    let root = models_root.join("llm");
    if !root.is_dir() || is_link(&root) {
        return Vec::new();
    }
    let files = ggufs(&root);
    let mut models: Vec<_> = files.iter().filter(|p| model_file(p))
        .map(|p| describe_model(&root, p, &files, None, app)).collect();
    let mut folders: Vec<_> = fs::read_dir(&root).into_iter().flatten().flatten()
        .map(|entry| entry.path()).filter(|p| p.is_dir() && !is_link(p)).collect();
    folders.sort_by_cached_key(|p| gguf_name(p).to_lowercase());
    for folder in folders {
        let files = ggufs(&folder);
        if let Some(model) = files.iter().find(|p| model_file(p)) {
            let reader = files.iter().filter(|p| is_mmproj(p)).min().map(PathBuf::as_path);
            models.push(describe_model(&root, model, &files, reader, app));
        }
    }
    models.sort_by_cached_key(|m| (!m.app, m.name.to_lowercase()));
    models
}

struct GgufHeader {
    reader: std::io::BufReader<fs::File>,
    length: u64,
    pos: u64,
}

impl GgufHeader {
    fn bytes<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
        use std::io::Read;
        let mut bytes = [0; N];
        self.reader.read_exact(&mut bytes)?;
        self.pos += N as u64;
        Ok(bytes)
    }

    fn u32(&mut self) -> std::io::Result<u32> { Ok(u32::from_le_bytes(self.bytes()?)) }
    fn u64(&mut self) -> std::io::Result<u64> { Ok(u64::from_le_bytes(self.bytes()?)) }

    fn remaining(&self) -> u64 {
        self.length.saturating_sub(self.pos)
    }

    fn skip(&mut self, count: u64) -> std::io::Result<()> {
        if count > self.remaining() { return Err(invalid_gguf()); }
        self.reader.seek_relative(i64::try_from(count).map_err(|_| invalid_gguf())?)?;
        self.pos += count;
        Ok(())
    }

    fn string(&mut self, keep: bool) -> std::io::Result<String> {
        use std::io::Read;
        let length = self.u64()?;
        if length > self.remaining().min(1 << 26) { return Err(invalid_gguf()); }
        if !keep {
            self.skip(length)?;
            return Ok(String::new());
        }
        let mut bytes = vec![0; length as usize];
        self.reader.read_exact(&mut bytes)?;
        self.pos += length;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn skip_value(&mut self, kind: u32, depth: usize) -> std::io::Result<()> {
        if let Some(size) = gguf_scalar_size(kind) {
            return self.skip(size);
        }
        match kind {
            8 => self.string(false).map(|_| ()),
            9 if depth < 8 => {
                let item = self.u32()?;
                let count = self.u64()?;
                if let Some(size) = gguf_scalar_size(item) {
                    return self.skip(size.checked_mul(count).ok_or_else(invalid_gguf)?);
                }
                if count > (self.remaining() / 8).min(1 << 22) { return Err(invalid_gguf()); }
                for _ in 0..count { self.skip_value(item, depth + 1)?; }
                Ok(())
            }
            _ => Err(invalid_gguf()),
        }
    }
}

fn gguf_scalar_size(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn invalid_gguf() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, "Invalid GGUF header")
}

fn gguf_metadata(path: &Path) -> std::io::Result<BTreeMap<String, String>> {
    let file = fs::File::open(path)?;
    let length = file.metadata()?.len();
    let mut header = GgufHeader { reader: std::io::BufReader::new(file), length, pos: 0 };
    if &header.bytes::<4>()? != b"GGUF" || header.u32()? < 2 {
        return Err(invalid_gguf());
    }
    header.u64()?; // tensor count
    let entries = header.u64()?;
    if entries > (header.remaining() / 12).min(1 << 20) { return Err(invalid_gguf()); }
    let mut out = BTreeMap::new();
    for _ in 0..entries {
        let key = header.string(true)?;
        let kind = header.u32()?;
        if kind == 8 && matches!(key.as_str(), "general.architecture" | "general.name" | "general.type" | "tokenizer.chat_template") {
            out.insert(key, header.string(true)?);
            if out.len() == 4 { break; }
        } else {
            header.skip_value(kind, 0)?;
        }
    }
    Ok(out)
}

fn gguf_chat_format(meta: &BTreeMap<String, String>) -> Option<&'static str> {
    let field = |name| meta.get(name).map(String::as_str).unwrap_or("");
    let architecture = field("general.architecture");
    let template = field("tokenizer.chat_template");
    if field("general.type") == "mmproj" || architecture == "clip" {
        return None;
    }
    if architecture == "gemma4" || template.contains("<|turn>") {
        return Some("gemma4");
    }
    if KNOWN_TEMPLATES.contains(&template) || template.starts_with("mistral") ||
        TEMPLATE_MARKERS.iter().any(|markers| markers.iter().all(|m| template.contains(m))) {
        return Some("template");
    }
    None
}

// Templates recognized by the pinned llama.cpp worker.
const KNOWN_TEMPLATES: &[&str] = &[
    "bailing",
    "bailing-think",
    "bailing2",
    "chatglm3",
    "chatglm4",
    "chatml",
    "command-r",
    "deepseek",
    "deepseek-ocr",
    "deepseek2",
    "deepseek3",
    "exaone-moe",
    "exaone3",
    "exaone4",
    "falcon3",
    "gemma",
    "gigachat",
    "glmedge",
    "gpt-oss",
    "granite",
    "granite-4.0",
    "granite-4.1",
    "grok-2",
    "hunyuan-dense",
    "hunyuan-moe",
    "hunyuan-vl",
    "kimi-k2",
    "llama2",
    "llama2-sys",
    "llama2-sys-bos",
    "llama2-sys-strip",
    "llama3",
    "llama4",
    "megrez",
    "minicpm",
    "mistral-v1",
    "mistral-v3",
    "mistral-v3-tekken",
    "mistral-v7",
    "mistral-v7-tekken",
    "monarch",
    "openchat",
    "orion",
    "pangu-embedded",
    "phi3",
    "phi4",
    "rwkv-world",
    "seed_oss",
    "smolvlm",
    "solar-open",
    "vicuna",
    "vicuna-orca",
    "yandex",
    "zephyr",
];
const TEMPLATE_MARKERS: &[&[&str]] = &[
    &["<|im_start|>"],
    &["[INST]"],
    &["<|assistant|>", "<|end|>"],
    &["[gMASK]<sop>"],
    &["<|assistant|>", "<|user|>"],
    &["<|{{ item['role'] }}|>", "<|begin_of_image|>"],
    &["<|user|>", "<|endoftext|>"],
    &["bos_token + message['role']"],
    &["<start_of_turn>"],
    &["'\\n\\nAssistant: ' + eos_token"],
    &["GPT4 Correct "],
    &["USER: ", "ASSISTANT: "],
    &["### Instruction:", "<|EOT|>"],
    &["<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>"],
    &["<|start_header_id|>", "<|end_header_id|>"],
    &["[gMASK]sop"],
    &["<用户>"],
    &["'Assistant: ' + message['content'] + eos_token"],
    &["<｜Assistant｜>", "<｜User｜>", "<｜end▁of▁sentence｜>"],
    &["[|system|]", "[|assistant|]", "[|endofturn|]"],
    &["rwkv-world"],
    &["{{- 'User: ' + message['content']|trim + '\\n\\n' -}}"],
    &["<|start_of_role|>"],
    &["message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1]"],
    &["<|role_start|>"],
    &[" Ассистент:"],
    &["<role>ASSISTANT</role>", "'HUMAN'"],
    &["<role>ASSISTANT</role>", "\"HUMAN\"", "<think>"],
    &["<role>ASSISTANT</role>", "<role>HUMAN</role>", "<|role_end|>"],
    &["<|header_start|>", "<|header_end|>"],
    &["<|endofuserprompt|>"],
    &["<|extra_0|>", "<|extra_4|>"],
    &["<|start|>", "<|channel|>"],
    &["<｜hy_Assistant｜>", "<｜hy_begin▁of▁sentence｜>"],
    &["<｜hy_Assistant｜>", "<｜hy_place▁holder▁no▁3｜>"],
    &["<|im_assistant|>assistant<|im_middle|>"],
    &["<seed:bos>"],
    &["'Assistant: '  + message['content'] + '<|separator|>"],
    &["[unused9]系统：[unused10]"],
    &["<|begin|>", "<|end|>", "<|content|>"],
];

// -------------------------------------------------------------------------------------------------
// Streaming & request/response types

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug)]
pub enum LlmStreamEvent {
    Phase(String, Option<f64>),
    Thinking(String),
    Delta(String),
    ToolCall(ToolCall),
    Done {
        content: String,
        thinking: String,
        tool_calls: Vec<ToolCall>,
        usage: Value,
    },
    Error(KernelError),
}

pub type LlmEventCallback = Arc<dyn Fn(LlmStreamEvent) + Send + Sync>;

/// Single message sent to `LlmService::complete_stream`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Request parameters for a single LLM completion/chat turn.
#[derive(Clone)]
pub struct LlmRequest {
    pub messages: Vec<LlmMessage>,
    pub wire_messages: Option<Vec<Value>>,
    pub tools: Vec<Value>,
    pub grammar: Option<String>,
    pub response_schema: Option<Value>,
    pub thinking: Option<bool>,
    pub n_ctx: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u32>,
    pub seed: Option<i64>,
    pub non_streaming: bool,
    pub cancel: CancelToken,
}

impl Default for LlmRequest {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            wire_messages: None,
            tools: Vec::new(),
            grammar: None,
            response_schema: None,
            thinking: None,
            n_ctx: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            seed: None,
            non_streaming: false,
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse {
    pub content: String,
    pub thinking: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
    pub usage: Value,
    /// The built-in worker's tool mode: why the model's raw answer fit neither a reply nor a tool call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape_error: Option<String>,
}

/// True when `err` indicates the prompt exceeded the model's context length.
pub fn is_too_long_error(err: &KernelError) -> bool {
    err.extra
        .get("too_long")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn looks_like_context_overflow(status: u16, body: &str) -> bool {
    if status != 400 && status != 413 && status != 422 {
        return false;
    }
    let low = body.to_ascii_lowercase();
    low.contains("context")
        || low.contains("too long")
        || low.contains("exceed_context_size")
        || low.contains("maximum context")
        || low.contains("token limit")
        || low.contains("n_ctx")
}

/// Resolve any `{"$blob": id}` or raw data URI references into base64 image payloads for LLM calls.
pub fn resolve_llm_images(raw: &[Value], blobs: Option<&BlobStore>) -> KernelResult<Vec<String>> {
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        if let Some(handle) = BlobHandle::from_value(item) {
            let store = blobs.ok_or_else(|| {
                KernelError::bad_request("Image blob handle supplied without an active blob store.")
            })?;
            let bytes = store.get_handle(&handle)?;
            out.push(format!("data:image/png;base64,{}", B64.encode(bytes)));
        } else if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if trimmed.starts_with("data:image/") {
                out.push(trimmed.to_string());
            } else if !trimmed.is_empty() {
                out.push(format!("data:image/png;base64,{trimmed}"));
            }
        }
    }
    Ok(out)
}

// -------------------------------------------------------------------------------------------------
// Unified LlmService

/// Executes streaming & non-streaming completions, JSON repair, warmups, probes, and eviction.
pub struct LlmService {
    settings: Arc<SettingsManager>,
    gpu: Arc<dyn GpuTransport>,
    state: Arc<KernelState>,
    http: reqwest::Client,
    local: std::sync::Mutex<LocalLlm>,
    /// Whether an endpoint's model takes pictures (`vision_key`), as its server said (`endpoint_vision`).
    vision: std::sync::Mutex<HashMap<String, bool>>,
    settings_write: std::sync::Mutex<()>,
    warming: AtomicBool,
}

impl LlmService {
    pub fn new(gpu: Arc<dyn GpuTransport>, state: Arc<KernelState>, settings: Arc<SettingsManager>) -> Self {
        // Restrict credentialed redirects strictly to the exact same origin (scheme + host + port).
        let policy = reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 5 {
                return attempt.error("Too many redirects");
            }
            if let Some(prev) = attempt.previous().last() {
                let same_origin = prev.scheme() == attempt.url().scheme()
                    && prev.host_str() == attempt.url().host_str()
                    && prev.port_or_known_default() == attempt.url().port_or_known_default();
                if !same_origin {
                    return attempt.stop();
                }
            }
            attempt.follow()
        });
        let http = reqwest::Client::builder()
            .redirect(policy)
            .connect_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { gpu, state, settings, http, local: std::sync::Mutex::new(LocalLlm::default()), vision: Default::default(),
            settings_write: std::sync::Mutex::new(()),
            warming: AtomicBool::new(false) }
    }

    /// The language model the plugins declare as the app's own, if any.
    pub(crate) fn app_model(&self) -> Option<AppModel> {
        self.state.models.read().unwrap().list().into_iter()
            .find(|item| item.group == "llm" && item.default)
            .map(|item| AppModel { id: model_folder(item).to_owned(), name: item.label.clone() })
    }

    fn model_settings(&self, settings: &SettingsManager) -> KernelResult<ModelSettings> {
        let default = self.app_model().map_or_else(|| "off".to_owned(), |app| app.key());
        ModelSettings::load(settings, &default)
    }

    pub(crate) fn builtin_models(&self) -> Vec<BuiltinLlmModel> {
        if !HAS_BUILTIN { return Vec::new(); }
        list_builtin_models(&self.gpu.models_root(), self.app_model().as_ref())
    }

    pub(crate) fn public_settings(&self, settings: &SettingsManager) -> KernelResult<Value> {
        let cfg = self.model_settings(settings)?;
        let app = self.app_model();
        let models = self.builtin_models();
        let names: Map<String, Value> = std::iter::once(&cfg.default).chain(cfg.tasks.values())
            .map(|key| (key.clone(), json!(model_name(key, models.iter().find(|model| &model.key == key), app.as_ref()))))
            .collect();
        let url = &cfg.endpoint.endpoint;
        let api_key = endpoint_key(settings, url).unwrap_or_default();
        let mut out = json!(cfg);
        out["endpoint"]["has_api_key"] = json!(!api_key.is_empty());
        out["endpoint"]["api_key_masked"] = json!(crate::settings::mask_secret(&api_key));
        out["endpoint"]["is_local"] = json!(is_loopback_url(url));
        // What each endpoint model's server said about pictures (`endpoint_vision`); a model not listed is unknown.
        let prefix = vision_key(url, "");
        out["endpoint"]["vision"] = json!(self.vision.lock().unwrap().iter()
            .filter_map(|(key, sees)| key.strip_prefix(&prefix).map(|model| (model.to_owned(), json!(sees))))
            .collect::<Map<String, Value>>());
        out["has_builtin"] = json!(HAS_BUILTIN);
        out["app_key"] = json!(app.as_ref().map(AppModel::key));
        out["builtin_installed"] = json!(models.iter().any(|m| m.app));
        out["models"] = json!(models);
        out["names"] = json!(names);
        out["default_temperatures"] = json!(self.state.models.read().unwrap().list().into_iter()
            .filter(|item| item.group == "llm")
            .filter_map(|item| Some((format!("b:{}", model_folder(item)), item.sampling?.temperature?)))
            .collect::<BTreeMap<_, _>>());
        Ok(out)
    }

    pub(crate) fn update_settings(&self, settings: &SettingsManager, patch: ModelSettingsPatch) -> KernelResult<Value> {
        let _write = self.settings_write.lock().unwrap();
        self.model_settings(settings)?.update(settings, patch)?;
        if self.model_settings(settings)?.endpoint.local_llm_evict == "off" {
            self.local.lock().unwrap().dirty = false;
        }
        self.public_settings(settings)
    }

    pub(crate) async fn ask_once(
        &self, settings: &SettingsManager, task: &str, args: &Value, cancel: CancelToken,
    ) -> KernelResult<Value> {
        let selection = self.selection(settings, task)?;
        let cfg = selection.config()?;
        let raw = args["messages"].as_array().filter(|a| !a.is_empty() && a.len() <= 200)
            .ok_or_else(|| KernelError::bad_request("messages is a list of {role, content}.").with_field("messages"))?;
        let mut count = 0;
        let mut messages = Vec::with_capacity(raw.len());
        for item in raw {
            let role = item["role"].as_str().filter(|role| matches!(*role, "system" | "user" | "assistant"));
            let content = item["content"].as_str();
            let (Some(role), Some(content), Some(2)) = (role, content, item.as_object().map(Map::len)) else {
                return Err(KernelError::bad_request("Each message is {role: system, user or assistant, content: text}.")
                    .with_field("messages"));
            };
            count += content.chars().count();
            messages.push(LlmMessage { role: role.into(), content: content.into(), images: vec![],
                tool_calls: vec![], tool_call_id: None, name: None });
        }
        if count > 1_000_000 {
            return Err(KernelError::bad_request("The messages are longer than one million Unicode code points.")
                .with_field("messages"));
        }
        let given = |arg: &str| args.get(arg).filter(|v| !v.is_null());
        let schema = args.get("schema").filter(|v| !v.is_null());
        if let Some(schema) = schema {
            jschema::check_schema(schema, "schema").map_err(|e| KernelError::bad_request(
                format!("The answer's schema can't be used: {e}")).with_field("schema"))?;
        }
        let max_tokens = given("maxTokens").map(|v| v.as_u64().filter(|v| (1..=32768).contains(v))
            .ok_or_else(|| KernelError::bad_request("maxTokens must be a whole number between 1 and 32768.").with_field("maxTokens")))
            .transpose()?;
        let chosen = selection.sampling(&self.state.models.read().unwrap());
        let temperature = given("temperature").map(|v| v.as_f64().filter(|v| valid_temperature(*v))
            .ok_or_else(|| KernelError::bad_request("temperature must be between 0 and 2.").with_field("temperature")))
            .transpose()?.or(chosen.temperature);
        let seed = given("seed").map(|v| v.as_i64().filter(|v| (0..=2_i64.pow(31)).contains(v))
            .ok_or_else(|| KernelError::bad_request("seed must be a whole number between 0 and 2147483648.").with_field("seed")))
            .transpose()?;
        let req = LlmRequest {
            messages, response_schema: schema.cloned(), max_tokens: max_tokens.map(|n| n as u32), temperature,
            top_p: chosen.top_p, seed, non_streaming: true, cancel, ..LlmRequest::default()
        };
        let reply = self.complete_stream(&cfg, &req, None).await?;
        let mut shape_error = reply.shape_error;
        let mut data = Value::Null;
        if let Some(schema) = schema {
            let validated = serde_json::from_str(extract_json_slice(&reply.content)).map_err(|e| e.to_string())
                .and_then(|parsed| jschema::validate(schema, &parsed, true, &Default::default(), "answer")
                    .map_err(|err| err.to_string()));
            match validated {
                Ok(value) => data = value,
                Err(error) => shape_error = Some(error),
            }
        }
        Ok(json!({ "text": reply.content, "data": data, "shapeError": shape_error, "source": selection.source }))
    }

    pub(crate) fn selection(&self, settings: &SettingsManager, task: &str) -> KernelResult<ModelSelection> {
        let cfg = self.model_settings(settings)?;
        let key = cfg.key(task).to_owned();
        let app = self.app_model();
        let model = key.starts_with("b:").then(|| self.builtin_models())
            .and_then(|models| models.into_iter().find(|m| m.key == key));
        let name = model_name(&key, model.as_ref(), app.as_ref());
        let (source, reason) = if key == "off" {
            ("off", "The language model is turned off.".into())
        } else if key.starts_with("e:") {
            ("endpoint", if cfg.endpoint.endpoint.is_empty() { "Set your language model endpoint first.".into() } else { String::new() })
        } else {
            let reason = match &model {
                Some(m) if m.format.is_some() => String::new(),
                Some(m) => format!("{} can't be used: {}.", m.name, m.problem.trim_end_matches('.').to_lowercase()),
                None if app.as_ref().is_some_and(|app| app.key() == key) => "Download the language model first.".into(),
                None => "That language model isn't in the models folder anymore.".into(),
            };
            ("builtin", reason)
        };
        // An endpoint's model is asked per request (`endpoint_vision`); a built-in one sees with its projector.
        let vision = source == "endpoint" || model.as_ref().is_some_and(|m| m.vision);
        let api_key = endpoint_key(settings, &cfg.endpoint.endpoint);
        Ok(ModelSelection { key, source, name, reason, model, vision, cfg, api_key })
    }

    pub(crate) async fn probe_settings(
        &self, settings: &SettingsManager, endpoint: Option<&str>, api_key: Option<&str>,
    ) -> KernelResult<Value> {
        let cfg = self.model_settings(settings)?;
        let target = endpoint.filter(|url| !url.trim().is_empty()).unwrap_or(&cfg.endpoint.endpoint);
        let base = normalize_endpoint_url(target)?;
        let credential = api_key.map(|k| k.trim().to_owned()).or_else(|| endpoint_key(settings, &base));
        let started = std::time::Instant::now();
        let checked = self.probe_endpoint(&base, credential.as_deref()).await;
        let elapsed = started.elapsed().as_millis() as u64;
        let (kind, ids) = match checked {
            Ok(result) => result,
            Err(detail) => return Ok(json!({ "ok": false, "models": [], "latency_ms": elapsed, "detail": detail })),
        };
        let _write = self.settings_write.lock().unwrap();
        let mut latest = self.model_settings(settings)?;
        if latest.endpoint.endpoint == base {
            latest.endpoint.models = ids.clone();
            latest.save(settings, Map::new())?;
        }
        let suffix = if ids.len() == 1 { "" } else { "s" };
        Ok(json!({ "ok": true, "models": ids, "endpoint_type": kind, "latency_ms": elapsed,
            "detail": format!("Connected ({} model{suffix}).", ids.len()) }))
    }

    async fn probe_endpoint(&self, base: &str, api_key: Option<&str>) -> Result<(&'static str, Vec<String>), String> {
        let mut builder = self.http.get(format!("{base}/models"))
            .header("Accept", "application/json").timeout(Duration::from_secs(5));
        if let Some(key) = api_key.filter(|key| !key.is_empty()) {
            builder = builder.bearer_auth(key);
        }
        let mut response = builder.send().await.map_err(|e| e.to_string())?;
        let status = response.status();
        let limit = if status.is_success() { 2 * 1024 * 1024 } else { 1024 };
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
            body.extend_from_slice(&chunk[..chunk.len().min(limit - body.len())]);
            if body.len() == limit { break; }
        }
        let parsed = serde_json::from_slice::<Value>(&body);
        if !status.is_success() {
            let detail = parsed.as_ref().ok().and_then(|v| v["error"]["message"].as_str())
                .map(str::trim).filter(|s| !s.is_empty())
                .unwrap_or(status.canonical_reason().unwrap_or("Error"));
            return Err(format!("HTTP {}: {detail}", status.as_u16()));
        }
        let val = parsed.map_err(|e| e.to_string())?;
        let kind = if val["models"].is_array() { "llama_cpp" } else { "openai_compatible" };
        let mut ids = Vec::new();
        if let Some(entries) = val["data"].as_array().or_else(|| val["models"].as_array()) {
            for entry in entries {
                let id = entry.as_str().or_else(|| ["id", "name", "model"].iter()
                    .filter_map(|field| entry[field].as_str()).find(|s| !s.is_empty()));
                if let Some(id) = id.map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some(kinds) = entry["architecture"]["input_modalities"].as_array() {
                        let sees = kinds.iter().any(|kind| kind == "image");
                        self.vision.lock().unwrap().insert(vision_key(base, id), sees);
                    }
                    if !ids.iter().any(|seen| seen == id) {
                        ids.push(id.to_owned());
                    }
                }
            }
        }
        Ok((kind, ids))
    }

    /// Build the exact JSON body sent to external endpoints (`llama_cpp` or `openai_compatible`).
    ///
    /// Crucial contract invariant: `chat_template_kwargs` is included **ONLY** when
    /// `cfg.endpoint_type == EndpointType::LlamaCpp`, never for `OpenAiCompatible`.
    pub fn build_external_payload(cfg: &LlmConfig, req: &LlmRequest, stream: bool) -> Value {
        let messages_json = req.wire_messages.clone()
            .unwrap_or_else(|| req.messages.iter().map(encode_openai_message).collect());

        let mut body = Map::new();
        if !cfg.model.trim().is_empty() {
            body.insert("model".into(), Value::String(cfg.model.clone()));
        }
        body.insert("messages".into(), Value::Array(messages_json));
        body.insert("stream".into(), Value::Bool(stream));
        if let Some(temperature) = req.temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            body.insert("max_tokens".into(), json!(max_tokens));
        }
        if let Some(seed) = req.seed {
            body.insert("seed".into(), json!(seed));
        }
        if !req.tools.is_empty() {
            body.insert("tools".into(), Value::Array(req.tools.clone()));
            body.insert("tool_choice".into(), Value::String("auto".into()));
        }
        if let Some(ref schema) = req.response_schema {
            body.insert(
                "response_format".into(),
                json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "strict": true,
                        "schema": schema,
                    }
                }),
            );
        }

        // ONLY send chat_template_kwargs when backend is explicitly llama_cpp!
        if req.non_streaming || cfg.endpoint_type == EndpointType::LlamaCpp && req.thinking.is_some() {
            body.insert(
                "chat_template_kwargs".into(),
                json!({ "enable_thinking": req.thinking == Some(true) }),
            );
            if let Some(ref g) = req.grammar {
                if !g.is_empty() {
                    body.insert("grammar".into(), Value::String(g.clone()));
                }
            }
        }

        Value::Object(body)
    }

    fn builtin_model(&self, cfg: &LlmConfig) -> Option<BuiltinLlmModel> {
        let mut models = self.builtin_models().into_iter();
        models.find(|m| cfg.builtin_model == m.id)
    }

    fn context_size(&self, requested: Option<u32>) -> KernelResult<u32> {
        requested.or_else(|| self.settings.get("llm.generation")
            .and_then(|v| v["n_ctx"].as_u64()).and_then(|n| u32::try_from(n).ok()).filter(|n| *n > 0))
            .ok_or_else(|| KernelError::unavailable("The Studio plugin has no model context size."))
    }

    /// Build the worker payload for `EndpointType::Builtin` (`/llm/generate`).
    pub fn build_builtin_payload(&self, cfg: &LlmConfig, req: &LlmRequest) -> KernelResult<Value> {
        require_builtin()?;
        let chosen = self.builtin_model(cfg)
            .ok_or_else(|| KernelError::unavailable("Download the language model first."))?;

        let grammar = match (&req.grammar, &req.response_schema) {
            (Some(g), _) if !g.is_empty() => Some(g.clone()),
            (_, Some(schema)) => Some(json_schema_to_gbnf(schema)?),
            _ => None,
        };
        if grammar.is_some() && !req.tools.is_empty() {
            return Err(KernelError::bad_request(
                "Send either tools or a response schema to the language model, not both.",
            ));
        }
        // Tools and grammars shape the answer from its first token: thinking stays off with them.
        let thinking = req.thinking.filter(|_| grammar.is_none() && req.tools.is_empty());

        let messages_json = req.wire_messages.clone()
            .unwrap_or_else(|| req.messages.iter().map(encode_builtin_message).collect());

        let mut body = Map::new();
        body.insert(
            "model_path".into(),
            Value::String(chosen.path.to_string_lossy().into_owned()),
        );
        if let Some(mm) = chosen.mmproj_path {
            body.insert(
                "mmproj_path".into(),
                Value::String(mm.to_string_lossy().into_owned()),
            );
        }
        body.insert("messages".into(), Value::Array(messages_json));
        body.insert("stream".into(), Value::Bool(!req.non_streaming));
        if let Some(thinking) = thinking.or_else(|| req.thinking.map(|_| false)) {
            body.insert("thinking".into(), json!(thinking));
        }
        body.insert("n_ctx".into(), json!(self.context_size(req.n_ctx)?));
        if let Some(top_p) = req.top_p { body.insert("top_p".into(), json!(top_p)); }
        if let Some(temperature) = req.temperature { body.insert("temperature".into(), json!(temperature)); }
        if let Some(max_tokens) = req.max_tokens { body.insert("max_tokens".into(), json!(max_tokens)); }
        if let Some(seed) = req.seed {
            body.insert("seed".into(), json!(seed));
        }
        if let Some(g) = grammar {
            body.insert("grammar".into(), Value::String(g));
        }
        if !req.tools.is_empty() {
            body.insert("tools".into(), Value::Array(req.tools.clone()));
        }
        Ok(Value::Object(body))
    }

    /// Execute a streaming completion against the configured backend.
    pub async fn complete_stream(
        &self,
        cfg: &LlmConfig,
        req: &LlmRequest,
        on_event: Option<LlmEventCallback>,
    ) -> KernelResult<LlmResponse> {
        if req.cancel.load(Ordering::SeqCst) {
            return Err(KernelError::cancelled("Stopped."));
        }
        match cfg.endpoint_type {
            EndpointType::Builtin => self.complete_builtin(cfg, req, on_event).await,
            EndpointType::LlamaCpp | EndpointType::OpenAiCompatible => {
                self.complete_external(cfg, req, on_event).await
            }
        }
    }

    async fn complete_builtin(
        &self,
        cfg: &LlmConfig,
        req: &LlmRequest,
        on_event: Option<LlmEventCallback>,
    ) -> KernelResult<LlmResponse> {
        emit(&on_event, LlmStreamEvent::Phase("loading".into(), None));
        let payload = self.build_builtin_payload(cfg, req)?;
        let raw = self
            .gpu
            .call_raw("/llm/generate", payload, Arc::clone(&req.cancel), None)
            .await?;
        let status = raw.status;
        if status >= 400 {
            let bytes = raw.into_bytes().await.unwrap_or_default();
            let val: Value = serde_json::from_slice(&bytes)
                .unwrap_or_else(|_| json!({ "error": String::from_utf8_lossy(&bytes) }));
            let err = worker_llm_error(&val, status);
            emit(&on_event, LlmStreamEvent::Error(err.clone()));
            return Err(err);
        }

        let is_sse = raw
            .content_type
            .to_ascii_lowercase()
            .contains("text/event-stream");
        if !is_sse {
            let bytes = raw.into_bytes().await?;
            let val: Value = serde_json::from_slice(&bytes).map_err(|e| {
                KernelError::internal(format!("Malformed JSON from built-in LLM: {e}"))
            })?;
            if val["interrupted"] == true {
                return Err(KernelError::cancelled("Stopped."));
            }
            let mut acc = StreamAccumulator::default();
            acc.apply_worker_done(&val);
            let resp = acc.into_response();
            emit_final_done(&on_event, &resp);
            return Ok(resp);
        }

        let mut acc = StreamAccumulator::default();
        let mut parser = SseLineParser::default();
        match raw.body {
            RawWorkerBody::Bytes(b) => {
                for ev in parser.push(&b) {
                    acc.apply_sse_event(&ev, &on_event)?;
                }
                for ev in parser.finish() {
                    acc.apply_sse_event(&ev, &on_event)?;
                }
            }
            RawWorkerBody::Stream(mut stream) => {
                while let Some(item) = stream.next().await {
                    let chunk = item?;
                    if req.cancel.load(Ordering::SeqCst) {
                        let err = KernelError::cancelled("Stopped.");
                        emit(&on_event, LlmStreamEvent::Error(err.clone()));
                        return Err(err);
                    }
                    for ev in parser.push(&chunk) {
                        acc.apply_sse_event(&ev, &on_event)?;
                    }
                }
                for ev in parser.finish() {
                    acc.apply_sse_event(&ev, &on_event)?;
                }
            }
        }
        if acc.finish_reason == "interrupted" {
            return Err(KernelError::cancelled("Stopped."));
        }
        let resp = acc.into_response();
        emit_final_done(&on_event, &resp);
        Ok(resp)
    }

    /// An external completion. A loopback server is tracked: its saved
    /// slot comes back before the request, the request names that slot (`id_slot`), and the server is marked
    /// used so the next GPU turn asks it to give its VRAM back (`release_local_llm`).
    async fn complete_external(
        &self,
        cfg: &LlmConfig,
        req: &LlmRequest,
        on_event: Option<LlmEventCallback>,
    ) -> KernelResult<LlmResponse> {
        let base = normalize_endpoint_url(&cfg.url)?;
        if !cfg.evict_local || !is_loopback_url(&base) {
            return self.complete_external_with(cfg, &base, None, req, on_event).await;
        }
        let _active = self.begin_local_request();
        let mut slot = self.prepare_local_for_chat(cfg, &base).await;
        self.mark_local_used(cfg, &base, slot);
        let out = self.complete_external_with(cfg, &base, slot, req, on_event).await;
        if slot.is_none() {
            slot = self.discover_local_slot(cfg, &base).await;
        }
        self.mark_local_used(cfg, &base, slot);
        out
    }

    async fn complete_external_with(
        &self,
        cfg: &LlmConfig,
        base: &str,
        slot: Option<u64>,
        req: &LlmRequest,
        on_event: Option<LlmEventCallback>,
    ) -> KernelResult<LlmResponse> {
        let url = format!("{base}/chat/completions");
        let mut payload = Self::build_external_payload(cfg, req, !req.non_streaming);
        if let Some(id) = slot {
            payload["id_slot"] = json!(id);
        }

        emit(&on_event, LlmStreamEvent::Phase("connecting".into(), None));
        let mut builder = self
            .http
            .post(&url)
            .header("Accept", "text/event-stream, application/json")
            .json(&payload);
        if let Some(ref key) = cfg.api_key {
            if !key.is_empty() {
                builder = builder.bearer_auth(key);
            }
        }

        let received = tokio::select! {
            response = tokio::time::timeout(EXTERNAL_IDLE, builder.send()) => response,
            _ = wait_for_stop(&req.cancel) => return Err(KernelError::cancelled("Stopped.")),
        };
        let Ok(received) = received else {
            let err = idle_error();
            emit(&on_event, LlmStreamEvent::Error(err.clone()));
            return Err(err);
        };
        let resp = received.map_err(|e| {
            let err = KernelError::unavailable(format!("Could not reach language model server: {e}"));
            emit(&on_event, LlmStreamEvent::Error(err.clone()));
            err
        })?;

        let status = resp.status().as_u16();
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if status >= 400 {
            let text = resp.text().await.unwrap_or_default();
            let err = if looks_like_context_overflow(status, &text) {
                KernelError::bad_request("Prompt exceeds the language model context window.")
                    .with_extra("too_long", json!(true))
            } else if status == 401 || status == 403 {
                KernelError::forbidden("Language model server rejected the API key.")
            } else {
                KernelError::unavailable(format!("Language model server error ({status}): {text}"))
            };
            emit(&on_event, LlmStreamEvent::Error(err.clone()));
            return Err(err);
        }

        if !ctype.contains("text/event-stream") {
            let val: Value = resp.json().await.map_err(|e| {
                KernelError::internal(format!("Malformed JSON from language model server: {e}"))
            })?;
            let out = parse_single_completion_json(&val)?;
            emit_final_done(&on_event, &out);
            return Ok(out);
        }

        let mut acc = StreamAccumulator::default();
        let mut parser = SseLineParser::default();
        let mut stream = resp.bytes_stream();
        loop {
            let item = tokio::select! {
                item = tokio::time::timeout(EXTERNAL_IDLE, stream.next()) => item,
                _ = wait_for_stop(&req.cancel) => return Err(KernelError::cancelled("Stopped.")),
            };
            let Ok(item) = item else {
                let err = idle_error();
                emit(&on_event, LlmStreamEvent::Error(err.clone()));
                return Err(err);
            };
            let Some(item) = item else { break };
            if req.cancel.load(Ordering::SeqCst) {
                let err = KernelError::cancelled("Stopped.");
                emit(&on_event, LlmStreamEvent::Error(err.clone()));
                return Err(err);
            }
            let bytes = item.map_err(|e| {
                let err = KernelError::unavailable(format!("Language model stream broken: {e}"));
                emit(&on_event, LlmStreamEvent::Error(err.clone()));
                err
            })?;
            for ev in parser.push(&bytes) {
                acc.apply_sse_event(&ev, &on_event)?;
            }
        }
        for ev in parser.finish() {
            acc.apply_sse_event(&ev, &on_event)?;
        }
        let out = acc.into_response();
        emit_final_done(&on_event, &out);
        Ok(out)
    }

    /// Warm up the model opportunistically without waiting for a busy GPU.
    pub async fn warm(&self, cfg: &LlmConfig) -> KernelResult<Value> {
        if cfg.endpoint_type != EndpointType::Builtin {
            return Ok(json!({ "ok": true, "warmed": false, "reason": "not_used" }));
        }
        require_builtin()?;
        if self.gpu.is_busy() || self.warming.swap(true, Ordering::SeqCst) {
            return Ok(json!({ "ok": true, "warmed": false, "reason": "busy" }));
        }
        let _warm = Warming(&self.warming);
        let Some(model) = self.builtin_model(cfg) else {
            return Ok(json!({ "ok": true, "warmed": false, "reason": "not_installed" }));
        };
        let mut request = json!({ "model_path": model.path, "n_ctx": self.context_size(None)? });
        if let Some(path) = model.mmproj_path {
            request["mmproj_path"] = json!(path);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        match self.gpu.call_json("/llm/load", request, cancel, None).await {
            Ok(answer) => Ok(json!({ "ok": true, "warmed": answer["interrupted"] != true, "elapsed_s": answer["elapsed_s"] })),
            Err(e) if e.code == crate::errors::ErrorCode::Busy => Ok(json!({ "ok": true, "warmed": false, "reason": "busy" })),
            Err(e) => Err(e),
        }
    }

    pub(crate) fn warm_progress(&self) -> Value {
        if self.warming.load(Ordering::SeqCst) {
            json!({ "running": true, "stage": "llm_load", "detail": "Loading", "fraction": null })
        } else {
            json!({ "running": false })
        }
    }
}

struct Warming<'a>(&'a AtomicBool);

impl Drop for Warming<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

// -------------------------------------------------------------------------------------------------
// A local external server's VRAM around GPU turns

const EVICT_TIMEOUT: Duration = Duration::from_millis(1500);
/// An external server may take this long to answer or between two chunks: a slow local model
/// streaming a long file stays alive, a hung one fails. The request has no total limit.
const EXTERNAL_IDLE: Duration = Duration::from_secs(300);

fn idle_error() -> KernelError {
    KernelError::unavailable(format!("Language model server sent nothing for {} s.", EXTERNAL_IDLE.as_secs()))
}

const SLOT_IO_TIMEOUT: Duration = Duration::from_secs(60);
const MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(120);

/// A saved llama.cpp slot, restored before the next chat.
#[derive(Clone, Debug, PartialEq)]
struct SlotCheckpoint {
    endpoint: String,
    model: String,
    slot_id: u64,
    filename: String,
}

/// What the kernel knows about the loopback server last used for inference.
#[derive(Debug)]
struct LocalLlm {
    dirty: bool,
    endpoint: String,
    model: String,
    endpoint_type: EndpointType,
    api_key: Option<String>,
    slot_id: Option<u64>,
    checkpoint: Option<SlotCheckpoint>,
    revision: u64,
    active_requests: u32,
    preserve_cache: bool,
}

impl Default for LocalLlm {
    fn default() -> Self {
        Self {
            dirty: false,
            endpoint: String::new(),
            model: String::new(),
            endpoint_type: EndpointType::LlamaCpp,
            api_key: None,
            slot_id: None,
            checkpoint: None,
            revision: 0,
            active_requests: 0,
            preserve_cache: true,
        }
    }
}

/// What releasing a local server's VRAM did: a line for the engine log and, when the server was asked to
/// unload, the `llm` event for local model eviction (`vram_evicted` or `vram_eviction_failed`).
#[derive(Debug, Default, PartialEq)]
pub struct LocalRelease {
    pub log: Option<String>,
    pub event: Option<Value>,
}

impl LocalRelease {
    fn log(line: impl Into<String>) -> Self {
        Self { log: Some(line.into()), event: None }
    }
}

/// Decrements the in-flight count when a local request ends, however it ends.
struct LocalRequest<'a>(&'a std::sync::Mutex<LocalLlm>);

impl Drop for LocalRequest<'_> {
    fn drop(&mut self) {
        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
        st.active_requests = st.active_requests.saturating_sub(1);
    }
}

fn slot_checkpoint_name(endpoint: &str, model: &str, slot_id: u64) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(format!("{endpoint}\0{model}\0{slot_id}").as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    format!("polysprite-slot-{}.bin", &hex[..20])
}

fn slot_id_of(slot: &Value) -> Option<u64> {
    slot.get("id").and_then(Value::as_u64)
}

fn slot_is_idle(slot: &Value) -> bool {
    !slot.get("is_processing").and_then(Value::as_bool).unwrap_or(false)
}

fn slot_is_empty(slot: &Value) -> bool {
    slot_is_idle(slot) && slot.get("n_prompt_tokens").map_or(true, |n| n.as_u64() == Some(0))
}

/// The lowest idle, empty slot: the one a chat can use without taking another conversation's cache.
fn choose_slot(slots: &[Value]) -> Option<u64> {
    slots.iter().filter(|s| slot_is_empty(s)).filter_map(slot_id_of).min()
}

impl LlmService {
    fn begin_local_request(&self) -> LocalRequest<'_> {
        self.local.lock().unwrap_or_else(|e| e.into_inner()).active_requests += 1;
        LocalRequest(&self.local)
    }

    /// A request used the loopback server at `endpoint`: its VRAM is the next GPU turn's to release.
    fn mark_local_used(&self, cfg: &LlmConfig, endpoint: &str, slot_id: Option<u64>) {
        let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
        st.dirty = true;
        st.endpoint = endpoint.to_string();
        st.model = cfg.model.trim().to_string();
        st.endpoint_type = cfg.endpoint_type;
        st.api_key = cfg.api_key.clone().filter(|k| !k.is_empty());
        st.slot_id = slot_id;
        st.checkpoint = None;
        st.preserve_cache = true;
        st.revision += 1;
    }

    /// Forget the saved slot when a plugin resets its task.
    pub fn discard_local_context(&self) {
        let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_id = None;
        st.checkpoint = None;
        st.preserve_cache = false;
        st.revision += 1;
    }

    fn drop_checkpoint(&self, endpoint: &str, model: &str) {
        let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
        if st.endpoint == endpoint && st.model == model {
            st.checkpoint = None;
            st.slot_id = None;
        }
    }

    async fn local_post(&self, url: &str, body: Option<Value>, api_key: Option<&str>, timeout: Duration) -> Result<(), String> {
        let mut rb = self.http.post(url).timeout(timeout);
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        if let Some(k) = api_key {
            rb = rb.bearer_auth(k);
        }
        match rb.send().await {
            Ok(r) if r.status().is_success() => Ok(()),
            Ok(r) => Err(format!("HTTP {}", r.status().as_u16())),
            Err(_) => Err("connection failed".into()),
        }
    }

    /// Whether an endpoint's model takes pictures, as its server said: its model list
    /// (`architecture.input_modalities`, as llama.cpp and OpenRouter list it), asked each time so a server
    /// restarted with or without a vision projector answers anew. A model the list doesn't describe is
    /// unknown: yes. The settings show what the last answer said (Test asks too).
    pub(crate) async fn endpoint_vision(&self, cfg: &LlmConfig) -> bool {
        let Ok(base) = normalize_endpoint_url(&cfg.url) else { return false };
        let key = vision_key(&base, &cfg.model);
        let _ = self.probe_endpoint(&base, cfg.api_key.as_deref()).await;
        self.vision.lock().unwrap().get(&key).copied().unwrap_or(true)
    }

    async fn local_slots(&self, origin: &str, model: &str, api_key: Option<&str>, timeout: Duration) -> Result<Vec<Value>, String> {
        let mut url = Url::parse(&format!("{origin}/slots")).map_err(|_| "invalid endpoint".to_string())?;
        url.query_pairs_mut().append_pair("model", model);
        let mut rb = self.http.get(url).timeout(timeout).header("Accept", "application/json");
        if let Some(k) = api_key {
            rb = rb.bearer_auth(k);
        }
        let resp = rb.send().await.map_err(|_| "request failed".to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status().as_u16()));
        }
        let payload: Value = resp.json().await.map_err(|_| "request failed".to_string())?;
        let slots = match payload {
            Value::Array(a) => a,
            Value::Object(mut m) => match m.remove("slots") {
                Some(Value::Array(a)) => a,
                _ => return Err("invalid slots response".into()),
            },
            _ => return Err("invalid slots response".into()),
        };
        Ok(slots.into_iter().filter(Value::is_object).collect())
    }

    /// Before a chat request to a loopback llama.cpp server: restore the slot saved when a GPU turn unloaded
    /// the model, or pick a safe slot. `None` when no slot can be named (the request then names none).
    async fn prepare_local_for_chat(&self, cfg: &LlmConfig, endpoint: &str) -> Option<u64> {
        if cfg.endpoint_type != EndpointType::LlamaCpp {
            return None;
        }
        let origin = origin_root(endpoint).ok()?;
        let model = cfg.model.trim().to_string();
        let key = cfg.api_key.as_deref().filter(|k| !k.is_empty());
        let (checkpoint, known_slot) = {
            let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
            let same = st.endpoint == endpoint && st.model == model;
            if !same {
                st.checkpoint = None;
                st.slot_id = None;
            }
            (st.checkpoint.clone().filter(|_| same), st.slot_id.filter(|_| same))
        };
        if let Some(cp) = checkpoint {
            match self.local_post(&format!("{origin}/models/load"), Some(json!({ "model": model })), key, MODEL_LOAD_TIMEOUT).await {
                Ok(()) => {}
                Err(status) if status == "HTTP 409" => {}
                Err(_) => {
                    self.drop_checkpoint(endpoint, &model);
                    return None;
                }
            }
            let Ok(slots) = self.local_slots(&origin, &model, key, MODEL_LOAD_TIMEOUT).await else {
                self.drop_checkpoint(endpoint, &model);
                return None;
            };
            let target = slots.iter().find(|s| slot_id_of(s) == Some(cp.slot_id));
            if !target.is_some_and(slot_is_empty) {
                self.drop_checkpoint(endpoint, &model);
                return None;
            }
            let restore = format!("{origin}/slots/{}?action=restore", cp.slot_id);
            let body = json!({ "filename": cp.filename, "model": model });
            if self.local_post(&restore, Some(body), key, SLOT_IO_TIMEOUT).await.is_err() {
                self.drop_checkpoint(endpoint, &model);
                return None;
            }
            let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
            if st.endpoint == endpoint && st.model == model {
                st.checkpoint = None;
                st.slot_id = Some(cp.slot_id);
                st.preserve_cache = true;
            }
            return Some(cp.slot_id);
        }
        let slots = self.local_slots(&origin, &model, key, EVICT_TIMEOUT).await.ok()?;
        match known_slot {
            Some(id) => slots.iter().find(|s| slot_id_of(s) == Some(id)).filter(|s| slot_is_idle(s)).map(|_| id),
            None => choose_slot(&slots),
        }
    }

    /// After a request that had no slot to name (a cold server shows none): the slot, when there is one.
    async fn discover_local_slot(&self, cfg: &LlmConfig, endpoint: &str) -> Option<u64> {
        if cfg.endpoint_type != EndpointType::LlamaCpp {
            return None;
        }
        let origin = origin_root(endpoint).ok()?;
        let key = cfg.api_key.as_deref().filter(|k| !k.is_empty());
        let slots = self.local_slots(&origin, cfg.model.trim(), key, EVICT_TIMEOUT).await.ok()?;
        match slots.as_slice() {
            [only] if slot_is_idle(only) => slot_id_of(only),
            _ => None,
        }
    }

    /// At the start of every GPU turn: when a request used a loopback server since
    /// the last turn and no chat request is in flight, save its llama.cpp slot and ask it to unload its model.
    /// A server whose slot can't be saved keeps its model; an OpenAI-compatible one is asked to unload. The
    /// GPU step goes on whatever happens. A `local_llm_evict` setting ("auto" | "off") isn't declared
    /// yet: this behaves as "auto".
    pub async fn release_local_llm(&self) -> LocalRelease {
        let (endpoint, model, endpoint_type, api_key, slot_id, preserve_cache, revision) = {
            let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
            if !st.dirty || st.active_requests > 0 || !is_loopback_url(&st.endpoint) {
                return LocalRelease::default();
            }
            st.dirty = false;
            (st.endpoint.clone(), st.model.clone(), st.endpoint_type, st.api_key.clone(), st.slot_id, st.preserve_cache, st.revision)
        };
        let restore_dirty = |this: &Self| {
            let mut st = this.local.lock().unwrap_or_else(|e| e.into_inner());
            if st.endpoint == endpoint && st.model == model {
                st.dirty = true;
            }
        };
        let Ok(origin) = origin_root(&endpoint) else {
            restore_dirty(self);
            return LocalRelease::log("could not release local LLM VRAM: invalid endpoint; GPU step will continue");
        };
        let key = api_key.as_deref();
        let llama = endpoint_type == EndpointType::LlamaCpp;
        let strategy = if llama { "llama.cpp router" } else { "OpenAI-compatible router" };
        let mut filename = String::new();
        if llama && preserve_cache {
            let Some(slot) = slot_id else {
                restore_dirty(self);
                return LocalRelease::log("kept llama.cpp model loaded: no safe chat slot is tracked for cache preservation");
            };
            filename = slot_checkpoint_name(&endpoint, &model, slot);
            let save = format!("{origin}/slots/{slot}?action=save");
            let body = json!({ "filename": filename, "model": model });
            if let Err(status) = self.local_post(&save, Some(body), key, SLOT_IO_TIMEOUT).await {
                restore_dirty(self);
                return LocalRelease::log(format!(
                    "kept llama.cpp model loaded because its slot cache could not be saved ({status}); \
                     configure --slot-save-path and --slots to preserve it"
                ));
            }
        }
        {
            let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
            if st.active_requests > 0 || st.revision != revision || st.endpoint != endpoint || st.model != model {
                if st.endpoint == endpoint && st.model == model {
                    st.dirty = true;
                }
                return LocalRelease::log("kept local LLM loaded because a chat request started while preparing unload");
            }
        }
        let unloaded = self
            .local_post(&format!("{origin}/models/unload"), Some(json!({ "model": model })), key, EVICT_TIMEOUT)
            .await;
        let mut st = self.local.lock().unwrap_or_else(|e| e.into_inner());
        match unloaded {
            Ok(()) => {
                st.dirty = false;
                if preserve_cache {
                    st.checkpoint = slot_id.map(|slot_id| SlotCheckpoint {
                        endpoint: endpoint.clone(),
                        model: model.clone(),
                        slot_id,
                        filename: filename.clone(),
                    });
                }
                LocalRelease {
                    log: Some(format!("unloaded local LLM through {strategy} before GPU step")),
                    event: Some(json!({ "type": "vram_evicted", "model": model })),
                }
            }
            Err(failure) => {
                st.dirty = true;
                let mut detail = format!("{strategy} unload failed ({failure})");
                if llama && failure == "HTTP 404" {
                    detail.push_str("; llama.cpp exposes model unload in router mode, not single-model mode");
                }
                LocalRelease {
                    log: Some(format!("{detail}; GPU step will continue without confirmed LLM unload")),
                    event: Some(json!({ "type": "vram_eviction_failed", "reason": detail })),
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Message encoding & SSE parsing helpers

fn encode_openai_message(msg: &LlmMessage) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), Value::String(msg.role.clone()));
    if !msg.images.is_empty() {
        let mut parts = Vec::with_capacity(msg.images.len() + 1);
        if !msg.content.is_empty() {
            parts.push(json!({ "type": "text", "text": msg.content }));
        }
        for img in &msg.images {
            let url = if img.starts_with("data:") {
                img.clone()
            } else {
                format!("data:image/png;base64,{img}")
            };
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": url },
            }));
        }
        obj.insert("content".into(), Value::Array(parts));
    } else {
        obj.insert("content".into(), Value::String(msg.content.clone()));
    }
    if !msg.tool_calls.is_empty() {
        let tcs: Vec<Value> = msg
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments.to_string(),
                    }
                })
            })
            .collect();
        obj.insert("tool_calls".into(), Value::Array(tcs));
    }
    if let Some(ref id) = msg.tool_call_id {
        obj.insert("tool_call_id".into(), Value::String(id.clone()));
    }
    if let Some(ref name) = msg.name {
        obj.insert("name".into(), Value::String(name.clone()));
    }
    Value::Object(obj)
}

fn encode_builtin_message(msg: &LlmMessage) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), Value::String(msg.role.clone()));
    obj.insert("content".into(), Value::String(msg.content.clone()));
    if !msg.images.is_empty() {
        obj.insert("images".into(), json!(msg.images));
    }
    if !msg.tool_calls.is_empty() {
        obj.insert("tool_calls".into(), json!(msg.tool_calls));
    }
    if let Some(ref id) = msg.tool_call_id {
        obj.insert("tool_call_id".into(), Value::String(id.clone()));
    }
    if let Some(ref name) = msg.name {
        obj.insert("name".into(), Value::String(name.clone()));
    }
    Value::Object(obj)
}

fn emit(cb: &Option<LlmEventCallback>, ev: LlmStreamEvent) {
    if let Some(f) = cb {
        f(ev);
    }
}

async fn wait_for_stop(cancel: &CancelToken) {
    while !cancel.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
}

fn emit_final_done(cb: &Option<LlmEventCallback>, resp: &LlmResponse) {
    emit(
        cb,
        LlmStreamEvent::Done {
            content: resp.content.clone(),
            thinking: resp.thinking.clone(),
            tool_calls: resp.tool_calls.clone(),
            usage: resp.usage.clone(),
        },
    );
}

#[derive(Debug)]
struct RawSseEvent {
    event: String,
    data: String,
}

#[derive(Default)]
struct SseLineParser {
    buf: Vec<u8>,
    event: String,
    data_lines: Vec<String>,
}

impl SseLineParser {
    fn push(&mut self, chunk: &[u8]) -> Vec<RawSseEvent> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches(['\r', '\n']);
            self.process_line(line, &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<RawSseEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let rem = std::mem::take(&mut self.buf);
            let line = String::from_utf8_lossy(&rem);
            self.process_line(line.trim_end_matches(['\r', '\n']), &mut out);
        }
        self.flush(&mut out);
        out
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<RawSseEvent>) {
        if line.is_empty() {
            self.flush(out);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.event = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.data_lines.push(rest.trim_start().to_string());
        }
    }

    fn flush(&mut self, out: &mut Vec<RawSseEvent>) {
        if self.data_lines.is_empty() && self.event.is_empty() {
            return;
        }
        let data = self.data_lines.join("\n");
        let event = std::mem::take(&mut self.event);
        self.data_lines.clear();
        out.push(RawSseEvent { event, data });
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    args_buf: String,
}

#[derive(Default)]
struct StreamAccumulator {
    content: String,
    thinking: String,
    finish_reason: String,
    usage: Value,
    tool_calls_by_idx: BTreeMap<usize, PartialToolCall>,
    explicit_tool_calls: Vec<ToolCall>,
    shape_error: Option<String>,
}

impl StreamAccumulator {
    /// The built-in worker's `done`: the whole answer (`text`, `thinking`, OpenAI-shaped
    /// `tool_calls`), `stats{prompt_tokens, reused_tokens, generated_tokens}` and, with tools,
    /// `shape_error`. It replaces what the streamed events built up.
    fn apply_worker_done(&mut self, val: &Value) {
        if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
            self.content = t.to_string();
        }
        if let Some(t) = val.get("thinking").and_then(|v| v.as_str()) {
            self.thinking = t.to_string();
        }
        self.explicit_tool_calls = val
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(parse_tool_call_value).collect())
            .unwrap_or_default();
        self.usage = val.get("stats").cloned().unwrap_or(Value::Null);
        self.shape_error = val.get("shape_error").and_then(|v| v.as_str()).map(str::to_string);
        let interrupted = val.get("interrupted") == Some(&Value::Bool(true));
        let finished = val.get("finished") != Some(&Value::Bool(false));
        self.finish_reason = if interrupted {
            "interrupted"
        } else if !self.explicit_tool_calls.is_empty() {
            "tool_calls"
        } else if !finished {
            "length"
        } else {
            "stop"
        }
        .to_string();
    }

    fn apply_sse_event(
        &mut self,
        ev: &RawSseEvent,
        cb: &Option<LlmEventCallback>,
    ) -> KernelResult<()> {
        let data = ev.data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            return Ok(());
        };

        // The built-in worker's events (`event: phase|thinking|delta|tool_call|done|error`).
        match ev.event.as_str() {
            "phase" => {
                if let Some(p) = val.get("detail").and_then(|v| v.as_str()) {
                    emit(cb, LlmStreamEvent::Phase(p.to_string(), val["fraction"].as_f64()));
                }
                return Ok(());
            }
            "thinking" => {
                if let Some(t) = val.get("delta").and_then(|v| v.as_str()) {
                    self.thinking.push_str(t);
                    emit(cb, LlmStreamEvent::Thinking(t.to_string()));
                }
                return Ok(());
            }
            "delta" => {
                if let Some(t) = val.get("delta").and_then(|v| v.as_str()) {
                    self.content.push_str(t);
                    emit(cb, LlmStreamEvent::Delta(t.to_string()));
                }
                return Ok(());
            }
            "tool_call" => {
                if let Some(tc) = parse_tool_call_value(&val) {
                    emit(cb, LlmStreamEvent::ToolCall(tc));
                }
                return Ok(());
            }
            "error" => {
                let status = val.get("status").and_then(|v| v.as_u64()).unwrap_or(500) as u16;
                let err = worker_llm_error(&val, status);
                emit(cb, LlmStreamEvent::Error(err.clone()));
                return Err(err);
            }
            "done" => {
                self.apply_worker_done(&val);
                return Ok(());
            }
            _ => {}
        }

        // OpenAI / llama.cpp chat.completion.chunk format.
        if let Some(u) = val.get("usage") {
            if !u.is_null() {
                self.usage = u.clone();
            }
        }
        if let Some(choice) = val
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                self.finish_reason = fr.to_string();
            }
            if let Some(delta) = choice.get("delta").and_then(|v| v.as_object()) {
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|v| v.as_str())
                {
                    if !r.is_empty() {
                        self.thinking.push_str(r);
                        emit(cb, LlmStreamEvent::Thinking(r.to_string()));
                    }
                }
                if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                    if !c.is_empty() {
                        self.content.push_str(c);
                        emit(cb, LlmStreamEvent::Delta(c.to_string()));
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for (fallback_idx, item) in tcs.iter().enumerate() {
                        let idx = item
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .map(|u| u as usize)
                            .unwrap_or(fallback_idx);
                        let slot = self.tool_calls_by_idx.entry(idx).or_default();
                        if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                            if !id.is_empty() {
                                slot.id = id.to_string();
                            }
                        }
                        if let Some(func) = item.get("function").and_then(|v| v.as_object()) {
                            if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                                if !name.is_empty() {
                                    slot.name.push_str(name);
                                }
                            }
                            if let Some(args) = func.get("arguments").and_then(|v| v.as_str()) {
                                slot.args_buf.push_str(args);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn into_response(self) -> LlmResponse {
        let mut tool_calls = self.explicit_tool_calls;
        for (idx, partial) in self.tool_calls_by_idx {
            if partial.name.is_empty() {
                continue;
            }
            let id = if partial.id.is_empty() {
                format!("call_{idx}")
            } else {
                partial.id
            };
            let arguments = serde_json::from_str::<Value>(&partial.args_buf)
                .unwrap_or_else(|_| Value::String(partial.args_buf));
            tool_calls.push(ToolCall {
                id,
                name: partial.name,
                arguments,
            });
        }
        let finish_reason = if self.finish_reason.is_empty() {
            if tool_calls.is_empty() {
                "stop".to_string()
            } else {
                "tool_calls".to_string()
            }
        } else {
            self.finish_reason
        };
        LlmResponse {
            content: self.content,
            thinking: self.thinking,
            tool_calls,
            finish_reason,
            usage: self.usage,
            shape_error: self.shape_error,
        }
    }
}

/// An OpenAI-shaped tool call `{id, function: {name, arguments}}` (`arguments` a JSON string).
fn parse_tool_call_value(val: &Value) -> Option<ToolCall> {
    let id = val.get("id").and_then(|v| v.as_str()).unwrap_or("call_0").to_string();
    let func = val.get("function")?.as_object()?;
    let name = func.get("name")?.as_str()?.to_string();
    let arguments = match func.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone())),
        Some(other) => other.clone(),
        None => Value::Object(Map::new()),
    };
    Some(ToolCall { id, name, arguments })
}

pub(crate) fn wire_messages(value: &Value) -> KernelResult<Vec<Value>> {
    let messages = value.as_array().filter(|rows| !rows.is_empty())
        .ok_or_else(|| KernelError::bad_request("Missing conversation messages."))?;
    let mut image_count = 0;
    for message in messages {
        if !matches!(message["role"].as_str(), Some("system" | "user" | "assistant" | "tool")) {
            return Err(KernelError::bad_request("Invalid conversation message role."));
        }
        if let Some(parts) = message["content"].as_array() {
            for part in parts {
                match part["type"].as_str() {
                    Some("text") if part["text"].is_string() => {}
                    Some("image_url") if part["image_url"]["url"].as_str()
                        .is_some_and(|url| url.starts_with("data:image/png;base64,") &&
                            url.len() < 4 * 1024 * 1024) => image_count += 1,
                    _ => return Err(KernelError::bad_request("Invalid conversation content.")),
                }
            }
        }
    }
    if image_count > 4 {
        return Err(KernelError::bad_request("A language model request may include at most four images."));
    }
    Ok(messages.clone())
}

/// A failed built-in worker request (an HTTP error body or an `error` event): `{error, code,
/// too_long}`.
fn worker_llm_error(val: &Value, status: u16) -> KernelError {
    let msg = val
        .get("error")
        .and_then(|v| v.as_str())
        .filter(|m| !m.is_empty())
        .unwrap_or("Language model generation failed.")
        .to_string();
    if val.get("too_long") == Some(&Value::Bool(true)) || status == 413 {
        return KernelError::new(ErrorCode::TooLong, msg).with_extra("too_long", json!(true));
    }
    match val.get("code").and_then(|v| v.as_str()) {
        Some("out_of_memory") => KernelError::out_of_memory(msg),
        Some("cancelled") => KernelError::cancelled(msg),
        Some("bad_request") => KernelError::bad_request(msg),
        _ if status == 409 => KernelError::busy(msg),
        _ => KernelError::unavailable(msg),
    }
}

/// A non-streamed OpenAI chat completion.
fn parse_single_completion_json(val: &Value) -> KernelResult<LlmResponse> {
    if let Some(choice) = val
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
    {
        let msg = choice.get("message").unwrap_or(choice);
        let content = msg
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let thinking = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let tool_calls = msg
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(parse_tool_call_value).collect())
            .unwrap_or_default();
        let finish_reason = choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("stop")
            .to_string();
        let usage = val.get("usage").cloned().unwrap_or(Value::Null);
        return Ok(LlmResponse {
            content,
            thinking,
            tool_calls,
            finish_reason,
            usage,
            shape_error: None,
        });
    }
    Err(KernelError::unavailable(
        "The language model server answered without a choice.",
    ))
}

fn extract_json_slice(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim();
        }
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim();
        }
    }
    trimmed
}

// -------------------------------------------------------------------------------------------------
// Procedural JSON Schema -> GBNF grammar converter (for built-in llama.cpp worker)

/// Convert a supported JSON Schema subset into a GBNF grammar string.
pub fn json_schema_to_gbnf(schema: &Value) -> KernelResult<String> {
    let mut conv = GbnfConverter::new();
    let root_rule = conv.visit(schema, "root")?;
    if root_rule != "root" {
        conv.rules.insert("root".to_string(), root_rule);
    }
    Ok(conv.format())
}

struct GbnfConverter {
    rules: BTreeMap<String, String>,
}

impl GbnfConverter {
    fn new() -> Self {
        let mut rules = BTreeMap::new();
        rules.insert("space".into(), "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}".into());
        Self { rules }
    }

    fn add_rule(&mut self, name: &str, rule: String) -> String {
        let safe: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let base = if safe.is_empty() {
            "rule".to_string()
        } else {
            safe
        };
        if !self.rules.contains_key(&base) || self.rules.get(&base) == Some(&rule) {
            self.rules.insert(base.clone(), rule);
            return base;
        }
        let mut i = 0usize;
        loop {
            let cand = format!("{base}{i}");
            if !self.rules.contains_key(&cand) || self.rules.get(&cand) == Some(&rule) {
                self.rules.insert(cand.clone(), rule);
                return cand;
            }
            i += 1;
        }
    }

    fn add_primitive(&mut self, prim: &str) -> String {
        match prim {
            "glyph" => {
                self.rules.entry("glyph".into()).or_insert_with(|| {
                    r#"[^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})"#.into()
                });
                "glyph".into()
            }
            "string" => {
                self.add_primitive("glyph");
                self.rules
                    .entry("string".into())
                    .or_insert_with(|| r#""\"" glyph* "\"" space"#.into());
                "string".into()
            }
            "integral-part" => {
                self.rules
                    .entry("integral-part".into())
                    .or_insert_with(|| "[0] | [1-9] [0-9]{0,15}".into());
                "integral-part".into()
            }
            "decimal-part" => {
                self.rules
                    .entry("decimal-part".into())
                    .or_insert_with(|| "[0-9]{1,16}".into());
                "decimal-part".into()
            }
            "integer" => {
                self.add_primitive("integral-part");
                self.rules
                    .entry("integer".into())
                    .or_insert_with(|| r#"("-"? integral-part) space"#.into());
                "integer".into()
            }
            "number" => {
                self.add_primitive("integral-part");
                self.add_primitive("decimal-part");
                self.rules.entry("number".into()).or_insert_with(|| {
                    r#"("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)? space"#
                        .into()
                });
                "number".into()
            }
            "boolean" => {
                self.rules
                    .entry("boolean".into())
                    .or_insert_with(|| r#"("true" | "false") space"#.into());
                "boolean".into()
            }
            "null" => {
                self.rules
                    .entry("null".into())
                    .or_insert_with(|| r#""null" space"#.into());
                "null".into()
            }
            "array" => {
                self.add_primitive("value");
                self.rules
                    .entry("array".into())
                    .or_insert_with(|| r#""[" space ( value ("," space value)* )? "]" space"#.into());
                "array".into()
            }
            "object" => {
                self.add_primitive("string");
                self.add_primitive("value");
                self.rules.entry("object".into()).or_insert_with(|| {
                    r#""{" space ( string ":" space value ("," space string ":" space value)* )? "}" space"#
                        .into()
                });
                "object".into()
            }
            "value" | _ => {
                if !self.rules.contains_key("value") {
                    self.rules.insert(
                        "value".into(),
                        "object | array | string | number | boolean | null".into(),
                    );
                    self.add_primitive("string");
                    self.add_primitive("number");
                    self.add_primitive("boolean");
                    self.add_primitive("null");
                    self.add_primitive("array");
                    self.add_primitive("object");
                }
                "value".into()
            }
        }
    }

    fn format_literal(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len() + 2);
        out.push('"');
        for ch in raw.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                other => out.push(other),
            }
        }
        out.push('"');
        out
    }

    fn visit(&mut self, schema: &Value, name: &str) -> KernelResult<String> {
        let Some(obj) = schema.as_object() else {
            return Err(KernelError::bad_request("Schema must be a JSON object."));
        };
        let rule_name = if name.is_empty() {
            "root".to_string()
        } else {
            name.to_string()
        };

        if let Some(alts) = obj
            .get("oneOf")
            .or_else(|| obj.get("anyOf"))
            .and_then(|v| v.as_array())
        {
            let mut parts = Vec::with_capacity(alts.len());
            for (i, sub) in alts.iter().enumerate() {
                parts.push(self.visit(sub, &format!("{rule_name}-alt-{i}"))?);
            }
            return Ok(self.add_rule(&rule_name, parts.join(" | ")));
        }

        if let Some(cval) = obj.get("const") {
            let lit = Self::format_literal(&cval.to_string());
            return Ok(self.add_rule(&rule_name, format!("{lit} space")));
        }

        if let Some(en) = obj.get("enum").and_then(|v| v.as_array()) {
            let alts: Vec<String> = en
                .iter()
                .map(|v| Self::format_literal(&v.to_string()))
                .collect();
            return Ok(self.add_rule(&rule_name, format!("({}) space", alts.join(" | "))));
        }

        if let Some(types) = obj.get("type").and_then(|v| v.as_array()) {
            let mut parts = Vec::with_capacity(types.len());
            for (i, t) in types.iter().enumerate() {
                let mut cloned = obj.clone();
                cloned.insert("type".into(), t.clone());
                parts.push(self.visit(&Value::Object(cloned), &format!("{rule_name}-t-{i}"))?);
            }
            return Ok(self.add_rule(&rule_name, parts.join(" | ")));
        }

        let ty = obj.get("type").and_then(|v| v.as_str());
        if matches!(ty, None | Some("object")) && obj.contains_key("properties") {
            let fields = obj
                .get("properties")
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default();
            let required: Vec<String> = obj
                .get("required")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();

            let mut kv_rules: Vec<(String, String, bool)> = Vec::new();
            for (fname, fschema) in &fields {
                let val_rule = self.visit(fschema, &format!("{rule_name}-{fname}"))?;
                let key_lit = Self::format_literal(&serde_json::to_string(fname).unwrap());
                let kv = self.add_rule(
                    &format!("{rule_name}-{fname}-kv"),
                    format!("{key_lit} space \":\" space {val_rule}"),
                );
                let is_req = required.iter().any(|r| r == fname);
                kv_rules.push((fname.clone(), kv, is_req));
            }
            let req_parts: Vec<String> = kv_rules
                .iter()
                .filter(|(_, _, r)| *r)
                .map(|(_, kv, _)| kv.clone())
                .collect();
            let opt_parts: Vec<String> = kv_rules
                .iter()
                .filter(|(_, _, r)| !*r)
                .map(|(_, kv, _)| kv.clone())
                .collect();

            let mut expr = String::from("\"{\" space ");
            expr.push_str(&req_parts.join(" \",\" space "));
            if !opt_parts.is_empty() {
                expr.push_str(" (");
                if !req_parts.is_empty() {
                    expr.push_str(" \",\" space ( ");
                }
                let mut chains = Vec::new();
                for i in 0..opt_parts.len() {
                    let mut c = opt_parts[i].clone();
                    for tail in &opt_parts[(i + 1)..] {
                        c.push_str(&format!(" (\",\" space {tail})?"));
                    }
                    chains.push(c);
                }
                expr.push_str(&chains.join(" | "));
                if !req_parts.is_empty() {
                    expr.push_str(" )");
                }
                expr.push_str(" )?");
            }
            expr.push_str(" \"}\" space");
            return Ok(self.add_rule(&rule_name, expr));
        }

        if matches!(ty, None | Some("array")) && obj.contains_key("items") {
            let item_rule = self.visit(obj.get("items").unwrap(), &format!("{rule_name}-item"))?;
            let min_items = obj.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let max_items = obj
                .get("maxItems")
                .and_then(|v| v.as_u64())
                .map(|u| u as usize);
            let rep = gbnf_repetition(&item_rule, min_items, max_items, Some("\",\" space"));
            return Ok(self.add_rule(&rule_name, format!("\"[\" space {rep} \"]\" space")));
        }

        if ty == Some("string") && (obj.contains_key("minLength") || obj.contains_key("maxLength"))
        {
            let glyph = self.add_primitive("glyph");
            let min_len = obj.get("minLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let max_len = obj
                .get("maxLength")
                .and_then(|v| v.as_u64())
                .map(|u| u as usize);
            let rep = gbnf_repetition(&glyph, min_len, max_len, None);
            return Ok(self.add_rule(&rule_name, format!("\"\\\"\" {rep} \"\\\"\" space")));
        }

        let prim = match ty {
            Some("string") => self.add_primitive("string"),
            Some("integer") => self.add_primitive("integer"),
            Some("number") => self.add_primitive("number"),
            Some("boolean") => self.add_primitive("boolean"),
            Some("null") => self.add_primitive("null"),
            Some("array") => self.add_primitive("array"),
            Some("object") | None => self.add_primitive("object"),
            Some(other) => {
                return Err(KernelError::bad_request(format!(
                    "Unsupported schema type '{other}' for grammar generation."
                )));
            }
        };
        if rule_name == "root" {
            return Ok(self.add_rule("root", prim));
        }
        Ok(prim)
    }

    fn format(&self) -> String {
        let mut lines = Vec::with_capacity(self.rules.len());
        if let Some(r) = self.rules.get("root") {
            lines.push(format!("root ::= {r}"));
        }
        for (k, v) in &self.rules {
            if k != "root" {
                lines.push(format!("{k} ::= {v}"));
            }
        }
        lines.join("\n")
    }
}

fn gbnf_repetition(
    item: &str,
    min_items: usize,
    max_items: Option<usize>,
    sep: Option<&str>,
) -> String {
    if max_items == Some(0) {
        return String::new();
    }
    match sep {
        None => match (min_items, max_items) {
            (0, None) => format!("{item}*"),
            (1, None) => format!("{item}+"),
            (0, Some(1)) => format!("{item}?"),
            (lo, Some(hi)) => format!("{item}{{{lo},{hi}}}"),
            (lo, None) => format!("{item}{{{lo},}}"),
        },
        Some(sep_rule) => {
            let tail_min = min_items.saturating_sub(1);
            let tail_max = max_items.map(|m| m.saturating_sub(1));
            let tail_atom = format!("({sep_rule} {item})");
            let tail = gbnf_repetition(&tail_atom, tail_min, tail_max, None);
            let seq = if tail.is_empty() {
                item.to_string()
            } else {
                format!("{item} {tail}")
            };
            if min_items == 0 {
                format!("({seq})?")
            } else {
                seq
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const APP_MODEL_ID: &str = "gemma-4-E2B-it";
    const APP_MODEL_FILE: &str = "gemma-4-E2B-it-Q4_K_M.gguf";

    fn test_state(dir: PathBuf) -> Arc<KernelState> {
        Arc::new(KernelState::new(crate::KernelPaths::from_root(dir)))
    }

    #[test]
    fn llm_catalogue_lists_folders_split_models_readers_and_unusable_files() {
        let root = std::env::temp_dir().join(format!("ps_llm_catalogue_{}", std::process::id()));
        let llm = root.join("llm");
        let app = llm.join(APP_MODEL_ID);
        let split = llm.join("split");
        fs::create_dir_all(&app).unwrap();
        fs::create_dir_all(&split).unwrap();
        let header = |key: &str, value: &str| {
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend(0u64.to_le_bytes());
            out.extend(2u64.to_le_bytes());
            let tokens = b"tokenizer.ggml.tokens";
            out.extend((tokens.len() as u64).to_le_bytes());
            out.extend(tokens);
            out.extend(9u32.to_le_bytes());
            out.extend(8u32.to_le_bytes());
            let count = 1u64 << 16;
            out.extend(count.to_le_bytes());
            for _ in 0..count {
                out.extend(1u64.to_le_bytes());
                out.push(b'x');
            }
            out.extend((key.len() as u64).to_le_bytes());
            out.extend(key.as_bytes());
            out.extend(8u32.to_le_bytes());
            out.extend((value.len() as u64).to_le_bytes());
            out.extend(value.as_bytes());
            out
        };
        fs::write(app.join(APP_MODEL_FILE), header("general.architecture", "gemma4")).unwrap();
        fs::write(app.join("mmproj-F16.gguf"), b"reader").unwrap();
        fs::write(split.join("model-00001-of-00002.gguf"), header("tokenizer.chat_template", "chatml")).unwrap();
        fs::write(split.join("model-00002-of-00002.gguf"), b"part two").unwrap();
        fs::write(llm.join("bad.gguf"), b"unreadable").unwrap();
        let declared = AppModel { id: APP_MODEL_ID.into(), name: "Gemma 4 E2B".into() };
        let catalogue = list_builtin_models(&root, Some(&declared));
        assert_eq!(catalogue.len(), 3);
        assert_eq!(catalogue[0].key, format!("b:{APP_MODEL_ID}"));
        assert_eq!(catalogue[0].name, "Gemma 4 E2B");
        assert!(catalogue[0].app);
        assert_eq!(catalogue[0].format, Some("gemma4"));
        assert!(catalogue[0].vision);
        assert_eq!(catalogue[1].problem, "This file can't be read.");
        assert_eq!(catalogue[2].key, "b:split");
        assert_eq!(catalogue[2].format, Some("template"));
        assert!(!catalogue[2].vision);
        let public = serde_json::to_value(&catalogue[0]).unwrap();
        assert_eq!(public["path"], format!("models/llm/{APP_MODEL_ID}/{APP_MODEL_FILE}"));
        assert!(public.get("mmproj_path").is_none());
        let _ = fs::remove_dir_all(&root);
    }
    use crate::gpu::UnavailableGpuTransport;

    #[test]
    fn endpoint_url_normalization_and_validation() {
        assert_eq!(
            normalize_endpoint_url("http://127.0.0.1:8080").unwrap(),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_endpoint_url("http://127.0.0.1:8080/v1/chat/completions").unwrap(),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_endpoint_url("https://api.example.com/custom/v2/chat/completions/").unwrap(),
            "https://api.example.com/custom/v2"
        );
        assert!(normalize_endpoint_url("ftp://127.0.0.1/v1").is_err());
        assert!(normalize_endpoint_url("http://user:pass@127.0.0.1:8080/v1").is_err());
        assert!(normalize_endpoint_url("http://127.0.0.1:8080/v1?x=1").is_err());
        assert!(is_loopback_url("http://127.0.0.1:8080/v1"));
        assert!(!is_loopback_url("https://api.example.com/v1"));
    }

    #[test]
    fn chat_template_kwargs_only_for_llama_cpp() {
        let req = LlmRequest {
            messages: vec![LlmMessage {
                role: "user".into(),
                content: "hi".into(),
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            }],
            thinking: Some(true),
            ..Default::default()
        };

        let llama_cfg = LlmConfig {
            endpoint_type: EndpointType::LlamaCpp,
            url: "http://127.0.0.1:8080/v1".into(),
            ..LlmConfig::builtin(String::new())
        };
        let llama_body = LlmService::build_external_payload(&llama_cfg, &req, true);
        assert_eq!(llama_body["chat_template_kwargs"]["enable_thinking"], true);

        let openai_cfg = LlmConfig {
            endpoint_type: EndpointType::OpenAiCompatible,
            url: "http://127.0.0.1:8080/v1".into(),
            ..LlmConfig::builtin(String::new())
        };
        let openai_body = LlmService::build_external_payload(&openai_cfg, &req, true);
        assert!(openai_body.get("chat_template_kwargs").is_none());
    }

    /// A worker that answers each endpoint with a fixed (status, content type, body) and records
    /// what it was sent.
    struct ScriptedWorker {
        root: PathBuf,
        answers: Vec<(&'static str, u16, &'static str, String)>,
        sent: std::sync::Mutex<Vec<(String, Value)>>,
    }

    impl GpuTransport for ScriptedWorker {
        fn health(&self) -> futures_util::future::BoxFuture<'_, KernelResult<Value>> {
            Box::pin(async { Ok(json!({ "ready": true })) })
        }
        fn call_json(
            &self,
            endpoint: &str,
            body: Value,
            _cancel: CancelToken,
            _progress: Option<crate::gpu::ProgressFn>,
        ) -> futures_util::future::BoxFuture<'_, KernelResult<Value>> {
            self.sent.lock().unwrap().push((endpoint.to_string(), body));
            Box::pin(async { Ok(json!({ "ok": true })) })
        }
        fn call_raw(
            &self,
            endpoint: &str,
            body: Value,
            _cancel: CancelToken,
            _progress: Option<crate::gpu::ProgressFn>,
        ) -> futures_util::future::BoxFuture<'_, KernelResult<crate::gpu::RawWorkerResponse>> {
            self.sent.lock().unwrap().push((endpoint.to_string(), body));
            let answer = self.answers.iter().find(|a| a.0 == endpoint).cloned();
            Box::pin(async move {
                let (_, status, ctype, text) = answer.ok_or_else(|| KernelError::not_found("no answer"))?;
                Ok(crate::gpu::RawWorkerResponse::from_bytes(status, ctype, text.into_bytes()))
            })
        }
        fn models_root(&self) -> PathBuf {
            self.root.clone()
        }
    }

    fn test_service(gpu: Arc<dyn GpuTransport>, dir: PathBuf) -> LlmService {
        let settings = Arc::new(SettingsManager::new(dir.clone()));
        register_settings(&settings);
        LlmService::new(gpu, test_state(dir), settings)
    }

    fn scripted(tag: &str, answers: Vec<(&'static str, u16, &'static str, String)>) -> (Arc<ScriptedWorker>, LlmService) {
        let root = std::env::temp_dir().join(format!("ps_llm_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("llm")).unwrap();
        fs::write(root.join("llm").join("tiny.gguf"), b"gguf").unwrap();
        let worker = Arc::new(ScriptedWorker { root, answers, sent: std::sync::Mutex::new(Vec::new()) });
        let svc = test_service(worker.clone(), worker.root.clone());
        (worker, svc)
    }

    #[cfg(not(feature = "llm"))]
    #[test]
    fn normal_build_has_no_builtin_engine_or_models() {
        let (_, svc) = scripted("no_builtin", vec![]);
        let cfg = svc.public_settings(&svc.settings).unwrap();
        assert_eq!(cfg["has_builtin"], false);
        assert_eq!(cfg["models"], json!([]));
        assert!(cfg["app_key"].is_null());
        assert_eq!(cfg["default"], "off");
    }

    #[cfg(feature = "llm")]
    fn builtin() -> LlmConfig {
        LlmConfig::builtin("tiny.gguf".into())
    }

    fn ask(text: &str) -> LlmRequest {
        LlmRequest {
            messages: vec![LlmMessage {
                role: "user".into(),
                content: text.into(),
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            }],
            ..Default::default()
        }
    }

    #[cfg(feature = "llm")]
    fn sse(events: &[Value]) -> String {
        events
            .iter()
            .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
            .collect()
    }

    #[cfg(feature = "llm")]
    #[tokio::test]
    async fn builtin_worker_events_are_read_as_the_worker_sends_them() {
        let call = json!({ "id": "call_7", "type": "tool_call", "function": { "name": "paint", "arguments": "{\"color\":\"red\"}" } });
        let stream = sse(&[
            json!({ "type": "phase", "detail": "Reading the prompt", "fraction": 0.0 }),
            json!({ "type": "thinking", "delta": "hmm" }),
            json!({ "type": "delta", "delta": "Sure." }),
            call.clone(),
            json!({
                "type": "done", "ok": true, "text": "Sure.", "thinking": "hmm",
                "tool_calls": [{ "id": "call_7", "type": "function", "function": { "name": "paint", "arguments": "{\"color\":\"red\"}" } }],
                "stats": { "prompt_tokens": 12, "reused_tokens": 4, "generated_tokens": 9 },
                "shape_error": null, "finished": true, "interrupted": false,
            }),
        ]);
        let (_, svc) = scripted("events", vec![("/llm/generate", 200, "text/event-stream", stream)]);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let cb: LlmEventCallback = Arc::new(move |ev| log.lock().unwrap().push(ev));
        let out = svc.complete_stream(&builtin(), &ask("hi"), Some(cb)).await.unwrap();
        assert_eq!(out.content, "Sure.");
        assert_eq!(out.thinking, "hmm");
        assert_eq!(out.tool_calls.len(), 1, "the done event's calls replace the streamed ones, never doubled");
        assert_eq!(out.tool_calls[0].name, "paint");
        assert_eq!(out.tool_calls[0].arguments, json!({ "color": "red" }));
        assert_eq!(out.finish_reason, "tool_calls");
        assert_eq!(out.usage, json!({ "prompt_tokens": 12, "reused_tokens": 4, "generated_tokens": 9 }));
        assert_eq!(out.shape_error, None);
        let seen = seen.lock().unwrap();
        assert!(seen.iter().any(|e| matches!(e, LlmStreamEvent::Phase(p, Some(0.0)) if p == "Reading the prompt")));
        assert!(seen.iter().any(|e| matches!(e, LlmStreamEvent::ToolCall(t) if t.id == "call_7")));

        // A raw answer that fits no shape.
        let stream = sse(&[json!({
            "type": "done", "ok": true, "text": "{oops", "thinking": "", "tool_calls": [],
            "stats": { "prompt_tokens": 1, "reused_tokens": 0, "generated_tokens": 2 },
            "shape_error": "not JSON", "finished": false, "interrupted": false,
        })]);
        let (_, svc) = scripted("shape", vec![("/llm/generate", 200, "text/event-stream", stream)]);
        let out = svc.complete_stream(&builtin(), &ask("hi"), None).await.unwrap();
        assert_eq!(out.shape_error.as_deref(), Some("not JSON"));
        assert_eq!(out.finish_reason, "length");
    }

    #[cfg(feature = "llm")]
    #[tokio::test]
    async fn builtin_worker_errors_keep_too_long() {
        let stream = sse(&[json!({ "type": "error", "ok": false, "code": "too_long", "error": "The prompt is too long.", "too_long": true, "status": 413 })]);
        let (_, svc) = scripted("err_event", vec![("/llm/generate", 200, "text/event-stream", stream)]);
        let err = svc.complete_stream(&builtin(), &ask("hi"), None).await.unwrap_err();
        assert!(is_too_long_error(&err), "{err:?}");
        assert_eq!(err.message, "The prompt is too long.");

        let body = json!({ "ok": false, "code": "too_long", "error": "Over the context.", "too_long": true }).to_string();
        let (_, svc) = scripted("err_status", vec![("/llm/generate", 413, "application/json", body)]);
        let err = svc.complete_stream(&builtin(), &ask("hi"), None).await.unwrap_err();
        assert!(is_too_long_error(&err));
        assert_eq!(err.message, "Over the context.");

        let body = json!({ "ok": false, "code": "out_of_memory", "error": "No room." }).to_string();
        let (_, svc) = scripted("err_oom", vec![("/llm/generate", 507, "application/json", body)]);
        let err = svc.complete_stream(&builtin(), &ask("hi"), None).await.unwrap_err();
        assert_eq!(err.code, crate::errors::ErrorCode::OutOfMemory);
    }

    #[cfg(feature = "llm")]
    #[tokio::test]
    async fn builtin_requests_never_mix_tools_with_thinking_or_a_grammar() {
        let done = sse(&[json!({ "type": "done", "ok": true, "text": "ok", "thinking": "", "tool_calls": [], "stats": {}, "finished": true })]);
        let (worker, svc) = scripted("mix", vec![("/llm/generate", 200, "text/event-stream", done)]);
        let tool = json!({ "type": "function", "function": { "name": "t", "parameters": { "type": "object", "properties": { "z": {}, "a": {} } } } });
        let mut req = ask("hi");
        req.tools = vec![tool];
        req.thinking = Some(true);
        svc.complete_stream(&builtin(), &req, None).await.unwrap();
        {
            let sent = worker.sent.lock().unwrap();
            let body = &sent.last().unwrap().1;
            assert_eq!(body["thinking"], false, "thinking stays off with tools");
            assert!(body.get("grammar").is_none());
            let keys: Vec<&String> = body["tools"][0]["function"]["parameters"]["properties"].as_object().unwrap().keys().collect();
            assert_eq!(keys, ["z", "a"], "tool parameters keep the caller's order");
        }
        req.response_schema = Some(json!({ "type": "object", "properties": { "x": { "type": "string" } } }));
        let err = svc.complete_stream(&builtin(), &req, None).await.unwrap_err();
        assert!(err.message.contains("not both"), "{}", err.message);

        let mut plain = ask("hi");
        plain.thinking = Some(true);
        plain.response_schema = Some(json!({ "type": "object", "properties": { "x": { "type": "string" } } }));
        svc.complete_stream(&builtin(), &plain, None).await.unwrap();
        assert_eq!(worker.sent.lock().unwrap().last().unwrap().1["thinking"], false, "a grammar turns thinking off");
    }

    type Seen = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

    /// A loopback llama.cpp router: records every request (`"METHOD /path?query"`, JSON body), answers
    /// `/slots` with `slots`, `/models/unload` with `unload_status`, and the chat with a plain reply.
    async fn fake_llama(slots: Value, unload_status: u16) -> (String, Seen) {
        use axum::response::IntoResponse;
        let seen: Seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(move |req: axum::extract::Request| {
            let log = Arc::clone(&log);
            let slots = slots.clone();
            async move {
                let path = req.uri().path_and_query().map(|p| p.to_string()).unwrap_or_default();
                let line = format!("{} {path}", req.method());
                let bytes = axum::body::to_bytes(req.into_body(), 1 << 20).await.unwrap();
                log.lock().unwrap().push((line, serde_json::from_slice(&bytes).unwrap_or(Value::Null)));
                let status = |code: u16| axum::http::StatusCode::from_u16(code).unwrap();
                if path.starts_with("/slots?") {
                    axum::Json(slots).into_response()
                } else if path == "/models/unload" {
                    (status(unload_status), "{}").into_response()
                } else if path == "/v1/chat/completions" {
                    axum::Json(json!({ "choices": [{ "message": { "role": "assistant", "content": "hi" }, "finish_reason": "stop" }] }))
                        .into_response()
                } else {
                    (status(200), "{}").into_response()
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (format!("http://127.0.0.1:{port}/v1"), seen)
    }

    fn local(endpoint_type: EndpointType, url: &str) -> (LlmService, LlmConfig) {
        let svc = test_service(Arc::new(UnavailableGpuTransport::new(std::env::temp_dir())), std::env::temp_dir());
        let cfg = LlmConfig { endpoint_type, url: url.into(), model: "qwen".into(), ..LlmConfig::builtin(String::new()) };
        (svc, cfg)
    }

    fn take(seen: &Seen) -> Vec<(String, Value)> {
        std::mem::take(&mut *seen.lock().unwrap())
    }

    /// A server listing its models as llama.cpp does: `qwen` takes text only, `other` lists no input kinds.
    async fn fake_blind_server() -> (String, Seen) {
        use axum::response::IntoResponse;
        let seen: Seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(move |req: axum::extract::Request| {
            let log = Arc::clone(&log);
            async move {
                let path = req.uri().path_and_query().map(|p| p.to_string()).unwrap_or_default();
                let line = format!("{} {path}", req.method());
                let bytes = axum::body::to_bytes(req.into_body(), 1 << 20).await.unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                log.lock().unwrap().push((line, body.clone()));
                let error = |code: u16, text: &str| (axum::http::StatusCode::from_u16(code).unwrap(), text.to_owned());
                match path.as_str() {
                    "/v1/models" => axum::Json(json!({ "data": [
                        { "id": "qwen", "architecture": { "input_modalities": ["text"] } },
                        { "id": "other" },
                    ] })).into_response(),
                    _ => error(404, "{}").into_response(),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (format!("http://127.0.0.1:{port}/v1"), seen)
    }

    #[tokio::test]
    async fn an_endpoint_model_list_says_whether_a_model_sees_images() {
        let (url, seen) = fake_blind_server().await;
        let (svc, mut cfg) = local(EndpointType::LlamaCpp, &url);
        assert!(!svc.endpoint_vision(&cfg).await, "qwen lists text only");
        assert_eq!(take(&seen).iter().map(|(line, _)| line.as_str()).collect::<Vec<_>>(), ["GET /v1/models"]);
        cfg.model = "other".into();
        assert!(svc.endpoint_vision(&cfg).await, "a model that lists nothing is unknown: yes");
    }

    #[tokio::test]
    async fn a_gpu_turn_unloads_a_local_llama_cpp_and_the_next_chat_restores_its_slot() {
        let (url, seen) = fake_llama(json!([{ "id": 1, "is_processing": false, "n_prompt_tokens": 0 }]), 200).await;
        let (svc, cfg) = local(EndpointType::LlamaCpp, &url);
        // Nothing used yet: a GPU turn asks nothing.
        assert_eq!(svc.release_local_llm().await, LocalRelease::default());

        svc.complete_stream(&cfg, &ask("hi"), None).await.unwrap();
        let got = take(&seen);
        assert_eq!(got[0].0, "GET /slots?model=qwen");
        assert_eq!((got[1].0.as_str(), &got[1].1["id_slot"]), ("POST /v1/chat/completions", &json!(1)));
        assert_eq!(got.len(), 2);

        // The GPU turn saves the slot, then unloads the model, and reports the eviction.
        let out = svc.release_local_llm().await;
        assert_eq!(out.event, Some(json!({ "type": "vram_evicted", "model": "qwen" })));
        let got = take(&seen);
        let file = slot_checkpoint_name(&normalize_endpoint_url(&url).unwrap(), "qwen", 1);
        assert!(file.starts_with("polysprite-slot-") && file.ends_with(".bin") && file.len() == 40, "{file}");
        assert_eq!(got[0], ("POST /slots/1?action=save".to_string(), json!({ "filename": file, "model": "qwen" })));
        assert_eq!(got[1], ("POST /models/unload".to_string(), json!({ "model": "qwen" })));
        assert_eq!(got.len(), 2);
        // Once released, the next turn leaves it alone.
        assert_eq!(svc.release_local_llm().await, LocalRelease::default());
        assert!(take(&seen).is_empty());

        // The next chat loads the model, restores the saved slot and names it.
        svc.complete_stream(&cfg, &ask("again"), None).await.unwrap();
        let got: Vec<String> = take(&seen).into_iter().map(|(line, body)| {
            if line.contains("restore") {
                assert_eq!(body, json!({ "filename": file, "model": "qwen" }));
            }
            if line.contains("chat/completions") {
                assert_eq!(body["id_slot"], 1);
            }
            line
        }).collect();
        assert_eq!(got, ["POST /models/load", "GET /slots?model=qwen", "POST /slots/1?action=restore", "POST /v1/chat/completions"]);
    }

    #[tokio::test]
    async fn a_local_server_keeps_its_model_while_a_chat_runs_or_when_no_slot_is_known() {
        // A cold server shows no slot before or after: the model stays loaded (its cache can't be saved).
        let (url, seen) = fake_llama(json!([]), 200).await;
        let (svc, cfg) = local(EndpointType::LlamaCpp, &url);
        svc.complete_stream(&cfg, &ask("hi"), None).await.unwrap();
        let got = take(&seen);
        assert!(got[1].1.get("id_slot").is_none(), "{got:?}");
        let out = svc.release_local_llm().await;
        assert!(out.event.is_none() && out.log.unwrap().contains("no safe chat slot"));
        assert!(take(&seen).is_empty());

        // A chat in flight keeps the model too; the turn after it ends releases it.
        let (url, seen) = fake_llama(json!({ "slots": [{ "id": 0, "is_processing": false, "n_prompt_tokens": 0 }] }), 200).await;
        let (svc, cfg) = local(EndpointType::LlamaCpp, &url);
        svc.complete_stream(&cfg, &ask("hi"), None).await.unwrap();
        take(&seen);
        let active = svc.begin_local_request();
        assert_eq!(svc.release_local_llm().await, LocalRelease::default());
        assert!(take(&seen).is_empty());
        drop(active);
        assert!(svc.release_local_llm().await.event.is_some());

        // A server elsewhere is never asked (only loopback ones share this GPU).
        let (svc, cfg) = local(EndpointType::LlamaCpp, "http://192.0.2.1:8080/v1");
        svc.mark_local_used(&cfg, "http://192.0.2.1:8080/v1", Some(0));
        assert_eq!(svc.release_local_llm().await, LocalRelease::default());
    }

    #[tokio::test]
    async fn an_openai_compatible_local_server_is_asked_to_unload_without_a_slot() {
        let (url, seen) = fake_llama(json!([]), 404).await;
        let (svc, cfg) = local(EndpointType::OpenAiCompatible, &url);
        svc.complete_stream(&cfg, &ask("hi"), None).await.unwrap();
        let got = take(&seen);
        assert_eq!(got.len(), 1, "no llama.cpp slot routes: {got:?}");
        assert!(got[0].1.get("id_slot").is_none());
        // Unload refused: the drawer hears why, and the next turn tries again.
        let out = svc.release_local_llm().await;
        assert_eq!(out.event, Some(json!({ "type": "vram_eviction_failed", "reason": "OpenAI-compatible router unload failed (HTTP 404)" })));
        assert_eq!(take(&seen).iter().map(|(l, _)| l.as_str()).collect::<Vec<_>>(), ["POST /models/unload"]);
        assert!(svc.release_local_llm().await.event.is_some());
    }

    #[cfg(feature = "llm")]
    #[tokio::test]
    async fn warm_and_generate_use_the_configured_context_unless_overridden() {
        let done = sse(&[json!({ "type": "done", "ok": true, "text": "ok", "finished": true })]);
        let (worker, svc) = scripted("warm", vec![("/llm/generate", 200, "text/event-stream", done)]);
        svc.settings.update(Map::from_iter([("llm.generation".into(), json!({ "n_ctx": 32768 }))])).unwrap();
        let cfg = builtin();
        svc.warm(&cfg).await.unwrap();
        let mut req = ask("hi");
        svc.complete_stream(&cfg, &req, None).await.unwrap();
        req.n_ctx = Some(6144);
        svc.complete_stream(&cfg, &req, None).await.unwrap();
        let sent = worker.sent.lock().unwrap();
        assert_eq!(sent[0].0, "/llm/load");
        assert_eq!(sent[0].1["n_ctx"], 32768);
        assert!(sent[0].1.get("n_ctx_min").is_none(), "the worker loads exactly n_ctx");
        assert_eq!(sent[1].0, "/llm/generate");
        assert_eq!(sent[1].1["n_ctx"], 32768);
        assert_eq!(sent[2].1["n_ctx"], 6144);
    }

    #[test]
    fn gbnf_converter_builds_valid_rules() {
        let schema = json!({
            "type": "object",
            "properties": {
                "title": { "type": "string" },
                "count": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["title"]
        });
        let gbnf = json_schema_to_gbnf(&schema).unwrap();
        assert!(gbnf.contains("root ::="));
        assert!(gbnf.contains("root-title-kv"));
        assert!(gbnf.contains("root-count-kv"));
    }
}
