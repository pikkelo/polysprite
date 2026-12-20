//! Unified model registry, side-file reader, and streaming SHA-256 downloader.
//!
//! Shared by core models and plugin-declared models (`[models.*]`). Side files marked
//! `readable_side_file = true` (`.json`, `.txt`, `.vocab`) may be read by their owning plugin.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use futures_util::StreamExt;
use reqwest::redirect::Policy as RedirectPolicy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::model_sources::{validate_bases, FileSource, ModelSources, SourceDisplay};
use crate::project::{clean_owner_segment, is_link, retry_rename};

/// What a model may download: weights the worker loads, ONNX external data beside its model, and plain
/// text/JSON side files. Pickle checkpoints (`.bin`, `.ckpt`, `.pt`, `.pth`, `.pkl`) are never here.
pub const MODEL_FILE_EXTS: &[&str] = &[
    ".safetensors",
    ".gguf",
    ".onnx",
    ".onnx_data",
    ".data",
    ".json",
    ".txt",
    ".vocab",
];

pub const READABLE_SIDE_FILE_EXTS: &[&str] = &[".json", ".txt", ".vocab"];

pub const MAX_REDIRECTS: usize = 10;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelFile {
    /// Where it lives, relative to its model's folder.
    pub rel_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<FileSource>,
    /// Other file names in the model's folder that count as this file (older
    /// names, quantized copies).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alt: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discover: Option<ModelFileDiscovery>,
    /// Listed and downloadable on its own, but the model is installed without it.
    #[serde(default)]
    pub optional: bool,
    /// Installed out of band when a downloadable source hasn't been published.
    #[serde(default)]
    pub local_only: bool,
    #[serde(default)]
    pub size_mb: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    pub sha256: String,
    /// Also check the digest of hand-installed files marked with a digest pin.
    #[serde(default)]
    pub pin_sha256: bool,
    #[serde(default)]
    pub readable_side_file: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelFileDiscovery {
    pub include: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<String>,
}

impl ModelFile {
    pub fn expected_bytes(&self) -> Option<u64> {
        self.size_bytes.or_else(|| {
            if self.size_mb > 0.0 && self.size_mb.is_finite() {
                Some((self.size_mb * 1_000_000.0).round() as u64)
            } else {
                None
            }
        })
    }
}

/// The sampling a model's makers recommend, used when nobody chose another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelItem {
    pub id: String,
    pub owner: String,
    /// Its relative folder under the model root. If omitted, use its
    /// own folder `plugins/<plugin>/<id>`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dir: String,
    /// Look for a complete preinstalled model at an operator-defined path, then in the cache root.
    #[serde(default)]
    pub lookup_preinstalled: bool,
    /// The Models & Storage group it's listed in, in words.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// Downloaded by Setup's "Download all"; the app needs it.
    #[serde(default)]
    pub required: bool,
    pub label: String,
    pub license: String,
    pub files: Vec<ModelFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<Sampling>,
    /// The built-in model of its group that the app starts with.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub default: bool,
}

impl ModelItem {
    pub fn total_size_mb(&self) -> f64 {
        let sum: f64 = self
            .files
            .iter()
            .map(|f| {
                if f.size_mb > 0.0 {
                    f.size_mb
                } else {
                    f.size_bytes.unwrap_or(0) as f64 / 1_000_000.0
                }
            })
            .sum();
        (sum * 10.0).round() / 10.0
    }

    /// The pinned download size, when every file has one.
    pub fn total_size_bytes(&self) -> Option<u64> {
        self.files.iter().map(|f| f.size_bytes).sum()
    }

}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFileStatus {
    pub rel_path: String,
    /// It, or one of its `alt` names, is there (at its pinned size).
    pub present: bool,
    /// The name that is there: `rel_path` or an `alt` one; empty when none is.
    pub found: String,
    /// The primary file or an alternate failed its installed-file checks.
    pub damaged: bool,
    pub optional: bool,
    pub downloadable: bool,
    /// The bytes on disk.
    pub size_bytes: u64,
    /// The pinned size.
    pub expected_bytes: u64,
    pub readable_side_file: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SourceDisplay>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelStatus {
    pub id: String,
    pub owner: String,
    pub label: String,
    pub license: String,
    pub group: String,
    pub required: bool,
    pub installed: bool,
    pub total_size_mb: f64,
    pub dir: String,
    pub files: Vec<ModelFileStatus>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DownloadProgress {
    pub file: String,
    pub host: String,
    pub file_bytes: u64,
    pub total_done_bytes: u64,
    pub total_bytes: u64,
    pub fraction: f64,
}

#[derive(Clone, Debug)]
pub struct DownloadOptions {
    pub sources: ModelSources,
    pub mirror_dir: Option<PathBuf>,
    pub timeout: Duration,
    /// Test-only escape hatch for loopback HTTP mock servers. Always `false` in production.
    pub allow_insecure_loopback: bool,
    /// Only these files (`rel_path`s, optional ones too); `None`: every file that isn't optional.
    pub only_files: Option<Vec<String>>,
    #[cfg(test)]
    pub(crate) tls_roots: Vec<reqwest::Certificate>,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            sources: ModelSources::default(),
            mirror_dir: None,
            timeout: Duration::from_secs(60),
            allow_insecure_loopback: false,
            only_files: None,
            #[cfg(test)]
            tls_roots: Vec::new(),
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Validation helpers (IDs, paths, hosts, IPs, URLs)

pub fn is_valid_model_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty()
        && b.len() <= 40
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-')
}

pub fn is_valid_sha256(sha: &str) -> bool {
    sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_valid_repo(repo: &str) -> bool {
    let Some((owner, name)) = repo.split_once('/') else {
        return false;
    };
    if owner.is_empty() || name.is_empty() || name.contains('/') {
        return false;
    }
    let ok = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    ok(owner) && ok(name)
}

pub fn is_valid_revision(rev: &str) -> bool {
    (7..=64).contains(&rev.len())
        && rev
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn clean_model_rel_path(raw: &str) -> KernelResult<String> {
    let norm = raw.trim().replace('\\', "/");
    let stripped = norm.trim_start_matches('/');
    let parts: Vec<&str> = stripped.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty()
        || parts
            .iter()
            .any(|s| *s == "." || *s == ".." || s.contains(':') || s.contains('\0'))
    {
        return Err(KernelError::bad_request(format!(
            "Invalid relative model file path '{raw}'."
        )));
    }
    let leaf_lower = parts.last().unwrap().to_ascii_lowercase();
    if !MODEL_FILE_EXTS.iter().any(|ext| leaf_lower.ends_with(ext)) {
        return Err(KernelError::bad_request(format!(
            "'{raw}' isn't a supported model file type."
        )));
    }
    Ok(parts.join("/"))
}

/// A model's folder under the models folder: plain segments, never `plugins/...` (each plugin's own
/// models live there by id).
pub fn clean_model_dir(raw: &str) -> KernelResult<String> {
    let norm = raw.trim().replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').collect();
    let bad = parts.iter().any(|s| {
        s.is_empty() || *s == "." || *s == ".." || s.starts_with('.') || s.contains(':') || s.contains('\0')
    });
    if bad || parts[0].eq_ignore_ascii_case("plugins") {
        return Err(KernelError::bad_request(format!(
            "A model's dir '{raw}' must be a folder inside the models folder (not under plugins/)."
        )));
    }
    Ok(parts.join("/"))
}

/// A model file name as a plugin writes it, stripped: inside its folder by
/// its letters alone, no drive or stream `:`, no leading slash or backslash, no `..`. Checked before
/// anything touches the disk.
pub fn model_name(raw: &str) -> KernelResult<String> {
    let n = raw.trim();
    if n.contains(':')
        || n.contains('\0')
        || n.starts_with('/')
        || n.starts_with('\\')
        || n.replace('\\', "/").split('/').any(|s| s == "..")
    {
        return Err(KernelError::bad_request("Choose a model inside the models folder."));
    }
    Ok(n.replace('\\', "/"))
}

/// The weight files a plugin may list in a model's folder.
pub const LISTED_WEIGHT_EXTS: &[&str] = &[".safetensors", ".gguf"];

struct InstalledDigest {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    digest: Mutex<Option<String>>,
}

fn installed_digest_matches(path: &Path, meta: &fs::Metadata, expected: &str) -> bool {
    static CACHE: OnceLock<Mutex<VecDeque<Arc<InstalledDigest>>>> = OnceLock::new();
    const MAX_CACHED: usize = 32;

    let Ok(modified) = meta.modified() else {
        return sha256_file(path).is_ok_and(|digest| digest == expected);
    };
    let size = meta.len();
    let entry = {
        let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
        let existing = cache.iter().position(|entry| {
            entry.path == path && entry.size == size && entry.modified == modified
        });
        let entry = existing.and_then(|index| cache.remove(index)).unwrap_or_else(|| {
            if cache.len() == MAX_CACHED {
                cache.pop_front();
            }
            Arc::new(InstalledDigest { path: path.to_owned(), size, modified, digest: Mutex::new(None) })
        });
        cache.push_back(Arc::clone(&entry));
        entry
    };
    let mut digest = entry.digest.lock().unwrap();
    if digest.is_none() {
        *digest = sha256_file(&entry.path).ok();
    }
    digest.as_deref() == Some(expected)
}

/// Where `f` is in `base`: (present, found name, damaged, bytes on disk).
fn file_state(base: &Path, item: &ModelItem, f: &ModelFile) -> (bool, String, bool, u64) {
    let Ok(root) = base.canonicalize() else { return (false, String::new(), false, 0) };
    let mut damaged = false;
    let mut on_disk = 0;
    for rel in std::iter::once(&f.rel_path).chain(&f.alt) {
        let Ok(path) = root.join(rel).canonicalize() else { continue };
        if !path.starts_with(&root) { continue; }
        let Ok(meta) = path.metadata() else { continue };
        if !meta.is_file() { continue; }
        let size = meta.len();
        if rel == &f.rel_path { on_disk = size; }
        let pin = if rel == &f.rel_path { Some(f) } else {
            item.files.iter().find(|other| other.rel_path == *rel)
        };
        // Alternate quantizations with their own declaration use their own pins. Alternate
        // variants without download pins only need a non-empty file.
        let matches = size > 0 && pin.is_none_or(|pin| {
            pin.size_bytes.is_none_or(|want| size == want)
                && (pin.sha256.is_empty() || (pin.size_bytes.is_some() && !pin.pin_sha256)
                    || installed_digest_matches(&path, &meta, &pin.sha256))
        });
        if matches {
            return (true, rel.clone(), false, size);
        }
        damaged |= pin.is_some();
    }
    if on_disk == 0 {
        if let Some(rule) = &f.discover {
            let include = regex::Regex::new(&rule.include).expect("registered model discovery pattern");
            let exclude = rule.exclude.as_ref().map(|pattern| {
                regex::Regex::new(pattern).expect("registered model exclusion pattern")
            });
            if let Some((name, bytes)) = list_weight_files(&root, &root).into_iter().find(|(name, bytes)| {
                *bytes > 0 && include.is_match(name) && exclude.as_ref().is_none_or(|rule| !rule.is_match(name))
            }) {
                return (true, name, false, bytes);
            }
        }
    }
    (false, String::new(), damaged, on_disk)
}

fn list_weight_files(base: &Path, start: &Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut stack = vec![start.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::metadata(&path) else { continue };
            if meta.is_dir() {
                if !is_link(&path) {
                    stack.push(path);
                }
                continue;
            }
            let lower = path.to_string_lossy().to_ascii_lowercase();
            if meta.is_file() && LISTED_WEIGHT_EXTS.iter().any(|ext| lower.ends_with(ext)) {
                if let Ok(relative) = path.strip_prefix(base) {
                    out.push((relative.to_string_lossy().replace('\\', "/"), meta.len()));
                }
            }
        }
    }
    out.sort();
    out
}

pub fn is_readable_side_ext(rel_path: &str) -> bool {
    let low = rel_path.to_ascii_lowercase();
    READABLE_SIDE_FILE_EXTS.iter().any(|ext| low.ends_with(ext))
}

pub fn is_allowed_host(host: &str, patterns: &[String]) -> bool {
    let h = host.trim().to_ascii_lowercase();
    let h = h.trim_end_matches('.');
    if h.is_empty() {
        return false;
    }
    for pat in patterns {
        let p = pat.trim().to_ascii_lowercase();
        let p = p.trim_end_matches('.');
        if let Some(suffix) = p.strip_prefix('*').filter(|suffix| suffix.starts_with('.') && suffix.len() > 1) {
            if h.ends_with(suffix) && h.len() > suffix.len() {
                return true;
            }
        } else if h == p {
            return true;
        }
    }
    false
}

/// True when `ip` is loopback, private, link-local, multicast, unspecified, or reserved.
/// Permits RFC 2544 benchmarking range (`198.18.0.0/15`) used by TUN fake-IP proxies.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_blocked_ipv4(v4);
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || ((v6.segments()[0] & 0xfe00) == 0xfc00) // unique local fc00::/7
                || ((v6.segments()[0] & 0xffc0) == 0xfe80) // link-local fe80::/10
        }
    }
}

fn is_blocked_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    // Allow 198.18.0.0/15 (TUN proxy fake-IP range).
    if o[0] == 198 && (o[1] == 18 || o[1] == 19) {
        return false;
    }
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_multicast()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || o[0] == 0
        || (o[0] == 100 && (o[1] & 0xc0) == 64) // CGNAT 100.64.0.0/10
        || o[0] >= 240 // reserved
}

pub fn validate_download_url(
    raw: &str,
    allowed_hosts: &[String],
    allow_insecure_loopback: bool,
) -> KernelResult<Url> {
    validate_remote_url(raw, Some(allowed_hosts), allow_insecure_loopback)
}

/// Downloads of unknown content still require public DNS resolution. Pinned model downloads may
/// use proxy-resolved names, after checking the operator's allowlist on every hop.
pub fn validate_public_download_url(raw: &str) -> KernelResult<Url> {
    validate_remote_url(raw, None, false)
}

fn validate_remote_url(raw: &str, allowed_hosts: Option<&[String]>, allow_insecure_loopback: bool) -> KernelResult<Url> {
    let trimmed = raw.trim();
    let parsed = Url::parse(trimmed)
        .map_err(|_| KernelError::forbidden(format!("Invalid download URL '{trimmed}'.")))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(KernelError::forbidden(
            "Download URLs cannot include credentials.",
        ));
    }
    let host = parsed
        .host_str()
        .map(|h| h.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if host.is_empty() {
        return Err(KernelError::forbidden("Download URL has no host."));
    }
    if allow_insecure_loopback
        && parsed.scheme() == "http"
        && (host == "127.0.0.1" || host == "[::1]" || host == "localhost")
    {
        return Ok(parsed);
    }
    if parsed.scheme() != "https" {
        return Err(KernelError::forbidden(format!(
            "Blocked non-HTTPS download URL: '{trimmed}'."
        )));
    }
    if allowed_hosts.is_some_and(|hosts| !is_allowed_host(&host, hosts)) {
        return Err(KernelError::forbidden(format!(
            "Blocked download host '{host}' (not on allowlist)."
        )));
    }
    if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
        if is_blocked_ip(ip) {
            return Err(KernelError::forbidden(format!(
                "Blocked download host '{host}': private or local address."
            )));
        }
    }
    if allowed_hosts.is_none() {
        check_dns_public(&parsed)?;
    }
    Ok(parsed)
}

fn check_dns_public(parsed: &Url) -> KernelResult<()> {
    let host = parsed.host_str().unwrap_or("");
    let port = parsed.port_or_known_default().unwrap_or(443);
    let addrs = (host, port).to_socket_addrs().map_err(|e| {
        KernelError::unavailable(format!("Couldn't resolve download host '{host}' ({e})."))
            .with_retryable(true)
    })?;
    let mut saw_any = false;
    for addr in addrs {
        saw_any = true;
        if is_blocked_ip(addr.ip()) {
            return Err(KernelError::forbidden(format!(
                "Blocked download host '{host}': resolves to a private or local address."
            )));
        }
    }
    if !saw_any {
        return Err(
            KernelError::unavailable(format!("Couldn't resolve download host '{host}'."))
                .with_retryable(true),
        );
    }
    Ok(())
}

pub fn sha256_file(path: &Path) -> KernelResult<String> {
    let mut f = File::open(path).map_err(|e| KernelError::from_io(&e, Some(path), None))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| KernelError::from_io(&e, Some(path), None))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_lower(&hasher.finalize())
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// -------------------------------------------------------------------------------------------------
// ModelRegistry

#[derive(Clone, Debug)]
pub struct ModelRegistry {
    pub models_root: PathBuf,
    items: BTreeMap<(String, String), ModelItem>,
}

impl ModelRegistry {
    pub fn new(models_root: PathBuf) -> Self {
        Self {
            models_root,
            items: BTreeMap::new(),
        }
    }

    /// Validate and register a `ModelItem` owned by `core` or `plugin:<name>`.
    pub fn register(&mut self, mut item: ModelItem) -> KernelResult<()> {
        if !is_valid_model_id(&item.id) {
            return Err(KernelError::bad_request(format!(
                "Model '{}' needs an id in lowercase letters, digits, '-' and '_'.",
                item.id
            )));
        }
        let _owner_seg = clean_owner_segment(&item.owner)?;
        if item.license.trim().is_empty() {
            return Err(KernelError::bad_request(format!(
                "Model '{}' must state its license.",
                item.id
            )));
        }
        if item.files.is_empty() {
            return Err(KernelError::bad_request(format!(
                "Model '{}' needs a non-empty files list.",
                item.id
            )));
        }
        if !item.dir.trim().is_empty() {
            item.dir = clean_model_dir(&item.dir)?;
        } else {
            item.dir.clear();
        }
        let mut seen = HashSet::new();
        for f in &mut item.files {
            f.rel_path = clean_model_rel_path(&f.rel_path)?;
            if item.lookup_preinstalled && (f.rel_path.contains('/')
                || !LISTED_WEIGHT_EXTS.iter().any(|ext| f.rel_path.ends_with(ext)))
            {
                return Err(KernelError::bad_request("A preinstalled model directory must contain weight files."));
            }
            for alt in &mut f.alt {
                *alt = clean_model_rel_path(alt)?;
            }
            if let Some(rule) = &f.discover {
                for pattern in std::iter::once(&rule.include).chain(rule.exclude.as_ref()) {
                    regex::Regex::new(pattern).map_err(|error| KernelError::bad_request(format!(
                        "Model '{}', file '{}': invalid discovery pattern: {error}", item.id, f.rel_path,
                    )))?;
                }
            }
            if !seen.insert(f.rel_path.clone()) {
                return Err(KernelError::bad_request(format!(
                    "Model '{}': duplicate file path '{}'.",
                    item.id, f.rel_path
                )));
            }
            if f.readable_side_file && !is_readable_side_ext(&f.rel_path) {
                return Err(KernelError::bad_request(format!(
                    "Model '{}': side file '{}' must be .json, .txt, or .vocab.",
                    item.id, f.rel_path
                )));
            }
            f.sha256 = f.sha256.trim().to_ascii_lowercase();
            if !is_valid_sha256(&f.sha256) {
                return Err(KernelError::bad_request(format!(
                    "Model '{}': file '{}' needs a 64-hex-symbol sha256.",
                    item.id, f.rel_path
                )));
            }
            if !f.size_bytes.is_some_and(|n| n > 0) {
                return Err(KernelError::bad_request(format!(
                    "Model '{}': file '{}' needs its size_bytes.",
                    item.id, f.rel_path
                )));
            }
            match &mut f.from {
                Some(source) if !f.local_only => {
                    source.path = clean_model_rel_path(&source.path)?;
                    validate_bases(&source.bases)?;
                }
                None if f.local_only => {}
                _ => return Err(KernelError::bad_request(format!(
                    "Model '{}': file '{}' needs exactly one of from or local_only.", item.id, f.rel_path
                ))),
            }
        }
        let key = (item.owner.clone(), item.id.clone());
        if self.items.contains_key(&key) {
            return Err(KernelError::bad_request(format!(
                "Model '{}' for '{}' is declared twice.",
                item.id, item.owner
            )));
        }
        // Models sharing a folder may name the same file only as the same file.
        if !item.dir.is_empty() {
            for other in self.items.values().filter(|o| o.dir == item.dir) {
                for f in &item.files {
                    if let Some(g) = other.files.iter().find(|g| g.rel_path == f.rel_path) {
                        if g.sha256 != f.sha256 {
                            return Err(KernelError::bad_request(format!(
                                "Model '{}': '{}/{}' is already declared by '{}' ({}) as another file.",
                                item.id, item.dir, f.rel_path, other.id, other.owner
                            )));
                        }
                    }
                }
            }
        }
        self.items.insert(key, item);
        Ok(())
    }

    /// Register a model item with relaxed URL validation for local unit tests only.
    #[cfg(test)]
    pub(crate) fn register_unchecked_url(&mut self, mut item: ModelItem) -> KernelResult<()> {
        for f in &mut item.files {
            f.rel_path = clean_model_rel_path(&f.rel_path)?;
            f.sha256 = f.sha256.trim().to_ascii_lowercase();
        }
        self.items
            .insert((item.owner.clone(), item.id.clone()), item);
        Ok(())
    }

    pub fn get(&self, owner: &str, model_id: &str) -> Option<&ModelItem> {
        self.items.get(&(owner.to_string(), model_id.to_string()))
    }

    pub fn list(&self) -> Vec<&ModelItem> {
        self.items.values().collect()
    }

    pub fn model_dir(&self, owner: &str, model_id: &str) -> KernelResult<PathBuf> {
        if !is_valid_model_id(model_id) {
            return Err(KernelError::bad_request(format!(
                "Invalid model id '{model_id}'."
            )));
        }
        if let Some(item) = self.get(owner, model_id).filter(|i| !i.dir.is_empty()) {
            let mut dir = self.models_root.clone();
            for seg in item.dir.split('/') {
                dir.push(seg);
            }
            return Ok(dir);
        }
        let seg = clean_owner_segment(owner)?;
        if owner == "core" {
            Ok(self.models_root.join("core").join(model_id))
        } else {
            Ok(self.models_root.join("plugins").join(seg).join(model_id))
        }
    }

    pub fn is_installed(&self, owner: &str, model_id: &str) -> KernelResult<bool> {
        let item = self.get(owner, model_id).ok_or_else(|| {
            KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'."))
        })?;
        let base = self.model_dir(owner, model_id)?;
        if item.lookup_preinstalled {
            return Ok(self.preinstalled_dir(item, &base).is_some());
        }
        Ok(item.files.iter().filter(|f| !f.optional).all(|f| file_state(&base, item, f).0))
    }

    fn preinstalled_dir(&self, item: &ModelItem, base: &Path) -> Option<PathBuf> {
        let env = format!("POLYSPRITE_{}_DIR", item.dir.to_ascii_uppercase().replace('-', "_"));
        let explicit = std::env::var(&env).ok().filter(|v| !v.trim().is_empty())
            .map(|v| PathBuf::from(v.trim()));
        let cache = self.models_root.file_name().and_then(|s| s.to_str())
            .filter(|s| s.eq_ignore_ascii_case("models"))
            .and_then(|_| self.models_root.parent())
            .map(|p| p.join(&item.dir));
        explicit.into_iter().chain([base.to_path_buf()]).chain(cache).find(|dir| {
            item.files.iter().filter(|f| !f.optional).all(|f| {
                file_state(dir, item, f).0
            })
        })
    }

    pub(crate) fn preinstalled_model_dir(&self, owner: &str, token: &str) -> KernelResult<Option<PathBuf>> {
        let Some(dir) = token.strip_prefix("$model:") else { return Ok(None) };
        let Some(item) = self.items.values()
            .find(|item| item.owner == owner && item.lookup_preinstalled && item.dir == dir)
        else { return Ok(None) };
        let base = self.model_dir(owner, &item.id)?;
        self.preinstalled_dir(item, &base).map(|dir| {
            fs::canonicalize(&dir).map_err(|e| KernelError::from_io(&e, Some(&dir), None))
        }).transpose()
    }

    /// Whether `rel` (by the `model_name` rules) is a non-empty file in the model's folder
    /// (`ctx.me.modelHas`).
    pub fn has_file(&self, owner: &str, model_id: &str, rel: &str) -> KernelResult<bool> {
        self.get(owner, model_id).ok_or_else(|| {
            KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'."))
        })?;
        let rel = model_name(rel)?;
        if rel.is_empty() {
            return Ok(false);
        }
        let p = self.model_dir(owner, model_id)?.join(&rel);
        Ok(fs::metadata(&p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false))
    }

    /// The `.safetensors` / `.gguf` files under `sub` of the model's folder (`ctx.me.modelList`):
    /// posix paths relative to the model's folder with their sizes, sorted; none when it's missing.
    /// Folders that are links are not entered.
    pub fn list_files(&self, owner: &str, model_id: &str, sub: &str) -> KernelResult<Vec<(String, u64)>> {
        self.get(owner, model_id).ok_or_else(|| {
            KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'."))
        })?;
        let sub = model_name(sub)?;
        let base = self.model_dir(owner, model_id)?;
        let start = if sub.trim_matches('/').is_empty() { base.clone() } else { base.join(sub.trim_matches('/')) };
        Ok(list_weight_files(&base, &start))
    }

    pub fn status(&self, owner: &str, model_id: &str) -> KernelResult<ModelStatus> {
        let item = self.get(owner, model_id).ok_or_else(|| {
            KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'."))
        })?;
        let base = self.model_dir(owner, model_id)?;
        let preinstalled = item.lookup_preinstalled.then(|| self.preinstalled_dir(item, &base)).flatten();
        let base = preinstalled.as_ref().unwrap_or(&base);
        let mut files = Vec::with_capacity(item.files.len());
        let mut all_present = true;
        for f in &item.files {
            let (present, found, damaged, size_bytes) = file_state(base, item, f);
            if !present && !f.optional {
                all_present = false;
            }
            files.push(ModelFileStatus {
                rel_path: f.rel_path.clone(),
                present,
                found,
                damaged,
                optional: f.optional,
                downloadable: !f.local_only,
                size_bytes,
                expected_bytes: f.expected_bytes().unwrap_or(0),
                readable_side_file: f.readable_side_file,
                source: None,
            });
        }
        Ok(ModelStatus {
            id: item.id.clone(),
            owner: item.owner.clone(),
            label: item.label.clone(),
            license: item.license.clone(),
            group: item.group.clone(),
            required: item.required,
            installed: if item.lookup_preinstalled { preinstalled.is_some() } else { all_present },
            total_size_mb: item.total_size_mb(),
            dir: base.to_string_lossy().replace('\\', "/"),
            files,
        })
    }

    pub fn all_statuses(&self) -> Vec<ModelStatus> {
        self.items
            .values()
            .filter_map(|item| self.status(&item.owner, &item.id).ok())
            .collect()
    }

    pub fn statuses_with_sources(&self, sources: &ModelSources) -> Vec<ModelStatus> {
        let mut statuses = self.all_statuses();
        for status in &mut statuses {
            if let Some(item) = self.get(&status.owner, &status.id) {
                for (file, spec) in status.files.iter_mut().zip(&item.files) {
                    file.source = spec.from.as_ref().and_then(|source| sources.display(source));
                }
            }
        }
        statuses
    }


    /// Read only bounded trigger metadata associated with an installed weight file.
    pub fn weight_metadata(&self, owner: &str, id: &str, rel: &str) -> KernelResult<serde_json::Value> {
        use std::io::Read;

        let rel = model_name(rel)?;
        if !rel.to_ascii_lowercase().ends_with(".safetensors") || !self.has_file(owner, id, &rel)? {
            return Ok(serde_json::Value::Null);
        }
        let unavailable = || KernelError::forbidden("Model metadata must stay in the models folder.");
        let root = self.models_root.canonicalize().map_err(|_| unavailable())?;
        let base = self.model_dir(owner, id)?.canonicalize().map_err(|_| unavailable())?;
        let local = base.join(rel);
        let file = local.canonicalize().map_err(|_| unavailable())?;
        if !base.starts_with(&root) || !file.starts_with(&base) {
            return Err(unavailable());
        }

        let read_sidecar = |ext, limit| -> Option<Vec<u8>> {
            let path = local.with_extension(ext).canonicalize().ok()?;
            if !path.starts_with(&base) || !path.is_file() {
                return None;
            }
            let mut bytes = Vec::new();
            fs::File::open(path).ok()?.take(limit).read_to_end(&mut bytes).ok()?;
            Some(bytes)
        };
        let text = read_sidecar("txt", 4096).map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
        let sidecar = read_sidecar("json", 65536)
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
        let header = (|| {
            let mut weight = fs::File::open(file).ok()?;
            let mut prefix = [0; 8];
            weight.read_exact(&mut prefix).ok()?;
            let length = u64::from_le_bytes(prefix);
            if !(2..=4 * 1024 * 1024).contains(&length) {
                return None;
            }
            let mut bytes = vec![0; length as usize];
            weight.read_exact(&mut bytes).ok()?;
            serde_json::from_slice::<serde_json::Value>(&bytes).ok()
        })();

        let select = |data: Option<&serde_json::Value>, keys: &[&str]| {
            let mut selected = serde_json::Map::new();
            for &key in keys {
                if let Some(value) = data.and_then(|data| data.get(key)) {
                    if value.is_string() || value.as_array().is_some_and(|items| items.iter().all(serde_json::Value::is_string)) {
                        selected.insert(key.to_owned(), value.clone());
                    }
                }
            }
            selected
        };
        Ok(serde_json::json!({
            "text": text,
            "sidecar": select(sidecar.as_ref(), &["trainedWords", "trigger_words"]),
            "header": select(header.as_ref().and_then(|data| data.get("__metadata__")),
                &["trigger_words", "ss_trigger_words", "modelspec.trigger_phrase"]),
        }))
    }

    /// Read a declared readable side file (`.json`, `.txt`, `.vocab`) belonging to `owner`'s model.
    pub fn read_side_file(&self, owner: &str, model_id: &str, file: &str) -> KernelResult<Vec<u8>> {
        let item = self.get(owner, model_id).ok_or_else(|| {
            KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'."))
        })?;
        let clean_rel = clean_model_rel_path(file)?;
        let spec = item
            .files
            .iter()
            .find(|f| f.rel_path == clean_rel)
            .ok_or_else(|| {
                KernelError::not_found(format!(
                    "Model '{model_id}' does not declare side file '{clean_rel}'."
                ))
            })?;
        if !spec.readable_side_file || !is_readable_side_ext(&spec.rel_path) {
            return Err(KernelError::forbidden(format!(
                "Model file '{clean_rel}' is not marked readable."
            )));
        }
        let cur = self.side_file_path(owner, model_id, &clean_rel)?;
        fs::read(&cur).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                KernelError::not_found(format!(
                    "Model side file '{clean_rel}' is not downloaded yet."
                ))
            } else {
                KernelError::from_io(&e, Some(&cur), None)
            }
        })
    }

    fn side_file_path(&self, owner: &str, model_id: &str, clean_rel: &str) -> KernelResult<PathBuf> {
        let mut cur = self.model_dir(owner, model_id)?;
        for seg in clean_rel.split('/') {
            cur.push(seg);
            if is_link(&cur) {
                return Err(KernelError::forbidden("Model side file cannot be a link."));
            }
        }
        Ok(cur)
    }

    pub fn read_side_file_text(&self, owner: &str, model_id: &str, file: &str) -> KernelResult<String> {
        const MODEL_TEXT_MAX: u64 = 32 << 20;
        let item = self.get(owner, model_id)
            .ok_or_else(|| KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'.")).with_field("id"))?;
        let spec = item.files.iter().find(|f| f.rel_path == file)
            .ok_or_else(|| KernelError::not_found(format!("The model '{model_id}' has no file '{file}'.")).with_field("file"))?;
        if !spec.readable_side_file || !is_readable_side_ext(file) {
            return Err(KernelError::forbidden(format!("Model file '{file}' is not marked readable.")).with_field("file"));
        }
        if !self.is_installed(owner, model_id)? {
            return Err(KernelError::unavailable(format!(
                "{} isn't downloaded yet: call me.ensureModel('{model_id}') first.", item.label
            )).with_field("id"));
        }
        let path = self.side_file_path(owner, model_id, file)?;
        let mut input = fs::File::open(&path)
            .map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut std::io::Read::take(&mut input, MODEL_TEXT_MAX + 1), &mut bytes)
            .map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
        if bytes.len() as u64 > MODEL_TEXT_MAX {
            return Err(KernelError::bad_request(format!("'{file}' is too large to read as text.")).with_field("file"));
        }
        String::from_utf8(bytes)
            .map_err(|_| KernelError::bad_request(format!("'{file}' isn't UTF-8 text.")).with_field("file"))
    }

    /// Download all missing/mismatched files of a registered model using async streaming `reqwest`,
    /// reporting progress, honouring cancellation, and verifying SHA-256 before atomic rename.
    pub async fn download<F>(
        &self,
        owner: &str,
        model_id: &str,
        opts: &DownloadOptions,
        cancel: Arc<AtomicBool>,
        mut on_progress: F,
    ) -> KernelResult<PathBuf>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        let item = self
            .get(owner, model_id)
            .ok_or_else(|| {
                KernelError::not_found(format!("Unknown model '{model_id}' for '{owner}'."))
            })?
            .clone();
        let dest_dir = self.model_dir(owner, model_id)?;
        if item.lookup_preinstalled {
            if let Some(existing) = self.preinstalled_dir(&item, &dest_dir).filter(|p| *p != dest_dir) {
                return Ok(existing);
            }
        }
        // One download per model at a time: a second request waits, then finds the files in place
        // instead of writing the same `.part` files alongside the first.
        let model_lock = download_lock(&dest_dir);
        let _held = model_lock.lock().await;
        fs::create_dir_all(&dest_dir)
            .map_err(|e| KernelError::from_io(&e, Some(&dest_dir), None))?;

        let mut total_bytes: u64 = 0;
        let mut pending: Vec<ModelFile> = Vec::new();
        if let Some(only) = &opts.only_files {
            if let Some(bad) = only.iter().find(|r| !item.files.iter().any(|f| &f.rel_path == *r)) {
                return Err(KernelError::bad_request(format!("{} has no file '{bad}'.", item.label)));
            }
        }
        for f in &item.files {
            let wanted = match &opts.only_files {
                Some(only) => only.iter().any(|r| r == &f.rel_path),
                None => !f.optional,
            };
            // Use the same installed-file checks as Setup.
            if wanted && !file_state(&dest_dir, &item, f).0 {
                total_bytes = total_bytes.saturating_add(f.expected_bytes().unwrap_or(0));
                pending.push(f.clone());
            }
        }
        if pending.is_empty() {
            on_progress(DownloadProgress {
                file: String::new(),
                host: String::new(),
                file_bytes: 0,
                total_done_bytes: total_bytes,
                total_bytes,
                fraction: 1.0,
            });
            return Ok(dest_dir);
        }

        let hosts_for_redirect = opts.sources.allowed_hosts.clone();
        let allow_loopback = opts.allow_insecure_loopback;
        let redirect_policy = RedirectPolicy::custom(move |attempt| {
            if attempt.previous().len() >= MAX_REDIRECTS {
                return attempt.error("too many redirects");
            }
            match validate_download_url(attempt.url().as_str(), &hosts_for_redirect, allow_loopback) {
                Ok(_) => attempt.follow(),
                Err(e) => attempt.error(e.message),
            }
        });

        let client = reqwest::Client::builder()
            .user_agent("polysprite")
            .timeout(opts.timeout)
            .redirect(redirect_policy);
        #[cfg(test)]
        let client = client.tls_certs_merge(opts.tls_roots.clone());
        let client = client.build()
            .map_err(|e| KernelError::unavailable(format!("Failed to initialize HTTP client: {e}")))?;

        let mut total_done: u64 = 0;
        let mut last_file = String::new();
        let mut last_host = String::new();
        let owner_seg = clean_owner_segment(&item.owner)?;

        for f in pending {
            if cancel.load(Ordering::Relaxed) {
                return Err(KernelError::cancelled("Download stopped."));
            }
            let target = dest_dir.join(&f.rel_path);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| KernelError::from_io(&e, Some(parent), None))?;
            }
            let part = target.with_file_name(format!(
                "{}.part",
                target
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model")
            ));

            if let Some(mirror_root) = &opts.mirror_dir {
                let mut cand = mirror_root.join(&owner_seg).join(&item.id).join(&f.rel_path);
                if !cand.is_file() {
                    cand = mirror_root.join(&f.rel_path);
                }
                if !cand.is_file() {
                    return Err(KernelError::unavailable(format!(
                        "Offline model file missing at {}.",
                        cand.display()
                    )));
                }
                let copied = fs::copy(&cand, &part)
                    .map_err(|e| KernelError::from_io(&e, Some(&part), None))?;
                let checked = verify_download(&item, &f, copied, || sha256_file(&part));
                if let Err(e) = checked {
                    let _ = fs::remove_file(&part);
                    return Err(e);
                }
                retry_rename(&part, &target)?;
                total_done = total_done.saturating_add(copied);
                let frac = if total_bytes > 0 {
                    (total_done as f64 / total_bytes as f64).min(1.0)
                } else {
                    1.0
                };
                on_progress(DownloadProgress {
                    file: f.rel_path.clone(),
                    host: String::new(),
                    file_bytes: copied,
                    total_done_bytes: total_done,
                    total_bytes,
                    fraction: frac,
                });
                continue;
            }

            let Some(source) = &f.from else {
                return Err(KernelError::unavailable(format!(
                    "{}: place '{}' in the model folder first. It has no download source.", item.label, f.rel_path
                )));
            };
            let mut failures = Vec::new();
            let mut completed = false;
            for url in opts.sources.urls(source) {
                if cancel.load(Ordering::Relaxed) {
                    return Err(KernelError::cancelled("Download stopped."));
                }
                let result = match validate_download_url(url.as_str(), &opts.sources.allowed_hosts, allow_loopback) {
                    Ok(url) => download_file(&client, url, &item, &f, &part, &cancel, |host, file_bytes| {
                        if last_host != host || last_file != f.rel_path {
                            last_host = host.to_owned();
                            last_file = f.rel_path.clone();
                        }
                        let total_done_bytes = total_done + file_bytes;
                        on_progress(DownloadProgress {
                            file: f.rel_path.clone(),
                            host: host.to_owned(),
                            file_bytes,
                            total_done_bytes,
                            total_bytes,
                            fraction: (total_done_bytes as f64 / total_bytes as f64).min(0.99),
                        });
                    }).await,
                    Err(e) => Err(e),
                };
                match result {
                    Ok(file_bytes) => {
                        if let Err(e) = retry_rename(&part, &target) {
                            let _ = fs::remove_file(&part);
                            return Err(e);
                        }
                        total_done += file_bytes;
                        completed = true;
                        break;
                    }
                    Err(e) => {
                        if e.code == ErrorCode::Cancelled { return Err(e); }
                        failures.push((url.host_str().unwrap_or_default().to_owned(), e));
                    }
                }
            }
            if !completed {
                return Err(match failures.len() {
                    0 => KernelError::unavailable(format!("{}: no download sources for '{}'.", item.label, f.rel_path)),
                    1 => failures.pop().unwrap().1,
                    _ => {
                        let reasons = failures.into_iter().map(|(host, e)| format!("{host}: {}", e.message)).collect::<Vec<_>>();
                        KernelError::unavailable(format!("Download failed for {} ({}). {}", item.label, f.rel_path, reasons.join(" ")))
                            .with_retryable(true)
                    }
                });
            }
        }

        on_progress(DownloadProgress {
            file: last_file,
            host: last_host,
            file_bytes: 0,
            total_done_bytes: total_done,
            total_bytes: total_bytes.max(total_done),
            fraction: 1.0,
        });
        Ok(dest_dir)
    }
}

async fn download_file(
    client: &reqwest::Client,
    url: Url,
    item: &ModelItem,
    file: &ModelFile,
    part: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(&str, u64),
) -> KernelResult<u64> {
    let res = client.get(url).send().await.map_err(|e| {
        if e.is_redirect() {
            let why = std::error::Error::source(&e).map(|s| s.to_string()).unwrap_or_default();
            return KernelError::forbidden(format!(
                "{} ({}) redirected somewhere it can't download from ({why}), so nothing was kept.",
                item.label, file.rel_path
            ));
        }
        KernelError::unavailable(format!(
            "Couldn't download {} ({e}). Check your internet connection and try again.", item.label
        )).with_retryable(true)
    })?;
    if !res.status().is_success() {
        return Err(KernelError::unavailable(format!(
            "Download failed for {} ({}): HTTP {}.", item.label, file.rel_path, res.status().as_u16()
        )).with_retryable(true));
    }

    let installed = async {
        let mut out = File::create(part).map_err(|e| KernelError::from_io(&e, Some(part), None))?;
        let mut hasher = Sha256::new();
        let mut file_bytes = 0;
        let host = res.url().host_str().unwrap_or_default().to_owned();
        let max_bytes = file.size_bytes.unwrap_or(0);
        progress(&host, 0);
        let mut stream = res.bytes_stream();
        while let Some(chunk) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                return Err(KernelError::cancelled("Download stopped."));
            }
            let chunk = chunk.map_err(|e| KernelError::unavailable(format!(
                "Interrupted while downloading {} ({}): {e}.", item.label, file.rel_path
            )).with_retryable(true))?;
            file_bytes += chunk.len() as u64;
            if file_bytes > max_bytes {
                return Err(KernelError::unavailable(format!(
                    "{} ({}) exceeded its pinned size.", item.label, file.rel_path
                )));
            }
            out.write_all(&chunk).map_err(|e| KernelError::from_io(&e, Some(part), None))?;
            hasher.update(&chunk);
            progress(&host, file_bytes);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(KernelError::cancelled("Download stopped."));
        }
        verify_download(item, file, file_bytes, || Ok(hex_lower(&hasher.finalize())))?;
        out.sync_all().map_err(|e| KernelError::from_io(&e, Some(part), None))?;
        Ok(file_bytes)
    }.await;
    if installed.is_err() {
        let _ = fs::remove_file(part);
    }
    installed
}

fn verify_download(
    item: &ModelItem,
    file: &ModelFile,
    size: u64,
    digest: impl FnOnce() -> KernelResult<String>,
) -> KernelResult<()> {
    if file.size_bytes != Some(size) {
        return Err(KernelError::unavailable(format!(
            "{} ({}) didn't match its pinned size, so nothing was kept.", item.label, file.rel_path
        )));
    }
    if digest()? != file.sha256 {
        return Err(KernelError::unavailable(format!(
            "{} ({}) didn't match its pinned sha256, so nothing was kept.", item.label, file.rel_path
        )));
    }
    Ok(())
}

/// The lock one model's downloads share, keyed by its folder.
fn download_lock(dest_dir: &Path) -> Arc<tokio::sync::Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>> = OnceLock::new();
    let mut locks = LOCKS
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    Arc::clone(locks.entry(dest_dir.to_path_buf()).or_default())
}

/// Who may start a model download, with the wording shown to the user. `title` is the plugin's; `enabled` whether it
/// is on (dev plugins count as on); `by_agent` whether an agent asked; `installed` whether the model is
/// already in place (then nothing downloads and an agent may go on). The HTTP route calls this before
/// starting the job.
pub fn check_download_allowed(
    title: &str,
    model_label: &str,
    enabled: bool,
    by_agent: bool,
    installed: bool,
) -> KernelResult<()> {
    if !enabled {
        return Err(KernelError::forbidden(format!(
            "Turn on {title} first before downloading its models."
        )));
    }
    if by_agent && !installed {
        return Err(KernelError::forbidden(format!(
            "Only the user can download models for {title}. Ask them to download {model_label} in Plugins."
        )));
    }
    Ok(())
}

/// Decimal megabytes, or kilobytes under 0.1 MB.
pub fn size_words(size_bytes: Option<u64>) -> String {
    match size_bytes {
        None => "size unknown".into(),
        Some(bytes) if bytes >= 100_000 => format!("{:.1} MB", bytes as f64 / 1_000_000.0),
        Some(bytes) => format!("{} KB", (bytes / 1_000).max(1)),
    }
}

pub fn confirm_download(name: &str, title: &str, id: &str, label: &str, size_bytes: Option<u64>) -> KernelError {
    let size_words = size_words(size_bytes);
    KernelError::needs_confirm(format!("{title} needs {label} downloaded first ({size_words}). Download it in Plugins."))
        .with_extra("prompt", serde_json::json!({
            "question": format!("Download {label} for {title}? It's {size_words}."), "size_words": size_words
        }))
        .with_tool_fix("plugins_download_model", serde_json::json!({"name": name, "model_id": id, "confirm": true}), true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn only_pinned_allowlisted_urls_skip_the_dns_check() {
        let url = "https://localhost/model.onnx";
        assert!(validate_download_url(url, &["localhost".into()], false).is_ok());
        assert_eq!(validate_download_url(url, &[], false).unwrap_err().code, ErrorCode::Forbidden);
        assert_eq!(validate_public_download_url(url).unwrap_err().code, ErrorCode::Forbidden);
    }

    #[tokio::test]
    async fn https_fallback_checks_size_and_digest_and_reports_the_serving_host() {
        use tokio::io::AsyncBufReadExt;
        use tokio_rustls::rustls::{pki_types::PrivatePkcs8KeyDer, ServerConfig};

        let listener = test_listener().await;
        let port = listener.local_addr().unwrap().port();
        let rcgen::CertifiedKey { cert, signing_key } = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let trust = reqwest::Certificate::from_der(cert.der()).unwrap();
        let tls = ServerConfig::builder().with_no_client_auth()
            .with_single_cert(vec![cert.der().clone()], PrivatePkcs8KeyDer::from(signing_key.serialize_der()).into())
            .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let requests = Arc::clone(&seen);
        let server = tokio::spawn(async move {
            let accept = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
            while let Ok((stream, _)) = listener.accept().await {
                let Ok(mut stream) = accept.accept(stream).await else { continue };
                let mut request = tokio::io::BufReader::new(&mut stream);
                let mut line = String::new();
                request.read_line(&mut line).await.unwrap();
                let path = line.split_whitespace().nth(1).unwrap().to_owned();
                loop {
                    line.clear();
                    if request.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" { break; }
                }
                requests.lock().unwrap().push(path.clone());
                let (status, data) = match path.as_str() {
                    "/missing/model.txt" => ("404 Not Found", ""),
                    "/short/model.txt" => ("200 OK", "sho"),
                    "/corrupt/model.txt" => ("200 OK", "evil"),
                    _ => ("200 OK", "good"),
                };
                let response = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}", data.len());
                stream.write_all(response.as_bytes()).await.unwrap();
                stream.shutdown().await.unwrap();
            }
        });

        let root = temp_models_dir("tls_fallback");
        let mut reg = ModelRegistry::new(root.clone());
        let mut item = test_item("fallback", &format!("https://localhost:{port}/missing/model.txt"), Some(4), sha256_bytes(b"good"));
        let source = item.files[0].from.as_mut().unwrap();
        for path in ["short", "corrupt", "backup", "unused"] {
            source.bases.push(format!("https://localhost:{port}/{path}"));
        }
        reg.register(item).unwrap();
        let mut opts = DownloadOptions { tls_roots: vec![trust], ..Default::default() };
        opts.sources.allowed_hosts.push("localhost".into());
        let mut updates = Vec::new();
        let dir = reg.download("core", "fallback", &opts, Arc::new(AtomicBool::new(false)), |p| updates.push(p)).await.unwrap();
        assert_eq!(*seen.lock().unwrap(), ["/missing/model.txt", "/short/model.txt", "/corrupt/model.txt", "/backup/model.txt"]);
        assert_eq!(fs::read(dir.join("vocab.txt")).unwrap(), b"good");
        assert!(!dir.join("vocab.txt.part").exists());
        assert!(updates.iter().any(|p| p.host == "localhost" && p.file_bytes == 4));
        assert_eq!(updates.last().unwrap().total_done_bytes, 4);
        server.abort();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn hand_installed_pins_and_declared_alternates_recheck_after_mtime_changes() {
        let root = temp_models_dir("installed_digest");
        let mut reg = ModelRegistry::new(root.clone());
        let mut primary = pinned("main.onnx", 4, &sha256_bytes(b"main"));
        primary.pin_sha256 = true;
        primary.alt.push("small.onnx".into());
        let mut alternate = pinned("small.onnx", 4, &sha256_bytes(b"good"));
        alternate.optional = true;
        alternate.pin_sha256 = true;
        reg.register(shared_dir_item("fixture", vec![primary, alternate])).unwrap();
        let owner = "plugin:painter";
        let dir = reg.model_dir(owner, "fixture").unwrap();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("main.onnx"), b"bad!").unwrap();
        let alt = dir.join("small.onnx");
        fs::write(&alt, b"too long").unwrap();
        let status = reg.status(owner, "fixture").unwrap();
        assert!(!status.installed && status.files.iter().all(|f| f.damaged));
        fs::write(&alt, b"bad!").unwrap();
        assert!(!reg.is_installed(owner, "fixture").unwrap());
        let stamp = alt.metadata().unwrap().modified().unwrap();
        fs::write(&alt, b"good").unwrap();
        File::options().write(true).open(&alt).unwrap().set_modified(stamp).unwrap();
        assert!(!reg.is_installed(owner, "fixture").unwrap());
        File::options().write(true).open(&alt).unwrap().set_modified(stamp + Duration::from_secs(2)).unwrap();
        let status = reg.status(owner, "fixture").unwrap();
        assert!(status.installed);
        assert_eq!(status.files[0].found, "small.onnx");
        fs::remove_dir_all(root).unwrap();
    }

    fn temp_models_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ps_models_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn url_and_host_allowlist_block_unsafe_targets() {
        let bundled: serde_json::Value = serde_json::from_str(include_str!("../../../../app/model_sources.json")).unwrap();
        let hosts: Vec<String> = serde_json::from_value(bundled["allowed_hosts"].clone()).unwrap();
        assert!(validate_download_url(
            "https://huggingface.co/org/repo/resolve/main/model.gguf",
            &hosts,
            false
        )
        .is_ok());
        assert!(validate_download_url(
            "https://cdn-lfs.hf.co/obj/abc",
            &hosts,
            false
        )
        .is_ok());

        for bad in [
            "http://huggingface.co/a/b",
            "https://user:pass@huggingface.co/a/b",
            "https://evil.example.com/model.gguf",
            "https://127.0.0.1/model.gguf",
            "file:///etc/passwd",
        ] {
            assert_eq!(
                validate_download_url(bad, &hosts, false).unwrap_err().code,
                ErrorCode::Forbidden,
                "url={bad}"
            );
        }

        assert!(is_blocked_ip("127.0.0.1".parse().unwrap()));
        assert!(is_blocked_ip("10.0.0.1".parse().unwrap()));
        assert!(is_blocked_ip("192.168.1.1".parse().unwrap()));
        assert!(is_blocked_ip("169.254.1.1".parse().unwrap()));
        assert!(!is_blocked_ip("198.18.0.1".parse().unwrap())); // TUN fake-IP range allowed
        assert!(!is_blocked_ip("1.1.1.1".parse().unwrap()));
    }

    #[test]
    fn side_file_ownership_and_type_checks() {
        let root = temp_models_dir("side");
        let mut reg = ModelRegistry::new(root.clone());
        let weights_sha = sha256_bytes(b"weights");
        let cfg_sha = sha256_bytes(b"{\"layers\":4}");
        let vocab_sha = sha256_bytes(b"hello\nworld\n");
        reg.register(ModelItem {
            id: "tiny_lm".into(),
            owner: "plugin:writer".into(),
            label: "Tiny LM".into(),
            license: "Apache-2.0".into(),


            files: vec![
                ModelFile {
                    rel_path: "model.onnx".into(),
                    from: Some(test_source("https://huggingface.co/org/tiny/resolve/1234567/model.onnx")),
                    size_mb: 0.1,
                    size_bytes: Some(7),
                    sha256: weights_sha,
                    readable_side_file: false,
                    ..Default::default()
                },
                ModelFile {
                    rel_path: "config.json".into(),
                    from: Some(test_source("https://huggingface.co/org/tiny/resolve/1234567/config.json")),
                    size_mb: 0.01,
                    size_bytes: Some(12),
                    sha256: cfg_sha,
                    readable_side_file: true,
                    ..Default::default()
                },
                ModelFile {
                    rel_path: "tokens.vocab".into(),
                    from: Some(test_source("https://huggingface.co/org/tiny/resolve/1234567/tokens.vocab")),
                    size_mb: 0.01,
                    size_bytes: Some(12),
                    sha256: vocab_sha,
                    readable_side_file: true,
                    ..Default::default()
                },
            ],
            ..Default::default()
        })
        .unwrap();

        let dir = reg.model_dir("plugin:writer", "tiny_lm").unwrap();
        fs::create_dir_all(&dir).unwrap();
        let missing = reg.read_side_file_text("plugin:writer", "tiny_lm", "config.json").unwrap_err();
        assert_eq!(missing.code, ErrorCode::Unavailable);
        assert_eq!(missing.message, "Tiny LM isn't downloaded yet: call me.ensureModel('tiny_lm') first.");
        let unknown = reg.read_side_file_text("plugin:writer", "tiny_lm", "other.json").unwrap_err();
        assert_eq!(unknown.code, ErrorCode::NotFound);
        assert_eq!(unknown.message, "The model 'tiny_lm' has no file 'other.json'.");
        fs::write(dir.join("model.onnx"), b"weights").unwrap();
        fs::write(dir.join("config.json"), b"{\"layers\":4}").unwrap();
        fs::write(dir.join("tokens.vocab"), b"hello\nworld\n").unwrap();

        assert!(reg.is_installed("plugin:writer", "tiny_lm").unwrap());
        assert_eq!(
            reg.read_side_file_text("plugin:writer", "tiny_lm", "config.json")
                .unwrap(),
            "{\"layers\":4}"
        );
        assert_eq!(
            reg.read_side_file_text("plugin:writer", "tiny_lm", "tokens.vocab")
                .unwrap(),
            "hello\nworld\n"
        );
        fs::write(dir.join("config.json"), [0xff; 12]).unwrap();
        let invalid = reg.read_side_file_text("plugin:writer", "tiny_lm", "config.json").unwrap_err();
        assert_eq!(invalid.code, ErrorCode::BadRequest);
        assert_eq!(invalid.message, "'config.json' isn't UTF-8 text.");
        // Non-readable weight file is forbidden to read as side file.
        assert_eq!(
            reg.read_side_file("plugin:writer", "tiny_lm", "model.onnx")
                .unwrap_err()
                .code,
            ErrorCode::Forbidden
        );
        // Another owner cannot read this plugin's side file.
        assert_eq!(
            reg.read_side_file("plugin:other", "tiny_lm", "config.json")
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        let _ = fs::remove_dir_all(&root);
    }

    async fn test_listener() -> TcpListener {
        loop {
            use std::hash::{BuildHasher, RandomState};
            let port = 49152 + (RandomState::new().hash_one(0) % 16384) as u16;
            if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)).await {
                return listener;
            }
        }
    }

    async fn spawn_mock_http(body: Vec<u8>, chunked_delay_ms: u64) -> String {
        let listener = test_listener().await;
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let data = body.clone();
                tokio::spawn(async move {
                    let mut req_buf = [0u8; 1024];
                    let _ = sock.read(&mut req_buf).await;
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = sock.write_all(header.as_bytes()).await;
                    if chunked_delay_ms > 0 {
                        for chunk in data.chunks(1024) {
                            if sock.write_all(chunk).await.is_err() {
                                break;
                            }
                            let _ = sock.flush().await;
                            tokio::time::sleep(Duration::from_millis(chunked_delay_ms)).await;
                        }
                    } else {
                        let _ = sock.write_all(&data).await;
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });
        format!("http://{addr}/model.txt")
    }

    #[tokio::test]
    async fn streaming_download_verifies_sha256_reports_progress_and_cancels() {
        let root = temp_models_dir("stream");
        let payload = vec![b'A'; 8192];
        let good_sha = sha256_bytes(&payload);
        let url = spawn_mock_http(payload.clone(), 5).await;

        let mut reg = ModelRegistry::new(root.clone());
        reg.register_unchecked_url(ModelItem {
            id: "test_model".into(),
            owner: "core".into(),
            label: "Test Model".into(),
            license: "MIT".into(),


            files: vec![ModelFile {
                rel_path: "vocab.txt".into(),
                from: Some(test_source(&url)),
                size_mb: 0.01,
                size_bytes: Some(payload.len() as u64),
                sha256: good_sha,
                readable_side_file: true,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();

        let opts = DownloadOptions {
            allow_insecure_loopback: true,
            ..Default::default()
        };

        // 1) Successful download with progress callbacks.
        let cancel = Arc::new(AtomicBool::new(false));
        let mut updates = Vec::new();
        let dir = reg
            .download("core", "test_model", &opts, cancel, |p| {
                updates.push(p.fraction);
            })
            .await
            .unwrap();
        assert_eq!(fs::read(dir.join("vocab.txt")).unwrap(), payload);
        assert!(updates.last().copied().unwrap_or(0.0) == 1.0);
        assert!(reg.is_installed("core", "test_model").unwrap());

        // 2) Bad sha256 removes .part and leaves no target file.
        reg.register_unchecked_url(ModelItem {
            id: "bad_hash".into(),
            owner: "core".into(),
            label: "Bad Hash".into(),
            license: "MIT".into(),


            files: vec![ModelFile {
                rel_path: "vocab.txt".into(),
                from: Some(test_source(&url)),
                size_mb: 0.01,
                size_bytes: Some(payload.len() as u64),
                sha256: "0".repeat(64),
                readable_side_file: true,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let err = reg
            .download("core", "bad_hash", &opts, Arc::new(AtomicBool::new(false)), |_| {})
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Unavailable);
        let bad_dir = reg.model_dir("core", "bad_hash").unwrap();
        assert!(!bad_dir.join("vocab.txt").exists());
        assert!(!bad_dir.join("vocab.txt.part").exists());

        // 3) Cancellation stops mid-stream and deletes .part.
        reg.register_unchecked_url(ModelItem {
            id: "cancel_me".into(),
            owner: "core".into(),
            label: "Cancel Me".into(),
            license: "MIT".into(),


            files: vec![ModelFile {
                rel_path: "vocab.txt".into(),
                from: Some(test_source(&url)),
                size_mb: 0.01,
                size_bytes: Some(payload.len() as u64),
                sha256: sha256_bytes(&payload),
                readable_side_file: true,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel_flag);
        let err = reg
            .download("core", "cancel_me", &opts, cancel_flag, move |p| {
                if p.file_bytes > 0 {
                    cancel_trigger.store(true, Ordering::Relaxed);
                }
            })
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Cancelled);
        let cancel_dir = reg.model_dir("core", "cancel_me").unwrap();
        assert!(!cancel_dir.join("vocab.txt").exists());
        assert!(!cancel_dir.join("vocab.txt.part").exists());

        // 4) Offline mirror install verifies SHA-256 cleanly.
        let mirror = root.join("mirror");
        fs::create_dir_all(mirror.join("core/mirror_model")).unwrap();
        fs::write(mirror.join("core/mirror_model/cfg.json"), b"{\"ok\":true}").unwrap();
        reg.register_unchecked_url(ModelItem {
            id: "mirror_model".into(),
            owner: "core".into(),
            label: "Mirror Model".into(),
            license: "MIT".into(),


            files: vec![ModelFile {
                rel_path: "cfg.json".into(),
                local_only: true,
                size_mb: 0.01,
                size_bytes: Some(11),
                sha256: sha256_bytes(b"{\"ok\":true}"),
                readable_side_file: true,
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        let mirror_opts = DownloadOptions {
            mirror_dir: Some(mirror),
            ..Default::default()
        };
        reg.download(
            "core",
            "mirror_model",
            &mirror_opts,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(
            reg.read_side_file_text("core", "mirror_model", "cfg.json")
                .unwrap(),
            "{\"ok\":true}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    fn test_source(url: &str) -> FileSource {
        let (base, path) = url.rsplit_once('/').unwrap();
        FileSource { name: "fixture".into(), path: path.into(), bases: vec![base.into()] }
    }

    fn test_item(id: &str, url: &str, size_bytes: Option<u64>, sha256: String) -> ModelItem {
        ModelItem {
            id: id.into(),
            owner: "core".into(),
            label: "Test Model".into(),
            license: "MIT".into(),


            files: vec![ModelFile {
                rel_path: "vocab.txt".into(),
                from: Some(test_source(url)),
                size_mb: 0.0,
                size_bytes,
                sha256,
                readable_side_file: true,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn registration_needs_a_pinned_hash_and_size_and_refuses_pickles() {
        let root = temp_models_dir("pins");
        let mut reg = ModelRegistry::new(root.clone());
        let url = "https://huggingface.co/a/b/resolve/0123456/vocab.txt";
        let err = reg.register(test_item("no_sha", url, Some(5), String::new())).unwrap_err();
        assert!(err.message.contains("sha256"), "{}", err.message);
        let err = reg.register(test_item("no_size", url, None, "a".repeat(64))).unwrap_err();
        assert!(err.message.contains("size_bytes"), "{}", err.message);
        let err = reg.register(test_item("zero_size", url, Some(0), "a".repeat(64))).unwrap_err();
        assert!(err.message.contains("size_bytes"), "{}", err.message);
        reg.register(test_item("pinned", url, Some(5), "a".repeat(64))).unwrap();
        for pickle in ["w.bin", "w.ckpt", "w.pt", "w.pth", "w.pkl", "w.pickle", "w.safetensors.bin"] {
            assert!(clean_model_rel_path(pickle).is_err(), "{pickle}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn only_the_user_downloads_into_turned_on_plugins() {
        let off = check_download_allowed("Example", "Example model", false, false, false).unwrap_err();
        assert_eq!(off.code, ErrorCode::Forbidden);
        assert_eq!(off.message, "Turn on Example first before downloading its models.");
        let agent = check_download_allowed("Example", "Example model", true, true, false).unwrap_err();
        assert_eq!(
            agent.message,
            "Only the user can download models for Example. Ask them to download Example model in Plugins."
        );
        check_download_allowed("Example", "Example model", true, true, true).unwrap();
        check_download_allowed("Example", "Example model", true, false, false).unwrap();
    }

    async fn spawn_mock_redirect(location: &'static str) -> String {
        let listener = test_listener().await;
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut req_buf = [0u8; 1024];
                    let _ = sock.read(&mut req_buf).await;
                    let header = format!(
                        "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = sock.write_all(header.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        format!("http://{addr}/model.txt")
    }

    #[tokio::test]
    async fn redirects_to_plain_http_or_other_hosts_are_refused() {
        let root = temp_models_dir("redirect");
        let mut reg = ModelRegistry::new(root.clone());
        let opts = DownloadOptions { allow_insecure_loopback: true, ..Default::default() };
        for (id, to) in [("downgrade", "http://evil.example/x.txt"), ("elsewhere", "https://evil.example/x.txt")] {
            let url = spawn_mock_redirect(to).await;
            reg.register_unchecked_url(test_item(id, &url, Some(4), sha256_bytes(b"data"))).unwrap();
            let err = reg
                .download("core", id, &opts, Arc::new(AtomicBool::new(false)), |_| {})
                .await
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::Forbidden, "{id}: {}", err.message);
            assert!(err.message.contains("redirected"), "{}", err.message);
            let dir = reg.model_dir("core", id).unwrap();
            assert!(!dir.join("vocab.txt").exists());
            assert!(!dir.join("vocab.txt.part").exists());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_stream_past_its_pinned_size_stops_and_leaves_no_part_file() {
        let root = temp_models_dir("oversize");
        let mut reg = ModelRegistry::new(root.clone());
        let payload = vec![b'x'; 64 * 1024];
        let url = spawn_mock_http(payload.clone(), 0).await;
        reg.register_unchecked_url(test_item("too_big", &url, Some(1000), sha256_bytes(&payload[..1000])))
            .unwrap();
        let opts = DownloadOptions { allow_insecure_loopback: true, ..Default::default() };
        let err = reg
            .download("core", "too_big", &opts, Arc::new(AtomicBool::new(false)), |_| {})
            .await
            .unwrap_err();
        assert!(err.message.contains("exceeded its pinned size"), "{}", err.message);
        let dir = reg.model_dir("core", "too_big").unwrap();
        assert!(!dir.join("vocab.txt").exists());
        assert!(!dir.join("vocab.txt.part").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_downloads_of_one_model_share_its_files() {
        let root = temp_models_dir("concurrent");
        let mut reg = ModelRegistry::new(root.clone());
        let payload: Vec<u8> = (0..48 * 1024u32).map(|i| (i % 251) as u8).collect();
        let url = spawn_mock_http(payload.clone(), 2).await;
        reg.register_unchecked_url(test_item("shared", &url, Some(payload.len() as u64), sha256_bytes(&payload)))
            .unwrap();
        let opts = DownloadOptions { allow_insecure_loopback: true, ..Default::default() };
        let (a, b) = tokio::join!(
            reg.download("core", "shared", &opts, Arc::new(AtomicBool::new(false)), |_| {}),
            reg.download("core", "shared", &opts, Arc::new(AtomicBool::new(false)), |_| {}),
        );
        let dir = a.unwrap();
        b.unwrap();
        assert_eq!(fs::read(dir.join("vocab.txt")).unwrap(), payload);
        assert!(!dir.join("vocab.txt.part").exists());
        let _ = fs::remove_dir_all(&root);
    }

    fn shared_dir_item(id: &str, files: Vec<ModelFile>) -> ModelItem {
        ModelItem {
            id: id.into(),
            owner: "plugin:painter".into(),
            dir: "anima".into(),
            label: id.into(),
            license: "MIT".into(),


            files,
            ..Default::default()
        }
    }

    fn pinned(rel: &str, size: u64, sha: &str) -> ModelFile {
        ModelFile {
            rel_path: rel.into(), size_bytes: Some(size), sha256: sha.into(),
            from: Some(test_source(&format!("https://huggingface.co/a/b/resolve/0123456789abcdef/{rel}"))),
            ..Default::default()
        }
    }

    #[test]
    fn a_model_with_a_dir_lives_in_that_folder_and_alt_names_count() {
        let root = temp_models_dir("dir");
        let mut reg = ModelRegistry::new(root.clone());
        let sha = "a".repeat(64);
        let mut unet = pinned("anima-turbo-v1.1.safetensors", 4, &sha);
        unet.from.as_mut().unwrap().path = "split_files/diffusion_models/anima-turbo-v1.1.safetensors".into();
        unet.alt = vec!["anima-turbo-v1.1-q8_0.gguf".into()];
        let mut lora = pinned("loras/gamecg.safetensors", 3, &"b".repeat(64));
        lora.optional = true;
        reg.register(shared_dir_item("anima_unet", vec![unet, lora])).unwrap();
        assert_eq!(reg.model_dir("plugin:painter", "anima_unet").unwrap(), root.join("anima"));
        let item = reg.get("plugin:painter", "anima_unet").unwrap().clone();
        assert!(ModelSources::default().urls(item.files[0].from.as_ref().unwrap())[0].as_str().ends_with("/split_files/diffusion_models/anima-turbo-v1.1.safetensors"));

        assert!(!reg.is_installed("plugin:painter", "anima_unet").unwrap());
        fs::create_dir_all(root.join("anima")).unwrap();
        // the wrong size is a broken download, not an install
        fs::write(root.join("anima/anima-turbo-v1.1.safetensors"), b"xx").unwrap();
        let st = reg.status("plugin:painter", "anima_unet").unwrap();
        assert!(!st.installed && st.files[0].damaged && !st.files[0].present);
        // a quantized copy under its alt name counts; the optional LoRA doesn't matter
        fs::write(root.join("anima/anima-turbo-v1.1-q8_0.gguf"), b"q").unwrap();
        let st = reg.status("plugin:painter", "anima_unet").unwrap();
        assert!(st.installed);
        assert_eq!(st.files[0].found, "anima-turbo-v1.1-q8_0.gguf");
        assert!(st.files[1].optional && !st.files[1].present);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn model_dirs_stay_in_the_models_folder_and_shared_files_agree() {
        let root = temp_models_dir("dirs");
        let mut reg = ModelRegistry::new(root.clone());
        for bad in ["../x", "plugins/other", "a/../b", "C:/x", ".hidden", "a//b"] {
            let mut item = shared_dir_item("m", vec![pinned("w.safetensors", 1, &"a".repeat(64))]);
            item.dir = bad.into();
            assert!(reg.register(item).is_err(), "{bad} must be refused");
        }
        reg.register(shared_dir_item("one", vec![pinned("w.safetensors", 1, &"a".repeat(64))])).unwrap();
        let mut other = shared_dir_item("two", vec![pinned("w.safetensors", 1, &"c".repeat(64))]);
        other.owner = "plugin:other".into();
        assert!(reg.register(other).is_err(), "the same file with another sha256 is refused");
        let mut same = shared_dir_item("three", vec![pinned("w.safetensors", 1, &"a".repeat(64))]);
        same.owner = "plugin:other".into();
        reg.register(same).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn model_has_and_list_refuse_escapes_and_list_weights_only() {
        let root = temp_models_dir("list");
        let mut reg = ModelRegistry::new(root.clone());
        reg.register(shared_dir_item("anima", vec![pinned("anima-turbo-v1.1.safetensors", 1, &"a".repeat(64))])).unwrap();
        let o = "plugin:painter";
        for bad in ["../secret.safetensors", "C:/x.gguf", "/abs.gguf", "\\\\server\\x.gguf", "loras/../../x.gguf", "a:b"] {
            assert!(reg.has_file(o, "anima", bad).is_err(), "{bad} must be refused");
            assert!(reg.list_files(o, "anima", bad).is_err(), "{bad} must be refused");
        }
        assert!(reg.has_file("plugin:nobody", "anima", "x.gguf").is_err());
        assert_eq!(reg.list_files(o, "anima", "loras").unwrap(), Vec::<(String, u64)>::new());
        let a = root.join("anima");
        fs::create_dir_all(a.join("loras/sub")).unwrap();
        fs::write(a.join("loras/b.safetensors"), b"bb").unwrap();
        fs::write(a.join("loras/sub/a.gguf"), b"a").unwrap();
        fs::write(a.join("loras/notes.txt"), b"n").unwrap();
        fs::write(a.join("loras/empty.safetensors"), b"").unwrap();
        fs::write(a.join("top.gguf"), b"t").unwrap();
        assert!(reg.has_file(o, "anima", "loras/b.safetensors").unwrap());
        assert!(!reg.has_file(o, "anima", "loras/empty.safetensors").unwrap());
        assert!(!reg.has_file(o, "anima", "loras/missing.safetensors").unwrap());
        assert!(!reg.has_file(o, "anima", "").unwrap());
        assert_eq!(
            reg.list_files(o, "anima", "loras").unwrap(),
            vec![
                ("loras/b.safetensors".to_string(), 2),
                ("loras/empty.safetensors".to_string(), 0),
                ("loras/sub/a.gguf".to_string(), 1),
            ]
        );
        assert_eq!(reg.list_files(o, "anima", "").unwrap().len(), 4);
        let _ = fs::remove_dir_all(&root);
    }

}
