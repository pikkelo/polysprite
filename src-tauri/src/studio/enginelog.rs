//! Persistent, privacy-safe engine logger (`logs/engine.log`, rotated 5 MB × 3 files),
//! HTTP request timing middleware, and panic crash log (`logs/crash.log`).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{MatchedPath, Query, Request};
use axum::http::header;
use axum::middleware::Next;
use axum::response::Response;
use serde::Serialize;
use serde_json::Value;

use super::settings::{fwd_path, retry_rename, SettingsStore};

pub const LOG_NAME: &str = "engine.log";
pub const MAX_BYTES: u64 = 5 * 1024 * 1024;
pub const BACKUPS: usize = 2; // engine.log + engine.log.1 + engine.log.2 = 3 files
pub const MAX_LINE: usize = 8000;
const HTTP_SUMMARY_SECS: u64 = 300;
const USER_RING_CAP: usize = 600;

const GENERIC_ACCOUNTS: &[&str] = &[
    "user",
    "users",
    "admin",
    "administrator",
    "root",
    "default",
    "public",
    "guest",
    "workgroup",
    "localhost",
    "system",
    "owner",
    "pc",
    "desktop",
    "home",
];

const STOP_WORDS: &[&str] = &[
    "none", "auto", "default", "true", "false", "null", "raw", "concept", "custom", "front",
    "back", "left", "right", "side", "character", "project", "projects", "outfit", "default outfit",
    "default variant", "variant", "untitled", "model", "image", "texture", "mesh", "test", "new",
    "copy", "final", "solo", "1girl", "1boy", "1other", "male", "female", "girl", "boy", "other",
    "error", "warning", "info", "debug", "anima", "studio", "engine", "palette", "recipe", "stage",
    "item", "prop", "weapon", "vehicle", "pickup", "furniture", "smile", "neutral", "happy", "sad",
    "angry", "blink", "idle", "walk", "run", "tpose", "t-pose",
];

const EXCLUDE_KEY_PARTS: &[&str] = &[
    "unet", "lora", "vae", "model", "adapter", "controlnet", "sampler", "scheduler", "path",
    "file", "dir", "url", "mode", "kind", "source", "seed", "b64", "_id", "correction", "status",
];

#[derive(Clone, Debug, Serialize)]
pub struct EngineLogStatus {
    pub enabled: bool,
    pub file: String,
    pub max_bytes: u64,
    pub files: usize,
    pub console_redacted: bool,
}

struct FileSink {
    dir: PathBuf,
    path: PathBuf,
    max_bytes: u64,
    backups: usize,
    file: Option<File>,
    size: u64,
    enabled: bool,
    no_rotate_until: Option<Instant>,
}

impl FileSink {
    fn new(log_dir: PathBuf, enabled: bool) -> Self {
        let path = log_dir.join(LOG_NAME);
        Self {
            dir: log_dir,
            path,
            max_bytes: MAX_BYTES,
            backups: BACKUPS,
            file: None,
            size: 0,
            enabled,
            no_rotate_until: None,
        }
    }

    fn open_if_needed(&mut self) {
        if self.file.is_some() {
            return;
        }
        let _ = fs::create_dir_all(&self.dir);
        if let Ok(f) = OpenOptions::new().create(true).append(true).open(&self.path) {
            self.size = fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
            self.file = Some(f);
        }
    }

    fn rotate(&mut self) {
        if let Some(until) = self.no_rotate_until {
            if Instant::now() < until {
                return;
            }
        }
        self.file = None;
        let mut failed = false;
        for i in (1..=self.backups).rev() {
            let src = if i == 1 {
                self.path.clone()
            } else {
                self.dir.join(format!("{}.{}", LOG_NAME, i - 1))
            };
            let dst = self.dir.join(format!("{}.{}", LOG_NAME, i));
            if src.exists() {
                if retry_rename(&src, &dst)
                    .or_else(|_| {
                        let _ = fs::remove_file(&dst);
                        retry_rename(&src, &dst)
                    })
                    .is_err()
                {
                    failed = true;
                }
            }
        }
        if failed {
            self.no_rotate_until = Some(Instant::now() + std::time::Duration::from_secs(60));
        }
        self.open_if_needed();
    }

    fn write_line(&mut self, line: &str) {
        if !self.enabled {
            return;
        }
        self.open_if_needed();
        if self.size + (line.len() as u64) > self.max_bytes && self.size > 0 {
            self.rotate();
        }
        if let Some(ref mut f) = self.file {
            if f.write_all(line.as_bytes()).is_ok() {
                let _ = f.flush();
                self.size += line.len() as u64;
            }
        }
    }

    fn close(&mut self) {
        self.file = None;
    }
}

struct RedactorState {
    static_roots: Vec<(String, String)>, // (prefix, tag), sorted longest-first
    ident_names: Vec<(String, &'static str)>,
    /// (lowercase needle, tag, insertion seq), kept sorted by descending needle length.
    user_entries: Vec<(String, &'static str, u64)>,
    user_seq: u64,
}

impl RedactorState {
    fn from_paths(
        root_dir: &Path,
        data_dir: &Path,
        projects_dir: &Path,
        logs_dir: &Path,
        settings_path: &Path,
        models_dir: &Path,
    ) -> Self {
        let mut roots: Vec<(String, String)> = Vec::new();
        let mut add_root = |p: &Path, tag: &str| {
            let raw = fwd_path(p).trim_end_matches('/').to_string();
            if raw.len() >= 4 {
                roots.push((raw, tag.to_string()));
            }
        };
        add_root(projects_dir, "<projects>");
        add_root(logs_dir, "<logs>");
        add_root(data_dir, "<data>");
        add_root(settings_path, "<settings>");
        add_root(models_dir, "<models>");
        add_root(root_dir, "<app>");
        if let Ok(t) = std::env::var("POLYSPRITE_ORIG_TEMP")
            .or_else(|_| std::env::var("TEMP"))
            .or_else(|_| std::env::var("TMP"))
        {
            if t.trim().len() >= 4 {
                add_root(Path::new(t.trim()), "%TEMP%");
            }
        }
        for key in ["USERPROFILE", "HOME"] {
            if let Ok(h) = std::env::var(key) {
                if h.trim().len() >= 4 {
                    add_root(Path::new(h.trim()), "%USERPROFILE%");
                }
            }
        }
        roots.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        roots.dedup_by(|a, b| a.0.eq_ignore_ascii_case(&b.0));

        let mut ident_map: HashMap<String, &'static str> = HashMap::new();
        let mut add_ident = |val: &str, tag: &'static str| {
            let t = val.trim();
            let low = t.to_ascii_lowercase();
            if t.len() >= 3 && !GENERIC_ACCOUNTS.contains(&low.as_str()) {
                ident_map.entry(low).or_insert(tag);
            }
        };
        for key in ["USERNAME", "USER", "LOGNAME"] {
            if let Ok(v) = std::env::var(key) {
                add_ident(&v, "<user>");
            }
        }
        if let Ok(h) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            if let Some(leaf) = Path::new(&h).file_name().and_then(|s| s.to_str()) {
                add_ident(leaf, "<user>");
            }
        }
        for key in ["COMPUTERNAME", "HOSTNAME", "USERDOMAIN"] {
            if let Ok(v) = std::env::var(key) {
                add_ident(&v, "<host>");
            }
        }
        let mut ident_names: Vec<(String, &'static str)> = ident_map.into_iter().collect();
        ident_names.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        Self {
            static_roots: roots,
            ident_names,
            user_entries: Vec::with_capacity(USER_RING_CAP + 8),
            user_seq: 0,
        }
    }

    fn add_user_value(&mut self, cat: &str, value: &str) {
        let tag = match cat {
            "secret" => "<secret>",
            "prompt" => "<prompt>",
            "name" => "<name>",
            "project" => "<project>",
            _ => "<text>",
        };
        let s = value.trim();
        if s.len() < 3 || s.len() > 20_000 {
            return;
        }
        let mut pieces: Vec<String> = Vec::new();
        let low = s.to_ascii_lowercase();
        if !STOP_WORDS.contains(&low.as_str()) {
            pieces.push(low);
        }
        if cat == "prompt" || cat == "text" {
            for frag in s.split(|c: char| matches!(c, '\n' | '\r' | ',' | ';' | '.' | '|' | '(' | ')' | '{' | '}' | '[' | ']' | ':')) {
                let f = frag.trim().to_ascii_lowercase();
                if f.len() >= 4
                    && !STOP_WORDS.contains(&f.as_str())
                    && f.chars().any(|c| c.is_alphabetic())
                {
                    pieces.push(f);
                }
            }
        } else if cat != "secret" {
            for tok in s.split(|c: char| c.is_whitespace() || c == '_' || c == '-') {
                let t = tok.trim().to_ascii_lowercase();
                if t.len() >= 4
                    && !STOP_WORDS.contains(&t.as_str())
                    && t.chars().any(|c| c.is_alphabetic())
                {
                    pieces.push(t);
                }
            }
        }
        for p in pieces {
            self.user_seq += 1;
            let seq = self.user_seq;
            if let Some(entry) = self.user_entries.iter_mut().find(|(k, _, _)| k == &p) {
                entry.1 = tag;
                entry.2 = seq;
                continue;
            }
            if self.user_entries.len() >= USER_RING_CAP {
                if let Some((oldest_idx, _)) = self
                    .user_entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (_, _, s))| *s)
                {
                    self.user_entries.remove(oldest_idx);
                }
            }
            let pos = self.user_entries.partition_point(|(k, _, _)| k.len() >= p.len());
            self.user_entries.insert(pos, (p, tag, seq));
        }
    }

    fn redact_line(&self, line: &str) -> String {
        if line.is_empty() {
            return String::new();
        }
        let mut s = redact_data_uris(line);
        s = redact_long_base64(&s);

        // Known directory roots (longest-first, forward & backslash variants)
        for (root, tag) in &self.static_roots {
            if tag == "<projects>" {
                s = redact_project_folder(&s, root);
            }
            let bs = root.replace('/', "\\");
            let dbs = bs.replace('\\', "\\\\");
            for variant in [root.as_str(), bs.as_str(), dbs.as_str()] {
                s = replace_ci(&s, variant, tag, false);
            }
        }
        s = collapse_generic_user_paths(&s);
        s = redact_emails(&s);

        // User strings (maintained sorted longest-first on insert)
        for (needle, tag, _) in &self.user_entries {
            s = replace_ci(&s, needle, tag, true);
        }

        for (ident, tag) in &self.ident_names {
            s = replace_ci(&s, ident, tag, true);
        }
        s
    }
}

struct HttpAgg {
    counts: HashMap<String, usize>,
    t0: Instant,
}

pub struct EngineLogger {
    logs_dir: PathBuf,
    console_raw: bool,
    sink: Mutex<FileSink>,
    redactor: Mutex<RedactorState>,
    http_agg: Mutex<HttpAgg>,
}

static GLOBAL_LOG: OnceLock<Arc<EngineLogger>> = OnceLock::new();

pub fn global() -> Option<Arc<EngineLogger>> {
    GLOBAL_LOG.get().cloned()
}

/// Install the global rotating `logs/engine.log` and `logs/crash.log` panic hook.
/// Idempotent: calling more than once returns the existing logger.
pub fn install(store: &SettingsStore) -> Arc<EngineLogger> {
    if let Some(existing) = GLOBAL_LOG.get() {
        return Arc::clone(existing);
    }

    let logs_dir = store.paths.logs_dir.clone();
    let _ = fs::create_dir_all(&logs_dir);

    let env_off = std::env::var("POLYSPRITE_ENGINE_LOG")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(false);
    let setting_enabled = store
        .get("engine_log")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let enabled = !env_off && setting_enabled;

    let console_raw = std::env::var("POLYSPRITE_LOG_CONSOLE_RAW")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);

    let redactor = RedactorState::from_paths(
        &store.paths.root_dir,
        &store.paths.data_dir,
        &store.paths.projects_dir,
        &logs_dir,
        &store.paths.settings_path,
        &store.models_dir(),
    );

    let logger = Arc::new(EngineLogger {
        logs_dir: logs_dir.clone(),
        console_raw,
        sink: Mutex::new(FileSink::new(logs_dir.clone(), enabled)),
        redactor: Mutex::new(redactor),
        http_agg: Mutex::new(HttpAgg {
            counts: HashMap::new(),
            t0: Instant::now(),
        }),
    });

    // Scrub previous session's crash.log.
    logger.scrub_file(&logs_dir.join("crash.log"), 1024 * 1024);

    // Write session start banner
    logger.file_line("evt", &"=".repeat(72));
    logger.file_line(
        "evt",
        &format!(
            "[ENGINE-LOG] Polysprite Rust engine {} session start, pid {}",
            env!("CARGO_PKG_VERSION"),
            std::process::id()
        ),
    );
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    logger.file_line(
        "evt",
        &format!(
            "[ENGINE-LOG] os: {} ({}); dev mode {}; {} threads",
            std::env::consts::OS,
            std::env::consts::ARCH,
            store.paths.dev_mode(),
            cpus
        ),
    );

    // Install panic hook -> logs/crash.log (redacted)
    let crash_logger = Arc::clone(&logger);
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown".to_string());
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "panic".to_string()
        };
        let bt = std::backtrace::Backtrace::force_capture();
        let raw = format!(
            "\n===== panic {} pid={} at {} =====\n{}\n{}\n",
            timestamp_now(),
            std::process::id(),
            loc,
            msg,
            bt
        );
        let red = crash_logger.redact(&raw);
        if let Ok(mut cf) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(crash_logger.logs_dir.join("crash.log"))
        {
            let _ = cf.write_all(red.as_bytes());
            let _ = cf.flush();
        }
        crash_logger.file_line("err", &format!("[PANIC] {} at {}", msg, loc));
        prev_hook(info);
    }));

    let _ = GLOBAL_LOG.set(Arc::clone(&logger));
    logger
}

impl EngineLogger {
    pub fn status(&self) -> EngineLogStatus {
        let enabled = self.sink.lock().unwrap().enabled;
        EngineLogStatus {
            enabled,
            file: format!("logs/{}", LOG_NAME),
            max_bytes: MAX_BYTES,
            files: BACKUPS + 1,
            console_redacted: !self.console_raw,
        }
    }

    pub fn set_file_enabled(&self, enabled: bool) {
        let mut s = self.sink.lock().unwrap();
        if !enabled {
            if s.enabled {
                let line = format!("{} evt [ENGINE-LOG] file logging turned off\n", timestamp_now());
                s.write_line(&line);
            }
            s.enabled = false;
            s.close();
        } else {
            s.enabled = true;
            let line = format!("{} evt [ENGINE-LOG] file logging turned on\n", timestamp_now());
            s.write_line(&line);
        }
    }

    pub fn redact(&self, text: &str) -> String {
        let r = self.redactor.lock().unwrap();
        text.split('\n')
            .map(|ln| r.redact_line(ln))
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn mask(&self, cat: &str, value: &str) {
        self.redactor.lock().unwrap().add_user_value(cat, value);
    }

    /// Extract user-content strings (prompts, names, notes, tags) from a JSON body into the redactor.
    pub fn mask_values(&self, val: &Value) {
        let mut out: Vec<(String, &'static str)> = Vec::new();
        let mut budget = 2000usize;
        collect_user_strings(val, None, &mut out, 0, &mut budget);
        if out.is_empty() {
            return;
        }
        let mut r = self.redactor.lock().unwrap();
        for (s, cat) in out {
            r.add_user_value(cat, &s);
        }
    }

    pub fn file_line(&self, tag: &str, text: &str) {
        let mut red = strip_ansi(&self.redact(text));
        if red.len() > MAX_LINE {
            let mut cut = MAX_LINE;
            while cut > 0 && !red.is_char_boundary(cut) {
                cut -= 1;
            }
            let extra = red.len() - cut;
            red.truncate(cut);
            red.push_str(&format!(" ...(+{} chars)", extra));
        }
        let line = format!("{} {} {}\n", timestamp_now(), tag, red);
        self.sink.lock().unwrap().write_line(&line);
    }

    pub fn event(&self, msg: &str, console: bool) {
        let red = self.redact(msg);
        for ln in red.split('\n') {
            let clean = strip_ansi(ln);
            let line = format!("{} evt {}\n", timestamp_now(), clean);
            self.sink.lock().unwrap().write_line(&line);
        }
        if console {
            if self.console_raw {
                console_line(msg);
            } else {
                console_line(&red);
            }
        }
    }

    /// Stage breadcrumbs are not recorded (no trace.log).
    pub fn breadcrumb(&self, _ev: &str, _stage: &str, _detail: &str) {}

    pub fn flush_http_summary(&self, force: bool) {
        let summary = {
            let mut g = self.http_agg.lock().unwrap();
            let elapsed = g.t0.elapsed().as_secs();
            if g.counts.is_empty() || (!force && elapsed < HTTP_SUMMARY_SECS) {
                return;
            }
            let mut items: Vec<(String, usize)> = g.counts.drain().collect();
            items.sort_by(|a, b| b.1.cmp(&a.1));
            let mins = (elapsed as f64 / 60.0).max(1.0);
            g.t0 = Instant::now();
            let joined = items
                .into_iter()
                .take(25)
                .map(|(k, n)| format!("{} x{}", k, n))
                .collect::<Vec<_>>()
                .join(", ");
            format!("[HTTP] fast GETs in the last {:.0} min: {}", mins, joined)
        };
        self.event(&summary, false);
    }

    /// `route` is the route template (`/api/lite/outfit/{outfit_id}`), never the real path, so
    /// names in URLs don't reach the log; `None` for unrouted requests.
    pub fn log_http(&self, method: &str, route: Option<&str>, status: u16, elapsed_ms: f64) {
        let ok = status > 0 && status < 400;
        let path = route.unwrap_or("(no route)");
        if ok && (route.is_none() || path.contains("/static/") || path == "/favicon.ico") {
            return; // static UI files
        }
        if matches!(method, "GET" | "HEAD" | "OPTIONS")
            && status > 0
            && status < 400
            && elapsed_ms < 1000.0
        {
            {
                let mut g = self.http_agg.lock().unwrap();
                let key = format!("{} {}", method, path);
                *g.counts.entry(key).or_insert(0) += 1;
            }
            self.flush_http_summary(false);
            return;
        }
        self.flush_http_summary(false);
        self.event(
            &format!("[HTTP] {} {} {} {:.0} ms", method, path, status, elapsed_ms),
            true,
        );
    }

    /// A failed request (5xx) with the handler's message, on an `err` line so it stands out.
    pub fn log_http_error(
        &self,
        method: &str,
        route: Option<&str>,
        status: u16,
        elapsed_ms: f64,
        reason: &str,
    ) {
        self.flush_http_summary(false);
        let path = route.unwrap_or("(no route)");
        let line = format!("[HTTP] {} {} {} {:.0} ms: {}", method, path, status, elapsed_ms, reason);
        self.file_line("err", &line);
        if self.console_raw {
            console_line(&line);
        } else {
            console_line(&self.redact(&line));
        }
    }

    pub fn scrub_file(&self, path: &Path, keep_bytes: u64) {
        let Ok(meta) = fs::metadata(path) else {
            return;
        };
        if !meta.is_file() || meta.len() == 0 {
            return;
        }
        let Ok(raw_bytes) = fs::read(path) else {
            return;
        };
        let slice = if (raw_bytes.len() as u64) > keep_bytes {
            &raw_bytes[raw_bytes.len() - keep_bytes as usize..]
        } else {
            &raw_bytes[..]
        };
        let text = String::from_utf8_lossy(slice).replace("\r\n", "\n");
        let red = self.redact(&text);
        if meta.len() > keep_bytes {
            let mut bak = path.as_os_str().to_os_string();
            bak.push(".1");
            let _ = fs::write(PathBuf::from(bak), red);
            let _ = fs::write(path, "");
        } else if red != text {
            let _ = super::settings::atomic_write_bytes(path, red.as_bytes());
        }
    }
}

pub fn cap_file(path: &Path, max_bytes: u64) {
    if let Ok(meta) = fs::metadata(path) {
        if meta.is_file() && meta.len() > max_bytes {
            let mut bak = path.as_os_str().to_os_string();
            bak.push(".1");
            let bak_p = PathBuf::from(bak);
            let _ = fs::remove_file(&bak_p);
            let _ = retry_rename(path, &bak_p);
        }
    }
}

/// Echoes to the console, if there is still one: `eprintln!` panics once the pipe's reader has gone,
/// as when the app is killed and the studio logs its own shutdown.
fn console_line(line: impl std::fmt::Display) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{}", line);
}

pub fn event(msg: &str, console: bool) {
    if let Some(log) = global() {
        log.event(msg, console);
    } else if console {
        console_line(msg);
    }
}

pub fn breadcrumb(_ev: &str, _stage: &str, _detail: &str) {}

pub fn mask_values(val: &Value) {
    if let Some(log) = global() {
        log.mask_values(val);
    }
}

pub fn status() -> EngineLogStatus {
    if let Some(log) = global() {
        log.status()
    } else {
        EngineLogStatus {
            enabled: false,
            file: format!("logs/{}", LOG_NAME),
            max_bytes: MAX_BYTES,
            files: BACKUPS + 1,
            console_redacted: true,
        }
    }
}

pub fn set_file_enabled(enabled: bool) {
    if let Some(log) = global() {
        log.set_file_enabled(enabled);
    }
}

/// JSON request bodies up to this size are read for user strings before the handler runs.
const BODY_MASK_CAP: usize = 2 * 1024 * 1024;

/// Shared slot attached to each request by `http_log_middleware` so whichever layer matches
/// the request (Axum host route via `record_matched_route`, or `kernel_host`) records the
/// matched route template once without double-matching.
#[derive(Clone, Default)]
pub struct RouteSlot(Arc<OnceLock<String>>);

impl RouteSlot {
    pub fn record(&self, pattern: impl Into<String>) {
        let _ = self.0.set(pattern.into());
    }

    pub fn get(&self) -> Option<&str> {
        self.0.get().map(String::as_str)
    }
}

/// `route_layer` middleware for Axum host routes: records `MatchedPath` into `RouteSlot`
/// before the handler runs so host routes log their template instead of `"(no route)"`.
pub async fn record_matched_route(req: Request, next: Next) -> Response {
    if let (Some(slot), Some(matched)) = (
        req.extensions().get::<RouteSlot>(),
        req.extensions().get::<MatchedPath>(),
    ) {
        slot.record(matched.as_str());
    }
    next.run(req).await
}

/// Axum middleware: logs method + route template + HTTP status + duration into
/// `logs/engine.log`, never the real path, the query string or the body. First it feeds the
/// user strings of the query and of a JSON body (names, prompts, notes, tags) to the redactor,
/// so anything the handler logs about them comes out masked.
pub async fn http_log_middleware(mut req: Request, next: Next) -> Response {
    let method = req.method().as_str().to_string();
    let slot = RouteSlot::default();
    req.extensions_mut().insert(slot.clone());
    let req = if global().is_some() { mask_request_values(req).await } else { req };
    let t0 = Instant::now();
    let resp = next.run(req).await;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let route = slot.get();
    let Some(log) = global() else { return resp };
    let status = resp.status().as_u16();
    if !resp.status().is_server_error() {
        log.log_http(&method, route, status, ms);
        return resp;
    }
    // A 5xx line alone says nothing about the cause, so log the handler's message with it
    // (redacted like every other line). The body goes back to the client unchanged.
    let (resp, reason) = take_error_reason(resp).await;
    log.log_http_error(&method, route, status, ms, &reason);
    resp
}

/// Largest error body read for its message; error bodies are a short text or `{"detail": ...}`.
const ERROR_BODY_CAP: usize = 64 * 1024;
/// Longest reason kept on the log line.
const ERROR_REASON_MAX: usize = 1000;

async fn take_error_reason(resp: Response) -> (Response, String) {
    let len = resp
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<usize>().ok());
    if len.is_some_and(|n| n > ERROR_BODY_CAP) {
        return (resp, format!("(error body of {} bytes not read)", len.unwrap_or(0)));
    }
    let (parts, body) = resp.into_parts();
    match axum::body::to_bytes(body, ERROR_BODY_CAP).await {
        Ok(bytes) => {
            let reason = error_reason(&bytes);
            (Response::from_parts(parts, Body::from(bytes)), reason)
        }
        Err(_) => (
            Response::from_parts(parts, Body::empty()),
            "(error body could not be read)".to_string(),
        ),
    }
}

/// The message in an error body: `detail` / `error` / `message` of a JSON object, else the text.
fn error_reason(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut reason = match serde_json::from_slice::<Value>(bytes) {
        Ok(Value::Object(map)) => ["detail", "error", "message"]
            .iter()
            .find_map(|k| match map.get(*k) {
                Some(Value::String(s)) => Some(s.clone()),
                Some(v) if !v.is_null() => Some(v.to_string()),
                _ => None,
            })
            .unwrap_or_else(|| text.to_string()),
        _ => text.to_string(),
    };
    reason = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    if reason.is_empty() {
        return "(no message)".to_string();
    }
    if reason.len() > ERROR_REASON_MAX {
        let mut cut = ERROR_REASON_MAX;
        while !reason.is_char_boundary(cut) {
            cut -= 1;
        }
        reason.truncate(cut);
        reason.push_str(" ...");
    }
    reason
}

async fn mask_request_values(req: Request) -> Request {
    if req.uri().query().is_some() {
        if let Ok(Query(q)) = Query::<HashMap<String, String>>::try_from_uri(req.uri()) {
            let obj: serde_json::Map<String, Value> =
                q.into_iter().map(|(k, v)| (k, Value::String(v))).collect();
            mask_values(&Value::Object(obj));
        }
    }
    let is_write = matches!(req.method().as_str(), "POST" | "PUT" | "PATCH");
    let is_json = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("json"));
    let len = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<usize>().ok());
    let Some(len) = len else { return req };
    if !is_write || !is_json || len == 0 || len > BODY_MASK_CAP {
        return req;
    }
    let (parts, body) = req.into_parts();
    match axum::body::to_bytes(body, BODY_MASK_CAP).await {
        Ok(bytes) => {
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                mask_values(&v);
            }
            Request::from_parts(parts, Body::from(bytes))
        }
        // The client went away mid-body: the handler sees an empty body and refuses it.
        Err(_) => Request::from_parts(parts, Body::empty()),
    }
}

// --- Pure-Rust procedural redaction helpers (zero regex crate) ---

fn timestamp_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();
    // Civil date from Unix days (Howard Hinnant algorithm)
    let z = (total_secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let sod = total_secs % 86_400;
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        year, m, d, hh, mm, ss, millis
    )
}

fn strip_ansi(s: &str) -> String {
    if !s.contains('\x1b') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            i += 2;
            while i < bytes.len() && !bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn key_category(key: &str) -> Option<&'static str> {
    let k = key.to_ascii_lowercase();
    if matches!(k.as_str(), "authorization" | "api_key" | "token" | "secret" | "password")
        || k.ends_with("_api_key") || k.ends_with("_token") || k.ends_with("_secret") {
        return Some("secret");
    }
    if k == "palette" || k == "palette_name" {
        return Some("name");
    }
    if EXCLUDE_KEY_PARTS.iter().any(|p| k.contains(p)) {
        return None;
    }
    if matches!(
        k.as_str(),
        "name"
            | "character_name"
            | "project_name"
            | "outfit_name"
            | "label"
            | "title"
            | "stem"
            | "recipe"
            | "recipe_name"
            | "display_name"
    ) {
        return Some("name");
    }
    if matches!(
        k.as_str(),
        "notes" | "note" | "bio" | "description" | "desc" | "caption" | "text" | "comment"
    ) {
        return Some("text");
    }
    if k.contains("prompt") || k.contains("negative") || k.ends_with("tags") || k.ends_with("_tag")
    {
        return Some("prompt");
    }
    None
}

fn collect_user_strings(
    val: &Value,
    cat: Option<&'static str>,
    out: &mut Vec<(String, &'static str)>,
    depth: usize,
    budget: &mut usize,
) {
    if *budget == 0 || depth > 8 {
        return;
    }
    *budget -= 1;
    match val {
        Value::String(s) => {
            if let Some(c) = cat {
                out.push((s.clone(), c));
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                let c = key_category(k);
                if c.is_some() || v.is_object() || v.is_array() {
                    collect_user_strings(v, c, out, depth + 1, budget);
                }
            }
        }
        Value::Array(arr) => {
            for v in arr {
                collect_user_strings(v, cat, out, depth + 1, budget);
            }
        }
        _ => {}
    }
}

pub(crate) fn replace_ci(hay: &str, needle: &str, rep: &str, whole_word: bool) -> String {
    if needle.is_empty() || hay.len() < needle.len() {
        return hay.to_string();
    }
    let lh = hay.to_ascii_lowercase();
    let ln = needle.to_ascii_lowercase();
    if lh.len() != hay.len() {
        // Non-ASCII case folding shifted byte length: fall back safely to exact match.
        return hay.replace(needle, rep);
    }
    let bytes = hay.as_bytes();
    let mut out = String::with_capacity(hay.len());
    let mut last = 0;
    let mut from = 0;
    while let Some(pos) = lh[from..].find(&ln) {
        let start = from + pos;
        let end = start + ln.len();
        let ok = !whole_word
            || ((start == 0 || !bytes[start - 1].is_ascii_alphanumeric())
                && (end >= bytes.len() || !bytes[end].is_ascii_alphanumeric()));
        if ok {
            out.push_str(&hay[last..start]);
            out.push_str(rep);
            last = end;
        }
        from = end;
    }
    if last == 0 {
        return hay.to_string();
    }
    out.push_str(&hay[last..]);
    out
}

fn redact_project_folder(hay: &str, projects_root: &str) -> String {
    let bs = projects_root.replace('/', "\\");
    let mut cur = hay.to_string();
    for root in [projects_root, bs.as_str()] {
        let lr = root.to_ascii_lowercase();
        let lh = cur.to_ascii_lowercase();
        if lh.len() != cur.len() {
            continue;
        }
        let mut out = String::with_capacity(cur.len());
        let mut last = 0;
        let mut from = 0;
        let bytes = cur.as_bytes();
        while let Some(pos) = lh[from..].find(&lr) {
            let start = from + pos;
            let after_root = start + lr.len();
            if after_root < bytes.len() && (bytes[after_root] == b'/' || bytes[after_root] == b'\\')
            {
                let mut seg_end = after_root + 1;
                while seg_end < bytes.len()
                    && !matches!(
                        bytes[seg_end],
                        b'/' | b'\\' | b' ' | b'\t' | b'\'' | b'"' | b',' | b';' | b')' | b']'
                    )
                {
                    seg_end += 1;
                }
                if seg_end > after_root + 1 {
                    out.push_str(&cur[last..start]);
                    out.push_str("<project>");
                    last = seg_end;
                    from = seg_end;
                    continue;
                }
            }
            from = after_root;
        }
        if last > 0 {
            out.push_str(&cur[last..]);
            cur = out;
        }
    }
    cur
}

fn redact_data_uris(s: &str) -> String {
    if !s.contains("data:") || !s.contains(";base64,") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(idx) = rest.find("data:") {
        out.push_str(&rest[..idx]);
        let after = &rest[idx..];
        if let Some(b64_pos) = after.find(";base64,") {
            if b64_pos < 64 {
                let data_start = b64_pos + ";base64,".len();
                let mut end = data_start;
                let ab = after.as_bytes();
                while end < ab.len()
                    && (ab[end].is_ascii_alphanumeric()
                        || matches!(ab[end], b'+' | b'/' | b'='))
                {
                    end += 1;
                }
                out.push_str("<data-uri>");
                rest = &after[end..];
                continue;
            }
        }
        out.push_str("data:");
        rest = &rest[idx + 5..];
    }
    out.push_str(rest);
    out
}

fn redact_long_base64(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut last = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'+' || bytes[i] == b'/' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'+' || bytes[i] == b'/')
            {
                i += 1;
            }
            // Optional trailing base64 padding (up to 2 '=' chars); never bridge across `key=val`.
            let mut pad = 0;
            while i < bytes.len() && bytes[i] == b'=' && pad < 2 {
                i += 1;
                pad += 1;
            }
            let len = i - start;
            if len >= 100 {
                out.push_str(&s[last..start]);
                out.push_str(&format!("<base64 {} chars>", len));
                last = i;
            }
        } else {
            i += 1;
        }
    }
    if last == 0 {
        return s.to_string();
    }
    out.push_str(&s[last..]);
    out
}

fn collapse_generic_user_paths(s: &str) -> String {
    // Collapse `C:\Users\<name>\...` or `/home/<name>/...` (keeping `\AppData\` readable).
    let mut cur = s.to_string();
    for marker in [":\\Users\\", ":/Users/", "/home/", "/Users/"] {
        let lm = marker.to_ascii_lowercase();
        let lc = cur.to_ascii_lowercase();
        if lc.len() != cur.len() {
            continue;
        }
        let mut out = String::with_capacity(cur.len());
        let mut last = 0;
        let mut from = 0;
        let bytes = cur.as_bytes();
        while let Some(pos) = lc[from..].find(&lm) {
            let mstart = from + pos;
            let pstart = if marker.starts_with(':') {
                if mstart <= last || !bytes[mstart - 1].is_ascii_alphabetic() {
                    from = mstart + lm.len();
                    continue;
                }
                mstart - 1
            } else {
                mstart
            };
            let user_start = mstart + lm.len();
            let mut end = user_start;
            while end < bytes.len()
                && !matches!(
                    bytes[end],
                    b' ' | b'\t' | b'\r' | b'\n' | b'\'' | b'"' | b',' | b';' | b')' | b']' | b'>'
                )
            {
                end += 1;
            }
            let matched = &cur[pstart..end];
            let sep = if matched.contains('/') && !matched.contains('\\') {
                "/"
            } else {
                "\\"
            };
            let after_user = &cur[user_start..end];
            let rest_after_name = after_user
                .find(|c| c == '/' || c == '\\')
                .map(|idx| &after_user[idx + 1..])
                .unwrap_or("");
            let tag = if marker.starts_with(':') {
                "%USERPROFILE%"
            } else {
                "~"
            };
            let replacement = if tag == "%USERPROFILE%"
                && rest_after_name.to_ascii_lowercase().starts_with("appdata")
            {
                format!("{}{}{}", tag, sep, rest_after_name)
            } else if rest_after_name.is_empty() {
                tag.to_string()
            } else {
                format!("{}{}...", tag, sep)
            };
            out.push_str(&cur[last..pstart]);
            out.push_str(&replacement);
            last = end;
            from = end;
        }
        if last > 0 {
            out.push_str(&cur[last..]);
            cur = out;
        }
    }
    cur
}

pub(crate) fn redact_emails(s: &str) -> String {
    if !s.contains('@') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let mut a = i;
            while a > last
                && (bytes[a - 1].is_ascii_alphanumeric()
                    || matches!(bytes[a - 1], b'.' | b'_' | b'%' | b'+' | b'-'))
            {
                a -= 1;
            }
            let mut b = i + 1;
            while b < bytes.len()
                && (bytes[b].is_ascii_alphanumeric() || matches!(bytes[b], b'.' | b'-'))
            {
                b += 1;
            }
            let dom = &s[i + 1..b];
            if a < i && dom.contains('.') && dom.len() >= 4 {
                out.push_str(&s[last..a]);
                out.push_str("<email>");
                last = b;
                i = b;
                continue;
            }
        }
        i += 1;
    }
    if last == 0 {
        return s.to_string();
    }
    out.push_str(&s[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_word_masking_leaves_longer_words_alone() {
        assert_eq!(replace_ci("by jdoe, then JDoe.", "jdoe", "<user>", true), "by <user>, then <user>.");
        assert_eq!(replace_ci("jdoe2 and ajdoe", "jdoe", "<user>", true), "jdoe2 and ajdoe");
        assert_eq!(replace_ci("C:/Users/jdoe2", "jdoe", "<user>", false), "C:/Users/<user>2");
    }

    #[test]
    fn error_reason_reads_detail_or_text() {
        assert_eq!(error_reason(br#"{"detail": "T-pose failed:\n  no concept"}"#), "T-pose failed: no concept");
        assert_eq!(error_reason(br#"{"error": {"code": 3}}"#), r#"{"code":3}"#);
        assert_eq!(error_reason(b"encode png: disk full"), "encode png: disk full");
        assert_eq!(error_reason(b"  "), "(no message)");
        let long = error_reason("é".repeat(800).as_bytes());
        assert!(long.ends_with(" ...") && long.len() <= ERROR_REASON_MAX + 4, "{}", long.len());
    }

    #[tokio::test]
    async fn take_error_reason_keeps_the_body() {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        let resp = (StatusCode::INTERNAL_SERVER_ERROR, "bake failed").into_response();
        let (resp, reason) = take_error_reason(resp).await;
        assert_eq!(reason, "bake failed");
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
        assert_eq!(&body[..], b"bake failed");
    }

    #[test]
    fn emails_are_masked() {
        let out = redact_emails("contact jane.doe+art@example.co.uk now");
        assert!(!out.contains("jane.doe"), "{out}");
        assert!(out.contains("<email>"), "{out}");
    }

    #[test]
    fn test_redactor_pii_and_paths() {
        let mut r = RedactorState::from_paths(
            Path::new("X:/studio"),
            Path::new("X:/studio/data"),
            Path::new("X:/studio/projects"),
            Path::new("X:/studio/logs"),
            Path::new("X:/studio/settings.json"),
            Path::new("Y:/library/models"),
        );
        r.add_user_value("prompt", "secret dragon knight");
        let line = "Saved X:\\studio\\projects\\MyHero\\meta.json by alice@example.com with secret dragon knight";
        let red = r.redact_line(line);
        assert!(red.contains("<project>"), "got: {}", red);
        assert!(red.contains("<email>"), "got: {}", red);
        assert!(red.contains("<prompt>"), "got: {}", red);
        assert!(!red.contains("MyHero"));
        assert!(!red.contains("alice@example.com"));
        assert!(!red.contains("secret dragon knight"));

        let up = r.redact_line("File C:\\Users\\JaneDoe\\Documents\\secret.png"); // scan-ok
        assert!(up.contains("%USERPROFILE%"), "got: {}", up);
        assert!(!up.contains("JaneDoe"));

        let appdata = r.redact_line("C:\\Users\\JaneDoe\\AppData\\Local\\Temp\\x.log"); // scan-ok
        assert!(appdata.contains("%USERPROFILE%\\AppData"), "got: {}", appdata);
        assert!(!appdata.contains("JaneDoe"));

        let b64 = format!("img={}", "A".repeat(120));
        assert!(r.redact_line(&b64).contains("<base64 120 chars>"));
        assert_eq!(
            r.redact_line("url=data:image/png;base64,iVBORw0KGgo= end"),
            "url=<data-uri> end"
        );
    }

    #[test]
    fn user_entries_stay_sorted_descending_and_evict_oldest() {
        let mut r = RedactorState::from_paths(
            Path::new("X:/studio"),
            Path::new("X:/studio/data"),
            Path::new("X:/studio/projects"),
            Path::new("X:/studio/logs"),
            Path::new("X:/studio/settings.json"),
            Path::new("Y:/library/models"),
        );
        // Insert shorter first, then longer overlapping phrase, then medium.
        r.add_user_value("name", "zephyr");
        r.add_user_value("prompt", "zephyr crystal blade");
        r.add_user_value("secret", "tok-999999");

        // Entries must stay sorted longest-first in place without sorting on redact_line.
        assert!(
            r.user_entries.windows(2).all(|w| w[0].0.len() >= w[1].0.len()),
            "entries not sorted longest-first: {:?}",
            r.user_entries
        );
        // Longer phrase matches before shorter substring.
        assert_eq!(r.redact_line("drawn zephyr crystal blade"), "drawn <prompt>");
        assert_eq!(r.redact_line("called zephyr once"), "called <name> once");

        // Re-inserting an existing key refreshes its recency and tag without duplicating or breaking order.
        let before = r.user_entries.len();
        r.add_user_value("secret", "zephyr");
        assert_eq!(r.user_entries.len(), before);
        assert_eq!(r.redact_line("called zephyr once"), "called <secret> once");
        assert!(r.user_entries.windows(2).all(|w| w[0].0.len() >= w[1].0.len()));

        // Fill beyond USER_RING_CAP and verify cap, order, and oldest-entry eviction.
        for i in 0..(USER_RING_CAP + 25) {
            let len_pad = "x".repeat(i % 17);
            r.add_user_value("secret", &format!("k{:04}{}", i, len_pad));
        }
        assert_eq!(r.user_entries.len(), USER_RING_CAP);
        assert!(r.user_entries.windows(2).all(|w| w[0].0.len() >= w[1].0.len()));
        assert!(!r.user_entries.iter().any(|(k, _, _)| k == "k0000"), "oldest entry should be evicted");
        assert!(r.user_entries.iter().any(|(k, _, _)| k.starts_with(&format!("k{:04}", USER_RING_CAP + 24))));
    }

    #[tokio::test]
    async fn record_matched_route_captures_host_templates_and_skips_fallback() {
        use axum::middleware;
        use axum::routing::get;
        use axum::Router;

        let captured = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let cap_mw = Arc::clone(&captured);

        let app = Router::new()
            .route("/api/health", get(|| async { "ok" }))
            .route("/static/{*path}", get(|| async { "asset" }))
            .route_layer(middleware::from_fn(record_matched_route))
            .fallback(|| async { (axum::http::StatusCode::NOT_FOUND, "missing") })
            .layer(middleware::from_fn(move |mut req: Request, next: Next| {
                let cap = Arc::clone(&cap_mw);
                async move {
                    let slot = RouteSlot::default();
                    req.extensions_mut().insert(slot.clone());
                    let resp = next.run(req).await;
                    cap.lock().unwrap().push(slot.get().map(str::to_string));
                    resp
                }
            }));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        assert_eq!(
            client.get(format!("http://{}/api/health", addr)).send().await.unwrap().status(),
            200
        );
        assert_eq!(
            client.get(format!("http://{}/static/js/app.js", addr)).send().await.unwrap().status(),
            200
        );
        assert_eq!(
            client.get(format!("http://{}/does-not-exist", addr)).send().await.unwrap().status(),
            404
        );
        srv.abort();

        let got = captured.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![
                Some("/api/health".to_string()),
                Some("/static/{*path}".to_string()),
                None,
            ]
        );
    }
}
