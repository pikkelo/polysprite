//! Stable studio transport and platform routes. Workflows and plugin APIs live in `studio-kernel`.
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use polysprite_studio_kernel::errors::KernelError;
use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::json;
use super::{enginelog, file_dialog, webguard};
use super::infer_client::InferClient;
use super::settings::{AppPaths, SettingsStore};
use super::vram::MemoryPolicy;

#[derive(Clone)]
pub struct StudioState {
    pub port: u16,
    pub settings: Arc<SettingsStore>,
    pub infer: Arc<InferClient>,
    pub vram: Arc<MemoryPolicy>,
}

fn no_cache_headers(resp: &mut Response) {
    let h = resp.headers_mut();
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-cache, must-revalidate, max-age=0"),
    );
    h.insert(header::PRAGMA, HeaderValue::from_static("no-cache"));
    h.insert(header::EXPIRES, HeaderValue::from_static("0"));
}

fn content_type_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("html") | Some("htm") => "text/html; charset=utf-8",
        Some("js") | Some("mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("wasm") => "application/wasm",
        Some("glb") => "model/gltf-binary",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        Some("ttf") => "font/ttf",
        Some("txt") | Some("md") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

async fn guard_middleware(
    State(st): State<StudioState>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path();
    if let Some(reason) = webguard::block_reason(req.method(), path, req.headers(), st.port) {
        let body = format!(
            "Forbidden: {} (Polysprite only accepts requests from its own window).",
            reason
        );
        return (
            StatusCode::FORBIDDEN,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            body,
        )
            .into_response();
    }
    let frame_file = path.starts_with(webguard::FRAME_PREFIX);
    let mut resp = next.run(req).await;
    resp.headers_mut().insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    // Sandboxed frames have an opaque origin and fetch fonts and module scripts in CORS mode.
    if frame_file {
        resp.headers_mut()
            .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    }
    // A response's own CSP (frame documents bring theirs) is kept.
    if !resp.headers().contains_key("content-security-policy") {
        if let Some(hv) = webguard::cached_csp_header_for_ui(&st.settings.paths.ui_dir) {
            resp.headers_mut()
                .insert(HeaderName::from_static("content-security-policy"), hv);
        }
    }
    resp
}

async fn api_health() -> impl IntoResponse {
    Json(json!({
        "ok": true,
        "app": "polysprite",
        "version": env!("CARGO_PKG_VERSION"),
        "studio_runtime": "rust",
    }))
}

async fn api_gpu_memory(State(st): State<StudioState>) -> impl IntoResponse {
    Json(st.vram.info(&st.settings))
}

#[derive(Deserialize)]
struct GpuMemoryRequest {
    tier: serde_json::Value,
}

async fn api_set_gpu_memory(State(st): State<StudioState>, Json(req): Json<GpuMemoryRequest>) -> Response {
    match st.vram.set_tier(&st.settings, &req.tier) {
        Ok(info) => Json(info).into_response(),
        Err(detail) => (StatusCode::BAD_REQUEST, Json(json!({ "detail": detail, "field": "tier", "code": "bad_request" }))).into_response(),
    }
}

async fn serve_index(State(st): State<StudioState>) -> Response {
    let idx = st.settings.paths.ui_dir.join("index.html");
    let mut resp = match tokio::fs::read(&idx).await {
        Ok(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            bytes,
        )
            .into_response(),
        Err(_) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            "<!doctype html><html><body style='background:#18181c;color:#e6e1d6;font-family:monospace;padding:2rem'>\
             <h2>Polysprite Rust Studio Running</h2><p>UI assets in <code>app/ui/index.html</code> not found.</p></body></html>",
        )
            .into_response(),
    };
    no_cache_headers(&mut resp);
    resp
}

async fn serve_favicon(State(st): State<StudioState>) -> Response {
    let ico = st
        .settings
        .paths
        .root_dir
        .join("src-tauri")
        .join("icons")
        .join("icon.ico");
    match tokio::fs::read(&ico).await {
        Ok(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "image/x-icon")],
            bytes,
        )
            .into_response(),
        Err(_) => StatusCode::NO_CONTENT.into_response(),
    }
}

async fn serve_static(
    State(st): State<StudioState>,
    AxumPath(rel): AxumPath<String>,
) -> Response {
    let mut clean = PathBuf::new();
    for comp in Path::new(&rel).components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            _ => return StatusCode::NOT_FOUND.into_response(),
        }
    }
    let full = st.settings.paths.ui_dir.join(&clean);
    match tokio::fs::read(&full).await {
        Ok(bytes) => {
            let ct = content_type_for(&full);
            let mut resp = (StatusCode::OK, [(header::CONTENT_TYPE, ct)], bytes).into_response();
            let low = rel.to_ascii_lowercase();
            if low.ends_with(".js") || low.ends_with(".css") || low.ends_with(".html") {
                no_cache_headers(&mut resp);
            }
            resp
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

fn window_request(headers: &HeaderMap) -> bool {
    use polysprite_studio_kernel::http::Actor;
    Actor::from_headers(headers) == Actor::User
}

async fn api_engine_log() -> Json<serde_json::Value> {
    Json(json!({ "enabled": enginelog::status().enabled }))
}

#[derive(Deserialize)]
struct EngineLogChoice {
    enabled: bool,
}

async fn api_set_engine_log(
    State(st): State<StudioState>,
    headers: HeaderMap,
    Json(choice): Json<EngineLogChoice>,
) -> Response {
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Only the user can do this."}))).into_response();
    }
    static ENGINE_LOG_SETTING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _change = ENGINE_LOG_SETTING.lock().unwrap();
    if let Err(detail) = st.settings.save_key("engine_log", json!(choice.enabled)) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"code": "internal", "detail": detail}))).into_response();
    }
    enginelog::set_file_enabled(choice.enabled);
    Json(json!({ "enabled": enginelog::status().enabled })).into_response()
}

async fn api_progress_preview(State(st): State<StudioState>, headers: HeaderMap) -> Response {
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Preview is available in the studio window."}))).into_response();
    }
    let preview = st.infer.progress_preview().await;
    match super::kernel_host::preview_job_id() {
        Some(job_id) if preview["job_id"] == job_id.as_str() => Json(preview).into_response(),
        _ => Json(json!({"step": 0, "image_b64": null})).into_response(),
    }
}

async fn api_pick_projects_folder(State(st): State<StudioState>, headers: HeaderMap) -> Response {
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Only the user can do this."}))).into_response();
    }
    let root = super::kernel_host::projects_dir().unwrap_or_else(|| st.settings.paths.projects_dir.clone());
    pick_folder("Choose Projects Folder", root).await
}

#[derive(Deserialize)]
struct PickProjectArchive {
    project: Option<String>,
}

async fn api_pick_project_archive(headers: HeaderMap, Json(body): Json<PickProjectArchive>) -> Response {
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Only the user can do this."}))).into_response();
    }
    match super::kernel_host::export_project_with_picker(body.project, pick_project_archive).await {
        Ok(result) => Json(result).into_response(),
        Err(err) => (StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(err.to_json(None))).into_response(),
    }
}

fn pick_project_archive(exports: &Path, name: &str) -> Option<PathBuf> {
    let title = format!("Export {name}");
    let filename = format!("{name}.zip");
    let suggested = exports.join(&filename);
    if no_open_env() {
        return Some(suggested);
    }
    file_dialog::save_zip(&title, exports, &filename)
}

#[derive(Deserialize)]
struct ProjectsFolderChoice {
    path: PathBuf,
}

async fn api_set_projects_folder(
    State(st): State<StudioState>,
    headers: HeaderMap,
    Json(choice): Json<ProjectsFolderChoice>,
) -> Response {
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Only the user can do this."}))).into_response();
    }
    match super::kernel_host::choose_projects_dir(&st.settings, choice.path).await {
        Ok(result) => Json(result).into_response(),
        Err(err) => (StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(err.to_json(None))).into_response(),
    }
}

#[derive(Deserialize)]
struct ModelsFolderChoice {
    models_root: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

async fn api_set_models_folder(
    State(st): State<StudioState>,
    headers: HeaderMap,
    Json(choice): Json<ModelsFolderChoice>,
) -> Response {
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Only the user can do this."}))).into_response();
    }
    if !choice.extra.is_empty() {
        let unknown: Vec<_> = choice.extra.into_keys().collect();
        let fields = if unknown.len() == 1 { "field" } else { "fields" };
        let err = KernelError::bad_request(format!(
            "Unknown {fields}: {}. This action takes: models_root.",
            unknown.join(", "),
        ))
        .with_extra("unknown", json!(unknown));
        return (StatusCode::BAD_REQUEST, Json(err.to_json(None))).into_response();
    }
    match super::kernel_host::choose_models_dir(st.settings, choice.models_root).await {
        Ok(result) => Json(result).into_response(),
        Err(err) => (StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(err.to_json(None))).into_response(),
    }
}

async fn api_setup_pick_folder(State(st): State<StudioState>) -> Response {
    pick_folder("Choose Models Folder", st.settings.models_dir()).await
}

async fn pick_folder(title: &'static str, folder: PathBuf) -> Response {
    let picked = tokio::task::spawn_blocking(move || file_dialog::pick_folder(title, &folder)).await.ok().flatten();
    Json(json!({"path": picked.map(|path| super::settings::fwd_path(&path))})).into_response()
}

#[derive(Deserialize)]
struct OpenFolderReq {
    which: String,
    file: Option<String>,
    path: Option<String>,
}

#[derive(Deserialize)]
struct OpenUrlReq {
    url: String,
}

fn no_open_env() -> bool {
    match std::env::var("POLYSPRITE_NO_OPEN") {
        Ok(v) => {
            let low = v.trim().to_ascii_lowercase();
            !low.is_empty() && !matches!(low.as_str(), "0" | "false" | "no" | "off")
        }
        Err(_) => false,
    }
}

async fn api_edit_model_sources(State(st): State<StudioState>, headers: HeaderMap) -> Response {
    use polysprite_studio_kernel::model_sources::{EMPTY_OVERRIDE, FILE_NAME};
    if !window_request(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"code": "forbidden", "detail": "Only the user can do this."}))).into_response();
    }
    let path = st.settings.paths.data_dir.join(FILE_NAME);
    let open = tokio::task::spawn_blocking(move || -> Result<(), String> {
        use std::io::Write;

        match std::fs::OpenOptions::new().create_new(true).write(true).open(&path) {
            Ok(mut file) => file.write_all(EMPTY_OVERRIDE.as_bytes()).map_err(|e| e.to_string())?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if polysprite_studio_kernel::project::is_link(&path) || !path.is_file() {
                    return Err(format!("{FILE_NAME} must be a regular file in the data folder."));
                }
            }
            Err(e) => return Err(e.to_string()),
        }
        if !no_open_env() {
            #[cfg(windows)]
            let editor = "notepad.exe";
            #[cfg(target_os = "macos")]
            let editor = "open";
            #[cfg(all(unix, not(target_os = "macos")))]
            let editor = "xdg-open";
            Command::new(editor).arg(path).spawn().map_err(|e| e.to_string())?;
        }
        Ok(())
    }).await.map_err(|e| e.to_string()).and_then(|v| v);
    match open {
        Ok(()) => Json(json!({"ok": true})).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": format!("Couldn't open download sources: {e}")}))).into_response(),
    }
}

fn file_in_folder(folder: &Path, raw: Option<&str>) -> Option<PathBuf> {
    let name = raw?.trim();
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(':')
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return None;
    }
    let cand = folder.join(name);
    if cand.is_file() {
        Some(cand)
    } else {
        None
    }
}

fn resolve_open_folder(
    st: &StudioState,
    which_raw: &str,
) -> Result<PathBuf, (StatusCode, String)> {
    let which = which_raw.trim().to_ascii_lowercase();
    let paths = &st.settings.paths;
    let (folder, create_if_missing) = match which.as_str() {
        "licenses" => (paths.root_dir.join("LICENSES"), false),
        "exports" => (paths.exports_dir.clone(), true),
        "models" => (st.settings.models_dir(), true),
        "logs" => (paths.logs_dir.clone(), true),
        "llm" => (st.settings.models_dir().join("llm"), true),
        "loras" => (st.settings.models_dir().join("anima").join("loras"), true),
        "plugins" => (paths.data_dir.join("plugins"), true),
        "plugins-dev" => {
            if !paths.dev_mode() {
                return Err((
                    StatusCode::FORBIDDEN,
                    "Developer plugins folder is only available in developer mode.".to_string(),
                ));
            }
            (paths.data_dir.join("plugins-dev"), true)
        }
        _ => {
            return Err((
                StatusCode::BAD_REQUEST,
                "which must be licenses | exports | models | logs | llm | plugins | plugins-dev | loras.".to_string(),
            ));
        }
    };
    if create_if_missing {
        let _ = std::fs::create_dir_all(&folder);
    }
    if !folder.is_dir() {
        return Err((
            StatusCode::NOT_FOUND,
            format!("That folder isn't there yet: {}", folder.display()),
        ));
    }
    let abs = std::fs::canonicalize(&folder).unwrap_or(folder);
    let abs = strip_win_verbatim(abs);
    Ok(abs)
}

fn strip_win_verbatim(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    p
}

fn open_folder_in_os(folder: &Path, target_file: Option<&Path>) -> Result<(), String> {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("explorer");
        if let Some(f) = target_file {
            cmd.arg("/select,").arg(f);
        } else {
            cmd.arg(folder);
        }
        cmd.spawn().map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("open");
        if let Some(f) = target_file {
            cmd.arg("-R").arg(f);
        } else {
            cmd.arg(folder);
        }
        cmd.spawn().map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = target_file;
        Command::new("xdg-open")
            .arg(folder)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

pub(super) fn recycle_project_trash(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::Shell::{FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT,
            SHFILEOPSTRUCTW, SHFileOperationW};

        if no_open_env() {
            return false;
        }
        let path = strip_win_verbatim(path.to_path_buf());
        let from: Vec<_> = path.as_os_str().encode_wide().chain([0, 0]).collect();
        let mut op: SHFILEOPSTRUCTW = unsafe { std::mem::zeroed() };
        op.wFunc = FO_DELETE;
        op.pFrom = from.as_ptr();
        op.fFlags = (FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOF_SILENT) as _;
        let result = unsafe { SHFileOperationW(&mut op) };
        return result == 0 && !path.exists();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

async fn api_open_folder(
    State(st): State<StudioState>,
    Json(req): Json<OpenFolderReq>,
) -> Response {
    let resolved = match req.which.as_str() {
        "project" | "project-folder" => {
            let Some(path) = req.path.as_deref() else {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Choose a project or folder." }))).into_response();
            };
            super::kernel_host::resolve_project_reveal(path, req.which == "project")
                .map(|path| {
                    let target = strip_win_verbatim(path);
                    if req.which == "project-folder" && req.path.as_deref() == Some("") {
                        return (target, None);
                    }
                    let folder = target.parent().unwrap_or(&target).to_path_buf();
                    (folder, Some(target))
                })
                .map_err(|error| (StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), error.message))
        }
        _ => resolve_open_folder(&st, &req.which).map(|folder| {
            let target = file_in_folder(&folder, req.file.as_deref());
            (folder, target)
        }),
    };
    let (folder, target) = match resolved {
        Ok(resolved) => resolved,
        Err((status, detail)) => {
            return (status, Json(json!({ "detail": detail }))).into_response();
        }
    };
    if !no_open_env() {
        let f_clone = folder.clone();
        let t_clone = target.clone();
        let res = tokio::task::spawn_blocking(move || open_folder_in_os(&f_clone, t_clone.as_deref()))
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r);
        if let Err(err) = res {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "detail": format!("Couldn't open the folder: {err}") })),
            )
                .into_response();
        }
    }
    let folder_str = folder.to_string_lossy().into_owned();
    let file_val = target
        .as_ref()
        .map(|p| serde_json::Value::String(p.to_string_lossy().into_owned()))
        .unwrap_or(serde_json::Value::Null);
    Json(json!({ "ok": true, "folder": folder_str, "file": file_val })).into_response()
}

fn validate_open_url(raw: &str) -> Result<String, String> {
    let url = raw.trim();
    let bad = "Only web links (http:// or https://) can be opened.";
    let Some(authority) = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")) else {
        return Err(bad.to_string());
    };
    if url.len() > 500 || authority.is_empty() || authority.starts_with(['/', '?', '#']) {
        return Err(bad.to_string());
    }
    let ok_chars = url.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'-' | b'.' | b'_' | b'~' | b':' | b'/' | b'?' | b'#' | b'[' | b']' | b'@'
                    | b'!' | b'$' | b'&' | b'\'' | b'(' | b')' | b'*' | b'+' | b',' | b';'
                    | b'=' | b'%'
            )
    });
    if !ok_chars {
        return Err(bad.to_string());
    }
    let parsed = reqwest::Url::parse(url).map_err(|_| bad.to_string())?;
    if parsed.host_str().is_none() || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(bad.to_string());
    }
    Ok(url.to_string())
}

fn should_open_keyboard(deck: bool, enabled: bool, no_open: bool) -> bool {
    deck && enabled && !no_open
}

async fn api_open_steam_keyboard() -> StatusCode {
    if should_open_keyboard(
        super::settings::is_steam_deck(),
        super::kernel_host::steam_keyboard_enabled(),
        no_open_env(),
    ) {
        tokio::task::spawn_blocking(|| {
            let _ = Command::new("steam").args(["-if-running", "steam://open/keyboard"]).status();
        });
    }
    StatusCode::NO_CONTENT
}

async fn api_open_url(Json(req): Json<OpenUrlReq>) -> Response {
    let url = match validate_open_url(&req.url) {
        Ok(u) => u,
        Err(detail) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": detail }))).into_response();
        }
    };
    if !no_open_env() {
        let u_clone = url.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<(), String> {
            #[cfg(windows)]
            {
                use std::os::windows::ffi::OsStrExt;
                use windows_sys::Win32::UI::Shell::ShellExecuteW;
                use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
                let wide = |s: &str| -> Vec<u16> {
                    std::ffi::OsStr::new(s)
                        .encode_wide()
                        .chain(std::iter::once(0))
                        .collect()
                };
                let op = wide("open");
                let target = wide(&u_clone);
                let rc = unsafe {
                    ShellExecuteW(
                        std::ptr::null_mut(),
                        op.as_ptr(),
                        target.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        SW_SHOWNORMAL,
                    )
                };
                if (rc as isize) <= 32 {
                    return Err(format!("ShellExecute failed ({})", rc as isize));
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            {
                Command::new("open").arg(&u_clone).spawn().map_err(|e| e.to_string())?;
                Ok(())
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            {
                Command::new("xdg-open").arg(&u_clone).spawn().map_err(|e| e.to_string())?;
                Ok(())
            }
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        if let Err(err) = res {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "detail": format!("Couldn't open the link: {err}") })),
            )
                .into_response();
        }
    }
    Json(json!({ "ok": true, "url": url })).into_response()
}

async fn api_about_licenses(State(st): State<StudioState>) -> Response {
    let p = st.settings.paths.root_dir.join("THIRD_PARTY_NOTICES.md");
    match tokio::fs::read(&p).await {
        Ok(bytes) => {
            let mut resp = (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                bytes,
            )
                .into_response();
            no_cache_headers(&mut resp);
            resp
        }
        Err(_) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "THIRD_PARTY_NOTICES.md is missing from the app folder." })),
        )
            .into_response(),
    }
}

async fn not_found_handler() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({"detail": "Not Found"})),
    )
        .into_response()
}

async fn catch_panic_middleware(req: Request, next: Next) -> Response {
    use futures_util::FutureExt;
    match std::panic::AssertUnwindSafe(next.run(req)).catch_unwind().await {
        Ok(resp) => resp,
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail":"Internal error"}))).into_response(),
    }
}

async fn request_id_middleware(mut req: Request, next: Next) -> Response {
    static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);
    const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

    if !req.uri().path().starts_with("/api/") {
        return next.run(req).await;
    }
    let id = req
        .headers()
        .get(&REQUEST_ID)
        .and_then(|value| value.to_str().ok())
        .map(|value| {
            value
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
                .take(40)
                .collect::<String>()
        })
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| format!("r{:x}", NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed)));
    let id = HeaderValue::from_str(&id).expect("request ID contains only ASCII letters, digits and hyphens");
    req.headers_mut().insert(REQUEST_ID, id.clone());
    let mut resp = next.run(req).await;
    resp.headers_mut().insert(REQUEST_ID, id);
    resp
}

/// Only transport/platform routes live here. Product routes come from the studio kernel and JS plugins.
pub fn build_routes(state: StudioState) -> Router {
    let router = Router::new()
        .route("/", get(serve_index))
        .route("/lite", get(serve_index))
        .route("/favicon.ico", get(serve_favicon))
        .route("/static/{*path}", get(serve_static))
        .route("/api/health", get(api_health))
        .route("/api/lite/gpu/memory", get(api_gpu_memory).post(api_set_gpu_memory))
        .route("/api/setup/pick-folder", post(api_setup_pick_folder))
        .route("/api/setup/models-root", post(api_set_models_folder))
        .route("/api/setup/edit-model-sources", post(api_edit_model_sources))
        .route("/api/lite/projects/folder/pick", post(api_pick_projects_folder))
        .route("/api/lite/projects/export/pick", post(api_pick_project_archive))
        .route("/api/lite/projects/folder", post(api_set_projects_folder))
        .route("/api/settings/engine-log", get(api_engine_log).post(api_set_engine_log))
        .route("/api/lite/progress/preview", get(api_progress_preview))
        .route("/api/open-folder", post(api_open_folder))
        .route("/api/open-url", post(api_open_url))
        .route("/api/open-steam-keyboard", post(api_open_steam_keyboard))
        .route("/api/about/licenses", get(api_about_licenses));
    let router = router
        .route_layer(middleware::from_fn(enginelog::record_matched_route))
        .fallback(not_found_handler)
        .with_state(state);
    with_body_limit(router.merge(super::kernel_host::router()))
}

/// Largest request body the studio accepts (picture and mesh uploads, plugin bodies).
pub const MAX_BODY_BYTES: usize = 256 * 1024 * 1024;

/// The body limit covers every route, the kernel's included: it is applied after the merge, so the
/// kernel's routes don't fall back to axum's 2 MB default.
fn with_body_limit(router: Router) -> Router {
    router.layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))
}

pub fn build_router(state: StudioState) -> Router {
    build_routes(state.clone())
        .layer(middleware::from_fn(catch_panic_middleware))
        .layer(middleware::from_fn(request_id_middleware))
        .layer(middleware::from_fn(enginelog::http_log_middleware))
        .layer(middleware::from_fn_with_state(state, guard_middleware))
}

pub fn run_studio_server(
    root_dir: PathBuf,
    port: u16,
    infer_url: Option<String>,
) -> i32 {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[STUDIO-RS] Failed to build Tokio runtime: {}", e);
            return 1;
        }
    };

    rt.block_on(async move {
        let paths = AppPaths::discover(root_dir);
        let settings = Arc::new(SettingsStore::new(paths));
        let _logger = enginelog::install(&settings);

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(1800))
            .build()
            .expect("reqwest client");
        let vram = Arc::new(MemoryPolicy::new());
        vram.probe_gpu_if_needed();
        let infer = Arc::new(InferClient::new(
            http.clone(),
            Arc::clone(&settings),
            Arc::clone(&vram),
            infer_url.clone(),
        ));
        let state = StudioState {
            port,
            settings,
            infer,
            vram,
        };
        if let Err(message) = super::kernel_host::start(&state).await {
            enginelog::event(&message, true);
            return 1;
        }
        let data_dir = state.settings.paths.data_dir.clone();
        let app = build_router(state);
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        let listener = match tokio::net::TcpListener::bind(addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[STUDIO-RS] Failed to bind {}: {}", addr, e);
                return 1;
            }
        };
        enginelog::event(&format!("listening on http://{}", addr), true);
        // Where we listen, for `--mcp` and other local clients (rewritten by every restart).
        if let Err(e) = super::portfile::write(&data_dir, port) {
            enginelog::event(&format!("could not write the port file: {}", e), true);
        }
        let stopping = Arc::new(tokio::sync::Notify::new());
        let stop_signal = Arc::clone(&stopping);
        let serve = axum::serve(listener, app).with_graceful_shutdown(async move {
            exit_signal().await;
            enginelog::event("stopping (exit signal)", true);
            on_studio_exit();
            stop_signal.notify_one();
        });
        // A clean exit doesn't wait long for open requests (a long-polling wait_job, say).
        let grace = async {
            stopping.notified().await;
            tokio::time::sleep(Duration::from_secs(3)).await;
        };
        let code = tokio::select! {
            r = serve => match r {
                Ok(()) => 0,
                Err(e) => {
                    enginelog::event(&format!("server error: {}", e), true);
                    1
                }
            },
            _ = grace => 0,
        };
        on_studio_exit();
        super::portfile::remove_if_pid(&data_dir, std::process::id());
        code
    })
}

/// Set by the shell: the studio stops cleanly when its stdin closes (the shell stopping it, or the
/// shell gone). The release exe has no console, so console signals never reach it on Windows.
pub const EXIT_ON_STDIN_EOF_ENV: &str = "POLYSPRITE_EXIT_ON_STDIN_EOF";

/// Resolves when stdin reaches its end, if the shell asked for that (`EXIT_ON_STDIN_EOF_ENV`).
async fn stdin_closed() {
    let wanted = std::env::var(EXIT_ON_STDIN_EOF_ENV).map(|v| v.trim() == "1").unwrap_or(false);
    if !wanted {
        return std::future::pending::<()>().await;
    }
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    // a plain thread: a read that never ends mustn't hold up the runtime's shutdown
    std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = [0u8; 256];
        let mut input = std::io::stdin();
        while matches!(input.read(&mut buf), Ok(n) if n > 0) {}
        let _ = tx.send(());
    });
    let _ = rx.await;
}

/// The shell closing stdin; Ctrl+C, Ctrl+Break, closing the console or logging off (Windows);
/// SIGINT or SIGTERM elsewhere.
async fn exit_signal() {
    tokio::select! {
        _ = stdin_closed() => {}
        _ = console_exit_signal() => {}
    }
}

async fn console_exit_signal() {
    #[cfg(windows)]
    {
        use tokio::signal::windows;
        let (Ok(mut brk), Ok(mut close), Ok(mut shut)) =
            (windows::ctrl_break(), windows::ctrl_close(), windows::ctrl_shutdown())
        else {
            let _ = tokio::signal::ctrl_c().await;
            return;
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = brk.recv() => {}
            _ = close.recv() => {}
            _ = shut.recv() => {}
        }
    }
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
}

/// What a clean exit does before the process ends: the event streams say `bye` and close.
fn on_studio_exit() {
    super::kernel_host::close_event_streams();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state(root: &Path) -> StudioState {
        let paths = AppPaths {
            root_dir: root.to_path_buf(),
            data_dir: root.join("data"),
            tmp_dir: root.join("data").join("tmp"),
            workspaces_dir: root.join("data").join("workspace"),
            projects_dir: root.join("projects"),
            logs_dir: root.join("logs"),
            exports_dir: root.join("exports"),
            ui_dir: root.join("app").join("ui"),
            settings_path: root.join("settings.json"),
        };
        let settings = Arc::new(SettingsStore::new(paths));
        let vram = Arc::new(MemoryPolicy::new());
        let http = reqwest::Client::new();
        let infer = Arc::new(InferClient::new(http, Arc::clone(&settings), Arc::clone(&vram), None));
        StudioState { port: 17911, settings, infer, vram }
    }

    #[test]
    fn open_folder_resolves_allowed_folders_and_rejects_invalid() {
        let root = std::env::temp_dir().join(format!("ps_open_folder_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("LICENSES")).unwrap();
        let st = test_state(&root);

        for which in ["licenses", "exports", "models", "logs", "llm", "plugins", "loras"] {
            let folder = resolve_open_folder(&st, which).expect(which);
            assert!(folder.is_dir(), "{which} should exist as dir");
        }
        assert!(resolve_open_folder(&st, " LICENSES ").is_ok());

        for bad in ["", "../etc", "root", "secrets", "C:\\Windows"] {
            let (status, _) = resolve_open_folder(&st, bad).unwrap_err();
            assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {bad:?}");
        }

        // file_in_folder rejects traversal and accepts plain existing filenames.
        let sample = st.settings.paths.logs_dir.join("engine.log");
        std::fs::write(&sample, "ok").unwrap();
        assert!(file_in_folder(&st.settings.paths.logs_dir, Some("engine.log")).is_some());
        assert!(file_in_folder(&st.settings.paths.logs_dir, Some("../settings.json")).is_none());
        assert!(file_in_folder(&st.settings.paths.logs_dir, Some("a\\b")).is_none());
        assert!(file_in_folder(&st.settings.paths.logs_dir, Some("a:stream")).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn kernel_routes_take_bodies_over_two_megabytes() {
        let root = std::env::temp_dir().join(format!("ps_body_limit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("app").join("ui")).unwrap();
        let st = test_state(&root);
        // The real kernel runtime behind the real host assembly (`build_routes`).
        super::super::kernel_host::start(&st).await.unwrap();
        let app = build_routes(st);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        // A 3 MB settings body: past axum's 2 MB default, so it reaches the handler (which refuses
        // the unknown key with 400) only when the 256 MB limit covers the kernel's routes too.
        let body = json!({ "made_up": "x".repeat(3 * 1024 * 1024) });
        let resp = reqwest::Client::new()
            .post(format!("http://{addr}/api/lite/settings"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 400, "{:?}", resp.text().await);
        server.abort();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn steam_keyboard_requires_deck_setting_and_external_opening() {
        assert!(should_open_keyboard(true, true, false));
        assert!(!should_open_keyboard(false, true, false));
        assert!(!should_open_keyboard(true, false, false));
        assert!(!should_open_keyboard(true, true, true));
    }

    #[test]
    fn open_url_validates_http_only() {
        assert!(validate_open_url("https://example.com/docs").is_ok());
        assert!(validate_open_url("http://127.0.0.1:7865/").is_ok());
        assert!(validate_open_url("file:///C:/Windows/win.ini").is_err());
        assert!(validate_open_url("javascript:alert(1)").is_err());
        assert!(validate_open_url("https://user:pass@example.com/").is_err());
    }
}
