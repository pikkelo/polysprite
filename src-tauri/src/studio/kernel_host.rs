//! Studio Kernel host adapter.
//!
//! Bridges `InferClient`, `MemoryPolicy`, `SettingsStore`, and `AppPaths` to
//! `polysprite_studio_kernel::KernelRuntime`, mounting `/api/lite/*` natively in Axum.

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use axum::extract::{MatchedPath, Request};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::Router;
use futures_util::future::BoxFuture;
use futures_util::{Stream, StreamExt};
use polysprite_studio_kernel::errors::{KernelError, KernelResult};
use polysprite_studio_kernel::gpu::{
    CancelToken, GpuTransport, GpuTurn, ProgressFn, RawWorkerResponse,
};
use polysprite_studio_kernel::http::MatchedRoutePattern;
use polysprite_studio_kernel::{KernelPaths, KernelRuntime, KernelRuntimeConfig};
use serde_json::{json, Value};

use super::enginelog::{self, RouteSlot};
use super::infer_client::InferClient;
use super::jobs;
use super::server::StudioState;
use super::settings::SettingsStore;
use super::vram::MemoryPolicy;

static RUNTIME: OnceLock<Arc<KernelRuntime>> = OnceLock::new();

/// The worker's inference routes plugins may call through `ctx.gpu.call`. The worker's control
/// routes (`/config`, `/unload`, `/cancel`, `/progress`, `/health`) and the language model (`/llm/*`)
/// are never on it.
pub const PLUGIN_GPU_ENDPOINTS: &[&str] = &[
    "/anima/generate",
    "/anima/alpha",
    "/anima/mvpaint",
    "/paint/hunyuan",
    "/rig/generate",
    "/hy3d/generate",
    "/hy3d/remesh",
    "/onnx/run",
    "/onnx/generate",
];

struct InferGpuTransport {
    infer: Arc<InferClient>,
    vram: Arc<MemoryPolicy>,
    settings: Arc<SettingsStore>,
}

async fn wait_for_stop(cancel: &CancelToken) {
    while !cancel.load(Ordering::SeqCst) {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

async fn wait_for_gpu_turn(cancel: &CancelToken) -> KernelResult<tokio::sync::OwnedMutexGuard<()>> {
    tokio::select! {
        biased;
        _ = wait_for_stop(cancel) => Err(KernelError::cancelled("Stopped.")),
        guard = jobs::gpu_lock().lock_owned() => Ok(guard),
    }
}

async fn post_worker_json(infer: &InferClient, endpoint: &str, body: &Value, cancel: &CancelToken) -> KernelResult<Value> {
    let result = post_worker_json_once(infer, endpoint, body, cancel).await;
    let mode = body.get("models").and_then(|models| models.get("lora_merge")).and_then(Value::as_str);
    if !matches!(mode, Some("fp16" | "q8")) || !result.as_ref().is_err_and(|error| {
        error.code == polysprite_studio_kernel::errors::ErrorCode::OutOfMemory
    }) {
        return result;
    }

    // The caller still holds this worker turn. Match the original request except for the merge.
    tokio::select! {
        biased;
        _ = wait_for_stop(cancel) => return Err(KernelError::cancelled("Stopped.")),
        _ = infer.unload_held() => {}
    }
    let mut retry = body.clone();
    retry["models"]["lora_merge"] = json!("runtime");
    post_worker_json_once(infer, endpoint, &retry, cancel).await
}

async fn post_worker_json_once(infer: &InferClient, endpoint: &str, body: &Value, cancel: &CancelToken) -> KernelResult<Value> {
    if cancel.load(Ordering::SeqCst) {
        return Err(KernelError::cancelled("Stopped."));
    }
    let response = tokio::select! {
        biased;
        _ = wait_for_stop(cancel) => {
            let _ = infer.interrupt().await;
            return Err(KernelError::cancelled("Stopped."));
        }
        response = infer.post_json_held(endpoint, body) => response,
    };
    response.map_err(|(status, message)| {
        if polysprite_studio_kernel::gpu::is_worker_oom(&message) {
            let error = KernelError::out_of_memory(message);
            if (500..600).contains(&status) { error.with_status(status) } else { error }
        } else if status == 400 {
            KernelError::unavailable(message).with_status(status)
        } else {
            KernelError::internal(message).with_status(status)
        }
    })
}

impl GpuTransport for InferGpuTransport {
    fn set_memory_tier(&self, tier: &Value) -> KernelResult<Value> {
        self.vram.set_tier(&self.settings, tier)
            .map(|info| json!(info))
            .map_err(|error| KernelError::bad_request(error).with_field("tier"))
    }

    fn health(&self) -> BoxFuture<'_, KernelResult<Value>> {
        let infer = Arc::clone(&self.infer);
        Box::pin(async move { Ok(infer.health().await) })
    }

    fn call_json(
        &self,
        endpoint: &str,
        body: Value,
        cancel: CancelToken,
        _progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<Value>> {
        let infer = Arc::clone(&self.infer);
        let ep = endpoint.to_string();
        Box::pin(async move {
            let _gpu_guard = wait_for_gpu_turn(&cancel).await?;
            release_local_llm().await;
            post_worker_json(&infer, &ep, &body, &cancel).await
        })
    }

    fn hold_turn(&self, cancel: CancelToken) -> BoxFuture<'_, KernelResult<Option<GpuTurn>>> {
        Box::pin(async move {
            let guard = wait_for_gpu_turn(&cancel).await?;
            release_local_llm().await;
            Ok(Some(Arc::new(guard)))
        })
    }

    fn call_json_held(
        &self, endpoint: &str, body: Value, cancel: CancelToken,
        _progress: Option<ProgressFn>, turn: GpuTurn,
    ) -> BoxFuture<'_, KernelResult<Value>> {
        let infer = Arc::clone(&self.infer);
        let endpoint = endpoint.to_owned();
        Box::pin(async move {
            let _turn = turn;
            post_worker_json(&infer, &endpoint, &body, &cancel).await
        })
    }

    fn call_raw(
        &self,
        endpoint: &str,
        body: Value,
        cancel: CancelToken,
        _progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<RawWorkerResponse>> {
        let infer = Arc::clone(&self.infer);
        let ep = endpoint.to_string();
        Box::pin(async move {
            let gpu_guard = wait_for_gpu_turn(&cancel).await?;
            if cancel.load(Ordering::SeqCst) {
                return Err(KernelError::cancelled("Stopped."));
            }
            release_local_llm().await;
            let resp = tokio::select! {
                biased;
                _ = wait_for_stop(&cancel) => {
                    let _ = infer.interrupt().await;
                    return Err(KernelError::cancelled("Stopped."));
                }
                response = infer.post_raw_held(&ep, &body) => response.map_err(map_worker_err)?,
            };
            let status = resp.status().as_u16();
            let content_type = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/octet-stream")
                .to_string();

            // Stream bytes while holding the GPU turn until the response completes or drops.
            let byte_stream = resp.bytes_stream();
            let cancel_clone = Arc::clone(&cancel);
            let infer_cancel = Arc::clone(&infer);
            let stream = futures_util::stream::unfold(
                (byte_stream, Some(gpu_guard), cancel_clone, infer_cancel),
                |(mut s, guard, cancel, infer)| async move {
                    let guard = guard?;
                    let chunk = tokio::select! {
                        biased;
                        _ = wait_for_stop(&cancel) => {
                            let _ = infer.interrupt().await;
                            return Some((Err(KernelError::cancelled("Stopped.")), (s, None, cancel, infer)));
                        }
                        chunk = s.next() => chunk,
                    };
                    match chunk {
                        Some(Ok(chunk)) => {
                            Some((Ok(chunk.to_vec()), (s, Some(guard), cancel, infer)))
                        }
                        Some(Err(e)) => {
                            drop(guard);
                            Some((
                                Err(KernelError::unavailable(format!(
                                    "GPU worker stream error: {e}"
                                ))),
                                (s, None, cancel, infer),
                            ))
                        }
                        None => {
                            drop(guard);
                            None
                        }
                    }
                },
            );
            let boxed: Pin<Box<dyn Stream<Item = KernelResult<Vec<u8>>> + Send>> = Box::pin(stream);
            Ok(RawWorkerResponse::from_stream(status, content_type, boxed))
        })
    }

    fn unload(&self) -> BoxFuture<'_, KernelResult<Value>> {
        let infer = Arc::clone(&self.infer);
        Box::pin(async move {
            let _guard = jobs::gpu_lock().lock_owned().await;
            match infer.unload_held().await {
                Ok(freed) => Ok(json!({ "ok": true, "freed": freed })),
                Err((status, msg)) => {
                    Err(KernelError::busy(msg).with_status(status))
                }
            }
        })
    }

    fn interrupt(&self) -> BoxFuture<'_, KernelResult<()>> {
        let infer = Arc::clone(&self.infer);
        Box::pin(async move {
            let _ = infer.interrupt().await;
            Ok(())
        })
    }

    fn vram_info(&self) -> Value {
        let snap = self.vram.vram_snapshot(&self.settings);
        let tier = self.vram.current(&self.settings);
        json!({
            "available": snap.total_mb.map(|t| t > 0.0).unwrap_or(false),
            "tier": tier,
            "steam_deck": super::settings::is_steam_deck(),
            "vram": snap,
            // The flags worker requests are built from: {tier, te_on_cpu, low_vram, stepped_down}.
            "policy": self.vram.worker_policy(&self.settings),
        })
    }

    fn models_root(&self) -> PathBuf {
        self.settings.models_dir()
    }

    fn is_busy(&self) -> bool {
        self.infer.is_busy()
    }

    fn plugin_endpoints(&self) -> Vec<String> {
        PLUGIN_GPU_ENDPOINTS.iter().map(|s| (*s).to_string()).collect()
    }
}

/// The start of every GPU turn, with the turn held: a loopback language model server used for inference gives its
/// VRAM back first (`LlmService::release_local_llm`).
async fn release_local_llm() {
    let Some(rt) = RUNTIME.get() else { return };
    let out = rt.llm.release_local_llm().await;
    if let Some(line) = out.log {
        enginelog::event(&format!("local LLM: {line}"), false);
    }
    if let Some(event) = out.event {
        rt.events.emit("llm", None, event);
    }
}

fn map_worker_err(msg: String) -> KernelError {
    if polysprite_studio_kernel::gpu::is_worker_oom(&msg) {
        return KernelError::out_of_memory(msg);
    }
    KernelError::internal(msg)
}

/// Initialize the pure-Rust `KernelRuntime` for the active Studio server.
pub async fn start(state: &StudioState) -> Result<(), String> {
    if RUNTIME.get().is_some() {
        return Ok(());
    }
    let handle = tokio::runtime::Handle::try_current()
        .map_err(|e| format!("Studio kernel requires an active Tokio runtime: {e}"))?;

    let paths = &state.settings.paths;
    let models_dir = state.settings.models_dir();
    let kpaths = KernelPaths {
        root_dir: paths.root_dir.clone(),
        data_dir: paths.data_dir.clone(),
        projects_dir: selected_projects_dir(&state.settings),
        exports_dir: paths.exports_dir.clone(),
        models_dir,
    };
    let dev_watch = paths.dev_mode();
    let plugin_dirs = vec![
        paths.root_dir.join("plugins"),
        paths.data_dir.join("plugins"),
        paths.data_dir.join("plugins-dev"),
    ];
    let cfg = KernelRuntimeConfig {
        paths: kpaths,
        ui_root: paths.ui_dir.clone(),
        plugin_dirs,
        dev_watch,
    };

    let gpu: Arc<dyn GpuTransport> = Arc::new(InferGpuTransport {
        infer: Arc::clone(&state.infer),
        vram: Arc::clone(&state.vram),
        settings: Arc::clone(&state.settings),
    });

    let rt = KernelRuntime::new(cfg, Some(gpu), handle);
    state.vram.register_setting(&rt.settings, &state.settings)?;
    if super::settings::is_steam_deck() {
        rt.settings.register_spec(polysprite_studio_kernel::settings::SettingSpec::kernel(
            "steam_keyboard", "boolean", "Open Steam Keyboard", json!(true), false,
        )).map_err(|e| e.message)?;
    }
    rt.plugins.set_log_sink(|owner, message| {
        let line = message.replace(['\r', '\n'], " ");
        enginelog::event(&format!("[{owner}] {line}"), false);
    });
    if let Err(error) = rt.state.project_store.dispose_deleted(super::server::recycle_project_trash) {
        enginelog::event(&format!("Could not empty the previous session's project trash: {}", error.message), true);
    }
    if std::env::var_os("POLYSPRITE_SKIP_WS_PRUNE").is_none() {
        if let Err(error) = rt.state.project_store.discard_stale_initial_projects() {
            enginelog::event(&format!("Could not clean up expired scratch projects: {}", error.message), true);
        }
    }
    // Register host binary 3D MIME mapping outside the domain-agnostic kernel crate.
    rt.frames.register_mime(".glb", "model/gltf-binary");

    if let Err(err) = rt.plugins.load_all() {
        enginelog::event(&format!("plugin loader warning: {}", err.message), true);
    }
    if let Err(err) = rt.hydrate_restored_project().await {
        enginelog::event(&format!("Could not reopen the previous project: {}", err.message), true);
    }

    let _ = RUNTIME.set(rt);
    Ok(())
}

async fn record_kernel_route(req: Request, next: Next) -> Response {
    let slot = req.extensions().get::<RouteSlot>().cloned();
    let matched_before = req
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().to_string());
    let resp = next.run(req).await;
    if let Some(slot) = slot {
        if let Some(dyn_pat) = resp.extensions().get::<MatchedRoutePattern>() {
            slot.record(&dyn_pat.0);
        } else if let Some(pat) = matched_before {
            slot.record(pat);
        }
    }
    resp
}

/// Build the Axum router serving all `/api/lite/*` routes from the pure-Rust kernel.
pub fn router() -> Router {
    match RUNTIME.get() {
        Some(rt) => rt
            .router()
            .layer(middleware::from_fn(record_kernel_route)),
        None => Router::new(),
    }
}

/// Attribute a preview only when a single GPU action is running.
pub fn preview_job_id() -> Option<String> {
    let rt = RUNTIME.get()?;
    let jobs = rt.jobs.list();
    let registry = rt.state.registry.read().ok()?;
    let mut active = jobs.into_iter().filter(|job| {
        job.status == polysprite_studio_kernel::jobs::JobStatus::Running
            && registry.actions.get(&job.action).is_some_and(|action| action.gpu)
    });
    let id = active.next()?.id;
    active.next().is_none().then_some(id)
}

pub fn steam_keyboard_enabled() -> bool {
    RUNTIME.get().and_then(|rt| rt.settings.get("steam_keyboard")) == Some(json!(true))
}

pub fn projects_dir() -> Option<PathBuf> {
    RUNTIME.get().map(|rt| rt.state.project_store.root_path())
}

pub fn resolve_project_reveal(path: &str, is_project: bool) -> KernelResult<PathBuf> {
    let rt = RUNTIME.get().ok_or_else(|| KernelError::unavailable("Studio runtime has not started."))?;
    let store = &rt.state.project_store;
    if is_project {
        store.project_folder(path)
    } else {
        store.user_folder_place(path, "path")
    }
}

pub async fn export_project_with_picker(
    project: Option<String>,
    pick: fn(&Path, &str) -> Option<PathBuf>,
) -> KernelResult<Value> {
    let rt = RUNTIME.get().ok_or_else(|| KernelError::unavailable("Studio runtime has not started."))?;
    let store = rt.state.project_store.clone();
    let (path, root, name) = {
        let _lock = rt.state.lock_project("Project archive").await;
        let path = project.or_else(|| rt.state.current_project().map(|p| p.rel_path))
            .ok_or_else(|| KernelError::bad_request("This project isn't written yet: there's nothing to export."))?;
        let folder = store.project_folder(&path)?;
        let name = folder.file_name().and_then(|v| v.to_str()).unwrap_or("Project").to_owned();
        (path, store.root_path(), name)
    };
    let exports = rt.state.paths.exports_dir.clone();
    let picked = tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&exports).map_err(|err| KernelError::from_io(&err, Some(&exports), None))?;
        Ok::<_, KernelError>(pick(&exports, &name))
    }).await.map_err(|err| KernelError::internal(err.to_string()))??;
    let Some(mut dest) = picked else {
        return Ok(json!({"cancelled": true, "path": null}));
    };
    if !dest.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("zip")) {
        let mut name = dest.into_os_string();
        name.push(".zip");
        dest = PathBuf::from(name);
    }
    let _lock = rt.state.lock_project("Project archive").await;
    if store.root_path() != root {
        return Err(KernelError::busy("The Projects Folder changed while picking where to save."));
    }
    let path = tokio::task::spawn_blocking(move || store.export_zip_to(&path, &dest))
        .await.map_err(|err| KernelError::internal(err.to_string()))??;
    Ok(json!({"cancelled": false, "path": path}))
}

fn selected_projects_dir(settings: &SettingsStore) -> PathBuf {
    const KEY: &str = "projects_folder";
    settings.get(KEY)
        .and_then(|value| value.as_str().map(PathBuf::from))
        .filter(|path| path.is_absolute() && !super::webguard::is_network_or_device_path(&path.to_string_lossy()))
        .unwrap_or_else(|| settings.paths.projects_dir.clone())
}

pub async fn choose_projects_dir(settings: &SettingsStore, root: PathBuf) -> KernelResult<Value> {
    use polysprite_studio_kernel::project::{is_link, project_modified_at, EntryKind, ProjectStore, PROJECT_FILE};
    let rt = RUNTIME.get().ok_or_else(|| KernelError::unavailable("Studio runtime has not started."))?;
    let _switch = rt.state.lock_project_for_switch("Change the projects folder").await?;
    if !root.is_absolute() || super::webguard::is_network_or_device_path(&root.to_string_lossy()) {
        return Err(KernelError::bad_request("Pick a whole folder path, with its drive.").with_field("path"));
    }
    if root.is_file() || root.join(PROJECT_FILE).is_file() {
        return Err(KernelError::bad_request("That's a project, not a folder of projects. Pick the folder it's in.").with_field("path"));
    }
    if is_link(&root) {
        return Err(KernelError::bad_request("Couldn't use that folder: it is a link.").with_field("path"));
    }
    std::fs::create_dir_all(&root).map_err(|err| KernelError::from_io(&err, Some(&root), Some("path")))?;
    let candidate = ProjectStore::new(root.clone());
    let newest = candidate.walk().into_iter().filter(|entry| entry.kind == EntryKind::Project)
        .map(|entry| (project_modified_at(&entry.abs_path), entry.rel_path))
        .max();
    let old = settings.get("projects_folder").unwrap_or(Value::Null);
    let selected = if root == settings.paths.projects_dir { Value::Null } else { json!(root) };
    settings.save_key("projects_folder", selected).map_err(KernelError::internal)?;
    let opened = if let Some((_, path)) = newest {
        candidate.open(&path)
    } else {
        rt.create_default_project_in(&candidate).await
    };
    let opened = opened.and_then(|opened| rt.state.set_open_project(opened.rel_path, opened.dir, opened.doc));
    if let Err(err) = opened {
        settings.save_key("projects_folder", old).map_err(KernelError::internal)?;
        return Err(err);
    }
    rt.state.project_store.set_root_path(root.clone());
    rt.events.emit_state_changed(rt.state.state_version());
    Ok(json!({"folder": root, "state": rt.state_snapshot().await?}))
}

pub async fn choose_models_dir(settings: Arc<SettingsStore>, raw: String) -> KernelResult<Value> {
    let rt = RUNTIME.get().ok_or_else(|| KernelError::unavailable("Studio runtime has not started."))?;
    if raw.trim().is_empty() || raw.chars().any(char::is_control) || super::webguard::is_network_or_device_path(raw.trim()) {
        return Err(KernelError::bad_request("Enter a valid folder path."));
    }
    let path = settings.paths.abs_from_app(&raw);
    if path.exists() && !path.is_dir() {
        return Err(KernelError::bad_request(format!("That's a file, not a folder: {}", super::settings::fwd_path(&path))));
    }
    if !path.exists() && !path.parent().is_some_and(|p| p.is_dir()) {
        let parent = path.parent().unwrap_or(&path);
        return Err(KernelError::bad_request(format!("There's no folder {}. Pick a folder that exists.", super::settings::fwd_path(parent))));
    }
    let _gpu = jobs::gpu_lock().try_lock_owned().map_err(|_| KernelError::busy(
        "Can't change the models folder while a generation runs. Stop it first, or wait."
    ))?;
    let rt = Arc::clone(rt);
    tokio::task::spawn_blocking(move || {
        let _gpu = _gpu;
        rt.plugins.relocate_models(|| {
            let dir = settings.paths.resolve_models_dir(&raw);
            let probe = dir.join(format!(".polysprite-write-{}", std::process::id()));
            std::fs::create_dir_all(&dir)
                .and_then(|_| std::fs::File::create_new(&probe))
                .and_then(|file| {
                    drop(file);
                    std::fs::remove_file(&probe)
                })
                .map_err(|_| KernelError::bad_request("Can't write to this models folder. Choose another folder."))?;
            let raw = super::settings::fwd_path(dir.strip_prefix(&settings.paths.root_dir).unwrap_or(&dir));
            settings.save_key("models_root", json!(raw))
                .map_err(|err| KernelError::internal(format!("Couldn't save the models folder: {err}")))?;
            Ok(settings.models_dir())
        })?;
        Ok(polysprite_studio_kernel::http::models_catalogue(&rt))
    }).await.map_err(|err| KernelError::internal(err.to_string()))?
}

/// Gracefully shut down jobs, plugins, watchers, and close all SSE streams with `bye`.
pub fn close_event_streams() {
    if let Some(rt) = RUNTIME.get() {
        rt.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polysprite_studio_kernel::gpu::validate_worker_endpoint;

    #[test]
    fn plugin_gpu_endpoints_are_inference_routes_only() {
        for ep in PLUGIN_GPU_ENDPOINTS {
            assert!(validate_worker_endpoint(ep).is_ok(), "{ep}");
        }
        for control in ["/config", "/unload", "/cancel", "/progress", "/health", "/llm/load", "/llm/generate"] {
            assert!(!PLUGIN_GPU_ENDPOINTS.contains(&control), "{control}");
        }
    }

    #[test]
    fn vram_info_carries_the_worker_memory_policy() {
        let dir = std::env::temp_dir().join(format!("polysprite_vram_policy_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let settings = Arc::new(SettingsStore::new(super::super::settings::AppPaths::discover(dir.clone())));
        let vram = Arc::new(MemoryPolicy::new());
        let infer = Arc::new(InferClient::new(
            reqwest::Client::new(),
            Arc::clone(&settings),
            Arc::clone(&vram),
            Some("http://127.0.0.1:9".into()),
        ));
        let gpu = InferGpuTransport { infer, vram: Arc::clone(&vram), settings: Arc::clone(&settings) };
        let info = gpu.vram_info();
        assert_eq!(info["policy"], vram.worker_policy(&settings));
        for key in ["tier", "te_on_cpu", "low_vram", "stepped_down"] {
            assert!(info["policy"].get(key).is_some(), "{key}: {info}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
