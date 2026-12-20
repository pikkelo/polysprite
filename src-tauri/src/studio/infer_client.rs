//! Client + lazy subprocess lifecycle manager for `polysprite.exe --infer-worker`.
//!
//! All GPU inference (Anima `sd.cpp` Vulkan/Metal, PixelTAE-2x, MV-Paint V9, Hunyuan3D ONNX/WebGPU)
//! and fused Rust 3D raster/bake operations flow through this single serialized client.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::vram::MemoryPolicy;
use super::settings::SettingsStore;

/// The error of a worker call stopped by its own call's cancel token (jobs::CallCancel).
pub const CALL_CANCELLED: &str = "Stopped.";

pub struct InferClient {
    http: reqwest::Client,
    settings: Arc<SettingsStore>,
    vram: Arc<MemoryPolicy>,
    inner: Mutex<WorkerSlot>,
    /// One caller at a time finds or starts the worker, so two first GPU requests can't start two
    /// workers, and nobody is handed a worker that isn't answering yet (RB-33).
    starting: tokio::sync::Mutex<()>,
}

struct WorkerSlot {
    /// The configured remote worker: never forgotten; while it doesn't answer a local worker stands in.
    fixed_url: Option<String>,
    fixed_token: Option<String>,
    /// Failed probes in a row, and when the next probe may run (backoff, so a dead remote worker doesn't
    /// cost every request its probe timeout).
    fixed_failures: u32,
    fixed_retry_at: Option<Instant>,
    /// The worker requests go to (the remote worker or the local child) and its Bearer token.
    url: Option<String>,
    token: Option<String>,
    child: Option<Child>,
    child_url: Option<String>,
    child_token: Option<String>,
    spawned_tier: Option<u32>,
    spawned_models_dir: Option<PathBuf>,
    last_run: Value,
    active_stage: String,
    /// A stage the studio runs itself (layout render, bake), shown while the worker is idle.
    cpu_stage: Option<(String, Instant)>,
}

/// Fill `buf` with 32 cryptographically random bytes from the OS CSPRNG, falling back to a
/// SHA-256 hash of system time + PID + monotonic counter only if the OS call fails.
fn os_random_32() -> [u8; 32] {
    let mut buf = [0u8; 32];
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut std::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            return buf;
        }
    }
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            if f.read_exact(&mut buf).is_ok() {
                return buf;
            }
        }
    }
    // Fallback only if OS CSPRNG call fails.
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};
    static FALLBACK_SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut h = Sha256::new();
    h.update(nanos.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update(FALLBACK_SEQ.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let digest = h.finalize();
    buf.copy_from_slice(&digest[..32]);
    buf
}

/// Generate a 256-bit (64 lowercase hex char) Bearer token for authenticating `--infer-worker`.
pub fn generate_worker_token() -> String {
    let bytes = os_random_32();
    let mut hex = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for b in bytes {
        hex.push(HEX[(b >> 4) as usize] as char);
        hex.push(HEX[(b & 0x0f) as usize] as char);
    }
    hex
}

const DPAPI_PREFIX: &str = "dpapi:";

#[cfg(windows)]
#[repr(C)]
struct CryptoApiBlob {
    cb_data: u32,
    pb_data: *mut u8,
}

#[cfg(windows)]
const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x1;

#[cfg(windows)]
#[link(name = "crypt32")]
extern "system" {
    fn CryptUnprotectData(
        p_data_in: *const CryptoApiBlob,
        ppsz_data_descr: *mut *mut u16,
        p_optional_entropy: *const CryptoApiBlob,
        pv_reserved: *mut std::ffi::c_void,
        p_prompt_struct: *mut std::ffi::c_void,
        dw_flags: u32,
        p_data_out: *mut CryptoApiBlob,
    ) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LocalFree(h_mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
}

/// Decode a secret value stored in `secrets.json`.
/// On Windows, `"dpapi:<base64>"` values are decrypted via Win32 DPAPI (`CRYPTPROTECT_UI_FORBIDDEN`).
/// On non-Windows or on decode/decrypt failure, `"dpapi:"` values return `None` so ciphertext is
/// never sent as a Bearer token. Plaintext values pass through trimmed.
fn unprotect_secret_value(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if let Some(b64) = raw.strip_prefix(DPAPI_PREFIX) {
        #[cfg(windows)]
        {
            use base64::Engine as _;
            let encrypted = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .ok()?;
            if encrypted.is_empty() {
                return None;
            }
            let data_in = CryptoApiBlob {
                cb_data: u32::try_from(encrypted.len()).ok()?,
                pb_data: encrypted.as_ptr() as *mut u8,
            };
            let mut data_out = CryptoApiBlob {
                cb_data: 0,
                pb_data: std::ptr::null_mut(),
            };
            let ok = unsafe {
                CryptUnprotectData(
                    &data_in,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    CRYPTPROTECT_UI_FORBIDDEN,
                    &mut data_out,
                )
            };
            if ok == 0 {
                return None;
            }
            let bytes = if data_out.cb_data > 0 && !data_out.pb_data.is_null() {
                unsafe { std::slice::from_raw_parts(data_out.pb_data, data_out.cb_data as usize) }
                    .to_vec()
            } else {
                Vec::new()
            };
            if !data_out.pb_data.is_null() {
                unsafe {
                    LocalFree(data_out.pb_data as *mut std::ffi::c_void);
                }
            }
            let plain = String::from_utf8(bytes).ok()?;
            let trimmed = plain.trim().to_string();
            return if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            };
        }
        #[cfg(not(windows))]
        {
            let _ = b64;
            return None;
        }
    }
    if raw.is_empty() {
        None
    } else {
        Some(raw.to_string())
    }
}

/// Load a pre-configured worker token for `fixed_url`.
/// Gives `POLYSPRITE_WORKER_TOKEN` precedence over `<data_dir>/secrets.json["remote_worker_token"]`
/// so local workers launched with an env token are never shadowed by a saved remote token.
/// Returns `None` when unset so local `StandInWorker` tests without tokens continue to work unchanged.
fn load_fixed_worker_token_with_env(data_dir: &Path, env_token: Option<&str>) -> Option<String> {
    if let Some(tok) = env_token.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return Some(tok.to_string());
    }
    let secrets_path = data_dir.join("secrets.json");
    if let Ok(txt) = std::fs::read_to_string(&secrets_path) {
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            if let Some(tok) = v
                .get("remote_worker_token")
                .and_then(|x| x.as_str())
                .and_then(unprotect_secret_value)
            {
                return Some(tok);
            }
        }
    }
    None
}

fn load_fixed_worker_token(data_dir: &Path) -> Option<String> {
    let env_tok = std::env::var("POLYSPRITE_WORKER_TOKEN").ok();
    load_fixed_worker_token_with_env(data_dir, env_tok.as_deref())
}

/// Shows a studio-side stage (no GPU worker job) in `/progress` until dropped.
pub struct CpuStageGuard<'a>(&'a InferClient);

impl Drop for CpuStageGuard<'_> {
    fn drop(&mut self) {
        self.0.inner.lock().unwrap().cpu_stage = None;
    }
}

impl Drop for WorkerSlot {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Strip display/overlay Vulkan layers (Gamescope WSI, Steam Overlay, MangoHud, Fossilize)
/// and `LD_PRELOAD` from headless `--infer-worker` compute subprocesses on Linux/SteamOS.
/// Without this, Steam Gaming Mode injects `VkLayer_FROG_gamescope_wsi` into `sd.cpp`
/// compute-only Vulkan queues and triggers a `vkroots` assertion crash.
pub fn configure_headless_vulkan_env(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        cmd.env_remove("LD_PRELOAD")
            .env_remove("ENABLE_GAMESCOPE_WSI")
            .env("DISABLE_GAMESCOPE_WSI", "1")
            .env("DISABLE_MANGOHUD", "1")
            .env("DISABLE_VK_LAYER_VALVE_steam_overlay_1", "1")
            .env("DISABLE_VK_LAYER_VALVE_steam_fossilize_1", "1")
            .env("DISABLE_LAYER_MESA_ANTI_LAG", "1");
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cmd;
    }
}

impl InferClient {
    pub fn new(
        http: reqwest::Client,
        settings: Arc<SettingsStore>,
        vram: Arc<MemoryPolicy>,
        fixed_url: Option<String>,
    ) -> Self {
        let fixed_url = fixed_url
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let initial_token = if fixed_url.is_some() {
            load_fixed_worker_token(&settings.paths.data_dir)
        } else {
            None
        };
        Self {
            http,
            settings,
            vram,
            inner: Mutex::new(WorkerSlot {
                fixed_url: fixed_url.clone(),
                fixed_token: initial_token.clone(),
                fixed_failures: 0,
                fixed_retry_at: None,
                url: fixed_url,
                token: initial_token,
                child: None,
                child_url: None,
                child_token: None,
                spawned_tier: None,
                spawned_models_dir: None,
                last_run: Value::Null,
                active_stage: String::new(),
                cpu_stage: None,
            }),
            starting: tokio::sync::Mutex::new(()),
        }
    }

    fn authed(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let tok = self.inner.lock().unwrap().token.clone();
        match tok {
            Some(ref t) if !t.is_empty() => rb.header("Authorization", format!("Bearer {}", t)),
            _ => rb,
        }
    }

    async fn sync_live_config(&self, url: &str, tier: u32, models_dir: &Path) {
        let body = json!({
            "tier_gb": tier,
            "models_root": models_dir.to_string_lossy(),
        });
        if let Ok(resp) = self
            .authed(self.http.post(format!("{}/config", url)))
            .timeout(Duration::from_secs(2))
            .json(&body)
            .send()
            .await
        {
            if resp.status().is_success() {
                let mut g = self.inner.lock().unwrap();
                g.spawned_tier = Some(tier);
                g.spawned_models_dir = Some(models_dir.to_path_buf());
            }
        }
    }

    /// The remote worker's URL when it answers `/health` (three tries, 2 s each). After failures it is
    /// probed again only once its backoff has passed; it is never dropped from the configuration.
    async fn probe_fixed_url(&self) -> Option<String> {
        let (fixed, token) = {
            let g = self.inner.lock().unwrap();
            let fixed = g.fixed_url.clone()?;
            if g.fixed_retry_at.is_some_and(|at| Instant::now() < at) {
                return None;
            }
            (fixed, g.fixed_token.clone())
        };
        for attempt in 0..FIXED_PROBE_TRIES {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(250 << attempt)).await;
            }
            let mut rb = self.http.get(format!("{}/health", fixed)).timeout(Duration::from_secs(2));
            if let Some(t) = token.as_deref().filter(|t| !t.is_empty()) {
                rb = rb.header("Authorization", format!("Bearer {}", t));
            }
            if let Ok(r) = rb.send().await {
                if r.status().is_success() {
                    if let Ok(v) = r.json::<Value>().await {
                        self.vram.update_from_worker(&v);
                    }
                    let mut g = self.inner.lock().unwrap();
                    g.fixed_failures = 0;
                    g.fixed_retry_at = None;
                    g.url = Some(fixed.clone());
                    g.token = token;
                    return Some(fixed);
                }
            }
        }
        let mut g = self.inner.lock().unwrap();
        g.fixed_failures = g.fixed_failures.saturating_add(1);
        let wait = fixed_backoff(g.fixed_failures);
        g.fixed_retry_at = Some(Instant::now() + wait);
        if let Some(log) = super::enginelog::global() {
            log.file_line(
                "err",
                &format!("[WORKER] the remote GPU worker isn't answering; a local worker stands in (retry in {} s)", wait.as_secs()),
            );
        }
        None
    }

    /// Return the base URL of a running `--infer-worker`, spawning a child instance on demand if needed.
    pub async fn ensure_worker(&self) -> Result<String, String> {
        let _starting = self.starting.lock().await;
        if let Some(u) = self.probe_fixed_url().await {
            return Ok(u);
        }

        let cur_tier = self.vram.tier_gb(&self.settings);
        let cur_models_dir = self.settings.models_dir();

        let (existing, needs_config_sync) = {
            let mut g = self.inner.lock().unwrap();
            if let Some(ref mut child) = g.child {
                if let Ok(Some(_)) = child.try_wait() {
                    clear_child(&mut g);
                }
            }
            // Requests go to the local worker (if one runs) until the remote one answers again.
            g.url = g.child_url.clone();
            g.token = g.child_token.clone();
            let sync = g.child.is_some()
                && (g.spawned_tier != Some(cur_tier)
                    || g.spawned_models_dir.as_deref() != Some(cur_models_dir.as_path()));
            (g.url.clone(), sync)
        };
        if let Some(u) = existing {
            if needs_config_sync {
                self.sync_live_config(&u, cur_tier, &cur_models_dir).await;
            }
            return Ok(u);
        }

        // Spawn self with `--infer-worker --port <ephemeral>` and a fresh 256-bit Bearer token.
        let port = pick_free_port()?;
        let tok = generate_worker_token();
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {}", e))?;
        let mut cmd = Command::new(&exe);
        cmd.args(["--infer-worker", "--port", &port.to_string()])
            .args(["--parent-pid", &std::process::id().to_string()])
            .env("POLYSPRITE_WORKER_TIER", cur_tier.to_string())
            .env("POLYSPRITE_WORKER_TOKEN", &tok)
            .env("POLYSPRITE_MODELS_ROOT", &cur_models_dir)
            .current_dir(&self.settings.paths.root_dir)
            .stdin(Stdio::null());
        if std::env::var_os("POLYSPRITE_DATA_DIR").is_none() {
            cmd.env("POLYSPRITE_DATA_DIR", &self.settings.paths.data_dir);
        }
        configure_headless_vulkan_env(&mut cmd);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed spawning --infer-worker ({}): {}", exe.display(), e))?;
        let url = format!("http://127.0.0.1:{}", port);

        {
            let mut g = self.inner.lock().unwrap();
            g.child = Some(child);
            g.child_url = Some(url.clone());
            g.child_token = Some(tok.clone());
            g.url = Some(url.clone());
            g.token = Some(tok);
            g.spawned_tier = Some(cur_tier);
            g.spawned_models_dir = Some(cur_models_dir.clone());
        }

        // Wait up to 20s for /health; a worker that dies on the way is reported at once
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(r) = self.authed(self.http.get(format!("{}/health", url))).send().await {
                if r.status().is_success() {
                    if let Ok(v) = r.json::<Value>().await {
                        self.vram.update_from_worker(&v);
                    }
                    // If worker's live GPU VRAM probe resolved a different tier than initial guess, forward it now.
                    let resolved_tier = self.vram.tier_gb(&self.settings);
                    if resolved_tier != cur_tier {
                        self.sync_live_config(&url, resolved_tier, &cur_models_dir).await;
                    }
                    return Ok(url);
                }
            }
            let exited = {
                let mut g = self.inner.lock().unwrap();
                g.child.as_mut().and_then(|c| c.try_wait().ok().flatten())
            };
            if exited.is_some() {
                let why = self
                    .worker_exit_note()
                    .await
                    .unwrap_or_else(|| "the GPU worker stopped while starting".to_string());
                return Err(why);
            }
            if Instant::now() >= deadline {
                // don't leave a half-started worker holding the slot (and maybe VRAM)
                let mut g = self.inner.lock().unwrap();
                if let Some(mut c) = g.child.take() {
                    let _ = c.kill();
                }
                clear_child(&mut g);
                return Err("The GPU worker didn't start within 20 s.".to_string());
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
    }

    pub fn last_run(&self) -> Value {
        self.inner.lock().unwrap().last_run.clone()
    }

    pub fn set_active_stage(&self, stage: &str) {
        self.inner.lock().unwrap().active_stage = stage.to_string();
    }

    /// Reports `stage` (e.g. "bake_texture") in `/progress` while it runs on the studio side.
    pub fn cpu_stage(&self, stage: &str) -> CpuStageGuard<'_> {
        self.inner.lock().unwrap().cpu_stage = Some((stage.to_string(), Instant::now()));
        CpuStageGuard(self)
    }

    fn cpu_stage_progress(&self) -> Option<Value> {
        let g = self.inner.lock().unwrap();
        let (stage, t0) = g.cpu_stage.as_ref()?;
        Some(json!({
            "running": true,
            "active": true,
            "stage": stage,
            "detail": "",
            "step": 0,
            "total": 0,
            "fraction": null,
            "elapsed": t0.elapsed().as_secs_f64(),
        }))
    }

    pub fn active_stage(&self) -> String {
        self.inner.lock().unwrap().active_stage.clone()
    }

    pub fn is_busy(&self) -> bool {
        if !self.active_stage().is_empty() {
            return true;
        }
        super::jobs::gpu_lock().try_lock().is_err()
    }

    pub async fn health(&self) -> Value {
        let url = {
            let g = self.inner.lock().unwrap();
            g.url.clone()
        };
        if let Some(u) = url {
            if let Ok(r) = self.authed(self.http.get(format!("{}/health", u))).send().await {
                if let Ok(v) = r.json::<Value>().await {
                    self.vram.update_from_worker(&v);
                    return v;
                }
            }
        }
        json!({"ok": true, "worker_started": false, "backend": "sdcpp-vulkan-rust"})
    }

    pub async fn progress(&self) -> Value {
        let url = {
            let g = self.inner.lock().unwrap();
            g.url.clone()
        };
        if let Some(u) = url {
            if let Ok(r) = self
                .authed(self.http.get(format!("{}/progress", u)))
                .timeout(Duration::from_secs(1))
                .send()
                .await
            {
                if let Ok(v) = r.json::<Value>().await {
                    let worker_busy = v.get("running").and_then(|x| x.as_bool()).unwrap_or(false);
                    if !worker_busy {
                        if let Some(c) = self.cpu_stage_progress() {
                            return c;
                        }
                        let stage = self.active_stage();
                        if !stage.is_empty() {
                            return json!({
                                "running": true,
                                "active": true,
                                "stage": stage,
                                "detail": "",
                                "step": 0,
                                "total": 0,
                                "fraction": 0.0,
                                "elapsed": 0.0,
                            });
                        }
                    }
                    return v;
                }
            }
        }
        if let Some(c) = self.cpu_stage_progress() {
            return c;
        }
        let stage = self.active_stage();
        let running = !stage.is_empty();
        json!({
            "running": running,
            "active": running,
            "stage": stage,
            "detail": "",
            "step": 0,
            "total": 0,
            "fraction": 0.0,
            "elapsed": 0.0,
        })
    }

    pub async fn progress_preview(&self) -> Value {
        let url = {
            let g = self.inner.lock().unwrap();
            g.url.clone()
        };
        if let Some(u) = url {
            if let Ok(r) = self
                .authed(self.http.get(format!("{}/progress/preview", u)))
                .timeout(Duration::from_secs(1))
                .send()
                .await
            {
                if let Ok(v) = r.json::<Value>().await {
                    return v;
                }
            }
        }
        json!({
            "step": 0,
            "image_b64": Value::Null,
        })
    }

    pub async fn interrupt(&self) -> Value {
        let url = {
            let g = self.inner.lock().unwrap();
            g.url.clone()
        };
        if let Some(u) = url {
            let _ = self.authed(self.http.post(format!("{}/cancel", u))).send().await;
        }
        json!({"ok": true, "interrupted": true})
    }

    pub async fn unload_with_status(&self) -> Result<Vec<String>, (u16, String)> {
        if self.is_busy() {
            return Err((409, "Cannot unload while a GPU task is running.".to_string()));
        }
        self.unload_held().await
    }

    /// Unload models from the worker when the caller already holds `jobs::gpu_lock()` (`gpu.lease`).
    pub async fn unload_held(&self) -> Result<Vec<String>, (u16, String)> {
        let url = {
            let g = self.inner.lock().unwrap();
            g.url.clone()
        };
        if let Some(u) = url {
            if let Ok(resp) = self.authed(self.http.post(format!("{}/unload", u))).send().await {
                if resp.status().as_u16() == 409 {
                    return Err((409, "Cannot unload while a GPU task is running.".to_string()));
                }
                if resp.status().is_success() {
                    self.vram.refresh_after_unload();
                }
                if let Ok(v) = resp.json::<Value>().await {
                    let freed: Vec<String> = v
                        .get("freed")
                        .and_then(|f| f.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default();
                    return Ok(freed);
                }
            }
        }
        Ok(Vec::new())
    }

    pub async fn unload(&self) -> Value {
        match self.unload_with_status().await {
            Ok(freed) => json!({"ok": true, "status": "unloaded", "unloaded": true, "freed": freed}),
            Err((_, msg)) => json!({"ok": false, "busy": true, "detail": msg}),
        }
    }

    /// After a failed request: if the worker process has exited, say how (and log it), so a crash
    /// isn't reported as a bare connection error. Waits up to 1 s for the exit to register.
    async fn worker_exit_note(&self) -> Option<String> {
        for _ in 0..10 {
            let exited = {
                let mut g = self.inner.lock().unwrap();
                let status = g.child.as_mut().and_then(|c| c.try_wait().ok().flatten());
                if status.is_some() {
                    clear_child(&mut g);
                }
                status
            };
            if let Some(status) = exited {
                let note = format!("the GPU worker stopped ({})", describe_exit(status));
                if let Some(log) = super::enginelog::global() {
                    log.file_line("err", &format!("[WORKER] {}", note));
                }
                return Some(note);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        None
    }


    /// Names the job the work is for, which its step previews carry back.
    fn job_post(&self, url: &str) -> reqwest::RequestBuilder {
        self.authed(self.http.post(url))
            .header("X-Polysprite-Job", super::kernel_host::preview_job_id().unwrap_or_default())
    }

    /// `post_json` for a caller that already holds the GPU turn (such as the kernel host):
    /// it doesn't take the lock again. Stop for one call still interrupts it.
    pub async fn post_json_held(&self, endpoint: &str, body: &Value) -> Result<Value, (u16, String)> {
        let cancel = super::jobs::current_call_cancel();
        if cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Ok(json!({"ok": true, "interrupted": true, "elapsed_s": 0.0}));
        }
        let base = self.ensure_worker().await.map_err(|message| (500, message))?;
        let url = format!("{}{}", base, endpoint);
        let t0 = Instant::now();
        let work = async {
            let resp = match self.job_post(&url).json(body).send().await {
                Ok(r) => r,
                Err(e) => {
                    let why = self.worker_exit_note().await.unwrap_or_else(|| e.to_string());
                    return Err((500, format!("worker POST {}: {}", endpoint, why)));
                }
            };
            let status = resp.status();
            match resp.text().await {
                Ok(t) => Ok((status, t)),
                Err(e) => {
                    let why = self.worker_exit_note().await.unwrap_or_else(|| e.to_string());
                    Err((500, format!("worker read {}: {}", endpoint, why)))
                }
            }
        };
        tokio::pin!(work);
        let (status, text) = match &cancel {
            // This call holds the GPU, so the worker is running it: interrupt the worker and take
            // its (interrupted) answer, as Stop does.
            Some(c) => tokio::select! {
                r = &mut work => r?,
                _ = c.cancelled() => {
                    let _ = self.interrupt().await;
                    work.await?
                }
            },
            None => work.await?,
        };
        let val: Value = serde_json::from_str(&text)
            .unwrap_or_else(|_| json!({"error": text}));
        if !status.is_success() {
            let msg = val
                .get("error")
                .or_else(|| val.get("detail"))
                .and_then(|v| v.as_str())
                .unwrap_or(&text)
                .to_string();
            return Err((status.as_u16(), msg));
        }
        let elapsed_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        {
            let mut g = self.inner.lock().unwrap();
            g.last_run = json!({
                "endpoint": endpoint,
                "elapsed_s": elapsed_s,
                "result": val,
            });
        }
        Ok(val)
    }

    /// Raw streaming `POST` for callers holding the GPU turn (e.g. `POST /llm/generate` with `stream: true`).
    pub async fn post_raw_held(&self, endpoint: &str, body: &Value) -> Result<reqwest::Response, String> {
        let base = self.ensure_worker().await?;
        let url = format!("{}{}", base, endpoint);
        match self.job_post(&url).json(body).send().await {
            Ok(r) => Ok(r),
            Err(e) => {
                let why = self.worker_exit_note().await.unwrap_or_else(|| e.to_string());
                Err(format!("worker POST {}: {}", endpoint, why))
            }
        }
    }
}

/// How a worker process ended, for the log: the exit code, with the Windows crash codes named.
fn describe_exit(status: std::process::ExitStatus) -> String {
    let Some(code) = status.code() else {
        return format!("{}", status); // a Unix signal
    };
    let hex = code as u32;
    let name = match hex {
        0xC000_0005 => " access violation",
        0xC000_0409 => " fail-fast / abort",
        0xC000_00FD => " stack overflow",
        0xC000_0017 | 0xC000_009A => " out of memory",
        0xE06D_7363 => " unhandled C++ exception",
        3 => " abort",
        _ => "",
    };
    if hex >= 0x8000_0000 {
        format!("exit code {:#010X}{}", hex, name)
    } else {
        format!("exit code {}{}", code, name)
    }
}

const FIXED_PROBE_TRIES: u32 = 3;

/// How long a remote worker that failed `failures` probes in a row is left alone: 5 s, doubling, at most 60 s.
fn fixed_backoff(failures: u32) -> Duration {
    Duration::from_secs((5u64 << failures.saturating_sub(1).min(4)).min(60))
}

/// Forget the local worker process (it exited or was stopped); requests to it stop too.
fn clear_child(g: &mut WorkerSlot) {
    g.child = None;
    if g.url.is_some() && g.url == g.child_url {
        g.url = None;
        g.token = None;
    }
    g.child_url = None;
    g.child_token = None;
    g.spawned_tier = None;
    g.spawned_models_dir = None;
}

fn pick_free_port() -> Result<u16, String> {
    let l = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind ephemeral: {}", e))?;
    l.local_addr()
        .map(|a| a.port())
        .map_err(|e| format!("local_addr: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_token_is_64_hex_and_unique() {
        let a = generate_worker_token();
        let b = generate_worker_token();
        assert_eq!(a.len(), 64);
        assert_eq!(b.len(), 64);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn fixed_token_reads_secrets_json() {
        let dir = std::env::temp_dir().join(format!(
            "polysprite_secrets_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("secrets.json"),
            r#"{"remote_worker_token": "tok-from-secrets-123"}"#,
        )
        .unwrap();
        assert_eq!(
            load_fixed_worker_token_with_env(&dir, None).as_deref(),
            Some("tok-from-secrets-123")
        );
        // POLYSPRITE_WORKER_TOKEN takes precedence over secrets.json["remote_worker_token"].
        assert_eq!(
            load_fixed_worker_token_with_env(&dir, Some("tok-from-env-local")).as_deref(),
            Some("tok-from-env-local")
        );
        assert_eq!(
            load_fixed_worker_token_with_env(&dir, Some("   ")).as_deref(),
            Some("tok-from-secrets-123")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_dpapi_value_returns_none() {
        assert_eq!(unprotect_secret_value("dpapi:"), None);
        assert_eq!(unprotect_secret_value("dpapi:!!!not-base64!!!"), None);
        assert_eq!(unprotect_secret_value("dpapi:YWJjZGVm"), None);
        assert_eq!(unprotect_secret_value("  dpapi:YWJjZGVm  "), None);
        assert_eq!(unprotect_secret_value("   "), None);
        assert_eq!(
            unprotect_secret_value("  plain-token-1  ").as_deref(),
            Some("plain-token-1")
        );

        let dir = std::env::temp_dir().join(format!(
            "polysprite_secrets_bad_dpapi_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("secrets.json"),
            r#"{"remote_worker_token": "dpapi:YWJjZGVm"}"#,
        )
        .unwrap();
        let loaded = load_fixed_worker_token(&dir);
        assert_ne!(loaded.as_deref(), Some("dpapi:YWJjZGVm"));
        if std::env::var_os("POLYSPRITE_WORKER_TOKEN").is_none() {
            assert_eq!(loaded, None);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn fixed_token_decrypts_dpapi_from_secrets_json() {
        use base64::Engine as _;

        #[link(name = "crypt32")]
        extern "system" {
            fn CryptProtectData(
                p_data_in: *const CryptoApiBlob,
                sz_data_descr: *const u16,
                p_optional_entropy: *const CryptoApiBlob,
                pv_reserved: *mut std::ffi::c_void,
                p_prompt_struct: *mut std::ffi::c_void,
                dw_flags: u32,
                p_data_out: *mut CryptoApiBlob,
            ) -> i32;
        }

        let secret = "tok-dpapi-secret-9876";
        let data_in = CryptoApiBlob {
            cb_data: secret.len() as u32,
            pb_data: secret.as_ptr() as *mut u8,
        };
        let mut data_out = CryptoApiBlob {
            cb_data: 0,
            pb_data: std::ptr::null_mut(),
        };
        let ok = unsafe {
            CryptProtectData(
                &data_in,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut data_out,
            )
        };
        assert_ne!(ok, 0, "CryptProtectData failed");
        let protected =
            unsafe { std::slice::from_raw_parts(data_out.pb_data, data_out.cb_data as usize) }
                .to_vec();
        unsafe {
            LocalFree(data_out.pb_data as *mut std::ffi::c_void);
        }
        let encoded = format!(
            "dpapi:{}",
            base64::engine::general_purpose::STANDARD.encode(&protected)
        );
        assert!(!encoded.contains(secret));

        let dir = std::env::temp_dir().join(format!(
            "polysprite_secrets_dpapi_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("secrets.json"),
            serde_json::to_string(&json!({"remote_worker_token": encoded})).unwrap(),
        )
        .unwrap();
        assert_eq!(
            load_fixed_worker_token(&dir).as_deref(),
            Some(secret)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remote_worker_backoff_grows_to_a_minute() {
        let secs: Vec<u64> = (1..=7).map(|f| fixed_backoff(f).as_secs()).collect();
        assert_eq!(secs, [5, 10, 20, 40, 60, 60, 60]);
    }

    #[tokio::test]
    async fn a_dead_remote_worker_is_kept_and_retried_after_its_backoff() {
        let dead_port = pick_free_port().expect("ephemeral port");
        let dir = std::env::temp_dir().join(format!(
            "polysprite_dead_fixed_url_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let paths = super::super::settings::AppPaths::discover(dir.clone());
        let settings = Arc::new(SettingsStore::new(paths));
        let vram = Arc::new(MemoryPolicy::new());
        let fixed = format!("http://127.0.0.1:{}", dead_port);
        let client = InferClient::new(reqwest::Client::new(), settings, vram, Some(fixed.clone()));
        assert_eq!(client.probe_fixed_url().await, None);
        {
            let mut slot = client.inner.lock().unwrap();
            assert_eq!(slot.fixed_url.as_deref(), Some(fixed.as_str()));
            assert_eq!(slot.fixed_failures, 1);
            assert!(slot.fixed_retry_at.is_some_and(|at| at > Instant::now()));
            // While the backoff runs no probe is made (it returns at once).
            slot.fixed_failures = 3;
        }
        let t0 = Instant::now();
        assert_eq!(client.probe_fixed_url().await, None);
        assert!(t0.elapsed() < Duration::from_millis(200));
        assert_eq!(client.inner.lock().unwrap().fixed_failures, 3);
        // Once it has passed, the remote worker is probed again.
        client.inner.lock().unwrap().fixed_retry_at = Some(Instant::now());
        assert_eq!(client.probe_fixed_url().await, None);
        assert_eq!(client.inner.lock().unwrap().fixed_failures, 4);

        // A local worker that exits leaves no stale URL behind; the remote one stays configured.
        let mut slot = client.inner.lock().unwrap();
        slot.child_url = Some("http://127.0.0.1:1".into());
        slot.child_token = Some("tok".into());
        slot.url = slot.child_url.clone();
        slot.token = slot.child_token.clone();
        clear_child(&mut slot);
        assert_eq!((slot.url.as_deref(), slot.token.as_deref(), slot.child_url.as_deref()), (None, None, None));
        assert_eq!(slot.fixed_url.as_deref(), Some(fixed.as_str()));
        drop(slot);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
