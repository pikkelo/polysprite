//! GPU memory tier policy (`auto` / `8` / `12` / `16` / `24`), OOM step-down ladder,
//! memory event ring, and host/worker VRAM tracking (`/status` & `/gpu/*` payloads).

use std::collections::{BTreeMap, VecDeque};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use polysprite_studio_kernel::settings::{SettingSpec, SettingsManager};
use serde::Serialize;
use serde_json::{json, Value};

use super::settings::{is_steam_deck, SettingsStore};

pub const SETTING_KEY: &str = "gpu_memory_tier";
pub const CHOICES: &[&str] = &["auto", "8", "12", "16", "24"];

#[derive(Clone, Debug, Serialize)]
pub struct PolicySnapshot {
    pub setting: String,
    pub env_override: Option<String>,
    pub tier: String,
    pub label: String,
    pub auto: bool,
    pub detected_gb: Option<f64>,
    pub auto_tier: String,
    pub cap_gb: Option<f64>,
    pub te_on_cpu: bool,
    pub vae_tiled: bool,
    pub keep_resident: bool,
    pub stepped_down: bool,
    pub step_reason: String,
    pub resident: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct LoadedEngineInfo {
    pub vram_mb: Option<f64>,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct VramSnapshot {
    pub allocated_mb: f64,
    pub reserved_mb: f64,
    pub max_allocated_mb: f64,
    pub max_reserved_mb: f64,
    pub session_peak_mb: f64,
    pub session_peak_reserved_mb: f64,
    pub cap_mb: Option<f64>,
    pub total_mb: Option<f64>,
    pub used_mb: Option<f64>,
    pub free_mb: Option<f64>,
    pub source: String,
    pub time: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuVramResponse {
    #[serde(flatten)]
    pub vram: VramSnapshot,
    pub tier: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuVramResetResponse {
    pub ok: bool,
    #[serde(flatten)]
    pub vram: VramSnapshot,
}

#[derive(Clone, Debug, Serialize)]
pub struct TierChoice {
    pub value: String,
    pub label: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuMemoryInfo {
    #[serde(flatten)]
    pub policy: PolicySnapshot,
    pub detected: bool,
    pub device_name: String,
    pub choices: Vec<TierChoice>,
    pub vram: VramSnapshot,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemoryEvent {
    pub id: u64,
    pub t: f64,
    pub kind: String,
    pub text: String,
    pub level: String,
    pub toast: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ResidencyMap {
    pub anima: String,
    #[serde(rename = "3d")]
    pub shape_3d: String,
    pub paint: String,
}

impl Default for ResidencyMap {
    fn default() -> Self {
        Self {
            anima: "disk".to_string(),
            shape_3d: "disk".to_string(),
            paint: "disk".to_string(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuStatusResponse {
    pub ok: bool,
    pub runtime: String,
    pub loaded: Vec<String>,
    pub loaded_engines: BTreeMap<String, LoadedEngineInfo>,
    pub repose_backend: String,
    pub vram_allocated_mb: f64,
    pub vram_reserved_mb: f64,
    pub tier: PolicySnapshot,
    pub vram: VramSnapshot,
    pub residency: ResidencyMap,
    pub prefetch: Option<Value>,
    pub memory_events: Vec<MemoryEvent>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuHintResponse {
    pub event: String,
    pub state: String,
    pub reason: String,
}

fn tier_label(tier: &str) -> &'static str {
    match tier {
        "auto" => "Auto",
        "8" => "8 GB",
        "12" => "12 GB",
        "16" => "16 GB",
        "24" => "24 GB+",
        _ => "Auto",
    }
}

fn nominal_gb(tier: &str) -> f64 {
    match tier {
        "8" => 8.0,
        "12" => 12.0,
        "16" => 16.0,
        _ => 24.0,
    }
}

fn reserve_gb(tier: &str) -> f64 {
    match tier {
        "8" => 1.0,
        "12" => 1.0,
        "16" => 1.2,
        _ => 1.5,
    }
}

fn resident_note(tier: &str) -> &'static str {
    match tier {
        "8" => "only the active model is on the GPU; text encoder on CPU, tiled decode, MV-Paint defaults to 512px",
        "12" => "only the active model is on the GPU; Anima handles both gen and MV-Paint, others wait in RAM (~1 s)",
        "16" => "Anima (gen + MV-Paint) stays on the GPU; shape and optional external painters swap in from RAM",
        _ => "Anima (gen + MV-Paint), shape, and optional external painter all stay on the GPU",
    }
}

/// Normalize user/env/config tier values (`"8gb"`, `"24+"`, `"low"`, `8`, etc.) to canonical choice.
pub fn normalize_tier_choice(raw: &str) -> Option<&'static str> {
    let cleaned = raw
        .trim()
        .to_ascii_lowercase()
        .replace("gb", "")
        .trim_end_matches('+')
        .trim()
        .to_string();
    match cleaned.as_str() {
        "auto" => Some("auto"),
        "8" | "low" => Some("8"),
        "12" | "medium" => Some("12"),
        "16" | "high" => Some("16"),
        "24" => Some("24"),
        _ => None,
    }
}

pub fn worker_policy_json(pol: &PolicySnapshot) -> serde_json::Value {
    serde_json::json!({
        "tier": pol.tier,
        "te_on_cpu": pol.te_on_cpu,
        "low_vram": pol.vae_tiled,
        "stepped_down": pol.stepped_down,
    })
}

pub fn tier_for_card(total_gb: Option<f64>) -> &'static str {
    let Some(gb) = total_gb else {
        return if is_steam_deck() { "8" } else { "24" };
    };
    if gb <= 0.0 || !gb.is_finite() {
        return if is_steam_deck() { "8" } else { "24" };
    }
    let usable = gb - 1.0;
    if usable >= 21.0 {
        "24"
    } else if usable >= 14.0 {
        "16"
    } else if usable >= 10.0 {
        "12"
    } else {
        "8"
    }
}

fn env_tier() -> Option<&'static str> {
    let v = std::env::var("POLYSPRITE_GPU_MEMORY_TIER").ok()?;
    normalize_tier_choice(&v)
}

fn env_cap_gb() -> Option<f64> {
    let v = std::env::var("POLYSPRITE_VRAM_CAP_GB").ok()?;
    let n: f64 = v.trim().parse().ok()?;
    if n > 0.0 && n.is_finite() {
        Some(n)
    } else {
        None
    }
}

fn env_flag(key: &str) -> bool {
    std::env::var(key)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

fn unix_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
        .unwrap_or(0.0)
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

struct PolicyInner {
    stepped_down_for: Option<String>,
    step_reason: String,
    probed: bool,
    total_gb: Option<f64>,
    free_mb: Option<f64>,
    vram_source: String,
    device_name: String,
    loaded_engines: BTreeMap<String, LoadedEngineInfo>,
    allocated_mb: f64,
    reserved_mb: f64,
    max_allocated_mb: f64,
    max_reserved_mb: f64,
    session_peak_mb: f64,
    session_peak_reserved_mb: f64,
    last_vram_poll: Option<Instant>,
    next_event_id: u64,
    events: VecDeque<MemoryEvent>,
}

impl Default for PolicyInner {
    fn default() -> Self {
        Self {
            stepped_down_for: None,
            step_reason: String::new(),
            probed: false,
            total_gb: None,
            free_mb: None,
            vram_source: "unknown".to_string(),
            device_name: String::new(),
            loaded_engines: BTreeMap::new(),
            allocated_mb: 0.0,
            reserved_mb: 0.0,
            max_allocated_mb: 0.0,
            max_reserved_mb: 0.0,
            session_peak_mb: 0.0,
            session_peak_reserved_mb: 0.0,
            last_vram_poll: None,
            next_event_id: 1,
            events: VecDeque::with_capacity(48),
        }
    }
}

pub struct MemoryPolicy {
    inner: Mutex<PolicyInner>,
    settings: OnceLock<Arc<SettingsManager>>,
}

impl MemoryPolicy {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(PolicyInner::default()),
            settings: OnceLock::new(),
        }
    }

    pub fn register_setting(&self, settings: &Arc<SettingsManager>, store: &SettingsStore) -> Result<(), String> {
        let mut spec = SettingSpec::kernel(
            SETTING_KEY, "enum", "GPU memory mode", json!(Self::saved_choice(store.get(SETTING_KEY))), false,
        );
        spec.choices = CHOICES.iter().map(|choice| json!(choice)).collect();
        settings.register_spec(spec).map_err(|e| e.message)?;
        self.settings.set(Arc::clone(settings)).map_err(|_| "GPU memory mode already registered".to_string())
    }

    fn tier_choice(value: &Value) -> Option<&'static str> {
        value.as_str().and_then(normalize_tier_choice)
            .or_else(|| value.as_u64().and_then(|n| normalize_tier_choice(&n.to_string())))
    }

    fn saved_choice(value: Option<Value>) -> &'static str {
        value.as_ref().and_then(Self::tier_choice).unwrap_or("auto")
    }

    fn build_policy(
        &self,
        choice: &str,
        total_gb: Option<f64>,
        stepped_down: bool,
        step_reason: &str,
    ) -> PolicySnapshot {
        let auto = choice == "auto";
        let auto_tier = tier_for_card(total_gb);
        let tier = if auto { auto_tier } else { choice };
        let mut cap_gb: Option<f64> = if tier == "24" {
            None
        } else {
            let size = match total_gb {
                Some(t) if t > 0.0 && auto => t,
                Some(t) if t > 0.0 => nominal_gb(tier).min(t),
                _ => nominal_gb(tier),
            };
            Some(round2((size - reserve_gb(tier)).max(1.0)))
        };
        if let Some(forced) = env_cap_gb() {
            cap_gb = Some(forced);
        }
        let low = tier == "8" || stepped_down;
        let te_on_cpu = low || env_flag("POLYSPRITE_ANIMA_TE_CPU");
        let vae_tiled = low || env_flag("POLYSPRITE_ANIMA_LOW_VRAM");
        let keep_resident = !low && matches!(tier, "16" | "24");

        PolicySnapshot {
            setting: choice.to_string(),
            env_override: env_tier().map(str::to_string),
            tier: tier.to_string(),
            label: tier_label(tier).to_string(),
            auto,
            detected_gb: total_gb.map(round1),
            auto_tier: auto_tier.to_string(),
            cap_gb,
            te_on_cpu,
            vae_tiled,
            keep_resident,
            stepped_down,
            step_reason: if stepped_down {
                step_reason.to_string()
            } else {
                String::new()
            },
            resident: resident_note(if low { "8" } else { tier }).to_string(),
        }
    }

    /// Detect physical GPU name & VRAM (once, cached; safe and fast, never panics).
    pub fn probe_gpu_if_needed(&self) {
        {
            let g = self.inner.lock().unwrap();
            if g.probed {
                return;
            }
        }
        let probed = detect_gpu_hardware();
        let mut g = self.inner.lock().unwrap();
        g.probed = true;
        if let Some((name, total_gb, used_mb, source)) = probed {
            if g.device_name.is_empty() && !name.is_empty() {
                g.device_name = name;
            }
            if g.total_gb.is_none() && total_gb > 0.0 {
                g.total_gb = Some(total_gb);
                g.free_mb = Some((total_gb * 1024.0 - used_mb).max(0.0));
                if g.vram_source == "unknown" {
                    g.vram_source = source.to_string();
                }
            }
            if used_mb > 0.0 && g.allocated_mb <= 0.0 {
                Self::record_vram_locked(&mut g, used_mb, used_mb);
            }
        }
    }

    /// Parse the resident engine map from `--infer-worker` `/health`.
    /// Reads the contract `loaded: { "<id>": { vram_mb, detail } }` object, falling back
    /// cleanly to top-level booleans when talking to stand-in workers.
    pub fn parse_loaded_from_health(health: &Value) -> BTreeMap<String, LoadedEngineInfo> {
        let mut out = BTreeMap::new();
        if let Some(map) = health.get("loaded").and_then(|v| v.as_object()) {
            for (id, entry) in map {
                let vram_mb = entry
                    .get("vram_mb")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(round1);
                let detail = entry
                    .get("detail")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                out.insert(id.clone(), LoadedEngineInfo { vram_mb, detail });
            }
            return out;
        }
        // Fallback for stand-in workers emitting only top-level booleans.
        for (flag, id) in [
            ("sd_loaded", "anima"),
            ("hy3d_loaded", "hy3d"),
            ("hy3d_paint_loaded", "hy3d_paint"),
            ("plugin_onnx_loaded", "onnx_plugin"),
            ("llm_loaded", "llm"),
        ] {
            if health.get(flag).and_then(|v| v.as_bool()).unwrap_or(false) {
                out.insert(
                    id.to_string(),
                    LoadedEngineInfo {
                        vram_mb: None,
                        detail: id.to_string(),
                    },
                );
            }
        }
        out
    }

    pub fn loaded_engines(&self) -> BTreeMap<String, LoadedEngineInfo> {
        self.inner.lock().unwrap().loaded_engines.clone()
    }

    /// Update detected GPU info, live dedicated VRAM counters, and resident engines from `--infer-worker` `/health`.
    pub fn update_from_worker(&self, health: &Value) {
        let mut g = self.inner.lock().unwrap();
        if let Some(devs) = health.get("devices").and_then(|v| v.as_array()) {
            let best = devs
                .iter()
                .find(|d| d.get("discrete").and_then(|v| v.as_bool()).unwrap_or(false))
                .or_else(|| devs.first());
            if let Some(dev) = best {
                // The contract puts the human GPU name in `name` and the backend label (`Vulkan0`) in `description`;
                // a worker may swap them.
                let name = dev.get("name").and_then(|v| v.as_str()).unwrap_or("").trim();
                let desc = dev.get("description").and_then(|v| v.as_str()).unwrap_or("").trim();
                let human = if dev.get("discrete").is_some() {
                    if !name.is_empty() { name } else { desc }
                } else if !desc.is_empty() {
                    desc
                } else {
                    name
                };
                if !human.is_empty() && g.device_name.is_empty() {
                    g.device_name = human.to_string();
                }
                if let Some(total_mb) = dev.get("vram_total_mb").and_then(|v| v.as_f64()) {
                    if total_mb > 0.0 {
                        g.total_gb = Some(total_mb / 1024.0);
                        g.probed = true;
                    }
                }
                if let Some(used_mb) = dev.get("vram_used_mb").and_then(|v| v.as_f64()) {
                    if used_mb >= 0.0 {
                        Self::record_vram_locked(&mut g, used_mb, used_mb);
                    }
                }
                if let Some(free_mb) = dev.get("vram_free_mb").and_then(|v| v.as_f64()) {
                    if free_mb >= 0.0 {
                        g.free_mb = Some(free_mb);
                    }
                }
            }
        }

        // Contract 1.1 `vram: { total_mb, used_mb, free_mb, source }`.
        let mut got_live_vram = false;
        if let Some(vram_obj) = health.get("vram").and_then(|v| v.as_object()) {
            if let Some(src) = vram_obj.get("source").and_then(|v| v.as_str()) {
                if !src.trim().is_empty() {
                    g.vram_source = src.trim().to_string();
                }
            }
            let total_mb = vram_obj
                .get("total_mb")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v > 0.0);
            if let Some(t) = total_mb {
                g.total_gb = Some(t / 1024.0);
                g.probed = true;
            }
            let used_mb = vram_obj
                .get("used_mb")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let free_mb = vram_obj
                .get("free_mb")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v >= 0.0);
            if let Some(u) = used_mb {
                Self::record_vram_locked(&mut g, u, u);
                got_live_vram = true;
            }
            if let Some(f) = free_mb {
                g.free_mb = Some(f);
                got_live_vram = true;
                if used_mb.is_none() {
                    if let Some(t) = total_mb.or_else(|| g.total_gb.map(|gb| gb * 1024.0)) {
                        let derived_used = (t - f).max(0.0);
                        Self::record_vram_locked(&mut g, derived_used, derived_used);
                    }
                }
            } else if let (Some(t), Some(u)) = (total_mb, used_mb) {
                g.free_mb = Some((t - u).max(0.0));
            }
        }

        // Top-level VRAM keys fallback.
        if let Some(total_mb) = health.get("vram_total_mb").and_then(|v| v.as_f64()) {
            if total_mb > 0.0 {
                g.total_gb = Some(total_mb / 1024.0);
                g.probed = true;
            }
        }
        if !got_live_vram {
            if let Some(a) = health.get("vram_allocated_mb").and_then(|v| v.as_f64()) {
                let r = health
                    .get("vram_reserved_mb")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(a);
                Self::record_vram_locked(&mut g, a, r);
                got_live_vram = true;
            }
        }
        if got_live_vram {
            g.last_vram_poll = Some(Instant::now());
        }

        // Only replace loaded_engines when the health payload actually came from a running worker.
        let worker_started = health
            .get("worker_started")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if worker_started {
            g.loaded_engines = Self::parse_loaded_from_health(health);
        } else {
            g.loaded_engines.clear();
        }
    }

    fn record_vram_locked(g: &mut PolicyInner, allocated_mb: f64, reserved_mb: f64) {
        let a = allocated_mb.max(0.0);
        let r = reserved_mb.max(a);
        g.allocated_mb = a;
        g.reserved_mb = r;
        if a > g.max_allocated_mb {
            g.max_allocated_mb = a;
        }
        if r > g.max_reserved_mb {
            g.max_reserved_mb = r;
        }
        if a > g.session_peak_mb {
            g.session_peak_mb = a;
        }
        if r > g.session_peak_reserved_mb {
            g.session_peak_reserved_mb = r;
        }
    }

    pub fn record_vram(&self, allocated_mb: f64, reserved_mb: f64) {
        let mut g = self.inner.lock().unwrap();
        Self::record_vram_locked(&mut g, allocated_mb, reserved_mb);
    }

    pub fn refresh_after_unload(&self) {
        {
            let mut g = self.inner.lock().unwrap();
            g.loaded_engines.clear();
            g.last_vram_poll = None;
            // Without a driver probe the worker still has no models resident.
            Self::record_vram_locked(&mut g, 0.0, 0.0);
        }
        self.refresh_vram_from_os(false);
    }

    /// Refresh live VRAM usage from OS/GPU driver (throttled to at most once every 3s).
    pub fn refresh_vram_from_os(&self, worker_loaded: bool) {
        let should_poll = {
            let g = self.inner.lock().unwrap();
            match g.last_vram_poll {
                None => true,
                Some(t) => t.elapsed().as_secs() >= 3,
            }
        };
        if !should_poll {
            return;
        }
        let sample = poll_live_vram_mb(worker_loaded);
        let mut g = self.inner.lock().unwrap();
        g.last_vram_poll = Some(Instant::now());
        if let Some((used_mb, total_mb, raw_used_mb, source)) = sample {
            if total_mb > 0.0 && g.total_gb.is_none() {
                g.total_gb = Some(total_mb / 1024.0);
                g.probed = true;
            }
            if total_mb > 0.0 {
                g.free_mb = Some((total_mb - raw_used_mb).max(0.0));
            }
            if g.vram_source == "unknown" {
                g.vram_source = source.to_string();
            }
            Self::record_vram_locked(&mut g, used_mb, used_mb);
        }
    }

    pub fn current(&self, store: &SettingsStore) -> PolicySnapshot {
        let choice = env_tier().unwrap_or_else(|| Self::saved_choice(match self.settings.get() {
            Some(settings) => settings.get(SETTING_KEY),
            None => store.get(SETTING_KEY),
        }));
        let mut g = self.inner.lock().unwrap();
        if g.stepped_down_for.as_deref() != Some(choice) {
            g.stepped_down_for = None;
        }
        self.build_policy(choice, g.total_gb, g.stepped_down_for.is_some(), &g.step_reason)
    }

    /// Effective integer tier in GB (`8 | 12 | 16 | 24`) for backend `vram_ok` checks.
    pub fn tier_gb(&self, store: &SettingsStore) -> u32 {
        self.current(store).tier.parse::<u32>().unwrap_or(24)
    }

    /// `(tier, te_on_cpu, low_vram)` for worker requests: the one answer everything uses, with "auto"
    /// resolved against the detected card.
    /// The memory flags GPU requests are built from: `tier` ("8"|"12"|"16"|"24", "auto" resolved), `te_on_cpu` (Anima `models.te_on_cpu`),
    /// `low_vram` (Anima `models.low_vram` and HunyuanPaint `low_vram`) and `stepped_down`.
    pub fn worker_policy(&self, store: &SettingsStore) -> serde_json::Value {
        worker_policy_json(&self.current(store))
    }

    pub fn te_and_low_vram(&self, store: &SettingsStore) -> (String, bool, bool) {
        let pol = self.current(store);
        (pol.tier, pol.te_on_cpu, pol.vae_tiled)
    }

    pub fn vram_snapshot(&self, store: &SettingsStore) -> VramSnapshot {
        let pol = self.current(store);
        let cap_mb = pol.cap_gb.map(|gb| round1(gb * 1024.0));
        let g = self.inner.lock().unwrap();
        let total_mb = g.total_gb.map(|gb| round1(gb * 1024.0));
        let free_mb = g
            .free_mb
            .map(round1)
            .or_else(|| total_mb.map(|t| round1((t - g.allocated_mb).max(0.0))));
        let used_mb = total_mb.map(|_| round1(g.allocated_mb));
        VramSnapshot {
            allocated_mb: round1(g.allocated_mb),
            reserved_mb: round1(g.reserved_mb),
            max_allocated_mb: round1(g.max_allocated_mb),
            max_reserved_mb: round1(g.max_reserved_mb),
            session_peak_mb: round1(g.session_peak_mb),
            session_peak_reserved_mb: round1(g.session_peak_reserved_mb),
            cap_mb,
            total_mb,
            used_mb,
            free_mb,
            source: g.vram_source.clone(),
            time: unix_secs_f64(),
        }
    }

    pub fn gpu_vram(&self, store: &SettingsStore) -> GpuVramResponse {
        let pol = self.current(store);
        let vram = self.vram_snapshot(store);
        GpuVramResponse {
            vram,
            tier: pol.tier,
        }
    }

    /// Reset per-run peak counters (never resets `session_peak_mb`).
    pub fn reset_peak(&self, store: &SettingsStore) -> GpuVramResetResponse {
        {
            let mut g = self.inner.lock().unwrap();
            g.max_allocated_mb = g.allocated_mb;
            g.max_reserved_mb = g.reserved_mb;
        }
        GpuVramResetResponse {
            ok: true,
            vram: self.vram_snapshot(store),
        }
    }

    /// Full settings UI payload for `GET /gpu/memory` & `POST /gpu/memory`.
    pub fn info(&self, store: &SettingsStore) -> GpuMemoryInfo {
        self.probe_gpu_if_needed();
        let policy = self.current(store);
        let (total_gb, device_name) = {
            let g = self.inner.lock().unwrap();
            (g.total_gb, g.device_name.clone())
        };
        let auto_tier = tier_for_card(total_gb);
        let choices: Vec<TierChoice> = CHOICES
            .iter()
            .map(|&c| {
                let label = if c == "auto" {
                    if let Some(t) = total_gb {
                        format!("Auto (detected: {:.0} GB → {})", t, tier_label(auto_tier))
                    } else {
                        "Auto (card detected on first job)".to_string()
                    }
                } else {
                    tier_label(c).to_string()
                };
                TierChoice {
                    value: c.to_string(),
                    label,
                }
            })
            .collect();

        let vram = self.vram_snapshot(store);
        GpuMemoryInfo {
            policy,
            detected: total_gb.is_some(),
            device_name,
            choices,
            vram,
        }
    }

    /// Validate and persist `POST /gpu/memory` (accepts string `"8"`/`"8gb"`/`"auto"` OR int `8`/`12`/`16`/`24`).
    pub fn set_tier(&self, store: &SettingsStore, raw: &Value) -> Result<GpuMemoryInfo, String> {
        let choice = Self::tier_choice(raw).ok_or_else(|| {
            format!("Unknown GPU memory tier. Choose one of {}.", CHOICES.join(", "))
        })?;
        self.settings.get().ok_or("GPU memory mode is unavailable")?
            .update(serde_json::Map::from_iter([(SETTING_KEY.to_string(), json!(choice))]))
            .map_err(|e| e.message)?;
        {
            let mut g = self.inner.lock().unwrap();
            g.stepped_down_for = None;
            g.step_reason.clear();
        }
        let pol = self.current(store);
        let cap_txt = pol
            .cap_gb
            .map(|c| format!(", capped at {:.1} GB", c))
            .unwrap_or_default();
        self.note_event(
            "tier",
            &format!("GPU memory: switched to {} mode{}.", pol.label, cap_txt),
            "info",
            false,
        );
        Ok(self.info(store))
    }

    /// OOM fallback ladder: switch this session to 8 GB settings (`te_on_cpu`, `vae_tiled`, no resident idle models).
    pub fn step_down(&self, store: &SettingsStore, reason: &str) -> Option<PolicySnapshot> {
        let pol = self.current(store);
        if pol.te_on_cpu && pol.vae_tiled && !pol.keep_resident {
            return None;
        }
        {
            let mut g = self.inner.lock().unwrap();
            g.stepped_down_for = Some(pol.setting);
            g.step_reason = reason.to_string();
        }
        self.note_event(
            "fallback",
            &format!(
                "Switched to 8 GB GPU memory settings after running out of video memory ({}).",
                if reason.is_empty() { "OOM" } else { reason }
            ),
            "warn",
            true,
        );
        Some(self.current(store))
    }

    pub fn note_event(&self, kind: &str, text: &str, level: &str, toast: bool) {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_event_id;
        g.next_event_id += 1;
        if g.events.len() >= 40 {
            g.events.pop_front();
        }
        g.events.push_back(MemoryEvent {
            id,
            t: unix_secs_f64(),
            kind: kind.to_string(),
            text: text.to_string(),
            level: level.to_string(),
            toast,
        });
    }

    pub fn recent_events(&self) -> Vec<MemoryEvent> {
        let g = self.inner.lock().unwrap();
        let start = g.events.len().saturating_sub(20);
        g.events.iter().skip(start).cloned().collect()
    }

    /// Build the exact `/status` payload consumed by `busy_nav.js` and `vram_tiers.js`.
    pub fn status(
        &self,
        store: &SettingsStore,
        loaded: Vec<String>,
        residency: ResidencyMap,
    ) -> GpuStatusResponse {
        self.probe_gpu_if_needed();
        let loaded_engines = self.loaded_engines();
        let any_loaded = !loaded.is_empty() || !loaded_engines.is_empty();
        self.refresh_vram_from_os(any_loaded);
        let tier = self.current(store);
        let vram = self.vram_snapshot(store);
        let vram_allocated_mb = vram.allocated_mb;
        let vram_reserved_mb = vram.reserved_mb;
        GpuStatusResponse {
            ok: true,
            runtime: "rust".to_string(),
            loaded,
            loaded_engines,
            repose_backend: "anima_ref".to_string(),
            vram_allocated_mb,
            vram_reserved_mb,
            tier,
            vram,
            residency,
            prefetch: None,
            memory_events: self.recent_events(),
        }
    }

    pub fn gpu_hint(event: &str) -> GpuHintResponse {
        GpuHintResponse {
            event: event.trim().to_string(),
            state: "ignored".to_string(),
            reason: "rust-worker manages residency".to_string(),
        }
    }
}

/// Probe `(device_name, total_gb, used_mb, source)` once via `nvidia-smi` (or Linux sysfs DRM).
fn detect_gpu_hardware() -> Option<(String, f64, f64, &'static str)> {
    if let Some((n, t, u)) = probe_nvidia_smi() {
        return Some((n, t, u, "nvidia_smi"));
    }
    #[cfg(target_os = "linux")]
    {
        if let Some((n, t, u)) = probe_linux_drm_vram() {
            return Some((n, t, u, "drm"));
        }
    }
    None
}

fn poll_live_vram_mb(worker_loaded: bool) -> Option<(f64, f64, f64, &'static str)> {
    if let Some((_, total_gb, used_mb)) = probe_nvidia_smi() {
        let reported = if worker_loaded { used_mb } else { 0.0 };
        return Some((reported, total_gb * 1024.0, used_mb, "nvidia_smi"));
    }
    #[cfg(target_os = "linux")]
    {
        if let Some((_, total_gb, used_mb)) = probe_linux_drm_vram() {
            let reported = if worker_loaded { used_mb } else { 0.0 };
            return Some((reported, total_gb * 1024.0, used_mb, "drm"));
        }
    }
    None
}

fn probe_nvidia_smi() -> Option<(String, f64, f64)> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let line = txt.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let name = parts[0].to_string();
    let total_mb: f64 = parts[1].parse().ok()?;
    let used_mb: f64 = parts[2].parse().unwrap_or(0.0);
    if total_mb <= 0.0 {
        return None;
    }
    Some((name, total_mb / 1024.0, used_mb))
}

#[cfg(target_os = "linux")]
fn probe_linux_drm_vram() -> Option<(String, f64, f64)> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for e in entries.flatten() {
        let dev = e.path().join("device");
        let total_p = dev.join("mem_info_vram_total");
        if let Ok(t_str) = std::fs::read_to_string(&total_p) {
            if let Ok(total_b) = t_str.trim().parse::<u64>() {
                if total_b > 0 {
                    let used_b = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .unwrap_or(0);
                    return Some((
                        "AMD/DRM GPU".to_string(),
                        total_b as f64 / (1024.0 * 1024.0 * 1024.0),
                        used_b as f64 / (1024.0 * 1024.0),
                    ));
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_and_tier_thresholds() {
        assert_eq!(normalize_tier_choice("8gb"), Some("8"));
        assert_eq!(normalize_tier_choice("24+"), Some("24"));
        assert_eq!(normalize_tier_choice("AUTO"), Some("auto"));
        assert_eq!(normalize_tier_choice("invalid"), None);
        assert_eq!(tier_for_card(Some(8.0)), "8");
        assert_eq!(tier_for_card(Some(12.0)), "12");
        assert_eq!(tier_for_card(Some(16.0)), "16");
        assert_eq!(tier_for_card(Some(24.0)), "24");
    }

    #[test]
    fn auto_uses_the_detected_card() {
        let policy = MemoryPolicy::new();
        let small = policy.build_policy("auto", Some(8.0), false, "");
        assert_eq!((small.tier.as_str(), small.vae_tiled), ("8", true));
        let large = policy.build_policy("auto", Some(24.0), false, "");
        assert_eq!((large.tier.as_str(), large.vae_tiled), ("24", false));
    }

    #[test]
    fn worker_policy_has_the_request_flags() {
        let policy = MemoryPolicy::new();
        let small = worker_policy_json(&policy.build_policy("auto", Some(8.0), false, ""));
        assert_eq!(small["tier"], "8");
        assert_eq!(small["low_vram"], true);
        assert!(small["te_on_cpu"].is_boolean() && small["stepped_down"].is_boolean());
        let large = worker_policy_json(&policy.build_policy("auto", Some(24.0), false, ""));
        assert_eq!((large["tier"].as_str(), large["low_vram"].as_bool()), (Some("24"), Some(false)));
        assert_eq!(large.as_object().unwrap().len(), 4);
    }

    #[test]
    fn undetected_gpu_defaults_to_24_as_on_main() {
        assert_eq!(tier_for_card(None), if is_steam_deck() { "8" } else { "24" });
        assert_eq!(tier_for_card(Some(0.0)), if is_steam_deck() { "8" } else { "24" });
        assert_eq!(tier_for_card(Some(f64::NAN)), if is_steam_deck() { "8" } else { "24" });
    }

    #[test]
    fn unload_refreshes_vram_before_the_next_poll() {
        let policy = MemoryPolicy::new();
        policy.update_from_worker(&json!({
            "vram": { "used_mb": 1420.0 },
            "loaded": { "llm": { "vram_mb": 1420.0 } }
        }));
        let previous = policy.inner.lock().unwrap().last_vram_poll.unwrap();
        policy.refresh_after_unload();
        let g = policy.inner.lock().unwrap();
        assert!(g.last_vram_poll.unwrap() > previous);
        assert!(g.loaded_engines.is_empty());
        assert_eq!((g.allocated_mb, g.reserved_mb), (0.0, 0.0));
        assert_eq!(g.session_peak_mb, 1420.0);
    }

    #[test]
    fn update_from_worker_reads_vram_object_and_loaded_map() {
        let policy = MemoryPolicy::new();
        let health = json!({
            "ok": true,
            "backend": "vulkan",
            "devices": [
                {
                    "index": 0,
                    "name": "Intel UHD Graphics",
                    "description": "Vulkan0",
                    "discrete": false,
                    "vram_total_mb": 512.0,
                    "vram_used_mb": 100.0,
                    "vram_free_mb": 412.0
                },
                {
                    "index": 1,
                    "name": "NVIDIA GeForce RTX 3090",
                    "description": "Vulkan1",
                    "discrete": true,
                    "vram_total_mb": 24576.0,
                    "vram_used_mb": 1420.0,
                    "vram_free_mb": 23156.0
                }
            ],
            "vram": {
                "total_mb": 24576.0,
                "used_mb": 1420.0,
                "free_mb": 23156.0,
                "source": "vulkan_budget"
            },
            "loaded": {
                "llm": { "vram_mb": 3420.0, "detail": "gemma-4-E2B-it (ctx 16384)" }
            }
        });
        policy.update_from_worker(&health);
        let g = policy.inner.lock().unwrap();
        assert_eq!(g.device_name, "NVIDIA GeForce RTX 3090");
        assert_eq!(g.total_gb, Some(24.0));
        assert_eq!(g.allocated_mb, 1420.0);
        assert_eq!(g.free_mb, Some(23156.0));
        assert_eq!(g.vram_source, "vulkan_budget");
        assert_eq!(g.loaded_engines.len(), 1);
        assert_eq!(
            g.loaded_engines.get("llm"),
            Some(&LoadedEngineInfo {
                vram_mb: Some(3420.0),
                detail: "gemma-4-E2B-it (ctx 16384)".to_string(),
            })
        );
    }
}
