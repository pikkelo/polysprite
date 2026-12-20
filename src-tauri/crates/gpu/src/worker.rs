//! Self-reexec inference worker (`polysprite.exe --infer-worker --port <P>`).
//!
//! Serializes all GPU inference (Anima `sd.cpp` Vulkan/Metal, Hunyuan3D `ort` WebGPU,
//! HunyuanPaint, SkinTokens, plugin ONNX, and built-in LLM) behind a lightweight HTTP server
//! with dedicated-VRAM budgeting and unified eviction.

use std::io::Cursor;
#[cfg(feature = "llm")]
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::{imageops::FilterType, ImageBuffer, ImageFormat, Luma, Rgb, Rgba};
use serde::Deserialize;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use super::hy3d::{self, Hy3dRemeshReq, Hy3dReq, KnifeCutRaw};
use super::devices;
#[cfg(feature = "llm")]
use super::llm;
use super::onnx_plugin::{self, OnnxGenJson, OnnxRunJson};
use super::sd_ffi::{
    self, AlphaReq, CancelHandle, Gen2DReq, Hy3dPaintReq, LiveProgress, LoraSpec, ModelPaths,
    MvPaintReq, PapifyOpts, RefSlotReq, SdEngine,
};
use polysprite_kernels::mvpaint;

#[derive(Deserialize)]
struct ModelsJson {
    dit_path: String,
    text_path: String,
    vae_path: String,
    #[serde(default)]
    te_on_cpu: bool,
    #[serde(default)]
    low_vram: bool,
    #[serde(default)]
    lora_merge: Option<String>,
    #[serde(default)]
    preview_tae_path: Option<String>,
}

impl ModelsJson {
    fn variant_key(&self) -> String {
        let mode = sd_ffi::LoraMergeMode::from_wire(self.lora_merge.as_deref());
        format!("{}|{}", self.dit_path, mode.as_str())
    }

    fn display_detail(&self) -> String {
        Path::new(&self.dit_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("anima")
            .to_string()
    }
}

impl From<ModelsJson> for ModelPaths {
    fn from(m: ModelsJson) -> Self {
        Self {
            dit_path: m.dit_path,
            text_path: m.text_path,
            vae_path: m.vae_path,
            te_on_cpu: m.te_on_cpu,
            low_vram: m.low_vram,
            lora_merge: sd_ffi::LoraMergeMode::from_wire(m.lora_merge.as_deref()),
            preview_tae_path: m.preview_tae_path,
        }
    }
}

#[derive(Clone, Deserialize)]
struct LoraJson {
    path: String,
    strength: f32,
}

#[derive(Clone, Deserialize)]
struct PapifyJson {
    palette_rgb: Vec<[u8; 3]>,
    #[serde(default = "default_pap_block")]
    block_size: usize,
    #[serde(default = "default_pap_steps")]
    project_steps: Vec<usize>,
    #[serde(default = "default_one")]
    blend_gamma: f32,
    #[serde(default = "default_true")]
    use_potts: bool,
    #[serde(default = "default_pap_alpha_probe_steps")]
    alpha_probe_steps: usize,
    #[serde(default = "default_true")]
    alpha_probe_refresh: bool,
    #[serde(default = "default_true")]
    alpha_probe_reuse_final: bool,
}

fn default_pap_block() -> usize { 4 }
fn default_pap_steps() -> Vec<usize> { vec![3, 5, 6] }
fn default_pap_alpha_probe_steps() -> usize { 1 }

impl From<PapifyJson> for PapifyOpts {
    fn from(p: PapifyJson) -> Self {
        Self {
            palette_rgb: p.palette_rgb,
            block_size: p.block_size,
            project_steps: p.project_steps,
            blend_gamma: p.blend_gamma,
            use_potts: p.use_potts,
            alpha_probe_steps: p.alpha_probe_steps,
            alpha_probe_refresh: p.alpha_probe_refresh,
            alpha_probe_reuse_final: p.alpha_probe_reuse_final,
        }
    }
}

#[derive(Clone, Deserialize)]
struct RefSlotJson {
    image_path: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    mode_blend_to: Option<String>,
    #[serde(default)]
    mode_blend: f32,
    #[serde(default)]
    t_index: Option<i32>,
    #[serde(default)]
    placement: Option<String>,
    #[serde(default)]
    offset_ratio: Option<f32>,
    #[serde(default)]
    skip_cross_attn: Option<bool>,
    #[serde(default)]
    block_start: usize,
    #[serde(default)]
    logit_bias: f32,
    #[serde(default)]
    append_kv: bool,
}

#[derive(Deserialize)]
struct AnimaGenJson {
    models: ModelsJson,
    prompt: String,
    /// Passed back unchanged with every step preview of this job (e.g. which view is refined and where).
    #[serde(default)]
    preview_meta: serde_json::Value,
    #[serde(default)]
    negative: String,
    width: usize,
    height: usize,
    steps: usize,
    #[serde(default = "default_cfg")]
    cfg: f32,
    #[serde(default = "default_seed")]
    seed: i64,
    #[serde(default = "default_sampler")]
    sampler: String,
    #[serde(default = "default_scheduler")]
    scheduler: String,
    #[serde(default)]
    base_prompt: Option<String>,
    #[serde(default)]
    fork_steps: usize,
    #[serde(default = "default_flow_shift")]
    flow_shift: f32,
    #[serde(default)]
    loras: Vec<LoraJson>,
    init_image_path: Option<String>,
    #[serde(default = "default_one")]
    denoise: f32,
    noise_mask_path: Option<String>,
    ref_image_path: Option<String>,
    ref_adapter_path: Option<String>,
    #[serde(default = "default_one")]
    ref_strength: f32,
    #[serde(default)]
    ref_slots: Vec<RefSlotJson>,
    alpha_adapter_path: Option<String>,
    #[serde(default = "default_alpha_steps")]
    alpha_steps: usize,
    pixel_tae_path: Option<String>,
    #[serde(default)]
    pixel_alpha_tae_path: Option<String>,
    #[serde(default)]
    alpha_tae_path: Option<String>,
    #[serde(default, alias = "vace_controlnet_path")]
    controlnet_path: Option<String>,
    #[serde(default, alias = "vace_control_image_path")]
    control_image_path: Option<String>,
    #[serde(default = "default_vace_strength", alias = "vace_strength")]
    control_strength: f32,
    #[serde(default)]
    control_start_percent: f32,
    #[serde(default = "default_one")]
    control_end_percent: f32,
    #[serde(default)]
    stage: Option<String>,
    #[serde(default)]
    papify: Option<PapifyJson>,
    #[serde(default)]
    directions: Option<DirectionsJson>,
    out_path: String,
}

#[derive(Deserialize)]
struct DirectionsJson {
    start_percent: f32,
    blocks: [usize; 2],
    items: Vec<DirectionJson>,
}

#[derive(Deserialize)]
struct DirectionJson {
    words: String,
    strength: f32,
}

impl DirectionsJson {
    fn into_req(self) -> Result<sd_ffi::DirectionsReq, String> {
        let [block_start, block_end] = self.blocks;
        if !(0.0..=1.0).contains(&self.start_percent) || block_start > block_end || block_end > 27 || self.items.len() > 32 {
            return Err("directions: start_percent in 0..1, blocks within 0..27 in order, at most 32 items".into());
        }
        let mut items = Vec::with_capacity(self.items.len());
        for it in self.items {
            if !it.strength.is_finite() || it.strength.abs() > 10.0 || it.words.len() > 200 {
                return Err("directions: |strength| up to 10, words up to 200 bytes".into());
            }
            items.push(sd_ffi::DirectionReq { words: it.words, strength: it.strength });
        }
        Ok(sd_ffi::DirectionsReq { start_percent: self.start_percent, block_start, block_end, items })
    }
}

#[derive(Deserialize)]
struct Hy3dPaintJson {
    model_dir: String,
    #[serde(default = "default_hy3d_paint_res")]
    res: usize,
    #[serde(default = "default_hy3d_paint_steps")]
    steps: usize,
    #[serde(default = "default_hy3d_paint_cfg")]
    guidance_scale: f32,
    #[serde(default = "default_seed")]
    seed: i64,
    #[serde(default)]
    low_vram: bool,
    /// TAESD decoder for sharp step previews; empty = the cheap latent projection.
    #[serde(default)]
    preview_tae_path: String,
    ref_image_path: String,
    normal_paths: Vec<String>,
    position_paths: Vec<String>,
    camera_info_gen: Vec<i32>,
    out_paths: Vec<String>,
}

#[derive(Deserialize)]
struct AnimaAlphaJson {
    alpha_tae_path: Option<String>,
    pixel_alpha_tae_path: Option<String>,
    models: ModelsJson,
    adapter_path: String,
    image_path: String,
    out_path: String,
    #[serde(default = "default_alpha_steps")]
    steps: usize,
    #[serde(default)]
    seed: i64,
}

#[derive(Deserialize)]
struct AnimaMvPaintJson {
    models: ModelsJson,
    adapter_path: String,
    ref_adapter_path: String,
    prompt: String,
    res: usize,
    #[serde(default = "default_mv_steps")]
    steps: usize,
    #[serde(default = "default_seed")]
    seed: i64,
    #[serde(default = "default_mv_cfg")]
    cfg: f32,
    #[serde(default = "default_mv_cfg_steps")]
    cfg_steps: usize,
    #[serde(default = "default_mv_scheduler")]
    scheduler: String,
    #[serde(default = "default_mv_bg_ring")]
    bg_ring: i32,
    #[serde(default)]
    loras: Vec<LoraJson>,
    ref_image_path: String,
    pos_paths: Vec<String>,
    nrm_paths: Vec<String>,
    out_paths: Vec<String>,
    /// Size of the saved views (defaults to the layout canvas size, e.g. 1024).
    #[serde(default)]
    out_res: Option<usize>,
    /// Optional path to save the 6 MV-Paint RGB guide images side by side for inspection.
    #[serde(default)]
    guide_path: Option<String>,
    #[serde(default)]
    papify: Option<PapifyJson>,
}

#[derive(Deserialize)]
struct WorkerConfigJson {
    #[serde(default)]
    tier_gb: Option<u32>,
    #[serde(default)]
    models_root: Option<String>,
}

fn default_mv_cfg() -> f32 { 2.5 }
fn default_mv_cfg_steps() -> usize { 2 }
fn default_mv_scheduler() -> String { "flow".into() }
fn default_mv_bg_ring() -> i32 { -1 }

/// True if the safetensors file at `path` has a tensor named `key` (reads the JSON header only).
fn safetensors_has_key(path: &str, key: &str) -> Result<bool, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| format!("read {}: {}", path, e))?;
    let n = u64::from_le_bytes(len);
    if n > 64 << 20 {
        return Err(format!("{}: not a safetensors file", path));
    }
    let mut hdr = vec![0u8; n as usize];
    f.read_exact(&mut hdr).map_err(|e| format!("read {}: {}", path, e))?;
    let v: serde_json::Value = serde_json::from_slice(&hdr).map_err(|e| format!("{}: {}", path, e))?;
    Ok(v.get(key).is_some())
}

/// MV-Paint job: `m25` clean layout crop -> hard-edge RGB guides + 47ch sub-pixel features
/// + white-bg RefAdapter v2 reference -> native Vulkan 8-step 6-view flow sampling -> uncrop back to layout canvas.
fn prepare_mvpaint_req(
    p: &AnimaMvPaintJson,
    progress: &Arc<Mutex<LiveProgress>>,
) -> Result<(mvpaint::CropMeta, Vec<f32>, MvPaintReq), String> {
    if p.res % 16 != 0 || !(256..=1024).contains(&p.res) {
        return Err(format!("MV-Paint paints at a multiple of 16 px from 256 to 1024 (got {})", p.res));
    }
    if !safetensors_has_key(&p.adapter_path, "mv_v7_branch.inp.weight")? {
        return Err(format!("{} is not an MV-Paint adapter (missing mv_v7_branch weights)", p.adapter_path));
    }
    if !Path::new(&p.ref_adapter_path).is_file() {
        return Err(format!("RefAdapter v2 weights not found at {}", p.ref_adapter_path));
    }
    let lay = mvpaint::load_layouts(&p.pos_paths, &p.nrm_paths)?;
    let m25 = mvpaint::m25_prepare(&lay);
    let meta = m25.meta;
    drop(lay);
    {
        let h0 = meta.h0 as f32;
        progress.lock().unwrap().preview_meta = serde_json::json!({
            "strip_frame": [meta.c0 as f32 / h0, meta.c0 as f32 / h0, meta.crop_side as f32 / h0],
        });
    }
    let g_res = mvpaint::m25_resample(&m25, p.res);
    let g_half = mvpaint::downsample_2x_nearest(&g_res);
    let geom_r8 = mvpaint::geom_r8_features(&g_res);
    let guides = mvpaint::render_guides(&g_res);
    if let Some(gp) = &p.guide_path {
        let mut strip = vec![0u8; 6 * p.res * p.res * 3];
        for (v, g) in guides.iter().enumerate() {
            for y in 0..p.res {
                let d = (y * 6 * p.res + v * p.res) * 3;
                strip[d..d + p.res * 3].copy_from_slice(&g[y * p.res * 3..(y + 1) * p.res * 3]);
            }
        }
        save_image_bytes(gp, 6 * p.res, p.res, 3, &strip)?;
    }
    let src = image::open(&p.ref_image_path)
        .map_err(|e| format!("open {}: {}", p.ref_image_path, e))?
        .to_rgba8();
    let ref_white = mvpaint::prep_adapter_ref_white(&src, p.res);
    let mv_req = MvPaintReq {
        models: ModelPaths {
            dit_path: p.models.dit_path.clone(),
            text_path: p.models.text_path.clone(),
            vae_path: p.models.vae_path.clone(),
            te_on_cpu: p.models.te_on_cpu,
            low_vram: p.models.low_vram,
            lora_merge: sd_ffi::LoraMergeMode::from_wire(p.models.lora_merge.as_deref()),
            preview_tae_path: p.models.preview_tae_path.clone(),
        },
        adapter_path: p.adapter_path.clone(),
        ref_adapter_path: p.ref_adapter_path.clone(),
        prompt: p.prompt.clone(),
        res: p.res,
        steps: p.steps,
        seed: p.seed,
        cfg: p.cfg,
        cfg_steps: p.cfg_steps,
        scheduler: p.scheduler.clone(),
        bg_ring: p.bg_ring,
        loras: p
            .loras
            .iter()
            .map(|l| LoraSpec { path: l.path.clone(), strength: l.strength })
            .collect(),
        ref_white,
        guide_rgb: guides,
        pos_half_6x3hw: g_half.pos,
        nrm_half_6x3hw: g_half.nrm,
        msk_half_6x1hw: g_half.msk,
        geom_r8_6x47hw: geom_r8,
    };
    Ok((meta, g_res.msk, mv_req))
}

#[derive(Deserialize)]
struct Hy3dGenJson {
    model_dir: String,
    image_path: String,
    out_glb: String,
    out_latent_bin: Option<String>,
    #[serde(default = "default_octree", alias = "octree_resolution")]
    octree: usize,
    #[serde(default = "default_hy3d_steps")]
    steps: usize,
    #[serde(default = "default_seed_u64")]
    seed: u64,
    #[serde(default = "default_true")]
    keep_loaded: bool,
}

#[derive(Deserialize)]
struct Hy3dRemeshJson {
    model_dir: String,
    latent_bin: String,
    out_glb: String,
    #[serde(default = "default_octree", alias = "octree_resolution")]
    octree: usize,
    #[serde(default)]
    cuts_raw: Vec<KnifeCutRaw>,
    #[serde(default = "default_true")]
    keep_loaded: bool,
}

fn default_cfg() -> f32 { 1.0 }
fn default_seed() -> i64 { 42 }
fn default_seed_u64() -> u64 { 42 }
fn default_sampler() -> String { "euler".into() }
fn default_scheduler() -> String { "sgm_uniform".into() }
fn default_flow_shift() -> f32 { 3.0 }
fn default_one() -> f32 { 1.0 }
fn default_alpha_steps() -> usize { 4 }
fn default_mv_steps() -> usize { 8 }
fn default_octree() -> usize { 256 }
fn default_hy3d_steps() -> usize { 5 }
fn default_true() -> bool { true }
fn default_vace_strength() -> f32 { 0.11 }
fn default_hy3d_paint_res() -> usize { 512 }
fn default_hy3d_paint_steps() -> usize { 8 }
fn default_hy3d_paint_cfg() -> f32 { 1.0 }

static WORKER_TIER_OVERRIDE: AtomicU32 = AtomicU32::new(0);

fn worker_tier_gb() -> u32 {
    let live = WORKER_TIER_OVERRIDE.load(Ordering::Relaxed);
    if live > 0 {
        return live;
    }
    std::env::var("POLYSPRITE_WORKER_TIER")
        .or_else(|_| std::env::var("POLYSPRITE_GPU_MEMORY_TIER"))
        .ok()
        .and_then(|s| s.trim().trim_end_matches('+').parse::<u32>().ok())
        .unwrap_or(24)
}

fn is_gpu_oom_err(err: &str) -> bool {
    let low = err.to_ascii_lowercase();
    low.contains("vk_error_out_of_device_memory")
        || low.contains("out of device memory")
        || low.contains("out of memory")
        || low.contains("webgpu error scope failed")
        || low.contains("[invalid buffer")
}

// --- Dedicated VRAM probing (GGML Vulkan budget -> Windows DXGI -> nvidia-smi -> Linux DRM) ---

#[derive(Clone, Debug)]
pub struct VramProbe {
    pub devices: Vec<devices::GpuDeviceInfo>,
    pub total_mb: Option<f64>,
    pub used_mb: Option<f64>,
    pub free_mb: Option<f64>,
    pub source: &'static str,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// The device the VRAM numbers describe: one with a memory reading, by HY3D's adapter rule
/// (`super::ort_env::adapter_rank`: hardware, then discrete, then the earliest).
fn pick_primary_device(devices: &[devices::GpuDeviceInfo]) -> Option<&devices::GpuDeviceInfo> {
    devices.iter().enumerate().max_by_key(|(i, d)| {
        (d.vram_total_mb > 0.0, super::ort_env::adapter_rank(&[d.name.as_str(), d.description.as_str()], Some(d.discrete)), std::cmp::Reverse(*i))
    }).map(|(_, d)| d)
}

#[cfg(windows)]
fn probe_dxgi_vram() -> Option<VramProbe> {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
        flags: u32,
    }

    #[repr(C)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;

    type CreateDxgiFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type QueryInterfaceFn = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
    type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
    type QueryVideoMemoryInfoFn =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32;

    unsafe {
        let module = LoadLibraryA(b"dxgi.dll\0".as_ptr());
        if module.is_null() {
            return None;
        }
        let proc = GetProcAddress(module, b"CreateDXGIFactory1\0".as_ptr());
        let Some(proc_fn) = proc else {
            FreeLibrary(module);
            return None;
        };
        let create_factory: CreateDxgiFactory1Fn = std::mem::transmute(proc_fn);
        let mut factory: *mut c_void = std::ptr::null_mut();
        if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
            FreeLibrary(module);
            return None;
        }

        let factory_vtbl = *(factory as *const *const *const c_void);
        let factory_release: ReleaseFn = std::mem::transmute(*factory_vtbl.add(2));
        let enum_adapters1: EnumAdapters1Fn = std::mem::transmute(*factory_vtbl.add(12));

        let mut devices = Vec::new();
        let mut idx: u32 = 0;
        loop {
            let mut adapter: *mut c_void = std::ptr::null_mut();
            let hr = enum_adapters1(factory, idx, &mut adapter);
            idx += 1;
            if hr < 0 || adapter.is_null() {
                break;
            }
            let avtbl = *(adapter as *const *const *const c_void);
            let a_qi: QueryInterfaceFn = std::mem::transmute(*avtbl.add(0));
            let a_release: ReleaseFn = std::mem::transmute(*avtbl.add(2));
            let a_get_desc1: GetDesc1Fn = std::mem::transmute(*avtbl.add(10));

            let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
            if a_get_desc1(adapter, &mut desc) >= 0 && (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 {
                let end = desc.description.iter().position(|&c| c == 0).unwrap_or(desc.description.len());
                let name = String::from_utf16_lossy(&desc.description[..end]).trim().to_string();
                let total_b = desc.dedicated_video_memory as u64;
                let mut free_b = total_b;
                let mut used_b = 0u64;

                let mut adapter3: *mut c_void = std::ptr::null_mut();
                if a_qi(adapter, &IID_IDXGIADAPTER3, &mut adapter3) >= 0 && !adapter3.is_null() {
                    let a3vtbl = *(adapter3 as *const *const *const c_void);
                    let a3_release: ReleaseFn = std::mem::transmute(*a3vtbl.add(2));
                    let query_mem: QueryVideoMemoryInfoFn = std::mem::transmute(*a3vtbl.add(14));
                    let mut info: DxgiQueryVideoMemoryInfo = std::mem::zeroed();
                    if query_mem(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) >= 0 {
                        let cap = if total_b > 0 { info.budget.min(total_b) } else { info.budget };
                        used_b = info.current_usage;
                        free_b = cap.saturating_sub(used_b);
                    }
                    a3_release(adapter3);
                }

                if total_b > 0 {
                    let dev_index = devices.len();
                    devices.push(devices::GpuDeviceInfo {
                        index: dev_index,
                        name,
                        description: format!("DXGI{}", dev_index),
                        discrete: total_b >= 512 * 1024 * 1024,
                        vram_total_mb: round1(total_b as f64 / (1024.0 * 1024.0)),
                        vram_used_mb: round1(used_b as f64 / (1024.0 * 1024.0)),
                        vram_free_mb: round1(free_b as f64 / (1024.0 * 1024.0)),
                    });
                }
            }
            a_release(adapter);
        }

        factory_release(factory);
        FreeLibrary(module);

        let primary = pick_primary_device(&devices)?;
        Some(VramProbe {
            total_mb: Some(primary.vram_total_mb),
            used_mb: Some(primary.vram_used_mb),
            free_mb: Some(primary.vram_free_mb),
            devices,
            source: "dxgi",
        })
    }
}

fn probe_nvidia_smi_vram() -> Option<VramProbe> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.used,memory.free",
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
    let mut devices = Vec::new();
    for line in txt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if parts.len() < 4 {
            continue;
        }
        let Ok(total_mb) = parts[1].parse::<f64>() else { continue };
        if total_mb <= 0.0 {
            continue;
        }
        let used_mb = parts[2].parse::<f64>().unwrap_or(0.0).max(0.0);
        let free_mb = parts[3]
            .parse::<f64>()
            .unwrap_or((total_mb - used_mb).max(0.0))
            .max(0.0);
        let idx = devices.len();
        devices.push(devices::GpuDeviceInfo {
            index: idx,
            name: parts[0].to_string(),
            description: format!("GPU{}", idx),
            discrete: true,
            vram_total_mb: round1(total_mb),
            vram_used_mb: round1(used_mb),
            vram_free_mb: round1(free_mb),
        });
    }
    let primary = pick_primary_device(&devices)?;
    Some(VramProbe {
        total_mb: Some(primary.vram_total_mb),
        used_mb: Some(primary.vram_used_mb),
        free_mb: Some(primary.vram_free_mb),
        devices,
        source: "nvidia_smi",
    })
}

#[cfg(target_os = "linux")]
fn probe_linux_drm_vram() -> Option<VramProbe> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut devices = Vec::new();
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
                    let total_mb = round1(total_b as f64 / (1024.0 * 1024.0));
                    let used_mb = round1(used_b as f64 / (1024.0 * 1024.0));
                    let free_mb = round1((total_mb - used_mb).max(0.0));
                    let idx = devices.len();
                    devices.push(devices::GpuDeviceInfo {
                        index: idx,
                        name: "DRM GPU".to_string(),
                        description: e.file_name().to_string_lossy().to_string(),
                        discrete: total_b >= 512 * 1024 * 1024,
                        vram_total_mb: total_mb,
                        vram_used_mb: used_mb,
                        vram_free_mb: free_mb,
                    });
                }
            }
        }
    }
    let primary = pick_primary_device(&devices)?;
    Some(VramProbe {
        total_mb: Some(primary.vram_total_mb),
        used_mb: Some(primary.vram_used_mb),
        free_mb: Some(primary.vram_free_mb),
        devices,
        source: "drm",
    })
}

/// Probe live dedicated VRAM via GGML Vulkan/Metal memory budget, Windows DXGI, nvidia-smi, or Linux DRM.
pub fn probe_gpu_vram() -> VramProbe {
    let ggml_devs = devices::ggml_gpu_devices();
    if let Some(primary) = pick_primary_device(&ggml_devs) {
        if primary.vram_total_mb > 0.0 {
            return VramProbe {
                total_mb: Some(primary.vram_total_mb),
                used_mb: Some(primary.vram_used_mb),
                free_mb: Some(primary.vram_free_mb),
                devices: ggml_devs,
                source: "vulkan_budget",
            };
        }
    }
    #[cfg(windows)]
    if let Some(dxgi) = probe_dxgi_vram() {
        return dxgi;
    }
    if let Some(nv) = probe_nvidia_smi_vram() {
        return nv;
    }
    #[cfg(target_os = "linux")]
    if let Some(drm) = probe_linux_drm_vram() {
        return drm;
    }
    VramProbe {
        devices: ggml_devs,
        total_mb: None,
        used_mb: None,
        free_mb: None,
        source: "unknown",
    }
}

// --- Engine residency and eviction (`always_free`, `WorkerSlots::prepare`) ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineSlot {
    Anima,
    Hy3d,
    Hy3dPaint,
    Llm,
    OnnxPlugin,
}

impl EngineSlot {
    const ALL: [EngineSlot; 5] = [
        EngineSlot::Anima,
        EngineSlot::Hy3d,
        EngineSlot::Hy3dPaint,
        EngineSlot::Llm,
        EngineSlot::OnnxPlugin,
    ];

    fn idx(self) -> usize {
        match self {
            EngineSlot::Anima => 0,
            EngineSlot::Hy3d => 1,
            EngineSlot::Hy3dPaint => 2,
            EngineSlot::Llm => 3,
            EngineSlot::OnnxPlugin => 4,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            EngineSlot::Anima => "anima",
            EngineSlot::Hy3d => "hy3d",
            EngineSlot::Hy3dPaint => "hy3d_paint",
            EngineSlot::Llm => "llm",
            EngineSlot::OnnxPlugin => "onnx_plugin",
        }
    }
}

/// A GPU job, for the residency table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    /// `/anima/generate` and `/anima/alpha`.
    Anima,
    AnimaMvPaint,
    PaintHunyuan,
    Rig,
    Hy3dGenerate,
    Hy3dRemesh,
    Onnx,
    Llm,
}

/// The engines a job frees before it runs: the owner-tuned residency rules, route by route.
/// An engine not listed stays resident. `low_vram` is the request's memory flag (Anima), `keep_loaded` the
/// request's residency wish (HY3D). Only HY3D retries after running out of memory (`hy3d_oom_retry`), and
/// the language model frees the rest only when it doesn't fit beside them (`llm::ensure`).
pub fn always_free(job: Job, tier_gb: u32, low_vram: bool, keep_loaded: bool) -> Vec<EngineSlot> {
    use EngineSlot::*;
    if !keep_loaded && matches!(job, Job::Hy3dGenerate | Job::Hy3dRemesh) {
        return EngineSlot::ALL.to_vec();
    }
    let mut out = Vec::new();
    match job {
        Job::Anima => {
            if low_vram || tier_gb < 24 {
                out.extend([Hy3d, Llm]);
            }
            out.push(Hy3dPaint);
        }
        // Six-view painting reserves large Vulkan scratch buffers, even on 24 GB cards.
        Job::AnimaMvPaint => out.extend([Hy3d, Llm, Hy3dPaint]),
        Job::PaintHunyuan => out.extend([Hy3d, Llm, Anima]),
        Job::Rig => out.extend([Hy3d, Llm, Anima, Hy3dPaint]),
        Job::Hy3dGenerate => {
            if tier_gb < 16 {
                out.push(Anima);
            }
            if tier_gb < 24 {
                out.push(Llm);
            }
            out.push(Hy3dPaint);
        }
        Job::Hy3dRemesh | Job::Onnx => {}
        // Below 16 GB the language model gets the GPU to itself, like HY3D.
        Job::Llm => {
            if tier_gb < 16 {
                out.extend([Hy3d, Anima]);
            }
            out.push(Hy3dPaint);
        }
    }
    out
}

#[derive(Clone)]
struct WorkerSlots {
    sd_slot: Arc<Mutex<Option<SdEngine>>>,
    anima_detail: Arc<Mutex<String>>,
    cancel_slot: Arc<Mutex<Option<CancelHandle>>>,
    hy3d_paint_loaded: Arc<AtomicBool>,
    hy3d_paint_detail: Arc<Mutex<String>>,
    slot_vram_mb: Arc<Mutex<[Option<f64>; 5]>>,
}

impl WorkerSlots {
    fn new() -> Self {
        Self {
            sd_slot: Arc::new(Mutex::new(None)),
            anima_detail: Arc::new(Mutex::new(String::new())),
            cancel_slot: Arc::new(Mutex::new(None)),
            hy3d_paint_loaded: Arc::new(AtomicBool::new(false)),
            hy3d_paint_detail: Arc::new(Mutex::new(String::new())),
            slot_vram_mb: Arc::new(Mutex::new([None; 5])),
        }
    }

    fn set_slot_vram(&self, slot: EngineSlot, mb: Option<f64>) {
        if let Ok(mut g) = self.slot_vram_mb.lock() {
            g[slot.idx()] = mb.filter(|v| v.is_finite() && *v > 0.0).map(round1);
        }
    }

    fn get_slot_vram(&self, slot: EngineSlot) -> Option<f64> {
        self.slot_vram_mb.try_lock().ok().and_then(|g| g[slot.idx()])
    }

    fn is_loaded(&self, slot: EngineSlot) -> bool {
        match slot {
            EngineSlot::Anima => self.sd_slot.try_lock().map(|g| g.is_some()).unwrap_or(true),
            EngineSlot::Hy3d => hy3d::sessions_loaded(),
            EngineSlot::Hy3dPaint => self.hy3d_paint_loaded.load(Ordering::Relaxed),
            #[cfg(feature = "llm")]
            EngineSlot::Llm => llm::loaded(),
            #[cfg(not(feature = "llm"))]
            EngineSlot::Llm => false,
            EngineSlot::OnnxPlugin => onnx_plugin::sessions_loaded(),
        }
    }

    fn unload_slot(&self, slot: EngineSlot) -> bool {
        let freed = match slot {
            EngineSlot::Anima => {
                let mut g = self.sd_slot.lock().unwrap_or_else(|e| e.into_inner());
                let had = g.is_some();
                if had {
                    *self.cancel_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    *g = None;
                    self.anima_detail.lock().unwrap_or_else(|e| e.into_inner()).clear();
                }
                had
            }
            EngineSlot::Hy3d => hy3d::unload_sessions(),
            EngineSlot::Hy3dPaint => {
                if self.hy3d_paint_loaded.swap(false, Ordering::Relaxed) {
                    sd_ffi::unload_hy3d_paint();
                    self.hy3d_paint_detail.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    true
                } else {
                    false
                }
            }
            #[cfg(feature = "llm")]
            EngineSlot::Llm => llm::unload(),
            #[cfg(not(feature = "llm"))]
            EngineSlot::Llm => false,
            EngineSlot::OnnxPlugin => onnx_plugin::unload_sessions(),
        };
        self.set_slot_vram(slot, None);
        #[cfg(feature = "llm")]
        if freed && slot != EngineSlot::Llm {
            llm::note_others_freed();
        }
        freed
    }

    fn unload_competing(&self, keep: Option<EngineSlot>) -> Vec<&'static str> {
        let mut freed = Vec::new();
        for slot in EngineSlot::ALL {
            if Some(slot) == keep {
                continue;
            }
            if self.unload_slot(slot) {
                freed.push(slot.id());
            }
        }
        freed
    }

    fn unload_all(&self) -> Vec<&'static str> {
        self.unload_competing(None)
    }

    /// Called under `gpu_lock` before every GPU job: free what the residency table says, then measure. Returns
    /// the free dedicated memory the job starts from (to record what its engine holds once loaded).
    fn free_for(&self, job: Job, low_vram: bool, keep_loaded: bool) -> Option<f64> {
        self.free_for_with(job, low_vram, keep_loaded, worker_tier_gb(), &mut probe_gpu_vram)
    }

    fn free_for_with(
        &self,
        job: Job,
        low_vram: bool,
        keep_loaded: bool,
        tier_gb: u32,
        probe: &mut dyn FnMut() -> VramProbe,
    ) -> Option<f64> {
        let mut freed = Vec::new();
        for slot in always_free(job, tier_gb, low_vram, keep_loaded) {
            if self.unload_slot(slot) {
                freed.push(slot.id());
            }
        }
        if !freed.is_empty() {
            eprintln!("[INFER-WORKER] {:?}: freed {:?}", job, freed);
        }
        probe().free_mb
    }

    /// HY3D's one retry after running out of GPU memory: free Anima, the language model and
    /// HY3D's own sessions, then run once more without keeping the sessions.
    fn hy3d_oom_retry(&self, what: &str, err: &str) {
        eprintln!("[HY3D] GPU OOM during {what} ({err}); unloading competing models and retrying once");
        for slot in [EngineSlot::Anima, EngineSlot::Llm, EngineSlot::Hy3d] {
            self.unload_slot(slot);
        }
    }

    /// Frees every engine but the language model (`llm::ensure` calls it when the model doesn't fit beside them).
    #[cfg(feature = "llm")]
    fn free_for_llm(&self) {
        let freed = self.unload_competing(Some(EngineSlot::Llm));
        if !freed.is_empty() {
            eprintln!("[INFER-WORKER] Llm: freed {:?} so the language model fits whole", freed);
        }
    }

    fn anima_matches_variant(&self, variant_key: &str) -> bool {
        self.sd_slot
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|eng| eng.variant_key() == variant_key))
            .unwrap_or(false)
    }

    fn health_json(&self, backend_name: &str, fallback_devices: &[(String, String)]) -> serde_json::Value {
        self.health_json_with(probe_gpu_vram(), backend_name, fallback_devices)
    }

    fn health_json_with(&self, probe: VramProbe, backend_name: &str, fallback_devices: &[(String, String)]) -> serde_json::Value {
        let dev_json: Vec<serde_json::Value> = if !probe.devices.is_empty() {
            probe
                .devices
                .iter()
                .map(|d| {
                    serde_json::json!({
                        "index": d.index,
                        "name": d.name,
                        "description": d.description,
                        "discrete": d.discrete,
                        "vram_total_mb": d.vram_total_mb,
                        "vram_used_mb": d.vram_used_mb,
                        "vram_free_mb": d.vram_free_mb,
                    })
                })
                .collect()
        } else {
            fallback_devices
                .iter()
                .enumerate()
                .map(|(i, (desc, name))| {
                    let display = if !name.is_empty() { name } else { desc };
                    serde_json::json!({
                        "index": i,
                        "name": display,
                        "description": desc,
                        "discrete": true,
                        "vram_total_mb": serde_json::Value::Null,
                        "vram_used_mb": serde_json::Value::Null,
                        "vram_free_mb": serde_json::Value::Null,
                    })
                })
                .collect()
        };

        let sd_loaded = self.is_loaded(EngineSlot::Anima);
        let hy3d_loaded = self.is_loaded(EngineSlot::Hy3d);
        let paint_loaded = self.is_loaded(EngineSlot::Hy3dPaint);
        let onnx_loaded = self.is_loaded(EngineSlot::OnnxPlugin);
        #[cfg(feature = "llm")]
        let llm_loaded = self.is_loaded(EngineSlot::Llm);

        let mut loaded = serde_json::Map::new();
        if sd_loaded {
            let detail = self
                .anima_detail
                .try_lock()
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| s.clone())
                .unwrap_or_else(|| "anima".to_string());
            loaded.insert(
                "anima".to_string(),
                serde_json::json!({
                    "vram_mb": self.get_slot_vram(EngineSlot::Anima),
                    "detail": detail,
                }),
            );
        }
        if hy3d_loaded {
            let detail = "Hunyuan3D-2mini Turbo (Q8_0 GGUF)".to_string();
            loaded.insert(
                "hy3d".to_string(),
                serde_json::json!({
                    "vram_mb": self.get_slot_vram(EngineSlot::Hy3d),
                    "detail": detail,
                }),
            );
        }
        if paint_loaded {
            let detail = self
                .hy3d_paint_detail
                .try_lock()
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| s.clone())
                .unwrap_or_else(|| "hy3d_paint".to_string());
            loaded.insert(
                "hy3d_paint".to_string(),
                serde_json::json!({
                    "vram_mb": self.get_slot_vram(EngineSlot::Hy3dPaint),
                    "detail": detail,
                }),
            );
        }
        #[cfg(feature = "llm")]
        if let Some((vram_mb, detail)) = llm::loaded_info() {
            loaded.insert(
                "llm".to_string(),
                serde_json::json!({
                    "vram_mb": vram_mb.or_else(|| self.get_slot_vram(EngineSlot::Llm)),
                    "detail": detail,
                }),
            );
        } else if llm_loaded {
            loaded.insert(
                "llm".to_string(),
                serde_json::json!({
                    "vram_mb": self.get_slot_vram(EngineSlot::Llm),
                    "detail": "llm",
                }),
            );
        }
        if onnx_loaded {
            let detail = onnx_plugin::loaded_detail().unwrap_or_else(|| "onnx_plugin".to_string());
            loaded.insert(
                "onnx_plugin".to_string(),
                serde_json::json!({
                    "vram_mb": self.get_slot_vram(EngineSlot::OnnxPlugin),
                    "detail": detail,
                }),
            );
        }

        serde_json::json!({
            "ok": true,
            "backend": backend_name,
            "devices": dev_json,
            "vram": {
                "total_mb": probe.total_mb,
                "used_mb": probe.used_mb,
                "free_mb": probe.free_mb,
                "source": probe.source,
            },
            "loaded": loaded,
        })
    }
}

/// The JSON error body of a failed language model request (`too_long` marks a prompt over the context).
#[cfg(feature = "llm")]
fn llm_error_json(e: &llm::LlmError) -> serde_json::Value {
    let mut v = serde_json::json!({"ok": false, "code": e.code, "error": e.message});
    if e.status == 413 {
        v["too_long"] = true.into();
    }
    v
}

/// One streamed language model event (`type` names the SSE event).
#[cfg(feature = "llm")]
fn llm_event_json(ev: &llm::StreamEvent<'_>) -> serde_json::Value {
    match ev {
        llm::StreamEvent::Phase { detail, fraction } => {
            serde_json::json!({"type": "phase", "detail": detail, "fraction": fraction})
        }
        llm::StreamEvent::Thinking(delta) => serde_json::json!({"type": "thinking", "delta": delta}),
        llm::StreamEvent::Delta(delta) => serde_json::json!({"type": "delta", "delta": delta}),
        // The OpenAI tool call `{id, function: {name, arguments}}`; its own `type` ("function") gives way.
        llm::StreamEvent::ToolCall(call) => {
            let mut v = (*call).clone();
            v["type"] = "tool_call".into();
            v
        }
    }
}

// --- Unbuffered real-time HTTP/1.1 chunked SSE writer over tiny_http::Request::into_writer ---

#[cfg(feature = "llm")]
struct SseWriter<W: Write> {
    writer: W,
    chunked: bool,
    failed: bool,
}

#[cfg(feature = "llm")]
impl<W: Write> SseWriter<W> {
    fn start(mut writer: W, chunked: bool) -> Result<Self, std::io::Error> {
        let mut head = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n",
        );
        if chunked {
            head.push_str("Transfer-Encoding: chunked\r\n");
        }
        head.push_str("\r\n");
        writer.write_all(head.as_bytes())?;
        writer.flush()?;
        Ok(Self { writer, chunked, failed: false })
    }

    fn send_json(&mut self, val: &serde_json::Value) -> bool {
        if self.failed {
            return false;
        }
        // `event:` names the event for SSE clients that dispatch on it; `type` in the data says the same.
        let frame = match val.get("type").and_then(|t| t.as_str()) {
            Some(kind) => format!("event: {kind}\ndata: {val}\n\n"),
            None => format!("data: {val}\n\n"),
        };
        let res = if self.chunked {
            let chunk_hdr = format!("{:x}\r\n", frame.len());
            self.writer
                .write_all(chunk_hdr.as_bytes())
                .and_then(|_| self.writer.write_all(frame.as_bytes()))
                .and_then(|_| self.writer.write_all(b"\r\n"))
                .and_then(|_| self.writer.flush())
        } else {
            self.writer
                .write_all(frame.as_bytes())
                .and_then(|_| self.writer.flush())
        };
        if res.is_err() {
            self.failed = true;
            return false;
        }
        true
    }

    fn finish(mut self) {
        if !self.failed && self.chunked {
            let _ = self.writer.write_all(b"0\r\n\r\n");
            let _ = self.writer.flush();
        }
    }
}

fn load_rgb_resized(path: &str, target_w: Option<u32>, target_h: Option<u32>) -> Result<(usize, usize, Vec<u8>), String> {
    let mut img = image::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    if let (Some(w), Some(h)) = (target_w, target_h) {
        if img.width() != w || img.height() != h {
            img = img.resize_exact(w, h, FilterType::Lanczos3);
        }
    }
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((w as usize, h as usize, rgb.into_raw()))
}

fn load_mask_resized(path: &str, lw: u32, lh: u32) -> Result<(usize, usize, Vec<f32>), String> {
    let img = image::open(path)
        .map_err(|e| format!("open mask {}: {}", path, e))?
        .resize_exact(lw, lh, FilterType::Triangle)
        .to_luma8();
    let vals: Vec<f32> = img.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
    Ok((lw as usize, lh as usize, vals))
}

fn save_image_bytes(path: &str, w: usize, h: usize, c: usize, data: &[u8]) -> Result<(), String> {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    match c {
        1 => {
            let img: ImageBuffer<Luma<u8>, _> =
                ImageBuffer::from_raw(w as u32, h as u32, data.to_vec())
                    .ok_or("invalid L8 buffer size")?;
            img.save_with_format(p, ImageFormat::Png).map_err(|e| e.to_string())
        }
        3 => {
            let img: ImageBuffer<Rgb<u8>, _> =
                ImageBuffer::from_raw(w as u32, h as u32, data.to_vec())
                    .ok_or("invalid RGB buffer size")?;
            img.save_with_format(p, ImageFormat::Png).map_err(|e| e.to_string())
        }
        4 => {
            let img: ImageBuffer<Rgba<u8>, _> =
                ImageBuffer::from_raw(w as u32, h as u32, data.to_vec())
                    .ok_or("invalid RGBA buffer size")?;
            img.save_with_format(p, ImageFormat::Png).map_err(|e| e.to_string())
        }
        _ => Err(format!("Unsupported channel count {}", c)),
    }
}

fn json_resp(code: u16, val: serde_json::Value) -> Response<Cursor<Vec<u8>>> {
    let body = val.to_string().into_bytes();
    Response::from_data(body)
        .with_status_code(StatusCode(code))
        .with_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap())
}

fn read_body(req: &mut Request) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    req.as_reader()
        .read_to_end(&mut buf)
        .map_err(|e| format!("read body: {}", e))?;
    Ok(buf)
}

struct ProgressGuard(Arc<Mutex<LiveProgress>>);
impl Drop for ProgressGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.0.lock() {
            g.finish();
        }
    }
}

struct KeepPreviewProgressGuard(Arc<Mutex<LiveProgress>>);
impl Drop for KeepPreviewProgressGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.0.lock() {
            g.finish_keep_preview();
        }
    }
}

fn ensure_sd_engine(
    slots: &WorkerSlots,
    progress: &Arc<Mutex<LiveProgress>>,
    variant_key: &str,
    detail: &str,
) -> Result<(), String> {
    let mut g = slots.sd_slot.lock().unwrap();
    if let Some(ref eng) = *g {
        if eng.variant_key() != variant_key {
            *slots.cancel_slot.lock().unwrap() = None;
            *g = None;
        }
    }
    if g.is_none() {
        let eng = SdEngine::new(Arc::clone(progress), variant_key.to_string())?;
        *slots.cancel_slot.lock().unwrap() = Some(eng.cancel_handle());
        *slots.anima_detail.lock().unwrap() = detail.to_string();
        *g = Some(eng);
    }
    Ok(())
}

/// Report a native crash (access violation and the like, usually inside sd.cpp, ggml or the GPU
/// driver) before the process dies: the exception, the faulting module and offset, and a
/// backtrace, on stderr and in `logs/crash.log`.
pub fn install_panic_abort() {
    std::panic::set_hook(Box::new(|info| {
        use std::io::Write;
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
        let report = format!(
            "\n===== panic pid={} =====\n[INFER-WORKER] panic at {}: {}\n{}\n",
            std::process::id(),
            loc,
            msg,
            bt
        );
        eprintln!("{}", report);
        let logs = std::env::var_os("POLYSPRITE_LOGS_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::current_dir().ok().map(|d| d.join("logs")));
        if let Some(dir) = logs {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("crash.log")) {
                let _ = f.write_all(report.as_bytes());
            }
        }
        std::process::abort();
    }));
}

pub fn install_crash_report() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Diagnostics::Debug::SetUnhandledExceptionFilter;
        SetUnhandledExceptionFilter(Some(crash_filter));
    }
}

#[cfg(windows)]
unsafe extern "system" fn crash_filter(
    info: *const windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use std::io::Write;
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    const CONTINUE_SEARCH: i32 = 0;
    let rec = if info.is_null() { std::ptr::null_mut() } else { (*info).ExceptionRecord };
    if rec.is_null() {
        return CONTINUE_SEARCH;
    }
    let rec = &*rec;
    let code = rec.ExceptionCode as u32;
    let addr = rec.ExceptionAddress as usize;
    let mut what = format!("exception {:#010X} at {:#x}", code, addr);
    if code == 0xC000_0005 && rec.NumberParameters >= 2 {
        let kind = match rec.ExceptionInformation[0] {
            0 => "reading",
            1 => "writing",
            8 => "executing",
            _ => "accessing",
        };
        what.push_str(&format!(" ({} {:#x})", kind, rec.ExceptionInformation[1]));
    }
    let mut module = std::ptr::null_mut();
    if GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        addr as *const u16,
        &mut module,
    ) != 0
    {
        let mut buf = [0u16; 512];
        let n = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) as usize;
        let name = String::from_utf16_lossy(&buf[..n]);
        let short = name.rsplit(['\\', '/']).next().unwrap_or(&name).to_string();
        what.push_str(&format!(" in {}+{:#x}", short, addr - module as usize));
    }
    let bt = std::backtrace::Backtrace::force_capture();
    let report = format!(
        "\n===== native crash pid={} =====\n[INFER-WORKER] {}\n{}\n",
        std::process::id(),
        what,
        bt
    );
    eprintln!("{}", report);
    let logs = std::env::var_os("POLYSPRITE_LOGS_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::current_dir().ok().map(|d| d.join("logs")));
    if let Some(dir) = logs {
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("crash.log")) {
            let _ = f.write_all(report.as_bytes());
        }
    }
    CONTINUE_SEARCH
}

/// End this worker when the process that started it is gone, however it ended. A studio server
/// that is killed cannot stop its worker itself, and the worker would keep its GPU memory.
pub fn exit_when_parent_exits(parent_pid: u32) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            OpenProcess, WaitForSingleObject, INFINITE, PROCESS_SYNCHRONIZE,
        };
        let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, parent_pid) };
        if handle.is_null() {
            eprintln!("[INFER-WORKER] Cannot watch parent process {}; continuing without", parent_pid);
            return;
        }
        let handle = handle as isize;
        std::thread::spawn(move || {
            unsafe { WaitForSingleObject(handle as _, INFINITE) };
            eprintln!("[INFER-WORKER] Parent process {} exited; stopping", parent_pid);
            std::process::exit(0);
        });
    }
    #[cfg(unix)]
    {
        if std::os::unix::process::parent_id() != parent_pid {
            eprintln!("[INFER-WORKER] Parent process {} already gone; stopping", parent_pid);
            std::process::exit(0);
        }
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            if std::os::unix::process::parent_id() != parent_pid {
                eprintln!("[INFER-WORKER] Parent process {} exited; stopping", parent_pid);
                std::process::exit(0);
            }
        });
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = parent_pid;
    }
}

/// True when `host` is a local loopback address (`127.0.0.1`, `::1`, or `localhost`).
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_matches(|c| c == '[' || c == ']');
    h.eq_ignore_ascii_case("127.0.0.1")
        || h.eq_ignore_ascii_case("::1")
        || h.eq_ignore_ascii_case("localhost")
}

/// Constant-time byte comparison for Bearer tokens (XOR loop over equal-length slices).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

/// Verify an HTTP `Authorization: Bearer <token>` header against `expected_token` in constant time.
pub fn verify_bearer_header(header_val: Option<&str>, expected_token: &str) -> bool {
    let Some(raw) = header_val else {
        return false;
    };
    let trimmed = raw.trim();
    if trimmed.len() < 7 || !trimmed[..7].eq_ignore_ascii_case("bearer ") {
        return false;
    }
    let supplied = trimmed[7..].trim();
    constant_time_eq(supplied.as_bytes(), expected_token.as_bytes())
}

pub fn run_worker_with_opts(host: &str, port: u16, token: Option<String>) -> i32 {
    let host = {
        let h = host.trim();
        if h.is_empty() { "127.0.0.1" } else { h }
    };
    let expected_token = token
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    if !is_loopback_host(host) && expected_token.is_empty() {
        eprintln!(
            "[INFER-WORKER] Refusing to bind non-loopback host '{}' without --token or POLYSPRITE_WORKER_TOKEN",
            host
        );
        return 2;
    }

    let addr = if host.contains(':') && !host.starts_with('[') {
        format!("[{}]:{}", host, port)
    } else {
        format!("{}:{}", host, port)
    };
    let server = match Server::http(&addr) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[INFER-WORKER] Failed to bind {}: {}", addr, e);
            return 1;
        }
    };

    let devices = sd_ffi::list_devices();
    // GGML's backends start here, once, before any request: a `/health` probe would
    // otherwise start them on its own thread while a job is starting sd.cpp on the same GGML.
    let _ = devices::ggml_gpu_devices();
    let backend_name = if cfg!(target_os = "macos") { "metal" } else { "vulkan" };
    eprintln!(
        "[INFER-WORKER] Listening on http://{} (backend={}, auth={}, devices={:?})",
        addr,
        backend_name,
        if expected_token.is_empty() { "none" } else { "bearer" },
        devices
    );

    let slots = WorkerSlots::new();
    let paint_cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    let progress: Arc<Mutex<LiveProgress>> = Arc::new(Mutex::new(LiveProgress::default()));
    let gpu_lock: Arc<Mutex<()>> = Arc::new(Mutex::new(()));

    for mut req in server.incoming_requests() {
        if !expected_token.is_empty() {
            let auth = req
                .headers()
                .iter()
                .find(|h| h.field.equiv("Authorization"))
                .map(|h| h.value.as_str());
            if !verify_bearer_header(auth, &expected_token) {
                let _ = req.respond(json_resp(401, serde_json::json!({"error": "Unauthorized"})));
                continue;
            }
        }

        let url = req.url().to_string();
        let method = req.method().clone();

        if method == Method::Get && url == "/health" {
            let val = slots.health_json(backend_name, &devices);
            let _ = req.respond(json_resp(200, val));
            continue;
        }

        if method == Method::Post && url == "/config" {
            let res = (|| -> Result<serde_json::Value, String> {
                let body = read_body(&mut req)?;
                let cfg: WorkerConfigJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                if let Some(t) = cfg.tier_gb {
                    WORKER_TIER_OVERRIDE.store(t, Ordering::Relaxed);
                }
                if let Some(mr) = cfg.models_root {
                    let trimmed = mr.trim();
                    onnx_plugin::set_models_root_override(
                        if trimmed.is_empty() { None } else { Some(PathBuf::from(trimmed)) },
                    );
                }
                Ok(serde_json::json!({"ok": true, "tier_gb": worker_tier_gb()}))
            })();
            match res {
                Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                Err(e) => { let _ = req.respond(json_resp(400, serde_json::json!({"ok": false, "error": e}))); }
            }
            continue;
        }

        if method == Method::Get && url == "/progress" {
            let val = progress.lock().unwrap().progress_json();
            let _ = req.respond(json_resp(200, val));
            continue;
        }

        if method == Method::Get && url == "/progress/preview" {
            let val = progress.lock().unwrap().preview_json();
            let _ = req.respond(json_resp(200, val));
            continue;
        }

        if method == Method::Post && url == "/cancel" {
            paint_cancel.store(true, Ordering::Relaxed);
            if let Some(ch) = *slots.cancel_slot.lock().unwrap() {
                ch.cancel();
            }
            let _ = req.respond(json_resp(200, serde_json::json!({"ok": true})));
            continue;
        }

        if method == Method::Post && url == "/unload" {
            let Ok(_gl) = gpu_lock.try_lock() else {
                let _ = req.respond(json_resp(
                    409,
                    serde_json::json!({"ok": false, "busy": true, "error": "Cannot unload while a GPU task is running."}),
                ));
                continue;
            };
            let freed = slots.unload_all();
            let _ = req.respond(json_resp(
                200,
                serde_json::json!({"ok": true, "status": "unloaded", "freed": freed}),
            ));
            continue;
        }

        if method == Method::Post {
            let job = req.headers().iter().find(|h| h.field.equiv("X-Polysprite-Job")).map(|h| h.value.as_str());
            progress.lock().unwrap().accept(job.unwrap_or(""));
        }

        if method == Method::Post && url == "/anima/generate" {
            let slots = slots.clone();
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: AnimaGenJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    let _gl = gpu_lock.lock().unwrap();
                    let variant_key = p.models.variant_key();
                    let detail = p.models.display_detail();
                    let same_loaded = slots.anima_matches_variant(&variant_key);
                    let before_free = slots.free_for(Job::Anima, p.models.low_vram, true);

                    let total_steps = p.steps + if p.alpha_adapter_path.is_some() { 4 } else { 0 };
                    let stage_name = p
                        .stage
                        .as_deref()
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("generate_anima");
                    {
                        let mut g = progress.lock().unwrap();
                        g.begin(stage_name, total_steps);
                        g.preview_meta = p.preview_meta.clone();
                    }
                    let _pg = ProgressGuard(Arc::clone(&progress));

                    let w = (p.width / 16).max(4) * 16;
                    let h = (p.height / 16).max(4) * 16;
                    let init_rgb = match p.init_image_path {
                        Some(ref ip) => Some(load_rgb_resized(ip, Some(w as u32), Some(h as u32))?),
                        None => None,
                    };
                    let noise_mask = match p.noise_mask_path {
                        Some(ref mp) => Some(load_mask_resized(mp, (w / 8) as u32, (h / 8) as u32)?),
                        None => None,
                    };
                    let ref_rgb = match p.ref_image_path {
                        Some(ref rp) => Some(load_rgb_resized(rp, None, None)?),
                        None => None,
                    };
                    let mut ref_slots = Vec::with_capacity(p.ref_slots.len());
                    for slot in p.ref_slots {
                        let rgb = load_rgb_resized(&slot.image_path, None, None)?;
                        let centered = slot.placement.as_deref().map(|pl| {
                            let low = pl.trim().to_ascii_lowercase();
                            low == "centered" || low == "center"
                        });
                        ref_slots.push(RefSlotReq {
                            rgb,
                            mode: slot.mode,
                            mode_blend_to: slot.mode_blend_to,
                            mode_blend: slot.mode_blend,
                            t_index: slot.t_index,
                            centered,
                            offset_ratio: slot.offset_ratio,
                            skip_cross_attn: slot.skip_cross_attn,
                            block_start: slot.block_start,
                            logit_bias: slot.logit_bias,
                            append_kv: slot.append_kv,
                        });
                    }
                    let vace_control_rgb = match p.control_image_path {
                        Some(ref cp) if !cp.trim().is_empty() => {
                            Some(load_rgb_resized(cp, Some(w as u32), Some(h as u32))?)
                        }
                        _ => None,
                    };

                    let directions = p.directions.map(DirectionsJson::into_req).transpose()?;
                    let base_models: ModelPaths = p.models.into();
                    let papify = p.papify;
                    let out_path = p.out_path;
                    let loras: Vec<LoraSpec> = p
                        .loras
                        .into_iter()
                        .map(|l| LoraSpec { path: l.path, strength: l.strength })
                        .collect();

                    let (ow, oh, oc, bytes) = {
                        ensure_sd_engine(&slots, &progress, &variant_key, &detail)?;
                        let gen_req = Gen2DReq {
                            models: base_models,
                            prompt: p.prompt,
                            negative: p.negative,
                            base_prompt: p.base_prompt,
                            fork_steps: p.fork_steps,
                            width: w,
                            height: h,
                            steps: p.steps,
                            cfg: p.cfg,
                            seed: p.seed,
                            sampler: p.sampler,
                            scheduler: p.scheduler,
                            flow_shift: p.flow_shift,
                            loras,
                            init_rgb,
                            denoise: p.denoise,
                            noise_mask,
                            ref_rgb,
                            ref_adapter_path: p.ref_adapter_path,
                            ref_strength: p.ref_strength,
                            ref_slots,
                            alpha_adapter_path: p.alpha_adapter_path,
                            alpha_steps: p.alpha_steps,
                            pixel_tae_path: p.pixel_tae_path,
                            pixel_alpha_tae_path: p.pixel_alpha_tae_path,
                            alpha_tae_path: p.alpha_tae_path,
                            vace_controlnet_path: p.controlnet_path,
                            vace_control_rgb,
                            vace_strength: p.control_strength,
                            vace_start_percent: p.control_start_percent,
                            vace_end_percent: p.control_end_percent,
                            directions,
                        };
                        let guard = slots.sd_slot.lock().unwrap();
                        let eng = guard.as_ref().ok_or("SdEngine unavailable")?;
                        match &papify {
                            Some(pj) if !pj.palette_rgb.is_empty() => {
                                eng.generate_2d_papify(&gen_req, &pj.clone().into())
                            }
                            _ => eng.generate_2d(&gen_req),
                        }?
                    };
                    if !same_loaded {
                        if let (Some(fb), Some(fa)) = (before_free, probe_gpu_vram().free_mb) {
                            if fb > fa {
                                slots.set_slot_vram(EngineSlot::Anima, Some(fb - fa));
                            }
                        }
                    }
                    save_image_bytes(&out_path, ow, oh, oc, &bytes)?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "width": ow,
                        "height": oh,
                        "channels": oc,
                        "elapsed_s": t0.elapsed().as_secs_f64(),
                    }))
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) if sd_ffi::is_cancelled_err(&e) => {
                        let _ = req.respond(json_resp(
                            200,
                            serde_json::json!({
                                "ok": true,
                                "interrupted": true,
                                "elapsed_s": t0.elapsed().as_secs_f64(),
                            }),
                        ));
                    }
                    Err(e) => { let _ = req.respond(json_resp(500, serde_json::json!({"ok": false, "error": e}))); }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/anima/alpha" {
            let slots = slots.clone();
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: AnimaAlphaJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    let _gl = gpu_lock.lock().unwrap();
                    let variant_key = p.models.variant_key();
                    let detail = p.models.display_detail();
                    slots.free_for(Job::Anima, p.models.low_vram, true);

                    progress.lock().unwrap().begin("generate_anima", p.steps);
                    progress.lock().unwrap().set_subpass("Cutting out alpha", 0, true);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    let (w, h, rgb) = load_rgb_resized(&p.image_path, None, None)?;
                    let base_models: ModelPaths = p.models.into();

                    let rgba = {
                        ensure_sd_engine(&slots, &progress, &variant_key, &detail)?;
                        let guard = slots.sd_slot.lock().unwrap();
                        let eng = guard.as_ref().ok_or("SdEngine unavailable")?;
                        eng.extract_alpha(&AlphaReq {
                            alpha_tae_path: p.alpha_tae_path,
                            pixel_alpha_tae_path: p.pixel_alpha_tae_path,
                            models: base_models,
                            adapter_path: p.adapter_path.clone(),
                            width: w,
                            height: h,
                            rgb,
                            steps: p.steps,
                            seed: p.seed,
                        })?
                    };
                    save_image_bytes(&p.out_path, w, h, 4, &rgba)?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "width": w,
                        "height": h,
                        "elapsed_s": t0.elapsed().as_secs_f64(),
                    }))
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) if sd_ffi::is_cancelled_err(&e) => {
                        let _ = req.respond(json_resp(
                            200,
                            serde_json::json!({
                                "ok": true,
                                "interrupted": true,
                                "elapsed_s": t0.elapsed().as_secs_f64(),
                            }),
                        ));
                    }
                    Err(e) => { let _ = req.respond(json_resp(500, serde_json::json!({"ok": false, "error": e}))); }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/anima/mvpaint" {
            let slots = slots.clone();
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: AnimaMvPaintJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    if p.out_paths.len() != 6 {
                        return Err("out_paths must contain 6 paths".into());
                    }
                    let _gl = gpu_lock.lock().unwrap();
                    let variant_key = p.models.variant_key();
                    let detail = p.models.display_detail();
                    slots.free_for(Job::AnimaMvPaint, p.models.low_vram, true);

                    progress.lock().unwrap().begin("paint_views", p.steps);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    let (meta, msk, mv_req) = prepare_mvpaint_req(&p, &progress)?;

                    let views = {
                        ensure_sd_engine(&slots, &progress, &variant_key, &detail)?;
                        let guard = slots.sd_slot.lock().unwrap();
                        let eng = guard.as_ref().ok_or("SdEngine unavailable")?;
                        match &p.papify {
                            Some(pj) if !pj.palette_rgb.is_empty() => {
                                eng.mvpaint_papify(&mv_req, &msk, &pj.clone().into())
                            }
                            _ => eng.mvpaint(&mv_req),
                        }?
                    };

                    let out_res = p.out_res.unwrap_or(meta.h0);
                    for v in 0..6 {
                        let full = mvpaint::uncrop_to_canvas(&views[v], p.res, meta, out_res);
                        save_image_bytes(&p.out_paths[v], out_res, out_res, 3, &full)?;
                    }
                    Ok(serde_json::json!({
                        "ok": true,
                        "res": out_res,
                        "crop": { "h0": meta.h0, "crop_side": meta.crop_side, "c0": meta.c0 },
                        "elapsed_s": t0.elapsed().as_secs_f64(),
                    }))
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) if sd_ffi::is_cancelled_err(&e) => {
                        let _ = req.respond(json_resp(
                            200,
                            serde_json::json!({
                                "ok": true,
                                "interrupted": true,
                                "elapsed_s": t0.elapsed().as_secs_f64(),
                            }),
                        ));
                    }
                    Err(e) => { let _ = req.respond(json_resp(500, serde_json::json!({"ok": false, "error": e}))); }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/paint/hunyuan" {
            let slots = slots.clone();
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: Hy3dPaintJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    let n_views = p.normal_paths.len();
                    if n_views == 0
                        || p.position_paths.len() != n_views
                        || p.camera_info_gen.len() != n_views
                        || p.out_paths.len() != n_views
                    {
                        return Err("normal_paths, position_paths, camera_info_gen, and out_paths must have matching non-zero length".into());
                    }
                    let _gl = gpu_lock.lock().unwrap();
                    paint_cancel.store(false, Ordering::Relaxed);
                    progress.lock().unwrap().begin("paint_views", p.steps);
                    let _pg = ProgressGuard(Arc::clone(&progress));

                    let already = slots.is_loaded(EngineSlot::Hy3dPaint);
                    let before_free = slots.free_for(Job::PaintHunyuan, false, true);

                    let (_, _, ref_rgb) =
                        load_rgb_resized(&p.ref_image_path, Some(p.res as u32), Some(p.res as u32))?;
                    let view_bytes = p.res * p.res * 3;
                    let mut normals_rgb = Vec::with_capacity(n_views * view_bytes);
                    let mut positions_rgb = Vec::with_capacity(n_views * view_bytes);
                    for v in 0..n_views {
                        let (_, _, nb) = load_rgb_resized(
                            &p.normal_paths[v],
                            Some(p.res as u32),
                            Some(p.res as u32),
                        )?;
                        let (_, _, pb) = load_rgb_resized(
                            &p.position_paths[v],
                            Some(p.res as u32),
                            Some(p.res as u32),
                        )?;
                        normals_rgb.extend_from_slice(&nb);
                        positions_rgb.extend_from_slice(&pb);
                    }

                    let paint_req = Hy3dPaintReq {
                        model_dir: p.model_dir.clone(),
                        n_views,
                        res: p.res,
                        steps: p.steps,
                        guidance_scale: p.guidance_scale,
                        seed: p.seed,
                        ref_rgb,
                        normals_rgb,
                        positions_rgb,
                        camera_info_gen: p.camera_info_gen,
                    };
                    let detail = Path::new(&p.model_dir)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("hy3d_paint")
                        .to_string();

                    sd_ffi::set_hy3d_paint_low_vram(p.low_vram);
                    sd_ffi::set_hy3d_paint_preview_tae(Some(p.preview_tae_path.as_str()))?;
                    slots.hy3d_paint_loaded.store(true, Ordering::Relaxed);
                    *slots.hy3d_paint_detail.lock().unwrap() = detail;
                    let views = sd_ffi::run_hy3d_paint(&paint_req, Arc::clone(&progress), Arc::clone(&paint_cancel))?;
                    if !already {
                        if let (Some(fb), Some(fa)) = (before_free, probe_gpu_vram().free_mb) {
                            if fb > fa {
                                slots.set_slot_vram(EngineSlot::Hy3dPaint, Some(fb - fa));
                            }
                        }
                    }
                    for v in 0..n_views {
                        save_image_bytes(&p.out_paths[v], p.res, p.res, 3, &views[v])?;
                    }
                    Ok(serde_json::json!({
                        "ok": true,
                        "n_views": n_views,
                        "res": p.res,
                        "elapsed_s": t0.elapsed().as_secs_f64(),
                    }))
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) if sd_ffi::is_cancelled_err(&e) => {
                        let _ = req.respond(json_resp(
                            200,
                            serde_json::json!({
                                "ok": true,
                                "interrupted": true,
                                "elapsed_s": t0.elapsed().as_secs_f64(),
                            }),
                        ));
                    }
                    Err(e) => { let _ = req.respond(json_resp(500, serde_json::json!({"ok": false, "error": e}))); }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/rig/generate" {
            let cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            let slots = slots.clone();
            std::thread::spawn(move || {
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: super::skintokens::RigRequest = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    let _gl = gpu_lock.lock().unwrap();
                    cancel.store(false, Ordering::Relaxed);
                    progress.lock().unwrap().begin("rig", 0);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    slots.free_for(Job::Rig, false, false);
                    super::skintokens::run(p, &cancel)?;
                    Ok(serde_json::json!({"ok": true}))
                })();
                let (code, value) = match result {
                    Ok(v) => (200, v),
                    Err(e) if e == "cancelled" => (200, serde_json::json!({"ok": true, "interrupted": true})),
                    Err(e) => (500, serde_json::json!({"ok": false, "error": e})),
                };
                let _ = req.respond(json_resp(code, value));
            });
            continue;
        }

        if method == Method::Post && url == "/hy3d/generate" {
            let slots = slots.clone();
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: Hy3dGenJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    let _gl = gpu_lock.lock().unwrap();
                    paint_cancel.store(false, Ordering::Relaxed);
                    progress.lock().unwrap().begin("generate_highpoly", 0);
                    let _pg = KeepPreviewProgressGuard(Arc::clone(&progress));
                    let tier_gb = worker_tier_gb();
                    let already = slots.is_loaded(EngineSlot::Hy3d);
                    let before_free = slots.free_for(Job::Hy3dGenerate, false, p.keep_loaded);

                    let img = image::open(&p.image_path)
                        .map_err(|e| format!("open {}: {}", p.image_path, e))?;
                    let mut req_3d = Hy3dReq {
                        model_dir: PathBuf::from(&p.model_dir),
                        image: img,
                        out_glb: PathBuf::from(&p.out_glb),
                        out_latent_bin: p.out_latent_bin.map(PathBuf::from),
                        octree: p.octree,
                        steps: p.steps,
                        seed: p.seed,
                        keep_sessions: p.keep_loaded && tier_gb >= 24,
                    };
                    let res = match hy3d::generate_3d(&req_3d, &progress, &paint_cancel) {
                        Ok(r) => r,
                        Err(e) if is_gpu_oom_err(&e) => {
                            slots.hy3d_oom_retry("shape generate", &e);
                            req_3d.keep_sessions = false;
                            hy3d::generate_3d(&req_3d, &progress, &paint_cancel)?
                        }
                        Err(e) => return Err(e),
                    };
                    if !already && hy3d::sessions_loaded() {
                        if let (Some(fb), Some(fa)) = (before_free, probe_gpu_vram().free_mb) {
                            if fb > fa {
                                slots.set_slot_vram(EngineSlot::Hy3d, Some(fb - fa));
                            }
                        }
                    }
                    Ok(serde_json::json!({
                        "ok": true,
                        "verts": res.num_verts,
                        "faces": res.num_faces,
                        "elapsed_s": t0.elapsed().as_secs_f64(),
                    }))
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) if sd_ffi::is_cancelled_err(&e) => {
                        let _ = req.respond(json_resp(
                            200,
                            serde_json::json!({
                                "ok": true,
                                "interrupted": true,
                                "elapsed_s": t0.elapsed().as_secs_f64(),
                            }),
                        ));
                    }
                    Err(e) => { let _ = req.respond(json_resp(500, serde_json::json!({"ok": false, "error": e}))); }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/hy3d/remesh" {
            let slots = slots.clone();
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let result = (|| -> Result<serde_json::Value, String> {
                    let body = read_body(&mut req)?;
                    let p: Hy3dRemeshJson = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
                    let _gl = gpu_lock.lock().unwrap();
                    paint_cancel.store(false, Ordering::Relaxed);
                    progress.lock().unwrap().begin("remesh_from_latents", 0);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    let tier_gb = worker_tier_gb();
                    slots.free_for(Job::Hy3dRemesh, false, p.keep_loaded);

                    let mut remesh_req = Hy3dRemeshReq {
                        model_dir: PathBuf::from(&p.model_dir),
                        latent_bin: PathBuf::from(&p.latent_bin),
                        out_glb: PathBuf::from(&p.out_glb),
                        octree: p.octree,
                        keep_sessions: p.keep_loaded && tier_gb >= 24,
                    };
                    let (res, carved) = match hy3d::remesh_3d_with_cuts(&remesh_req, &p.cuts_raw, &progress, &paint_cancel) {
                        Ok(v) => v,
                        Err(e) if is_gpu_oom_err(&e) => {
                            slots.hy3d_oom_retry("remesh", &e);
                            remesh_req.keep_sessions = false;
                            hy3d::remesh_3d_with_cuts(&remesh_req, &p.cuts_raw, &progress, &paint_cancel)?
                        }
                        Err(e) => return Err(e),
                    };
                    Ok(serde_json::json!({
                        "ok": true,
                        "verts": res.num_verts,
                        "faces": res.num_faces,
                        "carved": carved,
                        "elapsed_s": t0.elapsed().as_secs_f64(),
                    }))
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) if sd_ffi::is_cancelled_err(&e) => {
                        let _ = req.respond(json_resp(
                            200,
                            serde_json::json!({
                                "ok": true,
                                "interrupted": true,
                                "elapsed_s": t0.elapsed().as_secs_f64(),
                            }),
                        ));
                    }
                    Err(e) => { let _ = req.respond(json_resp(500, serde_json::json!({"ok": false, "error": e}))); }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/onnx/run" {
            let slots = slots.clone();
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let result = (|| -> Result<serde_json::Value, onnx_plugin::OnnxError> {
                    let body = read_body(&mut req).map_err(onnx_plugin::OnnxError::bad_req)?;
                    let p: OnnxRunJson = serde_json::from_slice(&body)
                        .map_err(|e| onnx_plugin::OnnxError::bad_req(e.to_string()))?;
                    let _gl = gpu_lock.lock().unwrap();
                    paint_cancel.store(false, Ordering::Relaxed);
                    progress.lock().unwrap().begin("onnx_run", 0);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    let gpu_mode = onnx_plugin::uses_gpu(&p.device);
                    let before_free = if gpu_mode { slots.free_for(Job::Onnx, false, true) } else { None };
                    let out = onnx_plugin::run_onnx(p, &paint_cancel, &progress)?;
                    if gpu_mode && onnx_plugin::sessions_loaded() {
                        if let (Some(fb), Some(fa)) = (before_free, probe_gpu_vram().free_mb) {
                            if fb > fa {
                                slots.set_slot_vram(EngineSlot::OnnxPlugin, Some(fb - fa));
                            }
                        }
                    }
                    Ok(out)
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) => {
                        let _ = req.respond(json_resp(
                            e.status,
                            serde_json::json!({"ok": false, "error": e.message}),
                        ));
                    }
                }
            });
            continue;
        }

        if method == Method::Post && url == "/onnx/generate" {
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let result = (|| -> Result<serde_json::Value, onnx_plugin::OnnxError> {
                    let body = read_body(&mut req).map_err(onnx_plugin::OnnxError::bad_req)?;
                    let p: OnnxGenJson = serde_json::from_slice(&body)
                        .map_err(|e| onnx_plugin::OnnxError::bad_req(e.to_string()))?;
                    let _gl = gpu_lock.lock().unwrap();
                    paint_cancel.store(false, Ordering::Relaxed);
                    progress.lock().unwrap().begin("onnx_generate", p.max_tokens);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    onnx_plugin::generate_onnx(p, &paint_cancel, &progress)
                })();
                match result {
                    Ok(v) => { let _ = req.respond(json_resp(200, v)); }
                    Err(e) => {
                        let _ = req.respond(json_resp(
                            e.status,
                            serde_json::json!({"ok": false, "error": e.message}),
                        ));
                    }
                }
            });
            continue;
        }

        #[cfg(not(feature = "llm"))]
        if method == Method::Post && (url == "/llm/load" || url == "/llm/generate") {
            let _ = req.respond(json_resp(404, serde_json::json!({
                "ok": false, "error": "This build has no built-in language engine."
            })));
            continue;
        }

        #[cfg(feature = "llm")]
        if method == Method::Post && url == "/llm/load" {
            let slots = slots.clone();
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                let parsed = (|| -> Result<llm::LoadRequest, llm::LlmError> {
                    let body = read_body(&mut req).map_err(llm::LlmError::bad_req)?;
                    let p: llm::LoadRequest = serde_json::from_slice(&body)
                        .map_err(|e| llm::LlmError::bad_req(e.to_string()))?;
                    p.want()?;
                    llm::check(&p.model_path, p.n_ctx)?;
                    Ok(p)
                })();
                let p = match parsed {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = req.respond(json_resp(e.status, llm_error_json(&e)));
                        return;
                    }
                };
                let result = (|| -> Result<serde_json::Value, llm::LlmError> {
                    let _gl = gpu_lock.lock().unwrap();
                    paint_cancel.store(false, Ordering::Relaxed);
                    slots.free_for(Job::Llm, false, true);
                    progress.lock().unwrap().begin("llm_load", 0);
                    let _pg = ProgressGuard(Arc::clone(&progress));
                    llm::load(p, &paint_cancel, &progress, &mut || slots.free_for_llm())
                })();
                let (code, value) = match result {
                    Ok(v) => (200, v),
                    Err(e) if e.is_cancelled() => (200, serde_json::json!({"ok": true, "interrupted": true})),
                    Err(e) => (e.status, llm_error_json(&e)),
                };
                let _ = req.respond(json_resp(code, value));
            });
            continue;
        }

        #[cfg(feature = "llm")]
        if method == Method::Post && url == "/llm/generate" {
            let slots = slots.clone();
            let paint_cancel = Arc::clone(&paint_cancel);
            let progress = Arc::clone(&progress);
            let gpu_lock = Arc::clone(&gpu_lock);
            std::thread::spawn(move || {
                // Validate before acquiring gpu_lock or opening the SSE stream.
                let parsed = (|| -> Result<llm::GenerateRequest, llm::LlmError> {
                    let body = read_body(&mut req).map_err(llm::LlmError::bad_req)?;
                    let p: llm::GenerateRequest = serde_json::from_slice(&body)
                        .map_err(|e| llm::LlmError::bad_req(e.to_string()))?;
                    llm::validate_generate_request(&p)?;
                    Ok(p)
                })();
                let p = match parsed {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = req.respond(json_resp(e.status, llm_error_json(&e)));
                        return;
                    }
                };

                let streaming = p.stream;
                let _gl = gpu_lock.lock().unwrap();
                paint_cancel.store(false, Ordering::Relaxed);
                slots.free_for(Job::Llm, false, true);
                progress.lock().unwrap().begin("llm", 0);
                let _pg = ProgressGuard(Arc::clone(&progress));
                let run = |p: llm::GenerateRequest, on_event: Option<&mut dyn FnMut(llm::StreamEvent<'_>)>| {
                    llm::generate_with_stream(p, &paint_cancel, &progress, on_event, &mut || slots.free_for_llm())
                };

                if streaming {
                    let use_chunked = *req.http_version() > tiny_http::HTTPVersion::from((1, 0));
                    let writer = req.into_writer();
                    let Ok(mut sse) = SseWriter::start(writer, use_chunked) else {
                        return;
                    };
                    let cancel_ref = Arc::clone(&paint_cancel);
                    let mut on_event = |ev: llm::StreamEvent<'_>| {
                        if !sse.send_json(&llm_event_json(&ev)) {
                            cancel_ref.store(true, Ordering::Relaxed);
                        }
                    };
                    let ev = match run(p, Some(&mut on_event)) {
                        Ok(done) => done,
                        Err(e) => {
                            let mut ev = llm_error_json(&e);
                            ev["type"] = "error".into();
                            ev["status"] = e.status.into();
                            ev
                        }
                    };
                    let _ = sse.send_json(&ev);
                    sse.finish();
                } else {
                    let (code, value) = match run(p, None) {
                        Ok(v) => (200, v),
                        Err(e) if e.is_cancelled() => (200, serde_json::json!({"ok": true, "interrupted": true})),
                        Err(e) => (e.status, llm_error_json(&e)),
                    };
                    let _ = req.respond(json_resp(code, value));
                }
            });
            continue;
        }

        let _ = req.respond(json_resp(404, serde_json::json!({"ok": false, "error": "not found"})));
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoise_total_steps_truncates_like_comfyui() {
        assert_eq!(sd_ffi::denoise_total_steps(5, 0.65), 7);
        assert_eq!(sd_ffi::denoise_total_steps(6, 0.6), 10);
        assert_eq!(sd_ffi::denoise_total_steps(4, 0.5), 8);
        assert_eq!(sd_ffi::denoise_total_steps(8, 0.99), 8);
    }

    #[test]
    fn directions_parse_and_word_span() {
        let p: AnimaGenJson = serde_json::from_str(
            r#"{"models":{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors"},"prompt":"p","width":512,"height":512,"steps":8,"out_path":"o.png","directions":{"start_percent":0.125,"blocks":[10,27],"items":[{"words":"toy","strength":-1.5}]}}"#,
        )
        .unwrap();
        let d = p.directions.unwrap().into_req().unwrap();
        assert_eq!((d.block_start, d.block_end, d.items[0].strength), (10, 27, -1.5));
        let bad: DirectionsJson =
            serde_json::from_str(r#"{"start_percent":0.1,"blocks":[20,10],"items":[]}"#).unwrap();
        assert!(bad.into_req().is_err());

        // The words' tokens sit between the prompt's start and its end-of-text token.
        assert_eq!(sd_ffi::added_span(&[5, 6, 1], &[5, 6, 9, 8, 1]), Some((2, 4)));
        assert_eq!(sd_ffi::added_span(&[5, 6, 1], &[5, 6, 1]), None);
    }

    #[test]
    fn constant_time_bearer_verification() {
        let secret = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(constant_time_eq(secret.as_bytes(), secret.as_bytes()));
        assert!(!constant_time_eq(secret.as_bytes(), b"short"));
        let mut flipped = secret.as_bytes().to_vec();
        flipped[31] ^= 0x01;
        assert!(!constant_time_eq(secret.as_bytes(), &flipped));

        assert!(verify_bearer_header(Some(&format!("Bearer {}", secret)), secret));
        assert!(verify_bearer_header(Some(&format!("bearer {}", secret)), secret));
        assert!(!verify_bearer_header(None, secret));
        assert!(!verify_bearer_header(Some(secret), secret));
        assert!(!verify_bearer_header(Some("Basic dXNlcjpwYXNz"), secret));
        assert!(!verify_bearer_header(Some("Bearer wrong"), secret));
    }

    #[test]
    fn non_loopback_host_refuses_empty_token() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("localhost"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.10"));
        assert_eq!(run_worker_with_opts("0.0.0.0", 0, None), 2);
        assert_eq!(run_worker_with_opts("0.0.0.0", 0, Some("   ".to_string())), 2);
    }

    #[test]
    fn lora_merge_mode_parsing_and_variant_keys() {
        use sd_ffi::LoraMergeMode;

        assert_eq!(LoraMergeMode::from_wire(None), LoraMergeMode::Runtime);
        assert_eq!(LoraMergeMode::from_wire(Some("")), LoraMergeMode::Runtime);
        assert_eq!(LoraMergeMode::from_wire(Some("runtime")), LoraMergeMode::Runtime);
        assert_eq!(LoraMergeMode::from_wire(Some("q8")), LoraMergeMode::Q8);
        assert_eq!(LoraMergeMode::from_wire(Some("fp16")), LoraMergeMode::Fp16);

        assert_eq!(LoraMergeMode::Runtime.dit_wtype_arg(), "");
        assert_eq!(LoraMergeMode::Q8.dit_wtype_arg(), "");
        assert_eq!(LoraMergeMode::Fp16.dit_wtype_arg(), r#", wtype = "f16""#);

        assert_eq!(LoraMergeMode::Runtime.positive_lora_mode("anima-Q8_0.gguf", false), "at_runtime");
        assert_eq!(LoraMergeMode::Runtime.positive_lora_mode("anima.safetensors", false), "immediately");
        assert_eq!(LoraMergeMode::Runtime.positive_lora_mode("anima.safetensors", true), "at_runtime");
        assert_eq!(LoraMergeMode::Q8.positive_lora_mode("anima-Q8_0.gguf", true), "immediately");
        assert_eq!(LoraMergeMode::Fp16.positive_lora_mode("anima-Q8_0.gguf", false), "immediately");

        // Omitted lora_merge defaults to Runtime; switching modes produces distinct variant keys.
        let m_omitted: ModelsJson = serde_json::from_str(
            r#"{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors"}"#,
        )
        .unwrap();
        let m_q8: ModelsJson = serde_json::from_str(
            r#"{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors","lora_merge":"q8"}"#,
        )
        .unwrap();
        let m_fp16: ModelsJson = serde_json::from_str(
            r#"{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors","lora_merge":"fp16"}"#,
        )
        .unwrap();
        assert_ne!(m_omitted.variant_key(), m_q8.variant_key());
        assert_ne!(m_q8.variant_key(), m_fp16.variant_key());
        let mp: ModelPaths = m_omitted.into();
        assert_eq!(mp.lora_merge, LoraMergeMode::Runtime);
        let mp_fp16: ModelPaths = m_fp16.into();
        assert_eq!(mp_fp16.lora_merge, LoraMergeMode::Fp16);
    }

    #[test]
    fn gpu_oom_detection_catches_webgpu_buffer_failures() {
        assert!(is_gpu_oom_err("vkAllocateMemory failed with VK_ERROR_OUT_OF_DEVICE_MEMORY"));
        assert!(is_gpu_oom_err("dit_turbo step 0: WebGPU error scope failed. type=2. [Invalid Buffer (unlabeled)] is invalid"));
        assert!(is_gpu_oom_err("CUDA out of memory"));
        assert!(!is_gpu_oom_err("Missing HY3D model file dit_turbo_q8_0.gguf in models/hy3d_shape"));
    }

    #[test]
    fn residency_table_matches_the_owner_tuned_rules() {
        use EngineSlot::*;
        let free = |job, tier, low, keep| always_free(job, tier, low, keep);
        // Anima keeps HY3D and the LLM on 24 GB+ unless the request runs low on memory; never paint.
        assert_eq!(free(Job::Anima, 24, false, true), [Hy3dPaint]);
        assert_eq!(free(Job::Anima, 24, true, true), [Hy3d, Llm, Hy3dPaint]);
        assert_eq!(free(Job::Anima, 16, false, true), [Hy3d, Llm, Hy3dPaint]);
        // Six-view painting and HunyuanPaint free the others on every card; paint keeps itself.
        assert_eq!(free(Job::AnimaMvPaint, 48, false, true), [Hy3d, Llm, Hy3dPaint]);
        assert_eq!(free(Job::PaintHunyuan, 48, false, true), [Hy3d, Llm, Anima]);
        assert_eq!(free(Job::Rig, 48, false, true), [Hy3d, Llm, Anima, Hy3dPaint]);
        // HY3D keeps Anima on 16 GB+ and the LLM on 24 GB+ when asked to keep things loaded.
        assert_eq!(free(Job::Hy3dGenerate, 24, false, true), [Hy3dPaint]);
        assert_eq!(free(Job::Hy3dGenerate, 16, false, true), [Llm, Hy3dPaint]);
        assert_eq!(free(Job::Hy3dGenerate, 12, false, true), [Anima, Llm, Hy3dPaint]);
        // A shape request that does not keep models loaded frees every slot, including shape.
        assert_eq!(free(Job::Hy3dGenerate, 48, false, false), EngineSlot::ALL);
        assert_eq!(free(Job::Hy3dRemesh, 8, true, false), EngineSlot::ALL);
        assert!(free(Job::Hy3dRemesh, 8, true, true).is_empty());
        assert!(free(Job::Onnx, 8, true, false).is_empty());
        // Below 16 GB the LLM gets the GPU to itself.
        assert_eq!(free(Job::Llm, 16, false, true), [Hy3dPaint]);
        assert_eq!(free(Job::Llm, 12, false, true), [Hy3d, Anima, Hy3dPaint]);
    }

    #[test]
    fn vram_numbers_describe_the_adapter_hy3d_uses() {
        let dev = |i: usize, name: &str, discrete: bool, total: f64| devices::GpuDeviceInfo {
            index: i,
            name: name.into(),
            description: name.into(),
            discrete,
            vram_total_mb: total,
            vram_used_mb: 0.0,
            vram_free_mb: total,
        };
        let igpu_first = [dev(0, "Intel UHD Graphics", false, 2048.0), dev(1, "RTX 3060", true, 12288.0)];
        assert_eq!(pick_primary_device(&igpu_first).unwrap().index, 1);
        // Two discrete cards: the first, as for the worker's ONNX adapter.
        let dual = [dev(0, "RX 7600", true, 8192.0), dev(1, "RTX 4090", true, 24576.0)];
        assert_eq!(pick_primary_device(&dual).unwrap().index, 0);
        let software = [dev(0, "llvmpipe (LLVM 17.0.6, 256 bits)", true, 4096.0), dev(1, "Radeon 780M", false, 2048.0)];
        assert_eq!(pick_primary_device(&software).unwrap().index, 1);
        // A memory reading matters first: the numbers have to come from somewhere.
        let unread = [dev(0, "RTX 3060", true, 0.0), dev(1, "Intel UHD Graphics", false, 2048.0)];
        assert_eq!(pick_primary_device(&unread).unwrap().index, 1);
        assert!(pick_primary_device(&[]).is_none());
    }

    fn fake_probe(free_mb: f64) -> VramProbe {
        VramProbe { devices: Vec::new(), total_mb: Some(12288.0), used_mb: Some(12288.0 - free_mb), free_mb: Some(free_mb), source: "test" }
    }

    #[test]
    fn free_for_frees_the_table_then_measures_once() {
        let slots = WorkerSlots::new();
        let mut probes = 0;
        let mut probe = || {
            probes += 1;
            fake_probe(9000.0)
        };
        // Nothing resident: nothing to free, one measurement, whatever the free memory.
        assert_eq!(slots.free_for_with(Job::Llm, false, true, 12, &mut probe), Some(9000.0));
        assert_eq!(probes, 1);
        let mut probe = || fake_probe(100.0);
        assert_eq!(slots.free_for_with(Job::Hy3dGenerate, false, true, 24, &mut probe), Some(100.0));
        // Unknown free memory frees nothing extra either: only the table decides.
        let mut probe = || VramProbe { devices: Vec::new(), total_mb: None, used_mb: None, free_mb: None, source: "unknown" };
        assert_eq!(slots.free_for_with(Job::Onnx, false, true, 8, &mut probe), None);
    }

    #[test]
    #[cfg(feature = "llm")]
    fn sse_writer_emits_named_chunked_sse_frames() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut sse = SseWriter::start(&mut buf, true).unwrap();
            assert!(sse.send_json(&llm_event_json(&llm::StreamEvent::Phase { detail: "Writing", fraction: 0.0 })));
            assert!(sse.send_json(&llm_event_json(&llm::StreamEvent::Delta("hi"))));
            let call = serde_json::json!({"id": "call_1", "type": "function", "function": {"name": "t", "arguments": "{}"}});
            assert!(sse.send_json(&llm_event_json(&llm::StreamEvent::ToolCall(&call))));
            assert!(sse.send_json(&serde_json::json!({"plain": 1})));
            sse.finish();
        }
        let wire = String::from_utf8(buf).unwrap();
        assert!(wire.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"));
        assert!(wire.contains("Transfer-Encoding: chunked\r\n"));
        // Each named frame's data, whatever order serde_json keeps the keys in.
        let frame = |name: &str| -> serde_json::Value {
            let head = format!("event: {name}\ndata: ");
            let start = wire.find(&head).unwrap_or_else(|| panic!("no {name} frame")) + head.len();
            let end = start + wire[start..].find("\n\n").unwrap();
            serde_json::from_str(&wire[start..end]).unwrap()
        };
        assert_eq!(frame("phase"), serde_json::json!({"type": "phase", "detail": "Writing", "fraction": 0.0}));
        assert_eq!(frame("delta"), serde_json::json!({"type": "delta", "delta": "hi"}));
        assert_eq!(
            frame("tool_call"),
            serde_json::json!({"id": "call_1", "type": "tool_call", "function": {"name": "t", "arguments": "{}"}})
        );
        assert!(wire.contains("\r\ndata: {\"plain\":1}\n\n"));
        assert!(wire.ends_with("0\r\n\r\n"));
    }

    #[test]
    #[cfg(feature = "llm")]
    fn llm_errors_say_when_the_prompt_is_too_long() {
        let long = llm_error_json(&llm::LlmError::too_long("too long"));
        assert_eq!(long["too_long"], true);
        assert_eq!(long["code"], "too_long");
        assert!(llm_error_json(&llm::LlmError::out_of_memory("oom")).get("too_long").is_none());
    }

    #[test]
    fn anima_gen_json_parses_fork_fields() {
        let base: AnimaGenJson = serde_json::from_str(
            r#"{"models":{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors"},"prompt":"p","width":512,"height":512,"steps":8,"out_path":"o.png"}"#,
        )
        .unwrap();
        assert_eq!(base.base_prompt, None);
        assert_eq!(base.fork_steps, 0);
        assert_eq!(base.alpha_steps, 4);

        let forked: AnimaGenJson = serde_json::from_str(
            r#"{"models":{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors"},"prompt":"p2","base_prompt":"p1","fork_steps":1,"alpha_steps":2,"width":512,"height":512,"steps":8,"out_path":"o.png"}"#,
        )
        .unwrap();
        assert_eq!(forked.base_prompt.as_deref(), Some("p1"));
        assert_eq!(forked.fork_steps, 1);
        assert_eq!(forked.alpha_steps, 2);
        assert!(forked.ref_slots.is_empty());

        let with_slots: AnimaGenJson = serde_json::from_str(
            r#"{"models":{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors"},"prompt":"p","width":512,"height":512,"steps":8,"out_path":"o.png","ref_adapter_path":"sr.safetensors","ref_slots":[{"image_path":"r1.png","mode":"char","mode_blend_to":"cs","mode_blend":0.3,"placement":"centered","logit_bias":0.5},{"image_path":"r2.png","mode":"style","block_start":10}]}"#,
        )
        .unwrap();
        assert_eq!(with_slots.ref_slots.len(), 2);
        assert_eq!(with_slots.ref_slots[0].mode.as_deref(), Some("char"));
        assert_eq!(with_slots.ref_slots[0].mode_blend_to.as_deref(), Some("cs"));
        assert!((with_slots.ref_slots[0].mode_blend - 0.3).abs() < 1e-6);
        assert!((with_slots.ref_slots[0].logit_bias - 0.5).abs() < 1e-6);
        assert_eq!(with_slots.ref_slots[1].block_start, 10);
    }

    #[test]
    fn papify_json_defaults_and_masked_projection() {
        // Minimal PapifyJson uses documented defaults
        let pj: PapifyJson =
            serde_json::from_str(r#"{"palette_rgb":[[255,0,0],[0,0,255]]}"#).unwrap();
        assert_eq!(pj.palette_rgb, vec![[255, 0, 0], [0, 0, 255]]);
        assert_eq!(pj.block_size, 4);
        assert_eq!(pj.project_steps, vec![3, 5, 6]);
        assert_eq!(pj.blend_gamma, 1.0);
        assert!(pj.use_potts);
        assert_eq!(pj.alpha_probe_steps, 1);
        assert!(pj.alpha_probe_refresh);
        assert!(pj.alpha_probe_reuse_final);

        // Optional papify field parses cleanly inside AnimaGenJson
        let with_pap: AnimaGenJson = serde_json::from_str(
            r#"{"models":{"dit_path":"a.gguf","text_path":"t.gguf","vae_path":"v.safetensors"},"prompt":"p","width":512,"height":512,"steps":8,"out_path":"o.png","papify":{"palette_rgb":[[10,20,30]]}}"#,
        )
        .unwrap();
        assert!(with_pap.papify.is_some());
        assert_eq!(with_pap.papify.unwrap().block_size, 4);

        // Masked pap_project_rgb snaps foreground to palette and leaves background untouched
        let (h, w) = (8usize, 8usize);
        let bg = [10u8, 200u8, 30u8];
        let mut rgb = vec![0u8; h * w * 3];
        let mut msk = vec![0.0f32; h * w];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x < 4 {
                    msk[i] = 1.0;
                    let c = if y < 4 { [240u8, 18, 12] } else { [16u8, 22, 238] };
                    rgb[i * 3..i * 3 + 3].copy_from_slice(&c);
                } else {
                    msk[i] = 0.0;
                    rgb[i * 3..i * 3 + 3].copy_from_slice(&bg);
                }
            }
        }
        let opts: PapifyOpts = pj.into();
        let projected = sd_ffi::pap_project_rgb(h, w, &rgb, Some(&msk), &opts).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let px = &projected[i * 3..i * 3 + 3];
                if x < 4 {
                    let expected = if y < 4 { [255u8, 0, 0] } else { [0u8, 0, 255] };
                    assert_eq!(px, &expected, "foreground pixel ({x},{y}) snapped to palette");
                } else {
                    assert_eq!(px, &bg, "background pixel ({x},{y}) must stay untouched");
                }
            }
        }
    }

    #[test]
    fn health_json_uses_generic_loaded_map_without_legacy_booleans() {
        let slots = WorkerSlots::new();
        slots.hy3d_paint_loaded.store(true, Ordering::Relaxed);
        *slots.hy3d_paint_detail.lock().unwrap() = "paint-gguf".to_string();
        slots.set_slot_vram(EngineSlot::Hy3dPaint, Some(2048.0));

        let health = slots.health_json_with(fake_probe(4000.0), "vulkan", &[("GPU".into(), "Test GPU".into())]);
        assert_eq!(health["ok"], true);
        assert_eq!(health["backend"], "vulkan");
        assert_eq!(health["vram"]["free_mb"], 4000.0);
        assert_eq!(health["devices"][0]["name"], "Test GPU");
        let loaded = health["loaded"].as_object().expect("loaded map");
        assert_eq!(loaded["hy3d_paint"]["vram_mb"], 2048.0);
        assert_eq!(loaded["hy3d_paint"]["detail"], "paint-gguf");
        for retired in [
            "sd_loaded",
            "hy3d_loaded",
            "hy3d_paint_loaded",
            "plugin_onnx_loaded",
            "llm_loaded",
        ] {
            assert!(
                health.get(retired).is_none(),
                "retired /health boolean '{retired}' must be absent"
            );
        }
    }
}
