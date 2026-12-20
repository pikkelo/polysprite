//! Memory-safe Rust FFI wrapper around statically linked `stable-diffusion.cpp` (`ggml-vulkan` / `ggml-metal`)
//! and Polysprite's Anima extensions (`polysprite_anima.h`).

use std::ffi::{CStr, CString};
use std::io::Cursor;
use std::os::raw::{c_char, c_float, c_int, c_void};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use base64::Engine as _;
use image::{DynamicImage, ImageFormat, RgbImage, RgbaImage};

// --- Raw C ABI from stable-diffusion.h & polysprite_anima.h ---

#[repr(C)]
struct SdDglCtx {
    _private: [u8; 0],
}
#[repr(C)]
struct SdDglResult {
    _private: [u8; 0],
}
#[repr(C)]
struct SdTensor {
    _private: [u8; 0],
}

#[repr(C)]
struct SdDglTensorInput {
    name: *const c_char,
    tensor: *const SdTensor,
}

#[repr(C)]
struct SdGenerationProgress {
    stage: *const c_char,
    detail: *const c_char,
    unit: *const c_char,
    sample_pass: c_int,
    completed: i64,
    total: i64,
}

#[repr(C)]
struct SdPreviewInfo {
    sample_pass: c_int,
    total_steps: c_int,
}

type SdGenerationProgressCb =
    Option<extern "C" fn(progress: *const SdGenerationProgress, data: *mut c_void)>;
type SdDglPreviewCb = Option<
    extern "C" fn(
        info: *const SdPreviewInfo,
        step: c_int,
        frame_count: c_int,
        frames: *const *const SdTensor,
        is_noisy: bool,
        userdata: *mut c_void,
    ),
>;
type SdLogCb = Option<extern "C" fn(level: c_int, text: *const c_char, data: *mut c_void)>;
type PolyspriteProgressCb =
    Option<extern "C" fn(step: c_int, total_steps: c_int, userdata: *mut c_void) -> bool>;
type PolyspritePaintPreviewCb = Option<
    extern "C" fn(step: c_int, total_steps: c_int, width: c_int, height: c_int, rgb_u8: *const u8, userdata: *mut c_void),
>;

const SD_LOG_INFO: c_int = 2;
const SD_LOG_WARN: c_int = 3;
const SD_LOG_ERROR: c_int = 4;

const SD_STATUS_OK: c_int = 0;
const SD_STATUS_CANCELLED: c_int = 10;
const SD_TENSOR_U8: i32 = 1;
const SD_TENSOR_I32: i32 = 2;
const SD_TENSOR_F32: i32 = 4;

/// Sentinel error string returned by `SdEngine` when `sd_dgl_run` exits with `SD_STATUS_CANCELLED`.
pub const CANCELLED_ERR_MARKER: &str = "SD_CANCELLED";

pub fn is_cancelled_err(err: &str) -> bool {
    err == CANCELLED_ERR_MARKER || err.starts_with("SD_CANCELLED:")
}

extern "C" {
    fn sd_set_log_callback(cb: SdLogCb, data: *mut c_void);
    fn sd_get_last_error() -> *const c_char;
    fn sd_list_devices(buffer: *mut c_char, buffer_size: usize) -> usize;

    fn sd_tensor_create(
        dtype: i32,
        rank: usize,
        shape: *const i64,
        data: *const c_void,
        data_size: usize,
    ) -> *mut SdTensor;
    fn sd_tensor_free(tensor: *mut SdTensor);
    fn sd_tensor_type(tensor: *const SdTensor) -> i32;
    fn sd_tensor_rank(tensor: *const SdTensor) -> usize;
    fn sd_tensor_dim(tensor: *const SdTensor, axis: usize) -> i64;
    fn sd_tensor_byte_size(tensor: *const SdTensor) -> usize;
    fn sd_tensor_data(tensor: *const SdTensor) -> *const c_void;

    fn sd_dgl_ctx_create() -> *mut SdDglCtx;
    fn sd_dgl_ctx_free(ctx: *mut SdDglCtx);
    fn sd_dgl_ctx_set(ctx: *mut SdDglCtx, key: *const c_char, value: *const c_char) -> bool;
    fn sd_dgl_ctx_cancel(ctx: *mut SdDglCtx) -> c_int;
    fn sd_dgl_ctx_set_progress_callback(
        ctx: *mut SdDglCtx,
        callback: SdGenerationProgressCb,
        userdata: *mut c_void,
    ) -> c_int;
    fn sd_dgl_ctx_set_preview_callback(
        ctx: *mut SdDglCtx,
        callback: SdDglPreviewCb,
        mode: *const c_char,
        interval: c_int,
        denoised: bool,
        noisy: bool,
        userdata: *mut c_void,
    ) -> c_int;
    fn sd_dgl_run(
        ctx: *mut SdDglCtx,
        source: *const c_char,
        inputs: *const SdDglTensorInput,
        input_count: usize,
        result_out: *mut *mut SdDglResult,
    ) -> c_int;
    fn sd_dgl_result_free(result: *mut SdDglResult);
    fn sd_dgl_result_tensor(result: *const SdDglResult, name: *const c_char) -> *const SdTensor;

    fn polysprite_anima_set_alpha(adapter_safetensors_path: *const c_char) -> bool;
    fn polysprite_anima_set_ref_t(
        offset_ratio: c_float,
        skip_cross_attn: bool,
        target_h_p: c_int,
        ref_t_index: c_int,
    ) -> bool;
    fn polysprite_anima_ref_begin() -> bool;
    fn polysprite_anima_ref_prepare_slot(
        t_index: c_int,
        centered: bool,
        offset_ratio: c_float,
        target_h_p: c_int,
        target_w_p: c_int,
        skip_cross_attn: bool,
        block_start: c_int,
        logit_bias: c_float,
        append_kv: bool,
        step_embed_2048: *const c_float,
    ) -> bool;
    fn polysprite_anima_set_mvpaint_v7b(
        adapter_safetensors_path: *const c_char,
        geom_w: c_int,
        geom_h: c_int,
        pos_6x3hw: *const c_float,
        nrm_6x3hw: *const c_float,
        msk_6x1hw: *const c_float,
        geom_r8_6x47hw: *const c_float,
        guide_lat_6x16hw: *const c_float,
        hl: c_int,
        wl: c_int,
    ) -> bool;
    fn polysprite_anima_set_vace(
        vace_safetensors_path: *const c_char,
        hl: c_int,
        wl: c_int,
        ctrl_latent_nchw: *const c_float,
        strength: c_float,
        start_percent: c_float,
        end_percent: c_float,
    ) -> bool;
    fn polysprite_anima_clear();
    fn polysprite_anima_set_direction_window(start_percent: c_float, block_start: c_int, block_end: c_int);
    fn polysprite_anima_add_direction(
        qwen_states: *const c_float,
        qwen_len: c_int,
        t5_ids: *const i32,
        t5_weights: *const c_float,
        t5_len: c_int,
        span_start: c_int,
        span_end: c_int,
        strength: c_float,
    ) -> bool;
    fn polysprite_anima_set_mv_bg_ring(ring: c_int);
    fn polysprite_pixel_tae_decode(
        tae_path: *const c_char,
        z_nchw: *const c_float,
        hl: c_int,
        wl: c_int,
        out_chw_3x2h2w: *mut c_float,
    ) -> bool;
    fn polysprite_pixel_alpha_tae_decode(
        tae_path: *const c_char,
        z_alp_nchw: *const c_float,
        rgb_chw_3x2h2w: *const c_float,
        hl: c_int,
        wl: c_int,
        out_alpha_2h2w: *mut c_float,
    ) -> bool;
    fn polysprite_alpha_tae_decode(
        tae_path: *const c_char,
        z_alp_nchw: *const c_float,
        rgb_chw_3x8h8w: *const c_float,
        hl: c_int,
        wl: c_int,
        out_alpha_8h8w: *mut c_float,
        out_rgb_clean_3x8h8w: *mut c_float,
    ) -> bool;
    fn polysprite_anima_set_preview_tae(tae_path: *const c_char);
    fn polysprite_anima_set_preview_enabled(enabled: bool);
    fn polysprite_hy3d_paint(
        model_dir: *const c_char,
        n_views: c_int,
        res: c_int,
        steps: c_int,
        guidance_scale: c_float,
        seed: i64,
        ref_rgb_u8: *const u8,
        normals_n_rgb_u8: *const u8,
        positions_n_rgb_u8: *const u8,
        camera_info_gen: *const i32,
        out_views_rgb_u8: *mut u8,
        progress_cb: PolyspriteProgressCb,
        progress_userdata: *mut c_void,
    ) -> c_int;
    fn polysprite_hy3d_paint_unload();
    fn polysprite_hy3d_paint_set_low_vram(low_vram: c_int);
    fn polysprite_hy3d_paint_set_preview_tae(tae_path: *const c_char);
    fn polysprite_paint_set_preview_cb(cb: PolyspritePaintPreviewCb, userdata: *mut c_void);
}

/// Set (or clear) the PixelTAE-2x weights path used by `sd.cpp` for crisp live Anima step previews.
pub fn set_preview_tae(tae_path: Option<&str>) -> Result<(), String> {
    match tae_path.filter(|s| !s.trim().is_empty()) {
        Some(p) => {
            let cp = CString::new(model_path(p)?).map_err(|_| "NUL in preview_tae_path".to_string())?;
            unsafe { polysprite_anima_set_preview_tae(cp.as_ptr()) };
        }
        None => unsafe { polysprite_anima_set_preview_tae(ptr::null()) },
    }
    Ok(())
}

static LAST_PREVIEW_POLL_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn preview_client_active() -> bool {
    let last = LAST_PREVIEW_POLL_MS.load(std::sync::atomic::Ordering::Relaxed);
    last > 0 && now_epoch_ms().saturating_sub(last) <= 4_000
}

pub fn sync_anima_preview_gate(suppress_preview: bool) {
    let want = !suppress_preview && preview_client_active();
    unsafe {
        polysprite_anima_set_preview_enabled(want);
    }
}

/// Decode a raw Clean-T=0 Alpha v2 latent `[1, 16, hl, wl]` guided by decoded RGB `[3, 8*hl, 8*wl]`
/// in `[0, 1]` using `AlphaTAE-8x-Guided v5b` directly on Vulkan/Metal GPU.
/// Returns `(alpha [8*hl*8*wl], rgb_clean_chw [3*8*hl*8*wl])` in `[0, 1]`.
pub fn decode_alpha_tae(
    tae_path: &str,
    z_alp_nchw: &[f32],
    rgb_chw: &[f32],
    hl: usize,
    wl: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let hw8 = (8 * hl) * (8 * wl);
    if hl == 0 || wl == 0 || z_alp_nchw.len() != 16 * hl * wl || rgb_chw.len() != 3 * hw8 {
        return Err(format!(
            "decode_alpha_tae: invalid buffer sizes (hl={}, wl={}, z={}, rgb={})",
            hl,
            wl,
            z_alp_nchw.len(),
            rgb_chw.len()
        ));
    }
    let c_path = CString::new(model_path(tae_path)?).map_err(|_| "NUL in alpha_tae_path".to_string())?;
    let mut out_alpha = vec![0.0f32; hw8];
    let mut out_rgb = vec![0.0f32; 3 * hw8];
    let ok = unsafe {
        polysprite_alpha_tae_decode(
            c_path.as_ptr(),
            z_alp_nchw.as_ptr(),
            rgb_chw.as_ptr(),
            hl as c_int,
            wl as c_int,
            out_alpha.as_mut_ptr(),
            out_rgb.as_mut_ptr(),
        )
    };
    if !ok {
        return Err(format!(
            "polysprite_alpha_tae_decode failed: {}",
            last_error_string()
        ));
    }
    Ok((out_alpha, out_rgb))
}

/// Decode a raw Clean-T=0 Alpha v2 latent `[1, 16, hl, wl]` guided by decoded 1x pixel-art RGB
/// `[3, 2*hl, 2*wl]` in `[0, 1]` using `PixelAlphaTAE-2x-Guided` directly on Vulkan/Metal GPU.
/// Returns crisp binary-trained alpha `[2*hl*2*wl]` in `[0, 1]` (threshold at `0.5`).
pub fn decode_pixel_alpha_tae(
    tae_path: &str,
    z_alp_nchw: &[f32],
    rgb_chw: &[f32],
    hl: usize,
    wl: usize,
) -> Result<Vec<f32>, String> {
    let hw2 = (2 * hl) * (2 * wl);
    if hl == 0 || wl == 0 || z_alp_nchw.len() != 16 * hl * wl || rgb_chw.len() != 3 * hw2 {
        return Err(format!(
            "decode_pixel_alpha_tae: invalid buffer sizes (hl={}, wl={}, z={}, rgb={})",
            hl,
            wl,
            z_alp_nchw.len(),
            rgb_chw.len()
        ));
    }
    let c_path =
        CString::new(model_path(tae_path)?).map_err(|_| "NUL in pixel_alpha_tae_path".to_string())?;
    let mut out_alpha = vec![0.0f32; hw2];
    let ok = unsafe {
        polysprite_pixel_alpha_tae_decode(
            c_path.as_ptr(),
            z_alp_nchw.as_ptr(),
            rgb_chw.as_ptr(),
            hl as c_int,
            wl as c_int,
            out_alpha.as_mut_ptr(),
        )
    };
    if !ok {
        return Err(format!(
            "polysprite_pixel_alpha_tae_decode failed: {}",
            last_error_string()
        ));
    }
    Ok(out_alpha)
}

/// Decode a raw un-normalized Qwen-Image VAE latent `[1, 16, hl, wl]` (NCHW f32)
/// into native 1x pixel-art RGB `[3, 2*hl, 2*wl]` f32 in `[0, 1]`
/// using PixelTAE-2x directly on Vulkan/Metal GPU.
pub fn decode_pixel_tae(tae_path: &str, z_nchw: &[f32], hl: usize, wl: usize) -> Result<Vec<f32>, String> {
    if hl == 0 || wl == 0 || z_nchw.len() != 16 * hl * wl {
        return Err(format!(
            "decode_pixel_tae: expected {} floats for [1,16,{},{}], got {}",
            16 * hl * wl,
            hl,
            wl,
            z_nchw.len()
        ));
    }
    let c_path = CString::new(model_path(tae_path)?).map_err(|_| "NUL in tae_path".to_string())?;
    let mut out = vec![0.0f32; 3 * (2 * hl) * (2 * wl)];
    let ok = unsafe {
        polysprite_pixel_tae_decode(
            c_path.as_ptr(),
            z_nchw.as_ptr(),
            hl as c_int,
            wl as c_int,
            out.as_mut_ptr(),
        )
    };
    if !ok {
        return Err(format!("polysprite_pixel_tae_decode failed: {}", last_error_string()));
    }
    Ok(out)
}

static SD_LOG_INIT: std::sync::Once = std::sync::Once::new();
static LAST_SD_LOG_ERR: Mutex<String> = Mutex::new(String::new());

/// Diagnostic: `POLYSPRITE_SD_LOG=info` prints every sd.cpp info line, `debug` adds debug lines.
fn sd_log_verbose() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("POLYSPRITE_SD_LOG").as_deref() {
        Ok("debug") => 2,
        Ok("info") => 1,
        _ => 0,
    })
}

extern "C" fn on_sd_log(level: c_int, text: *const c_char, _data: *mut c_void) {
    if text.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| unsafe {
        let msg = CStr::from_ptr(text).to_string_lossy();
        let trimmed = msg.trim_end();
        if trimmed.is_empty() {
            return;
        }
        if level >= SD_LOG_ERROR {
            eprintln!("[SD-ERROR] {}", trimmed);
            if let Ok(mut g) = LAST_SD_LOG_ERR.lock() {
                *g = trimmed.to_string();
            }
        } else if level >= SD_LOG_WARN {
            eprintln!("[SD-WARN] {}", trimmed);
        } else if level == SD_LOG_INFO
            && (sd_log_verbose() >= 1
                || trimmed.contains("[MV-SD21]")
                || trimmed.contains("[HY3D-PAINT]")
                || trimmed.contains("[VACE]")
                || trimmed.contains("[POLYSPRITE-VACE]"))
        {
            eprintln!("[SD-INFO] {}", trimmed);
        } else if level < SD_LOG_INFO && sd_log_verbose() >= 2 {
            eprintln!("[SD-DEBUG] {}", trimmed);
        }
    });
}

fn ensure_sd_log_callback() {
    SD_LOG_INIT.call_once(|| unsafe {
        sd_set_log_callback(Some(on_sd_log), ptr::null_mut());
    });
}

fn clear_last_sd_log_err() {
    if let Ok(mut g) = LAST_SD_LOG_ERR.lock() {
        g.clear();
    }
}

fn last_error_string() -> String {
    let direct = unsafe {
        let p = sd_get_last_error();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().trim().to_string()
        }
    };
    if !direct.is_empty() {
        return direct;
    }
    if let Ok(g) = LAST_SD_LOG_ERR.lock() {
        if !g.is_empty() {
            return g.clone();
        }
    }
    "unknown sd.cpp error".to_string()
}

/// The schedule length an img2img run of `steps` steps at `denoise` is cut from, as ComfyUI's
/// KSampler(steps, denoise) does (`int(steps / denoise)`), so a seed restyles the same in both. The epsilon
/// keeps f32 denoise values such as 0.6 from flooring one step short.
pub(crate) fn denoise_total_steps(steps: usize, denoise: f32) -> usize {
    ((steps as f64 / denoise as f64 + 1e-6).floor() as usize).max(steps)
}

/// Fold a negative prompt into the positive prompt using Anima NegPiP syntax (`(...:-1)`).
fn fold_negative_into_prompt(prompt: &str, neg: &str) -> String {
    let n = neg.trim();
    if n.is_empty() {
        return prompt.to_string();
    }
    let clean = n.replace('(', "").replace(')', "");
    let clean = clean.trim();
    if clean.is_empty() {
        return prompt.to_string();
    }
    let folded = format!("({}:-1)", clean);
    if prompt.contains(&folded) {
        return prompt.to_string();
    }
    if let Some((head, tail)) = prompt.split_once("\n\n") {
        let h = head.trim();
        let new_head = if h.is_empty() {
            folded
        } else {
            format!("{}, {}", h, folded)
        };
        format!("{}\n\n{}", new_head, tail)
    } else if prompt.trim().is_empty() {
        folded
    } else {
        format!("{}, {}", prompt.trim(), folded)
    }
}

/// RAII guard ensuring Polysprite's Anima extension state is always cleared on scope exit.
struct AnimaModeGuard;

impl Drop for AnimaModeGuard {
    fn drop(&mut self) {
        unsafe {
            polysprite_anima_clear();
        }
    }
}

/// RAII owned `sd_tensor_t`.
struct OwnedTensor {
    ptr: NonNull<SdTensor>,
}

impl OwnedTensor {
    fn new_u8_image(width: usize, height: usize, channels: usize, data: &[u8]) -> Result<Self, String> {
        let expected = width * height * channels;
        if data.len() != expected {
            return Err(format!(
                "u8 image buffer mismatch: got {} bytes, expected {} ({}x{}x{})",
                data.len(),
                expected,
                width,
                height,
                channels
            ));
        }
        // sd.cpp contiguous dimension first: U8 [C, W, H]
        let shape = [channels as i64, width as i64, height as i64];
        let ptr = unsafe {
            sd_tensor_create(
                SD_TENSOR_U8,
                shape.len(),
                shape.as_ptr(),
                data.as_ptr() as *const c_void,
                data.len(),
            )
        };
        NonNull::new(ptr)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| format!("sd_tensor_create failed: {}", last_error_string()))
    }

    fn new_f32_mask(width: usize, height: usize, data: &[f32]) -> Result<Self, String> {
        let expected = width * height;
        if data.len() != expected {
            return Err(format!(
                "f32 mask mismatch: got {}, expected {} ({}x{})",
                data.len(),
                expected,
                width,
                height
            ));
        }
        // sd.cpp latent mask layout: [W, H, 1, 1]
        let shape = [width as i64, height as i64, 1, 1];
        let ptr = unsafe {
            sd_tensor_create(
                SD_TENSOR_F32,
                shape.len(),
                shape.as_ptr(),
                data.as_ptr() as *const c_void,
                std::mem::size_of_val(data),
            )
        };
        NonNull::new(ptr)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| format!("sd_tensor_create(f32) failed: {}", last_error_string()))
    }

    fn new_f32_latent(w: usize, h: usize, c: usize, data: &[f32]) -> Result<Self, String> {
        let shape = [w as i64, h as i64, c as i64, 1];
        let ptr = unsafe {
            sd_tensor_create(
                SD_TENSOR_F32,
                shape.len(),
                shape.as_ptr(),
                data.as_ptr() as *const c_void,
                std::mem::size_of_val(data),
            )
        };
        NonNull::new(ptr)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| format!("sd_tensor_create(f32 latent) failed: {}", last_error_string()))
    }

    fn as_ptr(&self) -> *const SdTensor {
        self.ptr.as_ptr()
    }
}

impl Drop for OwnedTensor {
    fn drop(&mut self) {
        unsafe {
            sd_tensor_free(self.ptr.as_ptr());
        }
    }
}

/// RAII owned `sd_dgl_result_t`.
struct OwnedDglResult {
    ptr: NonNull<SdDglResult>,
}

impl OwnedDglResult {
    fn extract_u8_image(&self, name: &str) -> Result<(usize, usize, usize, Vec<u8>), String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        unsafe {
            let t = sd_dgl_result_tensor(self.ptr.as_ptr(), cname.as_ptr());
            if t.is_null() {
                return Err(format!("DGL result missing tensor '{}'", name));
            }
            let dtype = sd_tensor_type(t);
            let rank = sd_tensor_rank(t);
            if rank < 3 {
                return Err(format!("Expected rank >= 3 image tensor '{}', got {}", name, rank));
            }
            let c = sd_tensor_dim(t, 0) as usize;
            let w = sd_tensor_dim(t, 1) as usize;
            let h = sd_tensor_dim(t, 2) as usize;
            let nbytes = sd_tensor_byte_size(t);
            let raw = sd_tensor_data(t);
            if raw.is_null() {
                return Err(format!("Null data pointer on tensor '{}'", name));
            }
            if dtype == SD_TENSOR_U8 {
                let slice = std::slice::from_raw_parts(raw as *const u8, nbytes);
                Ok((w, h, c, slice.to_vec()))
            } else if dtype == SD_TENSOR_F32 {
                // Convert f32 [0..1] -> u8 [0..255]
                let n = nbytes / 4;
                let fslice = std::slice::from_raw_parts(raw as *const f32, n);
                let u8s: Vec<u8> = fslice
                    .iter()
                    .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                    .collect();
                Ok((w, h, c, u8s))
            } else {
                Err(format!("Unsupported output tensor dtype {} for '{}'", dtype, name))
            }
        }
    }

    fn extract_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        unsafe {
            let t = sd_dgl_result_tensor(self.ptr.as_ptr(), cname.as_ptr());
            if t.is_null() {
                return Err(format!("DGL result missing tensor '{}'", name));
            }
            if sd_tensor_type(t) != SD_TENSOR_F32 {
                return Err(format!("Expected f32 tensor '{}'", name));
            }
            let nbytes = sd_tensor_byte_size(t);
            let raw = sd_tensor_data(t);
            if raw.is_null() {
                return Err(format!("Null data pointer on tensor '{}'", name));
            }
            Ok(std::slice::from_raw_parts(raw as *const f32, nbytes / 4).to_vec())
        }
    }

    fn extract_i32_vec(&self, name: &str) -> Result<Vec<i32>, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        unsafe {
            let t = sd_dgl_result_tensor(self.ptr.as_ptr(), cname.as_ptr());
            if t.is_null() {
                return Err(format!("DGL result missing tensor '{}'", name));
            }
            if sd_tensor_type(t) != SD_TENSOR_I32 {
                return Err(format!("Expected i32 tensor '{}'", name));
            }
            let nbytes = sd_tensor_byte_size(t);
            let raw = sd_tensor_data(t);
            if raw.is_null() {
                return Err(format!("Null data pointer on tensor '{}'", name));
            }
            Ok(std::slice::from_raw_parts(raw as *const i32, nbytes / 4).to_vec())
        }
    }
}

impl Drop for OwnedDglResult {
    fn drop(&mut self) {
        unsafe {
            sd_dgl_result_free(self.ptr.as_ptr());
        }
    }
}

/// Escape a string literal for DGL double-quoted strings.
fn dgl_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn norm_path(p: &str) -> String {
    p.replace('\\', "/")
}

/// A model file path for a C++ loader, after `model_check` accepted the file.
fn model_path(p: &str) -> Result<String, String> {
    crate::model_check::check(std::path::Path::new(p))?;
    Ok(norm_path(p))
}

/// ComfyUI's sampler names as sd.cpp spells them. Any other name passes through: sd.cpp refuses one it doesn't know.
/// dpmpp_2m_sde is left out: sd.cpp's version has no noise step for flow models, so Anima gives a blurred blob.
fn engine_sampler(name: &str) -> &str {
    match name {
        "euler_ancestral" => "euler_a",
        "euler_ancestral_cfg_pp" => "euler_a_cfg_pp",
        "dpm_2" => "dpm2",
        "dpmpp_2s_ancestral" => "dpm++2s_a",
        "dpmpp_2m" => "dpm++2m",
        "ddim" => "ddim_trailing",
        other => other,
    }
}

/// ComfyUI's scheduler names as sd.cpp spells them; any other name passes through, like a sampler's.
fn engine_scheduler(name: &str) -> &str {
    match name {
        "normal" => "discrete",
        other => other,
    }
}

pub fn list_devices() -> Vec<(String, String)> {
    unsafe {
        let need = sd_list_devices(ptr::null_mut(), 0);
        if need == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; need + 1];
        sd_list_devices(buf.as_mut_ptr() as *mut c_char, buf.len());
        let text = CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_string_lossy()
            .into_owned();
        text.lines()
            .filter_map(|line| {
                let mut parts = line.splitn(2, '\t');
                let name = parts.next()?.trim().to_string();
                let desc = parts.next().unwrap_or("").trim().to_string();
                if name.is_empty() {
                    None
                } else {
                    Some((name, desc))
                }
            })
            .collect()
    }
}

/// How positive-branch LoRAs and DiT weights are loaded/merged for Anima DGL programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoraMergeMode {
    /// Existing loader and LoRA behavior (`at_runtime` on GGUF or `low_vram`, `immediately` otherwise).
    #[default]
    Runtime,
    /// Load DiT at its native weight type (e.g. `Q8_0`) and merge active positive LoRAs `immediately`.
    Q8,
    /// Load DiT with `wtype = "f16"` and merge active positive LoRAs `immediately`.
    Fp16,
}

impl LoraMergeMode {
    pub fn from_wire(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("fp16") | Some("fp16_merge") => Self::Fp16,
            Some("q8") | Some("q8_merge") | Some("merged") => Self::Q8,
            _ => Self::Runtime,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Q8 => "q8",
            Self::Fp16 => "fp16",
        }
    }

    pub fn dit_wtype_arg(self) -> &'static str {
        match self {
            Self::Fp16 => r#", wtype = "f16""#,
            Self::Q8 | Self::Runtime => "",
        }
    }

    /// Positive-branch LoRA apply mode for a given DiT path and `low_vram` flag.
    pub fn positive_lora_mode(self, dit_path: &str, low_vram: bool) -> &'static str {
        match self {
            Self::Fp16 | Self::Q8 => "immediately",
            Self::Runtime => Self::default_lora_mode(dit_path, low_vram),
        }
    }

    /// Existing default LoRA apply mode (used for `Runtime` and auxiliary passes like ref-capture/alpha).
    pub fn default_lora_mode(dit_path: &str, low_vram: bool) -> &'static str {
        let is_gguf = dit_path.to_ascii_lowercase().ends_with(".gguf");
        if is_gguf || low_vram { "at_runtime" } else { "immediately" }
    }
}

#[derive(Clone)]
pub struct LoraSpec {
    pub path: String,
    pub strength: f32,
}

#[derive(Clone)]
pub struct ModelPaths {
    pub dit_path: String,
    pub text_path: String,
    pub vae_path: String,
    pub te_on_cpu: bool,
    pub low_vram: bool,
    pub lora_merge: LoraMergeMode,
    pub preview_tae_path: Option<String>,
}

#[derive(Clone)]
pub struct RefSlotReq {
    pub rgb: (usize, usize, Vec<u8>),
    pub mode: Option<String>,
    pub mode_blend_to: Option<String>,
    pub mode_blend: f32,
    pub t_index: Option<i32>,
    pub centered: Option<bool>,
    pub offset_ratio: Option<f32>,
    pub skip_cross_attn: Option<bool>,
    pub block_start: usize,
    pub logit_bias: f32,
    pub append_kv: bool,
}

pub struct Gen2DReq {
    pub models: ModelPaths,
    pub prompt: String,
    pub negative: String,
    pub base_prompt: Option<String>,
    pub fork_steps: usize,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub seed: i64,
    pub sampler: String,
    pub scheduler: String,
    pub flow_shift: f32,
    pub loras: Vec<LoraSpec>,
    pub init_rgb: Option<(usize, usize, Vec<u8>)>,
    pub denoise: f32,
    pub noise_mask: Option<(usize, usize, Vec<f32>)>,
    pub ref_rgb: Option<(usize, usize, Vec<u8>)>,
    pub ref_adapter_path: Option<String>,
    pub ref_strength: f32,
    pub ref_slots: Vec<RefSlotReq>,
    pub alpha_adapter_path: Option<String>,
    pub alpha_steps: usize,
    pub pixel_tae_path: Option<String>,
    pub pixel_alpha_tae_path: Option<String>,
    pub alpha_tae_path: Option<String>,
    pub vace_controlnet_path: Option<String>,
    pub vace_control_rgb: Option<(usize, usize, Vec<u8>)>,
    pub vace_strength: f32,
    pub vace_start_percent: f32,
    pub vace_end_percent: f32,
    pub directions: Option<DirectionsReq>,
}

/// Style directions: words that steer the picture toward (+strength) or away from (-strength) a look, written
/// into the empty context rows from `start_percent` of the schedule on, in blocks [block_start, block_end].
pub struct DirectionsReq {
    pub start_percent: f32,
    pub block_start: usize,
    pub block_end: usize,
    pub items: Vec<DirectionReq>,
}

pub struct DirectionReq {
    pub words: String,
    pub strength: f32,
}

/// One direction ready for sd.cpp: the encoding of "prompt, words" and where the words sit in its T5 ids.
struct EncodedDirection {
    states: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
    span: (usize, usize),
    strength: f32,
}

/// The tokens `with` adds to `base`: what lies between their common start and their common end.
pub(crate) fn added_span(base: &[i32], with: &[i32]) -> Option<(usize, usize)> {
    let mut start = 0;
    while start < base.len().min(with.len()) && base[start] == with[start] {
        start += 1;
    }
    let mut tail = 0;
    while tail < base.len() - start && tail < with.len() - start && base[base.len() - 1 - tail] == with[with.len() - 1 - tail] {
        tail += 1;
    }
    let end = with.len() - tail;
    (end > start).then_some((start, end))
}

/// Arms the encoded directions for the next sampling (sd.cpp clears them with the rest of the Anima state).
fn arm_directions(window: &DirectionsReq, dirs: &[EncodedDirection]) -> Result<(), String> {
    if dirs.is_empty() {
        return Ok(());
    }
    unsafe {
        polysprite_anima_set_direction_window(window.start_percent, window.block_start as c_int, window.block_end as c_int);
    }
    for d in dirs {
        let ok = unsafe {
            polysprite_anima_add_direction(
                d.states.as_ptr(),
                (d.states.len() / 1024) as c_int,
                d.ids.as_ptr(),
                d.weights.as_ptr(),
                d.ids.len() as c_int,
                d.span.0 as c_int,
                d.span.1 as c_int,
                d.strength,
            )
        };
        if !ok {
            return Err("polysprite_anima_add_direction failed".into());
        }
    }
    Ok(())
}

const WAN21_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
     0.4134, -0.0715,  0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const WAN21_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
];

fn unnorm_wan21_latent(z_diff: &[f32], hl: usize, wl: usize) -> Vec<f32> {
    let hw = hl * wl;
    let mut out = vec![0.0f32; 16 * hw];
    for c in 0..16 {
        let s = WAN21_STD[c];
        let m = WAN21_MEAN[c];
        let base = c * hw;
        for i in 0..hw {
            out[base + i] = z_diff[base + i] * s + m;
        }
    }
    out
}

pub struct AlphaReq {
    pub models: ModelPaths,
    pub adapter_path: String,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub steps: usize,
    pub seed: i64,
}

/// Anima MV-Paint (`mvpaint.safetensors` + `anima_ref_adapter_v2_r64.safetensors`).
pub struct MvPaintReq {
    pub models: ModelPaths,
    pub adapter_path: String,
    pub ref_adapter_path: String,
    pub prompt: String,
    pub res: usize,
    pub steps: usize,
    pub seed: i64,
    pub cfg: f32,
    pub cfg_steps: usize,
    /// Sigma schedule: "flow" (shifted linear) or "beta" (`beta_flow_sigmas`).
    pub scheduler: String,
    /// Background tokens kept around the mesh in each view (the rest follow the guide latents); < 0 runs all.
    pub bg_ring: i32,
    pub loras: Vec<LoraSpec>,
    pub ref_white: (usize, usize, Vec<u8>), // (rw, rh, rgb_u8) from prep_adapter_ref_white
    pub guide_rgb: Vec<Vec<u8>>,            // 6 x (res x res x 3)
    pub pos_half_6x3hw: Vec<f32>,           // 6 * 3 * (res/2) * (res/2)
    pub nrm_half_6x3hw: Vec<f32>,           // 6 * 3 * (res/2) * (res/2)
    pub msk_half_6x1hw: Vec<f32>,           // 6 * 1 * (res/2) * (res/2)
    pub geom_r8_6x47hw: Vec<f32>,           // 6 * 47 * (res/8) * (res/8)
}

/// Build and cache a split-routed copy of a user style LoRA where `.self_attn.` / `_self_attn_`
/// modules receive `sa_scale` (`0.35`) while `mlp` and `cross_attn` modules keep `1.0`.
pub fn ensure_split_style_lora(src_path: &str, sa_scale: f32) -> Result<String, String> {
    crate::model_check::check(std::path::Path::new(src_path))?;
    let meta = std::fs::metadata(src_path).map_err(|e| format!("stat style LoRA {}: {}", src_path, e))?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in norm_path(src_path).as_bytes() {
        h = (h ^ (*b as u64)).wrapping_mul(0x0100_0000_01b3);
    }
    for v in [meta.len(), mtime, sa_scale.to_bits() as u64] {
        for b in v.to_le_bytes() {
            h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    #[cfg(windows)]
    let cache_root = std::env::temp_dir();
    #[cfg(unix)]
    let cache_root = std::env::var_os("POLYSPRITE_DATA_DIR")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| std::path::PathBuf::from(p).join(".cache")))
        .filter(|p| p.is_absolute())
        .ok_or("No user cache directory for style LoRAs")?;
    let cache_dir = cache_root.join("polysprite_mv_loras_v2");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("mkdir {:?}: {}", cache_dir, e))?;
    let dst = cache_dir.join(format!("style_split_{:016x}.safetensors", h));
    if dst.is_file() {
        return Ok(dst.to_string_lossy().into_owned());
    }

    let raw = std::fs::read(src_path).map_err(|e| format!("read {}: {}", src_path, e))?;
    if raw.len() < 8 {
        return Err(format!("{}: short safetensors header", src_path));
    }
    let hdr_len = usize::try_from(u64::from_le_bytes(raw[..8].try_into().unwrap()))
        .map_err(|_| "safetensors header length is too large")?;
    if hdr_len > raw.len() - 8 || hdr_len > 100_000_000 {
        return Err(format!("{}: invalid safetensors header length", src_path));
    }
    let data_base = 8 + hdr_len;
    let tensor_data = &raw[data_base..];
    let hdr: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&raw[8..data_base]).map_err(|e| format!("{}: {}", src_path, e))?;

    let meta_alpha: Option<f32> = hdr
        .get("__metadata__")
        .and_then(|m| m.as_object())
        .and_then(|m| m.get("alpha").or_else(|| m.get("ss_network_alpha")))
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<f32>().ok());

    let is_sa = |k: &str| k.contains(".self_attn.") || k.contains("_self_attn_");
    let read_scalar = |dtype: &str, bytes: &[u8]| -> Result<f32, String> {
        match dtype {
            "F32" if bytes.len() == 4 => Ok(f32::from_le_bytes(bytes.try_into().unwrap())),
            "BF16" if bytes.len() == 2 => Ok(half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32()),
            "F16" if bytes.len() == 2 => Ok(half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()),
            _ => Err(format!("unsupported scalar alpha dtype {} ({} bytes)", dtype, bytes.len())),
        }
    };

    // Validate all ranges before copying. Safetensors packs entries contiguously,
    // including zero-length tensors at the boundary between adjacent ranges.
    let mut entries = Vec::new();
    for (key, obj) in &hdr {
        if key == "__metadata__" {
            continue;
        }
        let offsets = obj["data_offsets"].as_array().ok_or("missing data_offsets")?;
        let [start, end] = offsets.as_slice() else {
            return Err(format!("{}: expected two offsets for {}", src_path, key));
        };
        let offset = |value: &serde_json::Value| {
            value.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("invalid tensor offset")
        };
        let (start, end) = (offset(start)?, offset(end)?);
        if start > end || end > tensor_data.len() {
            return Err(format!("{}: tensor {} is outside the data section", src_path, key));
        }
        entries.push((start, end, key, obj));
    }
    entries.sort_unstable_by_key(|&(start, end, key, _)| (start, end, key));
    let mut next = 0;
    for &(start, end, _, _) in &entries {
        if start != next {
            return Err(format!("{}: tensor ranges overlap or leave a gap", src_path));
        }
        next = end;
    }
    if next != tensor_data.len() {
        return Err(format!("{}: unreferenced tensor data", src_path));
    }

    let mut out_hdr = serde_json::Map::new();
    if let Some(m) = hdr.get("__metadata__") {
        out_hdr.insert("__metadata__".to_string(), m.clone());
    }
    let mut payload: Vec<u8> = Vec::with_capacity(raw.len() - data_base + 4096);

    for (start, end, k, obj) in entries {
        let dtype = obj.get("dtype").and_then(|v| v.as_str()).ok_or("missing dtype")?;
        let shape = obj.get("shape").cloned().ok_or("missing shape")?;
        let slice = &tensor_data[start..end];

        if k.ends_with(".alpha") && is_sa(k) {
            let scaled = read_scalar(dtype, slice)? * sa_scale;
            let b0 = payload.len();
            payload.extend_from_slice(&scaled.to_le_bytes());
            let b1 = payload.len();
            out_hdr.insert(
                k.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [b0, b1]}),
            );
        } else {
            let b0 = payload.len();
            payload.extend_from_slice(slice);
            let b1 = payload.len();
            out_hdr.insert(
                k.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [b0, b1]}),
            );
            // Synthesize explicit `.alpha` when a self_attn module omits `.alpha`
            for sfx in [".lora_down.weight", ".lora_A.weight"] {
                if let Some(base) = k.strip_suffix(sfx) {
                    let alpha_key = format!("{}.alpha", base);
                    if is_sa(base) && !hdr.contains_key(&alpha_key) {
                        let rank = shape
                            .as_array()
                            .and_then(|a| a.first())
                            .and_then(|v| v.as_u64())
                            .unwrap_or(1) as f32;
                        let base_alpha = meta_alpha.unwrap_or(rank);
                        let scaled = base_alpha * sa_scale;
                        let a0 = payload.len();
                        payload.extend_from_slice(&scaled.to_le_bytes());
                        let a1 = payload.len();
                        out_hdr.insert(
                            alpha_key,
                            serde_json::json!({"dtype": "F32", "shape": [], "data_offsets": [a0, a1]}),
                        );
                    }
                }
            }
        }
    }

    let mut hdr_bytes = serde_json::to_vec(&out_hdr).map_err(|e| e.to_string())?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    use std::io::Write as _;
    static WRITE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = WRITE_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = cache_dir.join(format!("style_split_{:016x}.{}.{}.tmp", h, std::process::id(), id));
    let mut file = std::fs::File::create_new(&tmp).map_err(|e| format!("create {:?}: {}", tmp, e))?;
    let written = file.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .and_then(|_| file.write_all(&hdr_bytes))
        .and_then(|_| file.write_all(&payload));
    drop(file);
    let published = written.and_then(|_| std::fs::rename(&tmp, &dst));
    if let Err(error) = published {
        let _ = std::fs::remove_file(&tmp);
        if !dst.is_file() {
            return Err(format!("write {:?}: {}", dst, error));
        }
    }
    Ok(dst.to_string_lossy().into_owned())
}

/// Flow-matching sigma schedule: `linspace(1, 0, steps + 1)` in f32, shifted by
/// `s * shift / (1 + (shift - 1) * s)`.
pub fn flow_shift_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let n = steps + 1;
    let step = (0.0f32 - 1.0f32) / steps as f32;
    let halfway = n / 2;
    (0..n)
        .map(|i| if i < halfway { 1.0f32 + step * i as f32 } else { 0.0f32 - step * (steps - i) as f32 })
        .map(|s| (s * shift) / (1.0f32 + (shift - 1.0f32) * s))
        .collect()
}

fn mv_sigmas(scheduler: &str, steps: usize) -> Result<Vec<f32>, String> {
    match scheduler {
        "flow" => Ok(flow_shift_sigmas(steps, 3.0)),
        "beta" => Ok(crate::sigmas::beta_flow_sigmas(steps, 3.0)),
        other => Err(format!("Unknown MV-Paint scheduler '{}' (flow or beta)", other)),
    }
}

/// Sets the MV-Paint background ring for one run and turns it off again when dropped.
struct MvBgRing;

impl MvBgRing {
    fn set(ring: i32) -> Self {
        unsafe { polysprite_anima_set_mv_bg_ring(ring as c_int) };
        MvBgRing
    }
}

impl Drop for MvBgRing {
    fn drop(&mut self) {
        unsafe { polysprite_anima_set_mv_bg_ring(-1) };
    }
}

fn dgl_number_list(v: &[f32]) -> String {
    v.iter().map(|x| format!("{:?}", x)).collect::<Vec<_>>().join(", ")
}

pub struct Hy3dPaintReq {
    pub model_dir: String,
    pub n_views: usize,
    pub res: usize,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: i64,
    pub ref_rgb: Vec<u8>,
    pub normals_rgb: Vec<u8>,
    pub positions_rgb: Vec<u8>,
    pub camera_info_gen: Vec<i32>,
}

struct PaintProgressCtx {
    progress: Arc<Mutex<LiveProgress>>,
    cancel_flag: Arc<AtomicBool>,
    detail: String,
}

/// Paint step previews arrive as a 1x6 vertical strip at latent resolution (res / 8). Scale it up so the
/// live cube faces show a smooth picture rather than big blocks.
const PAINT_PREVIEW_MIN_VIEW_PX: u32 = 256;

extern "C" fn on_paint_preview(
    step: c_int,
    _total_steps: c_int,
    width: c_int,
    height: c_int,
    rgb_u8: *const u8,
    userdata: *mut c_void,
) {
    if userdata.is_null() || rgb_u8.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| unsafe {
        let ctx = &*(userdata as *const PaintProgressCtx);
        let (w, h) = (width as u32, height as u32);
        let px = std::slice::from_raw_parts(rgb_u8, (w * h * 3) as usize).to_vec();
        let Some(img) = RgbImage::from_raw(w, h, px) else { return };
        let scale = PAINT_PREVIEW_MIN_VIEW_PX.div_ceil(w).max(1);
        let img = if scale > 1 {
            image::imageops::resize(&img, w * scale, h * scale, image::imageops::FilterType::Triangle)
        } else {
            img
        };
        let mut png_buf = Vec::new();
        if DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png_buf), ImageFormat::Png)
            .is_err()
        {
            return;
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_buf);
        if let Ok(mut g) = ctx.progress.lock() {
            if !g.suppress_preview {
                g.preview_step = step.max(1) as usize;
                g.preview_png_b64 = Some(b64);
            }
        }
    });
}

/// Routes the paint backends' step previews into `ctx` for as long as it lives.
struct PaintPreviewScope;

impl PaintPreviewScope {
    fn new(ctx: &PaintProgressCtx) -> Self {
        unsafe {
            polysprite_paint_set_preview_cb(
                Some(on_paint_preview),
                ctx as *const PaintProgressCtx as *mut c_void,
            );
        }
        PaintPreviewScope
    }
}

impl Drop for PaintPreviewScope {
    fn drop(&mut self) {
        unsafe {
            polysprite_paint_set_preview_cb(None, ptr::null_mut());
        }
    }
}

extern "C" fn on_paint_progress(step: c_int, total_steps: c_int, userdata: *mut c_void) -> bool {
    if userdata.is_null() {
        return true;
    }
    let keep_going = std::panic::catch_unwind(|| unsafe {
        let ctx = &*(userdata as *const PaintProgressCtx);
        if ctx.cancel_flag.load(Ordering::Relaxed) {
            return false;
        }
        if let Ok(mut g) = ctx.progress.lock() {
            g.set_step(step.max(0) as usize, total_steps.max(1) as usize, &ctx.detail);
        }
        true
    });
    keep_going.unwrap_or(false)
}

/// Run Hunyuan3D-2 Paint Turbo natively on Vulkan/Metal GPU via `sd.cpp`.
pub fn run_hy3d_paint(
    req: &Hy3dPaintReq,
    progress: Arc<Mutex<LiveProgress>>,
    cancel_flag: Arc<AtomicBool>,
) -> Result<Vec<Vec<u8>>, String> {
    let view_bytes = req.res * req.res * 3;
    if req.n_views == 0
        || req.res == 0
        || req.ref_rgb.len() != view_bytes
        || req.normals_rgb.len() != req.n_views * view_bytes
        || req.positions_rgb.len() != req.n_views * view_bytes
        || req.camera_info_gen.len() != req.n_views
    {
        return Err("run_hy3d_paint: invalid input buffer sizes".into());
    }
    for weights in crate::model_check::hy3d_paint_weights(std::path::Path::new(&req.model_dir)) {
        crate::model_check::check(&weights)?;
    }
    let c_dir = CString::new(norm_path(&req.model_dir)).map_err(|_| "NUL in model_dir".to_string())?;
    let mut out_flat = vec![0u8; req.n_views * view_bytes];
    let ctx = PaintProgressCtx {
        progress,
        cancel_flag,
        detail: "Hunyuan3D-2 Paint".to_string(),
    };
    let _preview = PaintPreviewScope::new(&ctx);
    ensure_sd_log_callback();
    clear_last_sd_log_err();
    let st = unsafe {
        polysprite_hy3d_paint(
            c_dir.as_ptr(),
            req.n_views as c_int,
            req.res as c_int,
            req.steps.max(1) as c_int,
            req.guidance_scale,
            req.seed,
            req.ref_rgb.as_ptr(),
            req.normals_rgb.as_ptr(),
            req.positions_rgb.as_ptr(),
            req.camera_info_gen.as_ptr(),
            out_flat.as_mut_ptr(),
            Some(on_paint_progress),
            &ctx as *const PaintProgressCtx as *mut c_void,
        )
    };
    if st == SD_STATUS_CANCELLED {
        return Err(CANCELLED_ERR_MARKER.to_string());
    }
    if st != SD_STATUS_OK {
        return Err(format!("polysprite_hy3d_paint failed (status={}): {}", st, last_error_string()));
    }
    Ok(out_flat.chunks_exact(view_bytes).map(|c| c.to_vec()).collect())
}

/// Release cached Hunyuan3D-2 Paint Turbo GPU weights.
pub fn unload_hy3d_paint() {
    unsafe {
        polysprite_hy3d_paint_unload();
    }
}

/// Set (or clear with `None` / an empty path) the TAESD used for sharp Hunyuan3D-2 Paint step previews.
pub fn set_hy3d_paint_preview_tae(tae_path: Option<&str>) -> Result<(), String> {
    match tae_path.filter(|s| !s.trim().is_empty()) {
        Some(p) => {
            let cp = CString::new(model_path(p)?).map_err(|_| "NUL in preview_tae_path".to_string())?;
            unsafe { polysprite_hy3d_paint_set_preview_tae(cp.as_ptr()) };
        }
        None => unsafe { polysprite_hy3d_paint_set_preview_tae(ptr::null()) },
    }
    Ok(())
}

/// Toggle low-VRAM mode for Hunyuan3D-2 Paint Turbo (transient `unet_dual` + sequential `B=1` VAE).
pub fn set_hy3d_paint_low_vram(low_vram: bool) {
    unsafe {
        polysprite_hy3d_paint_set_low_vram(if low_vram { 1 } else { 0 });
    }
}

/// Shared live progress & step-preview state updated by `sd.cpp` DGL callbacks and HY3D stages.
pub struct LiveProgress {
    pub running: bool,
    pub stage: String,
    pub detail: String,
    pub step: usize,
    pub total: usize,
    pub fraction: f64,
    pub started_at: Option<Instant>,
    pub finished_elapsed: Option<f64>,
    pub preview_step: usize,
    pub preview_png_b64: Option<String>,
    pub suppress_preview: bool,
    pub step_offset: usize,
    pub total_override: usize,
    /// The studio job this work is for, so a kept preview is never taken for the next job's.
    pub job_id: String,
    /// Caller-supplied facts about the current job's previews, returned as-is by `preview_json`.
    pub preview_meta: serde_json::Value,
}

impl Default for LiveProgress {
    fn default() -> Self {
        Self {
            running: false,
            stage: String::new(),
            detail: String::new(),
            step: 0,
            total: 0,
            fraction: 0.0,
            started_at: None,
            finished_elapsed: None,
            preview_step: 0,
            preview_png_b64: None,
            suppress_preview: false,
            step_offset: 0,
            total_override: 0,
            job_id: String::new(),
            preview_meta: serde_json::Value::Null,
        }
    }
}

impl LiveProgress {
    pub fn begin(&mut self, stage: &str, total: usize) {
        self.running = true;
        self.stage = stage.to_string();
        self.detail.clear();
        self.step = 0;
        self.total = total;
        self.fraction = 0.0;
        self.started_at = Some(Instant::now());
        self.finished_elapsed = None;
        self.preview_step = 0;
        self.preview_png_b64 = None;
        self.suppress_preview = false;
        self.step_offset = 0;
        self.total_override = total;
        self.preview_meta = serde_json::Value::Null;
        sync_anima_preview_gate(false);
    }

    /// A request for `job_id` came in: the last one's kept preview ends here, before any model loads.
    pub fn accept(&mut self, job_id: &str) {
        self.job_id = job_id.to_string();
        self.preview_png_b64 = None;
    }

    pub fn set_subpass(&mut self, detail: &str, step_offset: usize, suppress_preview: bool) {
        self.detail = detail.to_string();
        self.step_offset = step_offset;
        self.suppress_preview = suppress_preview;
        sync_anima_preview_gate(suppress_preview);
    }

    pub fn set_step(&mut self, step: usize, total: usize, detail: &str) {
        self.step = step;
        if total > 0 {
            self.total = total;
            self.fraction = (step as f64 / total as f64).clamp(0.0, 1.0);
        }
        if !detail.is_empty() {
            self.detail = detail.to_string();
        }
    }

    /// Update weighted stage progress monotonically in `[0.0, 1.0]` with a human-readable stage detail.
    pub fn set_fraction(&mut self, fraction: f64, detail: &str) {
        let clamped = fraction.clamp(0.0, 1.0);
        if clamped > self.fraction {
            self.fraction = clamped;
        }
        if !detail.is_empty() {
            self.detail = detail.to_string();
        }
    }

    /// Publish a live preview PNG (e.g. a 6-view clay strip during mesh sculpting).
    pub fn set_preview_png(&mut self, step: usize, png_bytes: &[u8]) {
        self.preview_step = step;
        self.preview_png_b64 = Some(base64::engine::general_purpose::STANDARD.encode(png_bytes));
    }

    pub fn finish(&mut self) {
        self.finish_keep_preview();
        // A finished job's last preview must not show up as the next job's first frame: the next job's
        // UI starts polling before the worker begins it (e.g. while layouts render).
        self.preview_png_b64 = None;
        self.preview_meta = serde_json::Value::Null;
    }

    /// End the GPU stage while keeping its final preview PNG readable (e.g. so the 3D clay cube stays
    /// spinning during the follow-up CPU `process_lowpoly` phase; `begin()` clears it on the next job).
    pub fn finish_keep_preview(&mut self) {
        if let Some(t) = self.started_at {
            self.finished_elapsed = Some((t.elapsed().as_secs_f64() * 100.0).round() / 100.0);
        }
        self.running = false;
        if self.total > 0 {
            self.step = self.total;
            self.fraction = 1.0;
        }
        self.suppress_preview = false;
        self.step_offset = 0;
        self.total_override = 0;
        sync_anima_preview_gate(true);
    }

    pub fn progress_json(&self) -> serde_json::Value {
        let elapsed = if self.running {
            self.started_at
                .map(|t| (t.elapsed().as_secs_f64() * 100.0).round() / 100.0)
                .unwrap_or(0.0)
        } else {
            self.finished_elapsed.unwrap_or_else(|| {
                self.started_at
                    .map(|t| (t.elapsed().as_secs_f64() * 100.0).round() / 100.0)
                    .unwrap_or(0.0)
            })
        };
        serde_json::json!({
            "running": self.running,
            "active": self.running,
            "stage": self.stage,
            "detail": self.detail,
            "step": self.step,
            "total": self.total,
            "fraction": self.fraction,
            "elapsed": elapsed,
        })
    }

    pub fn preview_json(&self) -> serde_json::Value {
        LAST_PREVIEW_POLL_MS.store(now_epoch_ms(), std::sync::atomic::Ordering::Relaxed);
        if self.running {
            sync_anima_preview_gate(self.suppress_preview);
        }
        serde_json::json!({
            "stage": self.stage,
            "job_id": self.job_id,
            "step": self.preview_step,
            "progress": self.progress_json(),
            "image_b64": self.preview_png_b64,
            "meta": self.preview_meta,
        })
    }
}

extern "C" fn on_dgl_progress(progress: *const SdGenerationProgress, data: *mut c_void) {
    if progress.is_null() || data.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| unsafe {
        let ev = &*progress;
        let lock = &*(data as *const Mutex<LiveProgress>);
        let stage_str = if ev.stage.is_null() {
            ""
        } else {
            CStr::from_ptr(ev.stage).to_str().unwrap_or("")
        };
        let detail_str = if ev.detail.is_null() {
            ""
        } else {
            CStr::from_ptr(ev.detail).to_str().unwrap_or("")
        };
        let unit_str = if ev.unit.is_null() {
            ""
        } else {
            CStr::from_ptr(ev.unit).to_str().unwrap_or("")
        };
        let completed = ev.completed.max(0) as usize;
        let total = ev.total.max(0) as usize;

        if let Ok(mut g) = lock.lock() {
            // Update step progress during sampling passes; ignore 1-step KV ref passes
            let is_sampling = stage_str.eq_ignore_ascii_case("sample")
                || unit_str.eq_ignore_ascii_case("step")
                || unit_str.eq_ignore_ascii_case("steps");
            if is_sampling && total > 1 {
                let eff_step = g.step_offset + completed;
                let eff_total = if g.total_override > 0 {
                    g.total_override.max(eff_step)
                } else {
                    g.step_offset + total
                };
                g.step = eff_step;
                g.total = eff_total;
                g.fraction = if eff_total > 0 {
                    (eff_step as f64 / eff_total as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            } else if !detail_str.is_empty() && g.step == 0 {
                g.detail = detail_str.to_string();
            } else if !stage_str.is_empty() && g.step == 0 {
                g.detail = stage_str.to_string();
            }
        }
    });
}

extern "C" fn on_dgl_preview(
    info: *const SdPreviewInfo,
    step: c_int,
    frame_count: c_int,
    frames: *const *const SdTensor,
    is_noisy: bool,
    userdata: *mut c_void,
) {
    if is_noisy || frame_count <= 0 || frames.is_null() || userdata.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| unsafe {
        let total_steps = if info.is_null() { 0 } else { (*info).total_steps };
        if total_steps <= 1 {
            // Skip 1-step KV ref-encoding pass previews
            return;
        }
        let lock = &*(userdata as *const Mutex<LiveProgress>);
        if let Ok(g) = lock.lock() {
            if g.suppress_preview {
                return;
            }
        }
        let t = *frames;
        if t.is_null() {
            return;
        }
        let dtype = sd_tensor_type(t);
        let rank = sd_tensor_rank(t);
        if rank < 3 {
            return;
        }
        let c = sd_tensor_dim(t, 0) as usize;
        let w = sd_tensor_dim(t, 1) as usize;
        let h = sd_tensor_dim(t, 2) as usize;
        if w == 0 || h == 0 || (c != 3 && c != 4) {
            return;
        }
        let nbytes = sd_tensor_byte_size(t);
        let raw = sd_tensor_data(t);
        if raw.is_null() {
            return;
        }
        let u8s: Vec<u8> = if dtype == SD_TENSOR_U8 && nbytes >= w * h * c {
            std::slice::from_raw_parts(raw as *const u8, w * h * c).to_vec()
        } else if dtype == SD_TENSOR_F32 && nbytes >= w * h * c * 4 {
            std::slice::from_raw_parts(raw as *const f32, w * h * c)
                .iter()
                .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect()
        } else {
            return;
        };

        let dyn_im = if c == 4 {
            match RgbaImage::from_raw(w as u32, h as u32, u8s) {
                Some(im) => DynamicImage::ImageRgba8(im),
                None => return,
            }
        } else {
            match RgbImage::from_raw(w as u32, h as u32, u8s) {
                Some(im) => DynamicImage::ImageRgb8(im),
                None => return,
            }
        };

        let mut png_buf = Vec::new();
        if dyn_im
            .write_to(&mut Cursor::new(&mut png_buf), ImageFormat::Png)
            .is_err()
        {
            return;
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_buf);
        if let Ok(mut g) = lock.lock() {
            if !g.suppress_preview {
                g.preview_step = step.max(1) as usize;
                g.preview_png_b64 = Some(b64);
            }
        }
    });
}

/// Persistent resident Anima inference engine backed by `sd_dgl_ctx_t`.
///
/// Must only be accessed from the single serialized GPU worker thread (except `cancel`,
/// which is documented thread-safe by `stable-diffusion.h`).
pub struct SdEngine {
    ctx: NonNull<SdDglCtx>,
    progress: Arc<Mutex<LiveProgress>>,
    variant_key: String,
}

// Raw pointer is only mutated under the worker mutex; cancel uses an atomic inside sd.cpp.
unsafe impl Send for SdEngine {}

impl SdEngine {
    pub fn new(progress: Arc<Mutex<LiveProgress>>, variant_key: String) -> Result<Self, String> {
        ensure_sd_log_callback();
        let ptr = unsafe { sd_dgl_ctx_create() };
        let ctx = NonNull::new(ptr)
            .ok_or_else(|| format!("sd_dgl_ctx_create failed: {}", last_error_string()))?;
        let engine = Self { ctx, progress, variant_key };
        let _ = engine.set_opt("embed_metadata", "false");
        let _ = engine.set_opt("conditioning_cache_size", "16");
        let ud = Arc::as_ptr(&engine.progress) as *mut c_void;
        let proj_mode = CString::new("proj").unwrap();
        unsafe {
            let _ = sd_dgl_ctx_set_progress_callback(
                engine.ctx.as_ptr(),
                Some(on_dgl_progress),
                ud,
            );
            let _ = sd_dgl_ctx_set_preview_callback(
                engine.ctx.as_ptr(),
                Some(on_dgl_preview),
                proj_mode.as_ptr(),
                1,
                true,
                false,
                ud,
            );
        }
        Ok(engine)
    }

    pub fn set_opt(&self, key: &str, val: &str) -> bool {
        let Ok(ck) = CString::new(key) else { return false };
        let Ok(cv) = CString::new(val) else { return false };
        unsafe { sd_dgl_ctx_set(self.ctx.as_ptr(), ck.as_ptr(), cv.as_ptr()) }
    }

    pub fn variant_key(&self) -> &str {
        &self.variant_key
    }

    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle { ptr: self.ctx.as_ptr() }
    }

    fn run_dgl(
        &self,
        source: &str,
        inputs: &[(&str, &OwnedTensor)],
    ) -> Result<OwnedDglResult, String> {
        if let Ok(g) = self.progress.lock() {
            sync_anima_preview_gate(g.suppress_preview);
        }
        let csrc = CString::new(source).map_err(|e| e.to_string())?;
        let cnames: Vec<CString> = inputs
            .iter()
            .map(|(n, _)| CString::new(*n).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let cinputs: Vec<SdDglTensorInput> = cnames
            .iter()
            .zip(inputs.iter())
            .map(|(cn, (_, t))| SdDglTensorInput {
                name: cn.as_ptr(),
                tensor: t.as_ptr(),
            })
            .collect();

        let mut res_ptr: *mut SdDglResult = ptr::null_mut();
        let st = unsafe {
            sd_dgl_run(
                self.ctx.as_ptr(),
                csrc.as_ptr(),
                if cinputs.is_empty() {
                    ptr::null()
                } else {
                    cinputs.as_ptr()
                },
                cinputs.len(),
                &mut res_ptr,
            )
        };
        if st == SD_STATUS_CANCELLED {
            if !res_ptr.is_null() {
                unsafe {
                    sd_dgl_result_free(res_ptr);
                }
            }
            return Err(CANCELLED_ERR_MARKER.to_string());
        }
        if st != SD_STATUS_OK || res_ptr.is_null() {
            return Err(format!("sd_dgl_run failed (status={}): {}", st, last_error_string()));
        }
        Ok(OwnedDglResult {
            ptr: NonNull::new(res_ptr).unwrap(),
        })
    }

    fn load_common_snippet(m: &ModelPaths) -> Result<String, String> {
        let te_backend = if m.te_on_cpu { r#", backend = "cpu""# } else { "" };
        let dit_type = m.lora_merge.dit_wtype_arg();
        Ok(format!(
            "    base_model = load_dit({}, family = \"anima\", flash_attn_mode = \"on\"{})\n\
             \x20   text = load_text_encoder({}, family = \"anima\"{})\n\
             \x20   vae = load_vae({}, family = \"anima\", conv_direct_mode = \"on\", tensor_type_rules = \"^vae\\\\.=f16\")\n",
            dgl_quote(&model_path(&m.dit_path)?),
            dit_type,
            dgl_quote(&model_path(&m.text_path)?),
            te_backend,
            dgl_quote(&model_path(&m.vae_path)?),
        ))
    }

    /// Generate a 2D / Pixel / T-Pose / Ref-conditioned image, with optional Clean-T=0 RGBA v2 alpha.
    /// Returns `(width, height, channels (3 or 4), raw u8 bytes)`.
    /// Prepare & capture Pass-0 reference KV slots (`ref_v2` or multi-stream `anima_ref_kv/1`).
    /// Must be called BEFORE arming VACE so reference KV capture never sees VACE hints.
    /// Returns the target-stream LoRAs to apply in Stage 2 before `req.loras`.
    fn arm_ref_kv(
        &self,
        req: &Gen2DReq,
        w: usize,
        h: usize,
        lw: usize,
        lh: usize,
        lora_mode: &str,
        common: &str,
        effective_prompt: &str,
    ) -> Result<Vec<LoraSpec>, String> {
        let Some(ref rp) = req.ref_adapter_path else {
            return Ok(Vec::new());
        };
        let slots: Vec<RefSlotReq> = if !req.ref_slots.is_empty() {
            req.ref_slots.clone()
        } else if let Some(ref rrgb) = req.ref_rgb {
            vec![RefSlotReq {
                rgb: rrgb.clone(),
                mode: None,
                mode_blend_to: None,
                mode_blend: 0.0,
                t_index: None,
                centered: None,
                offset_ratio: None,
                skip_cross_attn: None,
                block_start: 0,
                logit_bias: 0.0,
                append_kv: false,
            }]
        } else {
            return Ok(Vec::new());
        };

        let adapter_path = model_path(rp)?;
        let is_multi_stream = crate::ref_kv::is_ref_kv_adapter(&adapter_path);
        let ok_begin = unsafe { polysprite_anima_ref_begin() };
        if !ok_begin {
            return Err("polysprite_anima_ref_begin failed".into());
        }

        let target_h_p = (lh / 2) as c_int;
        let target_w_p = (lw / 2) as c_int;
        let mut tgt_loras: Vec<LoraSpec> = Vec::new();

        if is_multi_stream {
            let info = crate::ref_kv::load_ref_kv_info(&adapter_path)?;
            let mut seen_tgt = std::collections::HashSet::<String>::new();
            for slot in &slots {
                let mode = slot.mode.as_deref().unwrap_or("cs");
                let embed = info.resolve_mode_embed(mode, slot.mode_blend_to.as_deref(), slot.mode_blend)?;
                let embed_ptr = embed.as_ref().map(|e| e.as_ptr()).unwrap_or(ptr::null());
                let t_index = slot.t_index.unwrap_or(info.ref_t);
                let centered = slot.centered.unwrap_or(true);
                let offset_ratio = slot.offset_ratio.unwrap_or(0.0);
                let skip_ca = slot.skip_cross_attn.unwrap_or(false);

                let ok_slot = unsafe {
                    polysprite_anima_ref_prepare_slot(
                        t_index as c_int,
                        centered,
                        offset_ratio,
                        target_h_p,
                        target_w_p,
                        skip_ca,
                        slot.block_start as c_int,
                        slot.logit_bias,
                        slot.append_kv,
                        embed_ptr,
                    )
                };
                if !ok_slot {
                    return Err("polysprite_anima_ref_prepare_slot failed".into());
                }

                let mut ref_lora_block = String::new();
                let mut cur_m = "base_model".to_string();
                for (si, stream) in info.ref_streams_for_mode(mode).iter().enumerate() {
                    let lora_p = crate::ref_kv::materialize_stream_lora(&adapter_path, stream)?;
                    let next_m = format!("rm_{}", si + 1);
                    ref_lora_block.push_str(&format!(
                        "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                        next_m,
                        cur_m,
                        dgl_quote(&lora_p.to_string_lossy()),
                        req.ref_strength,
                        dgl_quote(lora_mode)
                    ));
                    cur_m = next_m;
                }
                for stream in info.tgt_streams_for_mode(mode) {
                    if seen_tgt.insert(stream.clone()) {
                        let lora_p = crate::ref_kv::materialize_stream_lora(&adapter_path, &stream)?;
                        tgt_loras.push(LoraSpec {
                            path: lora_p.to_string_lossy().to_string(),
                            strength: req.ref_strength,
                        });
                    }
                }

                let (rw, rh, ref rrgb) = slot.rgb;
                let ref_t = OwnedTensor::new_u8_image(rw, rh, 3, rrgb)?;
                let ref_sc = format!(
                    "# version: 0.0.0\nfn main(ref_img) {{\n\
                     {common}{lora}\
                     \x20   vrng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   cond = encode_prompt(text, \"\", width = {w}, height = {h})\n\
                     \x20   z_ref = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(ref_img, channels = 3), rng = vrng, posterior = \"mode\"))\n\
                     \x20   _ref_kv = sample(z_ref, tensor::vector([0.000001, 0.0]), predict = predictor({m}, cond), method = \"euler\", rng = vrng)\n\
                     \x20   return {{z_ref = z_ref}}\n}}\n",
                    common = common,
                    lora = ref_lora_block,
                    w = w,
                    h = h,
                    m = cur_m,
                );
                let _ = self.run_dgl(&ref_sc, &[("ref_img", &ref_t)])?;
            }
        } else {
            // Single-LoRA asymmetric adapter (e.g. anima_ref_adapter_v2_r64)
            let mut ref_lora_block = String::new();
            let mut cur_m = "m_1".to_string();
            ref_lora_block.push_str(&format!(
                "    m_1 = apply_lora(base_model, load_lora({}), weight = {:.4}, mode = {})\n",
                dgl_quote(&adapter_path),
                req.ref_strength,
                dgl_quote(lora_mode)
            ));
            let mut idx = 1usize;
            for l in &req.loras {
                if l.path.is_empty() || l.strength == 0.0 {
                    continue;
                }
                idx += 1;
                let next_m = format!("m_{}", idx);
                ref_lora_block.push_str(&format!(
                    "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                    next_m,
                    cur_m,
                    dgl_quote(&model_path(&l.path)?),
                    l.strength,
                    dgl_quote(lora_mode)
                ));
                cur_m = next_m;
            }
            for slot in &slots {
                let t_index = slot.t_index.unwrap_or(1);
                let centered = slot.centered.unwrap_or(false);
                let offset_ratio = slot.offset_ratio.unwrap_or(1.0);
                let skip_ca = slot.skip_cross_attn.unwrap_or(true);
                let ok_slot = unsafe {
                    polysprite_anima_ref_prepare_slot(
                        t_index as c_int,
                        centered,
                        offset_ratio,
                        target_h_p,
                        target_w_p,
                        skip_ca,
                        slot.block_start as c_int,
                        slot.logit_bias,
                        slot.append_kv,
                        ptr::null(),
                    )
                };
                if !ok_slot {
                    return Err("polysprite_anima_ref_prepare_slot failed".into());
                }
                let (rw, rh, ref rrgb) = slot.rgb;
                let ref_t = OwnedTensor::new_u8_image(rw, rh, 3, rrgb)?;
                let ref_sc = format!(
                    "# version: 0.0.0\nfn main(ref_img) {{\n\
                     {common}{lora}\
                     \x20   vrng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   cond = encode_prompt(text, {p}, width = {w}, height = {h})\n\
                     \x20   z_ref = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(ref_img, channels = 3), rng = vrng, posterior = \"mode\"))\n\
                     \x20   _ref_kv = sample(z_ref, tensor::vector([0.000001, 0.0]), predict = predictor({m}, cond), method = \"euler\", rng = vrng)\n\
                     \x20   return {{z_ref = z_ref}}\n}}\n",
                    common = common,
                    lora = ref_lora_block,
                    p = dgl_quote(effective_prompt),
                    w = w,
                    h = h,
                    m = cur_m,
                );
                let _ = self.run_dgl(&ref_sc, &[("ref_img", &ref_t)])?;
            }
            tgt_loras.push(LoraSpec {
                path: adapter_path,
                strength: req.ref_strength,
            });
        }

        Ok(tgt_loras)
    }

    /// Encodes each direction's words appended to the prompt (as the prompt is sent: negatives folded in when
    /// there is no CFG) and finds their span by comparing with the prompt alone. Words that add no token are skipped.
    fn encode_directions(&self, req: &Gen2DReq, common: &str, w: usize, h: usize) -> Result<Vec<EncodedDirection>, String> {
        let Some(ref d) = req.directions else {
            return Ok(Vec::new());
        };
        let items: Vec<&DirectionReq> = d.items.iter().filter(|i| i.strength != 0.0 && !i.words.trim().is_empty()).collect();
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let use_cfg = req.cfg > 1.01;
        let sent = |p: &str| {
            if !use_cfg && !req.negative.trim().is_empty() {
                fold_negative_into_prompt(p, &req.negative)
            } else {
                p.to_string()
            }
        };
        let mut script = format!("# version: 0.0.0\nfn main() {{\n{common}");
        let mut outputs = vec!["ids0 = c0.t5_ids".to_string()];
        script.push_str(&format!(
            "    c0 = encode_prompt(text, {}, width = {}, height = {})\n",
            dgl_quote(&sent(&req.prompt)),
            w,
            h
        ));
        for (i, it) in items.iter().enumerate() {
            let n = i + 1;
            script.push_str(&format!(
                "    c{n} = encode_prompt(text, {}, width = {w}, height = {h})\n",
                dgl_quote(&sent(&format!("{}, {}", req.prompt.trim_end(), it.words.trim())))
            ));
            outputs.push(format!("x{n} = c{n}.crossattn, ids{n} = c{n}.t5_ids, w{n} = c{n}.t5_weights"));
        }
        script.push_str(&format!("    return {{{}}}\n}}\n", outputs.join(", ")));
        let res = self.run_dgl(&script, &[])?;
        let base = res.extract_i32_vec("ids0")?;
        let mut out = Vec::with_capacity(items.len());
        for (i, it) in items.iter().enumerate() {
            let n = i + 1;
            let states = res.extract_f32_vec(&format!("x{n}"))?;
            let ids = res.extract_i32_vec(&format!("ids{n}"))?;
            let weights = res.extract_f32_vec(&format!("w{n}"))?;
            if states.is_empty() || states.len() % 1024 != 0 || weights.len() != ids.len() {
                return Err(format!("Unexpected encoding for direction '{}'", it.words));
            }
            if let Some(span) = added_span(&base, &ids) {
                out.push(EncodedDirection { states, ids, weights, span, strength: it.strength });
            }
        }
        Ok(out)
    }

    pub fn generate_2d(&self, req: &Gen2DReq) -> Result<(usize, usize, usize, Vec<u8>), String> {
        let _guard = AnimaModeGuard;
        set_preview_tae(
            req.models
                .preview_tae_path
                .as_deref()
                .or(req.pixel_tae_path.as_deref()),
        )?;

        let w = (req.width / 16).max(4) * 16;
        let h = (req.height / 16).max(4) * 16;
        let lw = w / 8;
        let lh = h / 8;
        let sampler = engine_sampler(&req.sampler);
        let scheduler = engine_scheduler(&req.scheduler);
        let lora_mode = req.models.lora_merge.positive_lora_mode(&req.models.dit_path, req.models.low_vram);

        let mut owned_inputs: Vec<(&str, OwnedTensor)> = Vec::new();
        let mut main_params: Vec<&str> = Vec::new();

        if let Some((iw, ih, ref rgb)) = req.init_rgb {
            owned_inputs.push(("init_img", OwnedTensor::new_u8_image(iw, ih, 3, rgb)?));
            main_params.push("init_img");
        }
        if let Some((mw, mh, ref mask)) = req.noise_mask {
            owned_inputs.push(("noise_mask", OwnedTensor::new_f32_mask(mw, mh, mask)?));
            main_params.push("noise_mask");
        }
        let use_cfg = req.cfg > 1.01;
        let effective_prompt = if !use_cfg && !req.negative.trim().is_empty() {
            fold_negative_into_prompt(&req.prompt, &req.negative)
        } else {
            req.prompt.clone()
        };
        let common = Self::load_common_snippet(&req.models)?;
        let directions = self.encode_directions(req, &common, w, h)?;

        // Optional Pass 0 for Reference KV adapters (`ref_v2` or multi-stream `anima_ref_kv/1`).
        // Must execute BEFORE arming VACE so reference KV capture never sees VACE hints.
        let ref_tgt_loras = self.arm_ref_kv(req, w, h, lw, lh, lora_mode, &common, &effective_prompt)?;

        // Optional Anima VACE Depth ControlNet: encode control image via resident Qwen VAE -> arm VACE
        if let (Some(ref vace_path), Some((cw, ch, ref crgb))) =
            (&req.vace_controlnet_path, &req.vace_control_rgb)
        {
            if !vace_path.trim().is_empty() && req.vace_strength.abs() > 1e-6 {
                let ctrl_t = OwnedTensor::new_u8_image(*cw, *ch, 3, crgb)?;
                let enc_script = format!(
                    "# version: 0.0.0\n\
                     fn main(ctrl_img) {{\n\
                     \x20   vae = load_vae({}, family = \"anima\", conv_direct_mode = \"on\", tensor_type_rules = \"^vae\\\\.=f16\")\n\
                     \x20   rng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   ctrl_f32 = image::to_f32(ctrl_img, channels = 3)\n\
                     \x20   z_ctrl = vae_to_dit_latents(vae, vae_encode(vae, ctrl_f32, rng = rng, posterior = \"mode\"))\n\
                     \x20   return {{z_ctrl = z_ctrl}}\n\
                     }}\n",
                    dgl_quote(&model_path(&req.models.vae_path)?),
                );
                let enc_res = self.run_dgl(&enc_script, &[("ctrl_img", &ctrl_t)])?;
                let z_ctrl = enc_res.extract_f32_vec("z_ctrl")?;
                if z_ctrl.len() != 16 * lh * lw {
                    return Err(format!(
                        "VACE control latent size mismatch: got {}, expected {} ({}x{})",
                        z_ctrl.len(),
                        16 * lh * lw,
                        lw,
                        lh
                    ));
                }
                let c_vace = CString::new(model_path(vace_path)?)
                    .map_err(|_| "NUL in vace_controlnet_path".to_string())?;
                let ok = unsafe {
                    polysprite_anima_set_vace(
                        c_vace.as_ptr(),
                        lh as c_int,
                        lw as c_int,
                        z_ctrl.as_ptr(),
                        req.vace_strength,
                        req.vace_start_percent,
                        req.vace_end_percent,
                    )
                };
                if !ok {
                    return Err(format!("polysprite_anima_set_vace failed for {}", vace_path));
                }
            }
        }
        if let Some(ref window) = req.directions {
            arm_directions(window, &directions)?;
        }

        let mut script = String::with_capacity(4096);
        script.push_str("# version: 0.0.0\nfn main(");
        script.push_str(&main_params.join(", "));
        script.push_str(") {\n");
        script.push_str(&common);
        script.push_str(&format!("    rng = make_rng(\"cpu\", seed = {})\n", req.seed));

        // Build active model with target RefKV LoRAs + user LoRAs (SSA bindings for DGL)
        let mut cur_model = "base_model".to_string();
        let mut m_idx = 0usize;
        for l in &ref_tgt_loras {
            if l.path.is_empty() || l.strength == 0.0 {
                continue;
            }
            m_idx += 1;
            let next_m = format!("m_{}", m_idx);
            script.push_str(&format!(
                "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                next_m,
                cur_model,
                dgl_quote(&l.path),
                l.strength,
                dgl_quote(lora_mode)
            ));
            cur_model = next_m;
        }
        for l in &req.loras {
            if l.path.is_empty() || l.strength == 0.0 {
                continue;
            }
            m_idx += 1;
            let next_m = format!("m_{}", m_idx);
            script.push_str(&format!(
                "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                next_m,
                cur_model,
                dgl_quote(&model_path(&l.path)?),
                l.strength,
                dgl_quote(lora_mode)
            ));
            cur_model = next_m;
        }

        let fork_k = req.fork_steps;
        let use_fork = req.init_rgb.is_none()
            && fork_k > 0
            && fork_k < req.steps
            && req
                .base_prompt
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
        script.push_str(&format!(
            "    cond = encode_prompt(text, {}, width = {}, height = {})\n",
            dgl_quote(&effective_prompt),
            w,
            h
        ));
        if use_fork {
            let base_raw = req.base_prompt.as_deref().unwrap_or("");
            let effective_base = if !use_cfg && !req.negative.trim().is_empty() {
                fold_negative_into_prompt(base_raw, &req.negative)
            } else {
                base_raw.to_string()
            };
            script.push_str(&format!(
                "    cond_base = encode_prompt(text, {}, width = {}, height = {})\n",
                dgl_quote(&effective_base),
                w,
                h
            ));
        }
        if use_cfg {
            script.push_str(&format!(
                "    uncond = encode_prompt(text, {}, width = {}, height = {})\n",
                dgl_quote(&req.negative),
                w,
                h
            ));
        }

        // Target predictor (with or without CFG)
        if use_cfg {
            script.push_str(&format!(
                "    pred = cfg(predictor({}, cond), predictor({}, uncond), scale = {:.4})\n",
                cur_model, cur_model, req.cfg
            ));
            if use_fork {
                script.push_str(&format!(
                    "    pred_base = cfg(predictor({}, cond_base), predictor({}, uncond), scale = {:.4})\n",
                    cur_model, cur_model, req.cfg
                ));
            }
        } else {
            script.push_str(&format!("    pred = predictor({}, cond)\n", cur_model));
            if use_fork {
                script.push_str(&format!("    pred_base = predictor({}, cond_base)\n", cur_model));
            }
        }

        // Starting latent (txt2img vs img2img + optional noise_mask)
        if req.init_rgb.is_some() && (req.denoise < 0.999 || req.noise_mask.is_some()) {
            // Slice the final `steps + 1` sigmas of a longer schedule so all `req.steps` denoising steps
            // run over the `[denoise..0]` tail.
            let steps = req.steps.max(1);
            let denoise = req.denoise.clamp(0.01, 1.0);
            let total_steps = if denoise >= 0.999 { steps } else { denoise_total_steps(steps, denoise) };
            let start_idx = total_steps - steps;
            script.push_str(&format!(
                "    init_f32 = image::to_f32(init_img, channels = 3)\n\
                 \x20   z_init = vae_to_dit_latents(vae, vae_encode(vae, init_f32, rng = rng, posterior = \"mode\"))\n\
                 \x20   full_sigmas = make_sigmas(pred, latent = z_init, steps = {}, scheduler = {}, flow_shift = {:.4})\n\
                 \x20   sigmas = full_sigmas[{}:]\n\
                 \x20   noise = tensor::randn_like(z_init, rng = rng)\n\
                 \x20   start = add_noise(pred, z_init, noise, sigma = sigmas[0])\n",
                total_steps,
                dgl_quote(scheduler),
                req.flow_shift,
                start_idx,
            ));
            if req.noise_mask.is_some() {
                script.push_str(&format!(
                    "    z_rgb = sample(start, sigmas, predict = pred, method = {}, rng = rng, base = z_init, denoise_mask = noise_mask)\n",
                    dgl_quote(sampler)
                ));
            } else {
                script.push_str(&format!(
                    "    z_rgb = sample(start, sigmas, predict = pred, method = {}, rng = rng)\n",
                    dgl_quote(sampler)
                ));
            }
        } else if use_fork {
            script.push_str(&format!(
                "    z0 = tensor::zeros([{}, {}, 16, 1])\n\
                 \x20   sigmas = make_sigmas(pred_base, latent = z0, steps = {}, scheduler = {}, flow_shift = {:.4})\n\
                 \x20   start = add_noise(pred_base, z0, tensor::randn_like(z0, rng = rng), sigma = sigmas[0])\n\
                 \x20   z_fork = sample(start, sigmas[0:{}], predict = pred_base, method = {}, rng = rng)\n\
                 \x20   z_rgb = sample(z_fork, sigmas[{}:], predict = pred, method = {}, rng = rng)\n",
                lw,
                lh,
                req.steps,
                dgl_quote(scheduler),
                req.flow_shift,
                fork_k + 1,
                dgl_quote(sampler),
                fork_k,
                dgl_quote(sampler)
            ));
        } else {
            script.push_str(&format!(
                "    z0 = tensor::zeros([{}, {}, 16, 1])\n\
                 \x20   sigmas = make_sigmas(pred, latent = z0, steps = {}, scheduler = {}, flow_shift = {:.4})\n\
                 \x20   start = add_noise(pred, z0, tensor::randn_like(z0, rng = rng), sigma = sigmas[0])\n\
                 \x20   z_rgb = sample(start, sigmas, predict = pred, method = {}, rng = rng)\n",
                lw,
                lh,
                req.steps,
                dgl_quote(scheduler),
                req.flow_shift,
                dgl_quote(sampler)
            ));
        }

        let use_tae = req.pixel_tae_path.as_deref().map(|s| !s.is_empty()).unwrap_or(false);
        if use_tae {
            script.push_str("    return {z_rgb = z_rgb}\n}\n");
            let refs: Vec<(&str, &OwnedTensor)> = owned_inputs.iter().map(|(k, v)| (*k, v)).collect();
            let res = self.run_dgl(&script, &refs)?;
            let z_rgb_diff = res.extract_f32_vec("z_rgb")?;
            drop(_guard);

            let tae_path = req.pixel_tae_path.as_ref().unwrap();
            let z_rgb_vae = unnorm_wan21_latent(&z_rgb_diff, lh, lw);
            let rgb_chw = decode_pixel_tae(tae_path, &z_rgb_vae, lh, lw)?;
            let out_w = lw * 2;
            let out_h = lh * 2;
            let hw = out_w * out_h;

            if let Some(ref alpha_path) = req.alpha_adapter_path {
                if let Ok(mut g) = self.progress.lock() {
                    g.set_subpass("Cutting out alpha", req.steps, true);
                }
                let z_alp_diff = self.extract_alpha_from_latent(
                    &req.models,
                    alpha_path,
                    &z_rgb_diff,
                    lw,
                    lh,
                    w,
                    h,
                    req.alpha_steps.max(1),
                    0,
                )?;
                let z_alp_vae = unnorm_wan21_latent(&z_alp_diff, lh, lw);
                let mut rgb_u8 = Vec::with_capacity(hw * 3);
                for i in 0..hw {
                    rgb_u8.push((rgb_chw[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgb_u8.push((rgb_chw[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgb_u8.push((rgb_chw[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                let pa_tae = req
                    .pixel_alpha_tae_path
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "Pixel Alpha decoder (`pixel_alpha_tae.safetensors`) is required for 1x RGBA pixel-art cutouts".to_string()
                    })?;
                // RGB-guided 2x binary alpha decoder (matches quantized u8 RGB input used in training).
                let mut rgb_q_chw = vec![0.0f32; 3 * hw];
                for i in 0..hw {
                    rgb_q_chw[i] = rgb_u8[i * 3] as f32 / 255.0;
                    rgb_q_chw[hw + i] = rgb_u8[i * 3 + 1] as f32 / 255.0;
                    rgb_q_chw[2 * hw + i] = rgb_u8[i * 3 + 2] as f32 / 255.0;
                }
                let alpha = decode_pixel_alpha_tae(pa_tae, &z_alp_vae, &rgb_q_chw, lh, lw)?;
                let mask: Vec<bool> = alpha.iter().map(|&a| a >= 0.5).collect();
                let mut rgba = Vec::with_capacity(hw * 4);
                for i in 0..hw {
                    rgba.extend_from_slice(&rgb_u8[i * 3..i * 3 + 3]);
                    rgba.push(if mask[i] { 255 } else { 0 });
                }
                polysprite_kernels::sprite_cleanup::clean_sprite_rgba(
                    &mut rgba,
                    out_w,
                    out_h,
                    Some(&alpha),
                    true,
                    polysprite_kernels::sprite_cleanup::DEFAULT_HOLE_AREA,
                );
                return Ok((out_w, out_h, 4, rgba));
            } else {
                let mut rgb_u8 = Vec::with_capacity(hw * 3);
                for i in 0..hw {
                    rgb_u8.push((rgb_chw[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgb_u8.push((rgb_chw[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgb_u8.push((rgb_chw[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                return Ok((out_w, out_h, 3, rgb_u8));
            }
        }

        let use_alpha_tae = req.alpha_adapter_path.is_some() && req.alpha_tae_path.is_some();
        if use_alpha_tae {
            script.push_str(
                "    rgb_img = vae_decode(vae, dit_to_vae_latents(vae, z_rgb))\n\
                 \x20   return {rgb = rgb_img, z = z_rgb}\n\
                 }\n",
            );
        } else {
            script.push_str(
                "    rgb_img = vae_decode(vae, dit_to_vae_latents(vae, z_rgb))\n\
                 \x20   return {rgb = rgb_img}\n\
                 }\n",
            );
        }

        let refs: Vec<(&str, &OwnedTensor)> = owned_inputs.iter().map(|(k, v)| (*k, v)).collect();
        let res = self.run_dgl(&script, &refs)?;
        let (out_w, out_h, out_c, rgb_u8) = res.extract_u8_image("rgb")?;
        let z_rgb_diff_opt = if use_alpha_tae {
            Some(res.extract_f32_vec("z")?)
        } else {
            None
        };
        drop(_guard);

        // Optional Stage 2: Clean-T=0 Native RGBA v2
        if let Some(ref alpha_path) = req.alpha_adapter_path {
            if let Ok(mut g) = self.progress.lock() {
                g.set_subpass("Cutting out alpha", req.steps, true);
            }
            // Fast & cleaner AlphaTAE-8x-Guided v5b path: latent-to-latent Alpha v2 + 5ms neural alpha & rim decontamination!
            if let (Some(ref alpha_tae), Some(ref z_rgb_diff)) =
                (&req.alpha_tae_path, &z_rgb_diff_opt)
            {
                if out_w == lw * 8 && out_h == lh * 8 && rgb_u8.len() >= out_w * out_h * 3 {
                    let z_alp_diff = self.extract_alpha_from_latent(
                        &req.models,
                        alpha_path,
                        z_rgb_diff,
                        lw,
                        lh,
                        w,
                        h,
                        req.alpha_steps.max(1),
                        0,
                    )?;
                    let z_alp_vae = unnorm_wan21_latent(&z_alp_diff, lh, lw);
                    let n_pix = out_w * out_h;
                    let mut rgb_chw = vec![0.0f32; 3 * n_pix];
                    for i in 0..n_pix {
                        rgb_chw[i] = rgb_u8[i * 3] as f32 / 255.0;
                        rgb_chw[n_pix + i] = rgb_u8[i * 3 + 1] as f32 / 255.0;
                        rgb_chw[2 * n_pix + i] = rgb_u8[i * 3 + 2] as f32 / 255.0;
                    }
                    let (alpha_f32, rgb_clean_chw) =
                        decode_alpha_tae(alpha_tae, &z_alp_vae, &rgb_chw, lh, lw)?;
                    let mut rgba = Vec::with_capacity(n_pix * 4);
                    for i in 0..n_pix {
                        rgba.push((rgb_clean_chw[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                        rgba.push(
                            (rgb_clean_chw[n_pix + i].clamp(0.0, 1.0) * 255.0).round() as u8,
                        );
                        rgba.push(
                            (rgb_clean_chw[2 * n_pix + i].clamp(0.0, 1.0) * 255.0).round() as u8,
                        );
                        rgba.push((alpha_f32[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    }
                    return Ok((out_w, out_h, 4, rgba));
                }
            }

            let alpha_u8 = self.extract_alpha(&AlphaReq {
                models: ModelPaths {
                    dit_path: req.models.dit_path.clone(),
                    text_path: req.models.text_path.clone(),
                    vae_path: req.models.vae_path.clone(),
                    te_on_cpu: req.models.te_on_cpu,
                    low_vram: req.models.low_vram,
                    lora_merge: req.models.lora_merge,
                    preview_tae_path: req.models.preview_tae_path.clone(),
                },
                adapter_path: alpha_path.clone(),
                width: out_w,
                height: out_h,
                rgb: rgb_u8.clone(),
                steps: req.alpha_steps.max(1),
                seed: 0,
            })?;
            let n_pix = out_w * out_h;
            let mut rgba = Vec::with_capacity(n_pix * 4);
            for i in 0..n_pix {
                rgba.push(rgb_u8[i * 3]);
                rgba.push(rgb_u8[i * 3 + 1]);
                rgba.push(rgb_u8[i * 3 + 2]);
                rgba.push(alpha_u8[i]);
            }
            return Ok((out_w, out_h, 4, rgba));
        }

        Ok((out_w, out_h, out_c, rgb_u8))
    }

    /// Clean-T=0 Native RGBA v2 latent-to-latent extraction (skips Qwen VAE encode & decode completely for PixelTAE-2x!).
    fn extract_alpha_from_latent(
        &self,
        models: &ModelPaths,
        adapter_path: &str,
        z_rgb_diff: &[f32],
        lw: usize,
        lh: usize,
        w: usize,
        h: usize,
        steps: usize,
        seed: i64,
    ) -> Result<Vec<f32>, String> {
        let _guard = AnimaModeGuard;
        let cpath = CString::new(model_path(adapter_path)?).map_err(|e| e.to_string())?;
        let ok = unsafe { polysprite_anima_set_alpha(cpath.as_ptr()) };
        if !ok {
            return Err(format!("polysprite_anima_set_alpha failed for {}", adapter_path));
        }
        let z_in = OwnedTensor::new_f32_latent(lw, lh, 16, z_rgb_diff)?;
        let te_backend = if models.te_on_cpu { r#", backend = "cpu""# } else { "" };
        let dit_type = models.lora_merge.dit_wtype_arg();
        let lora_mode = LoraMergeMode::default_lora_mode(&models.dit_path, models.low_vram);
        let script = format!(
            "# version: 0.0.0\n\
             fn main(z_rgb) {{\n\
             \x20   base_model = load_dit({}, family = \"anima\", flash_attn_mode = \"on\"{})\n\
             \x20   text = load_text_encoder({}, family = \"anima\"{})\n\
             \x20   rng = make_rng(\"cpu\", seed = {})\n\
             \x20   uncond = encode_prompt(text, \"\", width = {}, height = {})\n\
             \x20   base_pred = predictor(base_model, uncond)\n\
             \x20   kv_sigmas = tensor::vector([0.000001, 0.0])\n\
             \x20   _kv = sample(z_rgb, kv_sigmas, predict = base_pred, method = \"euler\", rng = rng)\n\
             \x20   alpha_model = apply_lora(base_model, load_lora({}), weight = 1.0, mode = {})\n\
             \x20   alpha_pred = predictor(alpha_model, uncond)\n\
             \x20   sigmas = make_sigmas(alpha_pred, latent = z_rgb, steps = {}, scheduler = \"sgm_uniform\", flow_shift = 3.0)\n\
             \x20   zeros = tensor::zeros_like(z_rgb)\n\
             \x20   start = add_noise(alpha_pred, zeros, tensor::randn_like(z_rgb, rng = rng), sigma = sigmas[0])\n\
             \x20   z_alp = sample(start, sigmas, predict = alpha_pred, method = \"euler\", rng = rng)\n\
             \x20   return {{z_alp = z_alp}}\n\
             }}\n",
            dgl_quote(&model_path(&models.dit_path)?),
            dit_type,
            dgl_quote(&model_path(&models.text_path)?),
            te_backend,
            seed,
            w,
            h,
            dgl_quote(&model_path(adapter_path)?),
            dgl_quote(lora_mode),
            steps.max(1),
        );
        let res = self.run_dgl(&script, &[("z_rgb", &z_in)])?;
        res.extract_f32_vec("z_alp")
    }

    /// Clean-T=0 Native RGBA v2 standalone alpha extraction (`T=0` KV-cache + 4 Euler steps).
    /// Returns grayscale `width * height` u8 alpha matte.
    pub fn extract_alpha(&self, req: &AlphaReq) -> Result<Vec<u8>, String> {
        let _guard = AnimaModeGuard;
        let cpath = CString::new(model_path(&req.adapter_path)?).map_err(|e| e.to_string())?;
        let ok = unsafe { polysprite_anima_set_alpha(cpath.as_ptr()) };
        if !ok {
            return Err(format!("polysprite_anima_set_alpha failed for {}", req.adapter_path));
        }

        let inp = OwnedTensor::new_u8_image(req.width, req.height, 3, &req.rgb)?;
        let lora_mode = LoraMergeMode::default_lora_mode(&req.models.dit_path, req.models.low_vram);
        let script = format!(
            "# version: 0.0.0\n\
             fn main(in_rgb) {{\n\
             {}\
             \x20   rng = make_rng(\"cpu\", seed = {})\n\
             \x20   img_f32 = image::to_f32(in_rgb, channels = 3)\n\
             \x20   z_rgb = vae_to_dit_latents(vae, vae_encode(vae, img_f32, rng = rng, posterior = \"mode\"))\n\
             \x20   uncond = encode_prompt(text, \"\", width = {}, height = {})\n\
             \x20   base_pred = predictor(base_model, uncond)\n\
             \x20   kv_sigmas = tensor::vector([0.000001, 0.0])\n\
             \x20   _kv = sample(z_rgb, kv_sigmas, predict = base_pred, method = \"euler\", rng = rng)\n\
             \x20   alpha_model = apply_lora(base_model, load_lora({}), weight = 1.0, mode = {})\n\
             \x20   alpha_pred = predictor(alpha_model, uncond)\n\
             \x20   sigmas = make_sigmas(alpha_pred, latent = z_rgb, steps = {}, scheduler = \"sgm_uniform\", flow_shift = 3.0)\n\
             \x20   zeros = tensor::zeros_like(z_rgb)\n\
             \x20   start = add_noise(alpha_pred, zeros, tensor::randn_like(z_rgb, rng = rng), sigma = sigmas[0])\n\
             \x20   z_alp = sample(start, sigmas, predict = alpha_pred, method = \"euler\", rng = rng)\n\
             \x20   alpha_img = vae_decode(vae, dit_to_vae_latents(vae, z_alp))\n\
             \x20   return {{alpha = alpha_img}}\n\
             }}\n",
            Self::load_common_snippet(&req.models)?,
            req.seed,
            req.width,
            req.height,
            dgl_quote(&model_path(&req.adapter_path)?),
            dgl_quote(lora_mode),
            req.steps.max(1),
        );

        let res = self.run_dgl(&script, &[("in_rgb", &inp)])?;
        let (aw, ah, ac, raw) = res.extract_u8_image("alpha")?;
        if ac == 1 {
            return Ok(raw);
        }
        // Average RGB channels -> single-channel u8 matte (matches anima.py)
        let n = aw * ah;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let r = raw[i * ac] as u32;
            let g = raw[i * ac + 1] as u32;
            let b = raw[i * ac + 2] as u32;
            out.push(((r + g + b + 1) / 3) as u8);
        }
        Ok(out)
    }

    /// MV-Paint V9 6-view texture painting (`GeomEncoderV4` + `V7SubpixelBranch` + `RefAdapter v2` @ `t=6`
    /// + optional split-routed style LoRA + `FineGeomHeadV7`). Returns 6 `res x res` RGB u8 buffers.
    pub fn mvpaint(&self, req: &MvPaintReq) -> Result<Vec<Vec<u8>>, String> {
        let _guard = AnimaModeGuard;
        set_preview_tae(req.models.preview_tae_path.as_deref())?;
        let geom_res = req.res / 2;
        let hw = geom_res * geom_res;
        let lh = req.res / 8;
        let (rw, rh, ref rrgb) = req.ref_white;
        if req.res % 16 != 0
            || rw == 0
            || rh == 0
            || rw % 16 != 0
            || rh % 16 != 0
            || rrgb.len() != rw * rh * 3
            || req.pos_half_6x3hw.len() != 6 * 3 * hw
            || req.nrm_half_6x3hw.len() != 6 * 3 * hw
            || req.msk_half_6x1hw.len() != 6 * hw
            || req.geom_r8_6x47hw.len() != 6 * 47 * lh * lh
            || req.guide_rgb.len() != 6
            || req.guide_rgb.iter().any(|g| g.len() != req.res * req.res * 3)
        {
            return Err("MV-Paint input dimensions do not match the paint resolution".into());
        }

        let dit_type = req.models.lora_merge.dit_wtype_arg();
        let ref_lora_mode = LoraMergeMode::default_lora_mode(&req.models.dit_path, req.models.low_vram);
        let positive_mode = req.models.lora_merge.positive_lora_mode(&req.models.dit_path, req.models.low_vram);
        let te_backend = if req.models.te_on_cpu { r#", backend = "cpu""# } else { "" };
        let vae_line = format!(
            "vae = load_vae({}, family = \"anima\", conv_direct_mode = \"on\", tensor_type_rules = \"^vae\\\\.=f16\")",
            dgl_quote(&model_path(&req.models.vae_path)?)
        );

        // 1. Pass 0: encode 6 RGB guides -> DiT latents AND capture 28-block RefAdapter v2 K/V at (t=6, h_off=lh/2).
        let ok_ref = unsafe { polysprite_anima_set_ref_t(1.0, true, (lh / 2) as c_int, 6) };
        if !ok_ref {
            return Err("polysprite_anima_set_ref_t failed for MV-Paint".into());
        }
        if let Ok(mut g) = self.progress.lock() {
            g.suppress_preview = true;
        }
        let guide_ts: Vec<OwnedTensor> = req
            .guide_rgb
            .iter()
            .map(|g| OwnedTensor::new_u8_image(req.res, req.res, 3, g))
            .collect::<Result<_, _>>()?;
        let ref_t = OwnedTensor::new_u8_image(rw, rh, 3, rrgb)?;

        let mut enc = String::with_capacity(2048);
        enc.push_str("# version: 0.0.0\nfn main(g0, g1, g2, g3, g4, g5, ref_img) {\n");
        enc.push_str(&format!(
            "    base_model = load_dit({}, family = \"anima\", flash_attn_mode = \"on\"{})\n\
             \x20   ref_only = apply_lora(base_model, load_lora({}), weight = 1.0, mode = {})\n\
             \x20   text = load_text_encoder({}, family = \"anima\"{})\n\
             \x20   {}\n\
             \x20   vrng = make_rng(\"cpu\", seed = 0)\n",
            dgl_quote(&model_path(&req.models.dit_path)?),
            dit_type,
            dgl_quote(&model_path(&req.ref_adapter_path)?),
            dgl_quote(ref_lora_mode),
            dgl_quote(&model_path(&req.models.text_path)?),
            te_backend,
            vae_line
        ));
        for v in 0..6 {
            enc.push_str(&format!(
                "    z{v} = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(g{v}, channels = 3), rng = vrng, posterior = \"mode\"))\n"
            ));
        }
        enc.push_str(&format!(
            "    z_ref = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(ref_img, channels = 3), rng = vrng, posterior = \"mode\"))\n\
             \x20   ref_cond = encode_prompt(text, \"\", width = {}, height = {})\n\
             \x20   _kv = sample(z_ref, tensor::vector([0.000001, 0.0]), predict = predictor(ref_only, ref_cond), method = \"euler\", rng = vrng)\n\
             \x20   return {{z0 = z0, z1 = z1, z2 = z2, z3 = z3, z4 = z4, z5 = z5}}\n}}\n",
            rw, rh
        ));
        let names = ["g0", "g1", "g2", "g3", "g4", "g5"];
        let mut enc_inputs: Vec<(&str, &OwnedTensor)> = names.iter().copied().zip(guide_ts.iter()).collect();
        enc_inputs.push(("ref_img", &ref_t));
        let enc_res = self.run_dgl(&enc, &enc_inputs)?;
        let mut guide_lat = Vec::with_capacity(6 * 16 * lh * lh);
        for v in 0..6 {
            let z = enc_res.extract_f32_vec(&format!("z{}", v))?;
            if z.len() != 16 * lh * lh {
                return Err(format!("guide latent {} has {} values, expected {}", v, z.len(), 16 * lh * lh));
            }
            guide_lat.extend_from_slice(&z);
        }
        drop(enc_res);
        if let Ok(mut g) = self.progress.lock() {
            g.suppress_preview = false;
        }

        // 2. Arm MV-Paint geometry + subpixel branch + fine head (preserving Pass-0 `k0, v0`).
        let cpath = CString::new(model_path(&req.adapter_path)?).map_err(|e| e.to_string())?;
        let ok = unsafe {
            polysprite_anima_set_mvpaint_v7b(
                cpath.as_ptr(),
                geom_res as c_int,
                geom_res as c_int,
                req.pos_half_6x3hw.as_ptr(),
                req.nrm_half_6x3hw.as_ptr(),
                req.msk_half_6x1hw.as_ptr(),
                req.geom_r8_6x47hw.as_ptr(),
                guide_lat.as_ptr(),
                lh as c_int,
                lh as c_int,
            )
        };
        if !ok {
            return Err(format!("polysprite_anima_set_mvpaint_v7b failed for {}", req.adapter_path));
        }

        // 3. Optional split-routed style LoRAs (`MLP/CA = 1.0 * s`, `self_attn = 0.35 * s`).
        let mut split_loras: Vec<(String, f32)> = Vec::new();
        for l in &req.loras {
            if !l.path.trim().is_empty() && l.strength.abs() > 1e-6 {
                let sp = ensure_split_style_lora(&l.path, 0.35)?;
                split_loras.push((sp, l.strength));
            }
        }

        // 4. 6-view Euler flow sampling + Qwen-VAE decode.
        let steps = req.steps.max(1);
        let sigmas = mv_sigmas(&req.scheduler, steps)?;
        let _bg_ring = MvBgRing::set(req.bg_ring);
        let use_cfg = req.cfg > 1.0 && (req.cfg_steps > 0);
        let pred_line = if !use_cfg {
            "pred = pos".to_string()
        } else if req.cfg_steps >= steps {
            format!("pred = cfg(positive = pos, negative = neg, scale = {:?})", req.cfg)
        } else {
            format!(
                "pred = cfg(positive = pos, negative = neg, scale = 1.0, schedule = [{}])",
                dgl_number_list(&vec![req.cfg; req.cfg_steps])
            )
        };

        let mut sc = String::with_capacity(4096);
        sc.push_str("# version: 0.0.0\nfn main() {\n");
        sc.push_str(&format!(
            "    base_model = load_dit({}, family = \"anima\", flash_attn_mode = \"on\"{})\n\
             \x20   text = load_text_encoder({}, family = \"anima\"{})\n\
             \x20   {}\n",
            dgl_quote(&model_path(&req.models.dit_path)?),
            dit_type,
            dgl_quote(&model_path(&req.models.text_path)?),
            te_backend,
            vae_line
        ));

        // Positive branch fuses `mv_v7b(1.0) + [split_style(s)] + ref_adapter(1.0)`.
        let mut pos_m = "pos_0".to_string();
        sc.push_str(&format!(
            "    {} = apply_lora(base_model, load_lora({}), weight = 1.0, mode = {})\n",
            pos_m,
            dgl_quote(&model_path(&req.adapter_path)?),
            dgl_quote(positive_mode)
        ));
        for (idx, (lp, lstr)) in split_loras.iter().enumerate() {
            let next_m = format!("pos_s{}", idx + 1);
            sc.push_str(&format!(
                "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                next_m,
                pos_m,
                dgl_quote(&model_path(lp)?),
                lstr,
                dgl_quote(positive_mode)
            ));
            pos_m = next_m;
        }
        sc.push_str(&format!(
            "    pos_model = apply_lora({}, load_lora({}), weight = 1.0, mode = {})\n",
            pos_m,
            dgl_quote(&model_path(&req.ref_adapter_path)?),
            dgl_quote(positive_mode)
        ));

        // Negative CFG branch uses `at_runtime` so we never allocate a second 4 GB merged DiT weight buffer.
        if use_cfg {
            let mut neg_m = "neg_0".to_string();
            sc.push_str(&format!(
                "    {} = apply_lora(base_model, load_lora({}), weight = 1.0, mode = \"at_runtime\")\n",
                neg_m,
                dgl_quote(&model_path(&req.adapter_path)?)
            ));
            for (idx, (lp, lstr)) in split_loras.iter().enumerate() {
                let next_m = format!("neg_s{}", idx + 1);
                sc.push_str(&format!(
                    "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = \"at_runtime\")\n",
                    next_m,
                    neg_m,
                    dgl_quote(&model_path(lp)?),
                    lstr
                ));
                neg_m = next_m;
            }
            sc.push_str(&format!("    neg_model = {}\n", neg_m));
        }

        sc.push_str("    vrng = make_rng(\"cpu\", seed = 0)\n");
        sc.push_str(&format!("    nrng = make_rng(\"cpu\", seed = {})\n", req.seed));
        sc.push_str(&format!(
            "    cond = encode_prompt(text, {}, width = {}, height = {})\n",
            dgl_quote(&req.prompt),
            req.res,
            req.res
        ));
        sc.push_str(&format!(
            "    z1_flag = tensor::zeros([{}, {}, 16, 1])\n\
             \x20   z6_zeros = tensor::zeros([{}, {}, 16, 1])\n\
             \x20   noise = tensor::randn_like(z6_zeros, rng = nrng)\n\
             \x20   pos = predictor(pos_model, cond, ref_latents = [z1_flag])\n",
            lh,
            lh,
            lh,
            6 * lh
        ));
        if use_cfg {
            sc.push_str(&format!(
                "    uncond = zero_out(encode_prompt(text, \"\", width = {}, height = {}), fields = [\"crossattn\"])\n\
                 \x20   neg = predictor(neg_model, uncond)\n",
                req.res, req.res
            ));
        }
        sc.push_str(&format!("    {}\n", pred_line));
        sc.push_str(&format!("    sigmas = tensor::vector(values = [{}])\n", dgl_number_list(&sigmas)));
        sc.push_str("    z6_out = sample(noise, sigmas, predict = pred, method = \"euler\", rng = vrng)\n");
        for v in 0..6 {
            sc.push_str(&format!(
                "    img{v} = vae_decode(vae, dit_to_vae_latents(vae, tensor::crop(z6_out, axes = [1], start = [{}], size = [{lh}])))\n",
                v * lh
            ));
        }
        sc.push_str("    return {v0 = img0, v1 = img1, v2 = img2, v3 = img3, v4 = img4, v5 = img5}\n}\n");

        let res = self.run_dgl(&sc, &[])?;
        let mut views = Vec::with_capacity(6);
        for v in 0..6 {
            let (w, h, c, rgb) = res.extract_u8_image(&format!("v{}", v))?;
            if (w, h, c) != (req.res, req.res, 3) {
                return Err(format!("MV-Paint view {} decoded as {}x{}x{}", v, w, h, c));
            }
            views.push(rgb);
        }
        Ok(views)
    }

    /// Probe a foreground mask `Vec<f32>` of size `w * h` (`0.0..1.0`) from a predicted clean
    /// latent `z0_hat` during PAPify sampling so background pixels (exterior AND enclosed holes)
    /// stay untouched neutral grey instead of getting projected into foreground palette colors.
    fn probe_papify_fg_mask(
        &self,
        req: &Gen2DReq,
        alpha_path: &str,
        common: &str,
        z0_hat: &[f32],
        img0: &[u8],
        lw: usize,
        lh: usize,
        w: usize,
        h: usize,
        probe_steps: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let prev_sup = self
            .progress
            .lock()
            .map(|g| g.suppress_preview)
            .unwrap_or(false);
        if let Ok(mut g) = self.progress.lock() {
            g.suppress_preview = true;
        }
        sync_anima_preview_gate(true);
        let z_alp_res = self.extract_alpha_from_latent(
            &req.models,
            alpha_path,
            z0_hat,
            lw,
            lh,
            w,
            h,
            probe_steps.max(1),
            0,
        );
        if let Ok(mut g) = self.progress.lock() {
            g.suppress_preview = prev_sup;
        }
        sync_anima_preview_gate(prev_sup);
        let z_alp_diff = z_alp_res?;

        // Path A: PixelAlphaTAE-2x (native 1x sprite alpha upsampled 4x nearest to match block_size=4)
        if let (Some(tae_path), Some(pa_tae)) = (
            req.pixel_tae_path.as_deref().filter(|s| !s.is_empty()),
            req.pixel_alpha_tae_path.as_deref().filter(|s| !s.is_empty()),
        ) {
            let z0_vae = unnorm_wan21_latent(z0_hat, lh, lw);
            let mut rgb_chw = decode_pixel_tae(tae_path, &z0_vae, lh, lw)?;
            for v in &mut rgb_chw {
                *v = v.clamp(0.0, 1.0);
            }
            let z_alp_vae = unnorm_wan21_latent(&z_alp_diff, lh, lw);
            let sw = lw * 2;
            let sh = lh * 2;
            let alpha_small = decode_pixel_alpha_tae(pa_tae, &z_alp_vae, &rgb_chw, lh, lw)?;
            if alpha_small.len() == sw * sh && w == sw * 4 && h == sh * 4 {
                let mut mask = vec![0.0f32; w * h];
                for sy in 0..sh {
                    for sx in 0..sw {
                        let a = alpha_small[sy * sw + sx];
                        for dy in 0..4 {
                            let row = (sy * 4 + dy) * w + sx * 4;
                            mask[row..row + 4].fill(a);
                        }
                    }
                }
                return Ok((mask, z_alp_diff));
            }
        }

        // Path B: AlphaTAE-8x-Guided (full w x h mask guided by img0)
        if let Some(alpha_tae) = req.alpha_tae_path.as_deref().filter(|s| !s.is_empty()) {
            if w == lw * 8 && h == lh * 8 && img0.len() == w * h * 3 {
                let z_alp_vae = unnorm_wan21_latent(&z_alp_diff, lh, lw);
                let n_pix = w * h;
                let mut rgb_chw = vec![0.0f32; 3 * n_pix];
                for p in 0..n_pix {
                    rgb_chw[p] = img0[p * 3] as f32 / 255.0;
                    rgb_chw[n_pix + p] = img0[p * 3 + 1] as f32 / 255.0;
                    rgb_chw[2 * n_pix + p] = img0[p * 3 + 2] as f32 / 255.0;
                }
                let (alpha_f32, _) = decode_alpha_tae(alpha_tae, &z_alp_vae, &rgb_chw, lh, lw)?;
                if alpha_f32.len() == n_pix {
                    return Ok((alpha_f32, z_alp_diff));
                }
            }
        }

        // Path C: Qwen VAE decode fallback
        let z_alp_t = OwnedTensor::new_f32_latent(lw, lh, 16, &z_alp_diff)?;
        let dec_sc = format!(
            "# version: 0.0.0\nfn main(z_alp) {{\n\
             {common}\
             \x20   img = vae_decode(vae, dit_to_vae_latents(vae, z_alp))\n\
             \x20   return {{img = img}}\n}}\n",
            common = common
        );
        let dec_res = self.run_dgl(&dec_sc, &[("z_alp", &z_alp_t)])?;
        let (aw, ah, ac, abytes) = dec_res.extract_u8_image("img")?;
        if aw != w || ah != h || ac < 3 {
            return Err(format!("PAP alpha probe decode mismatch {}x{}x{}", aw, ah, ac));
        }
        let mut mask = vec![0.0f32; w * h];
        for p in 0..(w * h) {
            let r = abytes[p * ac] as f32;
            let g = abytes[p * ac + 1] as f32;
            let b = abytes[p * ac + 2] as f32;
            mask[p] = (r + g + b) / (3.0 * 255.0);
        }
        Ok((mask, z_alp_diff))
    }

    /// 2D / Pixel / T-Pose / Ref-conditioned Anima generation with PAPify periodic x0_hat palette
    /// projection (always reusing initial noise `eps0`). Returns `(width, height, channels, bytes)`
    /// matching `generate_2d`.
    pub fn generate_2d_papify(
        &self,
        req: &Gen2DReq,
        pap: &PapifyOpts,
    ) -> Result<(usize, usize, usize, Vec<u8>), String> {
        let _guard = AnimaModeGuard;
        set_preview_tae(
            req.models
                .preview_tae_path
                .as_deref()
                .or(req.pixel_tae_path.as_deref()),
        )?;

        let w = (req.width / 16).max(4) * 16;
        let h = (req.height / 16).max(4) * 16;
        let lw = w / 8;
        let lh = h / 8;
        let lora_mode = req
            .models
            .lora_merge
            .positive_lora_mode(&req.models.dit_path, req.models.low_vram);
        let common = Self::load_common_snippet(&req.models)?;
        let directions = self.encode_directions(req, &common, w, h)?;

        let use_cfg = req.cfg > 1.01;
        let effective_prompt = if !use_cfg && !req.negative.trim().is_empty() {
            fold_negative_into_prompt(&req.prompt, &req.negative)
        } else {
            req.prompt.clone()
        };
        let fork_k = req.fork_steps;
        let use_fork = req.init_rgb.is_none()
            && fork_k > 0
            && fork_k < req.steps
            && req
                .base_prompt
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);

        let use_ref = req.ref_adapter_path.is_some()
            && (!req.ref_slots.is_empty() || req.ref_rgb.is_some());
        // Optional Pass 0 for Reference KV adapters (`ref_v2` or multi-stream `anima_ref_kv/1`).
        // Must execute BEFORE arming VACE so ref KV capture never sees VACE hints.
        let arm_ref = || -> Result<Vec<LoraSpec>, String> {
            self.arm_ref_kv(req, w, h, lw, lh, lora_mode, &common, &effective_prompt)
        };
        let ref_tgt_loras = arm_ref()?;

        let mut lora_block = String::new();
        let mut cur_model = "base_model".to_string();
        let mut m_idx = 0usize;
        for l in &ref_tgt_loras {
            if l.path.is_empty() || l.strength == 0.0 {
                continue;
            }
            m_idx += 1;
            let next_m = format!("m_{}", m_idx);
            lora_block.push_str(&format!(
                "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                next_m,
                cur_model,
                dgl_quote(&l.path),
                l.strength,
                dgl_quote(lora_mode)
            ));
            cur_model = next_m;
        }
        for l in &req.loras {
            if l.path.is_empty() || l.strength == 0.0 {
                continue;
            }
            m_idx += 1;
            let next_m = format!("m_{}", m_idx);
            lora_block.push_str(&format!(
                "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                next_m,
                cur_model,
                dgl_quote(&model_path(&l.path)?),
                l.strength,
                dgl_quote(lora_mode)
            ));
            cur_model = next_m;
        }

        // Optional Anima VACE Depth ControlNet: encode control image via resident Qwen VAE -> arm VACE
        let mut vace_armed: Option<(CString, Vec<f32>)> = None;
        if let (Some(ref vace_path), Some((cw, ch, ref crgb))) =
            (&req.vace_controlnet_path, &req.vace_control_rgb)
        {
            if !vace_path.trim().is_empty() && req.vace_strength.abs() > 1e-6 {
                let ctrl_t = OwnedTensor::new_u8_image(*cw, *ch, 3, crgb)?;
                let enc_script = format!(
                    "# version: 0.0.0\n\
                     fn main(ctrl_img) {{\n\
                     \x20   vae = load_vae({}, family = \"anima\", conv_direct_mode = \"on\", tensor_type_rules = \"^vae\\\\.=f16\")\n\
                     \x20   rng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   ctrl_f32 = image::to_f32(ctrl_img, channels = 3)\n\
                     \x20   z_ctrl = vae_to_dit_latents(vae, vae_encode(vae, ctrl_f32, rng = rng, posterior = \"mode\"))\n\
                     \x20   return {{z_ctrl = z_ctrl}}\n\
                     }}\n",
                    dgl_quote(&model_path(&req.models.vae_path)?),
                );
                let enc_res = self.run_dgl(&enc_script, &[("ctrl_img", &ctrl_t)])?;
                let z_ctrl = enc_res.extract_f32_vec("z_ctrl")?;
                if z_ctrl.len() != 16 * lh * lw {
                    return Err(format!(
                        "VACE control latent size mismatch: got {}, expected {} ({}x{})",
                        z_ctrl.len(),
                        16 * lh * lw,
                        lw,
                        lh
                    ));
                }
                let c_vace = CString::new(model_path(vace_path)?)
                    .map_err(|_| "NUL in vace_controlnet_path".to_string())?;
                let ok = unsafe {
                    polysprite_anima_set_vace(
                        c_vace.as_ptr(),
                        lh as c_int,
                        lw as c_int,
                        z_ctrl.as_ptr(),
                        req.vace_strength,
                        req.vace_start_percent,
                        req.vace_end_percent,
                    )
                };
                if !ok {
                    return Err(format!("polysprite_anima_set_vace failed for {}", vace_path));
                }
                vace_armed = Some((c_vace, z_ctrl));
            }
        }
        if let Some(ref window) = req.directions {
            arm_directions(window, &directions)?;
        }

        let steps = req.steps.max(1);
        let sigmas: Vec<f32> = if req.init_rgb.is_some() && req.denoise < 0.999 {
            let denoise = req.denoise.clamp(0.01, 1.0);
            let total = denoise_total_steps(steps, denoise);
            let full = flow_shift_sigmas(total, req.flow_shift);
            full[total - steps..].to_vec()
        } else {
            flow_shift_sigmas(steps, req.flow_shift)
        };

        // 1. Initialize z_t, optional z_init, and reusable initial noise eps0
        let (mut z_t, z_init_opt, eps0) = if let Some((iw, ih, ref irgb)) = req.init_rgb {
            let init_t = OwnedTensor::new_u8_image(iw, ih, 3, irgb)?;
            let sc = format!(
                "# version: 0.0.0\nfn main(init_img) {{\n\
                 {common}\
                 \x20   vrng = make_rng(\"cpu\", seed = 0)\n\
                 \x20   nrng = make_rng(\"cpu\", seed = {seed})\n\
                 \x20   z_init = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(init_img, channels = 3), rng = vrng, posterior = \"mode\"))\n\
                 \x20   eps0 = tensor::randn_like(z_init, rng = nrng)\n\
                 \x20   return {{z_init = z_init, eps0 = eps0}}\n}}\n",
                common = common,
                seed = req.seed
            );
            let res = self.run_dgl(&sc, &[("init_img", &init_t)])?;
            let z_init = res.extract_f32_vec("z_init")?;
            let eps0 = res.extract_f32_vec("eps0")?;
            let s0 = sigmas[0];
            let z_t: Vec<f32> = z_init
                .iter()
                .zip(eps0.iter())
                .map(|(&z, &e)| (1.0 - s0) * z + s0 * e)
                .collect();
            (z_t, Some(z_init), eps0)
        } else {
            let sc = format!(
                "# version: 0.0.0\nfn main() {{\n\
                 \x20   nrng = make_rng(\"cpu\", seed = {seed})\n\
                 \x20   z0 = tensor::zeros([{lw}, {lh}, 16, 1])\n\
                 \x20   eps0 = tensor::randn_like(z0, rng = nrng)\n\
                 \x20   return {{eps0 = eps0}}\n}}\n",
                seed = req.seed,
                lw = lw,
                lh = lh
            );
            let res = self.run_dgl(&sc, &[])?;
            let eps0 = res.extract_f32_vec("eps0")?;
            let s0 = sigmas[0];
            let z_t: Vec<f32> = eps0.iter().map(|&e| s0 * e).collect();
            (z_t, None, eps0)
        };

        // Optional latent noise_mask (requires z_init, shape [lw, lh, 1, 1] matching [lw, lh, 16, 1])
        let mask_tensors = if let (Some(ref z_init), Some((mw, mh, ref mask))) =
            (&z_init_opt, &req.noise_mask)
        {
            if *mw != lw || *mh != lh || mask.len() != lw * lh {
                return Err(format!(
                    "noise_mask shape mismatch: got {}x{} ({}), expected {}x{}",
                    mw,
                    mh,
                    mask.len(),
                    lw,
                    lh
                ));
            }
            let z_init_t = OwnedTensor::new_f32_latent(lw, lh, 16, z_init)?;
            let noise_mask_t = OwnedTensor::new_f32_mask(*mw, *mh, mask)?;
            Some((z_init_t, noise_mask_t, mask.as_slice()))
        } else {
            None
        };

        // 2. Step-by-step Euler flow sampling with periodic PAPify x0_hat projections
        let make_pred_snippet = |prompt_text: &str| -> String {
            if use_cfg {
                format!(
                    "    cond = encode_prompt(text, {p}, width = {w}, height = {h})\n\
                     \x20   uncond = encode_prompt(text, {n}, width = {w}, height = {h})\n\
                     \x20   pred = cfg(predictor({m}, cond), predictor({m}, uncond), scale = {cfg:.4})\n",
                    p = dgl_quote(prompt_text),
                    n = dgl_quote(&req.negative),
                    w = w,
                    h = h,
                    m = cur_model,
                    cfg = req.cfg
                )
            } else {
                format!(
                    "    cond = encode_prompt(text, {p}, width = {w}, height = {h})\n\
                     \x20   pred = predictor({m}, cond)\n",
                    p = dgl_quote(prompt_text),
                    w = w,
                    h = h,
                    m = cur_model
                )
            }
        };
        let pred_snippet = make_pred_snippet(&effective_prompt);
        let pred_base_snippet = if use_fork {
            let base_raw = req.base_prompt.as_deref().unwrap_or("");
            let effective_base = if !use_cfg && !req.negative.trim().is_empty() {
                fold_negative_into_prompt(base_raw, &req.negative)
            } else {
                base_raw.to_string()
            };
            Some(make_pred_snippet(&effective_base))
        } else {
            None
        };

        let alpha_path_for_probe = req
            .alpha_adapter_path
            .as_deref()
            .filter(|s| !s.is_empty());
        let mut pap_fg_mask: Option<Vec<f32>> = None;
        let mut last_probe_z_alp: Option<Vec<f32>> = None;

        for i in 0..steps {
            let s_i = sigmas[i];
            let s_next = sigmas[i + 1];
            let step_pred = if use_fork && i < fork_k {
                pred_base_snippet.as_deref().unwrap_or(&pred_snippet)
            } else {
                &pred_snippet
            };
            let do_pap =
                s_next > 1e-6 && pap.project_steps.contains(&i) && !pap.palette_rgb.is_empty();
            let z_in = OwnedTensor::new_f32_latent(lw, lh, 16, &z_t)?;
            if !do_pap {
                let (params, mask_opt) = if mask_tensors.is_some() {
                    ("z_in, z_init, noise_mask", ", base = z_init, denoise_mask = noise_mask")
                } else {
                    ("z_in", "")
                };
                let sc = format!(
                    "# version: 0.0.0\nfn main({params}) {{\n\
                     {common}{lora}{pred}\
                     \x20   vrng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   z_next = sample(z_in, tensor::vector(values = [{s_i:?}, {s_next:?}]), predict = pred, method = \"euler\", rng = vrng{mask_opt})\n\
                     \x20   return {{z_next = z_next}}\n}}\n",
                    params = params,
                    common = common,
                    lora = lora_block,
                    pred = step_pred,
                    s_i = s_i,
                    s_next = s_next,
                    mask_opt = mask_opt
                );
                let res = if let Some((ref z_init_t, ref noise_mask_t, _)) = mask_tensors {
                    self.run_dgl(
                        &sc,
                        &[("z_in", &z_in), ("z_init", z_init_t), ("noise_mask", noise_mask_t)],
                    )?
                } else {
                    self.run_dgl(&sc, &[("z_in", &z_in)])?
                };
                z_t = res.extract_f32_vec("z_next")?;
            } else {
                // Predict clean x0_hat directly via 1 Euler step [s_i -> 0.0] and decode
                let (params, mask_opt) = if mask_tensors.is_some() {
                    ("z_in, z_init, noise_mask", ", base = z_init, denoise_mask = noise_mask")
                } else {
                    ("z_in", "")
                };
                let sc = format!(
                    "# version: 0.0.0\nfn main({params}) {{\n\
                     {common}{lora}{pred}\
                     \x20   vrng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   z0_hat = sample(z_in, tensor::vector(values = [{s_i:?}, 0.0]), predict = pred, method = \"euler\", rng = vrng{mask_opt})\n\
                     \x20   img0 = vae_decode(vae, dit_to_vae_latents(vae, z0_hat))\n\
                     \x20   return {{z0_hat = z0_hat, img0 = img0}}\n}}\n",
                    params = params,
                    common = common,
                    lora = lora_block,
                    pred = step_pred,
                    s_i = s_i,
                    mask_opt = mask_opt
                );
                let res = if let Some((ref z_init_t, ref noise_mask_t, _)) = mask_tensors {
                    self.run_dgl(
                        &sc,
                        &[("z_in", &z_in), ("z_init", z_init_t), ("noise_mask", noise_mask_t)],
                    )?
                } else {
                    self.run_dgl(&sc, &[("z_in", &z_in)])?
                };
                let z0_hat = res.extract_f32_vec("z0_hat")?;
                let (dw, dh, dc, img0) = res.extract_u8_image("img0")?;
                if (dw, dh, dc) != (w, h, 3) {
                    return Err(format!("2D PAP decode size mismatch {}x{}x{}", dw, dh, dc));
                }
                if let Some(alpha_path) = alpha_path_for_probe {
                    if pap.alpha_probe_steps > 0
                        && (pap_fg_mask.is_none() || pap.alpha_probe_refresh)
                    {
                        if use_ref || vace_armed.is_some() {
                            unsafe { polysprite_anima_clear(); }
                        }
                        let (mask, z_alp) = self.probe_papify_fg_mask(
                            req,
                            alpha_path,
                            &common,
                            &z0_hat,
                            &img0,
                            lw,
                            lh,
                            w,
                            h,
                            pap.alpha_probe_steps,
                        )?;
                        if use_ref {
                            let _ = arm_ref()?;
                        }
                        if let Some((ref c_vace, ref z_ctrl)) = vace_armed {
                            let ok = unsafe {
                                polysprite_anima_set_vace(
                                    c_vace.as_ptr(),
                                    lh as c_int,
                                    lw as c_int,
                                    z_ctrl.as_ptr(),
                                    req.vace_strength,
                                    req.vace_start_percent,
                                    req.vace_end_percent,
                                )
                            };
                            if !ok {
                                return Err("polysprite_anima_set_vace re-arm failed".into());
                            }
                        }
                        // The alpha probe cleared the Anima state.
                        if let Some(ref window) = req.directions {
                            arm_directions(window, &directions)?;
                        }
                        pap_fg_mask = Some(mask);
                        last_probe_z_alp = Some(z_alp);
                    }
                }
                let proj_rgb = pap_project_rgb(h, w, &img0, pap_fg_mask.as_deref(), pap)?;

                if preview_client_active() {
                    let allow = self.progress.lock().map(|g| !g.suppress_preview).unwrap_or(false);
                    if allow {
                        if let Some(im) = RgbImage::from_raw(w as u32, h as u32, proj_rgb.clone()) {
                            let mut png_buf = Vec::new();
                            if DynamicImage::ImageRgb8(im)
                                .write_to(&mut Cursor::new(&mut png_buf), ImageFormat::Png)
                                .is_ok()
                            {
                                if let Ok(mut g) = self.progress.lock() {
                                    if !g.suppress_preview {
                                        g.set_preview_png(i + 1, &png_buf);
                                    }
                                }
                            }
                        }
                    }
                }

                // Re-encode projected RGB back to DiT latent
                let proj_t = OwnedTensor::new_u8_image(w, h, 3, &proj_rgb)?;
                let enc_sc = format!(
                    "# version: 0.0.0\nfn main(pimg) {{\n\
                     {common}\
                     \x20   vrng = make_rng(\"cpu\", seed = 0)\n\
                     \x20   z0_pap = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(pimg, channels = 3), rng = vrng, posterior = \"mode\"))\n\
                     \x20   return {{z0_pap = z0_pap}}\n}}\n",
                    common = common
                );
                let enc_res = self.run_dgl(&enc_sc, &[("pimg", &proj_t)])?;
                let z0_pap = enc_res.extract_f32_vec("z0_pap")?;

                // Blended PAP update to sigma_{i+1}, always reusing initial noise eps0
                let g = pap.blend_gamma.clamp(0.0, 1.0);
                for k in 0..z_t.len() {
                    let z0_upd = (1.0 - g) * z0_hat[k] + g * z0_pap[k];
                    z_t[k] = (1.0 - s_next) * z0_upd + s_next * eps0[k];
                }
                // Preserve unmasked regions against (1 - s_next) * z_init + s_next * eps0
                // Latent layout: ggml [lw, lh, 16, 1] -> 16 planes of (lw * lh); mask: [lw, lh, 1, 1]
                if let (Some(ref z_init), Some((_, _, mask))) = (&z_init_opt, &mask_tensors) {
                    let hw = lw * lh;
                    for c in 0..16 {
                        let off = c * hw;
                        for p in 0..hw {
                            let m = mask[p].clamp(0.0, 1.0);
                            let k = off + p;
                            let z_keep = (1.0 - s_next) * z_init[k] + s_next * eps0[k];
                            z_t[k] = m * z_t[k] + (1.0 - m) * z_keep;
                        }
                    }
                }
            }

            if let Ok(mut g) = self.progress.lock() {
                let total = if g.total_override > 0 { g.total_override } else { steps };
                g.set_step((i + 1).min(total), total, "");
            }
        }

        // Release RefAdapter / VACE state before any follow-up alpha extraction pass
        drop(_guard);

        let alpha_path_opt = req
            .alpha_adapter_path
            .as_deref()
            .filter(|s| !s.is_empty());

        // 3a. PixelTAE-2x native 1x sprite path (+ optional PixelAlphaTAE-2x)
        let use_tae = req
            .pixel_tae_path
            .as_deref()
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        if use_tae {
            let tae_path = req.pixel_tae_path.as_ref().unwrap();
            let z_vae = unnorm_wan21_latent(&z_t, lh, lw);
            let rgb_chw = decode_pixel_tae(tae_path, &z_vae, lh, lw)?;
            let out_w = lw * 2;
            let out_h = lh * 2;
            let hw = out_w * out_h;
            let mut rgb_u8 = Vec::with_capacity(hw * 3);
            for p in 0..hw {
                rgb_u8.push((rgb_chw[p].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb_u8.push((rgb_chw[hw + p].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb_u8.push((rgb_chw[2 * hw + p].clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            let tae_pap = PapifyOpts {
                palette_rgb: pap.palette_rgb.clone(),
                block_size: 1,
                project_steps: Vec::new(),
                blend_gamma: 1.0,
                use_potts: pap.use_potts,
                alpha_probe_steps: 0,
                alpha_probe_refresh: false,
                alpha_probe_reuse_final: false,
            };

            if let Some(alpha_path) = alpha_path_opt {
                let z_alp_diff = if pap.alpha_probe_reuse_final {
                    if let Some(z) = last_probe_z_alp.take() {
                        z
                    } else {
                        if let Ok(mut g) = self.progress.lock() {
                            g.set_subpass("Cutting out alpha", steps, true);
                        }
                        self.extract_alpha_from_latent(
                            &req.models,
                            alpha_path,
                            &z_t,
                            lw,
                            lh,
                            w,
                            h,
                            req.alpha_steps.max(1),
                            0,
                        )?
                    }
                } else {
                    if let Ok(mut g) = self.progress.lock() {
                        g.set_subpass("Cutting out alpha", steps, true);
                    }
                    self.extract_alpha_from_latent(
                        &req.models,
                        alpha_path,
                        &z_t,
                        lw,
                        lh,
                        w,
                        h,
                        req.alpha_steps.max(1),
                        0,
                    )?
                };
                let z_alp_vae = unnorm_wan21_latent(&z_alp_diff, lh, lw);
                let pa_tae = req
                    .pixel_alpha_tae_path
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "Pixel Alpha decoder (`pixel_alpha_tae.safetensors`) is required for 1x RGBA pixel-art cutouts".to_string()
                    })?;
                let mut rgb_q_chw = vec![0.0f32; 3 * hw];
                for p in 0..hw {
                    rgb_q_chw[p] = rgb_u8[p * 3] as f32 / 255.0;
                    rgb_q_chw[hw + p] = rgb_u8[p * 3 + 1] as f32 / 255.0;
                    rgb_q_chw[2 * hw + p] = rgb_u8[p * 3 + 2] as f32 / 255.0;
                }
                let alpha = decode_pixel_alpha_tae(pa_tae, &z_alp_vae, &rgb_q_chw, lh, lw)?;
                let mut rgba = Vec::with_capacity(hw * 4);
                for p in 0..hw {
                    rgba.extend_from_slice(&rgb_u8[p * 3..p * 3 + 3]);
                    rgba.push(if alpha[p] >= 0.5 { 255 } else { 0 });
                }
                polysprite_kernels::sprite_cleanup::clean_sprite_rgba(
                    &mut rgba,
                    out_w,
                    out_h,
                    Some(&alpha),
                    true,
                    polysprite_kernels::sprite_cleanup::DEFAULT_HOLE_AREA,
                );
                if !pap.palette_rgb.is_empty() {
                    let mut rgb_only = vec![0u8; hw * 3];
                    let mut fg_msk = vec![0.0f32; hw];
                    for p in 0..hw {
                        rgb_only[p * 3] = rgba[p * 4];
                        rgb_only[p * 3 + 1] = rgba[p * 4 + 1];
                        rgb_only[p * 3 + 2] = rgba[p * 4 + 2];
                        fg_msk[p] = if rgba[p * 4 + 3] >= 128 { 1.0 } else { 0.0 };
                    }
                    let mapped = pap_project_rgb(out_h, out_w, &rgb_only, Some(&fg_msk), &tae_pap)?;
                    for p in 0..hw {
                        rgba[p * 4] = mapped[p * 3];
                        rgba[p * 4 + 1] = mapped[p * 3 + 1];
                        rgba[p * 4 + 2] = mapped[p * 3 + 2];
                    }
                }
                return Ok((out_w, out_h, 4, rgba));
            }

            let out_rgb = if !pap.palette_rgb.is_empty() {
                pap_project_rgb(out_h, out_w, &rgb_u8, None, &tae_pap)?
            } else {
                rgb_u8
            };
            return Ok((out_w, out_h, 3, out_rgb));
        }

        // 3b. Standard Qwen-VAE decode (+ optional AlphaTAE-8x-Guided or fallback extract_alpha)
        let z_fin = OwnedTensor::new_f32_latent(lw, lh, 16, &z_t)?;
        let dec_sc = format!(
            "# version: 0.0.0\nfn main(z_fin) {{\n\
             {common}\
             \x20   img = vae_decode(vae, dit_to_vae_latents(vae, z_fin))\n\
             \x20   return {{img = img}}\n}}\n",
            common = common
        );
        let dec_res = self.run_dgl(&dec_sc, &[("z_fin", &z_fin)])?;
        let (out_w, out_h, out_c, raw_rgb) = dec_res.extract_u8_image("img")?;

        if let Some(alpha_path) = alpha_path_opt {
            if let Ok(mut g) = self.progress.lock() {
                g.set_subpass("Cutting out alpha", steps, true);
            }
            if let Some(alpha_tae) = req.alpha_tae_path.as_deref().filter(|s| !s.is_empty()) {
                if out_w == lw * 8 && out_h == lh * 8 && raw_rgb.len() >= out_w * out_h * 3 {
                    let z_alp_diff = if pap.alpha_probe_reuse_final {
                        if let Some(z) = last_probe_z_alp.take() {
                            z
                        } else {
                            self.extract_alpha_from_latent(
                                &req.models,
                                alpha_path,
                                &z_t,
                                lw,
                                lh,
                                w,
                                h,
                                req.alpha_steps.max(1),
                                0,
                            )?
                        }
                    } else {
                        self.extract_alpha_from_latent(
                            &req.models,
                            alpha_path,
                            &z_t,
                            lw,
                            lh,
                            w,
                            h,
                            req.alpha_steps.max(1),
                            0,
                        )?
                    };
                    let z_alp_vae = unnorm_wan21_latent(&z_alp_diff, lh, lw);
                    let n_pix = out_w * out_h;
                    let mut rgb_chw = vec![0.0f32; 3 * n_pix];
                    for p in 0..n_pix {
                        rgb_chw[p] = raw_rgb[p * 3] as f32 / 255.0;
                        rgb_chw[n_pix + p] = raw_rgb[p * 3 + 1] as f32 / 255.0;
                        rgb_chw[2 * n_pix + p] = raw_rgb[p * 3 + 2] as f32 / 255.0;
                    }
                    let (alpha_f32, rgb_clean_chw) =
                        decode_alpha_tae(alpha_tae, &z_alp_vae, &rgb_chw, lh, lw)?;
                    let mut clean_rgb_u8 = vec![0u8; n_pix * 3];
                    let mut alpha_u8 = vec![0u8; n_pix];
                    let mut fg_msk = vec![0.0f32; n_pix];
                    for p in 0..n_pix {
                        clean_rgb_u8[p * 3] =
                            (rgb_clean_chw[p].clamp(0.0, 1.0) * 255.0).round() as u8;
                        clean_rgb_u8[p * 3 + 1] =
                            (rgb_clean_chw[n_pix + p].clamp(0.0, 1.0) * 255.0).round() as u8;
                        clean_rgb_u8[p * 3 + 2] =
                            (rgb_clean_chw[2 * n_pix + p].clamp(0.0, 1.0) * 255.0).round() as u8;
                        let a = (alpha_f32[p].clamp(0.0, 1.0) * 255.0).round() as u8;
                        alpha_u8[p] = a;
                        fg_msk[p] = if a >= 128 { 1.0 } else { 0.0 };
                    }
                    let snap_rgb = if !pap.palette_rgb.is_empty() {
                        pap_project_rgb(out_h, out_w, &clean_rgb_u8, Some(&fg_msk), pap)?
                    } else {
                        clean_rgb_u8
                    };
                    let mut rgba = Vec::with_capacity(n_pix * 4);
                    for p in 0..n_pix {
                        rgba.extend_from_slice(&[
                            snap_rgb[p * 3],
                            snap_rgb[p * 3 + 1],
                            snap_rgb[p * 3 + 2],
                            alpha_u8[p],
                        ]);
                    }
                    return Ok((out_w, out_h, 4, rgba));
                }
            }

            // Fallback standalone Clean-T=0 alpha extraction
            let alpha_u8 = self.extract_alpha(&AlphaReq {
                models: ModelPaths {
                    dit_path: req.models.dit_path.clone(),
                    text_path: req.models.text_path.clone(),
                    vae_path: req.models.vae_path.clone(),
                    te_on_cpu: req.models.te_on_cpu,
                    low_vram: req.models.low_vram,
                    lora_merge: req.models.lora_merge,
                    preview_tae_path: req.models.preview_tae_path.clone(),
                },
                adapter_path: alpha_path.to_string(),
                width: out_w,
                height: out_h,
                rgb: raw_rgb.clone(),
                steps: req.alpha_steps.max(1),
                seed: 0,
            })?;
            let n_pix = out_w * out_h;
            let mut fg_msk = vec![0.0f32; n_pix];
            for p in 0..n_pix {
                fg_msk[p] = if alpha_u8[p] >= 128 { 1.0 } else { 0.0 };
            }
            let snap_rgb = if !pap.palette_rgb.is_empty() {
                pap_project_rgb(out_h, out_w, &raw_rgb, Some(&fg_msk), pap)?
            } else {
                raw_rgb
            };
            let mut rgba = Vec::with_capacity(n_pix * 4);
            for p in 0..n_pix {
                rgba.extend_from_slice(&[
                    snap_rgb[p * 3],
                    snap_rgb[p * 3 + 1],
                    snap_rgb[p * 3 + 2],
                    alpha_u8[p],
                ]);
            }
            return Ok((out_w, out_h, 4, rgba));
        }

        let out_rgb = if !pap.palette_rgb.is_empty() && out_c == 3 {
            pap_project_rgb(out_h, out_w, &raw_rgb, None, pap)?
        } else {
            raw_rgb
        };
        Ok((out_w, out_h, out_c, out_rgb))
    }

    /// 1-stage Late PAPify for 6-view Anima MV-Paint (always reusing initial noise `eps0` and
    /// masking projections with `msk_res_6x1hw`). Returns the 6 foreground-snapped views at
    /// `req.res x req.res`.
    pub fn mvpaint_papify(
        &self,
        req: &MvPaintReq,
        msk_res_6x1hw: &[f32],
        pap: &PapifyOpts,
    ) -> Result<Vec<Vec<u8>>, String> {
        let _guard = AnimaModeGuard;
        set_preview_tae(req.models.preview_tae_path.as_deref())?;
        let geom_res = req.res / 2;
        let hw = geom_res * geom_res;
        let lh = req.res / 8;
        let vhw = req.res * req.res;
        let (rw, rh, ref rrgb) = req.ref_white;
        if req.res % 16 != 0
            || rw == 0
            || rh == 0
            || rw % 16 != 0
            || rh % 16 != 0
            || rrgb.len() != rw * rh * 3
            || req.pos_half_6x3hw.len() != 6 * 3 * hw
            || req.nrm_half_6x3hw.len() != 6 * 3 * hw
            || req.msk_half_6x1hw.len() != 6 * hw
            || req.geom_r8_6x47hw.len() != 6 * 47 * lh * lh
            || req.guide_rgb.len() != 6
            || req.guide_rgb.iter().any(|g| g.len() != vhw * 3)
            || msk_res_6x1hw.len() != 6 * vhw
        {
            return Err("MV-Paint input dimensions do not match the paint resolution".into());
        }

        let dit_type = req.models.lora_merge.dit_wtype_arg();
        let ref_lora_mode =
            LoraMergeMode::default_lora_mode(&req.models.dit_path, req.models.low_vram);
        let positive_mode = req
            .models
            .lora_merge
            .positive_lora_mode(&req.models.dit_path, req.models.low_vram);
        let te_backend = if req.models.te_on_cpu { r#", backend = "cpu""# } else { "" };
        let vae_line = format!(
            "vae = load_vae({}, family = \"anima\", conv_direct_mode = \"on\", tensor_type_rules = \"^vae\\\\.=f16\")",
            dgl_quote(&model_path(&req.models.vae_path)?)
        );

        // 1. Pass 0: encode 6 guides + capture RefAdapter v2 K/V at (t=6, h_off=lh/2)
        let ok_ref = unsafe { polysprite_anima_set_ref_t(1.0, true, (lh / 2) as c_int, 6) };
        if !ok_ref {
            return Err("polysprite_anima_set_ref_t failed for MV-Paint".into());
        }
        if let Ok(mut g) = self.progress.lock() {
            g.suppress_preview = true;
        }
        let guide_ts: Vec<OwnedTensor> = req
            .guide_rgb
            .iter()
            .map(|g| OwnedTensor::new_u8_image(req.res, req.res, 3, g))
            .collect::<Result<_, _>>()?;
        let ref_t = OwnedTensor::new_u8_image(rw, rh, 3, rrgb)?;

        let mut enc = String::with_capacity(2048);
        enc.push_str("# version: 0.0.0\nfn main(g0, g1, g2, g3, g4, g5, ref_img) {\n");
        enc.push_str(&format!(
            "    base_model = load_dit({}, family = \"anima\", flash_attn_mode = \"on\"{})\n\
             \x20   ref_only = apply_lora(base_model, load_lora({}), weight = 1.0, mode = {})\n\
             \x20   text = load_text_encoder({}, family = \"anima\"{})\n\
             \x20   {}\n\
             \x20   vrng = make_rng(\"cpu\", seed = 0)\n",
            dgl_quote(&model_path(&req.models.dit_path)?),
            dit_type,
            dgl_quote(&model_path(&req.ref_adapter_path)?),
            dgl_quote(ref_lora_mode),
            dgl_quote(&model_path(&req.models.text_path)?),
            te_backend,
            vae_line
        ));
        for v in 0..6 {
            enc.push_str(&format!(
                "    z{v} = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(g{v}, channels = 3), rng = vrng, posterior = \"mode\"))\n"
            ));
        }
        enc.push_str(&format!(
            "    z_ref = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(ref_img, channels = 3), rng = vrng, posterior = \"mode\"))\n\
             \x20   ref_cond = encode_prompt(text, \"\", width = {}, height = {})\n\
             \x20   _kv = sample(z_ref, tensor::vector([0.000001, 0.0]), predict = predictor(ref_only, ref_cond), method = \"euler\", rng = vrng)\n\
             \x20   return {{z0 = z0, z1 = z1, z2 = z2, z3 = z3, z4 = z4, z5 = z5}}\n}}\n",
            rw, rh
        ));
        let names = ["g0", "g1", "g2", "g3", "g4", "g5"];
        let mut enc_inputs: Vec<(&str, &OwnedTensor)> =
            names.iter().copied().zip(guide_ts.iter()).collect();
        enc_inputs.push(("ref_img", &ref_t));
        let enc_res = self.run_dgl(&enc, &enc_inputs)?;
        let mut guide_lat = Vec::with_capacity(6 * 16 * lh * lh);
        for v in 0..6 {
            let z = enc_res.extract_f32_vec(&format!("z{}", v))?;
            if z.len() != 16 * lh * lh {
                return Err(format!(
                    "guide latent {} has {} values, expected {}",
                    v,
                    z.len(),
                    16 * lh * lh
                ));
            }
            guide_lat.extend_from_slice(&z);
        }
        drop(enc_res);
        if let Ok(mut g) = self.progress.lock() {
            g.suppress_preview = false;
        }

        // 2. Arm MV-Paint geometry + subpixel branch + fine head (preserving Pass-0 k0, v0)
        let cpath = CString::new(model_path(&req.adapter_path)?).map_err(|e| e.to_string())?;
        let ok = unsafe {
            polysprite_anima_set_mvpaint_v7b(
                cpath.as_ptr(),
                geom_res as c_int,
                geom_res as c_int,
                req.pos_half_6x3hw.as_ptr(),
                req.nrm_half_6x3hw.as_ptr(),
                req.msk_half_6x1hw.as_ptr(),
                req.geom_r8_6x47hw.as_ptr(),
                guide_lat.as_ptr(),
                lh as c_int,
                lh as c_int,
            )
        };
        if !ok {
            return Err(format!("polysprite_anima_set_mvpaint_v7b failed for {}", req.adapter_path));
        }

        // 3. Optional split-routed style LoRAs
        let mut split_loras: Vec<(String, f32)> = Vec::new();
        for l in &req.loras {
            if !l.path.trim().is_empty() && l.strength.abs() > 1e-6 {
                split_loras.push((ensure_split_style_lora(&l.path, 0.35)?, l.strength));
            }
        }

        let mut model_setup = String::with_capacity(2048);
        model_setup.push_str(&format!(
            "    base_model = load_dit({}, family = \"anima\", flash_attn_mode = \"on\"{})\n\
             \x20   text = load_text_encoder({}, family = \"anima\"{})\n\
             \x20   {}\n",
            dgl_quote(&model_path(&req.models.dit_path)?),
            dit_type,
            dgl_quote(&model_path(&req.models.text_path)?),
            te_backend,
            vae_line
        ));
        let mut pos_m = "pos_0".to_string();
        model_setup.push_str(&format!(
            "    {} = apply_lora(base_model, load_lora({}), weight = 1.0, mode = {})\n",
            pos_m,
            dgl_quote(&model_path(&req.adapter_path)?),
            dgl_quote(positive_mode)
        ));
        for (idx, (lp, lstr)) in split_loras.iter().enumerate() {
            let next_m = format!("pos_s{}", idx + 1);
            model_setup.push_str(&format!(
                "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = {})\n",
                next_m,
                pos_m,
                dgl_quote(&model_path(lp)?),
                lstr,
                dgl_quote(positive_mode)
            ));
            pos_m = next_m;
        }
        model_setup.push_str(&format!(
            "    pos_model = apply_lora({}, load_lora({}), weight = 1.0, mode = {})\n",
            pos_m,
            dgl_quote(&model_path(&req.ref_adapter_path)?),
            dgl_quote(positive_mode)
        ));

        let any_cfg = req.cfg > 1.01 && req.cfg_steps > 0;
        let mut neg_setup = String::new();
        if any_cfg {
            let mut neg_m = "neg_0".to_string();
            neg_setup.push_str(&format!(
                "    {} = apply_lora(base_model, load_lora({}), weight = 1.0, mode = \"at_runtime\")\n",
                neg_m,
                dgl_quote(&model_path(&req.adapter_path)?)
            ));
            for (idx, (lp, lstr)) in split_loras.iter().enumerate() {
                let next_m = format!("neg_s{}", idx + 1);
                neg_setup.push_str(&format!(
                    "    {} = apply_lora({}, load_lora({}), weight = {:.4}, mode = \"at_runtime\")\n",
                    next_m,
                    neg_m,
                    dgl_quote(&model_path(lp)?),
                    lstr
                ));
                neg_m = next_m;
            }
            neg_setup.push_str(&format!("    neg_model = {}\n", neg_m));
        }

        // Encode 6 views into stacked [lh, 6*lh, 16, 1]
        let encode_6_views = |views_rgb: &[Vec<u8>]| -> Result<Vec<f32>, String> {
            let vts: Vec<OwnedTensor> = views_rgb
                .iter()
                .map(|g| OwnedTensor::new_u8_image(req.res, req.res, 3, g))
                .collect::<Result<_, _>>()?;
            let mut sc = String::with_capacity(1024);
            sc.push_str("# version: 0.0.0\nfn main(v0, v1, v2, v3, v4, v5) {\n");
            sc.push_str(&format!("    {}\n    vrng = make_rng(\"cpu\", seed = 0)\n", vae_line));
            for v in 0..6 {
                sc.push_str(&format!(
                    "    z{v} = vae_to_dit_latents(vae, vae_encode(vae, image::to_f32(v{v}, channels = 3), rng = vrng, posterior = \"mode\"))\n"
                ));
            }
            sc.push_str("    return {z0 = z0, z1 = z1, z2 = z2, z3 = z3, z4 = z4, z5 = z5}\n}\n");
            let vnames = ["v0", "v1", "v2", "v3", "v4", "v5"];
            let vinputs: Vec<(&str, &OwnedTensor)> =
                vnames.iter().copied().zip(vts.iter()).collect();
            let eres = self.run_dgl(&sc, &vinputs)?;
            let lhw = lh * lh;
            let mut z6 = vec![0.0f32; 16 * 6 * lhw];
            for v in 0..6 {
                let zv = eres.extract_f32_vec(&format!("z{}", v))?;
                for ch in 0..16 {
                    let dst = (ch * 6 + v) * lhw;
                    let src = ch * lhw;
                    z6[dst..dst + lhw].copy_from_slice(&zv[src..src + lhw]);
                }
            }
            Ok(z6)
        };

        // 4. Sigmas + reusable initial noise eps0
        let steps = req.steps.max(1);
        let sigmas = mv_sigmas(&req.scheduler, steps)?;
        let init_noise_sc = format!(
            "# version: 0.0.0\nfn main() {{\n\
             \x20   nrng = make_rng(\"cpu\", seed = {seed})\n\
             \x20   z6_zeros = tensor::zeros([{lh}, {h6}, 16, 1])\n\
             \x20   eps0 = tensor::randn_like(z6_zeros, rng = nrng)\n\
             \x20   return {{eps0 = eps0}}\n}}\n",
            seed = req.seed,
            lh = lh,
            h6 = 6 * lh
        );
        let eps0 = self.run_dgl(&init_noise_sc, &[])?.extract_f32_vec("eps0")?;
        let s0 = sigmas[0];
        let mut z_t: Vec<f32> = eps0.iter().map(|&e| s0 * e).collect();

        // 5. Step-by-step 6-view Euler flow loop with periodic masked PAPify x0_hat projections
        for i in 0..steps {
            let s_i = sigmas[i];
            let s_next = sigmas[i + 1];
            let step_cfg = any_cfg && i < req.cfg_steps;
            let do_pap =
                s_next > 1e-6 && pap.project_steps.contains(&i) && !pap.palette_rgb.is_empty();

            let mut sc = String::with_capacity(4096);
            sc.push_str("# version: 0.0.0\nfn main(z_in) {\n");
            sc.push_str(&model_setup);
            if step_cfg {
                sc.push_str(&neg_setup);
            }
            sc.push_str(&format!(
                "    vrng = make_rng(\"cpu\", seed = 0)\n\
                 \x20   cond = encode_prompt(text, {p}, width = {r}, height = {r})\n\
                 \x20   z1_flag = tensor::zeros([{lh}, {lh}, 16, 1])\n\
                 \x20   pos = predictor(pos_model, cond, ref_latents = [z1_flag])\n",
                p = dgl_quote(&req.prompt),
                r = req.res,
                lh = lh
            ));
            if step_cfg {
                sc.push_str(&format!(
                    "    uncond = zero_out(encode_prompt(text, \"\", width = {r}, height = {r}), fields = [\"crossattn\"])\n\
                     \x20   neg = predictor(neg_model, uncond)\n\
                     \x20   pred = cfg(positive = pos, negative = neg, scale = {cfg:?})\n",
                    r = req.res,
                    cfg = req.cfg
                ));
            } else {
                sc.push_str("    pred = pos\n");
            }

            let z_in = OwnedTensor::new_f32_latent(lh, 6 * lh, 16, &z_t)?;
            if !do_pap {
                sc.push_str(&format!(
                    "    z_next = sample(z_in, tensor::vector(values = [{s_i:?}, {s_next:?}]), predict = pred, method = \"euler\", rng = vrng)\n\
                     \x20   return {{z_next = z_next}}\n}}\n",
                    s_i = s_i,
                    s_next = s_next
                ));
                let res = self.run_dgl(&sc, &[("z_in", &z_in)])?;
                z_t = res.extract_f32_vec("z_next")?;
            } else {
                sc.push_str(&format!(
                    "    z0_hat = sample(z_in, tensor::vector(values = [{s_i:?}, 0.0]), predict = pred, method = \"euler\", rng = vrng)\n",
                    s_i = s_i
                ));
                for v in 0..6 {
                    sc.push_str(&format!(
                        "    img{v} = vae_decode(vae, dit_to_vae_latents(vae, tensor::crop(z0_hat, axes = [1], start = [{}], size = [{lh}])))\n",
                        v * lh
                    ));
                }
                sc.push_str("    return {z0_hat = z0_hat, v0 = img0, v1 = img1, v2 = img2, v3 = img3, v4 = img4, v5 = img5}\n}\n");
                let res = self.run_dgl(&sc, &[("z_in", &z_in)])?;
                let z0_hat = res.extract_f32_vec("z0_hat")?;
                let mut proj_views = Vec::with_capacity(6);
                for v in 0..6 {
                    let (vw, vh, vc, vrgb) = res.extract_u8_image(&format!("v{}", v))?;
                    if (vw, vh, vc) != (req.res, req.res, 3) {
                        return Err(format!(
                            "MV-Paint PAP view {} decoded as {}x{}x{}",
                            v, vw, vh, vc
                        ));
                    }
                    let vmsk = &msk_res_6x1hw[v * vhw..(v + 1) * vhw];
                    proj_views.push(pap_project_rgb(req.res, req.res, &vrgb, Some(vmsk), pap)?);
                }
                let z0_pap = encode_6_views(&proj_views)?;
                let g = pap.blend_gamma.clamp(0.0, 1.0);
                for k in 0..z_t.len() {
                    let z0_upd = (1.0 - g) * z0_hat[k] + g * z0_pap[k];
                    z_t[k] = (1.0 - s_next) * z0_upd + s_next * eps0[k];
                }
            }

            if let Ok(mut g) = self.progress.lock() {
                let total = if g.total_override > 0 { g.total_override } else { steps };
                g.set_step((i + 1).min(total), total, "");
            }
        }

        // 6. Final 6-view VAE decode + foreground palette snap
        let z_fin = OwnedTensor::new_f32_latent(lh, 6 * lh, 16, &z_t)?;
        let mut dec = String::with_capacity(1024);
        dec.push_str("# version: 0.0.0\nfn main(z6_out) {\n");
        dec.push_str(&format!("    {}\n", vae_line));
        for v in 0..6 {
            dec.push_str(&format!(
                "    img{v} = vae_decode(vae, dit_to_vae_latents(vae, tensor::crop(z6_out, axes = [1], start = [{}], size = [{lh}])))\n",
                v * lh
            ));
        }
        dec.push_str("    return {v0 = img0, v1 = img1, v2 = img2, v3 = img3, v4 = img4, v5 = img5}\n}\n");
        let dres = self.run_dgl(&dec, &[("z6_out", &z_fin)])?;
        let mut snapped_views = Vec::with_capacity(6);
        for v in 0..6 {
            let (vw, vh, vc, vrgb) = dres.extract_u8_image(&format!("v{}", v))?;
            if (vw, vh, vc) != (req.res, req.res, 3) {
                return Err(format!("MV-Paint view {} decoded as {}x{}x{}", v, vw, vh, vc));
            }
            let vmsk = &msk_res_6x1hw[v * vhw..(v + 1) * vhw];
            let srgb = if !pap.palette_rgb.is_empty() {
                pap_project_rgb(req.res, req.res, &vrgb, Some(vmsk), pap)?
            } else {
                vrgb
            };
            snapped_views.push(srgb);
        }
        Ok(snapped_views)
    }
}

/// Options for PAPify periodic x0_hat palette projection during Anima flow sampling.
#[derive(Clone, Debug)]
pub struct PapifyOpts {
    pub palette_rgb: Vec<[u8; 3]>,
    pub block_size: usize,
    pub project_steps: Vec<usize>,
    pub blend_gamma: f32,
    pub use_potts: bool,
    pub alpha_probe_steps: usize,
    pub alpha_probe_refresh: bool,
    pub alpha_probe_reuse_final: bool,
}

/// Pixel Art Projection (PAP): optional `block_size x block_size` masked median downsample +
/// Oklab palette snap + nearest upscale back to `(h, w)`. Outside `msk` (when provided), pixels
/// stay identical to `rgb`.
pub fn pap_project_rgb(
    h: usize,
    w: usize,
    rgb: &[u8],
    msk: Option<&[f32]>,
    pap: &PapifyOpts,
) -> Result<Vec<u8>, String> {
    if rgb.len() != h * w * 3 {
        return Err(format!(
            "pap_project_rgb: rgb len {} != {}x{}x3",
            rgb.len(),
            h,
            w
        ));
    }
    if let Some(m) = msk {
        if m.len() != h * w {
            return Err(format!(
                "pap_project_rgb: mask len {} != {}x{}",
                m.len(),
                h,
                w
            ));
        }
    }
    if pap.palette_rgb.is_empty() {
        return Ok(rgb.to_vec());
    }
    let pal_flat: Vec<u8> = pap.palette_rgb.iter().flat_map(|c| *c).collect();
    let bs = pap.block_size.max(1);
    if bs == 1 || h % bs != 0 || w % bs != 0 {
        let mapped = polysprite_kernels::pixel::remap_palette(
            h, w, rgb, &pal_flat, &pal_flat, pap.use_potts, 0, 0.0, 0,
        )?;
        if let Some(m) = msk {
            let mut out = rgb.to_vec();
            for i in 0..(h * w) {
                if m[i] > 0.5 {
                    out[i * 3..i * 3 + 3].copy_from_slice(&mapped[i * 3..i * 3 + 3]);
                }
            }
            return Ok(out);
        }
        return Ok(mapped);
    }

    let gh = h / bs;
    let gw = w / bs;
    let mut small = vec![0u8; gh * gw * 3];
    let mut has_fg = vec![false; gh * gw];
    let mut rs = Vec::with_capacity(bs * bs);
    let mut gs = Vec::with_capacity(bs * bs);
    let mut bs_v = Vec::with_capacity(bs * bs);

    for by in 0..gh {
        for bx in 0..gw {
            rs.clear();
            gs.clear();
            bs_v.clear();
            for dy in 0..bs {
                let y = by * bs + dy;
                for dx in 0..bs {
                    let x = bx * bs + dx;
                    let idx = y * w + x;
                    if msk.map_or(true, |m| m[idx] > 0.5) {
                        rs.push(rgb[idx * 3]);
                        gs.push(rgb[idx * 3 + 1]);
                        bs_v.push(rgb[idx * 3 + 2]);
                    }
                }
            }
            let gi = by * gw + bx;
            if !rs.is_empty() {
                has_fg[gi] = true;
                rs.sort_unstable();
                gs.sort_unstable();
                bs_v.sort_unstable();
                let mid = rs.len() / 2;
                small[gi * 3] = rs[mid];
                small[gi * 3 + 1] = gs[mid];
                small[gi * 3 + 2] = bs_v[mid];
            } else {
                let idx = (by * bs) * w + (bx * bs);
                small[gi * 3..gi * 3 + 3].copy_from_slice(&rgb[idx * 3..idx * 3 + 3]);
            }
        }
    }

    let mapped_small = polysprite_kernels::pixel::remap_palette(
        gh, gw, &small, &pal_flat, &pal_flat, pap.use_potts, 0, 0.0, 0,
    )?;

    let mut out = rgb.to_vec();
    for by in 0..gh {
        for bx in 0..gw {
            let gi = by * gw + bx;
            if !has_fg[gi] {
                continue;
            }
            let col = &mapped_small[gi * 3..gi * 3 + 3];
            for dy in 0..bs {
                let y = by * bs + dy;
                for dx in 0..bs {
                    let x = bx * bs + dx;
                    let idx = y * w + x;
                    if msk.map_or(true, |m| m[idx] > 0.5) {
                        out[idx * 3..idx * 3 + 3].copy_from_slice(col);
                    }
                }
            }
        }
    }
    Ok(out)
}

impl Drop for SdEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = sd_dgl_ctx_set_progress_callback(self.ctx.as_ptr(), None, ptr::null_mut());
            let _ = sd_dgl_ctx_set_preview_callback(
                self.ctx.as_ptr(),
                None,
                ptr::null(),
                0,
                false,
                false,
                ptr::null_mut(),
            );
            sd_dgl_ctx_free(self.ctx.as_ptr());
        }
    }
}

#[derive(Clone, Copy)]
pub struct CancelHandle {
    ptr: *mut SdDglCtx,
}

unsafe impl Send for CancelHandle {}
unsafe impl Sync for CancelHandle {}

impl CancelHandle {
    pub fn cancel(&self) {
        unsafe {
            let _ = sd_dgl_ctx_cancel(self.ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn read_f32_bin(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read f32 bin");
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn read_npy_f32(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read npy");
        assert_eq!(&bytes[0..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let data = &bytes[10 + hlen..];
        data.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// The native decoder caches one weight set in shared state, so golden tests must not overlap.
    static ALPHA_TAE_GOLDEN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_alpha_tae_v5b_golden_768() {
        let _serial = ALPHA_TAE_GOLDEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(root) = std::env::var_os("POLYSPRITE_ALPHA_TAE_FIXTURES") else {
            return;
        };
        let dir = Path::new(&root);
        let tae = dir.join("alpha_tae.safetensors");
        let z_alp = read_f32_bin(&dir.join("test_z_alp_768.f32.bin"));
        let rgb = read_f32_bin(&dir.join("test_rgb_768.f32.bin"));
        let exp_alp = read_npy_f32(&dir.join("expected_alp_768.npy"));
        let exp_rgb = read_npy_f32(&dir.join("expected_rgb_clean_768.npy"));
        let (alp, rgb_clean) =
            decode_alpha_tae(tae.to_str().unwrap(), &z_alp, &rgb, 96, 96).expect("alpha_tae_v5b");
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let (max_alp_diff, max_rgb_diff) = (max_diff(&alp, &exp_alp), max_diff(&rgb_clean, &exp_rgb));
        let hw = 768 * 768;
        let mut max_interior_diff = 0.0f32;
        for i in 0..hw {
            if alp[i] >= 0.99 {
                for c in 0..3 {
                    max_interior_diff =
                        max_interior_diff.max((rgb_clean[c * hw + i] - rgb[c * hw + i]).abs());
                }
            }
        }
        eprintln!(
            "[AlphaTAE-8x-Guided v5b GOLDEN 768] max_alp_diff={:.5} max_rgb_diff={:.5} max_interior_diff={:.8}",
            max_alp_diff, max_rgb_diff, max_interior_diff
        );
        assert!(max_alp_diff < 0.02, "alpha diff {} >= 0.02", max_alp_diff);
        assert!(max_rgb_diff < 0.015, "rgb_clean diff {} >= 0.015", max_rgb_diff);
        assert_eq!(max_interior_diff, 0.0, "opaque interior RGB modified!");
    }

    #[test]
    fn test_pixel_alpha_tae_golden_512() {
        let _serial = ALPHA_TAE_GOLDEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(root) = std::env::var_os("POLYSPRITE_PIXEL_ALPHA_TAE_FIXTURES") else {
            return;
        };
        let dir = Path::new(&root);
        let tae = dir.join("pixel_alpha_tae.safetensors");
        let z_alp = read_f32_bin(&dir.join("test_z_alp_512.f32.bin"));
        let rgb = read_f32_bin(&dir.join("test_rgb_128.f32.bin"));
        let exp_alp = read_npy_f32(&dir.join("expected_alp_128.npy"));
        let t0 = Instant::now();
        let alp = decode_pixel_alpha_tae(tae.to_str().unwrap(), &z_alp, &rgb, 64, 64)
            .expect("pixel_alpha_tae_2x_guided");
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let _ = decode_pixel_alpha_tae(tae.to_str().unwrap(), &z_alp, &rgb, 64, 64).expect("warm");
        let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let max_diff = alp
            .iter()
            .zip(exp_alp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mask_mismatches = alp
            .iter()
            .zip(exp_alp.iter())
            .filter(|(&a, &b)| (a >= 0.5) != (b >= 0.5))
            .count();
        let mean_diff = alp
            .iter()
            .zip(exp_alp.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / alp.len() as f32;
        eprintln!(
            "[PixelAlphaTAE-2x-Guided GOLDEN 512] max_diff={:.5} mean_diff={:.6} mask_mismatches={} cold={:.1}ms warm={:.1}ms",
            max_diff, mean_diff, mask_mismatches, cold_ms, warm_ms
        );
        assert!(max_diff < 0.03, "pixel alpha diff {} >= 0.03", max_diff);
        assert!(mean_diff < 0.001, "pixel alpha mean_diff {} >= 0.001", mean_diff);
        assert!(mask_mismatches <= 2, "mask mismatches {} > 2", mask_mismatches);
    }
}
