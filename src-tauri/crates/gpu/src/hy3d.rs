//! Hunyuan3D-2mini-turbo shape generation on sd.cpp's ggml (Vulkan): DINOv2-giant conditioning, the turbo DiT
//! and the ShapeVAE decoder, from the GGUFs converted from the `creador/hunyuan3d-2mini-turbo-onnx` release
//! (`scripts/squeeze_models.py --only hy3d_shape`), then sparse hierarchical octree SDF extraction, marching cubes and `.glb` export.

use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use image::{imageops::FilterType, DynamicImage, RgbaImage};

use polysprite_kernels::glb::write_glb;
use super::sd_ffi::{LiveProgress, CANCELLED_ERR_MARKER};

pub const DINO_FILE: &str = "dinov2_giant_1022_q8_0.gguf";
pub const DIT_FILE: &str = "dit_turbo_q8_0.gguf";
pub const VAE_FILE: &str = "shape_vae_q8_0.gguf";

const CLAY_PREVIEW_FACE_PX: u32 = 256;
const DIT_PREVIEW_RES: usize = 24;
const DINO_SIZE: usize = 1022;
const COND_TOKENS: usize = (DINO_SIZE / 14) * (DINO_SIZE / 14) + 1;
const COND_DIM: usize = 1536;
const LATENT_TOKENS: usize = 3072;
const QUERY_CHUNK: usize = 65536;
const BOUNDS: f32 = 1.01;

type DitStepCb = Option<unsafe extern "C" fn(step: c_int, x: *const f32, v: *const f32, user: *mut c_void) -> bool>;

extern "C" {
    fn polysprite_hy3d_dino(gguf_path: *const c_char, image_chw: *const f32, size: c_int, out: *mut f32, out_capacity: usize) -> c_int;
    fn polysprite_hy3d_dino_unload();
    fn polysprite_hy3d_dit_sample(
        gguf_path: *const c_char,
        x: *mut f32,
        n_latents: c_int,
        cond: *const f32,
        cond_tokens: c_int,
        sigmas: *const f32,
        n_steps: c_int,
        guidance: f32,
        step_cb: DitStepCb,
        user: *mut c_void,
    ) -> c_int;
    fn polysprite_hy3d_dit_unload();
    fn polysprite_hy3d_vae_set_latents(gguf_path: *const c_char, latents: *const f32, n_latents: c_int) -> c_int;
    fn polysprite_hy3d_vae_query(points: *const f32, n: c_int, out: *mut f32) -> c_int;
    fn polysprite_hy3d_vae_unload();
    fn polysprite_hy3d_unload();
}

#[derive(Clone, Copy)]
struct DecodeProgressRange {
    kv_start: f64,
    kv_end: f64,
    octree_end: f64,
    mc_end: f64,
}

impl DecodeProgressRange {
    const GENERATE: Self = Self {
        kv_start: 0.42,
        kv_end: 0.45,
        octree_end: 0.92,
        mc_end: 1.00,
    };
    const REMESH: Self = Self {
        kv_start: 0.00,
        kv_end: 0.05,
        octree_end: 0.85,
        mc_end: 1.00,
    };
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err(CANCELLED_ERR_MARKER.to_string())
    } else {
        Ok(())
    }
}

fn report_progress(progress: &Arc<Mutex<LiveProgress>>, fraction: f64, detail: &str) {
    if let Ok(mut g) = progress.lock() {
        g.set_fraction(fraction, detail);
    }
}

/// Split `[start, end]` into monotonic per-level slices weighted geometrically (`2.5^li`)
/// so finer octree levels (which evaluate more surface points) receive proportionally more span.
fn octree_level_ranges(levels_len: usize, start: f64, end: f64) -> Vec<(f64, f64)> {
    if levels_len == 0 {
        return Vec::new();
    }
    let weights: Vec<f64> = (0..levels_len).map(|i| 2.5f64.powi(i as i32)).collect();
    let total_w: f64 = weights.iter().sum();
    let span = (end - start).max(0.0);
    let mut ranges = Vec::with_capacity(levels_len);
    let mut acc = 0.0;
    for (i, w) in weights.iter().enumerate() {
        let lo = start + span * (acc / total_w);
        acc += w;
        let hi = if i + 1 == levels_len {
            end
        } else {
            start + span * (acc / total_w)
        };
        ranges.push((lo, hi));
    }
    ranges
}

/// Extract a coarse mesh from an intermediate SDF grid and render a 6-view clay strip PNG
/// matching `MvLiveCube` (Front, Right, Back, Left, Top, Under — vertical `face_size x (6 * face_size)`).
pub fn render_grid_clay_preview_png(
    grid: &[f32],
    res: usize,
    bounds: f32,
    face_size: u32,
) -> Result<Vec<u8>, String> {
    let verts = polysprite_kernels::isosurface::marching_cubes_soup(grid, res, bounds);
    if verts.len() < 3 {
        return Err("coarse grid produced no triangles".into());
    }
    let strip = polysprite_kernels::preview3d::render_clay_cube_strip_from_soup(&verts, face_size)?;
    polysprite_kernels::preview3d::encode_png_rgb(&strip)
}

fn publish_clay_preview_from_soup(
    verts: &[[f32; 3]],
    res: usize,
    preview_step: usize,
    progress: &Arc<Mutex<LiveProgress>>,
) {
    if verts.len() < 3 {
        return;
    }
    match polysprite_kernels::preview3d::render_clay_cube_strip_from_soup(verts, CLAY_PREVIEW_FACE_PX)
        .and_then(|strip| polysprite_kernels::preview3d::encode_png_rgb(&strip))
    {
        Ok(png) => {
            if let Ok(mut g) = progress.lock() {
                g.set_preview_png(preview_step, &png);
            }
        }
        Err(e) => {
            eprintln!("[HY3D-PREVIEW] Skipping {}^3 clay preview: {}", res, e);
        }
    }
}

fn build_uniform_grid_points(res: usize, bounds: f32) -> Vec<f32> {
    let coords: Vec<f32> = (0..res)
        .map(|i| -bounds + (2.0 * bounds) * (i as f32) / ((res - 1) as f32))
        .collect();
    let mut pts = Vec::with_capacity(res * res * res * 3);
    for &x in &coords {
        for &y in &coords {
            for &z in &coords {
                pts.push(x);
                pts.push(y);
                pts.push(z);
            }
        }
    }
    pts
}

fn publish_clay_preview(
    grid: &[f32],
    res: usize,
    bounds: f32,
    preview_step: usize,
    progress: &Arc<Mutex<LiveProgress>>,
) {
    match render_grid_clay_preview_png(grid, res, bounds, CLAY_PREVIEW_FACE_PX) {
        Ok(png) => {
            if let Ok(mut g) = progress.lock() {
                g.set_preview_png(preview_step, &png);
            }
        }
        Err(e) => {
            eprintln!("[HY3D-PREVIEW] Skipping {}^3 clay preview: {}", res, e);
        }
    }
}

/// Prints `[HY3D-TIMING] <stage>: <ms>` for each stage when `POLYSPRITE_HY3D_TIMING` is set.
struct StageTimer {
    on: bool,
    t: std::time::Instant,
}

impl StageTimer {
    fn new() -> Self {
        Self { on: std::env::var_os("POLYSPRITE_HY3D_TIMING").is_some(), t: std::time::Instant::now() }
    }

    fn mark(&mut self, stage: &str) {
        if self.on {
            eprintln!("[HY3D-TIMING] {}: {:.0} ms", stage, self.t.elapsed().as_secs_f64() * 1e3);
        }
        self.t = std::time::Instant::now();
    }
}

/// Whether any of the three models is loaded. Loaded models stay between calls so a repeat generate or remesh
/// skips the load; they hold GPU memory, so the worker drops them (`unload_sessions`) before it loads another
/// model family and on "Free GPU Memory". A request with `keep_sessions: false` (the low-memory tiers) or
/// `POLYSPRITE_HY3D_KEEP_SESSIONS=0` frees each model after its stage, so one is loaded at a time.
static LOADED: AtomicBool = AtomicBool::new(false);

fn keep_sessions_allowed() -> bool {
    std::env::var("POLYSPRITE_HY3D_KEEP_SESSIONS").map(|v| v.trim() != "0").unwrap_or(true)
}

fn model_path(model_dir: &Path, file: &str) -> Result<CString, String> {
    let path = model_dir.join(file);
    if !path.is_file() {
        return Err(format!("Missing HY3D model file {} in {}", file, model_dir.display()));
    }
    crate::model_check::check(&path)?;
    let s = path.to_str().ok_or_else(|| format!("{} isn't a valid UTF-8 path", path.display()))?;
    CString::new(s).map_err(|e| e.to_string())
}

/// A failed native call: a model that didn't load or a graph that didn't run, nearly always for lack of GPU
/// memory (the worker then frees the other models and retries once).
fn native_err(stage: &str) -> String {
    format!("Hunyuan3D {} failed: out of memory or a damaged model file (see the engine log)", stage)
}

fn release_after_stage(keep: bool, unload: unsafe extern "C" fn()) {
    if !keep || !keep_sessions_allowed() {
        unsafe { unload() };
    }
}

/// Free all three models and the decoded SDF grid (GPU and UMA memory). Returns whether any was loaded.
pub fn unload_sessions() -> bool {
    let had = LOADED.swap(false, Ordering::Relaxed);
    unsafe { polysprite_hy3d_unload() };
    let mut g_grid = LAST_GRID.lock().unwrap_or_else(|e| e.into_inner());
    let had_grid = g_grid.is_some();
    *g_grid = None;
    had || had_grid
}

pub fn sessions_loaded() -> bool {
    LOADED.load(Ordering::Relaxed)
}

/// The last decoded SDF grid, before knife cuts. Knife edits remesh the same latent again and
/// again; with the grid kept, a repeat only carves and extracts the surface. One entry, in
/// system memory, and only for grids up to `GRID_CACHE_MAX_RES`.
struct GridEntry {
    model_dir: PathBuf,
    octree: usize,
    latents: Vec<f32>,
    res: usize,
    grid: Vec<f32>,
}

const GRID_CACHE_MAX_RES: usize = 384;

static LAST_GRID: Mutex<Option<GridEntry>> = Mutex::new(None);

fn cached_grid(model_dir: &Path, octree: usize, latents: &[f32]) -> Option<(usize, Vec<f32>)> {
    let guard = LAST_GRID.lock().unwrap_or_else(|e| e.into_inner());
    let e = guard.as_ref()?;
    let same = e.model_dir == model_dir
        && e.octree == octree
        && e.latents.len() == latents.len()
        && e.latents.iter().zip(latents).all(|(a, b)| a.to_bits() == b.to_bits());
    same.then(|| (e.res, e.grid.clone()))
}

fn store_grid(model_dir: &Path, octree: usize, latents: Vec<f32>, res: usize, grid: &[f32]) {
    let mut guard = LAST_GRID.lock().unwrap_or_else(|e| e.into_inner());
    *guard = (res <= GRID_CACHE_MAX_RES).then(|| GridEntry {
        model_dir: model_dir.to_path_buf(),
        octree,
        latents,
        res,
        grid: grid.to_vec(),
    });
}

/// Center-crop RGBA cutout (or white-backed RGB from `prepare_for_3d`) onto white `1022x1022`
/// canvas spanning `fill` (85%) of frame -> `[1, 3, 1022, 1022]` f32 in [0, 1].
/// Avoids double-padding when given an opaque white-backed RGB image.
fn prep_dinov2_input(img: &DynamicImage, size: u32, fill: f32) -> Vec<f32> {
    let rgba: RgbaImage = img.to_rgba8();
    let (w, h) = rgba.dimensions();

    let has_alpha = rgba.pixels().any(|p| p[3] <= 20);

    // Composite over white and find foreground bounding box (by alpha if transparent,
    // else by non-white pixels so pre-padded opaque inputs are never double-padded).
    let mut min_x = w;
    let mut max_x = 0u32;
    let mut min_y = h;
    let mut max_y = 0u32;
    let mut fg_count = 0usize;
    let mut rgb_flat = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x, y);
            let a = p[3] as f32 / 255.0;
            let r = (p[0] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            rgb_flat.put_pixel(x, y, image::Rgb([r, g, b]));
            let is_fg = if has_alpha {
                p[3] > 20
            } else {
                r < 248 || g < 248 || b < 248
            };
            if is_fg {
                fg_count += 1;
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
            }
        }
    }

    let final_rgb = if fg_count > 16 && max_x >= min_x && max_y >= min_y {
        let cw = max_x - min_x + 1;
        let ch = max_y - min_y + 1;
        let cropped = DynamicImage::ImageRgb8(rgb_flat).crop_imm(min_x, min_y, cw, ch);
        let sc = (size as f32 * fill) / (cw.max(ch) as f32);
        let nw = (cw as f32 * sc).round().max(1.0) as u32;
        let nh = (ch as f32 * sc).round().max(1.0) as u32;
        let resized = cropped.resize_exact(nw, nh, FilterType::Lanczos3).to_rgb8();
        let mut canvas = image::RgbImage::from_pixel(size, size, image::Rgb([255, 255, 255]));
        let ox = (size - nw) / 2;
        let oy = (size - nh) / 2;
        for y in 0..nh {
            for x in 0..nw {
                canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
            }
        }
        canvas
    } else {
        DynamicImage::ImageRgb8(rgb_flat)
            .resize_exact(size, size, FilterType::Lanczos3)
            .to_rgb8()
    };

    let sz = size as usize;
    let hw = sz * sz;
    let mut out = vec![0.0f32; 3 * hw];
    for y in 0..sz {
        for x in 0..sz {
            let p = final_rgb.get_pixel(x as u32, y as u32);
            let idx = y * sz + x;
            out[idx] = p[0] as f32 / 255.0;
            out[hw + idx] = p[1] as f32 / 255.0;
            out[2 * hw + idx] = p[2] as f32 / 255.0;
        }
    }
    out
}

/// Deterministic Box-Muller Gaussian PRNG (xoshiro/splitmix64) matching seeded normal latents.
fn seeded_randn(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_f = || -> f32 {
        let u = (next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    };

    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_f();
        let u2 = next_f();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out
}

fn dilate3d_1(mask: &[bool], r: usize) -> Vec<bool> {
    let r2 = r * r;
    let mut tmp = vec![false; mask.len()];
    // Axis X
    for x in 0..r {
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(r - 1);
        for y in 0..r {
            for z in 0..r {
                let o = y * r + z;
                tmp[x * r2 + o] = mask[xm * r2 + o] || mask[x * r2 + o] || mask[xp * r2 + o];
            }
        }
    }
    let mut tmp2 = vec![false; mask.len()];
    // Axis Y
    for x in 0..r {
        for y in 0..r {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(r - 1);
            for z in 0..r {
                tmp2[x * r2 + y * r + z] =
                    tmp[x * r2 + ym * r + z] || tmp[x * r2 + y * r + z] || tmp[x * r2 + yp * r + z];
            }
        }
    }
    let mut out = vec![false; mask.len()];
    // Axis Z
    for x in 0..r {
        for y in 0..r {
            let base = x * r2 + y * r;
            for z in 0..r {
                let zm = z.saturating_sub(1);
                let zp = (z + 1).min(r - 1);
                out[base + z] = tmp2[base + zm] || tmp2[base + z] || tmp2[base + zp];
            }
        }
    }
    out
}

fn near_surface_mask(grid: &[f32], r: usize) -> Vec<bool> {
    let r2 = r * r;
    let mut chg = vec![false; r * r * r];
    for x in 0..r {
        for y in 0..r {
            for z in 0..r {
                let idx = x * r2 + y * r + z;
                let s = grid[idx] >= 0.0;
                if (x + 1 < r && (grid[(x + 1) * r2 + y * r + z] >= 0.0) != s)
                    || (x > 0 && (grid[(x - 1) * r2 + y * r + z] >= 0.0) != s)
                    || (y + 1 < r && (grid[x * r2 + (y + 1) * r + z] >= 0.0) != s)
                    || (y > 0 && (grid[x * r2 + (y - 1) * r + z] >= 0.0) != s)
                    || (z + 1 < r && (grid[x * r2 + y * r + (z + 1)] >= 0.0) != s)
                    || (z > 0 && (grid[x * r2 + y * r + (z - 1)] >= 0.0) != s)
                {
                    chg[idx] = true;
                }
            }
        }
    }
    dilate3d_1(&chg, r)
}

fn vae_set_latents(vae: &CString, latents: &[f32]) -> Result<(), String> {
    LOADED.store(true, Ordering::Relaxed);
    let rc = unsafe { polysprite_hy3d_vae_set_latents(vae.as_ptr(), latents.as_ptr(), (latents.len() / 64) as c_int) };
    if rc != 0 {
        return Err(native_err("ShapeVAE"));
    }
    Ok(())
}

/// Occupancy logits for `pts` (N * 3) against the latents last given to `vae_set_latents`.
fn eval_query_points(
    pts: &[f32],
    cancel: &AtomicBool,
    on_chunk: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    let n = pts.len() / 3;
    let mut out = vec![0.0f32; n];
    let total_chunks = n.div_ceil(QUERY_CHUNK);
    for (ci, start) in (0..n).step_by(QUERY_CHUNK).enumerate() {
        check_cancel(cancel)?;
        let count = (n - start).min(QUERY_CHUNK);
        let rc = unsafe {
            polysprite_hy3d_vae_query(pts[start * 3..].as_ptr(), count as c_int, out[start..].as_mut_ptr())
        };
        if rc != 0 {
            return Err(native_err("ShapeVAE query"));
        }
        on_chunk(ci + 1, total_chunks);
    }
    Ok(out)
}

fn hierarchical_extract_with<F>(
    levels: &[usize],
    bounds: f32,
    progress: &Arc<Mutex<LiveProgress>>,
    cancel: &AtomicBool,
    octree_start: f64,
    octree_end: f64,
    emit_previews: bool,
    mut eval_fn: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(&[f32], &mut dyn FnMut(usize, usize)) -> Result<Vec<f32>, String>,
{
    let mut grid: Vec<f32> = Vec::new();
    let mut prev_res = 0usize;
    let ranges = octree_level_ranges(levels.len(), octree_start, octree_end);

    for (li, &res) in levels.iter().enumerate() {
        check_cancel(cancel)?;
        let (l_start, l_end) = ranges[li];
        report_progress(progress, l_start, "Sculpting detail");
        let coords: Vec<f32> = (0..res)
            .map(|i| -bounds + (2.0 * bounds) * (i as f32) / ((res - 1) as f32))
            .collect();
        if li == 0 {
            let n = res * res * res;
            let mut pts = Vec::with_capacity(n * 3);
            for &x in &coords {
                for &y in &coords {
                    for &z in &coords {
                        pts.push(x);
                        pts.push(y);
                        pts.push(z);
                    }
                }
            }
            let mut cb = |done: usize, total: usize| {
                let frac = l_start + (l_end - l_start) * (done as f64 / total.max(1) as f64);
                report_progress(progress, frac, "Sculpting detail");
            };
            grid = eval_fn(&pts, &mut cb)?;
            prev_res = res;
        } else {
            let cmask = near_surface_mask(&grid, prev_res);
            let scale = res / prev_res;
            let pr2 = prev_res * prev_res;
            let r2 = res * res;
            let mut new_grid = vec![0.0f32; res * res * res];
            let mut active_indices: Vec<usize> = Vec::new();
            let mut pts: Vec<f32> = Vec::new();

            for x in 0..res {
                let cx = x / scale;
                for y in 0..res {
                    let cy = y / scale;
                    for z in 0..res {
                        let cz = z / scale;
                        let cidx = cx * pr2 + cy * prev_res + cz;
                        let fidx = x * r2 + y * res + z;
                        new_grid[fidx] = if grid[cidx] >= 0.0 { 1.0 } else { -1.0 };
                        if cmask[cidx] {
                            active_indices.push(fidx);
                            pts.push(coords[x]);
                            pts.push(coords[y]);
                            pts.push(coords[z]);
                        }
                    }
                }
            }
            if !active_indices.is_empty() {
                let mut cb = |done: usize, total: usize| {
                    let frac = l_start + (l_end - l_start) * (done as f64 / total.max(1) as f64);
                    report_progress(progress, frac, "Sculpting detail");
                };
                let vals = eval_fn(&pts, &mut cb)?;
                for (i, &fidx) in active_indices.iter().enumerate() {
                    new_grid[fidx] = vals[i];
                }
            }
            grid = new_grid;
            prev_res = res;
        }
        report_progress(progress, l_end, "Sculpting detail");
        // Publish progressive 6-view clay previews after coarse/intermediate octree levels
        // (32³/24³ -> 64³/48³ -> 128³/96³) so even warm desktop GPUs show the cube right away.
        if emit_previews
            && matches!(res, 24 | 32 | 48 | 64 | 96 | 128)
            && li + 1 < levels.len()
            && !cancel.load(Ordering::Relaxed)
        {
            publish_clay_preview(&grid, res, bounds, res, progress);
        }
    }
    Ok(grid)
}

fn extract_mesh_to_glb(
    grid: &[f32],
    res: usize,
    bounds: f32,
    out_glb: &Path,
    progress: &Arc<Mutex<LiveProgress>>,
    mc_start: f64,
    mc_end: f64,
    emit_previews: bool,
) -> Result<(usize, usize), String> {
    let mut tm = StageTimer::new();
    report_progress(progress, mc_start, "Extracting mesh");
    // Hunyuan3D ShapeVAE outputs positive-inside / negative-outside SDFs; the triangles come
    // out as an unindexed soup and the winding is checked below with the signed volume.
    let verts = polysprite_kernels::isosurface::marching_cubes_soup(grid, res, bounds);
    let mut indices: Vec<u32> = (0..verts.len() as u32).collect();
    tm.mark("marching cubes");
    if emit_previews {
        // Publish the final high-poly clay strip (also covers cached-grid repeat runs and stays
        // visible while the low-poly game mesh is built).
        publish_clay_preview_from_soup(&verts, res, res, progress);
        tm.mark("final clay preview");
    }
    report_progress(progress, mc_start + (mc_end - mc_start) * 0.65, "Extracting mesh");
    let mut vol6 = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let a = verts[tri[0] as usize];
        let b = verts[tri[1] as usize];
        let c = verts[tri[2] as usize];
        vol6 += a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            + a[1] as f64 * (b[2] as f64 * c[0] as f64 - b[0] as f64 * c[2] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64);
    }
    if vol6 < 0.0 {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
    tm.mark("winding check");
    write_glb(out_glb, &verts, &indices)?;
    tm.mark("write glb");
    report_progress(progress, mc_end, "Extracting mesh");
    Ok((verts.len(), indices.len() / 3))
}

pub struct Hy3dReq {
    pub model_dir: PathBuf,
    pub image: DynamicImage,
    pub out_glb: PathBuf,
    pub out_latent_bin: Option<PathBuf>,
    pub octree: usize,
    pub steps: usize,
    pub seed: u64,
    /// Keep the loaded models for the next call (uses more GPU memory between calls).
    pub keep_sessions: bool,
}

pub struct Hy3dRemeshReq {
    pub model_dir: PathBuf,
    pub latent_bin: PathBuf,
    pub out_glb: PathBuf,
    pub octree: usize,
    /// Keep the loaded models for the next call (uses more GPU memory between calls).
    pub keep_sessions: bool,
}

pub struct Hy3dResult {
    pub num_verts: usize,
    pub num_faces: usize,
}

/// A knife slab in raw HY3D SDF grid space (defined with the knife kernels).
pub use polysprite_kernels::knife3d::KnifeCutRaw;

/// Subtract knife slabs and CSG box/cylinder cuts in raw HY3D SDF grid space
/// (`grid[x * r^2 + y * r + z]`, `> 0` = solid).
pub fn carve_sdf_grid(grid: &mut [f32], res: usize, bounds: f32, cuts_raw: &[KnifeCutRaw]) -> usize {
    polysprite_kernels::knife3d::carve_sdf_grid(grid, res, bounds, cuts_raw)
}

fn octree_levels_for(octree: usize) -> &'static [usize] {
    match octree {
        192 => &[24, 48, 96, 192],
        384 => &[24, 48, 96, 192, 384],
        512 => &[32, 64, 128, 256, 512],
        _ => &[32, 64, 128, 256],
    }
}

fn decode_latent_to_glb(
    model_dir: &Path,
    latents_f32: Vec<f32>,
    octree: usize,
    keep_sessions: bool,
    out_glb: &Path,
    cuts_raw: &[KnifeCutRaw],
    progress: &Arc<Mutex<LiveProgress>>,
    cancel: &AtomicBool,
    prog_range: DecodeProgressRange,
    emit_previews: bool,
) -> Result<(Hy3dResult, usize), String> {
    let mut tm = StageTimer::new();
    check_cancel(cancel)?;
    let levels = octree_levels_for(octree);
    let final_res = *levels.last().unwrap();

    let mut grid = match cached_grid(model_dir, octree, &latents_f32) {
        Some((res, grid)) if res == final_res => {
            tm.mark("sdf grid (cached)");
            report_progress(progress, prog_range.octree_end, "Extracting mesh");
            grid
        }
        _ => {
            // 3. ShapeVAE: latents -> geo-decoder K/V
            report_progress(progress, prog_range.kv_start, "Preparing detail");
            let vae = model_path(model_dir, VAE_FILE)?;
            check_cancel(cancel)?;
            vae_set_latents(&vae, &latents_f32)?;
            tm.mark("vae kv");
            report_progress(progress, prog_range.kv_end, "Preparing detail");

            // 4. Hierarchical octree query
            let grid_res = hierarchical_extract_with(
                levels,
                BOUNDS,
                progress,
                cancel,
                prog_range.kv_end,
                prog_range.octree_end,
                emit_previews,
                |pts, on_chunk| eval_query_points(pts, cancel, on_chunk),
            );
            release_after_stage(keep_sessions, polysprite_hy3d_vae_unload);
            let grid = grid_res?;
            tm.mark("octree query");
            store_grid(model_dir, octree, latents_f32, final_res, &grid);
            grid
        }
    };

    check_cancel(cancel)?;
    let carved_voxels = if cuts_raw.is_empty() {
        0
    } else {
        carve_sdf_grid(&mut grid, final_res, BOUNDS, cuts_raw)
    };

    check_cancel(cancel)?;
    let (num_verts, num_faces) = extract_mesh_to_glb(
        &grid,
        final_res,
        BOUNDS,
        out_glb,
        progress,
        prog_range.octree_end,
        prog_range.mc_end,
        emit_previews,
    )?;
    Ok((Hy3dResult { num_verts, num_faces }, carved_voxels))
}

/// What the DiT step callback needs: progress, cancel, and for the clay previews the ShapeVAE and a 24^3 grid.
struct DitSteps<'a> {
    sigmas: &'a [f32],
    progress: &'a Arc<Mutex<LiveProgress>>,
    cancel: &'a AtomicBool,
    preview: Option<(CString, Vec<f32>)>,
}

unsafe extern "C" fn on_dit_step(step: c_int, x: *const f32, v: *const f32, user: *mut c_void) -> bool {
    let st = &*(user as *const DitSteps);
    let n = LATENT_TOKENS * 64;
    let (x, v) = (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts(v, n));
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let i = step as usize;
        let n_steps = st.sigmas.len() - 1;
        if let Ok(mut g) = st.progress.lock() {
            g.step = i + 1;
            g.total = n_steps;
            g.set_fraction(0.12 + 0.30 * ((i + 1) as f64 / n_steps.max(1) as f64), "Forming shape");
        }
        if st.cancel.load(Ordering::Relaxed) {
            return false;
        }
        // A coarse clay preview of the rectified-flow clean-latent estimate `x + (1 - t) * v`.
        if let Some((vae, pts)) = st.preview.as_ref().filter(|_| i + 1 < n_steps) {
            let rem = 1.0 - st.sigmas[i];
            let x_est: Vec<f32> = x.iter().zip(v).map(|(&xi, &vi)| xi + rem * vi).collect();
            let mut noop = |_: usize, _: usize| {};
            match vae_set_latents(vae, &x_est).and_then(|_| eval_query_points(pts, st.cancel, &mut noop)) {
                Ok(grid) => publish_clay_preview(&grid, DIT_PREVIEW_RES, BOUNDS, i + 1, st.progress),
                Err(e) if !super::sd_ffi::is_cancelled_err(&e) => {
                    eprintln!("[HY3D-PREVIEW] Skipping DiT step {} clay preview: {}", i + 1, e);
                }
                Err(_) => {}
            }
        }
        !st.cancel.load(Ordering::Relaxed)
    }))
    .unwrap_or(false)
}

pub fn generate_3d(
    req: &Hy3dReq,
    progress: &Arc<Mutex<LiveProgress>>,
    cancel: &AtomicBool,
) -> Result<Hy3dResult, String> {
    let mut tm = StageTimer::new();
    check_cancel(cancel)?;
    report_progress(progress, 0.0, "Reading image");
    let dino = model_path(&req.model_dir, DINO_FILE)?;
    let dit = model_path(&req.model_dir, DIT_FILE)?;
    let vae = model_path(&req.model_dir, VAE_FILE)?;
    check_cancel(cancel)?;

    // 1. DINOv2-giant conditioning (0.00 - 0.12)
    let img_f32 = prep_dinov2_input(&req.image, DINO_SIZE as u32, 0.85);
    tm.mark("image prep");
    report_progress(progress, 0.03, "Reading image");
    let mut cond = vec![0.0f32; COND_TOKENS * COND_DIM];
    LOADED.store(true, Ordering::Relaxed);
    let tokens = unsafe {
        polysprite_hy3d_dino(dino.as_ptr(), img_f32.as_ptr(), DINO_SIZE as c_int, cond.as_mut_ptr(), cond.len())
    };
    release_after_stage(req.keep_sessions, polysprite_hy3d_dino_unload);
    if tokens != COND_TOKENS as c_int {
        return Err(native_err("DINOv2"));
    }
    tm.mark("dinov2");
    report_progress(progress, 0.12, "Forming shape");
    check_cancel(cancel)?;

    // 2. Turbo DiT, rectified-flow Euler steps (0.12 - 0.42)
    let mut x = seeded_randn(req.seed, LATENT_TOKENS * 64);
    let sigmas: Vec<f32> = if req.steps == 5 {
        vec![0.0, 199.0 / 999.0, 399.0 / 999.0, 599.0 / 999.0, 799.0 / 999.0, 1.0]
    } else {
        let st = req.steps.max(1);
        (0..=st).map(|i| i as f32 / st as f32).collect()
    };
    // GPUs that keep the models resident also show a 24^3 clay preview after each step.
    let steps = DitSteps {
        sigmas: &sigmas,
        progress,
        cancel,
        preview: req.keep_sessions.then(|| (vae.clone(), build_uniform_grid_points(DIT_PREVIEW_RES, BOUNDS))),
    };
    let rc = unsafe {
        polysprite_hy3d_dit_sample(
            dit.as_ptr(),
            x.as_mut_ptr(),
            LATENT_TOKENS as c_int,
            cond.as_ptr(),
            COND_TOKENS as c_int,
            sigmas.as_ptr(),
            (sigmas.len() - 1) as c_int,
            5.0,
            Some(on_dit_step),
            &steps as *const DitSteps as *mut c_void,
        )
    };
    release_after_stage(req.keep_sessions, polysprite_hy3d_dit_unload);
    match rc {
        0 => {}
        1 => return Err(CANCELLED_ERR_MARKER.to_string()),
        _ => return Err(native_err("DiT")),
    }
    if let Ok(mut g) = progress.lock() {
        g.step = 0;
        g.total = 0;
    }
    tm.mark("dit steps");
    check_cancel(cancel)?;

    if let Some(ref lp) = req.out_latent_bin {
        let bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
        if let Some(parent) = lp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(lp, &bytes);
    }

    let (res, _) = decode_latent_to_glb(
        &req.model_dir,
        x,
        req.octree,
        req.keep_sessions,
        &req.out_glb,
        &[],
        progress,
        cancel,
        DecodeProgressRange::GENERATE,
        true,
    )?;
    Ok(res)
}

pub fn remesh_3d_with_cuts(
    req: &Hy3dRemeshReq,
    cuts_raw: &[KnifeCutRaw],
    progress: &Arc<Mutex<LiveProgress>>,
    cancel: &AtomicBool,
) -> Result<(Hy3dResult, usize), String> {
    check_cancel(cancel)?;
    let raw = std::fs::read(&req.latent_bin)
        .map_err(|e| format!("read latent {}: {}", req.latent_bin.display(), e))?;
    if raw.len() % (64 * 4) != 0 {
        return Err("Invalid latent binary length".into());
    }
    let latents: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    decode_latent_to_glb(
        &req.model_dir,
        latents,
        req.octree,
        req.keep_sessions,
        &req.out_glb,
        cuts_raw,
        progress,
        cancel,
        DecodeProgressRange::REMESH,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere_sdf_grid(res: usize, bounds: f32, radius: f32) -> Vec<f32> {
        let mut grid = vec![0.0f32; res * res * res];
        let step = (2.0 * bounds) / ((res - 1) as f32);
        for x in 0..res {
            let fx = -bounds + x as f32 * step;
            for y in 0..res {
                let fy = -bounds + y as f32 * step;
                for z in 0..res {
                    let fz = -bounds + z as f32 * step;
                    let d = (fx * fx + fy * fy + fz * fz).sqrt();
                    // HY3D SDF convention: positive inside, negative outside.
                    grid[(x * res + y) * res + z] = radius - d;
                }
            }
        }
        grid
    }

    #[test]
    fn progress_ranges_and_live_progress_are_monotonic() {
        for levels_len in [1usize, 2, 3, 4] {
            let ranges = octree_level_ranges(levels_len, 0.45, 0.92);
            assert_eq!(ranges.len(), levels_len);
            assert!((ranges[0].0 - 0.45).abs() < 1e-9);
            assert!((ranges[levels_len - 1].1 - 0.92).abs() < 1e-9);
            for i in 0..levels_len {
                assert!(ranges[i].1 > ranges[i].0, "level {} must have positive span", i);
                if i > 0 {
                    assert!((ranges[i].0 - ranges[i - 1].1).abs() < 1e-9);
                    assert!(
                        (ranges[i].1 - ranges[i].0) > (ranges[i - 1].1 - ranges[i - 1].0),
                        "finer level {} should receive a larger slice than level {}",
                        i,
                        i - 1
                    );
                }
            }
        }

        let prog = Arc::new(Mutex::new(LiveProgress::default()));
        prog.lock().unwrap().begin("generate_highpoly", 0);

        let mut prev = -1.0f64;
        let samples = [
            (0.00, "Reading image"),
            (0.03, "Reading image"),
            (0.12, "Reading image"),
            (0.12, "Forming shape"),
            (0.18, "Forming shape"),
            (0.42, "Forming shape"),
            (0.45, "Preparing detail"),
            (0.49, "Sculpting detail"),
            (0.47, "Sculpting detail"), // regression must be clamped by LiveProgress::set_fraction
            (0.62, "Sculpting detail"),
            (0.92, "Extracting mesh"),
            (0.97, "Extracting mesh"),
            (1.00, "Extracting mesh"),
        ];
        for (f, detail) in samples {
            report_progress(&prog, f, detail);
            let cur = prog.lock().unwrap().fraction;
            assert!(cur >= prev, "fraction regressed from {} to {}", prev, cur);
            assert!((0.0..=1.0).contains(&cur));
            prev = cur;
        }
        assert!((prev - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cancel_flag_short_circuits_generate_and_remesh() {
        let cancel = AtomicBool::new(true);
        assert!(super::super::sd_ffi::is_cancelled_err(
            &check_cancel(&cancel).unwrap_err()
        ));

        let prog = Arc::new(Mutex::new(LiveProgress::default()));
        prog.lock().unwrap().begin("generate_highpoly", 0);

        let gen_req = Hy3dReq {
            model_dir: PathBuf::from("nonexistent_model_dir"),
            image: DynamicImage::new_rgb8(8, 8),
            out_glb: PathBuf::from("nonexistent_out.glb"),
            out_latent_bin: None,
            octree: 256,
            steps: 5,
            seed: 42,
            keep_sessions: false,
        };
        let err = generate_3d(&gen_req, &prog, &cancel).err().expect("should cancel");
        assert!(super::super::sd_ffi::is_cancelled_err(&err), "got: {}", err);

        let remesh_req = Hy3dRemeshReq {
            model_dir: PathBuf::from("nonexistent_model_dir"),
            latent_bin: PathBuf::from("nonexistent_latent.bin"),
            out_glb: PathBuf::from("nonexistent_out.glb"),
            octree: 256,
            keep_sessions: false,
        };
        let err = remesh_3d_with_cuts(&remesh_req, &[], &prog, &cancel).err().expect("should cancel");
        assert!(super::super::sd_ffi::is_cancelled_err(&err), "got: {}", err);
    }

    #[test]
    fn coarse_grid_renders_6_view_clay_strip_and_empty_grid_is_nonfatal() {
        let grid = sphere_sdf_grid(24, 1.01, 0.55);
        let face_px = 64u32;
        let png = render_grid_clay_preview_png(&grid, 24, 1.01, face_px).expect("clay preview PNG");
        let img = image::load_from_memory(&png).expect("decode PNG").to_rgb8();
        assert_eq!(img.width(), face_px);
        assert_eq!(img.height(), face_px * 6);

        let bg = image::Rgb(polysprite_kernels::preview3d::BG);
        for face in 0..6u32 {
            let cy = face * face_px + face_px / 2;
            let cx = face_px / 2;
            let px = *img.get_pixel(cx, cy);
            assert_ne!(px, bg, "face {} center should show clay sphere, not BG", face);
        }

        // Publishing into LiveProgress exposes base64 PNG via preview_json().
        let prog = Arc::new(Mutex::new(LiveProgress::default()));
        prog.lock().unwrap().begin("generate_highpoly", 0);
        publish_clay_preview(&grid, 24, 1.01, 1, &prog);
        let pj = prog.lock().unwrap().preview_json();
        assert_eq!(pj["step"], 1);
        assert!(pj["image_b64"].as_str().map(|s| !s.is_empty()).unwrap_or(false));

        // Empty (all-negative) grid must not panic or overwrite the existing preview.
        let empty = vec![-1.0f32; 8 * 8 * 8];
        publish_clay_preview(&empty, 8, 1.01, 2, &prog);
        let pj2 = prog.lock().unwrap().preview_json();
        assert_eq!(pj2["step"], 1, "failed preview should leave previous preview intact");
    }

    #[test]
    fn hierarchical_extract_32_start_matches_64_start_and_handles_192() {
        // Synthetic character-like SDF: torso sphere + thin horizontal arm cylinder (positive inside).
        let eval_sdf = |pts: &[f32], on_chunk: &mut dyn FnMut(usize, usize)| -> Result<Vec<f32>, String> {
            let n = pts.len() / 3;
            let mut out = Vec::with_capacity(n);
            for c in pts.chunks_exact(3) {
                let (x, y, z) = (c[0], c[1], c[2]);
                let torso = 0.42 - (x * x + y * y + z * z).sqrt();
                // Thin arm extending along +X/-X (radius 0.12, length [-0.75, 0.75], centered at y=0.15)
                let arm_dx = (x.abs() - 0.75).max(0.0);
                let arm_r = ((y - 0.15).powi(2) + z * z).sqrt();
                let arm = 0.12 - (arm_dx * arm_dx + arm_r * arm_r).sqrt();
                out.push(torso.max(arm));
            }
            on_chunk(1, 1);
            Ok(out)
        };

        let signed_vol6 = |verts: &[[f32; 3]]| -> f64 {
            verts
                .chunks_exact(3)
                .map(|tri| {
                    let (a, b, c) = (tri[0], tri[1], tri[2]);
                    a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
                        + a[1] as f64 * (b[2] as f64 * c[0] as f64 - b[0] as f64 * c[2] as f64)
                        + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64)
                })
                .sum::<f64>()
                .abs()
        };

        let bounds = 1.01f32;
        let cancel = AtomicBool::new(false);

        let prog_32 = Arc::new(Mutex::new(LiveProgress::default()));
        prog_32.lock().unwrap().begin("generate_highpoly", 0);
        let mut pts_32 = 0usize;
        let grid_32 = hierarchical_extract_with(
            octree_levels_for(256),
            bounds,
            &prog_32,
            &cancel,
            0.45,
            0.92,
            false,
            |pts, cb| {
                pts_32 += pts.len() / 3;
                eval_sdf(pts, cb)
            },
        )
        .unwrap();

        let prog_64 = Arc::new(Mutex::new(LiveProgress::default()));
        prog_64.lock().unwrap().begin("generate_highpoly", 0);
        let mut pts_64 = 0usize;
        let grid_64 = hierarchical_extract_with(
            &[64, 128, 256],
            bounds,
            &prog_64,
            &cancel,
            0.45,
            0.92,
            false,
            |pts, cb| {
                pts_64 += pts.len() / 3;
                eval_sdf(pts, cb)
            },
        )
        .unwrap();

        // Starting at 32 evaluates strictly fewer points overall while producing the exact same surface.
        assert!(pts_32 < pts_64, "32-start ({}) should query fewer points than 64-start ({})", pts_32, pts_64);
        assert_eq!(grid_32.len(), grid_64.len());

        let verts_32 = polysprite_kernels::isosurface::marching_cubes_soup(&grid_32, 256, bounds);
        let verts_64 = polysprite_kernels::isosurface::marching_cubes_soup(&grid_64, 256, bounds);
        assert!(!verts_32.is_empty());
        assert_eq!(verts_32.len(), verts_64.len(), "triangle count must match losslessly");
        let vol_32 = signed_vol6(&verts_32);
        let vol_64 = signed_vol6(&verts_64);
        assert!(
            (vol_32 - vol_64).abs() <= 1e-6 * vol_64.max(1.0),
            "volume mismatch: {} vs {}",
            vol_32,
            vol_64
        );

        // 192^3 path (24 -> 48 -> 96 -> 192) also extracts cleanly and emits 24^3, 48^3 & 96^3 previews.
        let prog_192 = Arc::new(Mutex::new(LiveProgress::default()));
        prog_192.lock().unwrap().accept("mesh");
        prog_192.lock().unwrap().begin("generate_highpoly", 0);
        let grid_192 = hierarchical_extract_with(
            octree_levels_for(192),
            bounds,
            &prog_192,
            &cancel,
            0.45,
            0.92,
            true,
            eval_sdf,
        )
        .unwrap();
        assert_eq!(grid_192.len(), 192 * 192 * 192);
        let pj = prog_192.lock().unwrap().preview_json();
        assert_eq!(pj["step"], 96, "24/48/96 should publish resolution-keyed preview steps ending at 96");
        assert_eq!(pj["stage"], "generate_highpoly");
        assert_eq!(pj["job_id"], "mesh");
        assert!(pj["image_b64"].as_str().map(|s| !s.is_empty()).unwrap_or(false));

        // finish_keep_preview keeps the final clay strip visible through CPU process_lowpoly;
        // it stays the mesh job's own, and the next request clears it.
        prog_192.lock().unwrap().finish_keep_preview();
        let pj_kept = prog_192.lock().unwrap().preview_json();
        assert_eq!(pj_kept["step"], 96);
        assert_eq!(pj_kept["job_id"], "mesh");
        assert!(pj_kept["image_b64"].as_str().map(|s| !s.is_empty()).unwrap_or(false));

        prog_192.lock().unwrap().accept("paint");
        let pj_next = prog_192.lock().unwrap().preview_json();
        assert_eq!(pj_next["job_id"], "paint");
        assert!(pj_next["image_b64"].is_null());
    }
}
