//! Non-destructive 3D Paint Layer & Wiggle Carry-Over.
//!
//! Stores manual 3D brush strokes (including binary alpha-cutout erasures) as 3D surface
//! samples (`paint_layer.npz`) relative to the projection (`paint_base.png`) so touch-ups
//! survive knife cuts, re-decimation, re-bakes, and atlas resizes without resampling drift.

pub use super::paint_follow::follow_positions;

use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{imageops::FilterType, DynamicImage, ImageFormat, RgbImage, Rgba, RgbaImage};

use super::glb_patch::{apply_glb_edits, read_base_texture_png, read_surface, GlbSurface};
use super::npz_io::{npy_from_bool, npy_from_f32, npy_from_u8, read_npz_bytes};

pub const PAINT_LAYER_FILE: &str = "paint_layer.npz";
pub const PAINT_BASE_FILE: &str = "paint_base.png";
pub const DIFF_TOL: i16 = 3;
pub const ALPHA_CUT: u8 = 128;
pub const MATCH_RADIUS: f32 = 1.5;
pub const MIN_NORMAL_DOT: f32 = 0.3;

#[derive(Clone, Debug, Default)]
pub struct PaintLayer {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub rgb: Vec<[u8; 3]>,
    pub size: Vec<f32>,
    pub paint: Vec<bool>,
    pub alpha: Vec<u8>, // 255 opaque, 0 transparent
}

pub fn paint_layer_path(outfit_dir: &Path) -> PathBuf {
    outfit_dir.join(PAINT_LAYER_FILE)
}

pub fn paint_base_path(outfit_dir: &Path) -> PathBuf {
    outfit_dir.join(PAINT_BASE_FILE)
}

pub fn paint_count(layer: Option<&PaintLayer>) -> usize {
    layer.map(|l| l.paint.iter().filter(|&&b| b).count()).unwrap_or(0)
}

// --------------------------------------------------------------------------------------
// Simple 3D spatial hash grid for fast k-NN & radius queries
// --------------------------------------------------------------------------------------

struct SpatialGrid3D {
    inv_cell: f32,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialGrid3D {
    fn build(pts: &[[f32; 3]], cell_size: f32) -> Self {
        let inv_cell = 1.0 / cell_size.max(1e-4);
        let mut cells: HashMap<(i32, i32, i32), Vec<usize>> =
            HashMap::with_capacity(pts.len() / 2 + 16);
        for (i, p) in pts.iter().enumerate() {
            let key = (
                (p[0] * inv_cell).floor() as i32,
                (p[1] * inv_cell).floor() as i32,
                (p[2] * inv_cell).floor() as i32,
            );
            cells.entry(key).or_default().push(i);
        }
        Self { inv_cell, cells }
    }

    fn query_within_sorted(
        &self,
        pts: &[[f32; 3]],
        q: [f32; 3],
        max_dist: f32,
        k: usize,
        out: &mut Vec<(f32, usize)>,
    ) {
        out.clear();
        let r2 = max_dist * max_dist;
        let x0 = ((q[0] - max_dist) * self.inv_cell).floor() as i32;
        let x1 = ((q[0] + max_dist) * self.inv_cell).floor() as i32;
        let y0 = ((q[1] - max_dist) * self.inv_cell).floor() as i32;
        let y1 = ((q[1] + max_dist) * self.inv_cell).floor() as i32;
        let z0 = ((q[2] - max_dist) * self.inv_cell).floor() as i32;
        let z1 = ((q[2] + max_dist) * self.inv_cell).floor() as i32;
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                for cz in z0..=z1 {
                    if let Some(bucket) = self.cells.get(&(cx, cy, cz)) {
                        for &idx in bucket {
                            let p = pts[idx];
                            let dx = p[0] - q[0];
                            let dy = p[1] - q[1];
                            let dz = p[2] - q[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 <= r2 {
                                out.push((d2, idx));
                            }
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        if out.len() > k {
            out.truncate(k);
        }
    }

    fn nearest_unbounded(&self, pts: &[[f32; 3]], q: [f32; 3]) -> (f32, usize) {
        let cx = (q[0] * self.inv_cell).floor() as i32;
        let cy = (q[1] * self.inv_cell).floor() as i32;
        let cz = (q[2] * self.inv_cell).floor() as i32;
        let mut best_d2 = f32::INFINITY;
        let mut best_i = 0usize;
        for ring in 0..=4i32 {
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if ring > 0 && dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &idx in bucket {
                                let p = pts[idx];
                                let d2 = (p[0] - q[0]).powi(2)
                                    + (p[1] - q[1]).powi(2)
                                    + (p[2] - q[2]).powi(2);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_i = idx;
                                }
                            }
                        }
                    }
                }
            }
            if best_d2.is_finite() && best_d2 <= ((ring as f32) / self.inv_cell).powi(2) {
                return (best_d2.sqrt(), best_i);
            }
        }
        if best_d2.is_finite() {
            return (best_d2.sqrt(), best_i);
        }
        // Fallback linear scan if far away from all points
        for (i, p) in pts.iter().enumerate() {
            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        (best_d2.sqrt(), best_i)
    }
}

// --------------------------------------------------------------------------------------
// UV-space texel rasterization (`paintlayer.rasterize_texels`)
// --------------------------------------------------------------------------------------

pub struct TexelRaster {
    pub w: usize,
    pub h: usize,
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub size: Vec<f32>,
    pub valid: Vec<bool>,
}

pub fn rasterize_texels(surf: &GlbSurface, w: usize, h: usize) -> TexelRaster {
    let n = w * h;
    let mut out_p = vec![[0.0f32; 3]; n];
    let mut out_n = vec![[0.0f32; 3]; n];
    let mut out_s = vec![0.0f32; n];
    let mut valid = vec![false; n];
    if surf.faces.is_empty() || w == 0 || h == 0 {
        return TexelRaster { w, h, pos: out_p, nrm: out_n, size: out_s, valid };
    }
    let wf = w as f64;
    let hf = h as f64;

    for &[i0, i1, i2] in &surf.faces {
        if i0 >= surf.positions.len() || i1 >= surf.positions.len() || i2 >= surf.positions.len() {
            continue;
        }
        let u0 = surf.uvs[i0];
        let u1 = surf.uvs[i1];
        let u2 = surf.uvs[i2];
        let x0 = u0[0] as f64 * wf - 0.5;
        let y0 = u0[1] as f64 * hf - 0.5;
        let x1 = u1[0] as f64 * wf - 0.5;
        let y1 = u1[1] as f64 * hf - 0.5;
        let x2 = u2[0] as f64 * wf - 0.5;
        let y2 = u2[1] as f64 * hf - 0.5;
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
            continue;
        }
        let den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if den.abs() < 1e-12 {
            continue;
        }
        let xmin = (x0.min(x1).min(x2).ceil() as isize).max(0) as usize;
        let xmax = (x0.max(x1).max(x2).floor() as isize).min(w as isize - 1);
        let ymin = (y0.min(y1).min(y2).ceil() as isize).max(0) as usize;
        let ymax = (y0.max(y1).max(y2).floor() as isize).min(h as isize - 1);
        if xmax < xmin as isize || ymax < ymin as isize {
            continue;
        }
        let a3 = surf.positions[i0];
        let b3 = surf.positions[i1];
        let c3 = surf.positions[i2];
        let e1 = [b3[0] as f64 - a3[0] as f64, b3[1] as f64 - a3[1] as f64, b3[2] as f64 - a3[2] as f64];
        let e2 = [c3[0] as f64 - a3[0] as f64, c3[1] as f64 - a3[1] as f64, c3[2] as f64 - a3[2] as f64];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let cr_len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-20);
        let fnrm = [(cr[0] / cr_len) as f32, (cr[1] / cr_len) as f32, (cr[2] / cr_len) as f32];
        let area3 = 0.5 * cr_len;
        let uv_area = 0.5 * den.abs();
        let texel_sz = (area3 / uv_area.max(1e-12)).sqrt() as f32;
        let inv_den = 1.0 / den;

        for gy in ymin..=(ymax as usize) {
            let fy = gy as f64;
            for gx in xmin..=(xmax as usize) {
                let fx = gx as f64;
                let w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * inv_den;
                let w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * inv_den;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                    let idx = gy * w + gx;
                    out_p[idx] = [
                        (w0 * a3[0] as f64 + w1 * b3[0] as f64 + w2 * c3[0] as f64) as f32,
                        (w0 * a3[1] as f64 + w1 * b3[1] as f64 + w2 * c3[1] as f64) as f32,
                        (w0 * a3[2] as f64 + w1 * b3[2] as f64 + w2 * c3[2] as f64) as f32,
                    ];
                    out_n[idx] = fnrm;
                    out_s[idx] = texel_sz;
                    valid[idx] = true;
                }
            }
        }
    }
    TexelRaster { w, h, pos: out_p, nrm: out_n, size: out_s, valid }
}

fn match_samples(tex: &TexelRaster, layer: &PaintLayer) -> Vec<i64> {
    let n = tex.w * tex.h;
    let mut idx_map = vec![-1i64; n];
    if layer.pos.is_empty() || !tex.valid.iter().any(|&v| v) {
        return idx_map;
    }
    let max_size = layer
        .size
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(1e-4);
    let max_rad = max_size * MATCH_RADIUS;
    let grid = SpatialGrid3D::build(&layer.pos, max_rad.max(0.005));
    let mut cands = Vec::with_capacity(16);

    for i in 0..n {
        if !tex.valid[i] {
            continue;
        }
        grid.query_within_sorted(&layer.pos, tex.pos[i], max_rad, 6, &mut cands);
        let qn = tex.nrm[i];
        for &(d2, ci) in &cands {
            let max_d = layer.size[ci] * MATCH_RADIUS;
            if d2 <= max_d * max_d {
                let ln = layer.nrm[ci];
                let dot = qn[0] * ln[0] + qn[1] * ln[1] + qn[2] * ln[2];
                if dot >= MIN_NORMAL_DOT {
                    idx_map[i] = ci as i64;
                    break;
                }
            }
        }
    }
    idx_map
}

fn dilate_into_gutter(rgba: &mut RgbaImage, painted: &[bool], valid: &[bool], iters: usize) {
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let mut filled = painted.to_vec();
    let mut next_filled = filled.clone();
    let mut next_px = rgba.clone();

    for _ in 0..iters {
        let mut any = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if filled[idx] || valid[idx] {
                    continue;
                }
                for (dy, dx) in [(0isize, 1isize), (0, -1), (1, 0), (-1, 0)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let ni = ny as usize * w + nx as usize;
                        if filled[ni] {
                            next_px.put_pixel(x as u32, y as u32, *rgba.get_pixel(nx as u32, ny as u32));
                            next_filled[idx] = true;
                            any = true;
                            break;
                        }
                    }
                }
            }
        }
        if !any {
            break;
        }
        *rgba = next_px.clone();
        filled.copy_from_slice(&next_filled);
    }
}

/// Apply 3D paint layer on top of a fresh projection atlas (`paintlayer.apply_layer`).
pub fn apply_layer(
    base_img: &DynamicImage,
    surf: &GlbSurface,
    layer: &PaintLayer,
) -> (DynamicImage, usize) {
    if paint_count(Some(layer)) == 0 {
        return (base_img.clone(), 0);
    }
    let (w, h) = (base_img.width() as usize, base_img.height() as usize);
    let tex = rasterize_texels(surf, w, h);
    let idx_map = match_samples(&tex, layer);
    let mut rgba = base_img.to_rgba8();
    for p in rgba.pixels_mut() {
        p[3] = if p[3] >= ALPHA_CUT { 255 } else { 0 };
    }
    let mut painted = vec![false; w * h];
    let mut n_painted = 0usize;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let si = idx_map[idx];
            if si >= 0 && layer.paint[si as usize] {
                let su = si as usize;
                let a = layer.alpha.get(su).copied().unwrap_or(255);
                let px = rgba.get_pixel_mut(x as u32, y as u32);
                if a >= ALPHA_CUT {
                    let c = layer.rgb[su];
                    *px = Rgba([c[0], c[1], c[2], 255]);
                } else {
                    px[3] = 0;
                }
                painted[idx] = true;
                n_painted += 1;
            }
        }
    }
    dilate_into_gutter(&mut rgba, &painted, &tex.valid, 2);
    let any_clear = rgba.pixels().any(|p| p[3] < ALPHA_CUT);
    if any_clear {
        (DynamicImage::ImageRgba8(rgba), n_painted)
    } else {
        (DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba).to_rgb8()), n_painted)
    }
}

/// Extract updated 3D paint layer from a saved texture vs `base_img` (`paintlayer.extract_layer`).
pub fn extract_layer(
    painted_img: &DynamicImage,
    base_img: &RgbImage,
    surf: &GlbSurface,
    prev_layer: Option<&PaintLayer>,
) -> PaintLayer {
    let empty = PaintLayer::default();
    let prev = prev_layer.unwrap_or(&empty);
    let (w, h) = (base_img.width() as usize, base_img.height() as usize);
    let n = w * h;
    let s_rgba = if painted_img.width() as usize != w || painted_img.height() as usize != h {
        painted_img
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_rgba8()
    } else {
        painted_img.to_rgba8()
    };
    let s_raw = s_rgba.as_raw();
    let b_raw = base_img.as_raw();

    let tex = rasterize_texels(surf, w, h);
    let idx_map = match_samples(&tex, prev);
    let n_prev = prev.pos.len();

    let mut edited = vec![false; n];
    let mut differs = vec![false; n];
    let mut painted_now = vec![false; n];
    let mut any_edited = false;

    for i in 0..n {
        if !tex.valid[i] {
            continue;
        }
        let sr = s_raw[i * 4] as i16;
        let sg = s_raw[i * 4 + 1] as i16;
        let sb = s_raw[i * 4 + 2] as i16;
        let s_op = s_raw[i * 4 + 3] >= ALPHA_CUT;

        let br = b_raw[i * 3] as i16;
        let bg = b_raw[i * 3 + 1] as i16;
        let bb = b_raw[i * 3 + 2] as i16;

        let (lr, lg, lb, l_op) = if idx_map[i] >= 0 && prev.paint[idx_map[i] as usize] {
            let su = idx_map[i] as usize;
            painted_now[i] = true;
            let c = prev.rgb[su];
            let a = prev.alpha.get(su).copied().unwrap_or(255) >= ALPHA_CUT;
            (c[0] as i16, c[1] as i16, c[2] as i16, a)
        } else {
            (br, bg, bb, true)
        };

        let rgb_edit = (sr - lr).abs().max((sg - lg).abs()).max((sb - lb).abs()) > DIFF_TOL;
        if (s_op != l_op) || (s_op && l_op && rgb_edit) {
            edited[i] = true;
            any_edited = true;
        }
        let rgb_diff = (sr - br).abs().max((sg - bg).abs()).max((sb - bb).abs()) > DIFF_TOL;
        if !s_op || rgb_diff {
            differs[i] = true;
        }
    }

    let mut keep = vec![true; n_prev];
    if n_prev > 0 && any_edited {
        for i in 0..n {
            if edited[i] && idx_map[i] >= 0 {
                keep[idx_map[i] as usize] = false;
            }
        }
        // Build valid texel list & spatial grid for owner-texel invalidation
        let mut valid_idx = Vec::new();
        let mut tpos = Vec::new();
        let mut max_ts = 0.005f32;
        for i in 0..n {
            if tex.valid[i] {
                valid_idx.push(i);
                tpos.push(tex.pos[i]);
                if tex.size[i] > max_ts {
                    max_ts = tex.size[i];
                }
            }
        }
        let max_ps = prev.size.iter().copied().fold(0.0f32, f32::max);
        let search_r = max_ts.max(max_ps) * 1.5;
        let tgrid = SpatialGrid3D::build(&tpos, search_r.max(0.005));

        let mut edit_pts = Vec::new();
        for i in 0..n {
            if edited[i] {
                edit_pts.push(tex.pos[i]);
            }
        }
        let egrid = SpatialGrid3D::build(&edit_pts, (max_ts * 1.6).max(0.005));
        let mut near_edit = vec![false; valid_idx.len()];
        let mut ecands = Vec::new();
        for (vi, &ti) in valid_idx.iter().enumerate() {
            let rad = tex.size[ti] * 1.6;
            egrid.query_within_sorted(&edit_pts, tex.pos[ti], rad, 1, &mut ecands);
            if !ecands.is_empty() {
                near_edit[vi] = true;
            }
        }

        let mut cands = Vec::with_capacity(8);
        for s_idx in 0..n_prev {
            if !keep[s_idx] {
                continue;
            }
            let rad = max_ts.max(prev.size[s_idx]) * 1.5;
            tgrid.query_within_sorted(&tpos, prev.pos[s_idx], rad, 4, &mut cands);
            let pn = prev.nrm[s_idx];
            let mut owner: Option<usize> = None;
            for &(d2, vi) in &cands {
                let ti = valid_idx[vi];
                let tn = tex.nrm[ti];
                let dot = tn[0] * pn[0] + tn[1] * pn[1] + tn[2] * pn[2];
                let lim = tex.size[ti].max(prev.size[s_idx]) * 1.5;
                if dot >= MIN_NORMAL_DOT && d2 <= lim * lim {
                    owner = Some(vi);
                    break;
                }
            }
            if let Some(vi) = owner {
                let ti = valid_idx[vi];
                if edited[ti] || (prev.paint[s_idx] && near_edit[vi] && !painted_now[ti]) {
                    keep[s_idx] = false;
                }
            }
        }
    }

    let mut new_paint = vec![false; n];
    let mut new_proj = vec![false; n];
    let mut any_new_paint = false;
    let mut new_paint_pts = Vec::new();

    for i in 0..n {
        if !tex.valid[i] {
            continue;
        }
        let orphan = !edited[i] && idx_map[i] >= 0 && !keep[idx_map[i] as usize];
        if edited[i] || orphan {
            if differs[i] {
                new_paint[i] = true;
                any_new_paint = true;
                new_paint_pts.push(tex.pos[i]);
            } else {
                new_proj[i] = true;
            }
        }
    }

    if any_new_paint {
        let max_ts = tex.size.iter().copied().fold(0.0f32, f32::max).max(0.005);
        let pgrid = SpatialGrid3D::build(&new_paint_pts, max_ts * 1.6);
        let mut cands = Vec::with_capacity(4);
        for i in 0..n {
            if tex.valid[i] && !differs[i] && !new_proj[i] {
                let rad = tex.size[i] * 1.6;
                pgrid.query_within_sorted(&new_paint_pts, tex.pos[i], rad, 1, &mut cands);
                if !cands.is_empty() {
                    new_proj[i] = true;
                }
            }
        }
    }

    let kept_any_paint = (0..n_prev).any(|i| keep[i] && prev.paint[i]);
    if !any_new_paint && !kept_any_paint {
        return PaintLayer::default();
    }

    let mut out = PaintLayer::default();
    for i in 0..n_prev {
        if keep[i] {
            out.pos.push(prev.pos[i]);
            out.nrm.push(prev.nrm[i]);
            out.rgb.push(prev.rgb[i]);
            out.size.push(prev.size[i]);
            out.paint.push(prev.paint[i]);
            out.alpha.push(prev.alpha.get(i).copied().unwrap_or(255));
        }
    }
    for i in 0..n {
        if new_paint[i] || new_proj[i] {
            let s_op = s_raw[i * 4 + 3] >= ALPHA_CUT;
            let rgb = if s_op {
                [s_raw[i * 4], s_raw[i * 4 + 1], s_raw[i * 4 + 2]]
            } else {
                [b_raw[i * 3], b_raw[i * 3 + 1], b_raw[i * 3 + 2]]
            };
            out.pos.push(tex.pos[i]);
            out.nrm.push(tex.nrm[i]);
            out.rgb.push(rgb);
            out.size.push(tex.size[i]);
            out.paint.push(new_paint[i]);
            out.alpha.push(if s_op { 255 } else { 0 });
        }
    }
    out
}

/// Transform stored paint samples by 4×4 `mat` when mesh is re-aligned (`paintlayer.transform_layer`).
pub fn transform_layer(layer: &PaintLayer, mat: &[f64; 16]) -> PaintLayer {
    if layer.pos.is_empty() {
        return layer.clone();
    }
    let a = mat[0]; let b = mat[1]; let c = mat[2];
    let d = mat[4]; let e = mat[5]; let f = mat[6];
    let g = mat[8]; let h = mat[9]; let i = mat[10];
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    let scale = if det.abs() > 1e-18 { det.abs().cbrt() as f32 } else { 1.0 };
    let inv = if det.abs() > 1e-18 { 1.0 / det } else { 1.0 };
    let nrm_m = [
        c00 * inv, c01 * inv, c02 * inv,
        c10 * inv, c11 * inv, c12 * inv,
        c20 * inv, c21 * inv, c22 * inv,
    ];

    let pos: Vec<[f32; 3]> = layer
        .pos
        .iter()
        .map(|p| {
            let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
            [
                (mat[0] * x + mat[1] * y + mat[2] * z + mat[3]) as f32,
                (mat[4] * x + mat[5] * y + mat[6] * z + mat[7]) as f32,
                (mat[8] * x + mat[9] * y + mat[10] * z + mat[11]) as f32,
            ]
        })
        .collect();
    let nrm: Vec<[f32; 3]> = layer
        .nrm
        .iter()
        .map(|n| {
            let (x, y, z) = (n[0] as f64, n[1] as f64, n[2] as f64);
            let nx = nrm_m[0] * x + nrm_m[1] * y + nrm_m[2] * z;
            let ny = nrm_m[3] * x + nrm_m[4] * y + nrm_m[5] * z;
            let nz = nrm_m[6] * x + nrm_m[7] * y + nrm_m[8] * z;
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-20);
            [(nx / l) as f32, (ny / l) as f32, (nz / l) as f32]
        })
        .collect();
    let size: Vec<f32> = layer.size.iter().map(|&s| s * scale).collect();
    PaintLayer {
        pos,
        nrm,
        rgb: layer.rgb.clone(),
        size,
        paint: layer.paint.clone(),
        alpha: layer.alpha.clone(),
    }
}

/// Nearest-vertex `_WIGGLE` carry-over (`paintlayer.transfer_wiggle`).
pub fn transfer_wiggle(
    src_pos: &[[f32; 3]],
    src_wig: &[[f32; 3]],
    dst_pos: &[[f32; 3]],
) -> Vec<[f32; 3]> {
    if src_pos.is_empty() || src_wig.len() != src_pos.len() || dst_pos.is_empty() {
        return vec![[0.0, 0.0, 0.0]; dst_pos.len()];
    }
    nearest_vertex_indices(src_pos, dst_pos).into_iter().map(|i| src_wig[i]).collect()
}

/// Choose a source row for every sample, using the same grid and tie order as layer transfer.
pub fn nearest_vertex_indices(src_pos: &[[f32; 3]], dst_pos: &[[f32; 3]]) -> Vec<usize> {
    if src_pos.is_empty() || dst_pos.is_empty() {
        return Vec::new();
    }
    let (mut mn, mut mx) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in src_pos {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2))
        .sqrt()
        .max(0.01);
    let cell = (diag / (src_pos.len() as f32).cbrt().max(4.0)).max(0.005);
    let grid = SpatialGrid3D::build(src_pos, cell);
    dst_pos
        .iter()
        .map(|&q| grid.nearest_unbounded(src_pos, q).1)
        .collect()
}

/// Encode a `PaintLayer` into in-memory `.npz` bytes (same layout as `paint_layer.npz`).
pub fn layer_to_npz_bytes(layer: &PaintLayer) -> Result<Vec<u8>, crate::error::KernelError> {
    let n = layer.pos.len();
    let flat_pos: Vec<f32> = layer.pos.iter().flat_map(|p| *p).collect();
    let flat_nrm: Vec<f32> = layer.nrm.iter().flat_map(|p| *p).collect();
    let flat_rgb: Vec<u8> = layer.rgb.iter().flat_map(|p| *p).collect();
    super::npz_io::write_npz_bytes(
        &[
            ("pos", npy_from_f32(&flat_pos, &[n, 3])),
            ("nrm", npy_from_f32(&flat_nrm, &[n, 3])),
            ("rgb", npy_from_u8(&flat_rgb, &[n, 3])),
            ("size", npy_from_f32(&layer.size, &[n])),
            ("paint", npy_from_bool(&layer.paint, &[n])),
            ("alpha", npy_from_u8(&layer.alpha, &[n])),
        ],
        false,
    )
    .map_err(crate::error::KernelError::internal)
}

/// Save `paint_layer.npz` (`paintlayer.save_layer`).
pub fn save_layer(path: &Path, layer: &PaintLayer) -> Result<(), String> {
    let bytes = layer_to_npz_bytes(layer).map_err(|e| e.message)?;
    super::fsio::atomic_write_bytes(path, &bytes)
}

/// Load `paint_layer.npz` (`paintlayer.load_layer`).
pub fn load_layer(path: &Path) -> Option<PaintLayer> {
    if !path.is_file() {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    layer_from_npz_bytes(&bytes)
}

/// `load_layer` on the file's bytes (None when they aren't a paint layer).
pub fn layer_from_npz_bytes(bytes: &[u8]) -> Option<PaintLayer> {
    let map = read_npz_bytes(bytes).ok()?;
    let pf = map.get("pos")?.as_f32_vec().ok()?;
    let nf = map.get("nrm")?.as_f32_vec().ok()?;
    let ru = map.get("rgb")?.as_u8_vec().ok()?;
    let sz = map.get("size")?.as_f32_vec().ok()?;
    let n = sz.len();
    if pf.len() != n * 3 || nf.len() != n * 3 || ru.len() != n * 3 {
        return None;
    }
    let pos: Vec<[f32; 3]> = pf.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let nrm: Vec<[f32; 3]> = nf.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let rgb: Vec<[u8; 3]> = ru.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let paint = map
        .get("paint")
        .and_then(|a| a.as_bool_vec().ok())
        .filter(|v| v.len() == n)
        .unwrap_or_else(|| vec![true; n]);
    let alpha = map
        .get("alpha")
        .and_then(|a| a.as_u8_vec().ok())
        .filter(|v| v.len() == n)
        .map(|v| v.into_iter().map(|a| if a >= ALPHA_CUT { 255 } else { 0 }).collect())
        .unwrap_or_else(|| vec![255u8; n]);
    Some(PaintLayer {
        pos,
        nrm,
        rgb,
        size: sz,
        paint,
        alpha,
    })
}

/// The base atlas of a fresh projection (`final.glb`'s bytes) as RGB and as the `paint_base.png`
/// bytes saved; None when the GLB has no texture.
pub fn projection_base(glb: &[u8]) -> Result<Option<(RgbImage, Vec<u8>)>, String> {
    let Some(tex_png) = read_base_texture_png(glb)? else {
        return Ok(None);
    };
    let base_rgb = image::load_from_memory(&tex_png)
        .map_err(|e| format!("decode base atlas: {}", e))?
        .to_rgb8();
    let mut base_png = Vec::new();
    DynamicImage::ImageRgb8(base_rgb.clone())
        .write_to(&mut Cursor::new(&mut base_png), ImageFormat::Png)
        .map_err(|e| format!("encode paint_base: {}", e))?;
    Ok(Some((base_rgb, base_png)))
}

/// Finish a projected texture on data: the active face (`compose_expr` on the base
/// atlas) and the touch-ups (`layer`) put on the atlas, and the carried `_WIGGLE` weights. Returns
/// the new `final.glb` bytes, or None when nothing changes.
pub fn finish_projection_glb(
    glb: &[u8],
    base_rgb: RgbImage,
    layer: Option<&PaintLayer>,
    wiggle_snap: Option<(&[[f32; 3]], &[[f32; 3]])>,
    compose_expr: Option<&dyn Fn(&RgbImage) -> Option<RgbImage>>,
) -> Result<Option<Vec<u8>>, String> {
    let surf = read_surface(glb)?;
    let expr_composed = compose_expr.and_then(|f| f(&base_rgb));
    let shown_dyn = match &expr_composed {
        Some(im) => DynamicImage::ImageRgb8(im.clone()),
        None => DynamicImage::ImageRgb8(base_rgb),
    };

    let mut out_png: Option<Vec<u8>> = None;
    if paint_count(layer) > 0 {
        let (applied, _n) = apply_layer(&shown_dyn, &surf, layer.unwrap());
        let mut buf = Vec::new();
        applied
            .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .map_err(|e| format!("encode applied paint: {}", e))?;
        out_png = Some(buf);
    } else if expr_composed.is_some() {
        let mut buf = Vec::new();
        shown_dyn
            .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .map_err(|e| format!("encode expr atlas: {}", e))?;
        out_png = Some(buf);
    }

    let new_wig = if surf.wiggle.is_none() {
        wiggle_snap
            .filter(|_| !surf.positions.is_empty())
            .map(|(sp, sw)| transfer_wiggle(sp, sw, &surf.positions))
    } else {
        None
    };

    if out_png.is_some() || new_wig.is_some() {
        return apply_glb_edits(glb, out_png.as_deref(), None, new_wig.as_deref()).map(Some);
    }
    Ok(None)
}
