//! High-resolution-guided 4x -> 1x pixel-art downsampler, fringe cleanup,
//! and uniform pixel-grid scale detector.

use std::collections::VecDeque;

use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};

pub const DARK_INK_LUMA_CAP: u8 = 100;

/// Map UI `alpha_threshold` (`0.05..0.95`, default `0.60`) monotonically onto Stage 1's
/// center-weighted threshold (`0.04..0.92`, exact `0.48` at `0.60`).
pub fn scaled_center_threshold(alpha_threshold: f32) -> f32 {
    let t = alpha_threshold.clamp(0.05, 0.95);
    if t <= 0.60 {
        0.80 * t
    } else {
        0.48 + (t - 0.60) * (0.44 / 0.35)
    }
}

#[inline]
fn rgb_luma_u8(r: u8, g: u8, b: u8) -> u8 {
    (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
fn rgb_luma_f32(c: [u8; 3]) -> f32 {
    0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32
}

#[inline]
fn clamp_idx(v: isize, hi: usize) -> usize {
    v.clamp(0, hi.saturating_sub(1) as isize) as usize
}

/// 2x2 area downsample of a `(2*dw) x (2*dh)` u8 grid -> `(dw, dh)` u8.
fn area_downsample_2x_u8(src: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        let r0 = (y * 2) * w;
        let r1 = (y * 2 + 1).min(h - 1) * w;
        for x in 0..dw {
            let x0 = x * 2;
            let x1 = (x * 2 + 1).min(w - 1);
            let sum = src[r0 + x0] as u32
                + src[r0 + x1] as u32
                + src[r1 + x0] as u32
                + src[r1 + x1] as u32;
            out[y * dw + x] = ((sum + 2) / 4) as u8;
        }
    }
    (out, dw, dh)
}

/// 4x4 area downsample of `(4*gw) x (4*gh)` u8 grid -> `(gw, gh)` f32 in `[0, 1]`.
fn area_downsample_4x_f32(src: &[u8], w: usize, gw: usize, gh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; gw * gh];
    let inv = 1.0f32 / (16.0 * 255.0);
    for gy in 0..gh {
        for gx in 0..gw {
            let mut sum = 0u32;
            for dy in 0..4 {
                let row = (gy * 4 + dy) * w + gx * 4;
                sum += src[row] as u32
                    + src[row + 1] as u32
                    + src[row + 2] as u32
                    + src[row + 3] as u32;
            }
            out[gy * gw + gx] = sum as f32 * inv;
        }
    }
    out
}

/// 3x3 Sobel gradients (`gx`, `gy`) matching OpenCV `cv2.Sobel(..., ksize=3)` with replicate border.
fn sobel_3x3(src: &[u8], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = clamp_idx(y as isize - 1, h);
        let yp = clamp_idx(y as isize + 1, h);
        for x in 0..w {
            let xm = clamp_idx(x as isize - 1, w);
            let xp = clamp_idx(x as isize + 1, w);
            let tl = src[ym * w + xm] as f32;
            let tc = src[ym * w + x] as f32;
            let tr = src[ym * w + xp] as f32;
            let ml = src[y * w + xm] as f32;
            let mr = src[y * w + xp] as f32;
            let bl = src[yp * w + xm] as f32;
            let bc = src[yp * w + x] as f32;
            let br = src[yp * w + xp] as f32;
            gx[y * w + x] = (tr - tl) + 2.0 * (mr - ml) + (br - bl);
            gy[y * w + x] = (bl - tl) + 2.0 * (bc - tc) + (br - tr);
        }
    }
    (gx, gy)
}

/// Unnormalized 4x4 box sum sampled at `[1::2, 1::2]` (matches `cv2.boxFilter(..., (4,4), normalize=False)[1::2, 1::2]`).
fn box4_sum_stride2(src: &[f32], w2: usize, h2: usize, gw: usize, gh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; gw * gh];
    for gy in 0..gh {
        let cy = (gy * 2 + 1) as isize;
        for gx in 0..gw {
            let cx = (gx * 2 + 1) as isize;
            let mut sum = 0.0f32;
            // OpenCV default anchor (-1,-1) for size 4 is (1,1) -> offsets -1..=2
            for dy in -1isize..=2 {
                let yy = clamp_idx(cy + dy, h2);
                let row = yy * w2;
                for dx in -1isize..=2 {
                    let xx = clamp_idx(cx + dx, w2);
                    sum += src[row + xx];
                }
            }
            out[gy * gw + gx] = sum;
        }
    }
    out
}

/// 3x3 Gaussian blur with sigma=0.65 (matching `cv2.GaussianBlur(luma, (3, 3), 0.65)`).
fn gaussian_blur_3x3_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    // 1D weights for sigma=0.65: exp(-1/(2*0.4225)) = 0.30622
    let w1 = (-1.0f32 / (2.0 * 0.65 * 0.65)).exp();
    let norm = 1.0 / (1.0 + 2.0 * w1);
    let k0 = w1 * norm;
    let k1 = norm;

    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xm = clamp_idx(x as isize - 1, w);
            let xp = clamp_idx(x as isize + 1, w);
            tmp[row + x] = k0 * src[row + xm] as f32 + k1 * src[row + x] as f32 + k0 * src[row + xp] as f32;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let ym = clamp_idx(y as isize - 1, h);
        let yp = clamp_idx(y as isize + 1, h);
        for x in 0..w {
            let v = k0 * tmp[ym * w + x] + k1 * tmp[y * w + x] + k0 * tmp[yp * w + x];
            out[y * w + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn dilate_box_u8(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut mx = 0u8;
            for xx in x0..=x1 {
                mx = mx.max(src[row + xx]);
            }
            tmp[row + x] = mx;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut mx = 0u8;
            for yy in y0..=y1 {
                mx = mx.max(tmp[yy * w + x]);
            }
            out[y * w + x] = mx;
        }
    }
    out
}

fn erode_box_u8(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let mut tmp = vec![255u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut mn = 255u8;
            for xx in x0..=x1 {
                mn = mn.min(src[row + xx]);
            }
            tmp[row + x] = mn;
        }
    }
    let mut out = vec![255u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut mn = 255u8;
            for yy in y0..=y1 {
                mn = mn.min(tmp[yy * w + x]);
            }
            out[y * w + x] = mn;
        }
    }
    out
}

/// Morphological opening with 6x6 ellipse (`cv2.getStructuringElement(MORPH_ELLIPSE, (6, 6))`, anchor (3,3)).
fn morph_open_ellipse6(src: &[bool], w: usize, h: usize) -> Vec<bool> {
    // 6x6 ellipse kernel around (2,2)/(3,3): offsets in -2..=3 where normalized ellipse <= 1
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    for dy in -2isize..=3 {
        let fy = (dy as f32 - 0.5) / 2.8;
        for dx in -2isize..=3 {
            let fx = (dx as f32 - 0.5) / 2.8;
            if fx * fx + fy * fy <= 1.0 {
                offsets.push((dy, dx));
            }
        }
    }
    let mut eroded = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            for &(dy, dx) in &offsets {
                let ny = y as isize + dy;
                let nx = x as isize + dx;
                if ny < 0 || nx < 0 || ny >= h as isize || nx >= w as isize || !src[ny as usize * w + nx as usize] {
                    all = false;
                    break;
                }
            }
            eroded[y * w + x] = all;
        }
    }
    let mut opened = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if !eroded[y * w + x] {
                continue;
            }
            for &(dy, dx) in &offsets {
                let ny = y as isize + dy;
                let nx = x as isize + dx;
                if ny >= 0 && nx >= 0 && (ny as usize) < h && (nx as usize) < w {
                    opened[ny as usize * w + nx as usize] = true;
                }
            }
        }
    }
    opened
}

fn box_sum_7x7_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u16; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(3);
            let x1 = (x + 3).min(w - 1);
            let mut s = 0u16;
            for xx in x0..=x1 {
                s += src[row + xx] as u16;
            }
            tmp[row + x] = s;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 3).min(h - 1);
        for x in 0..w {
            let mut s = 0u16;
            for yy in y0..=y1 {
                s += tmp[yy * w + x];
            }
            out[y * w + x] = s.min(255) as u8;
        }
    }
    out
}

fn blur_3x3_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = clamp_idx(y as isize - 1, h);
        let yp = clamp_idx(y as isize + 1, h);
        for x in 0..w {
            let xm = clamp_idx(x as isize - 1, w);
            let xp = clamp_idx(x as isize + 1, w);
            let s = src[ym * w + xm]
                + src[ym * w + x]
                + src[ym * w + xp]
                + src[y * w + xm]
                + src[y * w + x]
                + src[y * w + xp]
                + src[yp * w + xm]
                + src[yp * w + x]
                + src[yp * w + xp];
            out[y * w + x] = s / 9.0;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fast foreground border decontamination (`d^2 <= 10` spiral snap)
// ---------------------------------------------------------------------------
pub fn fast_decontaminate_fg(
    rgba: &RgbaImage,
    alpha_cutoff: u8,
    conf_alpha: u8,
    adjust_alpha: bool,
) -> (RgbImage, Vec<u8>) {
    let (w_u, h_u) = rgba.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let raw = rgba.as_raw();
    let mut rgb = vec![0u8; w * h * 3];
    let mut alpha = vec![0u8; w * h];

    let mut any_semi = false;
    let mut any_conf = false;
    for i in 0..w * h {
        rgb[i * 3] = raw[i * 4];
        rgb[i * 3 + 1] = raw[i * 4 + 1];
        rgb[i * 3 + 2] = raw[i * 4 + 2];
        let mut a = raw[i * 4 + 3];
        if adjust_alpha && a < alpha_cutoff {
            a = 0;
        }
        alpha[i] = a;
        if a >= alpha_cutoff && a < conf_alpha {
            any_semi = true;
        } else if a >= conf_alpha {
            any_conf = true;
        }
    }

    if any_semi && any_conf {
        let mut offsets: Vec<(i32, i32, i32)> = Vec::new();
        for dy in -3i32..=3 {
            for dx in -3i32..=3 {
                let d2 = dy * dy + dx * dx;
                if d2 > 0 && d2 <= 10 {
                    offsets.push((d2, dy, dx));
                }
            }
        }
        offsets.sort_by_key(|t| t.0);
        let src_rgb = rgb.clone();

        if h > 6 && w > 6 {
            for y in 3..(h - 3) {
                for x in 3..(w - 3) {
                    let idx = y * w + x;
                    let a = alpha[idx];
                    if a < alpha_cutoff || a >= conf_alpha {
                        continue;
                    }
                    for &(_, dy, dx) in &offsets {
                        let nidx = ((y as i32 + dy) as usize) * w + ((x as i32 + dx) as usize);
                        if alpha[nidx] >= conf_alpha {
                            rgb[idx * 3] = src_rgb[nidx * 3];
                            rgb[idx * 3 + 1] = src_rgb[nidx * 3 + 1];
                            rgb[idx * 3 + 2] = src_rgb[nidx * 3 + 2];
                            break;
                        }
                    }
                }
            }
        }

        if adjust_alpha {
            let inv_span = 1.0f32 / (conf_alpha.saturating_sub(alpha_cutoff).max(1) as f32);
            for a in alpha.iter_mut() {
                if *a >= alpha_cutoff && *a < conf_alpha {
                    let t = ((*a as f32 - alpha_cutoff as f32) * inv_span).clamp(0.0, 1.0);
                    *a = (t.powf(1.15) * conf_alpha as f32)
                        .round()
                        .clamp(0.0, conf_alpha as f32) as u8;
                }
            }
        }
    }

    let rgb_img = RgbImage::from_raw(w_u, h_u, rgb).unwrap();
    (rgb_img, alpha)
}

// ---------------------------------------------------------------------------
// Stage 1: High-Res Contour / Tip-Guided Silhouette Alpha
// ---------------------------------------------------------------------------
fn guided_alpha_div4(
    alpha_u8: &[u8],
    w: usize,
    h: usize,
    alpha_threshold: f32,
    manual_cutout: bool,
) -> (Vec<bool>, Vec<f32>, f32) {
    let gw = w / 4;
    let gh = h / 4;
    let a_mean = area_downsample_4x_f32(alpha_u8, w, gw, gh);

    if manual_cutout {
        let mut mask = vec![false; gw * gh];
        for i in 0..gw * gh {
            mask[i] = (a_mean[i] * 255.0).round() >= 128.0;
        }
        return (mask, a_mean, 0.50);
    }

    let cw_thr = scaled_center_threshold(alpha_threshold);
    let scale_t = cw_thr / 0.48;
    let mut base_fg = vec![false; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            let r1 = (gy * 4 + 1) * w + gx * 4;
            let r2 = (gy * 4 + 2) * w + gx * 4;
            let core_sum = alpha_u8[r1 + 1] as u32
                + alpha_u8[r1 + 2] as u32
                + alpha_u8[r2 + 1] as u32
                + alpha_u8[r2 + 2] as u32;
            let a_core = core_sum as f32 / (4.0 * 255.0);
            let a_cw = 0.65 * a_mean[gy * gw + gx] + 0.35 * a_core;
            base_fg[gy * gw + gx] = a_cw >= cw_thr;
        }
    }

    let a_wide = blur_3x3_f32(&a_mean, gw, gh);
    let tip_max_req = (198.0 * scale_t.clamp(0.50, 1.28)).round().clamp(64.0, 252.0) as u8;
    let core_req = (122.0 * scale_t.clamp(0.50, 1.35)).round().clamp(48.0, 220.0) as u8;
    let tip_lo1 = 0.18 * scale_t;
    let tip_lo2 = 0.28 * scale_t;

    let mut tip_cand = vec![false; gw * gh];
    let mut any_tip = false;
    for gy in 0..gh {
        for gx in 0..gw {
            let idx = gy * gw + gx;
            let am = a_mean[idx];
            if base_fg[idx] || am <= 0.0 || am >= 1.0 || a_wide[idx] >= 0.44 {
                continue;
            }
            let mut a_max = 0u8;
            let mut core_max = 0u8;
            let mut n_op = 0u32;
            for dy in 0..4 {
                let row = (gy * 4 + dy) * w + gx * 4;
                for dx in 0..4 {
                    let a = alpha_u8[row + dx];
                    if a > a_max {
                        a_max = a;
                    }
                    if (dy == 1 || dy == 2) && (dx == 1 || dx == 2) && a > core_max {
                        core_max = a;
                    }
                    if a >= 128 {
                        n_op += 1;
                    }
                }
            }
            if a_max >= tip_max_req
                && ((core_max >= core_req && n_op >= 3 && am >= tip_lo1)
                    || (n_op >= 5 && am >= tip_lo2))
            {
                tip_cand[idx] = true;
                any_tip = true;
            }
        }
    }

    let mut mask = base_fg;
    if any_tip {
        for _ in 0..2 {
            let mut added = false;
            let prev = mask.clone();
            for gy in 0..gh {
                for gx in 0..gw {
                    let idx = gy * gw + gx;
                    if prev[idx] || !tip_cand[idx] {
                        continue;
                    }
                    let mut touches = false;
                    for dy in -1isize..=1 {
                        let ny = gy as isize + dy;
                        if ny < 0 || ny >= gh as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx = gx as isize + dx;
                            if nx >= 0 && nx < gw as isize && prev[ny as usize * gw + nx as usize] {
                                touches = true;
                                break;
                            }
                        }
                        if touches {
                            break;
                        }
                    }
                    if touches {
                        mask[idx] = true;
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }
    }

    // Straight-edge tangent pimple/notch cleanup
    let (a_half, w2, h2) = area_downsample_2x_u8(alpha_u8, w, h);
    let (gx_h, gy_h) = sobel_3x3(&a_half, w2, h2);
    let mag_h: Vec<f32> = gx_h
        .iter()
        .zip(gy_h.iter())
        .map(|(&x, &y)| x.hypot(y))
        .collect();
    let sum_gx = box4_sum_stride2(&gx_h, w2, h2, gw, gh);
    let sum_gy = box4_sum_stride2(&gy_h, w2, h2, gw, gh);
    let sum_mag = box4_sum_stride2(&mag_h, w2, h2, gw, gh);

    let pimple_ceil = (cw_thr + 0.07).min(0.98);
    let notch_floor = (cw_thr - 0.05).max(0.02);
    let prev = mask.clone();
    for gy in 0..gh {
        let ym = clamp_idx(gy as isize - 1, gh);
        let yp = clamp_idx(gy as isize + 1, gh);
        for gx in 0..gw {
            let idx = gy * gw + gx;
            if sum_mag[idx] <= 120.0 {
                continue;
            }
            let coh = sum_gx[idx].hypot(sum_gy[idx]) / (sum_mag[idx] + 1e-3);
            if coh < 0.90 {
                continue;
            }
            let xm = clamp_idx(gx as isize - 1, gw);
            let xp = clamp_idx(gx as isize + 1, gw);
            let orth_cnt = prev[ym * gw + gx] as u8
                + prev[yp * gw + gx] as u8
                + prev[gy * gw + xm] as u8
                + prev[gy * gw + xp] as u8;
            if prev[idx] && !tip_cand[idx] && orth_cnt <= 1 && a_mean[idx] < pimple_ceil {
                mask[idx] = false;
            } else if !prev[idx] && orth_cnt >= 3 && a_mean[idx] > notch_floor {
                mask[idx] = true;
            }
        }
    }

    (mask, a_mean, cw_thr)
}

// ---------------------------------------------------------------------------
// Stage 2: Closed-Form Edge-Partitioned Medoid
// ---------------------------------------------------------------------------
fn spatial_weights_4x4() -> [f32; 16] {
    let mut w = [0.0f32; 16];
    let mut sum = 0.0f32;
    let denom = 2.0 * 1.10 * 1.10;
    for y in 0..4 {
        for x in 0..4 {
            let dy = y as f32 - 1.5;
            let dx = x as f32 - 1.5;
            let v = (-(dy * dy + dx * dx) / denom).exp();
            w[y * 4 + x] = v;
            sum += v;
        }
    }
    for v in &mut w {
        *v /= sum;
    }
    w
}

fn sub_dist_4x4() -> [f32; 16] {
    let mut d = [0.0f32; 16];
    for y in 0..4 {
        for x in 0..4 {
            d[y * 4 + x] = (y as f32 - 1.5).hypot(x as f32 - 1.5);
        }
    }
    d
}

fn edge_partitioned_medoid_div4(
    fg_rgb: &[u8],
    alpha_u8: &[u8],
    w: usize,
    h: usize,
    fg_mask_low: &[bool],
) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let gw = w / 4;
    let gh = h / 4;
    let sp_w = spatial_weights_4x4();

    let mut out_rgb = vec![[0u8; 3]; gw * gh];
    let mut light_rgb = vec![[0u8; 3]; gw * gh];
    let mut tie_cands: Vec<(usize, usize)> = Vec::new();

    for gy in 0..gh {
        for gx in 0..gw {
            let gidx = gy * gw + gx;
            let o1 = ((gy * 4 + 1) * w + (gx * 4 + 1)) * 3;
            let def_c = [fg_rgb[o1], fg_rgb[o1 + 1], fg_rgb[o1 + 2]];
            if !fg_mask_low[gidx] {
                out_rgb[gidx] = [0, 0, 0];
                light_rgb[gidx] = def_c;
                continue;
            }

            let mut c_u8 = [[0u8; 3]; 16];
            let mut a_raw = [0u8; 16];
            let mut ch_min = [255u8; 3];
            let mut ch_max = [0u8; 3];
            for dy in 0..4 {
                let row = (gy * 4 + dy) * w + gx * 4;
                for dx in 0..4 {
                    let k = dy * 4 + dx;
                    let idx = row + dx;
                    let p = [fg_rgb[idx * 3], fg_rgb[idx * 3 + 1], fg_rgb[idx * 3 + 2]];
                    c_u8[k] = p;
                    a_raw[k] = alpha_u8[idx];
                    for ch in 0..3 {
                        ch_min[ch] = ch_min[ch].min(p[ch]);
                        ch_max[ch] = ch_max[ch].max(p[ch]);
                    }
                }
            }
            let diff = [
                ch_max[0] - ch_min[0],
                ch_max[1] - ch_min[1],
                ch_max[2] - ch_min[2],
            ];
            let cell_rng = diff[0].max(diff[1]).max(diff[2]);
            if cell_rng < 24 {
                out_rgb[gidx] = def_c;
                light_rgb[gidx] = def_c;
                continue;
            }

            let mut a_sub = [false; 16];
            let mut n_valid = 0usize;
            for k in 0..16 {
                if a_raw[k] >= 96 {
                    a_sub[k] = true;
                    n_valid += 1;
                }
            }
            if n_valid == 0 {
                for k in 0..16 {
                    if a_raw[k] > 0 {
                        a_sub[k] = true;
                        n_valid += 1;
                    }
                }
            }
            if n_valid == 0 {
                a_sub = [true; 16];
                n_valid = 16;
            }

            // Internal 4x4 L1 gradient per subpixel
            let mut g_sub = [0.0f32; 16];
            for dy in 0..4 {
                for dx in 0..3 {
                    let a = dy * 4 + dx;
                    let b = a + 1;
                    let d = (c_u8[a][0] as f32 - c_u8[b][0] as f32).abs()
                        + (c_u8[a][1] as f32 - c_u8[b][1] as f32).abs()
                        + (c_u8[a][2] as f32 - c_u8[b][2] as f32).abs();
                    g_sub[a] += d;
                    g_sub[b] += d;
                }
            }
            for dy in 0..3 {
                for dx in 0..4 {
                    let a = dy * 4 + dx;
                    let b = a + 4;
                    let d = (c_u8[a][0] as f32 - c_u8[b][0] as f32).abs()
                        + (c_u8[a][1] as f32 - c_u8[b][1] as f32).abs()
                        + (c_u8[a][2] as f32 - c_u8[b][2] as f32).abs();
                    g_sub[a] += d;
                    g_sub[b] += d;
                }
            }
            for v in &mut g_sub {
                *v *= 0.16;
            }

            // Dominant channel split -> axis u oriented toward brighter luma
            let dom_ch = if diff[0] >= diff[1] && diff[0] >= diff[2] {
                0
            } else if diff[1] >= diff[2] {
                1
            } else {
                2
            };
            let mut c_hi_v = -1e9f32;
            let mut c_lo_v = 1e9f32;
            for k in 0..16 {
                if a_sub[k] {
                    let v = c_u8[k][dom_ch] as f32;
                    c_hi_v = c_hi_v.max(v);
                    c_lo_v = c_lo_v.min(v);
                }
            }
            let ch_mid = 0.5 * (c_hi_v + c_lo_v);
            let mut sum_hi = [0.0f32; 3];
            let mut cnt_hi = 0.0f32;
            let mut sum_lo = [0.0f32; 3];
            let mut cnt_lo = 0.0f32;
            for k in 0..16 {
                if !a_sub[k] {
                    continue;
                }
                if c_u8[k][dom_ch] as f32 >= ch_mid {
                    sum_hi[0] += c_u8[k][0] as f32;
                    sum_hi[1] += c_u8[k][1] as f32;
                    sum_hi[2] += c_u8[k][2] as f32;
                    cnt_hi += 1.0;
                } else {
                    sum_lo[0] += c_u8[k][0] as f32;
                    sum_lo[1] += c_u8[k][1] as f32;
                    sum_lo[2] += c_u8[k][2] as f32;
                    cnt_lo += 1.0;
                }
            }
            let mut u = [
                sum_hi[0] / cnt_hi.max(1.0) - sum_lo[0] / cnt_lo.max(1.0),
                sum_hi[1] / cnt_hi.max(1.0) - sum_lo[1] / cnt_lo.max(1.0),
                sum_hi[2] / cnt_hi.max(1.0) - sum_lo[2] / cnt_lo.max(1.0),
            ];
            let u_norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-4);
            u[0] /= u_norm;
            u[1] /= u_norm;
            u[2] /= u_norm;
            if 0.299 * u[0] + 0.587 * u[1] + 0.114 * u[2] < 0.0 {
                u = [-u[0], -u[1], -u[2]];
            }

            let mut proj = [0.0f32; 16];
            let mut hi1 = -1e9f32;
            let mut hi2 = -1e9f32;
            let mut lo1 = 1e9f32;
            let mut lo2 = 1e9f32;
            for k in 0..16 {
                let p = c_u8[k][0] as f32 * u[0]
                    + c_u8[k][1] as f32 * u[1]
                    + c_u8[k][2] as f32 * u[2];
                proj[k] = p;
                if a_sub[k] {
                    if p > hi1 {
                        hi2 = hi1;
                        hi1 = p;
                    } else if p > hi2 {
                        hi2 = p;
                    }
                    if p < lo1 {
                        lo2 = lo1;
                        lo1 = p;
                    } else if p < lo2 {
                        lo2 = p;
                    }
                }
            }
            let p_max = if n_valid >= 4 { hi2 } else { hi1 };
            let p_min = if n_valid >= 4 { lo2 } else { lo1 };
            let mid = 0.5 * (p_max + p_min);
            let span = p_max - p_min;

            let mut vote = 0.0f32;
            let mut w_sp_sum = 0.0f32;
            let mut side_pos = [false; 16];
            let mut side_neg = [false; 16];
            let (mut any_pos, mut any_neg) = (false, false);
            for k in 0..16 {
                if !a_sub[k] {
                    continue;
                }
                vote += sp_w[k] * (proj[k] - mid);
                w_sp_sum += sp_w[k];
                if proj[k] >= mid {
                    side_pos[k] = true;
                    any_pos = true;
                } else {
                    side_neg[k] = true;
                    any_neg = true;
                }
            }
            if !any_pos {
                side_pos = a_sub;
            }
            if !any_neg {
                side_neg = a_sub;
            }

            let bimodal = span >= 16.0;
            let win_pos = vote >= 0.0;
            let win_mask = if !bimodal {
                a_sub
            } else if win_pos {
                side_pos
            } else {
                side_neg
            };

            let pick_medoid = |mask: &[bool; 16]| -> [u8; 3] {
                let mut mu = [0.0f32; 3];
                let mut ws = 0.0f32;
                for k in 0..16 {
                    if mask[k] {
                        let w_k = 1.0 / (1.0 + 0.08 * g_sub[k]);
                        mu[0] += c_u8[k][0] as f32 * w_k;
                        mu[1] += c_u8[k][1] as f32 * w_k;
                        mu[2] += c_u8[k][2] as f32 * w_k;
                        ws += w_k;
                    }
                }
                let inv_ws = 1.0 / ws.max(1e-5);
                mu[0] *= inv_ws;
                mu[1] *= inv_ws;
                mu[2] *= inv_ws;
                let mut best_k = 0usize;
                let mut best_cost = 1e9f32;
                for k in 0..16 {
                    if !mask[k] {
                        continue;
                    }
                    let cost = (c_u8[k][0] as f32 - mu[0]).abs()
                        + (c_u8[k][1] as f32 - mu[1]).abs()
                        + (c_u8[k][2] as f32 - mu[2]).abs()
                        + 0.35 * g_sub[k];
                    if cost < best_cost {
                        best_cost = cost;
                        best_k = k;
                    }
                }
                c_u8[best_k]
            };

            let chosen = pick_medoid(&win_mask);
            out_rgb[gidx] = chosen;
            light_rgb[gidx] = if bimodal && !win_pos {
                pick_medoid(&side_pos)
            } else {
                chosen
            };

            if bimodal && (vote.abs() / (w_sp_sum.max(1e-5) * span.max(1.0))) < 0.18 {
                tie_cands.push((gy, gx));
            }
        }
    }

    // Coherent neighbor tie-break snap
    if !tie_cands.is_empty() {
        let snap_src = out_rgb.clone();
        for (gy, gx) in tie_cands {
            if gy == 0 || gy + 1 >= gh || gx == 0 || gx + 1 >= gw {
                continue;
            }
            let nbs = [
                (gy - 1) * gw + gx,
                (gy + 1) * gw + gx,
                gy * gw + (gx - 1),
                gy * gw + (gx + 1),
            ];
            if !nbs.iter().all(|&i| fg_mask_low[i]) {
                continue;
            }
            let c0 = snap_src[gy * gw + gx];
            let mut far_cols: Vec<[u8; 3]> = Vec::with_capacity(4);
            for &ni in &nbs {
                let nc = snap_src[ni];
                let d = (nc[0] as i32 - c0[0] as i32).abs()
                    + (nc[1] as i32 - c0[1] as i32).abs()
                    + (nc[2] as i32 - c0[2] as i32).abs();
                if d > 45 {
                    far_cols.push(nc);
                }
            }
            if far_cols.len() < 3 {
                continue;
            }
            let mut fmax = [0u8; 3];
            let mut fmin = [255u8; 3];
            for nc in &far_cols {
                for ch in 0..3 {
                    fmax[ch] = fmax[ch].max(nc[ch]);
                    fmin[ch] = fmin[ch].min(nc[ch]);
                }
            }
            let coh_d = (fmax[0] as i32 - fmin[0] as i32)
                + (fmax[1] as i32 - fmin[1] as i32)
                + (fmax[2] as i32 - fmin[2] as i32);
            if coh_d <= 24 {
                let mut best_c = c0;
                let mut best_d = i32::MAX;
                for dy in 0..4 {
                    let row = (gy * 4 + dy) * w + gx * 4;
                    for dx in 0..4 {
                        let o = (row + dx) * 3;
                        let p = [fg_rgb[o], fg_rgb[o + 1], fg_rgb[o + 2]];
                        let d = (p[0] as i32 - fmax[0] as i32).abs()
                            + (p[1] as i32 - fmax[1] as i32).abs()
                            + (p[2] as i32 - fmax[2] as i32).abs();
                        if d < best_d {
                            best_d = d;
                            best_c = p;
                        }
                    }
                }
                out_rgb[gy * gw + gx] = best_c;
            }
        }
    }

    (out_rgb, light_rgb)
}

// ---------------------------------------------------------------------------
// Stage 3A: Sparse-Candidate 4x Subpixel Dark-Ink Ridge Detector (`luma <= 100`)
// ---------------------------------------------------------------------------
fn detect_highres_ridges(
    luma_u8: &[u8],
    alpha_u8: &[u8],
    w: usize,
    h: usize,
    opaque_only: bool,
) -> (Vec<bool>, Vec<u8>) {
    let n = w * h;
    let l0 = gaussian_blur_3x3_u8(luma_u8, w, h);

    let mut l0_fg = vec![0u8; n];
    let mut dark_ceil = vec![false; n];
    let mut body_ceil = vec![false; n];
    for i in 0..n {
        let fg = opaque_only || alpha_u8[i] >= 115;
        if fg {
            l0_fg[i] = l0[i];
            dark_ceil[i] = luma_u8[i] <= DARK_INK_LUMA_CAP;
            body_ceil[i] = l0[i] <= 170;
        }
    }

    let max9 = dilate_box_u8(&l0_fg, w, h, 4);

    let (gate_sil, din_sil) = if opaque_only {
        (None, None)
    } else {
        let bg_u8: Vec<u8> = alpha_u8.iter().map(|&a| if a < 48 { 255 } else { 0 }).collect();
        let near_bg = dilate_box_u8(&bg_u8, w, h, 3);
        let l0_sol: Vec<u8> = (0..n)
            .map(|i| if alpha_u8[i] >= 190 { l0[i] } else { 0 })
            .collect();
        let max_sol = dilate_box_u8(&l0_sol, w, h, 4);
        let mut din = vec![0u8; n];
        let mut gate = vec![false; n];
        for i in 0..n {
            let d = max_sol[i].saturating_sub(l0[i]);
            din[i] = d;
            gate[i] = dark_ceil[i] && near_bg[i] > 0 && d >= 40;
        }
        (Some(gate), Some(din))
    };

    let mut v_max = vec![0u8; n];
    let mut ridge_u8 = vec![0u8; n];

    if h > 8 && w > 8 {
        let axes: [(isize, &[isize]); 4] = [
            (1, &[2, 3, 4]),
            (w as isize, &[2, 3, 4]),
            (w as isize + 1, &[2, 3]),
            (w as isize - 1, &[2, 3]),
        ];
        for y in 4..(h - 4) {
            for x in 4..(w - 4) {
                let idx = y * w + x;
                if !dark_ceil[idx] || max9[idx].saturating_sub(l0[idx]) < 40 {
                    continue;
                }
                let lc = l0[idx] as i16;
                let min_req = if lc < 90 { 20i16 } else { 26i16 };
                let sil_c = match (&gate_sil, &din_sil) {
                    (Some(g), Some(d)) if g[idx] => ((d[idx] as i16) * 7) >> 3,
                    _ => 0,
                };

                let mut best_sc = 0i16;
                let mut best_mx = 0i16;
                let mut best_step = 1isize;
                for &(step, radii) in &axes {
                    let mut pm = 0u8;
                    let mut mm = 0u8;
                    for &r in radii {
                        let pi = (idx as isize + r * step) as usize;
                        let mi = (idx as isize - r * step) as usize;
                        pm = pm.max(l0_fg[pi]);
                        mm = mm.max(l0_fg[mi]);
                    }
                    let d1 = (pm as i16 - lc).max(0);
                    let d2 = (mm as i16 - lc).max(0);
                    let mn = d1.min(d2);
                    let mx = d1.max(d2);
                    let sc_int = if mx >= 40 && mn >= min_req {
                        (mn * 5 + mx * 3) >> 3
                    } else {
                        0
                    };
                    let sc = sc_int.max(sil_c.min(mx));
                    if sc > best_sc || (sc == best_sc && mx > best_mx) {
                        best_sc = sc;
                        best_mx = mx;
                        best_step = step;
                    }
                }
                v_max[idx] = best_sc.clamp(0, 255) as u8;
                if best_sc >= 26 {
                    let l_c = l0[idx] as f32;
                    let l_p = l0[(idx as isize + best_step) as usize] as f32;
                    let l_m = l0[(idx as isize - best_step) as usize] as f32;
                    let bias = 0.01
                        * (l0[(idx as isize + 2 * best_step) as usize] as f32
                            - l0[(idx as isize - 2 * best_step) as usize] as f32);
                    let l_eff = l_c + bias;
                    let keep = (l_eff <= l_p && l_eff < l_m)
                        || (l_c == l_p && l_c < l_m && bias.abs() < 1e-6);
                    if keep {
                        ridge_u8[idx] = 1;
                    }
                }
            }
        }
    }

    let nb7 = box_sum_7x7_u8(&ridge_u8, w, h);
    let mut ridge_cl = vec![false; n];
    for i in 0..n {
        if ridge_u8[i] > 0
            && luma_u8[i] <= DARK_INK_LUMA_CAP
            && (nb7[i] >= 5 || (nb7[i] >= 3 && v_max[i] >= 65))
        {
            ridge_cl[i] = true;
        }
    }

    // Stroke-width map `w_hr_u8`: 0 = light, 4 = thin stroke <=5.5px, 8 = thick >5.5px
    let l_min5 = erode_box_u8(&l0, w, h, 2);
    let mut dark_core = vec![false; n];
    for i in 0..n {
        if !body_ceil[i] {
            continue;
        }
        let rel_dark = l0[i].saturating_sub(l_min5[i]) <= 22
            && (l0[i] <= 85 || max9[i].saturating_sub(l0[i]) >= 36);
        if v_max[i] >= 22 || rel_dark {
            dark_core[i] = true;
        }
    }
    let thick_body = morph_open_ellipse6(&dark_core, w, h);
    let thick_u8: Vec<u8> = thick_body.iter().map(|&b| if b { 8 } else { 0 }).collect();
    let thick_guard = dilate_box_u8(&thick_u8, w, h, 1);
    let mut w_hr_u8 = vec![0u8; n];
    for i in 0..n {
        let a = if dark_core[i] { 4 } else { 0 };
        w_hr_u8[i] = a.max(thick_guard[i]);
    }

    (ridge_cl, w_hr_u8)
}

fn apply_ridge_reconstruction_div4(
    out_rgb: &[[u8; 3]],
    fg_rgb: &[u8],
    luma_u8: &[u8],
    w: usize,
    h: usize,
    fg_mask_low: &[bool],
    ridge_cl: &[bool],
    w_hr_u8: &[u8],
) -> (Vec<[u8; 3]>, Vec<f32>, Vec<u8>) {
    let gw = w / 4;
    let gh = h / 4;
    let sub_d = sub_dist_4x4();
    let mut res = out_rgb.to_vec();
    let mut d_cl_cell = vec![99.0f32; gw * gh];
    let mut w_hr_cell = vec![0u8; gw * gh];

    for gy in 0..gh {
        for gx in 0..gw {
            let gidx = gy * gw + gx;
            let mut max_w = 0u8;
            let mut n_cl = 0usize;
            let mut min_d = 99.0f32;
            let mut min_lum = 255u8;
            let mut cl_min_lum = 255u8;

            for dy in 0..4 {
                let row = (gy * 4 + dy) * w + gx * 4;
                for dx in 0..4 {
                    let k = dy * 4 + dx;
                    let idx = row + dx;
                    max_w = max_w.max(w_hr_u8[idx]);
                    let l = luma_u8[idx];
                    min_lum = min_lum.min(l);
                    if ridge_cl[idx] {
                        n_cl += 1;
                        min_d = min_d.min(sub_d[k]);
                        cl_min_lum = cl_min_lum.min(l);
                    }
                }
            }
            w_hr_cell[gidx] = max_w;
            if !fg_mask_low[gidx] || n_cl == 0 {
                continue;
            }
            d_cl_cell[gidx] = min_d;

            // Refine w_hr_cell over darkest/ridge subpixels
            let mut w_hr_h = 0u8;
            for dy in 0..4 {
                let row = (gy * 4 + dy) * w + gx * 4;
                for dx in 0..4 {
                    let idx = row + dx;
                    if ridge_cl[idx] || luma_u8[idx] <= min_lum.saturating_add(20) {
                        w_hr_h = w_hr_h.max(w_hr_u8[idx]);
                    }
                }
            }
            w_hr_cell[gidx] = w_hr_h;

            if w_hr_h <= 5 && (n_cl >= 2 || min_d <= 1.70) {
                let mut best_score = 99999.0f32;
                let mut best_rgb = res[gidx];
                let mut best_lum = 255.0f32;
                let mut found = false;
                let lum_cap = (cl_min_lum as f32 + 12.0).min(DARK_INK_LUMA_CAP as f32);
                for dy in 0..4 {
                    let row = (gy * 4 + dy) * w + gx * 4;
                    for dx in 0..4 {
                        let k = dy * 4 + dx;
                        let idx = row + dx;
                        let lf = luma_u8[idx] as f32;
                        if lf <= lum_cap {
                            let sc = lf + 4.0 * sub_d[k];
                            if sc < best_score {
                                best_score = sc;
                                best_rgb = [
                                    fg_rgb[idx * 3],
                                    fg_rgb[idx * 3 + 1],
                                    fg_rgb[idx * 3 + 2],
                                ];
                                best_lum = lf;
                                found = true;
                            }
                        }
                    }
                }
                if found && best_lum <= DARK_INK_LUMA_CAP as f32 {
                    let cur_lum = rgb_luma_f32(res[gidx]);
                    if cur_lum - best_lum >= 16.0 {
                        res[gidx] = best_rgb;
                    }
                }
            }
        }
    }

    (res, d_cl_cell, w_hr_cell)
}

// ---------------------------------------------------------------------------
// Stage 3B: High-Res-Gated Pixel-Perfect L-Corner De-Doubling
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn clean_l_corners_guided(
    rgb_low: &[[u8; 3]],
    fg_mask_low: &[bool],
    light_fill_rgb: &[[u8; 3]],
    fg_rgb: &[u8],
    alpha_u8: &[u8],
    luma_u8: &[u8],
    w: usize,
    h: usize,
    a_mean_low: &[f32],
    d_cl_cell: &[f32],
    w_hr_cell: &[u8],
    cw_thr: f32,
    allow_alpha_trim: bool,
) -> (Vec<[u8; 3]>, Vec<bool>) {
    let gw = w / 4;
    let gh = h / 4;
    let mut out_rgb = rgb_low.to_vec();
    let mut out_fg = fg_mask_low.to_vec();
    let mut luma_low: Vec<f32> = out_rgb.iter().map(|&c| rgb_luma_f32(c)).collect();

    // 4x structure tensor on 2x half-res luma
    let (l_half, w2, h2) = area_downsample_2x_u8(luma_u8, w, h);
    let (gx_l, gy_l) = sobel_3x3(&l_half, w2, h2);
    let n2 = w2 * h2;
    let mut g_diff = vec![0.0f32; n2];
    let mut g_2xy = vec![0.0f32; n2];
    let mut g_sum = vec![0.0f32; n2];
    for i in 0..n2 {
        let gx = gx_l[i];
        let gy = gy_l[i];
        g_diff[i] = gx * gx - gy * gy;
        g_2xy[i] = 2.0 * gx * gy;
        g_sum[i] = gx * gx + gy * gy;
    }
    let j_diff = box4_sum_stride2(&g_diff, w2, h2, gw, gh);
    let j_2xy = box4_sum_stride2(&g_2xy, w2, h2, gw, gh);
    let j_sum = box4_sum_stride2(&g_sum, w2, h2, gw, gh);

    // Build dark-stroke membership S
    let mut s_mask = vec![false; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            let idx = gy * gw + gx;
            if !out_fg[idx] || w_hr_cell[idx] > 5 || luma_low[idx] > 172.0 {
                continue;
            }
            let mut max_orth = -1.0f32;
            let mut orth_fg = 0u8;
            for (dy, dx) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let ny = gy as isize + dy;
                let nx = gx as isize + dx;
                if ny >= 0 && nx >= 0 && (ny as usize) < gh && (nx as usize) < gw {
                    let ni = ny as usize * gw + nx as usize;
                    if out_fg[ni] {
                        orth_fg += 1;
                        max_orth = max_orth.max(luma_low[ni]);
                    }
                }
            }
            let cond1 = (max_orth - luma_low[idx]) >= 24.0;
            let cond2 = if !cond1 && orth_fg < 4 && luma_low[idx] <= 125.0 {
                let mut max_near = 0.0f32;
                let y0 = gy.saturating_sub(2);
                let y1 = (gy + 2).min(gh - 1);
                let x0 = gx.saturating_sub(2);
                let x1 = (gx + 2).min(gw - 1);
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        let ni = yy * gw + xx;
                        if out_fg[ni] {
                            max_near = max_near.max(luma_low[ni]);
                        }
                    }
                }
                (max_near - luma_low[idx]) >= 26.0
            } else {
                false
            };
            s_mask[idx] = cond1 || cond2;
        }
    }

    let get_s = |s: &[bool], y: isize, x: isize| -> bool {
        if y < 0 || x < 0 || y >= gh as isize || x >= gw as isize {
            false
        } else {
            s[y as usize * gw + x as usize]
        }
    };

    // Collect L-corner candidates
    let mut cands: Vec<(f32, usize, usize, f32)> = Vec::new();
    for gy in 0..gh {
        for gx in 0..gw {
            let idx = gy * gw + gx;
            if !s_mask[idx] {
                continue;
            }
            let (yi, xi) = (gy as isize, gx as isize);
            let n = get_s(&s_mask, yi - 1, xi);
            let s = get_s(&s_mask, yi + 1, xi);
            let wl = get_s(&s_mask, yi, xi - 1);
            let e = get_s(&s_mask, yi, xi + 1);
            let nw = get_s(&s_mask, yi - 1, xi - 1);
            let ne = get_s(&s_mask, yi - 1, xi + 1);
            let sw = get_s(&s_mask, yi + 1, xi - 1);
            let se = get_s(&s_mask, yi + 1, xi + 1);

            let is_l = (n && e && !s && !wl && !ne && !sw)
                || (s && e && !n && !wl && !se && !nw)
                || (s && wl && !n && !e && !sw && !ne)
                || (n && wl && !s && !e && !nw && !se);
            if !is_l {
                continue;
            }

            let jm = j_diff[idx].hypot(j_2xy[idx]);
            let t_coh = jm / (j_sum[idx] + 1e-3);
            let d_sin2 = j_2xy[idx].abs() / (jm + 1e-3);
            let d_cl = d_cl_cell[idx];
            let hr_diag = (t_coh >= 0.40 && d_sin2 >= 0.20) || (d_cl >= 1.20 && d_sin2 >= 0.14);
            let sharp90 = t_coh < 0.34 && d_sin2 < 0.16 && d_cl <= 0.90;
            if !hr_diag || sharp90 {
                continue;
            }

            // Guard intentional uniform 4x4 pixel-art blocks (>=14/16 flat identical subpixels + uniform alpha)
            let c0 = out_rgb[idx];
            let mut close_cnt = 0usize;
            let mut a_min = 255u8;
            let mut a_max = 0u8;
            let mut dark_sub = 0usize;
            let l_lim = luma_low[idx] + 22.0;
            for dy in 0..4 {
                let row = (gy * 4 + dy) * w + gx * 4;
                for dx in 0..4 {
                    let ii = row + dx;
                    let d_rgb = (fg_rgb[ii * 3] as i32 - c0[0] as i32).abs()
                        + (fg_rgb[ii * 3 + 1] as i32 - c0[1] as i32).abs()
                        + (fg_rgb[ii * 3 + 2] as i32 - c0[2] as i32).abs();
                    if d_rgb <= 3 {
                        close_cnt += 1;
                    }
                    let a = alpha_u8[ii];
                    a_min = a_min.min(a);
                    a_max = a_max.max(a);
                    if luma_u8[ii] as f32 <= l_lim {
                        dark_sub += 1;
                    }
                }
            }
            if close_cnt >= 14 && (a_max - a_min) <= 4 {
                continue;
            }
            let cand_df = dark_sub as f32 / 16.0;
            let score = d_cl.min(3.0) - 1.2 * cand_df + 1e-3 * (((gy + gx) & 1) as f32);
            cands.push((score, gy, gx, cand_df));
        }
    }

    if cands.is_empty() {
        return (out_rgb, out_fg);
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let trim_lo = (cw_thr + 0.17).min(0.96);
    let trim_hi = (cw_thr + 0.37).min(0.99);

    for &(_, y, x, cand_df) in &cands {
        let idx = y * gw + x;
        if !s_mask[idx] {
            continue;
        }
        let (yi, xi) = (y as isize, x as isize);
        let vn = get_s(&s_mask, yi - 1, xi);
        let vs = get_s(&s_mask, yi + 1, xi);
        let vw = get_s(&s_mask, yi, xi - 1);
        let ve = get_s(&s_mask, yi, xi + 1);
        if (vn as u8 + vs as u8 + vw as u8 + ve as u8) != 2 || (vn && vs) || (vw && ve) {
            continue;
        }
        let vne = get_s(&s_mask, yi - 1, xi + 1);
        let vnw = get_s(&s_mask, yi - 1, xi - 1);
        let vse = get_s(&s_mask, yi + 1, xi + 1);
        let vsw = get_s(&s_mask, yi + 1, xi - 1);

        let (n1, n2, opp): ((usize, usize), (usize, usize), [(isize, isize); 2]) = if vn && ve {
            if vne || vsw {
                continue;
            }
            ((y - 1, x), (y, x + 1), [(yi + 1, xi), (yi, xi - 1)])
        } else if vs && ve {
            if vse || vnw {
                continue;
            }
            ((y + 1, x), (y, x + 1), [(yi - 1, xi), (yi, xi - 1)])
        } else if vs && vw {
            if vsw || vne {
                continue;
            }
            ((y + 1, x), (y, x - 1), [(yi - 1, xi), (yi, xi + 1)])
        } else {
            if vnw || vse {
                continue;
            }
            ((y - 1, x), (y, x - 1), [(yi + 1, xi), (yi, xi + 1)])
        };

        if (luma_low[n1.0 * gw + n1.1] - luma_low[n2.0 * gw + n2.1]).abs() > 58.0 {
            continue;
        }

        let mut opp_fg: Vec<usize> = Vec::with_capacity(2);
        for (oy, ox) in opp {
            if oy >= 0 && ox >= 0 && (oy as usize) < gh && (ox as usize) < gw {
                let oi = oy as usize * gw + ox as usize;
                if out_fg[oi] {
                    opp_fg.push(oi);
                }
            }
        }

        let cand_fill = light_fill_rgb[idx];
        let cand_fill_lum = rgb_luma_f32(cand_fill);
        let has_light_backing = (cand_fill_lum - luma_low[idx] >= 24.0) && (cand_df <= 0.70);

        if allow_alpha_trim
            && opp_fg.is_empty()
            && (a_mean_low[idx] < trim_lo || (!has_light_backing && a_mean_low[idx] < trim_hi))
        {
            out_fg[idx] = false;
            out_rgb[idx] = [0, 0, 0];
            s_mask[idx] = false;
            continue;
        }

        let fill_c = if has_light_backing {
            cand_fill
        } else if !opp_fg.is_empty() {
            let clean: Vec<usize> = opp_fg.iter().copied().filter(|&i| !s_mask[i]).collect();
            let pool = if clean.is_empty() { &opp_fg } else { &clean };
            let best_nb = *pool
                .iter()
                .max_by(|&&a, &&b| luma_low[a].total_cmp(&luma_low[b]))
                .unwrap();
            if luma_low[best_nb] - luma_low[idx] < 18.0 {
                continue;
            }
            out_rgb[best_nb]
        } else {
            continue;
        };

        out_rgb[idx] = fill_c;
        luma_low[idx] = rgb_luma_f32(fill_c);
        s_mask[idx] = false;
    }

    (out_rgb, out_fg)
}

// ---------------------------------------------------------------------------
// Public Entrypoints (`4x -> 1x` RGBA Cutout & Full-Frame RGB)
// ---------------------------------------------------------------------------
pub fn guided_downsample_rgba_div4(
    rgba: &RgbaImage,
    alpha_threshold: f32,
    manual_cutout: bool,
    decontaminate: bool,
) -> RgbaImage {
    let (w_full, h_full) = rgba.dimensions();
    let gw_full = (w_full / 4) as usize;
    let gh_full = (h_full / 4) as usize;
    if gw_full < 1 || gh_full < 1 {
        return rgba.clone();
    }

    // Bounding box of non-empty 4x4 alpha cells (+3 cell margin)
    let raw = rgba.as_raw();
    let wf = w_full as usize;
    let (mut rx0, mut ry0, mut rx1, mut ry1) = (gw_full, gh_full, 0usize, 0usize);
    let mut any_fg = false;
    for gy in 0..gh_full {
        for gx in 0..gw_full {
            let mut sum = 0u32;
            for dy in 0..4 {
                let row = (gy * 4 + dy) * wf + gx * 4;
                for dx in 0..4 {
                    sum += raw[(row + dx) * 4 + 3] as u32;
                }
            }
            if (sum + 8) / 16 >= 1 {
                rx0 = rx0.min(gx);
                ry0 = ry0.min(gy);
                rx1 = rx1.max(gx + 1);
                ry1 = ry1.max(gy + 1);
                any_fg = true;
            }
        }
    }
    if !any_fg {
        return RgbaImage::new(gw_full as u32, gh_full as u32);
    }

    let gx0 = rx0.saturating_sub(3);
    let gy0 = ry0.saturating_sub(3);
    let gx1 = (rx1 + 3).min(gw_full);
    let gy1 = (ry1 + 3).min(gh_full);
    let roi_w = (gx1 - gx0) * 4;
    let roi_h = (gy1 - gy0) * 4;

    let mut roi = RgbaImage::new(roi_w as u32, roi_h as u32);
    for y in 0..roi_h {
        let sy = gy0 * 4 + y;
        let src_off = (sy * wf + gx0 * 4) * 4;
        let dst_off = y * roi_w * 4;
        roi.as_mut()[dst_off..dst_off + roi_w * 4]
            .copy_from_slice(&raw[src_off..src_off + roi_w * 4]);
    }

    let (fg_rgb_img, clean_a) = if manual_cutout {
        fast_decontaminate_fg(&roi, 24, 230, false)
    } else if decontaminate {
        fast_decontaminate_fg(&roi, 24, 230, true)
    } else {
        let mut rgb = Vec::with_capacity(roi_w * roi_h * 3);
        let mut a = Vec::with_capacity(roi_w * roi_h);
        for p in roi.pixels() {
            rgb.extend_from_slice(&[p[0], p[1], p[2]]);
            a.push(p[3]);
        }
        (RgbImage::from_raw(roi_w as u32, roi_h as u32, rgb).unwrap(), a)
    };
    let fg_rgb = fg_rgb_img.as_raw();
    let luma_u8: Vec<u8> = fg_rgb
        .chunks_exact(3)
        .map(|c| rgb_luma_u8(c[0], c[1], c[2]))
        .collect();

    let (fg_mask_low, a_mean_low, cw_thr) =
        guided_alpha_div4(&clean_a, roi_w, roi_h, alpha_threshold, manual_cutout);
    let (out_rgb, light_rgb) =
        edge_partitioned_medoid_div4(fg_rgb, &clean_a, roi_w, roi_h, &fg_mask_low);
    let (ridge_cl, w_hr_u8) = detect_highres_ridges(&luma_u8, &clean_a, roi_w, roi_h, false);
    let (out_rgb, d_cl_cell, w_hr_cell) = apply_ridge_reconstruction_div4(
        &out_rgb,
        fg_rgb,
        &luma_u8,
        roi_w,
        roi_h,
        &fg_mask_low,
        &ridge_cl,
        &w_hr_u8,
    );
    let (out_rgb, fg_mask_low) = clean_l_corners_guided(
        &out_rgb,
        &fg_mask_low,
        &light_rgb,
        fg_rgb,
        &clean_a,
        &luma_u8,
        roi_w,
        roi_h,
        &a_mean_low,
        &d_cl_cell,
        &w_hr_cell,
        cw_thr,
        !manual_cutout,
    );

    let mut out = RgbaImage::new(gw_full as u32, gh_full as u32);
    let rgw = gx1 - gx0;
    let rgh = gy1 - gy0;
    for ry in 0..rgh {
        for rx in 0..rgw {
            let i = ry * rgw + rx;
            if fg_mask_low[i] {
                let c = out_rgb[i];
                out.put_pixel((gx0 + rx) as u32, (gy0 + ry) as u32, Rgba([c[0], c[1], c[2], 255]));
            }
        }
    }
    out
}

pub fn guided_downsample_rgb_div4(rgb: &RgbImage) -> RgbImage {
    let (w_full, h_full) = rgb.dimensions();
    let gw = (w_full / 4) as usize;
    let gh = (h_full / 4) as usize;
    if gw < 1 || gh < 1 {
        return rgb.clone();
    }
    let w = gw * 4;
    let h = gh * 4;
    let wf = w_full as usize;
    let src = rgb.as_raw();
    let mut fg_rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let off = y * wf * 3;
        fg_rgb.extend_from_slice(&src[off..off + w * 3]);
    }
    let opaque_a = vec![255u8; w * h];
    let fg_mask_low = vec![true; gw * gh];
    let a_mean_low = vec![1.0f32; gw * gh];
    let luma_u8: Vec<u8> = fg_rgb
        .chunks_exact(3)
        .map(|c| rgb_luma_u8(c[0], c[1], c[2]))
        .collect();

    let (out_rgb, light_rgb) =
        edge_partitioned_medoid_div4(&fg_rgb, &opaque_a, w, h, &fg_mask_low);
    let (ridge_cl, w_hr_u8) = detect_highres_ridges(&luma_u8, &opaque_a, w, h, true);
    let (out_rgb, d_cl_cell, w_hr_cell) = apply_ridge_reconstruction_div4(
        &out_rgb,
        &fg_rgb,
        &luma_u8,
        w,
        h,
        &fg_mask_low,
        &ridge_cl,
        &w_hr_u8,
    );
    let (out_rgb, _) = clean_l_corners_guided(
        &out_rgb,
        &fg_mask_low,
        &light_rgb,
        &fg_rgb,
        &opaque_a,
        &luma_u8,
        w,
        h,
        &a_mean_low,
        &d_cl_cell,
        &w_hr_cell,
        0.48,
        false,
    );

    let mut out = RgbImage::new(gw as u32, gh as u32);
    for gy in 0..gh {
        for gx in 0..gw {
            out.put_pixel(gx as u32, gy as u32, Rgb(out_rgb[gy * gw + gx]));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 2-Stage Pixel-Art Fringe Cleanup (Clean-T=0 Native RGBA v2)
// ---------------------------------------------------------------------------
fn median_u8_f32(vals: &mut [u8]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2] as f32
    } else {
        0.5 * (vals[n / 2 - 1] as f32 + vals[n / 2] as f32)
    }
}

pub fn estimate_bg_rgb(rgba: &RgbaImage) -> [f32; 3] {
    let (w_u, h_u) = rgba.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for p in rgba.pixels() {
        if p[3] < 16 {
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
        }
    }
    if rs.len() < 64 && w > 0 && h > 0 {
        rs.clear();
        gs.clear();
        bs.clear();
        let k = 16usize.min(w).min(h);
        for &(y0, x0) in &[(0, 0), (0, w - k), (h - k, 0), (h - k, w - k)] {
            for y in y0..(y0 + k) {
                for x in x0..(x0 + k) {
                    let p = rgba.get_pixel(x as u32, y as u32);
                    rs.push(p[0]);
                    gs.push(p[1]);
                    bs.push(p[2]);
                }
            }
        }
    }
    [
        median_u8_f32(&mut rs),
        median_u8_f32(&mut gs),
        median_u8_f32(&mut bs),
    ]
}

pub fn shave_hr_fringe(
    rgba: &RgbaImage,
    bg_rgb: [f32; 3],
    bg_tol_hard: f32,
    bg_tol_soft: f32,
    max_shave_px: usize,
) -> RgbaImage {
    let (w_u, h_u) = rgba.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let mut cleaned = rgba.clone();
    let raw = cleaned.as_raw();
    let mut grown = vec![false; w * h];
    let mut cand = vec![false; w * h];
    for i in 0..w * h {
        let a = raw[i * 4 + 3];
        if a < 32 {
            grown[i] = true;
        } else {
            let dr = (raw[i * 4] as f32 - bg_rgb[0]).abs();
            let dg = (raw[i * 4 + 1] as f32 - bg_rgb[1]).abs();
            let db = (raw[i * 4 + 2] as f32 - bg_rgb[2]).abs();
            let dist = dr.max(dg).max(db);
            if dist <= bg_tol_hard || (a < 225 && dist <= bg_tol_soft) {
                cand[i] = true;
            }
        }
    }

    for _ in 0..max_shave_px {
        let mut changed = false;
        let prev = grown.clone();
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if prev[idx] || !cand[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                'nb: for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        if prev[yy * w + xx] {
                            grown[idx] = true;
                            changed = true;
                            break 'nb;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let out = cleaned.as_mut();
    for i in 0..w * h {
        if grown[i] && out[i * 4 + 3] >= 32 {
            out[i * 4 + 3] = 0;
        }
    }
    cleaned
}

pub fn clean_post_fringe_1x(
    sprite: &RgbaImage,
    bg_rgb: [f32; 3],
    post_bg_tol: f32,
) -> RgbaImage {
    let (w_u, h_u) = sprite.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let mut out = sprite.clone();

    for _ in 0..2 {
        let raw = out.as_raw();
        let fg: Vec<bool> = (0..w * h).map(|i| raw[i * 4 + 3] > 127).collect();
        let mut interior = vec![false; w * h];
        for y in 0..h {
            let ym = clamp_idx(y as isize - 1, h);
            let yp = clamp_idx(y as isize + 1, h);
            for x in 0..w {
                let idx = y * w + x;
                if !fg[idx] {
                    continue;
                }
                let xm = clamp_idx(x as isize - 1, w);
                let xp = clamp_idx(x as isize + 1, w);
                if fg[ym * w + x] && fg[yp * w + x] && fg[y * w + xm] && fg[y * w + xp] {
                    interior[idx] = true;
                }
            }
        }
        let s_dist: Vec<f32> = (0..w * h)
            .map(|i| {
                (raw[i * 4] as f32 - bg_rgb[0])
                    .abs()
                    .max((raw[i * 4 + 1] as f32 - bg_rgb[1]).abs())
                    .max((raw[i * 4 + 2] as f32 - bg_rgb[2]).abs())
            })
            .collect();
        let int_bg_like: Vec<bool> = (0..w * h)
            .map(|i| interior[i] && s_dist[i] <= post_bg_tol + 24.0)
            .collect();

        let mut orphan = vec![false; w * h];
        let mut any_orphan = false;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if !fg[idx] || interior[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut near_int_bg = false;
                'chk: for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        if int_bg_like[yy * w + xx] {
                            near_int_bg = true;
                            break 'chk;
                        }
                    }
                }
                if near_int_bg {
                    continue;
                }
                if s_dist[idx] <= post_bg_tol + 8.0 {
                    orphan[idx] = true;
                    any_orphan = true;
                    continue;
                }
                if s_dist[idx] > 135.0 {
                    continue;
                }
                let p = [
                    raw[idx * 4] as f32,
                    raw[idx * 4 + 1] as f32,
                    raw[idx * 4 + 2] as f32,
                ];
                let mut close_int = false;
                let mut best_q = p;
                let mut best_d2 = -1.0f32;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        let ni = yy * w + xx;
                        if !fg[ni] {
                            continue;
                        }
                        let nc = [
                            raw[ni * 4] as f32,
                            raw[ni * 4 + 1] as f32,
                            raw[ni * 4 + 2] as f32,
                        ];
                        if interior[ni] {
                            let md = (nc[0] - p[0])
                                .abs()
                                .max((nc[1] - p[1]).abs())
                                .max((nc[2] - p[2]).abs());
                            if md <= 32.0 {
                                close_int = true;
                            }
                        }
                        let d2 = (nc[0] - bg_rgb[0]).powi(2)
                            + (nc[1] - bg_rgb[1]).powi(2)
                            + (nc[2] - bg_rgb[2]).powi(2);
                        if d2 > best_d2 {
                            best_d2 = d2;
                            best_q = nc;
                        }
                    }
                }
                if close_int || best_d2 < 0.0 {
                    continue;
                }
                let v = [
                    bg_rgb[0] - best_q[0],
                    bg_rgb[1] - best_q[1],
                    bg_rgb[2] - best_q[2],
                ];
                let v_norm2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                if v_norm2 < 110.0 * 110.0 {
                    continue;
                }
                let t = ((p[0] - best_q[0]) * v[0]
                    + (p[1] - best_q[1]) * v[1]
                    + (p[2] - best_q[2]) * v[2])
                    / v_norm2;
                if t >= 0.42 {
                    let tc = t.clamp(0.0, 1.0);
                    let err = (p[0] - (best_q[0] + tc * v[0]))
                        .abs()
                        .max((p[1] - (best_q[1] + tc * v[1])).abs())
                        .max((p[2] - (best_q[2] + tc * v[2])).abs());
                    if err <= 24.0 {
                        orphan[idx] = true;
                        any_orphan = true;
                    }
                }
            }
        }
        if !any_orphan {
            break;
        }
        let m = out.as_mut();
        for i in 0..w * h {
            if orphan[i] {
                m[i * 4 + 3] = 0;
            }
        }
    }

    // Prune <=2px 8-connected foreground islands
    let mut visited = vec![false; w * h];
    let mut q = VecDeque::new();
    let mut comp = Vec::new();
    let mut to_clear = Vec::new();
    {
        let raw = out.as_raw();
        for y in 0..h {
            for x in 0..w {
                let start = y * w + x;
                if visited[start] || raw[start * 4 + 3] <= 127 {
                    continue;
                }
                visited[start] = true;
                comp.clear();
                q.clear();
                q.push_back((x, y));
                while let Some((cx, cy)) = q.pop_front() {
                    comp.push(cy * w + cx);
                    for dy in -1isize..=1 {
                        let ny = cy as isize + dy;
                        if ny < 0 || ny >= h as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx = cx as isize + dx;
                            if nx < 0 || nx >= w as isize {
                                continue;
                            }
                            let ni = ny as usize * w + nx as usize;
                            if !visited[ni] && raw[ni * 4 + 3] > 127 {
                                visited[ni] = true;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
                if comp.len() <= 2 {
                    to_clear.extend_from_slice(&comp);
                }
            }
        }
    }
    let m = out.as_mut();
    for idx in to_clear {
        m[idx * 4 + 3] = 0;
    }
    for px in m.chunks_exact_mut(4) {
        if px[3] == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Auto pixel-grid pitch detection (`grid_mode: "auto"`) + non-div4 RGBA helpers
// ---------------------------------------------------------------------------

/// Estimate uniform integer pixel block size via RGB gradient peak spacing.
pub fn detect_pixel_scale(img: &DynamicImage) -> u32 {
    let rgb = img.to_rgb8();
    let (ow, oh) = rgb.dimensions();
    let (w, h) = (ow as usize, oh as usize);
    if h < 8 || w < 8 {
        return 1;
    }
    let raw = rgb.as_raw();
    let mut h_prof = vec![0.0f64; w - 1];
    for y in 0..h {
        let row = y * w;
        for x in 0..(w - 1) {
            let a = (row + x) * 3;
            let b = a + 3;
            let dr = raw[a] as f64 - raw[b] as f64;
            let dg = raw[a + 1] as f64 - raw[b + 1] as f64;
            let db = raw[a + 2] as f64 - raw[b + 2] as f64;
            h_prof[x] += (dr * dr + dg * dg + db * db).sqrt();
        }
    }
    let mut v_prof = vec![0.0f64; h - 1];
    for y in 0..(h - 1) {
        let r0 = y * w;
        let r1 = (y + 1) * w;
        for x in 0..w {
            let a = (r0 + x) * 3;
            let b = (r1 + x) * 3;
            let dr = raw[a] as f64 - raw[b] as f64;
            let dg = raw[a + 1] as f64 - raw[b + 1] as f64;
            let db = raw[a + 2] as f64 - raw[b + 2] as f64;
            v_prof[y] += (dr * dr + dg * dg + db * db).sqrt();
        }
    }

    fn find_peaks(arr: &[f64]) -> Vec<usize> {
        let mut peaks = Vec::new();
        let n = arr.len();
        let mut i = 1usize;
        while i + 1 < n {
            if arr[i] > 0.0 && arr[i] > arr[i - 1] {
                let mut ahead = i + 1;
                while ahead + 1 < n && arr[ahead] == arr[i] {
                    ahead += 1;
                }
                if arr[ahead] < arr[i] {
                    peaks.push((i + ahead - 1) / 2);
                }
                i = ahead;
            } else {
                i += 1;
            }
        }
        peaks
    }

    let hp = find_peaks(&h_prof);
    let vp = find_peaks(&v_prof);
    if hp.len() < 2 || vp.len() < 2 {
        return 1;
    }
    fn median_diff(peaks: &[usize]) -> f64 {
        let mut diffs: Vec<f64> = peaks.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        diffs.sort_by(|a, b| a.total_cmp(b));
        let n = diffs.len();
        if n % 2 == 1 {
            diffs[n / 2]
        } else {
            0.5 * (diffs[n / 2 - 1] + diffs[n / 2])
        }
    }
    let med_h = median_diff(&hp);
    let med_v = median_diff(&vp);
    if med_h <= 0.0 || med_v <= 0.0 || !med_h.is_finite() || !med_v.is_finite() {
        return 1;
    }
    let dw = ((ow as f64 / med_h).round() as u32).max(1);
    let dh = ((oh as f64 / med_v).round() as u32).max(1);
    let sx = ((ow as f64 / dw as f64).round() as u32).max(1);
    let sy = ((oh as f64 / dh as f64).round() as u32).max(1);
    sx.max(sy).max(1)
}

/// Propagate nearest opaque (`alpha > 0`) foreground RGB into transparent pixels via BFS,
/// eliminating dark edge bleed during non-`div4` `NEAREST` RGB downscaling.
pub fn propagate_nearest_fg(rgba: &RgbaImage) -> RgbImage {
    let (w_u, h_u) = rgba.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let raw = rgba.as_raw();
    let mut rgb = vec![0u8; w * h * 3];
    let mut filled = vec![false; w * h];
    let mut q = VecDeque::new();
    let mut any_op = false;
    let mut any_tr = false;

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            rgb[i * 3] = raw[i * 4];
            rgb[i * 3 + 1] = raw[i * 4 + 1];
            rgb[i * 3 + 2] = raw[i * 4 + 2];
            if raw[i * 4 + 3] > 0 {
                filled[i] = true;
                any_op = true;
            } else {
                any_tr = true;
            }
        }
    }

    if any_op && any_tr {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if !filled[i] {
                    continue;
                }
                let mut border = false;
                for (dy, dx) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let ny = y as isize + dy;
                    let nx = x as isize + dx;
                    if ny >= 0
                        && nx >= 0
                        && (ny as usize) < h
                        && (nx as usize) < w
                        && !filled[ny as usize * w + nx as usize]
                    {
                        border = true;
                        break;
                    }
                }
                if border {
                    q.push_back((x, y));
                }
            }
        }
        while let Some((cx, cy)) = q.pop_front() {
            let ci = cy * w + cx;
            let c = [rgb[ci * 3], rgb[ci * 3 + 1], rgb[ci * 3 + 2]];
            for (dy, dx) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let ny = cy as isize + dy;
                let nx = cx as isize + dx;
                if ny >= 0 && nx >= 0 && (ny as usize) < h && (nx as usize) < w {
                    let ni = ny as usize * w + nx as usize;
                    if !filled[ni] {
                        filled[ni] = true;
                        rgb[ni * 3] = c[0];
                        rgb[ni * 3 + 1] = c[1];
                        rgb[ni * 3 + 2] = c[2];
                        q.push_back((nx as usize, ny as usize));
                    }
                }
            }
        }
    }

    RgbImage::from_raw(w_u, h_u, rgb).unwrap()
}

/// Area-box downscale of an 8-bit single channel matching `PIL.Image.Resampling.BOX`.
pub fn box_downscale_l8(src: &[u8], ow: u32, oh: u32, nw: u32, nh: u32) -> Vec<u8> {
    if ow == nw && oh == nh {
        return src.to_vec();
    }
    let (ow_f, oh_f) = (ow as f64, oh as f64);
    let (nw_u, nh_u) = (nw as usize, nh as usize);
    let ow_u = ow as usize;
    let mut out = vec![0u8; nw_u * nh_u];
    for y in 0..nh_u {
        let sy0 = (y as f64) * oh_f / (nh as f64);
        let sy1 = ((y + 1) as f64) * oh_f / (nh as f64);
        let iy0 = (sy0.floor() as usize).min(oh as usize - 1);
        let iy1 = (sy1.ceil() as usize).min(oh as usize).max(iy0 + 1);
        for x in 0..nw_u {
            let sx0 = (x as f64) * ow_f / (nw as f64);
            let sx1 = ((x + 1) as f64) * ow_f / (nw as f64);
            let ix0 = (sx0.floor() as usize).min(ow_u - 1);
            let ix1 = (sx1.ceil() as usize).min(ow_u).max(ix0 + 1);
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for sy in iy0..iy1 {
                let wy = ((sy + 1) as f64).min(sy1) - (sy as f64).max(sy0);
                if wy <= 0.0 {
                    continue;
                }
                let row = sy * ow_u;
                for sx in ix0..ix1 {
                    let wx = ((sx + 1) as f64).min(sx1) - (sx as f64).max(sx0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let ww = wx * wy;
                    sum += src[row + sx] as f64 * ww;
                    wsum += ww;
                }
            }
            out[y * nw_u + x] = if wsum > 0.0 {
                (sum / wsum).round().clamp(0.0, 255.0) as u8
            } else {
                0
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uniform_4x4_pixel_art_is_bit_identical() {
        let (gw, gh) = (16u32, 16u32);
        let mut src = RgbaImage::new(gw * 4, gh * 4);
        for gy in 0..gh {
            for gx in 0..gw {
                let p = if gx >= 3 && gx <= 12 && gy >= 2 && gy <= 13 {
                    if gx == 3 || gx == 12 || gy == 2 || gy == 13 {
                        Rgba([20, 16, 24, 255])
                    } else {
                        Rgba([210, 140, 90, 255])
                    }
                } else {
                    Rgba([0, 0, 0, 0])
                };
                for dy in 0..4 {
                    for dx in 0..4 {
                        src.put_pixel(gx * 4 + dx, gy * 4 + dy, p);
                    }
                }
            }
        }
        let down = guided_downsample_rgba_div4(&src, 0.6, false, true);
        assert_eq!(down.dimensions(), (gw, gh));
        for gy in 0..gh {
            for gx in 0..gw {
                assert_eq!(down.get_pixel(gx, gy), src.get_pixel(gx * 4 + 1, gy * 4 + 1));
            }
        }
    }

    #[test]
    fn test_detect_pixel_scale_4x_checker() {
        let mut img = RgbImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                    Rgb([30, 30, 30])
                } else {
                    Rgb([220, 220, 220])
                };
                img.put_pixel(x, y, c);
            }
        }
        assert_eq!(detect_pixel_scale(&DynamicImage::ImageRgb8(img)), 4);
    }

    #[test]
    fn test_manual_cutout_preserves_box_alpha() {
        let mut src = RgbaImage::new(32, 32);
        for y in 8..24 {
            for x in 8..24 {
                src.put_pixel(x, y, Rgba([180, 60, 80, 255]));
            }
        }
        let down = guided_downsample_rgba_div4(&src, 0.9, true, true);
        assert_eq!(down.dimensions(), (8, 8));
        assert_eq!(down.get_pixel(2, 2)[3], 255);
        assert_eq!(down.get_pixel(1, 2)[3], 0);
    }
}
