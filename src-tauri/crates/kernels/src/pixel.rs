//! Pure-Rust pixel-art & palette post-processing kernels.
//!
//! - `mode_downscale`: O(f^2 log f^2) block-mode downscaling with tie-break by distance to block mean.
//! - `remap_palette`: chroma-weighted Oklab perceptual remapping with edge-aware Potts spatial
//!   coherence (eliminates Voronoi boundary chatter on flat/subtle-gradient regions while keeping
//!   1px outlines and sharp edges intact) and border-banded Bayer ordered dithering.

use std::collections::HashMap;

use image::imageops::FilterType;
use image::RgbaImage;

use crate::error::KernelError;

/// Mild chroma weight in Oklab `(L, w*a, w*b)` so hue fidelity stays crisp without overriding value in darks.
pub const OKLAB_CHROMA_WEIGHT: f32 = 1.15;

/// Exact sRGB [0..255] -> Oklab `[L, a, b]` (Björn Ottosson).
#[inline]
pub fn srgb_u8_to_oklab(r: u8, g: u8, b: u8) -> [f32; 3] {
    #[inline]
    fn lin(c: u8) -> f32 {
        let v = c as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }
    static LIN: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let lut = LIN.get_or_init(|| std::array::from_fn(|i| lin(i as u8)));
    let rl = lut[r as usize];
    let gl = lut[g as usize];
    let bl = lut[b as usize];

    let l = (0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl).max(0.0).cbrt();
    let m = (0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl).max(0.0).cbrt();
    let s = (0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl).max(0.0).cbrt();

    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

#[inline]
pub fn srgb_u8_to_oklab_weighted(r: u8, g: u8, b: u8) -> [f32; 3] {
    let lab = srgb_u8_to_oklab(r, g, b);
    [lab[0], lab[1] * OKLAB_CHROMA_WEIGHT, lab[2] * OKLAB_CHROMA_WEIGHT]
}

/// Shrink an `h x w` RGB image by integer factor `f = h / out_size` (`h == w`, `f * out_size == h`),
/// each output pixel taking the most frequent exact RGB in its `f x f` block (tie-break: closest
/// Euclidean RGB distance to block mean). Matches `pixelpost.mode_downscale` 1:1.
pub fn mode_downscale(h: usize, w: usize, out_size: usize, rgb: &[u8]) -> Result<Vec<u8>, String> {
    if h != w || out_size == 0 || h % out_size != 0 {
        return Err("mode_downscale requires square image with integer downscale factor".into());
    }
    if rgb.len() < h * w * 3 {
        return Err("mode_downscale: rgb buffer too small".into());
    }
    let f = h / out_size;
    let blk_n = f * f;
    let mut out = vec![0u8; out_size * out_size * 3];
    let mut keys = vec![0u32; blk_n];

    for oy in 0..out_size {
        let sy0 = oy * f;
        for ox in 0..out_size {
            let sx0 = ox * f;
            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut idx = 0usize;
            for dy in 0..f {
                let row = (sy0 + dy) * w + sx0;
                for dx in 0..f {
                    let o = (row + dx) * 3;
                    let r = rgb[o];
                    let g = rgb[o + 1];
                    let b = rgb[o + 2];
                    sum_r += r as f32;
                    sum_g += g as f32;
                    sum_b += b as f32;
                    keys[idx] = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                    idx += 1;
                }
            }
            let inv_n = 1.0 / (blk_n as f32);
            let mr = sum_r * inv_n;
            let mg = sum_g * inv_n;
            let mb = sum_b * inv_n;

            keys.sort_unstable();
            let mut best_key = keys[0];
            let mut best_score = f32::NEG_INFINITY;

            let mut i = 0usize;
            while i < blk_n {
                let k = keys[i];
                let mut j = i + 1;
                while j < blk_n && keys[j] == k {
                    j += 1;
                }
                let cnt = (j - i) as f32;
                let dr = ((k >> 16) & 255) as f32 - mr;
                let dg = ((k >> 8) & 255) as f32 - mg;
                let db = (k & 255) as f32 - mb;
                let score = cnt - (dr * dr + dg * dg + db * db).sqrt() * 1e-3;
                if score > best_score {
                    best_score = score;
                    best_key = k;
                }
                i = j;
            }

            let dst = (oy * out_size + ox) * 3;
            out[dst] = ((best_key >> 16) & 255) as u8;
            out[dst + 1] = ((best_key >> 8) & 255) as u8;
            out[dst + 2] = (best_key & 255) as u8;
        }
    }
    Ok(out)
}

/// Build normalized Bayer matrix in `[-0.5, +0.5)` matching `pixelpost._bayer_normalized(level)`.
fn bayer_normalized(level: u32) -> (usize, Vec<f32>) {
    let mut m: Vec<u32> = vec![0];
    let mut sz = 1usize;
    for _ in 0..level {
        let nsz = sz * 2;
        let mut nm = vec![0u32; nsz * nsz];
        for y in 0..sz {
            for x in 0..sz {
                let v = 4 * m[y * sz + x];
                nm[y * nsz + x] = v;
                nm[y * nsz + (x + sz)] = v + 2;
                nm[(y + sz) * nsz + x] = v + 3;
                nm[(y + sz) * nsz + (x + sz)] = v + 1;
            }
        }
        m = nm;
        sz = nsz;
    }
    let denom = (sz * sz) as f32;
    let out: Vec<f32> = m.into_iter().map(|v| (v as f32 + 0.5) / denom - 0.5).collect();
    (sz, out)
}

fn nearest_indices_u8(
    rgb: &[u8],
    pal_pts: &[[f32; 3]],
    perceptual: bool,
    cache: &mut HashMap<u32, u16>,
) -> Vec<u16> {
    let n_pix = rgb.len() / 3;
    let mut out = vec![0u16; n_pix];
    for p in 0..n_pix {
        let r = rgb[p * 3];
        let g = rgb[p * 3 + 1];
        let b = rgb[p * 3 + 2];
        let key = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        if let Some(&cached) = cache.get(&key) {
            out[p] = cached;
            continue;
        }
        let q = if perceptual {
            srgb_u8_to_oklab_weighted(r, g, b)
        } else {
            [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
        };
        let mut best_i = 0u16;
        let mut best_d = f32::INFINITY;
        for (i, pt) in pal_pts.iter().enumerate() {
            let d0 = q[0] - pt[0];
            let d1 = q[1] - pt[1];
            let d2 = q[2] - pt[2];
            let d = d0 * d0 + d1 * d1 + d2 * d2;
            if d < best_d {
                best_d = d;
                best_i = i as u16;
            }
        }
        cache.insert(key, best_i);
        out[p] = best_i;
    }
    out
}

/// Edge-aware spatial-coherent Oklab remapping (checkerboard Potts MRF relaxation).
///
/// Minimizes `dist(p, c) + smooth_strength * sum_{q in N4(p)} w_edge(p, q) * [label(q) != c]`
/// over the top-4 nearest palette candidates per pixel. Across sharp source edges (`dE >> edge_sigma`)
/// `w_edge -> 0`, preserving 1px outlines and crisp details; inside flat/gently-shaded regions
/// `w_edge -> 1`, eliminating Voronoi boundary chatter.
fn remap_indices_spatial_oklab(
    h: usize,
    w: usize,
    rgb: &[u8],
    pal_pts: &[[f32; 3]],
) -> Vec<u16> {
    const TOP_M: usize = 4;
    const SMOOTH_STRENGTH: f32 = 0.008;
    const EDGE_SIGMA: f32 = 0.025;
    const ITERS: usize = 2;

    let n_pix = h * w;
    let k = pal_pts.len();
    let m = TOP_M.min(k);

    let mut src_lab = vec![[0.0f32; 3]; n_pix];
    let mut cand_idx = vec![[0u16; TOP_M]; n_pix];
    let mut cand_dist = vec![[f32::INFINITY; TOP_M]; n_pix];

    let mut cache: HashMap<u32, ([u16; TOP_M], [f32; TOP_M])> = HashMap::with_capacity(4096);
    for p in 0..n_pix {
        let r = rgb[p * 3];
        let g = rgb[p * 3 + 1];
        let b = rgb[p * 3 + 2];
        let lab = srgb_u8_to_oklab(r, g, b);
        src_lab[p] = lab;

        let key = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        if let Some(&(ci, cd)) = cache.get(&key) {
            cand_idx[p] = ci;
            cand_dist[p] = cd;
            continue;
        }
        let q = [
            lab[0],
            lab[1] * OKLAB_CHROMA_WEIGHT,
            lab[2] * OKLAB_CHROMA_WEIGHT,
        ];
        let mut best_i = [0u16; TOP_M];
        let mut best_d = [f32::INFINITY; TOP_M];
        for (i, pt) in pal_pts.iter().enumerate() {
            let d0 = q[0] - pt[0];
            let d1 = q[1] - pt[1];
            let d2 = q[2] - pt[2];
            let d2_val = d0 * d0 + d1 * d1 + d2 * d2;
            if d2_val < best_d[m - 1] {
                let mut pos = m - 1;
                while pos > 0 && d2_val < best_d[pos - 1] {
                    best_d[pos] = best_d[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    pos -= 1;
                }
                best_d[pos] = d2_val;
                best_i[pos] = i as u16;
            }
        }
        for slot in 0..m {
            best_d[slot] = best_d[slot].sqrt();
        }
        cache.insert(key, (best_i, best_d));
        cand_idx[p] = best_i;
        cand_dist[p] = best_d;
    }

    let inv_sig2 = 1.0f32 / (EDGE_SIGMA * EDGE_SIGMA);
    let mut w_vert = vec![0.0f32; (h - 1) * w];
    for y in 0..(h - 1) {
        let row0 = y * w;
        let row1 = (y + 1) * w;
        for x in 0..w {
            let a = src_lab[row0 + x];
            let b = src_lab[row1 + x];
            let d2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
            w_vert[row0 + x] = (-d2 * inv_sig2).exp();
        }
    }
    let mut w_horiz = vec![0.0f32; h * (w - 1)];
    for y in 0..h {
        let row = y * w;
        let hrow = y * (w - 1);
        for x in 0..(w - 1) {
            let a = src_lab[row + x];
            let b = src_lab[row + x + 1];
            let d2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
            w_horiz[hrow + x] = (-d2 * inv_sig2).exp();
        }
    }

    let mut labels: Vec<u16> = (0..n_pix).map(|p| cand_idx[p][0]).collect();

    for _ in 0..ITERS {
        for parity in 0..2 {
            for y in 0..h {
                let row = y * w;
                let hrow = y * (w - 1);
                let mut x = (y + parity) & 1;
                while x < w {
                    let p = row + x;
                    let max_pen = SMOOTH_STRENGTH * 4.0;
                    if cand_dist[p][1] - cand_dist[p][0] > max_pen {
                        x += 2;
                        continue;
                    }
                    let (wu, lu) = if y > 0 {
                        (w_vert[(y - 1) * w + x], labels[(y - 1) * w + x])
                    } else {
                        (0.0, u16::MAX)
                    };
                    let (wd, ld) = if y + 1 < h {
                        (w_vert[row + x], labels[(y + 1) * w + x])
                    } else {
                        (0.0, u16::MAX)
                    };
                    let (wl, ll) = if x > 0 {
                        (w_horiz[hrow + x - 1], labels[p - 1])
                    } else {
                        (0.0, u16::MAX)
                    };
                    let (wr, lr) = if x + 1 < w {
                        (w_horiz[hrow + x], labels[p + 1])
                    } else {
                        (0.0, u16::MAX)
                    };

                    let mut best_c = labels[p];
                    let mut best_cost = f32::INFINITY;
                    for slot in 0..m {
                        let c = cand_idx[p][slot];
                        let mut pen = 0.0f32;
                        if wu > 0.0 && lu != c {
                            pen += wu;
                        }
                        if wd > 0.0 && ld != c {
                            pen += wd;
                        }
                        if wl > 0.0 && ll != c {
                            pen += wl;
                        }
                        if wr > 0.0 && lr != c {
                            pen += wr;
                        }
                        let cost = cand_dist[p][slot] + SMOOTH_STRENGTH * pen;
                        if cost < best_cost {
                            best_cost = cost;
                            best_c = c;
                        }
                    }
                    labels[p] = best_c;
                    x += 2;
                }
            }
        }
    }

    labels
}

/// Remap an `h x w` RGB u8 image onto `pal_u8 [k * 3]` (writing `out_pal_u8 [k * 3]`)
/// with chroma-weighted Oklab perceptual matching, edge-aware spatial coherence (when
/// perceptual and undithered), and border-banded Bayer dithering.
pub fn remap_palette(
    h: usize,
    w: usize,
    rgb: &[u8],
    pal_u8: &[u8],
    out_pal_u8: &[u8],
    perceptual: bool,
    bayer_order: u32,
    dither_amount: f32,
    dither_band_width: usize,
) -> Result<Vec<u8>, String> {
    let n_pix = h * w;
    if rgb.len() < n_pix * 3 {
        return Err("remap_palette: rgb buffer too small".into());
    }
    let k = pal_u8.len() / 3;
    if k == 0 || out_pal_u8.len() < k * 3 {
        return Err("remap_palette: empty or mismatched palette".into());
    }

    let pal_pts: Vec<[f32; 3]> = (0..k)
        .map(|i| {
            let r = pal_u8[i * 3];
            let g = pal_u8[i * 3 + 1];
            let b = pal_u8[i * 3 + 2];
            if perceptual {
                srgb_u8_to_oklab_weighted(r, g, b)
            } else {
                [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
            }
        })
        .collect();

    let mut cache: HashMap<u32, u16> = HashMap::with_capacity(4096);
    let final_idx = if bayer_order >= 2 && dither_amount > 0.0 {
        let level = (bayer_order as f32).log2().round().max(1.0) as u32;
        let (psz, pat) = bayer_normalized(level);
        let scale = 255.0 * dither_amount;

        let base_idx = if dither_band_width > 0 {
            Some(nearest_indices_u8(rgb, &pal_pts, perceptual, &mut cache))
        } else {
            None
        };

        let r_band = dither_band_width as isize;
        let area = ((2 * dither_band_width + 1) * (2 * dither_band_width + 1)) as f32;
        let mut dithered = vec![0u8; n_pix * 3];

        for y in 0..h {
            let py = y % psz;
            for x in 0..w {
                let p = y * w + x;
                let mut dm = scale * pat[py * psz + (x % psz)];
                if let Some(ref idx) = base_idx {
                    let center = idx[p];
                    let mut same = 0u32;
                    for dy in -r_band..=r_band {
                        let ny = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                        let row = ny * w;
                        for dx in -r_band..=r_band {
                            let nx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                            if idx[row + nx] == center {
                                same += 1;
                            }
                        }
                    }
                    let band = (2.0 - 2.0 * (same as f32) / area).min(1.0);
                    dm *= band;
                }
                let o = p * 3;
                dithered[o] = (rgb[o] as f32 + dm).clamp(0.0, 255.0) as u8;
                dithered[o + 1] = (rgb[o + 1] as f32 + dm).clamp(0.0, 255.0) as u8;
                dithered[o + 2] = (rgb[o + 2] as f32 + dm).clamp(0.0, 255.0) as u8;
            }
        }
        nearest_indices_u8(&dithered, &pal_pts, perceptual, &mut cache)
    } else if perceptual && h >= 2 && w >= 2 && k >= 2 {
        remap_indices_spatial_oklab(h, w, rgb, &pal_pts)
    } else {
        nearest_indices_u8(rgb, &pal_pts, perceptual, &mut cache)
    };

    let mut out = vec![0u8; n_pix * 3];
    for p in 0..n_pix {
        let ci = (final_idx[p] as usize) * 3;
        let o = p * 3;
        out[o] = out_pal_u8[ci];
        out[o + 1] = out_pal_u8[ci + 1];
        out[o + 2] = out_pal_u8[ci + 2];
    }
    Ok(out)
}

/// Composite an `h x w` straight-alpha RGBA u8 buffer over opaque white `(255, 255, 255)`,
/// returning a flat `w * h * 3` RGB u8 buffer. Uses exact integer rounding matching
/// `pixel_post::to_white_rgb`.
pub fn to_white_rgb(w: usize, h: usize, rgba: &[u8]) -> Result<Vec<u8>, KernelError> {
    let npix = w
        .checked_mul(h)
        .ok_or_else(|| KernelError::invalid("to_white_rgb: dimensions overflow"))?;
    let expected = npix
        .checked_mul(4)
        .ok_or_else(|| KernelError::invalid("to_white_rgb: byte length overflow"))?;
    if rgba.len() != expected {
        return Err(KernelError::invalid(format!(
            "to_white_rgb: expected {} bytes ({}x{}x4), got {}",
            expected,
            w,
            h,
            rgba.len()
        )));
    }
    let mut out = Vec::with_capacity(npix * 3);
    for px in rgba.chunks_exact(4) {
        let a = px[3] as u32;
        let inv = 255 - a;
        out.push(((px[0] as u32 * a + 255 * inv + 127) / 255) as u8);
        out.push(((px[1] as u32 * a + 255 * inv + 127) / 255) as u8);
        out.push(((px[2] as u32 * a + 255 * inv + 127) / 255) as u8);
    }
    Ok(out)
}

#[inline]
fn blend_over_rgba(bg: [u8; 4], fg: [u8; 4]) -> [u8; 4] {
    let sa = fg[3];
    if sa == 255 {
        return fg;
    }
    if sa == 0 {
        return bg;
    }
    let da = bg[3];
    if da == 0 {
        return fg;
    }
    let af = sa as f32 / 255.0;
    let ab = da as f32 / 255.0;
    let k = ab * (1.0 - af);
    let out_a = af + k;
    if out_a <= 1e-6 {
        return [0, 0, 0, 0];
    }
    let r = ((fg[0] as f32 * af + bg[0] as f32 * k) / out_a).round().clamp(0.0, 255.0) as u8;
    let g = ((fg[1] as f32 * af + bg[1] as f32 * k) / out_a).round().clamp(0.0, 255.0) as u8;
    let b = ((fg[2] as f32 * af + bg[2] as f32 * k) / out_a).round().clamp(0.0, 255.0) as u8;
    let a = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    [r, g, b, a]
}

/// Straight-alpha Porter-Duff `source-over` compositing of `fg_rgba` over `bg_rgba` (both `w x h`).
pub fn composite_rgba(
    w: usize,
    h: usize,
    bg_rgba: &[u8],
    fg_rgba: &[u8],
) -> Result<Vec<u8>, KernelError> {
    composite_rgba_at(w, h, bg_rgba, w, h, fg_rgba, 0, 0)
}

/// Straight-alpha Porter-Duff `source-over` compositing of `fg_rgba` (`fg_w x fg_h`) placed at
/// `(dst_x, dst_y)` onto `bg_rgba` (`bg_w x bg_h`), clipping cleanly to the background bounds.
#[allow(clippy::too_many_arguments)]
pub fn composite_rgba_at(
    bg_w: usize,
    bg_h: usize,
    bg_rgba: &[u8],
    fg_w: usize,
    fg_h: usize,
    fg_rgba: &[u8],
    dst_x: isize,
    dst_y: isize,
) -> Result<Vec<u8>, KernelError> {
    let bg_expected = bg_w
        .checked_mul(bg_h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| KernelError::invalid("composite_rgba: background dimensions overflow"))?;
    let fg_expected = fg_w
        .checked_mul(fg_h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| KernelError::invalid("composite_rgba: foreground dimensions overflow"))?;
    if bg_rgba.len() != bg_expected {
        return Err(KernelError::invalid(format!(
            "composite_rgba: background expected {} bytes, got {}",
            bg_expected,
            bg_rgba.len()
        )));
    }
    if fg_rgba.len() != fg_expected {
        return Err(KernelError::invalid(format!(
            "composite_rgba: foreground expected {} bytes, got {}",
            fg_expected,
            fg_rgba.len()
        )));
    }
    let mut out = bg_rgba.to_vec();
    if bg_w == 0 || bg_h == 0 || fg_w == 0 || fg_h == 0 {
        return Ok(out);
    }
    let x0 = dst_x.max(0);
    let y0 = dst_y.max(0);
    let x1 = (dst_x + fg_w as isize).min(bg_w as isize);
    let y1 = (dst_y + fg_h as isize).min(bg_h as isize);
    if x0 >= x1 || y0 >= y1 {
        return Ok(out);
    }
    for by in y0..y1 {
        let fy = (by - dst_y) as usize;
        let bg_row = (by as usize) * bg_w;
        let fg_row = fy * fg_w;
        for bx in x0..x1 {
            let fx = (bx - dst_x) as usize;
            let bo = (bg_row + bx as usize) * 4;
            let fo = (fg_row + fx) * 4;
            let blended = blend_over_rgba(
                [out[bo], out[bo + 1], out[bo + 2], out[bo + 3]],
                [fg_rgba[fo], fg_rgba[fo + 1], fg_rgba[fo + 2], fg_rgba[fo + 3]],
            );
            out[bo..bo + 4].copy_from_slice(&blended);
        }
    }
    Ok(out)
}

/// One labelled RGBA tile input for [`contact_sheet`].
#[derive(Clone, Copy, Debug)]
pub struct RgbaTile<'a> {
    pub label: &'a str,
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

/// Pure owned RGBA buffer (`width * height * 4` row-major bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

fn draw_text_rgba(
    buf: &mut [u8],
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    text: &str,
    color: [u8; 4],
    scale: u32,
) {
    let mut cx = x0;
    for ch in text.chars() {
        let rows = crate::preview3d::glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + (ry as u32) * scale + sy;
                            if px < w && py < h {
                                let o = ((py * w + px) * 4) as usize;
                                buf[o..o + 4].copy_from_slice(&color);
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
        if cx >= w {
            break;
        }
    }
}

/// Compose a labelled grid of RGBA images into an RGBA contact sheet with an optional title.
///
/// Each tile is aspect-fitted into the first tile's `(width, height)` cell (nearest scaling when
/// upscaling, Lanczos3 when downscaling) and alpha-composited onto `[36, 36, 42, 255]`.
pub fn contact_sheet(
    tiles: &[RgbaTile<'_>],
    title: &str,
    cols: usize,
) -> Result<RgbaBuffer, KernelError> {
    if tiles.is_empty() {
        return Err(KernelError::invalid("contact_sheet: at least one tile is required"));
    }
    for (i, t) in tiles.iter().enumerate() {
        if t.width == 0 || t.height == 0 {
            return Err(KernelError::invalid(format!(
                "contact_sheet: tile {} has zero dimensions",
                i
            )));
        }
        let expected = (t.width as usize)
            .checked_mul(t.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| KernelError::invalid("contact_sheet: tile dimensions overflow"))?;
        if t.rgba.len() != expected {
            return Err(KernelError::invalid(format!(
                "contact_sheet: tile {} expected {} RGBA bytes, got {}",
                i,
                expected,
                t.rgba.len()
            )));
        }
    }

    const SHEET_BG: [u8; 4] = [24, 24, 28, 255];
    const TILE_BG: [u8; 4] = [36, 36, 42, 255];

    let cell_w = tiles[0].width;
    let cell_h = tiles[0].height;
    let cols_u = cols.clamp(1, tiles.len()) as u32;
    let rows_u = (tiles.len() as u32).div_ceil(cols_u);
    let lab_h = (cell_h / 14).max(16);
    let title_h = if title.is_empty() { 0 } else { lab_h + 8 };
    let pad = 4u32;

    let total_w = cols_u
        .checked_mul(cell_w)
        .and_then(|v| v.checked_add((cols_u + 1) * pad))
        .ok_or_else(|| KernelError::invalid("contact_sheet: output width overflow"))?;
    let total_h = rows_u
        .checked_mul(cell_h + lab_h)
        .and_then(|v| v.checked_add(title_h + (rows_u + 1) * pad))
        .ok_or_else(|| KernelError::invalid("contact_sheet: output height overflow"))?;

    let npix = (total_w as usize)
        .checked_mul(total_h as usize)
        .ok_or_else(|| KernelError::invalid("contact_sheet: pixel count overflow"))?;
    let mut data = Vec::with_capacity(npix * 4);
    for _ in 0..npix {
        data.extend_from_slice(&SHEET_BG);
    }

    let font_scale = if lab_h >= 22 { 2u32 } else { 1u32 };
    if !title.is_empty() {
        draw_text_rgba(
            &mut data,
            total_w,
            total_h,
            pad + 2,
            5,
            title,
            [235, 225, 205, 255],
            font_scale,
        );
    }

    for (i, t) in tiles.iter().enumerate() {
        let r = (i as u32) / cols_u;
        let c = (i as u32) % cols_u;
        let x0 = pad + c * (cell_w + pad);
        let y0 = title_h + pad + r * (cell_h + lab_h + pad);

        // Fill cell background
        for ty in 0..cell_h {
            let row_o = (((y0 + ty) * total_w + x0) * 4) as usize;
            for tx in 0..cell_w as usize {
                data[row_o + tx * 4..row_o + tx * 4 + 4].copy_from_slice(&TILE_BG);
            }
        }

        // Aspect-fit and composite tile onto cell
        let (nw, nh, fitted_owned): (u32, u32, Option<Vec<u8>>) =
            if t.width == cell_w && t.height == cell_h {
                (cell_w, cell_h, None)
            } else {
                let sx = cell_w as f32 / t.width as f32;
                let sy = cell_h as f32 / t.height as f32;
                let scale = sx.min(sy);
                let nw = ((t.width as f32 * scale).round() as u32).clamp(1, cell_w);
                let nh = ((t.height as f32 * scale).round() as u32).clamp(1, cell_h);
                let filter = if scale >= 1.0 {
                    FilterType::Nearest
                } else {
                    FilterType::Lanczos3
                };
                let src_im = RgbaImage::from_raw(t.width, t.height, t.rgba.to_vec())
                    .ok_or_else(|| KernelError::internal("contact_sheet: invalid RGBA tile"))?;
                let resized = image::imageops::resize(&src_im, nw, nh, filter);
                (nw, nh, Some(resized.into_raw()))
            };
        let src = fitted_owned.as_deref().unwrap_or(t.rgba);
        let ox = x0 + (cell_w - nw) / 2;
        let oy = y0 + (cell_h - nh) / 2;

        for ty in 0..nh {
            let dst_row = (oy + ty) * total_w + ox;
            let src_row = ty * nw;
            for tx in 0..nw {
                let so = ((src_row + tx) * 4) as usize;
                let doff = ((dst_row + tx) * 4) as usize;
                let blended = blend_over_rgba(
                    TILE_BG,
                    [src[so], src[so + 1], src[so + 2], src[so + 3]],
                );
                data[doff..doff + 4].copy_from_slice(&blended);
            }
        }

        let max_chars = (cell_w / (6 * font_scale)).max(4) as usize;
        let clipped: String = if t.label.chars().count() > max_chars {
            t.label.chars().take(max_chars).collect()
        } else {
            t.label.to_string()
        };
        draw_text_rgba(
            &mut data,
            total_w,
            total_h,
            x0 + 3,
            y0 + cell_h + 3,
            &clipped,
            [210, 205, 195, 255],
            font_scale,
        );
    }

    Ok(RgbaBuffer {
        width: total_w,
        height: total_h,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_white_rgb_blends_alpha_with_exact_rounding() {
        let rgba = vec![
            0, 0, 0, 0,        // transparent -> pure white
            20, 40, 60, 255,   // opaque -> exact rgb
            100, 0, 200, 128,  // ~50% over white
        ];
        let rgb = to_white_rgb(3, 1, &rgba).unwrap();
        assert_eq!(&rgb[0..3], &[255, 255, 255]);
        assert_eq!(&rgb[3..6], &[20, 40, 60]);
        // (100*128 + 255*127 + 127) / 255 = 177, (0*128 + 255*127 + 127) / 255 = 127, (200*128 + 255*127 + 127) / 255 = 227
        assert_eq!(&rgb[6..9], &[177, 127, 227]);
        assert!(to_white_rgb(3, 1, &[0u8; 4]).is_err());
    }

    #[test]
    fn composite_rgba_source_over_and_offset_clip() {
        let bg = vec![
            255, 255, 255, 255,
            0, 0, 0, 0,
            10, 20, 30, 255,
            0, 0, 200, 255,
        ];
        let fg = vec![
            200, 0, 0, 128,   // semi-red over white -> pinkish opaque
            50, 60, 70, 100,  // semi over transparent -> kept exact
            99, 99, 99, 0,    // transparent -> bg kept
            40, 200, 80, 255, // opaque -> fg replaces
        ];
        let out = composite_rgba(2, 2, &bg, &fg).unwrap();
        assert_eq!(out[3], 255);
        assert!(out[0] > 220 && out[1] < 135 && out[2] < 135);
        assert_eq!(&out[4..8], &[50, 60, 70, 100]);
        assert_eq!(&out[8..12], &[10, 20, 30, 255]);
        assert_eq!(&out[12..16], &[40, 200, 80, 255]);

        // Offset compositing with negative origin clipping
        let bg2 = vec![0u8, 0, 0, 255].repeat(4);
        let fg1 = vec![255u8, 128, 0, 255].repeat(4);
        let placed = composite_rgba_at(2, 2, &bg2, 2, 2, &fg1, 1, 1).unwrap();
        assert_eq!(&placed[0..4], &[0, 0, 0, 255]);
        assert_eq!(&placed[12..16], &[255, 128, 0, 255]);
    }

    #[test]
    fn contact_sheet_renders_labelled_rgba_grid() {
        let mut red = vec![0u8; 32 * 32 * 4];
        for px in red.chunks_exact_mut(4) {
            px.copy_from_slice(&[220, 40, 30, 255]);
        }
        // Semi-transparent green tile of different size (16x8) to test aspect-fit + alpha blend
        let mut green = vec![0u8; 16 * 8 * 4];
        for px in green.chunks_exact_mut(4) {
            px.copy_from_slice(&[40, 220, 60, 128]);
        }
        let tiles = [
            RgbaTile { label: "front", width: 32, height: 32, rgba: &red },
            RgbaTile { label: "side", width: 16, height: 8, rgba: &green },
        ];
        let sheet = contact_sheet(&tiles, "sheet title", 2).unwrap();
        assert_eq!(sheet.data.len(), (sheet.width * sheet.height * 4) as usize);
        assert!(sheet.width >= 32 * 2 + 12);
        assert!(sheet.height > 32 + 16);

        // Verify tile 0 interior is red
        let lab_h = (32u32 / 14).max(16);
        let title_h = lab_h + 8;
        let x0 = 4 + 16;
        let y0 = title_h + 4 + 16;
        let o0 = ((y0 * sheet.width + x0) * 4) as usize;
        assert_eq!(&sheet.data[o0..o0 + 4], &[220, 40, 30, 255]);

        // Verify tile 1 center is alpha-blended green over dark tile BG
        let x1 = 4 + 32 + 4 + 16;
        let o1 = ((y0 * sheet.width + x1) * 4) as usize;
        assert!(sheet.data[o1 + 1] > 110 && sheet.data[o1 + 3] == 255);

        // Verify title band contains drawn label text pixels (not all SHEET_BG)
        let mut title_lit = 0usize;
        for y in 0..title_h {
            for x in 0..sheet.width {
                let o = ((y * sheet.width + x) * 4) as usize;
                if sheet.data[o] == 235 && sheet.data[o + 1] == 225 {
                    title_lit += 1;
                }
            }
        }
        assert!(title_lit > 20, "expected title glyphs to be rendered");

        // Empty tile list rejected
        assert!(contact_sheet(&[], "empty", 1).is_err());
    }
}
