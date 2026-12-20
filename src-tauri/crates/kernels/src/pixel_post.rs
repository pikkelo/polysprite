//! Pure-Rust 2D pixel-art post-processing, palette management, and GLB atlas patching.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::{json, Value};

use super::glb_patch::{png_has_cutout, GlbDoc};
use super::guided_div4::{
    box_downscale_l8, clean_post_fringe_1x, detect_pixel_scale, estimate_bg_rgb,
    guided_downsample_rgb_div4, guided_downsample_rgba_div4, propagate_nearest_fg,
    shave_hr_fringe,
};
use super::pixel::{mode_downscale, remap_palette, srgb_u8_to_oklab, OKLAB_CHROMA_WEIGHT};

pub const PROJECT_PALETTE_PREFIX: &str = "project:";
pub const ANCHORS_META_KEY: &str = "polysprite_anchors";
pub const ALPHA_CUTOFF: f64 = 0.5;

const WIN_RESERVED_NAMES: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// `s` without `prefix` (ASCII case ignored), or None. Never slices inside a character.
pub fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then(|| &s[prefix.len()..])
}

/// `s` without `suffix` (ASCII case ignored), or None. Never slices inside a character.
pub fn strip_suffix_ci<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let cut = s.len().checked_sub(suffix.len())?;
    let tail = s.get(cut..)?;
    tail.eq_ignore_ascii_case(suffix).then(|| &s[..cut])
}

/// Strict palette ID validation (case-insensitive
/// prefix/suffix stripping and Windows reserved filename guard).
pub fn safe_palette_id_strict(name: &str) -> Result<String, String> {
    let mut raw = name.trim();
    if let Some(rest) = strip_prefix_ci(raw, PROJECT_PALETTE_PREFIX) {
        raw = rest;
    }
    if let Some(rest) = strip_suffix_ci(raw, ".png") {
        raw = rest;
    }
    let pid = raw.trim().to_ascii_lowercase().replace(' ', "_");
    let ok_chars = !pid.is_empty()
        && pid.len() <= 48
        && pid
            .chars()
            .next()
            .map(|c| c.is_ascii_alphanumeric())
            .unwrap_or(false)
        && pid
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
    if !ok_chars || WIN_RESERVED_NAMES.contains(&pid.as_str()) {
        return Err(
            "Palette names may only use letters, numbers, spaces, - and _ (up to 48 characters)."
                .to_string(),
        );
    }
    Ok(pid)
}

pub fn builtin_palette(name: &str) -> Option<Vec<[u8; 3]>> {
    let key = name.trim().to_ascii_lowercase();
    let key = key.strip_suffix(".png").unwrap_or(&key);
    match key {
        "gameboy" => Some(vec![
            [15, 56, 15],
            [48, 98, 48],
            [139, 172, 15],
            [155, 188, 15],
        ]),
        "pico-8" => Some(vec![
            [0, 0, 0],
            [29, 43, 83],
            [126, 37, 83],
            [0, 135, 81],
            [171, 82, 54],
            [95, 87, 79],
            [194, 195, 199],
            [255, 241, 232],
            [255, 0, 77],
            [255, 163, 0],
            [255, 236, 39],
            [0, 228, 54],
            [41, 173, 255],
            [131, 118, 156],
            [255, 119, 168],
            [255, 204, 170],
        ]),
        _ => None,
    }
}

pub fn encode_rgba_png(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .map_err(|e| format!("encode png: {}", e))?;
    Ok(buf)
}

pub fn to_white_rgb(img: &DynamicImage) -> RgbImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (p, o) in rgba.pixels().zip(out.pixels_mut()) {
        *o = over_white(p);
    }
    out
}

fn over_white(p: &Rgba<u8>) -> Rgb<u8> {
    let a = p[3] as u32;
    let white = 255 * (255 - a) + 127;
    Rgb(std::array::from_fn(|c| ((p[c] as u32 * a + white) / 255) as u8))
}

/// Tight bounds [x, y, width, height] around pixels above an alpha threshold.
pub fn alpha_bounds(img: &RgbaImage, threshold: u8) -> Option<[u32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (img.width(), img.height(), 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] > threshold {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x0 < x1).then(|| [x0, y0, x1 - x0, y1 - y0])
}

/// Place a region of RGBA pixels over a white RGB canvas, clipping at its edges.
/// The caller bounds both the canvas and the scaled output.
pub fn render_white_rgb(
    img: &image::ImageBuffer<Rgba<u8>, &[u8]>,
    [sx, sy, sw, sh]: [u32; 4],
    [x, y]: [u32; 2],
    [width, height]: [u32; 2],
    scale: u32,
) -> RgbImage {
    let mut output = RgbImage::from_pixel(width, height, Rgb([255; 3]));
    let w = sw.min(width.saturating_sub(x));
    let h = sh.min(height.saturating_sub(y));
    for row in 0..h {
        for col in 0..w {
            output.put_pixel(x + col, y + row, over_white(img.get_pixel(sx + col, sy + row)));
        }
    }
    if scale == 1 {
        output
    } else {
        image::imageops::resize(&output, width * scale, height * scale, FilterType::Nearest)
    }
}

pub fn has_transparency(img: &DynamicImage) -> bool {
    match img {
        DynamicImage::ImageRgba8(im) => im.pixels().any(|p| p[3] < 250),
        DynamicImage::ImageLumaA8(im) => im.pixels().any(|p| p[1] < 250),
        DynamicImage::ImageRgba16(im) => im.pixels().any(|p| p[3] < 64000),
        _ => false,
    }
}

/// Fast spiral nearest-confident foreground decontamination (`alpha_cutoff <= a < 235`),
/// eliminating grey/white semi-transparent edge fringes cleanly.
pub fn decontaminate_rgba(img: &DynamicImage, alpha_cutoff: u8) -> RgbaImage {
    decontaminate_rgba_ext(img, alpha_cutoff, false)
}

/// Decontaminate RGBA with optional `strip_cast_shadows`.
pub fn decontaminate_rgba_ext(
    img: &DynamicImage,
    alpha_cutoff: u8,
    strip_cast_shadows: bool,
) -> RgbaImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let (wi, hi) = (w as usize, h as usize);
    let cutoff = alpha_cutoff.max(1);

    let mut out = rgba.clone();
    let raw = out.as_mut();
    let mut any_fg = false;
    for px in raw.chunks_exact_mut(4) {
        if px[3] < cutoff {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            px[3] = 0;
        } else {
            any_fg = true;
        }
    }
    if !any_fg {
        return out;
    }

    if strip_cast_shadows && wi >= 4 && hi >= 4 {
        let n = wi * hi;
        // Flood from alpha == 0 through exterior cast-shadow / pure-white halo candidates
        let mut cand = vec![false; n];
        let mut visited = vec![false; n];
        let mut q = VecDeque::new();
        for i in 0..n {
            let a = raw[i * 4 + 3];
            if a == 0 {
                visited[i] = true;
                q.push_back((i % wi, i / wi));
            } else {
                let r = raw[i * 4];
                let g = raw[i * 4 + 1];
                let b = raw[i * 4 + 2];
                let mx = r.max(g).max(b) as i16;
                let mn = r.min(g).min(b) as i16;
                let sat = mx - mn;
                let neutral_semi = a < 235 && mn > 175 && sat < 22;
                let shadow_semi = a < 225 && sat < 18;
                let pure_bg = mn > 240 && sat < 14;
                if neutral_semi || shadow_semi || pure_bg {
                    cand[i] = true;
                }
            }
        }
        while let Some((cx, cy)) = q.pop_front() {
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < wi && (ny as usize) < hi {
                    let ni = ny as usize * wi + nx as usize;
                    if !visited[ni] && cand[ni] {
                        visited[ni] = true;
                        raw[ni * 4 + 3] = 0;
                        q.push_back((nx as usize, ny as usize));
                    }
                }
            }
        }

        // Prune tiny disconnected low-chroma speckle islands (area <= 24, mean sat <= 32, mean lum >= 110)
        let fg_total = raw.chunks_exact(4).filter(|p| p[3] >= cutoff).count();
        if fg_total > 500 {
            let mut seen = vec![false; n];
            let mut comp = Vec::new();
            for y in 0..hi {
                for x in 0..wi {
                    let s = y * wi + x;
                    if seen[s] || raw[s * 4 + 3] < cutoff {
                        continue;
                    }
                    seen[s] = true;
                    comp.clear();
                    q.clear();
                    q.push_back((x, y));
                    while let Some((cx, cy)) = q.pop_front() {
                        comp.push(cy * wi + cx);
                        for dy in -1isize..=1 {
                            let ny = cy as isize + dy;
                            if ny < 0 || ny >= hi as isize {
                                continue;
                            }
                            for dx in -1isize..=1 {
                                let nx = cx as isize + dx;
                                if nx < 0 || nx >= wi as isize {
                                    continue;
                                }
                                let ni = ny as usize * wi + nx as usize;
                                if !seen[ni] && raw[ni * 4 + 3] >= cutoff {
                                    seen[ni] = true;
                                    q.push_back((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                    if comp.len() <= 24 {
                        let mut sat_sum = 0.0f32;
                        let mut lum_sum = 0.0f32;
                        for &idx in &comp {
                            let r = raw[idx * 4];
                            let g = raw[idx * 4 + 1];
                            let b = raw[idx * 4 + 2];
                            sat_sum += (r.max(g).max(b) - r.min(g).min(b)) as f32;
                            lum_sum += 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
                        }
                        let inv = 1.0 / comp.len() as f32;
                        if sat_sum * inv <= 32.0 && lum_sum * inv >= 110.0 {
                            for &idx in &comp {
                                raw[idx * 4 + 3] = 0;
                            }
                        }
                    }
                }
            }
        }
    }

    // Build spiral offsets up to radius 6
    let mut offsets: Vec<(i32, i32, i32)> = Vec::new();
    for dy in -6i32..=6 {
        for dx in -6i32..=6 {
            let d2 = dx * dx + dy * dy;
            if d2 > 0 && d2 <= 36 {
                offsets.push((d2, dy, dx));
            }
        }
    }
    offsets.sort_by_key(|t| t.0);

    let src_copy = raw.to_vec();
    let conf = 235u8;
    let inv_span = 1.0f32 / (conf - cutoff).max(1) as f32;

    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) * 4;
            let a = src_copy[idx + 3];
            if a < cutoff {
                raw[idx] = 0;
                raw[idx + 1] = 0;
                raw[idx + 2] = 0;
                raw[idx + 3] = 0;
                continue;
            }
            if a >= conf {
                continue;
            }
            for &(_, dy, dx) in &offsets {
                let ny = y as i32 + dy;
                let nx = x as i32 + dx;
                if ny >= 0 && nx >= 0 && (ny as usize) < hi && (nx as usize) < wi {
                    let nidx = (ny as usize * wi + nx as usize) * 4;
                    if src_copy[nidx + 3] >= conf {
                        raw[idx] = src_copy[nidx];
                        raw[idx + 1] = src_copy[nidx + 1];
                        raw[idx + 2] = src_copy[nidx + 2];
                        break;
                    }
                }
            }
            let t = ((a as f32 - cutoff as f32) * inv_span).clamp(0.0, 1.0);
            raw[idx + 3] = (t.powf(1.15) * conf as f32).round().clamp(0.0, conf as f32) as u8;
        }
    }
    out
}

/// Exact per-cell L1 medoid + thin dark-outline stroke preservation (`outline_aware_div4`).
pub fn outline_aware_div4_rgba(rgba: &RgbaImage, pitch: usize, alpha_thr: f32) -> RgbaImage {
    let (w, h) = rgba.dimensions();
    let (wi, hi) = (w as usize, h as usize);
    let gw = (wi / pitch).max(1);
    let gh = (hi / pitch).max(1);
    let raw = rgba.as_raw();
    let mut out = RgbaImage::new(gw as u32, gh as u32);
    let cw_thr = {
        let t = alpha_thr.clamp(0.05, 0.95);
        if t <= 0.60 {
            0.80 * t
        } else {
            0.48 + (t - 0.60) * (0.44 / 0.35)
        }
    };

    let mut cell: Vec<[u8; 3]> = Vec::with_capacity(pitch * pitch);
    for gy in 0..gh {
        for gx in 0..gw {
            cell.clear();
            let mut a_sum = 0u32;
            let mut core_sum = 0u32;
            let mut core_cnt = 0u32;
            for dy in 0..pitch {
                for dx in 0..pitch {
                    let idx = ((gy * pitch + dy) * wi + (gx * pitch + dx)) * 4;
                    let a = raw[idx + 3];
                    a_sum += a as u32;
                    if pitch == 4 && (dy == 1 || dy == 2) && (dx == 1 || dx == 2) {
                        core_sum += a as u32;
                        core_cnt += 1;
                    }
                    if a >= 128 {
                        cell.push([raw[idx], raw[idx + 1], raw[idx + 2]]);
                    }
                }
            }
            let a_mean = a_sum as f32 / ((pitch * pitch) as f32 * 255.0);
            let a_core = if core_cnt > 0 {
                core_sum as f32 / (core_cnt as f32 * 255.0)
            } else {
                a_mean
            };
            let a_cw = 0.65 * a_mean + 0.35 * a_core;
            if a_cw < cw_thr || cell.is_empty() {
                out.put_pixel(gx as u32, gy as u32, Rgba([0, 0, 0, 0]));
                continue;
            }
            let mut best_k = 0usize;
            let mut best_cost = i32::MAX;
            for k in 0..cell.len() {
                let ck = cell[k];
                let mut cost = 0i32;
                for p in &cell {
                    cost += (p[0] as i32 - ck[0] as i32).abs()
                        + (p[1] as i32 - ck[1] as i32).abs()
                        + (p[2] as i32 - ck[2] as i32).abs();
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_k = k;
                }
            }
            let mut pick = cell[best_k];
            let med_lum = 0.299 * pick[0] as f32 + 0.587 * pick[1] as f32 + 0.114 * pick[2] as f32;
            let mut dark_cnt = 0usize;
            let mut darkest = pick;
            let mut darkest_lum = 9999.0f32;
            for &p in &cell {
                let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                if (med_lum - lum) >= 42.0 && lum < 110.0 {
                    dark_cnt += 1;
                    if lum < darkest_lum {
                        darkest_lum = lum;
                        darkest = p;
                    }
                }
            }
            if dark_cnt >= 4 {
                pick = darkest;
            }
            out.put_pixel(gx as u32, gy as u32, Rgba([pick[0], pick[1], pick[2], 255]));
        }
    }
    out
}

pub fn outline_aware_div4_rgb(rgb: &RgbImage, pitch: usize) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let (wi, hi) = (w as usize, h as usize);
    let gw = (wi / pitch).max(1);
    let gh = (hi / pitch).max(1);
    let raw = rgb.as_raw();
    let mut out = RgbImage::new(gw as u32, gh as u32);
    let mut cell: Vec<[u8; 3]> = Vec::with_capacity(pitch * pitch);
    for gy in 0..gh {
        for gx in 0..gw {
            cell.clear();
            for dy in 0..pitch {
                for dx in 0..pitch {
                    let idx = ((gy * pitch + dy) * wi + (gx * pitch + dx)) * 3;
                    cell.push([raw[idx], raw[idx + 1], raw[idx + 2]]);
                }
            }
            let mut best_k = 0usize;
            let mut best_cost = i32::MAX;
            for k in 0..cell.len() {
                let ck = cell[k];
                let mut cost = 0i32;
                for p in &cell {
                    cost += (p[0] as i32 - ck[0] as i32).abs()
                        + (p[1] as i32 - ck[1] as i32).abs()
                        + (p[2] as i32 - ck[2] as i32).abs();
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_k = k;
                }
            }
            let mut pick = cell[best_k];
            let med_lum = 0.299 * pick[0] as f32 + 0.587 * pick[1] as f32 + 0.114 * pick[2] as f32;
            let mut dark_cnt = 0usize;
            let mut darkest = pick;
            let mut darkest_lum = 9999.0f32;
            for &p in &cell {
                let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                if (med_lum - lum) >= 42.0 && lum < 110.0 {
                    dark_cnt += 1;
                    if lum < darkest_lum {
                        darkest_lum = lum;
                        darkest = p;
                    }
                }
            }
            if dark_cnt >= 4 {
                pick = darkest;
            }
            out.put_pixel(gx as u32, gy as u32, Rgb(pick));
        }
    }
    out
}

fn parse_hex_rgb(hex: &str) -> [u8; 3] {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    [20, 16, 19]
}

/// 1px 4-connected silhouette outline (`"inner"` | `"outer"`).
pub fn apply_outline(
    rgba: &mut RgbaImage,
    outline: &str,
    line_color: &str,
    darken: f32,
    solid_hex: &str,
) {
    if outline != "inner" && outline != "outer" {
        return;
    }
    let (w, h) = rgba.dimensions();
    let (wi, hi) = (w as usize, h as usize);
    let src = rgba.as_raw().to_vec();
    let opaque: Vec<bool> = src.chunks_exact(4).map(|p| p[3] > 127).collect();
    let solid = parse_hex_rgb(solid_hex);
    let factor = 1.0 - darken.clamp(0.0, 1.0);
    let out = rgba.as_mut();

    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let op = opaque[idx];
            let mut is_edge = false;
            let mut src_rgb = [src[idx * 4], src[idx * 4 + 1], src[idx * 4 + 2]];
            for (dy, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let ny = (y as isize + dy).clamp(0, hi as isize - 1) as usize;
                let nx = (x as isize + dx).clamp(0, wi as isize - 1) as usize;
                let nidx = ny * wi + nx;
                let nop = opaque[nidx];
                if outline == "inner" && op && !nop {
                    is_edge = true;
                } else if outline == "outer" && !op && nop {
                    is_edge = true;
                    src_rgb = [src[nidx * 4], src[nidx * 4 + 1], src[nidx * 4 + 2]];
                }
            }
            if is_edge {
                let col = if line_color == "solid" {
                    solid
                } else {
                    [
                        (src_rgb[0] as f32 * factor).round().clamp(0.0, 255.0) as u8,
                        (src_rgb[1] as f32 * factor).round().clamp(0.0, 255.0) as u8,
                        (src_rgb[2] as f32 * factor).round().clamp(0.0, 255.0) as u8,
                    ]
                };
                out[idx * 4] = col[0];
                out[idx * 4 + 1] = col[1];
                out[idx * 4 + 2] = col[2];
                out[idx * 4 + 3] = 255;
            }
        }
    }
}

/// Sort RGB palette entries dark-to-light by Rec.601 luma (stable tie-break on RGB).
fn sort_palette_dark_to_light(pal: &mut [[u8; 3]]) {
    pal.sort_by(|a, b| {
        let la = 0.299 * a[0] as f32 + 0.587 * a[1] as f32 + 0.114 * a[2] as f32;
        let lb = 0.299 * b[0] as f32 + 0.587 * b[1] as f32 + 0.114 * b[2] as f32;
        la.total_cmp(&lb).then_with(|| a.cmp(b))
    });
}

/// Core deterministic Oklab Salience Medoids extractor on a pre-aggregated `(rgb, raw_weight)` histogram.
///
/// 1. Sub-linear frequency damping (`raw_w^0.40`) + chroma salience (`1 + 3.0 * C`) keeps small
///    pixel-art accents (eyes, gems, trims, rim-lights) alive alongside large coat/skin areas.
/// 2. Deterministic anchored farthest-point seeding in chroma-weighted Oklab `(L, 1.35*a, 1.35*b)`
///    locks in the darkest shadow/outline and brightest highlight first.
/// 3. Weighted Lloyd refinement followed by crisp medoid snapping (real pixel colors, never muddy averages).
/// 4. Minimum-separation guard (with extra spacing in very darks `L < 0.25` and anchor protection)
///    prevents near-duplicate swatches from wasting slots or slicing dark shadows in half.
pub fn extract_palette_oklab_weighted(
    hist: &[([u8; 3], f64)],
    k_req: usize,
) -> Vec<[u8; 3]> {
    let k = k_req.clamp(2, 256);
    if hist.is_empty() {
        return vec![[0, 0, 0]];
    }
    if hist.len() <= k {
        let mut out: Vec<[u8; 3]> = hist.iter().map(|(c, _)| *c).collect();
        sort_palette_dark_to_light(&mut out);
        return out;
    }

    let n = hist.len();
    let mut labs = Vec::with_capacity(n);
    let mut pts = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut raw_sums = Vec::with_capacity(n);
    let mut total_raw = 0.0f64;

    for &(c, rw) in hist {
        let lab = srgb_u8_to_oklab(c[0], c[1], c[2]);
        let chroma = lab[1].hypot(lab[2]) as f64;
        let rw_pos = rw.max(1e-6);
        total_raw += rw_pos;
        labs.push(lab);
        pts.push([
            lab[0],
            lab[1] * OKLAB_CHROMA_WEIGHT,
            lab[2] * OKLAB_CHROMA_WEIGHT,
        ]);
        weights.push(rw_pos.powf(0.45) * (1.0 + 2.5 * chroma));
        raw_sums.push(rw_pos);
    }

    let sig_thr = (total_raw * 0.0004).max(1.0);
    let mut sig_idx: Vec<usize> = (0..n).filter(|&i| raw_sums[i] >= sig_thr).collect();
    if sig_idx.len() < k {
        sig_idx = (0..n).collect();
    }

    // Anchor 0: darkest significant color (outline / deep shadow)
    let seed0 = *sig_idx
        .iter()
        .min_by(|&&a, &&b| labs[a][0].total_cmp(&labs[b][0]).then_with(|| a.cmp(&b)))
        .unwrap();
    let mut centers_idx: Vec<usize> = Vec::with_capacity(k);
    centers_idx.push(seed0);

    // Anchor 1: brightest significant color (highlight), if distinct from anchor 0
    let seed1 = *sig_idx
        .iter()
        .max_by(|&&a, &&b| labs[a][0].total_cmp(&labs[b][0]).then_with(|| a.cmp(&b)))
        .unwrap();
    let mut has_bright_anchor = false;
    if seed1 != seed0 {
        let dl = labs[seed1][0] - labs[seed0][0];
        let da = labs[seed1][1] - labs[seed0][1];
        let db = labs[seed1][2] - labs[seed0][2];
        if (dl * dl + da * da + db * db).sqrt() > 0.15 {
            centers_idx.push(seed1);
            has_bright_anchor = true;
        }
    }

    let w_seed: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
    let mut min_d2 = vec![f64::INFINITY; n];
    for &ci in &centers_idx {
        let cp = pts[ci];
        for i in 0..n {
            let d0 = (pts[i][0] - cp[0]) as f64;
            let d1 = (pts[i][1] - cp[1]) as f64;
            let d2 = (pts[i][2] - cp[2]) as f64;
            let dist2 = d0 * d0 + d1 * d1 + d2 * d2;
            if dist2 < min_d2[i] {
                min_d2[i] = dist2;
            }
        }
    }

    while centers_idx.len() < k {
        let mut best_i = 0usize;
        let mut best_score = -1.0f64;
        for i in 0..n {
            let sc = min_d2[i] * w_seed[i];
            if sc > best_score {
                best_score = sc;
                best_i = i;
            }
        }
        if best_score <= 1e-12 {
            break;
        }
        centers_idx.push(best_i);
        let cp = pts[best_i];
        for i in 0..n {
            let d0 = (pts[i][0] - cp[0]) as f64;
            let d1 = (pts[i][1] - cp[1]) as f64;
            let d2 = (pts[i][2] - cp[2]) as f64;
            let dist2 = d0 * d0 + d1 * d1 + d2 * d2;
            if dist2 < min_d2[i] {
                min_d2[i] = dist2;
            }
        }
    }

    let mut centers: Vec<[f32; 3]> = centers_idx.iter().map(|&i| pts[i]).collect();
    let nc = centers.len();
    let mut assign = vec![0usize; n];
    let mut sums = vec![[0.0f64; 3]; nc];
    let mut wsums = vec![0.0f64; nc];

    for _ in 0..25 {
        for s in &mut sums {
            *s = [0.0; 3];
        }
        for w in &mut wsums {
            *w = 0.0;
        }
        for i in 0..n {
            let p = pts[i];
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centers.iter().enumerate() {
                let d0 = p[0] - c[0];
                let d1 = p[1] - c[1];
                let d2 = p[2] - c[2];
                let d = d0 * d0 + d1 * d1 + d2 * d2;
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            assign[i] = best;
            let wi = weights[i];
            sums[best][0] += p[0] as f64 * wi;
            sums[best][1] += p[1] as f64 * wi;
            sums[best][2] += p[2] as f64 * wi;
            wsums[best] += wi;
        }
        let mut max_shift = 0.0f32;
        for ci in 0..nc {
            if wsums[ci] > 0.0 {
                let inv = 1.0 / wsums[ci];
                let next_c = [
                    (sums[ci][0] * inv) as f32,
                    (sums[ci][1] * inv) as f32,
                    (sums[ci][2] * inv) as f32,
                ];
                let sh = ((next_c[0] - centers[ci][0]).powi(2)
                    + (next_c[1] - centers[ci][1]).powi(2)
                    + (next_c[2] - centers[ci][2]).powi(2))
                .sqrt();
                if sh > max_shift {
                    max_shift = sh;
                }
                centers[ci] = next_c;
            }
        }
        if max_shift < 1e-4 {
            break;
        }
    }

    // Final assignment + crisp medoid snap (actual pixel colors, never muddy averages)
    for i in 0..n {
        let p = pts[i];
        let mut best = 0usize;
        let mut best_d = f32::INFINITY;
        for (ci, c) in centers.iter().enumerate() {
            let d0 = p[0] - c[0];
            let d1 = p[1] - c[1];
            let d2 = p[2] - c[2];
            let d = d0 * d0 + d1 * d1 + d2 * d2;
            if d < best_d {
                best_d = d;
                best = ci;
            }
        }
        assign[i] = best;
    }

    let mut medoids: Vec<usize> = Vec::with_capacity(nc);
    let mut medoid_is_anchor: Vec<bool> = Vec::with_capacity(nc);
    let mut used: HashSet<usize> = HashSet::with_capacity(nc * 2);

    for ci in 0..nc {
        let c = centers[ci];
        let mut best_i: Option<usize> = None;
        let mut best_sc = f64::INFINITY;
        for i in 0..n {
            if assign[i] != ci || used.contains(&i) {
                continue;
            }
            let p = pts[i];
            let dist = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt() as f64;
            let sc = dist - 0.015 * (1.0 + raw_sums[i]).ln();
            if sc < best_sc {
                best_sc = sc;
                best_i = Some(i);
            }
        }
        if let Some(idx) = best_i {
            used.insert(idx);
            medoids.push(idx);
            medoid_is_anchor.push(ci == 0 || (ci == 1 && has_bright_anchor));
        }
    }

    // Top up if any cluster was empty so we return k distinct swatches whenever n >= k
    while medoids.len() < k {
        let mut best_i = None;
        let mut best_sc = -1.0f64;
        for i in 0..n {
            if used.contains(&i) {
                continue;
            }
            let p = pts[i];
            let mut md2 = f64::INFINITY;
            for &mi in &medoids {
                let mp = pts[mi];
                let d2 = ((p[0] - mp[0]) as f64).powi(2)
                    + ((p[1] - mp[1]) as f64).powi(2)
                    + ((p[2] - mp[2]) as f64).powi(2);
                if d2 < md2 {
                    md2 = d2;
                }
            }
            let sc = md2 * w_seed[i];
            if sc > best_sc {
                best_sc = sc;
                best_i = Some(i);
            }
        }
        match best_i {
            Some(idx) => {
                used.insert(idx);
                medoids.push(idx);
                medoid_is_anchor.push(false);
            }
            None => break,
        }
    }

    // Minimum-separation guard: replace near-duplicate swatches (never dropping protected dark/light anchors)
    // with the highest-salience unrepresented color. Keep separation tight enough that real dark shadow fills
    // (between the outline and mid-darks) are never evicted.
    let base_sep = if k <= 16 {
        0.026f32
    } else if k <= 32 {
        0.020f32
    } else {
        0.014f32
    };

    for _ in 0..4 {
        let mut swapped = false;
        'pair_scan: for i in 0..medoids.len() {
            for j in (i + 1)..medoids.len() {
                if medoid_is_anchor[i] && medoid_is_anchor[j] {
                    continue;
                }
                let pi = pts[medoids[i]];
                let pj = pts[medoids[j]];
                let dist = ((pi[0] - pj[0]).powi(2) + (pi[1] - pj[1]).powi(2) + (pi[2] - pj[2]).powi(2)).sqrt();
                if dist < base_sep {
                    let drop = if medoid_is_anchor[i] {
                        j
                    } else if medoid_is_anchor[j] {
                        i
                    } else if weights[medoids[j]] <= weights[medoids[i]] {
                        j
                    } else {
                        i
                    };
                    let mut best_i = None;
                    let mut best_sc = -1.0f64;
                    for cand in 0..n {
                        if used.contains(&cand) {
                            continue;
                        }
                        let p = pts[cand];
                        let mut md2 = f64::INFINITY;
                        for (t, &mi) in medoids.iter().enumerate() {
                            if t == drop {
                                continue;
                            }
                            let mp = pts[mi];
                            let d2 = ((p[0] - mp[0]) as f64).powi(2)
                                + ((p[1] - mp[1]) as f64).powi(2)
                                + ((p[2] - mp[2]) as f64).powi(2);
                            if d2 < md2 {
                                md2 = d2;
                            }
                        }
                        let sc = md2 * w_seed[cand];
                        if sc > best_sc {
                            best_sc = sc;
                            best_i = Some(cand);
                        }
                    }
                    if let Some(nxt) = best_i {
                        used.remove(&medoids[drop]);
                        used.insert(nxt);
                        medoids[drop] = nxt;
                        swapped = true;
                        break 'pair_scan;
                    }
                }
            }
        }
        if !swapped {
            break;
        }
    }

    let mut out: Vec<[u8; 3]> = medoids.into_iter().map(|i| hist[i].0).collect();
    sort_palette_dark_to_light(&mut out);
    out
}

/// Deterministic pixel-art-guided Oklab Salience Medoids palette extraction, sorted dark-to-light.
pub fn extract_palette_kmeans(img: &DynamicImage, k_req: usize, opaque_only: bool) -> Vec<[u8; 3]> {
    let work = if img.width().max(img.height()) > 512 {
        img.resize(512, 512, FilterType::Nearest)
    } else {
        img.clone()
    };
    let rgba = work.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let raw = rgba.as_raw();
    let n_pix = w * h;
    if n_pix == 0 {
        return vec![[0, 0, 0]];
    }

    let has_opaque = (0..n_pix).any(|p| raw[p * 4 + 3] > 127);
    let use_alpha = opaque_only && has_opaque;

    // Precompute Oklab per pixel so we can measure local 4-neighbor flatness
    let mut mask = vec![false; n_pix];
    let mut labs = vec![[0.0f32; 3]; n_pix];
    let mut fg_count = 0usize;
    for p in 0..n_pix {
        if !use_alpha || raw[p * 4 + 3] > 127 {
            mask[p] = true;
            labs[p] = srgb_u8_to_oklab(raw[p * 4], raw[p * 4 + 1], raw[p * 4 + 2]);
            fg_count += 1;
        }
    }
    if fg_count == 0 {
        return vec![[0, 0, 0]];
    }

    let do_flatness = w >= 2 && h >= 2;
    let mut hist_map: HashMap<u32, f64> = HashMap::with_capacity(4096);

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = row + x;
            if !mask[p] {
                continue;
            }
            let flat_w = if do_flatness {
                let c = labs[p];
                let mut max_d2 = 0.0f32;
                if y > 0 && mask[p - w] {
                    let q = labs[p - w];
                    let d2 = (c[0] - q[0]).powi(2) + (c[1] - q[1]).powi(2) + (c[2] - q[2]).powi(2);
                    if d2 > max_d2 {
                        max_d2 = d2;
                    }
                }
                if y + 1 < h && mask[p + w] {
                    let q = labs[p + w];
                    let d2 = (c[0] - q[0]).powi(2) + (c[1] - q[1]).powi(2) + (c[2] - q[2]).powi(2);
                    if d2 > max_d2 {
                        max_d2 = d2;
                    }
                }
                if x > 0 && mask[p - 1] {
                    let q = labs[p - 1];
                    let d2 = (c[0] - q[0]).powi(2) + (c[1] - q[1]).powi(2) + (c[2] - q[2]).powi(2);
                    if d2 > max_d2 {
                        max_d2 = d2;
                    }
                }
                if x + 1 < w && mask[p + 1] {
                    let q = labs[p + 1];
                    let d2 = (c[0] - q[0]).powi(2) + (c[1] - q[1]).powi(2) + (c[2] - q[2]).powi(2);
                    if d2 > max_d2 {
                        max_d2 = d2;
                    }
                }
                // Downweight AA transition mud, but preserve 1px dark outlines (L < 0.22)
                let fw = (-max_d2 / (0.10 * 0.10)).exp();
                if c[0] < 0.22 {
                    fw.max(0.85) as f64
                } else {
                    fw.max(0.12) as f64
                }
            } else {
                1.0
            };

            let o = p * 4;
            let key = ((raw[o] as u32) << 16) | ((raw[o + 1] as u32) << 8) | (raw[o + 2] as u32);
            *hist_map.entry(key).or_insert(0.0) += flat_w;
        }
    }

    // Deterministic order by packed RGB key so HashMap iteration order never affects ties
    let mut hist: Vec<([u8; 3], f64)> = hist_map
        .into_iter()
        .map(|(k, w)| ([((k >> 16) & 255) as u8, ((k >> 8) & 255) as u8, (k & 255) as u8], w))
        .collect();
    hist.sort_unstable_by_key(|(c, _)| ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32));

    extract_palette_oklab_weighted(&hist, k_req)
}

/// Read distinct RGB colors from encoded palette PNG strip bytes in pixel order (pure).
pub fn read_palette_strip_bytes(png_bytes: &[u8]) -> Result<Vec<[u8; 3]>, crate::error::KernelError> {
    let img = image::load_from_memory(png_bytes)
        .map_err(|e| crate::error::KernelError::invalid(format!("decode palette strip: {}", e)))?
        .to_rgb8();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for p in img.pixels() {
        let key = ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32;
        if seen.insert(key) {
            out.push([p[0], p[1], p[2]]);
        }
    }
    Ok(out)
}

/// Read distinct RGB colors from a palette PNG strip in pixel order.
pub fn read_palette_strip(path: &Path) -> Result<Vec<[u8; 3]>, String> {
    let bytes = fs::read(path).map_err(|e| format!("open palette {}: {}", path.display(), e))?;
    read_palette_strip_bytes(&bytes).map_err(|e| e.message)
}

/// Read PNG `tEXt` metadata chunks from in-memory PNG bytes (pure).
pub fn read_palette_meta_bytes(bytes: &[u8]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return map;
    }
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len);
        if data_end + 4 > bytes.len() {
            break;
        }
        if matches!(ctype, b"tEXt" | b"iTXt") {
            let chunk = &bytes[data_start..data_end];
            if let Some(nul) = chunk.iter().position(|&b| b == 0) {
                let k = String::from_utf8_lossy(&chunk[..nul]).into_owned();
                let data = &chunk[nul + 1..];
                if ctype == b"tEXt" {
                    let value = std::str::from_utf8(data).map(str::to_owned)
                        .unwrap_or_else(|_| data.iter().map(|&byte| char::from(byte)).collect());
                    map.insert(k, value);
                } else if let Some(data) = data.strip_prefix(&[0, 0]) {
                    if let Some(text) = data.splitn(3, |&b| b == 0).nth(2)
                        .and_then(|text| std::str::from_utf8(text).ok())
                    {
                        map.insert(k, text.to_owned());
                    }
                }
            }
        }
        pos = data_end + 4;
    }
    map
}

/// Read PNG `tEXt` metadata chunks (for `polysprite_source`, `polysprite_anchors`, etc.).
pub fn read_palette_meta(path: &Path) -> HashMap<String, String> {
    let Ok(bytes) = fs::read(path) else {
        return HashMap::new();
    };
    read_palette_meta_bytes(&bytes)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Encode a 1xN RGB PNG palette strip with optional text metadata before the image data.
pub fn encode_palette_strip_bytes(
    colors: &[[u8; 3]],
    meta: &HashMap<String, String>,
) -> Result<Vec<u8>, crate::error::KernelError> {
    if colors.is_empty() {
        return Err(crate::error::KernelError::invalid("Palette cannot be empty"));
    }
    let mut img = RgbImage::new(colors.len() as u32, 1);
    for (i, c) in colors.iter().enumerate() {
        img.put_pixel(i as u32, 0, Rgb(*c));
    }
    let mut png = Vec::new();
    DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|e| crate::error::KernelError::internal(format!("encode palette png: {}", e)))?;

    if !meta.is_empty() {
        const AFTER_IHDR: usize = 8 + 12 + 13;
        let image_data = png.split_off(AFTER_IHDR);
        let mut entries: Vec<_> = meta.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (k, v) in entries {
            let mut payload = Vec::with_capacity(k.len() + 1 + v.len());
            payload.extend_from_slice(k.as_bytes());
            payload.push(0);
            let chunk = if v.is_ascii() {
                payload.extend_from_slice(v.as_bytes());
                b"tEXt"
            } else {
                payload.extend_from_slice(&[0, 0, 0, 0]);
                payload.extend_from_slice(v.as_bytes());
                b"iTXt"
            };
            png.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            let mut crc_in = Vec::with_capacity(4 + payload.len());
            crc_in.extend_from_slice(chunk);
            crc_in.extend_from_slice(&payload);
            let crc = crc32_ieee(&crc_in);
            png.extend_from_slice(&crc_in);
            png.extend_from_slice(&crc.to_be_bytes());
        }
        png.extend_from_slice(&image_data);
    }

    Ok(png)
}

/// Write a 1xN RGB PNG palette strip with optional PNG `tEXt` metadata chunks.
pub fn write_palette_strip(
    path: &Path,
    colors: &[[u8; 3]],
    meta: &HashMap<String, String>,
) -> Result<(), String> {
    let png = encode_palette_strip_bytes(colors, meta).map_err(|e| e.message)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir: {}", e))?;
    }
    super::fsio::atomic_write_bytes(path, &png).map_err(|e| format!("save palette: {}", e))
}

/// Resolve a palette name safely inside either `<workspace>/palettes` (`project:*`)
/// or `assets_palettes_dir`, rejecting any path-traversal attempts.
pub fn resolve_palette_file(
    palette_name: &str,
    workspace_dir: Option<&Path>,
    assets_palettes_dir: &Path,
) -> Option<PathBuf> {
    let trimmed = palette_name.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    if strip_prefix_ci(trimmed, PROJECT_PALETTE_PREFIX).is_some() {
        let ws = workspace_dir?;
        let pid = safe_palette_id_strict(trimmed).ok()?;
        let p = ws.join("palettes").join(format!("{}.png", pid));
        return if p.is_file() { Some(p) } else { None };
    }

    // Reject absolute paths, drive prefixes, and parent traversal in asset palette names
    if Path::new(trimmed).is_absolute()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains(':')
        || trimmed.split(&['/', '\\'][..]).any(|seg| seg == "..")
    {
        return None;
    }
    let root_canon = fs::canonicalize(assets_palettes_dir).ok();
    for cand in [
        assets_palettes_dir.join(trimmed),
        assets_palettes_dir.join(format!("{}.png", trimmed)),
    ] {
        if cand.is_file() {
            if let (Some(ref rc), Ok(cc)) = (&root_canon, fs::canonicalize(&cand)) {
                if !cc.starts_with(rc) {
                    continue;
                }
            }
            return Some(cand);
        }
    }
    None
}

/// Try loading a preset or project palette without falling back to K-means auto.
pub fn try_load_preset_palette(
    palette_name: &str,
    workspace_dir: Option<&Path>,
    assets_palettes_dir: &Path,
) -> Option<Vec<[u8; 3]>> {
    if let Some(bi) = builtin_palette(palette_name) {
        return Some(bi);
    }
    let p = resolve_palette_file(palette_name, workspace_dir, assets_palettes_dir)?;
    let pal = read_palette_strip(&p).ok()?;
    if pal.is_empty() {
        None
    } else {
        Some(pal)
    }
}

/// Build `(K, 3)` anchor RGBs from a `#shown -> #matched` map.
pub fn anchors_from_map(
    colors: &[[u8; 3]],
    amap: &serde_json::Map<String, Value>,
) -> Option<Vec<[u8; 3]>> {
    if amap.is_empty() || colors.is_empty() {
        return None;
    }
    let mut out = colors.to_vec();
    let mut changed = false;
    for (i, c) in colors.iter().enumerate() {
        let key = format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
        if let Some(a) = amap.get(&key).and_then(|v| v.as_str()) {
            let s = a.trim();
            if s.len() == 7 && s.starts_with('#') {
                if let (Ok(r), Ok(g), Ok(b)) = (
                    u8::from_str_radix(&s[1..3], 16),
                    u8::from_str_radix(&s[3..5], 16),
                    u8::from_str_radix(&s[5..7], 16),
                ) {
                    out[i] = [r, g, b];
                    changed = true;
                }
            }
        }
    }
    if changed {
        Some(out)
    } else {
        None
    }
}

/// Load `polysprite_anchors` from a `project:*` palette PNG aligned with `colors`.
pub fn load_palette_anchors(
    palette_name: &str,
    colors: &[[u8; 3]],
    workspace_dir: Option<&Path>,
    assets_palettes_dir: &Path,
) -> Option<Vec<[u8; 3]>> {
    let trimmed = palette_name.trim();
    strip_prefix_ci(trimmed, PROJECT_PALETTE_PREFIX)?;
    let path = resolve_palette_file(trimmed, workspace_dir, assets_palettes_dir)?;
    let raw = read_palette_meta(&path).get(ANCHORS_META_KEY)?.clone();
    let parsed: Value = serde_json::from_str(&raw).ok()?;
    let amap = parsed.as_object()?;
    anchors_from_map(colors, amap)
}

pub fn load_palette_rgb(
    mode: &str,
    palette_name: &str,
    auto_colors: usize,
    ref_img: &DynamicImage,
    opaque_only: bool,
    workspace_dir: Option<&Path>,
    assets_palettes_dir: &Path,
) -> Option<Vec<[u8; 3]>> {
    if mode.is_empty() || mode == "none" {
        return None;
    }
    if mode == "preset" {
        if let Some(pal) = try_load_preset_palette(palette_name, workspace_dir, assets_palettes_dir)
        {
            return Some(pal);
        }
    }
    Some(extract_palette_kmeans(
        ref_img,
        auto_colors.max(2),
        opaque_only,
    ))
}

fn parse_bayer_order(dither: &str) -> u32 {
    if let Some(rest) = dither.strip_prefix("bayer-") {
        rest.parse::<u32>().unwrap_or(0)
    } else {
        0
    }
}

/// Pure zero-disk-I/O concept pixel-art post-processing pipeline accepting pre-resolved RGB palette
/// and optional anchor colors directly (no `workspace_dir` or `assets_palettes_dir` filesystem reads).
#[allow(clippy::too_many_arguments)]
pub fn process_concept_pure(
    raw: &DynamicImage,
    cutout_rgba: Option<&RgbaImage>,
    cfg: &Value,
    manual_cutout: bool,
    already_1x: bool,
    resolved_palette: Option<&[[u8; 3]]>,
    resolved_anchors: Option<&[[u8; 3]]>,
    strip_cast_shadows: bool,
) -> DynamicImage {
    process_concept_with_grid(raw, cutout_rgba, cfg, manual_cutout, already_1x, resolved_palette,
        resolved_anchors, strip_cast_shadows, None)
}

#[derive(Clone, Copy)]
pub struct PixelGridTarget {
    pub width: u32,
    pub height: u32,
    pub divide_by_four: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn process_concept_with_grid(
    raw: &DynamicImage,
    cutout_rgba: Option<&RgbaImage>,
    cfg: &Value,
    manual_cutout: bool,
    already_1x: bool,
    resolved_palette: Option<&[[u8; 3]]>,
    resolved_anchors: Option<&[[u8; 3]]>,
    strip_cast_shadows: bool,
    grid: Option<PixelGridTarget>,
) -> DynamicImage {
    // If no explicit palette is supplied and mode == "preset", resolve built-in presets in memory
    // without touching the filesystem; otherwise delegate with empty/non-existent paths.
    let builtin_owned: Option<Vec<[u8; 3]>> = if resolved_palette.is_none() {
        let mode = cfg.get("palette_mode").and_then(|v| v.as_str()).unwrap_or("auto");
        if mode == "preset" {
            let name = cfg
                .get("palette_name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            builtin_palette(name)
        } else {
            None
        }
    } else {
        None
    };
    let eff_pal = resolved_palette.or(builtin_owned.as_deref());
    // Strip "preset" mode to "auto" when no preset was resolved in memory so no disk I/O happens.
    let cfg_owned: Value;
    let eff_cfg: &Value = if eff_pal.is_none()
        && cfg.get("palette_mode").and_then(|v| v.as_str()) == Some("preset")
    {
        let mut c = cfg.clone();
        c["palette_mode"] = json!("auto");
        cfg_owned = c;
        &cfg_owned
    } else {
        cfg
    };
    process_concept_ext(
        raw,
        cutout_rgba,
        eff_cfg,
        manual_cutout,
        already_1x,
        None,
        Path::new(""),
        eff_pal,
        resolved_anchors,
        strip_cast_shadows,
        grid,
    )
}

/// Complete pure-Rust 2D concept post-processing pipeline (`process_concept`).
///
/// Handles both direct 1x PixelTAE-2x outputs (`already_1x` skips `"div4"` only)
/// and 4x high-res outputs & uploads (`div4` via full `guided_div4`, `auto` via
/// `detect_pixel_scale`, `fixed`, `none`).
pub fn process_concept(
    raw: &DynamicImage,
    cutout_rgba: Option<&RgbaImage>,
    cfg: &Value,
    manual_cutout: bool,
    already_1x: bool,
    workspace_dir: Option<&Path>,
    assets_palettes_dir: &Path,
) -> DynamicImage {
    process_concept_ext(
        raw,
        cutout_rgba,
        cfg,
        manual_cutout,
        already_1x,
        workspace_dir,
        assets_palettes_dir,
        None,
        None,
        false,
        None,
    )
}

/// Extended `process_concept` supporting Palette Editor unsaved draft overrides
/// (`palette_rgb_override`, `palette_anchors_override`) and `strip_cast_shadows`.
#[allow(clippy::too_many_arguments)]
pub fn process_concept_ext(
    raw: &DynamicImage,
    cutout_rgba: Option<&RgbaImage>,
    cfg: &Value,
    manual_cutout: bool,
    already_1x: bool,
    workspace_dir: Option<&Path>,
    assets_palettes_dir: &Path,
    palette_rgb_override: Option<&[[u8; 3]]>,
    palette_anchors_override: Option<&[[u8; 3]]>,
    strip_cast_shadows: bool,
    grid: Option<PixelGridTarget>,
) -> DynamicImage {
    let enabled = cfg.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
    let use_bg = cfg
        .get("remove_bg")
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
        && cutout_rgba.is_some();
    let alpha_thr = cfg
        .get("alpha_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.6) as f32;

    if !enabled {
        if let Some(cut) = cutout_rgba.filter(|_| use_bg) {
            if manual_cutout {
                return DynamicImage::ImageRgba8(cut.clone());
            }
            let mut clean =
                decontaminate_rgba_ext(&DynamicImage::ImageRgba8(cut.clone()), 24, strip_cast_shadows);
            let thr_u8 = (alpha_thr.clamp(0.05, 0.95) * 255.0).round() as u8;
            for p in clean.pixels_mut() {
                if p[3] < thr_u8 {
                    *p = Rgba([0, 0, 0, 0]);
                } else {
                    p[3] = 255;
                }
            }
            return DynamicImage::ImageRgba8(clean);
        }
        return DynamicImage::ImageRgb8(to_white_rgb(raw));
    }

    let grid_mode = cfg
        .get("grid_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("div4");
    let target_px = cfg
        .get("target_px")
        .and_then(|v| v.as_u64())
        .unwrap_or(256)
        .clamp(16, 512) as u32;

    let (ow, oh) = if let Some(c) = cutout_rgba.filter(|_| use_bg) {
        c.dimensions()
    } else {
        (raw.width(), raw.height())
    };

    // Determine target grid dimensions; `already_1x` (PixelTAE-2x) only bypasses `div4`
    let (nw, nh, effective_div4) = if let Some(grid) = grid {
        (grid.width, grid.height, grid.divide_by_four)
    } else if grid_mode == "none" || (already_1x && grid_mode == "div4") {
        (ow, oh, false)
    } else if grid_mode == "div4" {
        ((ow / 4).max(1), (oh / 4).max(1), true)
    } else if grid_mode == "auto" {
        let sc = detect_pixel_scale(&DynamicImage::ImageRgb8(to_white_rgb(raw)));
        ((ow / sc).max(1), (oh / sc).max(1), false)
    } else if grid_mode == "fixed" {
        let ratio = target_px as f32 / ow.max(oh).max(1) as f32;
        (
            ((ow as f32 * ratio).round() as u32).max(1),
            ((oh as f32 * ratio).round() as u32).max(1),
            false,
        )
    } else {
        (ow, oh, false)
    };

    let use_exact_div4 = effective_div4 && ow == nw * 4 && oh == nh * 4;
    let use_guided_div4 = use_exact_div4 && ow >= 16 && oh >= 16;

    // 1. Downscale to 1:1 pixel grid
    let mut work_rgba: Option<RgbaImage> = None;
    let mut work_rgb: Option<RgbImage> = None;

    if let Some(cut) = cutout_rgba.filter(|_| use_bg) {
        let mut im = if use_guided_div4 {
            if manual_cutout {
                guided_downsample_rgba_div4(cut, alpha_thr, true, true)
            } else if strip_cast_shadows {
                let clean = decontaminate_rgba_ext(&DynamicImage::ImageRgba8(cut.clone()), 24, true);
                guided_downsample_rgba_div4(&clean, alpha_thr, false, false)
            } else {
                let bg_rgb = estimate_bg_rgb(cut);
                if bg_rgb[0].max(bg_rgb[1]).max(bg_rgb[2]) >= 8.0 {
                    let shaved = shave_hr_fringe(cut, bg_rgb, 28.0, 52.0, 5);
                    let small = guided_downsample_rgba_div4(&shaved, alpha_thr, false, true);
                    clean_post_fringe_1x(&small, bg_rgb, 34.0)
                } else {
                    guided_downsample_rgba_div4(cut, alpha_thr, false, true)
                }
            }
        } else if use_exact_div4 {
            let clean = if manual_cutout {
                cut.clone()
            } else {
                decontaminate_rgba_ext(&DynamicImage::ImageRgba8(cut.clone()), 24, strip_cast_shadows)
            };
            outline_aware_div4_rgba(&clean, 4, alpha_thr)
        } else {
            let clean = if manual_cutout {
                cut.clone()
            } else {
                decontaminate_rgba_ext(&DynamicImage::ImageRgba8(cut.clone()), 24, strip_cast_shadows)
            };
            let alpha_full: Vec<u8> = clean.pixels().map(|p| p[3]).collect();
            let fg_rgb = propagate_nearest_fg(&clean);
            let rgb_small = if nw != ow || nh != oh {
                DynamicImage::ImageRgb8(fg_rgb)
                    .resize_exact(nw, nh, FilterType::Nearest)
                    .to_rgb8()
            } else {
                fg_rgb
            };
            let alpha_small = box_downscale_l8(&alpha_full, ow, oh, nw, nh);
            let thr_u8 = if manual_cutout {
                128
            } else {
                (alpha_thr.clamp(0.05, 0.95) * 255.0).round() as u8
            };
            let mut out = RgbaImage::new(nw, nh);
            for (i, (p, o)) in rgb_small.pixels().zip(out.pixels_mut()).enumerate() {
                if alpha_small[i] >= thr_u8 {
                    *o = Rgba([p[0], p[1], p[2], 255]);
                } else {
                    *o = Rgba([0, 0, 0, 0]);
                }
            }
            out
        };

        // 2. Optional 1px silhouette outline
        let outline = cfg
            .get("outline")
            .and_then(|v| v.as_str())
            .unwrap_or("inner");
        if outline == "inner" || outline == "outer" {
            let line_color = cfg
                .get("outline_color")
                .and_then(|v| v.as_str())
                .unwrap_or("darker");
            let darken = cfg
                .get("outline_darken")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5) as f32;
            let solid_hex = cfg
                .get("outline_hex")
                .and_then(|v| v.as_str())
                .unwrap_or("#141013");
            apply_outline(&mut im, outline, line_color, darken, solid_hex);
        }
        work_rgba = Some(im);
    } else {
        let src_rgb = to_white_rgb(raw);
        let im = if use_guided_div4 {
            guided_downsample_rgb_div4(&src_rgb)
        } else if use_exact_div4 {
            outline_aware_div4_rgb(&src_rgb, 4)
        } else if nw != ow || nh != oh {
            DynamicImage::ImageRgb8(src_rgb)
                .resize_exact(nw, nh, FilterType::Nearest)
                .to_rgb8()
        } else {
            src_rgb
        };
        work_rgb = Some(im);
    }

    // 3. Optional palette quantization + ordered Bayer dithering (with polysprite_anchors support)
    let pal_mode = cfg
        .get("palette_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("auto");
    let pal_name = cfg
        .get("palette_name")
        .and_then(|v| v.as_str())
        .unwrap_or("resurrect-64-1x.png");
    let auto_colors = cfg
        .get("auto_colors")
        .and_then(|v| v.as_u64())
        .unwrap_or(24) as usize;
    let dither = cfg.get("dither").and_then(|v| v.as_str()).unwrap_or("none");
    let dither_amount = cfg
        .get("dither_amount")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.1) as f32;
    let dither_band = cfg
        .get("dither_band")
        .and_then(|v| v.as_u64())
        .unwrap_or(1) as usize;

    let want_palette =
        palette_rgb_override.is_some() || (!pal_mode.is_empty() && pal_mode != "none");

    if want_palette {
        if let Some(mut im) = work_rgba {
            let ref_dyn = DynamicImage::ImageRgba8(im.clone());
            let pal_opt: Option<Vec<[u8; 3]>> = if let Some(ov) = palette_rgb_override {
                Some(ov.to_vec())
            } else {
                load_palette_rgb(
                    pal_mode,
                    pal_name,
                    auto_colors,
                    &ref_dyn,
                    true,
                    workspace_dir,
                    assets_palettes_dir,
                )
            };
            if let Some(pal) = pal_opt {
                if !pal.is_empty() {
                    let anchors_opt: Option<Vec<[u8; 3]>> = if palette_rgb_override.is_some() {
                        palette_anchors_override
                            .filter(|a| a.len() == pal.len())
                            .map(|a| a.to_vec())
                    } else if pal_mode == "preset" {
                        load_palette_anchors(pal_name, &pal, workspace_dir, assets_palettes_dir)
                    } else {
                        None
                    };
                    let match_pal = anchors_opt.as_deref().unwrap_or(&pal);
                    let (w, h) = (im.width() as usize, im.height() as usize);
                    let mut rgb_buf = Vec::with_capacity(w * h * 3);
                    for p in im.pixels() {
                        rgb_buf.extend_from_slice(&[p[0], p[1], p[2]]);
                    }
                    let match_flat: Vec<u8> = match_pal.iter().flat_map(|c| c.iter().copied()).collect();
                    let out_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
                    if let Ok(mapped) = remap_palette(
                        h,
                        w,
                        &rgb_buf,
                        &match_flat,
                        &out_flat,
                        true,
                        parse_bayer_order(dither),
                        dither_amount,
                        dither_band,
                    ) {
                        for (i, p) in im.pixels_mut().enumerate() {
                            if p[3] <= 2 {
                                *p = Rgba([255, 255, 255, 0]);
                            } else {
                                p[0] = mapped[i * 3];
                                p[1] = mapped[i * 3 + 1];
                                p[2] = mapped[i * 3 + 2];
                            }
                        }
                    }
                }
            }
            return DynamicImage::ImageRgba8(im);
        } else if let Some(mut im) = work_rgb {
            let ref_dyn = DynamicImage::ImageRgb8(im.clone());
            let pal_opt: Option<Vec<[u8; 3]>> = if let Some(ov) = palette_rgb_override {
                Some(ov.to_vec())
            } else {
                load_palette_rgb(
                    pal_mode,
                    pal_name,
                    auto_colors,
                    &ref_dyn,
                    false,
                    workspace_dir,
                    assets_palettes_dir,
                )
            };
            if let Some(pal) = pal_opt {
                if !pal.is_empty() {
                    let anchors_opt: Option<Vec<[u8; 3]>> = if palette_rgb_override.is_some() {
                        palette_anchors_override
                            .filter(|a| a.len() == pal.len())
                            .map(|a| a.to_vec())
                    } else if pal_mode == "preset" {
                        load_palette_anchors(pal_name, &pal, workspace_dir, assets_palettes_dir)
                    } else {
                        None
                    };
                    let match_pal = anchors_opt.as_deref().unwrap_or(&pal);
                    let (w, h) = (im.width() as usize, im.height() as usize);
                    let match_flat: Vec<u8> = match_pal.iter().flat_map(|c| c.iter().copied()).collect();
                    let out_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
                    if let Ok(mapped) = remap_palette(
                        h,
                        w,
                        im.as_raw(),
                        &match_flat,
                        &out_flat,
                        true,
                        parse_bayer_order(dither),
                        dither_amount,
                        dither_band,
                    ) {
                        if let Some(out_im) = RgbImage::from_raw(w as u32, h as u32, mapped) {
                            im = out_im;
                        }
                    }
                }
            }
            return DynamicImage::ImageRgb8(im);
        }
    }

    if let Some(mut im) = work_rgba {
        for p in im.pixels_mut() {
            if p[3] <= 2 {
                *p = Rgba([255, 255, 255, 0]);
            }
        }
        DynamicImage::ImageRgba8(im)
    } else {
        DynamicImage::ImageRgb8(work_rgb.unwrap())
    }
}

/// Square-pad on white with border and upscale to >= `min_side` for HY3D / MV-Paint.
///
/// `fits(w, h)` is asked before each picture bigger than the input is made (the padded square, the
/// upscale); its error is returned instead of allocating.
pub fn prepare_for_3d(
    img: &DynamicImage,
    min_side: u32,
    border_ratio: f32,
    fits: impl Fn(u64, u64) -> Result<(), String>,
) -> Result<RgbImage, String> {
    let mut rgb = if has_transparency(img) {
        let clean = decontaminate_rgba(img, 24);
        let white_rgb = to_white_rgb(&DynamicImage::ImageRgba8(clean.clone()));
        let (w, h) = clean.dimensions();
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
        let mut any = false;
        for (x, y, p) in clean.enumerate_pixels() {
            if p[3] > 24 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                any = true;
            }
        }
        if any {
            let cw = x1 - x0 + 1;
            let ch = y1 - y0 + 1;
            let fill = (1.0 - 2.0 * border_ratio).max(0.2);
            let sq = ((cw.max(ch) as f32 / fill).round() as u32).max(1);
            fits(sq as u64, sq as u64)?;
            let mut padded = RgbImage::from_pixel(sq, sq, Rgb([255, 255, 255]));
            let ox = (sq.saturating_sub(cw)) / 2;
            let oy = (sq.saturating_sub(ch)) / 2;
            for y in 0..ch {
                for x in 0..cw {
                    if ox + x < sq && oy + y < sq {
                        padded.put_pixel(ox + x, oy + y, *white_rgb.get_pixel(x0 + x, y0 + y));
                    }
                }
            }
            padded
        } else {
            white_rgb
        }
    } else {
        to_white_rgb(img)
    };

    let (w, h) = rgb.dimensions();
    if w.max(h) < min_side && w.max(h) > 0 {
        let scale = ((min_side + w.max(h) - 1) / w.max(h)).max(2);
        fits(w as u64 * scale as u64, h as u64 * scale as u64)?;
        rgb = DynamicImage::ImageRgb8(rgb)
            .resize_exact(w * scale, h * scale, FilterType::Nearest)
            .to_rgb8();
    }
    Ok(rgb)
}

/// Area-box downscale of an RGB image matching `PIL.Image.Resampling.BOX`.
pub fn box_downscale_rgb(rgb: &RgbImage, nw: u32, nh: u32) -> RgbImage {
    let (ow, oh) = rgb.dimensions();
    if ow == nw && oh == nh {
        return rgb.clone();
    }
    let raw = rgb.as_raw();
    let mut ch = [
        Vec::with_capacity((ow * oh) as usize),
        Vec::with_capacity((ow * oh) as usize),
        Vec::with_capacity((ow * oh) as usize),
    ];
    for px in raw.chunks_exact(3) {
        ch[0].push(px[0]);
        ch[1].push(px[1]);
        ch[2].push(px[2]);
    }
    let r = box_downscale_l8(&ch[0], ow, oh, nw, nh);
    let g = box_downscale_l8(&ch[1], ow, oh, nw, nh);
    let b = box_downscale_l8(&ch[2], ow, oh, nw, nh);
    let mut out = Vec::with_capacity((nw * nh * 3) as usize);
    for i in 0..(nw * nh) as usize {
        out.push(r[i]);
        out.push(g[i]);
        out.push(b[i]);
    }
    RgbImage::from_raw(nw, nh, out).unwrap()
}

/// Shrink binary alpha (0/255) to `size x size`: transparent if >=50% of source block is transparent.
pub fn majority_downscale_alpha(alpha: &[u8], ow: u32, oh: u32, size: u32) -> Vec<u8> {
    if ow == oh && size > 0 && ow >= size && ow % size == 0 {
        let f = (ow / size) as usize;
        let sz = size as usize;
        let ow_u = ow as usize;
        let blk = f * f;
        let mut out = vec![255u8; sz * sz];
        for oy in 0..sz {
            for ox in 0..sz {
                let mut clear_cnt = 0usize;
                for dy in 0..f {
                    let row = (oy * f + dy) * ow_u + ox * f;
                    for dx in 0..f {
                        if alpha[row + dx] < 128 {
                            clear_cnt += 1;
                        }
                    }
                }
                if clear_cnt * 2 >= blk {
                    out[oy * sz + ox] = 0;
                }
            }
        }
        out
    } else {
        let sz = size as usize;
        let mut out = vec![255u8; sz * sz];
        for y in 0..sz {
            let sy = ((y as u64 * oh as u64) / size as u64).min(oh as u64 - 1) as usize;
            for x in 0..sz {
                let sx = ((x as u64 * ow as u64) / size as u64).min(ow as u64 - 1) as usize;
                out[y * sz + x] = if alpha[sy * ow as usize + sx] < 128 {
                    0
                } else {
                    255
                };
            }
        }
        out
    }
}

/// Sync glTF material `alphaMode` (`MASK` + `alphaCutoff: 0.5` + `doubleSided: false` vs `OPAQUE`).
pub fn sync_gltf_alpha_mode(gltf: &mut Value, cutout: bool) {
    super::glb_patch::sync_gltf_alpha_mode(gltf, cutout);
}

/// Inspect embedded baseColor PNG dimensions, unique color count, and sampler mode of GLB bytes (pure).
pub fn inspect_glb_atlas_bytes(glb_bytes: &[u8]) -> Option<Value> {
    let doc = GlbDoc::from_bytes(glb_bytes).ok()?;
    let png = doc.base_color_png()?;
    let tex = image::load_from_memory(&png).ok()?;
    let rgba = tex.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut uniq = HashSet::new();
    let mut trans = 0usize;
    for p in rgba.pixels() {
        uniq.insert(((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32);
        if p[3] < 128 {
            trans += 1;
        }
    }
    let nearest = doc.is_sampler_nearest();

    Some(json!({
        "width": w,
        "height": h,
        "colors": uniq.len(),
        "nearest": nearest,
        "transparent_texels": trans,
    }))
}

/// Inspect embedded baseColor PNG dimensions, unique color count, and sampler mode of a `.glb`.
pub fn inspect_glb_atlas(glb_path: &Path) -> Option<Value> {
    let bytes = fs::read(glb_path).ok()?;
    inspect_glb_atlas_bytes(&bytes)
}

/// Pure bytes-in/bytes-out GLB texture patcher (resize + optional palette remap or `atlas_fn`
/// + sampler filter + `alphaMode: "MASK"` sync), zero disk I/O.
#[allow(clippy::too_many_arguments)]
pub fn patch_glb_texture_bytes(
    src_glb: &[u8],
    tex_size: u32,
    palette: Option<&[[u8; 3]]>,
    palette_anchors: Option<&[[u8; 3]]>,
    dither: &str,
    dither_amount: f32,
    dither_band: usize,
    nearest_sampler: bool,
    use_mode_downscale: bool,
    atlas_fn: Option<&dyn Fn(&RgbImage) -> RgbImage>,
) -> Result<Vec<u8>, crate::error::KernelError> {
    let mut doc = GlbDoc::from_bytes(src_glb).map_err(crate::error::KernelError::invalid)?;
    let Some(orig_png) = doc.base_color_png() else {
        return doc.into_bytes().map_err(crate::error::KernelError::internal);
    };

    let tex_src = image::load_from_memory(&orig_png)
        .map_err(|e| crate::error::KernelError::invalid(format!("decode glb texture: {}", e)))?;
    let has_cutout = has_transparency(&tex_src)
        && tex_src.to_rgba8().pixels().any(|p| p[3] < 128);
    let mut alpha_map: Option<Vec<u8>> = if has_cutout {
        Some(
            tex_src
                .to_rgba8()
                .pixels()
                .map(|p| if p[3] < 128 { 0 } else { 255 })
                .collect(),
        )
    } else {
        None
    };
    let mut tex_rgb = tex_src.to_rgb8();

    if tex_size > 0 {
        let tsz = tex_size.clamp(32, 2048);
        if tex_rgb.width() != tsz || tex_rgb.height() != tsz {
            let (ow, oh) = (tex_rgb.width(), tex_rgb.height());
            if use_mode_downscale && ow == oh && ow > tsz && ow % tsz == 0 {
                let down =
                    mode_downscale(oh as usize, ow as usize, tsz as usize, tex_rgb.as_raw())
                        .map_err(crate::error::KernelError::invalid)?;
                tex_rgb = RgbImage::from_raw(tsz, tsz, down).unwrap();
            } else {
                tex_rgb = box_downscale_rgb(&tex_rgb, tsz, tsz);
            }
            if let Some(ref am) = alpha_map {
                alpha_map = Some(majority_downscale_alpha(am, ow, oh, tsz));
            }
        }
    }

    if let Some(f) = atlas_fn {
        tex_rgb = f(&tex_rgb);
    } else if let Some(pal) = palette {
        if !pal.is_empty() {
            let match_pal = palette_anchors
                .filter(|a| a.len() == pal.len())
                .unwrap_or(pal);
            let (w, h) = (tex_rgb.width() as usize, tex_rgb.height() as usize);
            let match_flat: Vec<u8> = match_pal.iter().flat_map(|c| c.iter().copied()).collect();
            let out_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
            let mapped = remap_palette(
                h,
                w,
                tex_rgb.as_raw(),
                &match_flat,
                &out_flat,
                true,
                parse_bayer_order(dither),
                dither_amount,
                dither_band,
            )
            .map_err(crate::error::KernelError::invalid)?;
            tex_rgb = RgbImage::from_raw(w as u32, h as u32, mapped).unwrap();
        }
    }

    let mut new_png = Vec::new();
    if let Some(ref am) = alpha_map {
        let mut rgba = RgbaImage::new(tex_rgb.width(), tex_rgb.height());
        for (i, (p, o)) in tex_rgb.pixels().zip(rgba.pixels_mut()).enumerate() {
            *o = Rgba([p[0], p[1], p[2], am[i]]);
        }
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut Cursor::new(&mut new_png), ImageFormat::Png)
            .map_err(|e| crate::error::KernelError::internal(format!("encode png: {}", e)))?;
    } else {
        DynamicImage::ImageRgb8(tex_rgb)
            .write_to(&mut Cursor::new(&mut new_png), ImageFormat::Png)
            .map_err(|e| crate::error::KernelError::internal(format!("encode png: {}", e)))?;
    }

    doc.splice_image_png(&new_png);
    doc.set_sampler_nearest(nearest_sampler);
    doc.sync_alpha_mode(png_has_cutout(&new_png));
    doc.into_bytes().map_err(crate::error::KernelError::internal)
}

/// Patch embedded PNG texture inside a `.glb` (resize + optional palette remap + sampler filter)
/// without modifying mesh geometry, skinning, or animations.
pub fn patch_glb_texture(
    src_glb: &Path,
    dst_glb: &Path,
    tex_size: u32,
    palette: Option<&[[u8; 3]]>,
    dither: &str,
    dither_amount: f32,
    nearest_sampler: bool,
    use_mode_downscale: bool,
) -> Result<(), String> {
    patch_glb_texture_ext(
        src_glb,
        dst_glb,
        tex_size,
        palette,
        None,
        dither,
        dither_amount,
        1,
        nearest_sampler,
        use_mode_downscale,
        None,
    )
}

/// Extended GLB texture patcher supporting `polysprite_anchors`, custom `atlas_fn` (e.g. Ramp Tuner),
/// BOX downscale, majority alpha downscale, and `alphaMode: "MASK"` material sync.
#[allow(clippy::too_many_arguments)]
pub fn patch_glb_texture_ext(
    src_glb: &Path,
    dst_glb: &Path,
    tex_size: u32,
    palette: Option<&[[u8; 3]]>,
    palette_anchors: Option<&[[u8; 3]]>,
    dither: &str,
    dither_amount: f32,
    dither_band: usize,
    nearest_sampler: bool,
    use_mode_downscale: bool,
    atlas_fn: Option<&dyn Fn(&RgbImage) -> RgbImage>,
) -> Result<(), String> {
    let raw = fs::read(src_glb).map_err(|e| format!("read {}: {}", src_glb.display(), e))?;
    let out = patch_glb_texture_bytes(
        &raw,
        tex_size,
        palette,
        palette_anchors,
        dither,
        dither_amount,
        dither_band,
        nearest_sampler,
        use_mode_downscale,
        atlas_fn,
    )
    .map_err(|e| e.message)?;
    if let Some(parent) = dst_glb.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir: {}", e))?;
    }
    fs::write(dst_glb, out).map_err(|e| format!("write {}: {}", dst_glb.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_names_with_non_ascii_letters_are_refused_not_a_crash() {
        for name in ["\u{dc}ber", "\u{c9}t\u{e9}", "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{8272}", "x\u{20ac}\u{20ac}", "project:\u{dc}", "\u{dc}.png"] {
            assert!(safe_palette_id_strict(name).is_err(), "{}", name);
        }
        assert_eq!(safe_palette_id_strict("project:My Skin.PNG").unwrap(), "my_skin");
        assert_eq!(strip_prefix_ci("\u{dc}berlong", "project:"), None);
        assert_eq!(strip_suffix_ci("a\u{20ac}", ".png"), None);
        assert_eq!(strip_suffix_ci("b.Json", ".json"), Some("b"));
    }

    #[test]
    fn test_kmeans_palette_and_strip_roundtrip() {
        let mut img = RgbImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let c = match (x / 16, y / 16) {
                    (0, 0) => [20, 30, 40],
                    (1, 0) => [200, 40, 40],
                    (0, 1) => [40, 180, 60],
                    _ => [240, 230, 210],
                };
                img.put_pixel(x, y, Rgb(c));
            }
        }
        let pal = extract_palette_kmeans(&DynamicImage::ImageRgb8(img), 4, false);
        assert_eq!(pal.len(), 4);
        assert_eq!(pal[0], [20, 30, 40]);
        assert_eq!(pal[3], [240, 230, 210]);

        let tmp = std::env::temp_dir().join("ps_test_pal_strip.png");
        let mut meta = HashMap::new();
        meta.insert("polysprite_source".to_string(), "concept".to_string());
        write_palette_strip(&tmp, &pal, &meta).unwrap();
        let read_pal = read_palette_strip(&tmp).unwrap();
        let read_meta = read_palette_meta(&tmp);
        let _ = fs::remove_file(&tmp);
        assert_eq!(read_pal, pal);
        assert_eq!(
            read_meta.get("polysprite_source").map(|s| s.as_str()),
            Some("concept")
        );
    }

    #[test]
    fn test_oklab_auto_palette_preserves_small_accent_and_outline() {
        // Large purple robe (90%+) + small bright green accent (2%) + 1px dark outline
        let mut img = RgbImage::from_pixel(64, 64, Rgb([72, 54, 118]));
        for y in 0..64 {
            for x in 0..64 {
                // Gentle shading across the large purple robe
                let v = ((x + y) / 8) as i32;
                let r = (68 + v).clamp(0, 255) as u8;
                let g = (50 + v).clamp(0, 255) as u8;
                let b = (112 + v).clamp(0, 255) as u8;
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        // Small bright green accent (8x8 = 1.5% of image)
        for y in 24..32 {
            for x in 24..32 {
                img.put_pixel(x, y, Rgb([115, 195, 65]));
            }
        }
        // 1px dark outline border
        for x in 0..64 {
            img.put_pixel(x, 0, Rgb([16, 10, 24]));
            img.put_pixel(x, 63, Rgb([16, 10, 24]));
        }
        let pal = extract_palette_kmeans(&DynamicImage::ImageRgb8(img), 6, false);
        assert_eq!(pal.len(), 6);
        assert_eq!(pal[0], [16, 10, 24], "dark outline anchor preserved");
        let has_green = pal.iter().any(|c| c[1] > 160 && c[0] < 140 && c[2] < 100);
        assert!(has_green, "small bright green accent preserved: {:?}", pal);
    }

    #[test]
    fn test_spatial_oklab_remap_cleans_boundary_chatter_keeps_outline() {
        // Two close dark palette colors; a 12x12 patch sits almost on their midpoint with 1-pixel grain,
        // plus a crisp 1px dark outline row at y=0.
        let pal: [[u8; 3]; 3] = [[16, 12, 24], [34, 24, 52], [220, 210, 190]];
        let pal_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
        let (w, h) = (12usize, 12usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let c = if y == 0 {
                    // Crisp dark outline
                    [16u8, 12, 24]
                } else if y == 6 && x == 6 {
                    // Single slightly darker grain pixel inside a smooth mid-dark patch
                    [24u8, 18, 37]
                } else {
                    // Smooth patch just on the side of pal[1]
                    [29u8, 21, 45]
                };
                let o = (y * w + x) * 3;
                rgb[o] = c[0];
                rgb[o + 1] = c[1];
                rgb[o + 2] = c[2];
            }
        }
        let mapped = remap_palette(h, w, &rgb, &pal_flat, &pal_flat, true, 0, 0.0, 1).unwrap();
        // Crisp outline row at y=0 must stay pal[0]
        for x in 0..w {
            let o = x * 3;
            assert_eq!(&mapped[o..o + 3], &pal[0], "outline pixel at x={} changed", x);
        }
        // Single grain pixel at (6, 6) inside the smooth patch must be cleaned into pal[1]
        let o_mid = (6 * w + 6) * 3;
        assert_eq!(&mapped[o_mid..o_mid + 3], &pal[1], "boundary grain should snap to surrounding flat color");
    }

    #[test]
    fn test_safe_palette_id_strict_and_traversal() {
        assert_eq!(safe_palette_id_strict("PROJECT:My Pal.PNG").unwrap(), "my_pal");
        assert!(safe_palette_id_strict("CON").is_err());
        assert!(safe_palette_id_strict("../evil").is_err());
        assert!(resolve_palette_file("../secret.png", None, Path::new(".")).is_none());
    }

    #[test]
    fn test_patch_glb_texture_preserves_skin_anim_wiggle_and_extra_materials() {
        let mut doc = GlbDoc::new_empty("pixel_post_test");
        let pos = doc.append_f32_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3", Some(34962), true);
        let wig = doc.append_f32_accessor(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "VEC3", Some(34962), false);
        let idx = doc.append_u32_accessor(&[0, 1, 2], Some(34963));

        let mut src_rgba = RgbaImage::new(64, 64);
        for (x, y, p) in src_rgba.enumerate_pixels_mut() {
            *p = if x < 32 && y < 32 {
                Rgba([200, 40, 40, 255])
            } else {
                Rgba([40, 120, 220, 255])
            };
        }
        let png = encode_rgba_png(&src_rgba).unwrap();
        let img_bv = doc.append_buffer_view(&png, None);

        doc.gltf["images"] = json!([{"bufferView": img_bv, "mimeType": "image/png"}]);
        doc.gltf["textures"] = json!([{"source": 0}]);
        doc.gltf["materials"] = json!([
            {"name": "Atlas", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
            {"name": "Trim", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.8, 0.3, 1.0]}}
        ]);
        doc.gltf["meshes"] = json!([{
            "primitives": [
                {"attributes": {"POSITION": pos, "_WIGGLE": wig}, "indices": idx, "material": 0},
                {"attributes": {"POSITION": pos}, "indices": idx, "material": 1}
            ]
        }]);
        doc.gltf["nodes"] = json!([{"name": "Root"}, {"name": "Body", "mesh": 0, "skin": 0}]);
        doc.gltf["scenes"] = json!([{"nodes": [0, 1]}]);
        doc.gltf["skins"] = json!([{"name": "Skeleton", "joints": [0]}]);
        doc.gltf["animations"] = json!([{"name": "Walk", "samplers": [], "channels": []}]);

        let tmp_dir = std::env::temp_dir().join("ps_test_glb_patch_pixel_post");
        let _ = fs::create_dir_all(&tmp_dir);
        let src_path = tmp_dir.join("src.glb");
        let dst_path = tmp_dir.join("dst.glb");
        doc.write_file(&src_path).unwrap();

        let pal = [[15, 56, 15], [155, 188, 15]];
        patch_glb_texture(&src_path, &dst_path, 32, Some(&pal), "none", 0.0, true, false).unwrap();

        let info = inspect_glb_atlas(&dst_path).unwrap();
        assert_eq!(info["width"], 32);
        assert_eq!(info["height"], 32);
        assert_eq!(info["nearest"], true);

        let patched = GlbDoc::from_file(&dst_path).unwrap();
        assert_eq!(patched.gltf["skins"][0]["name"], "Skeleton");
        assert_eq!(patched.gltf["animations"][0]["name"], "Walk");
        assert_eq!(patched.scene_dfs_primitives().len(), 2);
        assert!(patched.gltf["meshes"][0]["primitives"][0]["attributes"]["_WIGGLE"].is_u64());
        assert_eq!(
            patched.gltf["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"],
            json!([0.2, 0.8, 0.3, 1.0])
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_pixel_post_pure_bytes_palette_strip_and_concept_pure() {
        let pal = [[15u8, 56, 15], [155, 188, 15]];
        let mut meta = HashMap::new();
        meta.insert("polysprite_source".to_string(), "pure".to_string());
        let png = encode_palette_strip_bytes(&pal, &meta).unwrap();
        assert_eq!(read_palette_strip_bytes(&png).unwrap(), pal);
        assert_eq!(read_palette_meta_bytes(&png).get("polysprite_source").map(|s| s.as_str()), Some("pure"));

        let mut raw = RgbImage::new(32, 32);
        for (x, y, p) in raw.enumerate_pixels_mut() {
            *p = if x < 16 && y < 16 { Rgb([20, 20, 20]) } else { Rgb([240, 240, 240]) };
        }
        let cfg = json!({"grid_mode": "none", "palette_mode": "preset", "palette_name": "gameboy"});
        let out = process_concept_pure(&DynamicImage::ImageRgb8(raw), None, &cfg, false, false, Some(&pal), None, false);
        let out_rgb = out.to_rgb8();
        for p in out_rgb.pixels() {
            assert!(pal.contains(&[p[0], p[1], p[2]]), "unexpected pixel {:?}", p);
        }
    }
}
