//! T-Pose sheet normalization, prop Clean View framing, multi-figure detection & retry guard,
//! and reference image conditioning helpers.

use std::collections::VecDeque;

use image::imageops::{overlay, FilterType};
use image::{DynamicImage, ImageBuffer, Pixel, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::{json, Value};

use super::pixel_post::to_white_rgb;

const WORK_H: usize = 256;
const OPEN_LEN: f32 = 0.11;
const TOP_MAX: f32 = 0.30;
const BOTTOM_MIN: f32 = 0.85;
const HEIGHT_MIN: f32 = 0.55;
const MEAN_W_MIN: f32 = 0.06;
const AREA_REL_MIN: f32 = 0.35;
const TOP_ROWS: f32 = 0.03;
const TOP_ATTACHED_MAX: f32 = 0.5;
const MERGED_MEAN_W: f32 = 0.45;
const HEAD_BAND: f32 = 0.12;
const MERGED_HEAD_GAP: f32 = 0.12;
const MERGED_HEAD_W: f32 = 0.05;

fn median_usize_f32(vals: &mut [usize]) -> f32 {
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

/// `src` resized to `out_w x out_h` and placed with its top-left at (`off_x`, `off_y`) on a
/// `size x size` canvas: returns the resized image and where it goes, or None when none of it lands on
/// the canvas. When the whole would be much bigger than the canvas only the part that lands on it is
/// resized: framing a speck to fill the canvas scales the sheet ~150x, which asked for 67 GB and
/// aborted the app.
fn scale_onto_canvas<P>(
    src: &ImageBuffer<P, Vec<P::Subpixel>>,
    out_w: u32,
    out_h: u32,
    off_x: i64,
    off_y: i64,
    size: u32,
) -> Option<(ImageBuffer<P, Vec<P::Subpixel>>, i64, i64)>
where
    P: Pixel + 'static,
{
    let (w, h) = src.dimensions();
    if w == 0 || h == 0 || out_w == 0 || out_h == 0 {
        return None;
    }
    if out_w as u64 * out_h as u64 <= 4 * size as u64 * size as u64 {
        return Some((image::imageops::resize(src, out_w, out_h, FilterType::Lanczos3), off_x, off_y));
    }
    // the source span whose scaled pixels land in [0, size), with a few pixels for the filter
    let span = |len: u32, out: u32, off: i64| -> Option<(u32, u32, u32, i64)> {
        let sc = out as f64 / len as f64;
        let d0 = off.max(0);
        let d1 = (off + out as i64).min(size as i64);
        if d1 <= d0 {
            return None;
        }
        let s0 = (((d0 - off) as f64 / sc).floor() as i64 - 3).clamp(0, len as i64) as u32;
        let s1 = (((d1 - off) as f64 / sc).ceil() as i64 + 3).clamp(0, len as i64) as u32;
        if s1 <= s0 {
            return None;
        }
        let o0 = (s0 as f64 * sc).round() as i64;
        let o1 = (s1 as f64 * sc).round() as i64;
        Some((s0, s1 - s0, (o1 - o0).max(1) as u32, off + o0))
    };
    let (x0, cw, ow, ox) = span(w, out_w, off_x)?;
    let (y0, ch, oh, oy) = span(h, out_h, off_y)?;
    let crop = image::imageops::crop_imm(src, x0, y0, cw, ch).to_image();
    Some((image::imageops::resize(&crop, ow, oh, FilterType::Lanczos3), ox, oy))
}

fn tpose_scaled_dims(sil_w: usize, sil_h: usize, size: u32, height_ratio: f32) -> (usize, usize) {
    let target_h = ((size as f32 * height_ratio).round() as usize).max(1);
    let max_w = ((size as f32 * 0.96).round() as usize).max(1);
    let mut scale = target_h as f32 / sil_h as f32;
    let mut new_h = target_h;
    let mut new_w = ((sil_w as f32 * scale).round() as usize).max(1);
    if new_w > max_w {
        scale = max_w as f32 / sil_w as f32;
        new_w = max_w;
        new_h = ((sil_h as f32 * scale).round() as usize).max(1);
    }
    (new_w, new_h)
}

/// Frame a T-pose character consistently on a square `size x size` canvas.
pub fn normalize_tpose_sheet(
    rgb: &DynamicImage,
    cutout_rgba: &RgbaImage,
    size: u32,
    height_ratio: f32,
    foot_margin: f32,
    bg_color: [u8; 3],
) -> (RgbImage, RgbaImage) {
    let mut norm_rgb = RgbImage::from_pixel(size, size, Rgb(bg_color));
    let mut norm_rgba = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));

    let (cw, ch) = cutout_rgba.dimensions();
    let rgb_img = if rgb.width() != cw || rgb.height() != ch {
        DynamicImage::ImageRgb8(to_white_rgb(rgb))
            .resize_exact(cw, ch, FilterType::Lanczos3)
            .to_rgb8()
    } else {
        to_white_rgb(rgb)
    };

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let (mut x0, mut y0, mut x1, mut y1) = (cw as usize, ch as usize, 0usize, 0usize);
    for (x, y, p) in cutout_rgba.enumerate_pixels() {
        if p[3] > 24 {
            let (xu, yu) = (x as usize, y as usize);
            xs.push(xu);
            ys.push(yu);
            x0 = x0.min(xu);
            y0 = y0.min(yu);
            x1 = x1.max(xu);
            y1 = y1.max(yu);
        }
    }
    if xs.len() < 4 {
        return (norm_rgb, norm_rgba);
    }
    let sil_h = y1 - y0 + 1;
    let sil_w = x1 - x0 + 1;
    if sil_h < 2 || sil_w < 2 {
        return (norm_rgb, norm_rgba);
    }

    let (new_w, new_h) = tpose_scaled_dims(sil_w, sil_h, size, height_ratio);

    // Median torso X across middle 40%..80% of silhouette height resists props/weapons.
    let band_top = y0 as f32 + 0.40 * sil_h as f32;
    let band_bot = y0 as f32 + 0.80 * sil_h as f32;
    let mut band_xs: Vec<usize> = xs
        .iter()
        .zip(ys.iter())
        .filter(|&(_, &y)| (y as f32) >= band_top && (y as f32) <= band_bot)
        .map(|(&x, _)| x)
        .collect();
    let torso_x = if !band_xs.is_empty() {
        median_usize_f32(&mut band_xs)
    } else {
        median_usize_f32(&mut xs)
    };
    let rel_torso_x = (torso_x - x0 as f32 + 0.5) * (new_w as f32 / sil_w as f32);

    let mut paste_x = (size as f32 * 0.5 - rel_torso_x).round() as i64;
    let (x_lo, x_hi) = if new_w <= size as usize {
        (0i64, size as i64 - new_w as i64)
    } else {
        (size as i64 - new_w as i64, 0i64)
    };
    paste_x = paste_x.clamp(x_lo, x_hi);

    let foot_y = (size as f32 * (1.0 - foot_margin)).round() as i64;
    let mut paste_y = foot_y - new_h as i64;
    if new_h <= size as usize {
        paste_y = paste_y.clamp(0, size as i64 - new_h as i64);
    }

    let cut_crop = image::imageops::crop_imm(
        cutout_rgba,
        x0 as u32,
        y0 as u32,
        sil_w as u32,
        sil_h as u32,
    )
    .to_image();
    let rgb_crop = image::imageops::crop_imm(
        &rgb_img,
        x0 as u32,
        y0 as u32,
        sil_w as u32,
        sil_h as u32,
    )
    .to_image();
    // a thin silhouette (2 px high) scales by hundreds: resize only what lands on the canvas
    let (Some((cut_resized, paste_x, paste_y)), Some((rgb_resized, _, _))) = (
        scale_onto_canvas(&cut_crop, new_w as u32, new_h as u32, paste_x, paste_y, size),
        scale_onto_canvas(&rgb_crop, new_w as u32, new_h as u32, paste_x, paste_y, size),
    ) else {
        return (norm_rgb, norm_rgba);
    };

    // Composite onto norm_rgb using cut_resized alpha and copy directly into norm_rgba
    for y in 0..cut_resized.height() {
        let dy = paste_y + y as i64;
        if dy < 0 || dy >= size as i64 {
            continue;
        }
        for x in 0..cut_resized.width() {
            let dx = paste_x + x as i64;
            if dx < 0 || dx >= size as i64 {
                continue;
            }
            let cp = *cut_resized.get_pixel(x as u32, y as u32);
            norm_rgba.put_pixel(dx as u32, dy as u32, cp);
            let rp = *rgb_resized.get_pixel(x as u32, y as u32);
            let a = cp[3] as u32;
            let inv = 255 - a;
            let bp = *norm_rgb.get_pixel(dx as u32, dy as u32);
            norm_rgb.put_pixel(
                dx as u32,
                dy as u32,
                Rgb([
                    ((rp[0] as u32 * a + bp[0] as u32 * inv + 127) / 255) as u8,
                    ((rp[1] as u32 * a + bp[1] as u32 * inv + 127) / 255) as u8,
                    ((rp[2] as u32 * a + bp[2] as u32 * inv + 127) / 255) as u8,
                ]),
            );
        }
    }

    (norm_rgb, norm_rgba)
}

/// Transform unmasked `raw_img` onto `size x size` matching `normalize_tpose_sheet` 1:1.
pub fn make_aligned_norm_raw(
    raw_img: &DynamicImage,
    cutout_rgba: Option<&RgbaImage>,
    size: u32,
    height_ratio: f32,
    foot_margin: f32,
    bg_rgb: [u8; 3],
) -> RgbImage {
    let mut rgb_img = to_white_rgb(raw_img);
    let Some(cut) = cutout_rgba else {
        if rgb_img.width() != size || rgb_img.height() != size {
            return DynamicImage::ImageRgb8(rgb_img)
                .resize_exact(size, size, FilterType::Lanczos3)
                .to_rgb8();
        }
        return rgb_img;
    };
    let (cw, ch) = cut.dimensions();
    if rgb_img.width() != cw || rgb_img.height() != ch {
        rgb_img = DynamicImage::ImageRgb8(rgb_img)
            .resize_exact(cw, ch, FilterType::Lanczos3)
            .to_rgb8();
    }

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let (mut x0, mut y0, mut x1, mut y1) = (cw as usize, ch as usize, 0usize, 0usize);
    for (x, y, p) in cut.enumerate_pixels() {
        if p[3] > 24 {
            let (xu, yu) = (x as usize, y as usize);
            xs.push(xu);
            ys.push(yu);
            x0 = x0.min(xu);
            y0 = y0.min(yu);
            x1 = x1.max(xu);
            y1 = y1.max(yu);
        }
    }
    if xs.len() < 4 {
        return if rgb_img.width() != size || rgb_img.height() != size {
            DynamicImage::ImageRgb8(rgb_img)
                .resize_exact(size, size, FilterType::Lanczos3)
                .to_rgb8()
        } else {
            rgb_img
        };
    }
    let sil_h = y1 - y0 + 1;
    let sil_w = x1 - x0 + 1;
    if sil_h < 2 || sil_w < 2 {
        return if rgb_img.width() != size || rgb_img.height() != size {
            DynamicImage::ImageRgb8(rgb_img)
                .resize_exact(size, size, FilterType::Lanczos3)
                .to_rgb8()
        } else {
            rgb_img
        };
    }

    let (new_w, new_h) = tpose_scaled_dims(sil_w, sil_h, size, height_ratio);

    let band_top = y0 as f32 + 0.40 * sil_h as f32;
    let band_bot = y0 as f32 + 0.80 * sil_h as f32;
    let mut band_xs: Vec<usize> = xs
        .iter()
        .zip(ys.iter())
        .filter(|&(_, &y)| (y as f32) >= band_top && (y as f32) <= band_bot)
        .map(|(&x, _)| x)
        .collect();
    let torso_x = if !band_xs.is_empty() {
        median_usize_f32(&mut band_xs)
    } else {
        median_usize_f32(&mut xs)
    };
    let rel_torso_x = (torso_x - x0 as f32 + 0.5) * (new_w as f32 / sil_w as f32);

    let mut paste_x = (size as f32 * 0.5 - rel_torso_x).round() as i64;
    let (x_lo, x_hi) = if new_w <= size as usize {
        (0i64, size as i64 - new_w as i64)
    } else {
        (size as i64 - new_w as i64, 0i64)
    };
    paste_x = paste_x.clamp(x_lo, x_hi);

    let foot_y = (size as f32 * (1.0 - foot_margin)).round() as i64;
    let mut paste_y = foot_y - new_h as i64;
    if new_h <= size as usize {
        paste_y = paste_y.clamp(0, size as i64 - new_h as i64);
    }

    let sx = new_w as f32 / sil_w as f32;
    let sy = new_h as f32 / sil_h as f32;
    let scaled_w = ((rgb_img.width() as f32 * sx).round() as u32).max(1);
    let scaled_h = ((rgb_img.height() as f32 * sy).round() as u32).max(1);
    let off_x = (paste_x as f32 - x0 as f32 * sx).round() as i64;
    let off_y = (paste_y as f32 - y0 as f32 * sy).round() as i64;
    let mut canvas = RgbImage::from_pixel(size, size, Rgb(bg_rgb));
    if let Some((scaled_rgb, ox, oy)) = scale_onto_canvas(&rgb_img, scaled_w, scaled_h, off_x, off_y, size) {
        overlay(&mut canvas, &scaled_rgb, ox, oy);
    }
    canvas
}

/// Frame a prop's Clean View on a square canvas so its longer side fills `fill` of `size`.
pub fn prop_view_frame(
    raw: &DynamicImage,
    cut: &RgbaImage,
    size: u32,
    fill: f32,
) -> (RgbaImage, RgbImage) {
    let (cw, ch) = cut.dimensions();
    let mut rgb = to_white_rgb(raw);
    if rgb.width() != cw || rgb.height() != ch {
        rgb = DynamicImage::ImageRgb8(rgb)
            .resize_exact(cw, ch, FilterType::Lanczos3)
            .to_rgb8();
    }

    let mut cnt = 0usize;
    let (mut x0, mut y0, mut x1, mut y1) = (cw, ch, 0u32, 0u32);
    for (x, y, p) in cut.enumerate_pixels() {
        if p[3] > 24 {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            cnt += 1;
        }
    }
    if cnt < 4 {
        let ra = DynamicImage::ImageRgba8(cut.clone())
            .resize_exact(size, size, FilterType::Lanczos3)
            .to_rgba8();
        let rb = DynamicImage::ImageRgb8(rgb)
            .resize_exact(size, size, FilterType::Lanczos3)
            .to_rgb8();
        return (ra, rb);
    }

    let bw = x1 - x0 + 1;
    let bh = y1 - y0 + 1;
    let sc = (size as f32 * fill) / bw.max(bh) as f32;
    let nw = ((bw as f32 * sc).round() as u32).max(1);
    let nh = ((bh as f32 * sc).round() as u32).max(1);
    let px = (size as i64 - nw as i64) / 2;
    let py = (size as i64 - nh as i64) / 2;

    let mut out_rgba = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));
    let cut_crop = image::imageops::crop_imm(cut, x0, y0, bw, bh).to_image();
    let cut_resized = DynamicImage::ImageRgba8(cut_crop)
        .resize_exact(nw, nh, FilterType::Lanczos3)
        .to_rgba8();
    overlay(&mut out_rgba, &cut_resized, px, py);

    let mut out_rgb = RgbImage::from_pixel(size, size, Rgb([255, 255, 255]));
    let sw = ((rgb.width() as f32 * sc).round() as u32).max(1);
    let sh = ((rgb.height() as f32 * sc).round() as u32).max(1);
    let ox = (px as f32 - x0 as f32 * sc).round() as i64;
    let oy = (py as f32 - y0 as f32 * sc).round() as i64;
    if let Some((scaled_rgb, ox, oy)) = scale_onto_canvas(&rgb, sw, sh, ox, oy, size) {
        overlay(&mut out_rgb, &scaled_rgb, ox, oy);
    }

    (out_rgba, out_rgb)
}

/// Resize a reference image (on white) to `ref_megapixels` of area, enlarging as well as shrinking.
///
/// The Anima reference adapter was trained on references of about 0.25 MP. A small concept (e.g. 256 px pixel
/// art) given at its native size loses its style: each art pixel is one image pixel, the VAE's 8x8 blocks average
/// the pixel grid away, and the adapter only sees colours and shapes. Enlarged to the trained size, the style is
/// kept. Sides are multiples of 16, aspect ratio preserved. `ref_megapixels <= 0` keeps the image as is.
pub fn resize_ref_for_megapixels(img: &DynamicImage, ref_megapixels: f32) -> RgbImage {
    let rgb = to_white_rgb(img);
    let (rw, rh) = rgb.dimensions();
    if ref_megapixels <= 0.0 || rw == 0 || rh == 0 {
        return rgb;
    }
    let area = ref_megapixels.clamp(0.1, 2.0) as f64 * 1024.0 * 1024.0;
    let sc = (area / (rw as f64 * rh as f64)).sqrt();
    let side = |v: u32| ((((v as f64 * sc) / 16.0).round() as u32) * 16).max(64);
    let (nw, nh) = (side(rw), side(rh));
    if (nw, nh) == (rw, rh) {
        return rgb;
    }
    DynamicImage::ImageRgb8(rgb).resize_exact(nw, nh, FilterType::Lanczos3).to_rgb8()
}

// ---------------------------------------------------------------------------
// Multi-figure detector
// ---------------------------------------------------------------------------

fn cc_4(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, usize) {
    let mut labels = vec![0u32; w * h];
    let mut n = 0u32;
    let mut q = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !mask[start] || labels[start] != 0 {
                continue;
            }
            n += 1;
            labels[start] = n;
            q.clear();
            q.push_back((x, y));
            while let Some((cx, cy)) = q.pop_front() {
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let ni = ny as usize * w + nx as usize;
                        if mask[ni] && labels[ni] == 0 {
                            labels[ni] = n;
                            q.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
        }
    }
    (labels, n as usize)
}

fn foreground_mask(img: &DynamicImage) -> Option<(Vec<bool>, usize, usize)> {
    let rgba = img.to_rgba8();
    let (w_u, h_u) = rgba.dimensions();
    foreground_mask_rgba(rgba.as_raw(), w_u as usize, h_u as usize)
}

/// `foreground_mask` on a borrowed `w x h` RGBA buffer (row-major, 4 bytes a pixel).
fn foreground_mask_rgba(raw: &[u8], w: usize, h: usize) -> Option<(Vec<bool>, usize, usize)> {
    if w == 0 || h == 0 || raw.len() < w * h * 4 {
        return None;
    }
    let total = w * h;
    let trans_cnt = raw.chunks_exact(4).filter(|p| p[3] < 250).count();
    if (trans_cnt as f32 / total as f32) > 0.02 {
        let mask: Vec<bool> = raw.chunks_exact(4).map(|p| p[3] > 128).collect();
        return Some((mask, w, h));
    }

    // Opaque image: compare against median border color
    let mut br = Vec::with_capacity(2 * (w + h));
    let mut bg = Vec::with_capacity(2 * (w + h));
    let mut bb = Vec::with_capacity(2 * (w + h));
    for x in 0..w {
        let t = x * 4;
        let b = ((h - 1) * w + x) * 4;
        br.push(raw[t]);
        bg.push(raw[t + 1]);
        bb.push(raw[t + 2]);
        br.push(raw[b]);
        bg.push(raw[b + 1]);
        bb.push(raw[b + 2]);
    }
    for y in 0..h {
        let l = (y * w) * 4;
        let r = (y * w + (w - 1)) * 4;
        br.push(raw[l]);
        bg.push(raw[l + 1]);
        bb.push(raw[l + 2]);
        br.push(raw[r]);
        bg.push(raw[r + 1]);
        bb.push(raw[r + 2]);
    }
    let mr = median_u8_f32(&mut br);
    let mg = median_u8_f32(&mut bg);
    let mb = median_u8_f32(&mut bb);

    let mut diff_sum = 0.0f64;
    let b_len = br.len() as f64;
    for i in 0..br.len() {
        let d = (br[i] as f32 - mr)
            .abs()
            .max((bg[i] as f32 - mg).abs())
            .max((bb[i] as f32 - mb).abs());
        diff_sum += d as f64;
    }
    if b_len > 0.0 && (diff_sum / b_len) > 40.0 {
        return None;
    }
    let mask: Vec<bool> = raw
        .chunks_exact(4)
        .map(|p| {
            let d = (p[0] as f32 - mr)
                .abs()
                .max((p[1] as f32 - mg).abs())
                .max((p[2] as f32 - mb).abs());
            d > 40.0
        })
        .collect();
    Some((mask, w, h))
}

fn clean_fg_mask(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut cur = mask.to_vec();
    let (lab, n) = cc_4(&cur, w, h);
    if n > 1 {
        let mut sizes = vec![0usize; n + 1];
        for &l in &lab {
            if l > 0 {
                sizes[l as usize] += 1;
            }
        }
        let total_fg: usize = sizes[1..].iter().sum();
        let min_sz = (0.002 * total_fg as f32).max(4.0);
        for i in 0..w * h {
            let l = lab[i] as usize;
            if l > 0 && (sizes[l] as f32) < min_sz {
                cur[i] = false;
            }
        }
    }

    // Binary closing with 3x3 ones
    let mut dil = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            'd: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if cur[yy * w + xx] {
                        dil[y * w + x] = true;
                        break 'd;
                    }
                }
            }
        }
    }
    let mut closed = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    if ny < 0
                        || nx < 0
                        || ny >= h as isize
                        || nx >= w as isize
                        || !dil[ny as usize * w + nx as usize]
                    {
                        all = false;
                        break;
                    }
                }
                if !all {
                    break;
                }
            }
            closed[y * w + x] = all;
        }
    }

    // Fill small interior holes (<= 0.2% of image area)
    let mut ext = vec![false; w * h];
    let mut q = VecDeque::new();
    for x in 0..w {
        for y in [0, h - 1] {
            let i = y * w + x;
            if !closed[i] && !ext[i] {
                ext[i] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            let i = y * w + x;
            if !closed[i] && !ext[i] {
                ext[i] = true;
                q.push_back((x, y));
            }
        }
    }
    while let Some((cx, cy)) = q.pop_front() {
        for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let ni = ny as usize * w + nx as usize;
                if !closed[ni] && !ext[ni] {
                    ext[ni] = true;
                    q.push_back((nx as usize, ny as usize));
                }
            }
        }
    }
    let holes: Vec<bool> = (0..w * h).map(|i| !closed[i] && !ext[i]).collect();
    let (hlab, hn) = cc_4(&holes, w, h);
    if hn > 0 {
        let mut hsizes = vec![0usize; hn + 1];
        for &l in &hlab {
            if l > 0 {
                hsizes[l as usize] += 1;
            }
        }
        let max_hole = 0.002 * (w * h) as f32;
        for i in 0..w * h {
            let l = hlab[i] as usize;
            if l > 0 && (hsizes[l] as f32) <= max_hole {
                closed[i] = true;
            }
        }
    }
    closed
}

fn find_1d_blobs(cols: &[bool], gap_join: f32, min_w: f32) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (x, &v) in cols.iter().enumerate() {
        if !v {
            continue;
        }
        if let Some(last) = runs.last_mut() {
            if ((x - last.1 - 1) as f32) <= gap_join {
                last.1 = x;
                continue;
            }
        }
        runs.push((x, x));
    }
    runs.into_iter()
        .filter(|&(a, b)| ((b - a + 1) as f32) >= min_w)
        .collect()
}

/// Count separate humanoid figures in a T-pose image.
pub fn count_figures(img: &DynamicImage) -> Value {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    count_figures_rgba(rgba.as_raw(), w as usize, h as usize)
}

/// `count_figures` on a borrowed `w x h` RGBA buffer (row-major, 4 bytes a pixel), so callers that
/// already hold the pixels (a NumPy array) need no copy.
pub fn count_figures_rgba(raw: &[u8], w: usize, h: usize) -> Value {
    let Some((fg, fw, fh)) = foreground_mask_rgba(raw, w, h) else {
        return json!({
            "figures": 0, "head_blobs": 0, "components": 0,
            "ok": true, "reason": "no clean silhouette"
        });
    };
    let fg_cnt = fg.iter().filter(|&&b| b).count();
    if fg_cnt < 64 {
        return json!({
            "figures": 0, "head_blobs": 0, "components": 0,
            "ok": true, "reason": "no clean silhouette"
        });
    }

    let (mut x0, mut y0, mut x1, mut y1) = (fw, fh, 0usize, 0usize);
    for y in 0..fh {
        for x in 0..fw {
            if fg[y * fw + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    let cw = x1 - x0 + 1;
    let ch = y1 - y0 + 1;
    let sc = WORK_H as f32 / ch as f32;
    let nw = ((cw as f32 * sc).round() as usize).max(1);

    let mut crop_l = image::GrayImage::new(cw as u32, ch as u32);
    for y in 0..ch {
        for x in 0..cw {
            let v = if fg[(y0 + y) * fw + (x0 + x)] { 255 } else { 0 };
            crop_l.put_pixel(x as u32, y as u32, image::Luma([v]));
        }
    }
    let resized = DynamicImage::ImageLuma8(crop_l)
        .resize_exact(nw as u32, WORK_H as u32, FilterType::Triangle)
        .to_luma8();
    let raw_m: Vec<bool> = resized.as_raw().iter().map(|&v| v > 127).collect();
    let cleaned = clean_fg_mask(&raw_m, nw, WORK_H);

    // Pad by 4px on all sides
    let pw = nw + 8;
    let ph = WORK_H + 8;
    let mut m = vec![false; pw * ph];
    let (mut top, mut bot) = (ph, 0usize);
    let mut any_m = false;
    for y in 0..WORK_H {
        for x in 0..nw {
            if cleaned[y * nw + x] {
                m[(y + 4) * pw + (x + 4)] = true;
                top = top.min(y + 4);
                bot = bot.max(y + 5);
                any_m = true;
            }
        }
    }
    if !any_m {
        return json!({
            "figures": 0, "head_blobs": 0, "components": 0,
            "ok": true, "reason": "no clean silhouette"
        });
    }
    let h_sil = (bot - top) as f32;
    let (_, raw_comps) = cc_4(&m, pw, ph);

    let hb_end = (top + ((0.10 * h_sil) as usize).max(1)).min(ph);
    let mut hb_cols = vec![false; pw];
    for y in top..hb_end {
        for x in 0..pw {
            if m[y * pw + x] {
                hb_cols[x] = true;
            }
        }
    }
    let head_blobs = find_1d_blobs(&hb_cols, 0.08 * h_sil, 1.0).len();

    // Vertical opening of length L (odd)
    let l_len = (((OPEN_LEN * h_sil).round() as usize).max(3)) | 1;
    let half_l = l_len / 2;
    let mut v_eroded = vec![false; pw * ph];
    for x in 0..pw {
        let mut run = 0usize;
        for y in 0..ph {
            if m[y * pw + x] {
                run += 1;
                if run >= l_len {
                    v_eroded[(y - half_l) * pw + x] = true;
                }
            } else {
                run = 0;
            }
        }
    }
    let mut body = vec![false; pw * ph];
    for x in 0..pw {
        for y in 0..ph {
            if v_eroded[y * pw + x] {
                let y_lo = y.saturating_sub(half_l);
                let y_hi = (y + half_l).min(ph - 1);
                for yy in y_lo..=y_hi {
                    body[yy * pw + x] = true;
                }
            }
        }
    }

    let (lab, n) = cc_4(&body, pw, ph);
    if n == 0 {
        return json!({
            "figures": 0, "head_blobs": head_blobs, "components": raw_comps,
            "ok": true, "reason": "nothing left after removing thin parts"
        });
    }

    // Per-component bounding boxes and areas
    let mut min_y = vec![ph; n + 1];
    let mut max_y = vec![0usize; n + 1];
    let mut min_x = vec![pw; n + 1];
    let mut max_x = vec![0usize; n + 1];
    let mut areas = vec![0usize; n + 1];
    for y in 0..ph {
        for x in 0..pw {
            let l = lab[y * pw + x] as usize;
            if l > 0 {
                min_y[l] = min_y[l].min(y);
                max_y[l] = max_y[l].max(y + 1);
                min_x[l] = min_x[l].min(x);
                max_x[l] = max_x[l].max(x + 1);
                areas[l] += 1;
            }
        }
    }
    let amax = (*areas[1..].iter().max().unwrap_or(&1)).max(1) as f32;

    let mut total_figs = 0usize;
    let mut parts: Vec<Value> = Vec::new();
    for cid in 1..=n {
        let cy0 = min_y[cid];
        let cy1 = max_y[cid];
        let cx0 = min_x[cid];
        let cx1 = max_x[cid];
        let ch_c = cy1.saturating_sub(cy0);
        if ch_c == 0 {
            continue;
        }
        let n_top = ((TOP_ROWS * h_sil).round() as usize).max(2).min(ch_c);
        let mut attached = 0usize;
        for r in 0..n_top {
            let gy = cy0 + r;
            let mut gl = None;
            let mut gr = None;
            for x in cx0..cx1 {
                if lab[gy * pw + x] as usize == cid {
                    if gl.is_none() {
                        gl = Some(x);
                    }
                    gr = Some(x);
                }
            }
            let (Some(gl), Some(gr)) = (gl, gr) else {
                continue;
            };
            let left_lo = gl.saturating_sub(6);
            let left_hi = gl.saturating_sub(1);
            let left_att = left_lo < left_hi && (left_lo..left_hi).all(|x| m[gy * pw + x]);
            let right_lo = (gr + 2).min(pw);
            let right_hi = (gr + 7).min(pw);
            let right_att = right_lo < right_hi && (right_lo..right_hi).all(|x| m[gy * pw + x]);
            if left_att || right_att {
                attached += 1;
            }
        }

        let rel_top = (cy0 as f32 - top as f32) / h_sil;
        let rel_bot = (cy1 as f32 - top as f32) / h_sil;
        let rel_h = ch_c as f32 / h_sil;
        let mean_w = areas[cid] as f32 / ch_c.max(1) as f32 / h_sil;
        let area_rel = areas[cid] as f32 / amax;
        let top_att = attached as f32 / n_top.max(1) as f32;
        let rel_x = (cx0 + cx1) as f32 * 0.5 / h_sil;

        let is_fig = rel_top <= TOP_MAX
            && rel_bot >= BOTTOM_MIN
            && rel_h >= HEIGHT_MIN
            && mean_w >= MEAN_W_MIN
            && area_rel >= AREA_REL_MIN
            && top_att <= TOP_ATTACHED_MAX;

        let mut fig_n = if is_fig { 1usize } else { 0usize };
        let mut heads_n: Option<usize> = None;
        if is_fig && mean_w >= MERGED_MEAN_W {
            let hb_rows = ((HEAD_BAND * h_sil) as usize).max(1).min(ch_c);
            let cw_c = cx1 - cx0;
            let mut cols = vec![false; cw_c];
            for y in cy0..(cy0 + hb_rows) {
                for x in cx0..cx1 {
                    if lab[y * pw + x] as usize == cid {
                        cols[x - cx0] = true;
                    }
                }
            }
            let heads = find_1d_blobs(&cols, MERGED_HEAD_GAP * h_sil, MERGED_HEAD_W * h_sil);
            heads_n = Some(heads.len());
            if heads.len() >= 2 {
                let ws: Vec<usize> = heads.iter().map(|&(a, b)| b - a + 1).collect();
                let mn_w = *ws.iter().min().unwrap();
                let mx_w = *ws.iter().max().unwrap();
                if (mn_w as f32) >= 0.5 * (mx_w as f32) {
                    fig_n = heads.len();
                }
            }
        }
        total_figs += fig_n;
        let mut p_obj = json!({
            "top": (rel_top * 1000.0).round() / 1000.0,
            "bottom": (rel_bot * 1000.0).round() / 1000.0,
            "height": (rel_h * 1000.0).round() / 1000.0,
            "mean_w": (mean_w * 1000.0).round() / 1000.0,
            "area_rel": (area_rel * 1000.0).round() / 1000.0,
            "top_attached": (top_att * 1000.0).round() / 1000.0,
            "x": (rel_x * 1000.0).round() / 1000.0,
            "n": fig_n,
        });
        if let Some(hn) = heads_n {
            p_obj["heads"] = json!(hn);
        }
        parts.push(p_obj);
    }

    parts.sort_by(|a, b| {
        let xa = a.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let xb = b.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
        xa.total_cmp(&xb)
    });
    let ok = total_figs <= 1;
    let reason = if ok {
        String::new()
    } else {
        format!("{} separate figures", total_figs)
    };
    json!({
        "figures": total_figs,
        "head_blobs": head_blobs,
        "components": raw_comps,
        "ok": ok,
        "reason": reason,
        "parts": parts,
    })
}

/// Number of separate figures `count_figures` sees (0 when there is no clean silhouette).
pub fn figure_count(img: &DynamicImage) -> usize {
    count_figures(img).get("figures").and_then(|v| v.as_u64()).unwrap_or(0) as usize
}

/// `figure_count` on a borrowed `w x h` RGBA buffer.
pub fn figure_count_rgba(raw: &[u8], w: usize, h: usize) -> usize {
    count_figures_rgba(raw, w, h).get("figures").and_then(|v| v.as_u64()).unwrap_or(0) as usize
}

/// Where to cut a two-view sheet into its front and side figure: the middle of the empty column run (no
/// foreground in the column) nearest to `seam` with foreground on both sides. The model does not keep the side
/// figure inside its panel (it often starts left of the seam), so a fixed cut at the seam would slice it.
/// None when the figures touch or there is only one.
pub fn two_view_split_x(cut: &RgbaImage, seam: u32) -> Option<u32> {
    const MIN_GAP: usize = 4; // narrower empty runs are noise inside a figure
    let (fg, w, h) = foreground_mask(&DynamicImage::ImageRgba8(cut.clone()))?;
    let occupied: Vec<bool> = (0..w).map(|x| (0..h).filter(|&y| fg[y * w + x]).count() >= 3).collect();
    let first = occupied.iter().position(|&o| o)?;
    let last = occupied.iter().rposition(|&o| o)?;
    let mut best: Option<(u32, u32)> = None; // (distance to the seam, gap centre)
    let mut x = first;
    while x < last {
        if occupied[x] {
            x += 1;
            continue;
        }
        let start = x;
        while x < last && !occupied[x] {
            x += 1;
        }
        if x - start >= MIN_GAP {
            let centre = ((start + x) / 2) as u32;
            let d = centre.abs_diff(seam);
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, centre));
            }
        }
    }
    best.map(|(_, c)| c)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_speck_is_framed_without_scaling_the_whole_sheet() {
        // 6x6 px on a 1024 sheet: filling 86% of the canvas scales it ~147x (the full sheet would be
        // ~150k px a side). The 2 px high line scales by ~440x.
        for (w, h) in [(6u32, 6u32), (600, 2)] {
            let raw = DynamicImage::ImageRgb8(RgbImage::from_pixel(1024, 1024, Rgb([255, 255, 255])));
            let mut cut = RgbaImage::new(1024, 1024);
            for y in 500..500 + h {
                for x in 200..200 + w {
                    cut.put_pixel(x, y, Rgba([60, 40, 90, 255]));
                }
            }
            let (rgb, rgba) = normalize_tpose_sheet(&raw, &cut, 1024, 0.86, 0.06, [255, 255, 255]);
            assert_eq!((rgb.dimensions(), rgba.dimensions()), ((1024, 1024), (1024, 1024)));
            assert!(rgba.pixels().any(|p| p[3] > 0), "the speck should be on the canvas");
            let aligned = make_aligned_norm_raw(&raw, Some(&cut), 1024, 0.86, 0.06, [255, 255, 255]);
            assert_eq!(aligned.dimensions(), (1024, 1024));
            let (pa, pb) = prop_view_frame(&raw, &cut, 1024, 0.82);
            assert_eq!((pa.dimensions(), pb.dimensions()), ((1024, 1024), (1024, 1024)));
        }
    }

    #[test]
    fn scaling_only_the_visible_part_matches_scaling_the_whole() {
        // the cropped path draws the same pixels as resizing everything (away from the crop edges)
        let mut src = RgbImage::new(40, 40);
        for (x, y, p) in src.enumerate_pixels_mut() {
            *p = Rgb([(x * 6) as u8, (y * 6) as u8, ((x + y) * 3) as u8]);
        }
        let (out, off) = (400u32, -130i64);
        let full = image::imageops::resize(&src, out, out, FilterType::Lanczos3);
        let (part, ox, oy) = scale_onto_canvas(&src, out, out, off, off, 64).unwrap();
        assert!(part.width() < out && part.height() < out, "only the visible part is resized");
        let mut worst = 0i32;
        for cy in 8..56i64 {
            for cx in 8..56i64 {
                let a = full.get_pixel((cx - off) as u32, (cy - off) as u32);
                let b = part.get_pixel((cx - ox) as u32, (cy - oy) as u32);
                for c in 0..3 {
                    worst = worst.max((a[c] as i32 - b[c] as i32).abs());
                }
            }
        }
        assert!(worst <= 2, "the visible part differs by {}", worst);
    }

    use super::*;

    fn two_blob_sheet(gap_from: u32, gap_to: u32) -> RgbaImage {
        let mut im = RgbaImage::from_pixel(1536, 1024, Rgba([0, 0, 0, 0]));
        for y in 100..900 {
            for x in (200..gap_from).chain(gap_to..1300) {
                im.put_pixel(x, y, Rgba([90, 90, 200, 255]));
            }
            if (300..320).contains(&y) {
                for x in 80..200 {
                    im.put_pixel(x, y, Rgba([90, 90, 200, 255])); // an arm
                }
            }
        }
        im
    }

    #[test]
    fn two_view_split_finds_the_gap_even_left_of_the_seam() {
        assert_eq!(two_view_split_x(&two_blob_sheet(900, 960), 1024), Some(930));
        assert_eq!(two_view_split_x(&two_blob_sheet(1100, 1180), 1024), Some(1140));
        assert_eq!(two_view_split_x(&two_blob_sheet(900, 902), 1024), None, "touching figures");
        let one = RgbaImage::from_fn(1536, 1024, |x, _| if (200..900).contains(&x) { Rgba([9, 9, 9, 255]) } else { Rgba([0, 0, 0, 0]) });
        assert_eq!(two_view_split_x(&one, 1024), None, "single figure");
    }

    #[test]
    fn ref_resize_reaches_the_requested_area_both_ways() {
        let small = DynamicImage::ImageRgba8(RgbaImage::from_pixel(256, 256, Rgba([10, 20, 30, 255])));
        assert_eq!(resize_ref_for_megapixels(&small, 0.25).dimensions(), (512, 512));
        let odd = DynamicImage::ImageRgba8(RgbaImage::from_pixel(341, 341, Rgba([10, 20, 30, 255])));
        assert_eq!(resize_ref_for_megapixels(&odd, 0.25).dimensions(), (512, 512));
        let wide = DynamicImage::ImageRgba8(RgbaImage::from_pixel(2048, 1024, Rgba([10, 20, 30, 0])));
        let out = resize_ref_for_megapixels(&wide, 0.25);
        assert_eq!(out.dimensions(), (720, 368));
        assert_eq!(out.get_pixel(5, 5), &Rgb([255, 255, 255]), "transparent areas go to white");
        let exact = DynamicImage::ImageRgba8(RgbaImage::from_pixel(512, 512, Rgba([1, 2, 3, 255])));
        assert_eq!(resize_ref_for_megapixels(&exact, 0.25).dimensions(), (512, 512));
        assert_eq!(resize_ref_for_megapixels(&small, 0.0).dimensions(), (256, 256));
    }

    fn draw_humanoid(img: &mut RgbaImage, cx: i32, top: i32, h: i32) {
        let fill = |im: &mut RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32| {
            let (w, hh) = im.dimensions();
            for y in y0.max(0)..y1.min(hh as i32) {
                for x in x0.max(0)..x1.min(w as i32) {
                    im.put_pixel(x as u32, y as u32, Rgba([100, 120, 200, 255]));
                }
            }
        };
        // Head + torso + legs + T-pose arms
        fill(img, cx - 18, top, cx + 18, top + h / 6);
        fill(img, cx - 22, top + h / 6, cx + 22, top + h / 2);
        fill(img, cx - 80, top + h / 5, cx + 80, top + h / 5 + 14);
        fill(img, cx - 20, top + h / 2, cx - 4, top + h);
        fill(img, cx + 4, top + h / 2, cx + 20, top + h);
    }

    #[test]
    fn test_count_figures_single_vs_double() {
        let mut one = RgbaImage::new(512, 512);
        draw_humanoid(&mut one, 256, 60, 380);
        let r1 = count_figures(&DynamicImage::ImageRgba8(one));
        assert_eq!(r1["figures"], 1);
        assert_eq!(r1["ok"], true);

        let mut two = RgbaImage::new(512, 512);
        draw_humanoid(&mut two, 150, 60, 380);
        draw_humanoid(&mut two, 360, 60, 380);
        let r2 = count_figures(&DynamicImage::ImageRgba8(two));
        assert_eq!(r2["figures"], 2);
        assert_eq!(r2["ok"], false);
    }

    #[test]
    fn test_normalize_tpose_sheet_height_and_foot_margin() {
        let mut src = RgbaImage::new(512, 512);
        draw_humanoid(&mut src, 220, 100, 250);
        let dyn_im = DynamicImage::ImageRgba8(src.clone());
        let (_, norm_rgba) =
            normalize_tpose_sheet(&dyn_im, &src, 512, 0.84, 0.06, [242, 242, 245]);
        let (mut y0, mut y1) = (512u32, 0u32);
        for (_, y, p) in norm_rgba.enumerate_pixels() {
            if p[3] > 24 {
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
        let sil_h = (y1 - y0 + 1) as f32;
        assert!((sil_h - 512.0 * 0.84).abs() <= 4.0);
        let foot_target = 512.0 * (1.0 - 0.06);
        assert!(((y1 + 1) as f32 - foot_target).abs() <= 4.0);
    }

    #[test]
    fn wide_silhouette_fits_horizontally_without_clipping() {
        let mut src = RgbaImage::from_pixel(1216, 832, Rgba([0, 0, 0, 0]));
        for y in 200..650 {
            for x in 108..1108 {
                src.put_pixel(x, y, Rgba([70, 90, 140, 255]));
            }
        }
        let mut raw_rgb = RgbImage::from_pixel(1216, 832, Rgb([255, 255, 255]));
        for y in 200..650 {
            for x in 108..1108 {
                raw_rgb.put_pixel(x, y, Rgb([70, 90, 140]));
            }
        }
        let dyn_im = DynamicImage::ImageRgb8(raw_rgb);
        let (_, norm_rgba) = normalize_tpose_sheet(&dyn_im, &src, 1024, 0.86, 0.06, [255, 255, 255]);
        let (mut x0, mut x1) = (1024u32, 0u32);
        for (x, _, p) in norm_rgba.enumerate_pixels() {
            if p[3] > 24 {
                x0 = x0.min(x);
                x1 = x1.max(x);
            }
        }
        let w = x1 - x0 + 1;
        assert!(x0 >= 10 && x1 <= 1014 && (975..=990).contains(&w), "x0={x0} x1={x1} w={w}");
        let aligned = make_aligned_norm_raw(&dyn_im, Some(&src), 1024, 0.86, 0.06, [255, 255, 255]);
        let (mut ax0, mut ax1) = (1024u32, 0u32);
        for (x, _, p) in aligned.enumerate_pixels() {
            if p[0] < 240 {
                ax0 = ax0.min(x);
                ax1 = ax1.max(x);
            }
        }
        assert!(ax0 >= 10 && ax1 <= 1014, "aligned ax0={ax0} ax1={ax1}");
    }
}
