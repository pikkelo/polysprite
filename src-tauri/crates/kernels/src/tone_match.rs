//! Reference-calibrated Oklab tone and chroma recovery for multi-view paint buffers.
//!
//! Fits one Oklab percentile curve from the front painted view (`v0`, foreground) against
//! the reference RGBA image (`alpha > 128`) and applies it identically to every view's
//! foreground via a `33^3` Oklab 3D LUT with hue-preserving chroma gamut clamping, leaving
//! background pixels and alpha channels bit-for-bit untouched.

use crate::error::KernelError;

pub const LUT_SIZE: usize = 33;
pub const DEFAULT_STRENGTH: f32 = 0.80;
pub const MIN_FG_PIXELS: usize = 64;
pub const MAX_SAMPLES: usize = 8192;

/// Fitted Oklab contrast, lightness-shift, and chroma-gain parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneParams {
    pub src_p50: f32,
    pub gain_l: f32,
    pub shift_l: f32,
    pub gain_c: f32,
}

/// 3D sRGB LUT (`size^3`, R varying fastest, G middle, B slowest) matching Pillow's `Color3DLUT`.
#[derive(Clone, Debug)]
pub struct ToneLut {
    pub size: usize,
    pub table: Vec<[f32; 3]>,
}

#[inline]
fn srgb_to_linear(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn linear_to_oklab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.0).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.0).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.0).cbrt();
    let big_l = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    let a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    let bk = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
    (big_l, a, bk)
}

#[inline]
fn oklab_to_linear(big_l: f32, a: f32, b: f32) -> (f32, f32, f32) {
    let l = (big_l + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let m = (big_l - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let s = (big_l - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    (r, g, bl)
}

#[inline]
fn soft_lightness(l: f32) -> f32 {
    let out = if l > 0.92 {
        0.92 + 0.08 * ((l - 0.92) / 0.08).tanh()
    } else {
        l
    };
    let out = if out < 0.06 {
        0.06 - 0.06 * ((0.06 - out) / 0.06).tanh()
    } else {
        out
    };
    out.clamp(0.0, 1.0)
}

#[inline]
fn oklab_to_srgb_gamut_clamped(big_l: f32, a: f32, b: f32) -> [f32; 3] {
    const EPS: f32 = 1e-4;
    let (mut r, mut g, mut bl) = oklab_to_linear(big_l, a, b);
    let in_gamut = |rr: f32, gg: f32, bb: f32| {
        rr >= -EPS && rr <= 1.0 + EPS && gg >= -EPS && gg <= 1.0 + EPS && bb >= -EPS && bb <= 1.0 + EPS
    };
    if !in_gamut(r, g, bl) {
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        for _ in 0..7 {
            let mid = 0.5 * (lo + hi);
            let (rr, gg, bb) = oklab_to_linear(big_l, a * mid, b * mid);
            if in_gamut(rr, gg, bb) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (rr, gg, bb) = oklab_to_linear(big_l, a * lo, b * lo);
        r = rr;
        g = gg;
        bl = bb;
    }
    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(bl)]
}

fn percentile_sorted(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn depth_fg_mask(
    depth: &[u8],
    dw: u32,
    dh: u32,
    target_w: u32,
    target_h: u32,
) -> Result<Vec<bool>, KernelError> {
    if dw == 0 || dh == 0 || target_w == 0 || target_h == 0 {
        return Err(KernelError::invalid("tone_match: depth or target image has zero dimension"));
    }
    let d_pix = (dw as usize)
        .checked_mul(dh as usize)
        .ok_or_else(|| KernelError::invalid("tone_match: depth dimensions overflow"))?;
    if d_pix == 0 || depth.len() % d_pix != 0 {
        return Err(KernelError::invalid(format!(
            "tone_match: depth buffer length {} is not a multiple of {}x{}",
            depth.len(),
            dw,
            dh
        )));
    }
    let ch = depth.len() / d_pix;
    if !matches!(ch, 1 | 3 | 4) {
        return Err(KernelError::invalid(format!(
            "tone_match: depth buffer must have 1, 3, or 4 channels, got {}",
            ch
        )));
    }
    let is_fg_at = |idx: usize| -> bool {
        let base = idx * ch;
        let check = ch.min(3);
        (0..check).any(|c| depth[base + c] > 0)
    };
    let tw = target_w as usize;
    let th = target_h as usize;
    let mut mask = vec![false; tw * th];
    if dw == target_w && dh == target_h {
        for (i, m) in mask.iter_mut().enumerate() {
            *m = is_fg_at(i);
        }
    } else {
        let dw_u = dw as usize;
        let dh_u = dh as usize;
        for y in 0..th {
            let sy = ((y as u64 * dh_u as u64) / th as u64).min((dh_u - 1) as u64) as usize;
            let srow = sy * dw_u;
            let drow = y * tw;
            for x in 0..tw {
                let sx = ((x as u64 * dw_u as u64) / tw as u64).min((dw_u - 1) as u64) as usize;
                mask[drow + x] = is_fg_at(srow + sx);
            }
        }
    }
    Ok(mask)
}

fn validate_img_buf(bytes: &[u8], w: u32, h: u32, channels: usize, label: &str) -> Result<usize, KernelError> {
    if w == 0 || h == 0 {
        return Err(KernelError::invalid(format!("tone_match: {} has zero dimensions", label)));
    }
    let npix = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| KernelError::invalid(format!("tone_match: {} dimensions overflow", label)))?;
    let expected = npix
        .checked_mul(channels)
        .ok_or_else(|| KernelError::invalid(format!("tone_match: {} byte length overflow", label)))?;
    if bytes.len() != expected {
        return Err(KernelError::invalid(format!(
            "tone_match: {} expected {} bytes ({}x{}x{}), got {}",
            label,
            expected,
            w,
            h,
            channels,
            bytes.len()
        )));
    }
    Ok(npix)
}

fn fit_from_fg_samples(src_fg: &[[u8; 3]], ref_fg: &[[u8; 3]]) -> Option<ToneParams> {
    if ref_fg.len() < MIN_FG_PIXELS || src_fg.len() < MIN_FG_PIXELS {
        return None;
    }
    let collect_oklab = |pixels: &[[u8; 3]]| -> (Vec<f32>, Vec<f32>) {
        let stride = if pixels.len() <= MAX_SAMPLES {
            1
        } else {
            (pixels.len() / MAX_SAMPLES).max(1)
        };
        let mut ls = Vec::with_capacity(pixels.len() / stride + 1);
        let mut cs = Vec::with_capacity(pixels.len() / stride + 1);
        for p in pixels.iter().step_by(stride) {
            let r = srgb_to_linear(p[0] as f32 / 255.0);
            let g = srgb_to_linear(p[1] as f32 / 255.0);
            let b = srgb_to_linear(p[2] as f32 / 255.0);
            let (l, a, bk) = linear_to_oklab(r, g, b);
            ls.push(l);
            cs.push(a.hypot(bk));
        }
        ls.sort_by(|x, y| x.total_cmp(y));
        cs.sort_by(|x, y| x.total_cmp(y));
        (ls, cs)
    };

    let (r_l, r_c) = collect_oklab(ref_fg);
    let (s_l, s_c) = collect_oklab(src_fg);

    let r_p5 = percentile_sorted(&r_l, 5.0);
    let r_p50 = percentile_sorted(&r_l, 50.0);
    let r_p95 = percentile_sorted(&r_l, 95.0);
    let s_p5 = percentile_sorted(&s_l, 5.0);
    let s_p50 = percentile_sorted(&s_l, 50.0);
    let s_p95 = percentile_sorted(&s_l, 95.0);
    let r_c85 = percentile_sorted(&r_c, 85.0);
    let s_c85 = percentile_sorted(&s_c, 85.0);

    let gain_l = ((r_p95 - r_p5) / (s_p95 - s_p5).max(0.05)).clamp(1.0, 1.85);
    let shift_l = (r_p50 - s_p50).clamp(-0.10, 0.10);
    let gain_c = (r_c85 / s_c85.max(0.015)).clamp(1.0, 1.55);

    if (gain_l - 1.0).abs() < 0.02 && shift_l.abs() < 0.01 && (gain_c - 1.0).abs() < 0.02 {
        return None;
    }
    Some(ToneParams {
        src_p50: s_p50,
        gain_l,
        shift_l,
        gain_c,
    })
}

/// Build a `size^3` Oklab contrast + chroma 3D LUT with hue-preserving gamut clamping.
pub fn build_tone_lut(params: ToneParams, strength: f32, size: usize) -> Result<ToneLut, KernelError> {
    if size < 2 || size > 65 {
        return Err(KernelError::invalid("tone_match: LUT size must be between 2 and 65"));
    }
    if !strength.is_finite() {
        return Err(KernelError::invalid("tone_match: strength must be finite"));
    }
    let eff_l = 1.0 + strength * (params.gain_l - 1.0);
    let eff_c = 1.0 + strength * (params.gain_c - 1.0);
    let eff_shift = strength * params.shift_l;
    let apply_soft = eff_l != 1.0 || eff_shift != 0.0;

    let denom = (size - 1) as f32;
    let mut table = Vec::with_capacity(size * size * size);
    for bi in 0..size {
        let b_lin = srgb_to_linear(bi as f32 / denom);
        for gi in 0..size {
            let g_lin = srgb_to_linear(gi as f32 / denom);
            for ri in 0..size {
                let r_lin = srgb_to_linear(ri as f32 / denom);
                let (l, a, bk) = linear_to_oklab(r_lin, g_lin, b_lin);
                let mut l2 = params.src_p50 + (l - params.src_p50) * eff_l + eff_shift;
                if apply_soft {
                    l2 = soft_lightness(l2);
                }
                table.push(oklab_to_srgb_gamut_clamped(l2, a * eff_c, bk * eff_c));
            }
        }
    }
    Ok(ToneLut { size, table })
}

impl ToneLut {
    /// Trilinear lookup for one sRGB pixel `[r, g, b]` in `0..=255`.
    #[inline]
    pub fn sample_rgb(&self, rgb: [u8; 3]) -> [u8; 3] {
        let s = self.size;
        let scale = (s - 1) as f32 / 255.0;
        let rf = rgb[0] as f32 * scale;
        let gf = rgb[1] as f32 * scale;
        let bf = rgb[2] as f32 * scale;

        let r0 = (rf.floor() as usize).min(s - 1);
        let g0 = (gf.floor() as usize).min(s - 1);
        let b0 = (bf.floor() as usize).min(s - 1);
        let r1 = (r0 + 1).min(s - 1);
        let g1 = (g0 + 1).min(s - 1);
        let b1 = (b0 + 1).min(s - 1);

        let dr = rf - r0 as f32;
        let dg = gf - g0 as f32;
        let db = bf - b0 as f32;

        let idx = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
            self.table[(bi * s + gi) * s + ri]
        };

        let c000 = idx(r0, g0, b0);
        let c100 = idx(r1, g0, b0);
        let c010 = idx(r0, g1, b0);
        let c110 = idx(r1, g1, b0);
        let c001 = idx(r0, g0, b1);
        let c101 = idx(r1, g0, b1);
        let c011 = idx(r0, g1, b1);
        let c111 = idx(r1, g1, b1);

        let mut out = [0u8; 3];
        for c in 0..3 {
            let c00 = c000[c] + (c100[c] - c000[c]) * dr;
            let c10 = c010[c] + (c110[c] - c010[c]) * dr;
            let c01 = c001[c] + (c101[c] - c001[c]) * dr;
            let c11 = c011[c] + (c111[c] - c011[c]) * dr;
            let c0 = c00 + (c10 - c00) * dg;
            let c1 = c01 + (c11 - c01) * dg;
            let val = c0 + (c1 - c0) * db;
            out[c] = (val * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        out
    }
}

/// Fit `(src_p50, gain_l, shift_l, gain_c)` from an RGBA front view (`v0_rgba`, foreground from
/// optional depth or `alpha > 128`) against an RGBA reference image (`alpha > 128`).
pub fn fit_tone_params_rgba(
    v0_rgba: &[u8],
    v0_w: u32,
    v0_h: u32,
    v0_depth: Option<(&[u8], u32, u32)>,
    ref_rgba: &[u8],
    ref_w: u32,
    ref_h: u32,
) -> Result<Option<ToneParams>, KernelError> {
    let v0_npix = validate_img_buf(v0_rgba, v0_w, v0_h, 4, "v0_rgba")?;
    let ref_npix = validate_img_buf(ref_rgba, ref_w, ref_h, 4, "ref_rgba")?;

    let mut ref_fg = Vec::with_capacity(ref_npix);
    for i in 0..ref_npix {
        let o = i * 4;
        if ref_rgba[o + 3] > 128 {
            ref_fg.push([ref_rgba[o], ref_rgba[o + 1], ref_rgba[o + 2]]);
        }
    }

    let mut src_fg = Vec::with_capacity(v0_npix);
    if let Some((depth, dw, dh)) = v0_depth {
        let mask = depth_fg_mask(depth, dw, dh, v0_w, v0_h)?;
        for (i, &fg) in mask.iter().enumerate() {
            if fg {
                let o = i * 4;
                src_fg.push([v0_rgba[o], v0_rgba[o + 1], v0_rgba[o + 2]]);
            }
        }
    } else {
        for i in 0..v0_npix {
            let o = i * 4;
            if v0_rgba[o + 3] > 128 {
                src_fg.push([v0_rgba[o], v0_rgba[o + 1], v0_rgba[o + 2]]);
            }
        }
    }

    Ok(fit_from_fg_samples(&src_fg, &ref_fg))
}

/// Fit tone params from an RGB front view + depth buffer against an RGBA reference image.
pub fn fit_tone_params_rgb(
    v0_rgb: &[u8],
    v0_w: u32,
    v0_h: u32,
    v0_depth: (&[u8], u32, u32),
    ref_rgba: &[u8],
    ref_w: u32,
    ref_h: u32,
) -> Result<Option<ToneParams>, KernelError> {
    let v0_npix = validate_img_buf(v0_rgb, v0_w, v0_h, 3, "v0_rgb")?;
    let ref_npix = validate_img_buf(ref_rgba, ref_w, ref_h, 4, "ref_rgba")?;
    let mask = depth_fg_mask(v0_depth.0, v0_depth.1, v0_depth.2, v0_w, v0_h)?;

    let mut ref_fg = Vec::with_capacity(ref_npix);
    for i in 0..ref_npix {
        let o = i * 4;
        if ref_rgba[o + 3] > 128 {
            ref_fg.push([ref_rgba[o], ref_rgba[o + 1], ref_rgba[o + 2]]);
        }
    }

    let mut src_fg = Vec::with_capacity(v0_npix);
    for (i, &fg) in mask.iter().enumerate() {
        if fg {
            let o = i * 3;
            src_fg.push([v0_rgb[o], v0_rgb[o + 1], v0_rgb[o + 2]]);
        }
    }
    Ok(fit_from_fg_samples(&src_fg, &ref_fg))
}

/// Apply a pre-built `ToneLut` to foreground pixels of one RGBA buffer, preserving
/// background pixels and all alpha bytes bit-for-bit.
pub fn apply_tone_lut_rgba(
    rgba: &[u8],
    w: u32,
    h: u32,
    depth: Option<(&[u8], u32, u32)>,
    lut: &ToneLut,
) -> Result<Vec<u8>, KernelError> {
    let npix = validate_img_buf(rgba, w, h, 4, "view_rgba")?;
    let mut out = rgba.to_vec();
    if let Some((d_bytes, dw, dh)) = depth {
        let mask = depth_fg_mask(d_bytes, dw, dh, w, h)?;
        for (i, &fg) in mask.iter().enumerate() {
            if fg {
                let o = i * 4;
                let mapped = lut.sample_rgb([rgba[o], rgba[o + 1], rgba[o + 2]]);
                out[o] = mapped[0];
                out[o + 1] = mapped[1];
                out[o + 2] = mapped[2];
            }
        }
    } else {
        for i in 0..npix {
            let o = i * 4;
            if rgba[o + 3] > 128 {
                let mapped = lut.sample_rgb([rgba[o], rgba[o + 1], rgba[o + 2]]);
                out[o] = mapped[0];
                out[o + 1] = mapped[1];
                out[o + 2] = mapped[2];
            }
        }
    }
    Ok(out)
}

/// Apply a pre-built `ToneLut` to foreground pixels of one RGB buffer (masked by `depth`),
/// leaving background pixels bit-for-bit untouched.
pub fn apply_tone_lut_rgb(
    rgb: &[u8],
    w: u32,
    h: u32,
    depth: (&[u8], u32, u32),
    lut: &ToneLut,
) -> Result<Vec<u8>, KernelError> {
    let _npix = validate_img_buf(rgb, w, h, 3, "view_rgb")?;
    let mask = depth_fg_mask(depth.0, depth.1, depth.2, w, h)?;
    let mut out = rgb.to_vec();
    for (i, &fg) in mask.iter().enumerate() {
        if fg {
            let o = i * 3;
            let mapped = lut.sample_rgb([rgb[o], rgb[o + 1], rgb[o + 2]]);
            out[o] = mapped[0];
            out[o + 1] = mapped[1];
            out[o + 2] = mapped[2];
        }
    }
    Ok(out)
}

/// Harmonize a list of RGBA views against `ref_rgba` using one Oklab LUT fitted from view 0.
/// Background pixels and alpha values are preserved bit-for-bit.
pub fn match_views_to_ref_rgba(
    views: &[(&[u8], u32, u32)],
    depths: Option<&[(&[u8], u32, u32)]>,
    ref_rgba: &[u8],
    ref_w: u32,
    ref_h: u32,
    strength: f32,
) -> Result<Vec<Vec<u8>>, KernelError> {
    if views.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(ds) = depths {
        if ds.len() != views.len() {
            return Err(KernelError::invalid(
                "tone_match: depths length must match views length",
            ));
        }
    }
    let d0 = depths.map(|ds| ds[0]);
    let Some(params) = fit_tone_params_rgba(views[0].0, views[0].1, views[0].2, d0, ref_rgba, ref_w, ref_h)? else {
        // Validate remaining views' buffer sizes before returning unchanged copies
        for &(v, w, h) in views {
            validate_img_buf(v, w, h, 4, "view_rgba")?;
        }
        return Ok(views.iter().map(|(v, _, _)| v.to_vec()).collect());
    };
    let lut = build_tone_lut(params, strength, LUT_SIZE)?;
    let mut out = Vec::with_capacity(views.len());
    for (i, &(v, w, h)) in views.iter().enumerate() {
        let d = depths.map(|ds| ds[i]);
        out.push(apply_tone_lut_rgba(v, w, h, d, &lut)?);
    }
    Ok(out)
}

/// Harmonize a list of RGB views + depth masks against `ref_rgba` using one Oklab LUT fitted from view 0.
pub fn match_views_to_ref_rgb(
    views: &[(&[u8], u32, u32)],
    depths: &[(&[u8], u32, u32)],
    ref_rgba: &[u8],
    ref_w: u32,
    ref_h: u32,
    strength: f32,
) -> Result<Vec<Vec<u8>>, KernelError> {
    if views.is_empty() {
        return Ok(Vec::new());
    }
    if depths.len() != views.len() {
        return Err(KernelError::invalid(
            "tone_match: depths length must match views length",
        ));
    }
    let Some(params) = fit_tone_params_rgb(views[0].0, views[0].1, views[0].2, depths[0], ref_rgba, ref_w, ref_h)? else {
        for &(v, w, h) in views {
            validate_img_buf(v, w, h, 3, "view_rgb")?;
        }
        return Ok(views.iter().map(|(v, _, _)| v.to_vec()).collect());
    };
    let lut = build_tone_lut(params, strength, LUT_SIZE)?;
    let mut out = Vec::with_capacity(views.len());
    for (i, &(v, w, h)) in views.iter().enumerate() {
        out.push(apply_tone_lut_rgb(v, w, h, depths[i], &lut)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_gradient_rgba(w: u32, h: u32, lo: u8, hi: u8, bg_rgb: [u8; 3]) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let inside = x >= 2 && x + 2 < w && y >= 2 && y + 2 < h;
                if inside {
                    let t = (x - 2) as f32 / (w - 5).max(1) as f32;
                    let r = (lo as f32 + t * (hi as f32 - lo as f32)).round() as u8;
                    let g = (lo as f32 + (1.0 - t) * (hi as f32 - lo as f32) * 0.5).round() as u8;
                    let b = lo.saturating_add(((y as f32 / h as f32) * 40.0) as u8).min(hi);
                    buf[o] = r;
                    buf[o + 1] = g;
                    buf[o + 2] = b;
                    buf[o + 3] = 255;
                } else {
                    buf[o] = bg_rgb[0];
                    buf[o + 1] = bg_rgb[1];
                    buf[o + 2] = bg_rgb[2];
                    buf[o + 3] = 0;
                }
            }
        }
        buf
    }

    #[test]
    fn tone_match_recovers_contrast_and_preserves_bg_and_alpha() {
        let (w, h) = (32, 32);
        // High-contrast vibrant reference
        let ref_rgba = make_gradient_rgba(w, h, 20, 240, [11, 22, 33]);
        // Washed-out low-contrast front view (lifted shadows, muted highlights)
        let washed = make_gradient_rgba(w, h, 100, 165, [77, 88, 99]);

        let params = fit_tone_params_rgba(&washed, w, h, None, &ref_rgba, w, h)
            .unwrap()
            .expect("washed view should require tone recovery");
        assert!(params.gain_l > 1.2, "expected contrast gain > 1.2, got {:?}", params);
        assert!(params.gain_c > 1.1, "expected chroma gain > 1.1, got {:?}", params);

        let matched = match_views_to_ref_rgba(
            &[(&washed, w, h)],
            None,
            &ref_rgba,
            w,
            h,
            DEFAULT_STRENGTH,
        )
        .unwrap();
        assert_eq!(matched.len(), 1);
        let out = &matched[0];

        // Background pixels (alpha == 0) must be bit-for-bit untouched
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                assert_eq!(out[o + 3], washed[o + 3], "alpha must never change");
                if washed[o + 3] == 0 {
                    assert_eq!(&out[o..o + 4], &[77, 88, 99, 0], "bg pixel modified");
                }
            }
        }

        // Foreground dynamic range must widen significantly compared to washed input
        let range = |buf: &[u8]| -> (u8, u8) {
            let (mut mn, mut mx) = (255u8, 0u8);
            for px in buf.chunks_exact(4) {
                if px[3] > 128 {
                    mn = mn.min(px[0]);
                    mx = mx.max(px[0]);
                }
            }
            (mn, mx)
        };
        let (w_lo, w_hi) = range(&washed);
        let (o_lo, o_hi) = range(out);
        assert!((o_hi - o_lo) > (w_hi - w_lo) + 25, "expected wider tone range: before {}..{}, after {}..{}", w_lo, w_hi, o_lo, o_hi);
    }

    #[test]
    fn tone_match_noop_when_already_matched_or_too_few_fg_pixels() {
        let (w, h) = (32, 32);
        let img = make_gradient_rgba(w, h, 30, 220, [5, 6, 7]);
        assert!(fit_tone_params_rgba(&img, w, h, None, &img, w, h).unwrap().is_none());

        let out = match_views_to_ref_rgba(&[(&img, w, h)], None, &img, w, h, DEFAULT_STRENGTH).unwrap();
        assert_eq!(out[0], img);

        // Fewer than MIN_FG_PIXELS (4x4 = 16) -> no-op
        let tiny = vec![200u8; 4 * 4 * 4];
        assert!(fit_tone_params_rgba(&tiny, 4, 4, None, &img, w, h).unwrap().is_none());
    }

    #[test]
    fn tone_match_rgb_with_resized_depth_mask() {
        let (w, h) = (32, 32);
        let ref_rgba = make_gradient_rgba(w, h, 20, 240, [0, 0, 0]);
        let washed_rgba = make_gradient_rgba(w, h, 105, 160, [13, 14, 15]);
        let washed_rgb: Vec<u8> = washed_rgba
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        // Half-res 16x16 grayscale depth mask (center 12x12 foreground)
        let mut depth = vec![0u8; 16 * 16];
        for y in 2..14 {
            for x in 2..14 {
                depth[y * 16 + x] = 200;
            }
        }
        let graded = match_views_to_ref_rgb(
            &[(&washed_rgb, w, h)],
            &[(&depth, 16, 16)],
            &ref_rgba,
            w,
            h,
            DEFAULT_STRENGTH,
        )
        .unwrap();
        // Corner (0, 0) has depth 0 -> untouched
        assert_eq!(&graded[0][0..3], &[13, 14, 15]);
        // Center pixel modified
        let center = (16 * 32 + 16) * 3;
        assert_ne!(&graded[0][center..center + 3], &washed_rgb[center..center + 3]);
    }
}
