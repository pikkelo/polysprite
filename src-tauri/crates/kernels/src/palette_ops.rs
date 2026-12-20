//! Unified Palette Editor & Ramp Tuner HTTP routes + texture post-processing integration
//!
//! Exports `pub fn router() -> Router<StudioState>` for mounting in `server.rs`, plus
//! `normalize_tex_post_cfg`, `apply_texture_post_for_outfit`, `try_load_preset_palette`,
//! `load_palette_anchors`, and `apply_palette_recipe_batch_sync` for `routes_3d.rs` & `tools.rs`.

use std::io::Cursor;
use std::path::{Component, Path, PathBuf};
use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::glb_patch::GlbDoc;
use super::palette_tuner::{
    anchors_from_meta_str,
    palette_ramps,
    ANCHORS_META_KEY, RAMPS_META_KEY,
};
use super::pixel::mode_downscale;
use super::pixel_post::{
    builtin_palette, has_transparency, read_palette_meta, read_palette_strip, strip_prefix_ci, strip_suffix_ci, PROJECT_PALETTE_PREFIX,
};

pub fn is_win_reserved(pid: &str) -> bool {
    matches!(
        pid,
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

pub fn safe_palette_id_strict(name: &str) -> Result<String, String> {
    let mut raw = name.trim();
    if let Some(rest) = strip_prefix_ci(raw, PROJECT_PALETTE_PREFIX) {
        raw = rest;
    }
    if let Some(rest) = strip_suffix_ci(raw, ".png") {
        raw = rest;
    }
    let pid = raw.trim().to_ascii_lowercase().replace(' ', "_");
    let valid_chars = pid
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
    let starts_alnum = pid
        .bytes()
        .next()
        .map(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        .unwrap_or(false);
    if pid.is_empty() || pid.len() > 48 || !starts_alnum || !valid_chars || is_win_reserved(&pid) {
        return Err(
            "Palette names may only use letters, numbers, spaces, - and _ (up to 48 characters)."
                .to_string(),
        );
    }
    Ok(pid)
}

pub fn strip_project_prefix(name: &str) -> Option<&str> {
    strip_prefix_ci(name.trim(), PROJECT_PALETTE_PREFIX)
}

pub fn resolve_project_palette_file(fname: &str, ws_dir: Option<&Path>) -> Option<PathBuf> {
    let ws = ws_dir?;
    let pid = safe_palette_id_strict(fname).ok()?;
    let p = ws.join("palettes").join(format!("{}.png", pid));
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn resolve_global_palette_file(name: &str, assets_palettes_dir: &Path) -> Option<PathBuf> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    let mut rel = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => rel.push(seg),
            _ => return None,
        }
    }
    if rel.as_os_str().is_empty() {
        return None;
    }
    let cand1 = assets_palettes_dir.join(&rel);
    if cand1.is_file() {
        return Some(cand1);
    }
    let mut with_ext = rel.as_os_str().to_os_string();
    with_ext.push(".png");
    let cand2 = assets_palettes_dir.join(with_ext);
    if cand2.is_file() {
        return Some(cand2);
    }
    None
}

/// Load preset or project palette as RGB u8 without falling back to K-means.
pub fn try_load_preset_palette(
    palette_name: &str,
    ws_dir: Option<&Path>,
    assets_palettes_dir: &Path,
) -> Option<Vec<[u8; 3]>> {
    if let Some(bi) = builtin_palette(palette_name) {
        return Some(bi);
    }
    let path = if let Some(rest) = strip_project_prefix(palette_name) {
        resolve_project_palette_file(rest, ws_dir)?
    } else {
        resolve_global_palette_file(palette_name, assets_palettes_dir)?
    };
    let pal = read_palette_strip(&path).ok()?;
    if pal.is_empty() {
        None
    } else {
        Some(pal)
    }
}

/// Parse `polysprite_anchors` from already-decoded PNG `tEXt` metadata (pure, zero disk I/O).
pub fn parse_palette_anchors(
    colors: &[[u8; 3]],
    meta: &std::collections::HashMap<String, String>,
) -> Option<Vec<[u8; 3]>> {
    anchors_from_meta_str(colors, meta.get(ANCHORS_META_KEY).map(|s| s.as_str()))
}

/// Parse authored ramps from already-decoded PNG `tEXt` metadata (pure, zero disk I/O).
pub fn parse_preset_authored_ramps(
    preset: &[[u8; 3]],
    meta: &std::collections::HashMap<String, String>,
) -> Option<(Vec<Vec<usize>>, Vec<String>)> {
    let raw = meta.get(RAMPS_META_KEY)?;
    let (ramps, authored) = palette_ramps(preset, Some(raw.as_str()), None);
    if !authored {
        return None;
    }
    let mut idxs = Vec::with_capacity(ramps.len());
    let mut names = Vec::with_capacity(ramps.len());
    for r in ramps {
        let nm = r
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let idx: Vec<usize> = r
            .get("idx")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        if !idx.is_empty() {
            idxs.push(idx);
            names.push(nm);
        }
    }
    if idxs.is_empty() {
        None
    } else {
        Some((idxs, names))
    }
}

/// Load `polysprite_anchors` aligned with `colors` for a `project:` palette.
pub fn load_palette_anchors(
    palette_name: &str,
    colors: &[[u8; 3]],
    ws_dir: Option<&Path>,
) -> Option<Vec<[u8; 3]>> {
    let rest = strip_project_prefix(palette_name)?;
    let path = resolve_project_palette_file(rest, ws_dir)?;
    let meta = read_palette_meta(&path);
    parse_palette_anchors(colors, &meta)
}

pub fn load_preset_authored_ramps(
    palette_name: &str,
    preset: &[[u8; 3]],
    ws_dir: Option<&Path>,
) -> Option<(Vec<Vec<usize>>, Vec<String>)> {
    let rest = strip_project_prefix(palette_name)?;
    let path = resolve_project_palette_file(rest, ws_dir)?;
    let meta = read_palette_meta(&path);
    parse_preset_authored_ramps(preset, &meta)
}

pub fn short_hash_bytes(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(12);
    for &b in &digest[..6] {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

pub fn parse_bayer_order(dither: &str) -> u32 {
    if let Some(rest) = dither.strip_prefix("bayer-") {
        rest.parse::<u32>().unwrap_or(0)
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// GLB base texture reader & atlas patcher (BOX/mode downscale + MASK sync)
// ---------------------------------------------------------------------------
// GLB texture read / downscale / patch helpers (backed by `glb_patch::GlbDoc`)
// ---------------------------------------------------------------------------

/// Exact area-average BOX downscale matching Pillow `Image.Resampling.BOX`.
pub fn box_downscale_rgb(src: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    if sw == dw && sh == dh {
        return src.clone();
    }
    let raw = src.as_raw();
    let mut out = RgbImage::new(dst_w, dst_h);
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;

    for dy in 0..dh {
        let y0 = dy as f64 * sy_scale;
        let y1 = (dy + 1) as f64 * sy_scale;
        let iy0 = (y0.floor() as usize).min(sh - 1);
        let iy1 = (y1.ceil() as usize).clamp(iy0 + 1, sh);
        for dx in 0..dw {
            let x0 = dx as f64 * sx_scale;
            let x1 = (dx + 1) as f64 * sx_scale;
            let ix0 = (x0.floor() as usize).min(sw - 1);
            let ix1 = (x1.ceil() as usize).clamp(ix0 + 1, sw);
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            let mut w_tot = 0.0f64;
            for sy in iy0..iy1 {
                let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row = sy * sw;
                for sx in ix0..ix1 {
                    let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
                    let w = wx * wy;
                    if w <= 0.0 {
                        continue;
                    }
                    let o = (row + sx) * 3;
                    sr += raw[o] as f64 * w;
                    sg += raw[o + 1] as f64 * w;
                    sb += raw[o + 2] as f64 * w;
                    w_tot += w;
                }
            }
            let inv = if w_tot > 0.0 { 1.0 / w_tot } else { 0.0 };
            out.put_pixel(
                dx as u32,
                dy as u32,
                Rgb([
                    (sr * inv).round().clamp(0.0, 255.0) as u8,
                    (sg * inv).round().clamp(0.0, 255.0) as u8,
                    (sb * inv).round().clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    out
}

pub fn downscale_atlas_rgb(src: &RgbImage, tex_size: u32, use_mode: bool) -> Result<RgbImage, String> {
    if tex_size == 0 {
        return Ok(src.clone());
    }
    let tsz = tex_size.clamp(32, 2048);
    let (ow, oh) = src.dimensions();
    if ow == tsz && oh == tsz {
        return Ok(src.clone());
    }
    if use_mode && ow == oh && ow > tsz && ow % tsz == 0 {
        let down = mode_downscale(oh as usize, ow as usize, tsz as usize, src.as_raw())?;
        return RgbImage::from_raw(tsz, tsz, down)
            .ok_or_else(|| "mode_downscale invalid dimensions".to_string());
    }
    Ok(box_downscale_rgb(src, tsz, tsz))
}

fn majority_downscale_alpha(alpha: &[u8], ow: u32, oh: u32, tsz: u32) -> Vec<u8> {
    let (ow_u, oh_u, tsz_u) = (ow as usize, oh as usize, tsz as usize);
    let mut out = vec![255u8; tsz_u * tsz_u];
    if ow_u == oh_u && ow_u >= tsz_u && ow_u % tsz_u == 0 {
        let f = ow_u / tsz_u;
        let half = (f * f + 1) / 2;
        for y in 0..tsz_u {
            for x in 0..tsz_u {
                let mut clear = 0usize;
                for dy in 0..f {
                    let row = (y * f + dy) * ow_u + x * f;
                    for dx in 0..f {
                        if alpha[row + dx] < 128 {
                            clear += 1;
                        }
                    }
                }
                if clear >= half {
                    out[y * tsz_u + x] = 0;
                }
            }
        }
    } else {
        for y in 0..tsz_u {
            let sy = ((y * oh_u) / tsz_u).min(oh_u - 1);
            for x in 0..tsz_u {
                let sx = ((x * ow_u) / tsz_u).min(ow_u - 1);
                out[y * tsz_u + x] = if alpha[sy * ow_u + sx] < 128 { 0 } else { 255 };
            }
        }
    }
    out
}

/// The atlas `patch_glb_atlas` edits, read from `doc`: the base colour texture as RGB, downscaled to
/// `tex_size` (0: as it is; else clamped to 32..2048) by BOX or mode, and its cutout mask (0 or 255 per
/// texel, at the atlas size), None when the texture has no clear texel. None when there's no texture.
pub fn read_glb_atlas(
    doc: &GlbDoc,
    tex_size: u32,
    use_mode_downscale: bool,
) -> Result<Option<(RgbImage, Option<Vec<u8>>)>, String> {
    let Some(orig_png) = doc.base_color_png() else {
        return Ok(None);
    };

    let tex_src = image::load_from_memory(&orig_png)
        .map_err(|e| format!("decode glb texture: {}", e))?;
    let side = if tex_size == 0 { 0 } else { tex_size.clamp(32, 2048) };
    sample_rgb_and_alpha(&tex_src, side, use_mode_downscale).map(Some)
}

/// Resample RGB and binary cutout alpha without blending the RGB with the mask.
pub fn sample_rgb_and_alpha(
    tex_src: &DynamicImage,
    side: u32,
    use_mode_downscale: bool,
) -> Result<(RgbImage, Option<Vec<u8>>), String> {
    let mut alpha_map: Option<Vec<u8>> = if has_transparency(tex_src) {
        let rgba = tex_src.to_rgba8();
        let any_clear = rgba.pixels().any(|p| p[3] < 128);
        if any_clear {
            Some(
                rgba.pixels()
                    .map(|p| if p[3] < 128 { 0 } else { 255 })
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };

    let mut tex_rgb = tex_src.to_rgb8();
    let (ow, oh) = tex_rgb.dimensions();
    if side > 0 && (ow != side || oh != side) {
        tex_rgb = downscale_atlas_rgb(&tex_rgb, side, use_mode_downscale)?;
        if let Some(ref am) = alpha_map {
            alpha_map = Some(majority_downscale_alpha(am, ow, oh, side));
        }
    }
    Ok((tex_rgb, alpha_map))
}

/// Put an edited atlas into `doc` (the other half of `patch_glb_atlas`): RGBA with `alpha_map` when it
/// has a clear texel, else RGB; the material's alpha mode follows, and every sampler becomes nearest
/// (`nearest_sampler`) or linear.
pub fn write_glb_atlas(
    doc: &mut GlbDoc,
    tex_rgb: &RgbImage,
    alpha_map: Option<&[u8]>,
    nearest_sampler: bool,
) -> Result<(), String> {
    let n = (tex_rgb.width() * tex_rgb.height()) as usize;
    if let Some(am) = alpha_map {
        if am.len() != n {
            return Err(format!("alpha mask has {} texels, the atlas {}", am.len(), n));
        }
    }
    let cutout = alpha_map.map(|a| a.iter().any(|&v| v < 128)).unwrap_or(false);
    let mut new_png = Vec::new();
    if cutout {
        let am = alpha_map.unwrap();
        let mut rgba = RgbaImage::new(tex_rgb.width(), tex_rgb.height());
        for (i, (p, o)) in tex_rgb.pixels().zip(rgba.pixels_mut()).enumerate() {
            *o = Rgba([p[0], p[1], p[2], am[i]]);
        }
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut Cursor::new(&mut new_png), image::ImageFormat::Png)
            .map_err(|e| format!("encode png: {}", e))?;
    } else {
        DynamicImage::ImageRgb8(tex_rgb.clone())
            .write_to(&mut Cursor::new(&mut new_png), image::ImageFormat::Png)
            .map_err(|e| format!("encode png: {}", e))?;
    }

    doc.splice_image_png(&new_png);
    doc.sync_alpha_mode(cutout);

    let filt = if nearest_sampler { 9728 } else { 9729 };
    if doc
        .gltf
        .get("samplers")
        .and_then(|s| s.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(true)
    {
        doc.gltf["samplers"] = json!([{"magFilter": filt, "minFilter": filt}]);
    } else if let Some(samps) = doc.gltf.get_mut("samplers").and_then(|s| s.as_array_mut()) {
        for s in samps {
            s["magFilter"] = json!(filt);
            s["minFilter"] = json!(filt);
        }
    }
    if let Some(texs) = doc.gltf.get_mut("textures").and_then(|t| t.as_array_mut()) {
        for t in texs {
            if t.get("sampler").is_none() {
                t["sampler"] = json!(0);
            }
        }
    }
    Ok(())
}

/// `read_glb_atlas` and `write_glb_atlas` under format-neutral names (the studio kernel names no file format).
pub use self::{read_glb_atlas as read_model_atlas, write_glb_atlas as write_model_atlas};

pub fn patch_glb_atlas<F>(
    src_glb: &Path,
    dst_glb: &Path,
    tex_size: u32,
    nearest_sampler: bool,
    use_mode_downscale: bool,
    atlas_fn: F,
) -> Result<(), String>
where
    F: FnOnce(&RgbImage) -> Result<RgbImage, String>,
{
    let data = std::fs::read(src_glb).map_err(|e| format!("read {}: {}", src_glb.display(), e))?;
    let out = patch_glb_atlas_bytes(&data, tex_size, nearest_sampler, use_mode_downscale, atlas_fn)?;
    if let Some(parent) = dst_glb.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
    }
    std::fs::write(dst_glb, out).map_err(|e| format!("write {}: {}", dst_glb.display(), e))
}

/// `patch_glb_atlas` on bytes: the GLB with its atlas read (`read_glb_atlas`), passed through
/// `atlas_fn` and written back (`write_glb_atlas`); a GLB without a texture comes back re-encoded.
pub fn patch_glb_atlas_bytes<F>(
    src_glb: &[u8],
    tex_size: u32,
    nearest_sampler: bool,
    use_mode_downscale: bool,
    atlas_fn: F,
) -> Result<Vec<u8>, String>
where
    F: FnOnce(&RgbImage) -> Result<RgbImage, String>,
{
    let mut doc = GlbDoc::from_bytes(src_glb)?;
    let Some((tex_rgb, alpha_map)) = read_glb_atlas(&doc, tex_size, use_mode_downscale)? else {
        return doc.into_bytes();
    };
    let tex_rgb = atlas_fn(&tex_rgb)?;
    write_glb_atlas(&mut doc, &tex_rgb, alpha_map.as_deref(), nearest_sampler)?;
    doc.into_bytes()
}

pub fn ramps_payload(
    cols: &[[u8; 3]],
    meta_value: Option<&str>,
    anchors: Option<&[[u8; 3]]>,
) -> Value {
    let (ramps, authored) = palette_ramps(cols, meta_value, anchors);
    let clean_ramps: Vec<Value> = ramps
        .into_iter()
        .map(|r| {
            json!({
                "name": r.get("name").cloned().unwrap_or_else(|| json!("")),
                "colors": r.get("colors").cloned().unwrap_or_else(|| json!([])),
                "anchors": r.get("anchors").cloned().unwrap_or_else(|| json!([])),
            })
        })
        .collect();
    json!({
        "ramps": clean_ramps,
        "authored": authored,
        "count": cols.len(),
        "anchored": anchors.is_some(),
    })
}
