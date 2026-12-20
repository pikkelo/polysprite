//! Hidden Texture Areas (`bake_seen.png` sidecar & `GET /mesh/bake-seen`).
//!
//! Tracks which atlas texels no bake view saw (`0 = gutter`, `128 = unseen`, `192 = mirrored`,
//! `255 = seen`), validates UV-island fit (`mask_fits`), falls back to a CPU 6-view orthographic
//! visibility estimate when no bake mask exists, and serves the unseen PNG mask for Fill > Hidden
//! and View > Hidden Areas.

use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use image::{DynamicImage, GrayImage, ImageFormat};

use super::detail_texel::rasterize_uv_faces;
use super::glb_patch::GlbSurface;
use super::npz_io::atomic_write_bytes;

pub const SIDECAR: &str = "bake_seen.png";
pub const GUTTER: u8 = 0;
pub const UNSEEN: u8 = 128;
pub const MIRRORED: u8 = 192;
pub const SEEN: u8 = 255;

const TEXT_KEY: &str = "polysprite-bake-seen";

// --------------------------------------------------------------------------------------
// PNG tEXt chunk injection / reading (zero extra dependencies)
// --------------------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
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

pub fn inject_png_text(png: &[u8], key: &str, val: &str) -> Vec<u8> {
    if png.len() < 24 || &png[0..8] != b"\x89PNG\r\n\x1a\n" {
        return png.to_vec();
    }
    let mut payload = Vec::with_capacity(key.len() + 1 + val.len());
    payload.extend_from_slice(key.as_bytes());
    payload.push(0);
    payload.extend_from_slice(val.as_bytes());

    let mut chunk = Vec::with_capacity(12 + payload.len());
    chunk.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    chunk.extend_from_slice(b"tEXt");
    chunk.extend_from_slice(&payload);
    let c = crc32(&chunk[4..]);
    chunk.extend_from_slice(&c.to_be_bytes());

    // Insert right before IEND chunk (last 12 bytes)
    let split = png.len().saturating_sub(12);
    let mut out = Vec::with_capacity(png.len() + chunk.len());
    out.extend_from_slice(&png[..split]);
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&png[split..]);
    out
}

pub fn read_png_text(png: &[u8], key: &str) -> Option<String> {
    if png.len() < 24 || &png[0..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut pos = 8usize;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start + len;
        if body_end + 4 > png.len() {
            break;
        }
        if ctype == b"tEXt" {
            let body = &png[body_start..body_end];
            if let Some(nul) = body.iter().position(|&b| b == 0) {
                if &body[..nul] == key.as_bytes() {
                    return std::str::from_utf8(&body[nul + 1..]).ok().map(|s| s.to_string());
                }
            }
        }
        pos = body_end + 4;
    }
    None
}

pub fn save_mask(path: &Path, enc: &[u8], w: usize, h: usize, source: &str) -> Result<(), String> {
    let tagged = encode_mask_png(enc, w, h, source)?;
    atomic_write_bytes(path, &tagged)
}

/// The bytes `save_mask` writes: the mask as a grey PNG with its `source` in a text chunk.
pub fn encode_mask_png(enc: &[u8], w: usize, h: usize, source: &str) -> Result<Vec<u8>, String> {
    encode_tagged_mask_png(enc, w, h, TEXT_KEY, source)
}

pub fn encode_tagged_mask_png(enc: &[u8], w: usize, h: usize, key: &str, source: &str) -> Result<Vec<u8>, String> {
    let img = GrayImage::from_raw(w as u32, h as u32, enc.to_vec())
        .ok_or("invalid bake_seen buffer dimensions")?;
    let mut png = Vec::new();
    DynamicImage::ImageLuma8(img)
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|e| format!("encode bake_seen: {}", e))?;
    Ok(inject_png_text(&png, key, source))
}

pub fn load_mask(path: &Path) -> Option<(Vec<u8>, usize, usize, String)> {
    let raw = fs::read(path).ok()?;
    decode_mask_png(&raw)
}

pub struct VisibilityMask {
    pub mask: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub source: String,
    pub estimated: bool,
}

pub fn has_atlas(surface: &GlbSurface) -> bool {
    !surface.faces.is_empty() && surface.uvs.iter().flatten().all(|v| v.is_finite())
}

pub fn resolve_mask(surface: &GlbSurface, saved: Option<&[u8]>, allow_estimate: bool) -> Result<VisibilityMask, String> {
    match saved.and_then(decode_mask_png) {
        Some((mask, width, height, source)) if mask_fits(&mask, width, height, surface, 0.8) => {
            Ok(VisibilityMask { mask, width, height, source, estimated: false })
        }
        Some((_, _, _, source)) if source == "bake" => {
            Err("The hidden-area map is from an older mesh. Re-bake the texture to update it.".into())
        }
        _ if !allow_estimate => Err("No hidden-area map yet. Re-bake the texture once to record it.".into()),
        _ => {
            let size = 1024;
            let mask = estimate_seen(surface, size);
            Ok(VisibilityMask { mask, width: size, height: size, source: "estimate".into(), estimated: true })
        }
    }
}

/// `load_mask` on the file's bytes: the mask (snapped to the four levels), its size and its source.
pub fn decode_mask_png(raw: &[u8]) -> Option<(Vec<u8>, usize, usize, String)> {
    let source = read_png_text(raw, TEXT_KEY).unwrap_or_else(|| "bake".to_string());
    let (enc, w, h) = decode_mask_levels(raw)?;
    Some((enc, w, h, source))
}

pub fn decode_mask_levels(raw: &[u8]) -> Option<(Vec<u8>, usize, usize)> {
    let img = image::load_from_memory(raw).ok()?.to_luma8();
    let (w, h) = img.dimensions();
    let enc = img.into_raw().into_iter().map(|v| match v {
        224.. => SEEN,
        160..=223 => MIRRORED,
        64..=159 => UNSEEN,
        _ => GUTTER,
    }).collect();
    Some((enc, w as usize, h as usize))
}

// --------------------------------------------------------------------------------------
// UV island fit check & resampling
// --------------------------------------------------------------------------------------

fn box_downsample_f32(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;
    for y in 0..dh {
        let y0 = (y as f64 * sy_scale).floor() as usize;
        let y1 = (((y + 1) as f64 * sy_scale).ceil() as usize).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x as f64 * sx_scale).floor() as usize;
            let x1 = (((x + 1) as f64 * sx_scale).ceil() as usize).max(x0 + 1).min(sw);
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    sum += src[row + sx];
                    cnt += 1;
                }
            }
            out[y * dw + x] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }
    out
}

/// Check if saved mask's UV island area still matches the mesh (`hiddenfill.mask_fits`).
pub fn mask_fits(enc: &[u8], ew: usize, eh: usize, surf: &GlbSurface, tol: f64) -> bool {
    let s = 512usize;
    let isl_src: Vec<f32> = enc.iter().map(|&v| if v != GUTTER { 1.0 } else { 0.0 }).collect();
    let isl = box_downsample_f32(&isl_src, ew, eh, s, s);
    let fid = rasterize_uv_faces(&surf.uvs, &surf.faces, s, s);
    let mut inter = 0usize;
    let mut uni = 0usize;
    for i in 0..(s * s) {
        let a = isl[i] > 0.5;
        let b = fid[i] >= 0;
        if a && b {
            inter += 1;
        }
        if a || b {
            uni += 1;
        }
    }
    uni > 0 && (inter as f64 / uni as f64) >= tol
}

/// Keep hidden atlas texels when downsizing if they occupy most of the island in the box.
pub fn resample_unseen(enc: &[u8], ew: usize, eh: usize, w: usize, h: usize, mirrored: bool) -> Vec<bool> {
    let hidden = |v| v == UNSEEN || (mirrored && v == MIRRORED);
    if (ew, eh) == (w, h) {
        return enc.iter().copied().map(hidden).collect();
    }
    if w < ew {
        let binary: Vec<_> = enc.iter().map(|&v| f32::from(u8::from(hidden(v)))).collect();
        let island: Vec<_> = enc.iter().map(|&v| f32::from(u8::from(v != GUTTER))).collect();
        return box_downsample_f32(&binary, ew, eh, w, h)
            .into_iter().zip(box_downsample_f32(&island, ew, eh, w, h))
            .map(|(hidden, island)| hidden > island * 0.5).collect();
    }
    (0..h).flat_map(|y| (0..w).map(move |x| hidden(enc[(y * eh / h) * ew + x * ew / w]))).collect()
}

// --------------------------------------------------------------------------------------
// CPU 6-view visibility estimate (`hiddenfill.estimate_seen`)
// --------------------------------------------------------------------------------------

fn smooth_normals_welded(pos: &[[f32; 3]], faces: &[[usize; 3]]) -> Vec<[f64; 3]> {
    let nv = pos.len();
    let mut wmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nv);
    let mut inv = Vec::with_capacity(nv);
    let mut acc: Vec<[f64; 3]> = Vec::new();
    for p in pos {
        let key = (
            (p[0] as f64 * 1e5).round() as i64,
            (p[1] as f64 * 1e5).round() as i64,
            (p[2] as f64 * 1e5).round() as i64,
        );
        let wid = *wmap.entry(key).or_insert_with(|| {
            let id = acc.len();
            acc.push([0.0, 0.0, 0.0]);
            id
        });
        inv.push(wid);
    }
    for &[a, b, c] in faces {
        if a >= nv || b >= nv || c >= nv {
            continue;
        }
        let e1 = [
            pos[b][0] as f64 - pos[a][0] as f64,
            pos[b][1] as f64 - pos[a][1] as f64,
            pos[b][2] as f64 - pos[a][2] as f64,
        ];
        let e2 = [
            pos[c][0] as f64 - pos[a][0] as f64,
            pos[c][1] as f64 - pos[a][1] as f64,
            pos[c][2] as f64 - pos[a][2] as f64,
        ];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-20);
        let u = [cr[0] / l, cr[1] / l, cr[2] / l];
        for &w in &[inv[a], inv[b], inv[c]] {
            acc[w][0] += u[0];
            acc[w][1] += u[1];
            acc[w][2] += u[2];
        }
    }
    for n in &mut acc {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
        n[0] /= l; n[1] /= l; n[2] /= l;
    }
    inv.into_iter().map(|w| acc[w]).collect()
}

fn morph_box_bool(src: &[bool], w: usize, h: usize, radius: usize, dilate: bool) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    let r = radius as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut v = !dilate;
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            for sx in x0..=x1 {
                if dilate {
                    if src[row + sx] { v = true; break; }
                } else if !src[row + sx] {
                    v = false; break;
                }
            }
            if !dilate && (x < radius || x + radius >= w) {
                v = false;
            }
            tmp[row + x] = v;
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = (y as isize - r).max(0) as usize;
        let y1 = (y as isize + r).min(h as isize - 1) as usize;
        for x in 0..w {
            let mut v = !dilate;
            if !dilate && (y < radius || y + radius >= h) {
                out[y * w + x] = false;
                continue;
            }
            for sy in y0..=y1 {
                if dilate {
                    if tmp[sy * w + x] { v = true; break; }
                } else if !tmp[sy * w + x] {
                    v = false; break;
                }
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// Rebuild an encoded seen/unseen mask (`size x size`) on the CPU from 6 orthographic views
/// (`hiddenfill.estimate_seen`).
pub fn estimate_seen(surf: &GlbSurface, size: usize) -> Vec<u8> {
    let w = size;
    let h = size;
    let n = w * h;
    let mut enc = vec![GUTTER; n];
    if surf.faces.is_empty() || surf.positions.is_empty() {
        return enc;
    }

    // Rasterize UV -> face id + barycentrics
    let mut fid = vec![-1i32; n];
    let mut bary = vec![[0.0f32; 3]; n];
    let wf = w as f64;
    let hf = h as f64;
    for (fi, &[i0, i1, i2]) in surf.faces.iter().enumerate() {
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
                    fid[idx] = fi as i32;
                    bary[idx] = [w0 as f32, w1 as f32, w2 as f32];
                }
            }
        }
    }

    let vn = smooth_normals_welded(&surf.positions, &surf.faces);
    let mut island_idx = Vec::new();
    let mut tpos: Vec<[f64; 3]> = Vec::new();
    let mut tnrm: Vec<[f64; 3]> = Vec::new();
    for i in 0..n {
        if fid[i] >= 0 {
            enc[i] = UNSEEN;
            island_idx.push(i);
            let f = surf.faces[fid[i] as usize];
            let b = bary[i];
            let (b0, b1, b2) = (b[0] as f64, b[1] as f64, b[2] as f64);
            let p0 = surf.positions[f[0]];
            let p1 = surf.positions[f[1]];
            let p2 = surf.positions[f[2]];
            tpos.push([
                b0 * p0[0] as f64 + b1 * p1[0] as f64 + b2 * p2[0] as f64,
                b0 * p0[1] as f64 + b1 * p1[1] as f64 + b2 * p2[1] as f64,
                b0 * p0[2] as f64 + b1 * p1[2] as f64 + b2 * p2[2] as f64,
            ]);
            let mut nx = b0 * vn[f[0]][0] + b1 * vn[f[1]][0] + b2 * vn[f[2]][0];
            let mut ny = b0 * vn[f[0]][1] + b1 * vn[f[1]][1] + b2 * vn[f[2]][1];
            let mut nz = b0 * vn[f[0]][2] + b1 * vn[f[1]][2] + b2 * vn[f[2]][2];
            let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-20);
            nx /= nl; ny /= nl; nz /= nl;
            tnrm.push([nx, ny, nz]);
        }
    }
    if island_idx.is_empty() {
        return enc;
    }

    let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &surf.positions {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a] as f64);
            mx[a] = mx[a].max(p[a] as f64);
        }
    }
    let centre = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
    let mut radius = 1e-4f64;
    for p in &surf.positions {
        let d = ((p[0] as f64 - centre[0]).powi(2)
            + (p[1] as f64 - centre[1]).powi(2)
            + (p[2] as f64 - centre[2]).powi(2))
        .sqrt();
        if d > radius {
            radius = d;
        }
    }

    let rv = 1024usize; // same 2/512 unreliable band ratio (band=4) at 4x CPU speed
    let ortho = 1.2f64;
    let norm_fac = 1.15f64;
    let px_world = (ortho / rv as f64) * (2.0 * radius / norm_fac);
    let cos_cut = 75.0f64.to_radians().cos();
    let band = 4usize;

    let dirs: [[f64; 3]; 6] = [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };

    let mut seen = vec![false; island_idx.len()];
    let mut zb = vec![f64::INFINITY; rv * rv];
    let mut pos2 = vec![[0.0f64; 2]; surf.positions.len()];
    let mut vdepth = vec![0.0f64; surf.positions.len()];
    let half_rv = rv as f64 * 0.5;

    for d in dirs {
        let up = if d[1].abs() < 0.5 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let ax_r = cross(up, d);
        let ax_l = (ax_r[0] * ax_r[0] + ax_r[1] * ax_r[1] + ax_r[2] * ax_r[2]).sqrt().max(1e-12);
        let ax = [ax_r[0] / ax_l, ax_r[1] / ax_l, ax_r[2] / ax_l];
        let ay = cross(d, ax);

        for (vi, p) in surf.positions.iter().enumerate() {
            let rx = p[0] as f64 - centre[0];
            let ry = p[1] as f64 - centre[1];
            let rz = p[2] as f64 - centre[2];
            pos2[vi] = [
                (rx * ax[0] + ry * ax[1] + rz * ax[2]) / px_world + half_rv,
                half_rv - (rx * ay[0] + ry * ay[1] + rz * ay[2]) / px_world,
            ];
            vdepth[vi] = -(rx * d[0] + ry * d[1] + rz * d[2]);
        }

        zb.fill(f64::INFINITY);
        for &[i0, i1, i2] in &surf.faces {
            let (x0, y0) = (pos2[i0][0], pos2[i0][1]);
            let (x1, y1) = (pos2[i1][0], pos2[i1][1]);
            let (x2, y2) = (pos2[i2][0], pos2[i2][1]);
            let den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
            if den.abs() < 1e-12 {
                continue;
            }
            let xmin = ((x0.min(x1).min(x2) - 0.5).ceil() as isize).max(0) as usize;
            let xmax = ((x0.max(x1).max(x2) - 0.5).floor() as isize).min(rv as isize - 1);
            let ymin = ((y0.min(y1).min(y2) - 0.5).ceil() as isize).max(0) as usize;
            let ymax = ((y0.max(y1).max(y2) - 0.5).floor() as isize).min(rv as isize - 1);
            if xmax < xmin as isize || ymax < ymin as isize {
                continue;
            }
            let inv_den = 1.0 / den;
            let (z0, z1, z2) = (vdepth[i0], vdepth[i1], vdepth[i2]);
            for gy in ymin..=(ymax as usize) {
                let fy = gy as f64 + 0.5;
                let row = gy * rv;
                for gx in xmin..=(xmax as usize) {
                    let fx = gx as f64 + 0.5;
                    let w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * inv_den;
                    let w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * inv_den;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                        let z = w0 * z0 + w1 * z1 + w2 * z2;
                        let cell = &mut zb[row + gx];
                        if z < *cell {
                            *cell = z;
                        }
                    }
                }
            }
        }

        let mut zmin = f64::INFINITY;
        let mut zmax = f64::NEG_INFINITY;
        let mut vis = vec![false; rv * rv];
        let mut any_vis = false;
        for i in 0..(rv * rv) {
            if zb[i].is_finite() {
                vis[i] = true;
                any_vis = true;
                if zb[i] < zmin { zmin = zb[i]; }
                if zb[i] > zmax { zmax = zb[i]; }
            }
        }
        if !any_vis {
            continue;
        }
        let zspan = (zmax - zmin).max(1e-12);
        let mut edges = vec![false; rv * rv];
        let edge_thr = 30.0 / 255.0;
        for y in 1..(rv - 1) {
            let row = y * rv;
            for x in 1..(rv - 1) {
                let i = row + x;
                if !vis[i] {
                    continue;
                }
                let d_at = |k: usize| -> f64 {
                    if vis[k] { (zmax - zb[k]) / zspan } else { 0.0 }
                };
                let gx = (d_at(i + 1) - d_at(i - 1)).abs();
                let gy = (d_at(i + rv) - d_at(i - rv)).abs();
                if gx.max(gy) > edge_thr {
                    edges[i] = true;
                }
            }
        }
        let bad = morph_box_bool(&edges, rv, rv, band, true);
        let eroded = morph_box_bool(&vis, rv, rv, band, false);

        for (ti, (tp, tn)) in tpos.iter().zip(tnrm.iter()).enumerate() {
            if seen[ti] {
                continue;
            }
            let cosv = tn[0] * d[0] + tn[1] * d[1] + tn[2] * d[2];
            if cosv < cos_cut {
                continue;
            }
            let rx = tp[0] - centre[0];
            let ry = tp[1] - centre[1];
            let rz = tp[2] - centre[2];
            let ix = ((rx * ax[0] + ry * ax[1] + rz * ax[2]) / px_world + half_rv).floor() as isize;
            let iy = (half_rv - (rx * ay[0] + ry * ay[1] + rz * ay[2]) / px_world).floor() as isize;
            if ix < 0 || ix >= rv as isize || iy < 0 || iy >= rv as isize {
                continue;
            }
            let pidx = iy as usize * rv + ix as usize;
            if !eroded[pidx] || bad[pidx] {
                continue;
            }
            let tdepth = -(rx * d[0] + ry * d[1] + rz * d[2]);
            let tan = (1.0 - cosv * cosv).max(0.0).sqrt() / cosv.max(0.2);
            let tol = px_world * (1.5 + 1.5 * tan);
            if tdepth <= zb[pidx] + tol {
                seen[ti] = true;
            }
        }
    }

    for (ti, &idx) in island_idx.iter().enumerate() {
        if seen[ti] {
            enc[idx] = SEEN;
        }
    }
    enc
}
