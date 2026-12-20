//! CPU expression image kernels: sparse atlas deltas, face projection and patch processing.
//!
//! Plugins own expression presets, prompts, variants, takes and their project files.

use std::collections::HashSet;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use image::imageops::FilterType;
use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use zip::write::SimpleFileOptions;
use zip::{ZipArchive, ZipWriter};

use crate::bake::{render_view_fused, splat2d};
use super::bake3d::{compute_layout_frame, LayoutFrame, SavedCameras, DEFAULT_6_VIEWS};
use super::glb_io::MeshData;
use super::pixel::{mode_downscale, remap_palette};

const MOVE_THRESHOLD: f32 = 2.0;
const GEN_MIN: usize = 512;
const GEN_MAX: usize = 1024;
const MESH_RENDER_SCALE_FACTOR: f32 = 1.15;
const MESH_RENDER_CAMERA_DIST: f32 = 1.45;
const MESH_RENDER_ORTHO_SCALE: f32 = 1.2;

// Sparse expression delta codec: bytes in, bytes out.

fn write_npy_bytes(descr: &str, shape: &[usize], raw: &[u8]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape_str
    );
    // Pad so 10 + header_len is a multiple of 64 bytes (v1.0 NPY convention).
    let total = 10 + header.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let hlen = header.len() as u16;
    let mut out = Vec::with_capacity(10 + header.len() + raw.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(raw);
    out
}

fn parse_npy_bytes(data: &[u8]) -> Result<(String, &[u8]), String> {
    if data.len() < 10 || &data[0..6] != b"\x93NUMPY" {
        return Err("Invalid .npy magic".into());
    }
    let major = data[6];
    let (hlen, off) = if major == 1 {
        let l = u16::from_le_bytes([data[8], data[9]]) as usize;
        (l, 10)
    } else if major >= 2 && data.len() >= 12 {
        let l = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        (l, 12)
    } else {
        return Err(format!("Unsupported .npy version {}", major));
    };
    if off + hlen > data.len() {
        return Err("Truncated .npy header".into());
    }
    let hdr = std::str::from_utf8(&data[off..off + hlen])
        .map_err(|_| "Non-UTF8 .npy header")?;
    // Extract 'descr': '...'
    let descr = hdr
        .split("descr")
        .nth(1)
        .and_then(|s| s.split('\'').nth(2).or_else(|| s.split('"').nth(2)))
        .unwrap_or("")
        .to_string();
    Ok((descr, &data[off + hlen..]))
}

pub struct SparseDelta {
    pub size: usize,
    pub idx: Vec<usize>,
    pub val: Vec<[i16; 3]>,
}

/// Save sparse int16 RGB delta in NumPy `.npz` format (`size`, `idx`, `val`).
pub fn delta_npz_bytes(
    size: usize,
    delta_f32: &[f32], // size * size * 3
    region: &[bool],   // size * size
) -> Result<(Vec<u8>, usize), String> {
    let hw = size * size;
    if delta_f32.len() < hw * 3 || region.len() < hw {
        return Err("save_delta_npz: buffer length mismatch".into());
    }
    let mut idx_bytes = Vec::new();
    let mut val_bytes = Vec::new();
    let mut count = 0usize;
    for p in 0..hw {
        if !region[p] {
            continue;
        }
        let r = delta_f32[p * 3].round().clamp(-32767.0, 32767.0) as i16;
        let g = delta_f32[p * 3 + 1].round().clamp(-32767.0, 32767.0) as i16;
        let b = delta_f32[p * 3 + 2].round().clamp(-32767.0, 32767.0) as i16;
        if r == 0 && g == 0 && b == 0 {
            continue;
        }
        idx_bytes.extend_from_slice(&(p as i32).to_le_bytes());
        val_bytes.extend_from_slice(&r.to_le_bytes());
        val_bytes.extend_from_slice(&g.to_le_bytes());
        val_bytes.extend_from_slice(&b.to_le_bytes());
        count += 1;
    }

    let size_npy = write_npy_bytes("<i4", &[], &(size as i32).to_le_bytes());
    let idx_npy = write_npy_bytes("<i4", &[count], &idx_bytes);
    let val_npy = write_npy_bytes("<i2", &[count, 3], &val_bytes);

    let mut cur = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut cur);
        let opts =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        zw.start_file("size.npy", opts).map_err(|e| e.to_string())?;
        zw.write_all(&size_npy).map_err(|e| e.to_string())?;
        zw.start_file("idx.npy", opts).map_err(|e| e.to_string())?;
        zw.write_all(&idx_npy).map_err(|e| e.to_string())?;
        zw.start_file("val.npy", opts).map_err(|e| e.to_string())?;
        zw.write_all(&val_npy).map_err(|e| e.to_string())?;
        zw.finish().map_err(|e| e.to_string())?;
    }
    Ok((cur.into_inner(), count))
}

pub fn parse_delta_npz(raw: Vec<u8>) -> Result<SparseDelta, String> {
    let mut za = ZipArchive::new(Cursor::new(raw)).map_err(|e| format!("npz zip: {}", e))?;

    let read_entry = |za: &mut ZipArchive<Cursor<Vec<u8>>>, name: &str| -> Result<Vec<u8>, String> {
        let mut f = za
            .by_name(name)
            .map_err(|e| format!("npz missing {}: {}", name, e))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    };

    let size_raw = read_entry(&mut za, "size.npy")?;
    let (s_descr, s_body) = parse_npy_bytes(&size_raw)?;
    let size = if s_descr.contains("i8") && s_body.len() >= 8 {
        i64::from_le_bytes(s_body[0..8].try_into().unwrap()) as usize
    } else if s_body.len() >= 4 {
        i32::from_le_bytes(s_body[0..4].try_into().unwrap()) as usize
    } else {
        return Err("Invalid size.npy".into());
    };

    let idx_raw = read_entry(&mut za, "idx.npy")?;
    let (i_descr, i_body) = parse_npy_bytes(&idx_raw)?;
    let idx: Vec<usize> = if i_descr.contains("i8") {
        i_body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()).max(0) as usize)
            .collect()
    } else {
        i_body
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()).max(0) as usize)
            .collect()
    };

    let val_raw = read_entry(&mut za, "val.npy")?;
    let (v_descr, v_body) = parse_npy_bytes(&val_raw)?;
    let val: Vec<[i16; 3]> = if v_descr.contains("i4") {
        v_body
            .chunks_exact(12)
            .map(|c| {
                [
                    i32::from_le_bytes(c[0..4].try_into().unwrap()) as i16,
                    i32::from_le_bytes(c[4..8].try_into().unwrap()) as i16,
                    i32::from_le_bytes(c[8..12].try_into().unwrap()) as i16,
                ]
            })
            .collect()
    } else {
        v_body
            .chunks_exact(6)
            .map(|c| {
                [
                    i16::from_le_bytes([c[0], c[1]]),
                    i16::from_le_bytes([c[2], c[3]]),
                    i16::from_le_bytes([c[4], c[5]]),
                ]
            })
            .collect()
    };

    Ok(SparseDelta { size, idx, val })
}

pub fn apply_delta(raw: &RgbImage, delta: &SparseDelta) -> Result<RgbImage, String> {
    let (w, h) = (raw.width() as usize, raw.height() as usize);
    if w != delta.size || h != delta.size {
        return Err(format!(
            "raw atlas is {}x{}, the variant was made on {}x{}",
            w, h, delta.size, delta.size
        ));
    }
    let mut out = raw.as_raw().to_vec();
    let hw = w * h;
    for (&p, &v) in delta.idx.iter().zip(delta.val.iter()) {
        if p >= hw {
            continue;
        }
        let o = p * 3;
        out[o] = (out[o] as i16 + v[0]).clamp(0, 255) as u8;
        out[o + 1] = (out[o + 1] as i16 + v[1]).clamp(0, 255) as u8;
        out[o + 2] = (out[o + 2] as i16 + v[2]).clamp(0, 255) as u8;
    }
    RgbImage::from_raw(w as u32, h as u32, out).ok_or_else(|| "apply_delta size error".into())
}

// ======================================================================================
// Stamps & UV-space texel rasterizer
// ======================================================================================

fn downscale_rgb(img: &RgbImage, size: usize, mode: &str) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if size == 0 || (w == size && h == size) {
        return img.clone();
    }
    if mode == "mode" && w == h && w > size && w % size == 0 {
        if let Ok(down) = mode_downscale(h, w, size, img.as_raw()) {
            if let Some(im) = RgbImage::from_raw(size as u32, size as u32, down) {
                return im;
            }
        }
    }
    // Box downscale (exact block average when integer ratio, else Triangle)
    if w % size == 0 && h % size == 0 {
        let bx = w / size;
        let by = h / size;
        let area = (bx * by) as u32;
        let raw = img.as_raw();
        let mut out = RgbImage::new(size as u32, size as u32);
        for y in 0..size {
            for x in 0..size {
                let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                for dy in 0..by {
                    let row = (y * by + dy) * w;
                    for dx in 0..bx {
                        let o = (row + x * bx + dx) * 3;
                        sr += raw[o] as u32;
                        sg += raw[o + 1] as u32;
                        sb += raw[o + 2] as u32;
                    }
                }
                out.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb([
                        ((sr + area / 2) / area) as u8,
                        ((sg + area / 2) / area) as u8,
                        ((sb + area / 2) / area) as u8,
                    ]),
                );
            }
        }
        return out;
    }
    DynamicImage::ImageRgb8(img.clone())
        .resize_exact(size as u32, size as u32, FilterType::Triangle)
        .to_rgb8()
}

fn parse_bayer(dither: &str) -> u32 {
    dither
        .strip_prefix("bayer-")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
}

pub fn unique_colors_capped(img: &RgbImage, cap: usize) -> Option<Vec<[u8; 3]>> {
    let mut set = HashSet::new();
    let mut out = Vec::new();
    for p in img.pixels() {
        let key = ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32;
        if set.insert(key) {
            out.push([p[0], p[1], p[2]]);
            if out.len() > cap {
                return None;
            }
        }
    }
    Some(out)
}

fn snap_rgb(img: &RgbImage, pal: &[[u8; 3]], dither: &str, dither_amount: f32) -> RgbImage {
    if pal.is_empty() {
        return img.clone();
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    let pal_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
    if let Ok(mapped) = remap_palette(
        h,
        w,
        img.as_raw(),
        &pal_flat,
        &pal_flat,
        true,
        parse_bayer(dither),
        dither_amount,
        1,
    ) {
        if let Some(im) = RgbImage::from_raw(w as u32, h as u32, mapped) {
            return im;
        }
    }
    img.clone()
}

pub fn build_patch(
    base_raw: &RgbImage,
    var_raw: &RgbImage,
    base_final: &RgbImage,
    ds_mode: &str,
    palette: Option<&[[u8; 3]]>,
    dither: &str,
    dither_amount: f32,
    guard_colors: Option<&[[u8; 3]]>,
) -> RgbaImage {
    let n = base_final.width() as usize;
    let pre_b = downscale_rgb(base_raw, n, ds_mode);
    let pre_v = downscale_rgb(var_raw, n, ds_mode);
    let pb_raw = pre_b.as_raw();
    let pv_raw = pre_v.as_raw();
    let hw = n * n;

    let mut moved = vec![false; hw];
    let mut any_moved = false;
    for p in 0..hw {
        let o = p * 3;
        let dr = (pv_raw[o] as i16 - pb_raw[o] as i16).abs();
        let dg = (pv_raw[o + 1] as i16 - pb_raw[o + 1] as i16).abs();
        let db = (pv_raw[o + 2] as i16 - pb_raw[o + 2] as i16).abs();
        if (dr.max(dg).max(db) as f32) > MOVE_THRESHOLD {
            moved[p] = true;
            any_moved = true;
        }
    }

    let mut out = RgbaImage::from_pixel(n as u32, n as u32, Rgba([0, 0, 0, 0]));
    if !any_moved {
        return out;
    }

    let post = match palette {
        Some(pal) if !pal.is_empty() => snap_rgb(&pre_v, pal, dither, dither_amount),
        _ => pre_v,
    };

    // Guard snap on moved texels only
    let guard_flat: Option<Vec<u8>> = guard_colors
        .filter(|g| !g.is_empty())
        .map(|g| g.iter().flat_map(|c| c.iter().copied()).collect());

    let mut moved_indices = Vec::new();
    let mut moved_rgb = Vec::new();
    let post_raw = post.as_raw();
    for p in 0..hw {
        if moved[p] {
            moved_indices.push(p);
            moved_rgb.extend_from_slice(&post_raw[p * 3..p * 3 + 3]);
        }
    }

    let final_rgb = if let Some(gf) = guard_flat {
        remap_palette(1, moved_indices.len(), &moved_rgb, &gf, &gf, true, 0, 0.0, 1)
            .unwrap_or(moved_rgb)
    } else {
        moved_rgb
    };

    for (k, &p) in moved_indices.iter().enumerate() {
        let x = (p % n) as u32;
        let y = (p / n) as u32;
        out.put_pixel(
            x,
            y,
            Rgba([final_rgb[k * 3], final_rgb[k * 3 + 1], final_rgb[k * 3 + 2], 255]),
        );
    }
    out
}

/// RGB change mask with the edited colors at the changed pixels.
pub fn changed_pixels(base: &RgbImage, edited: &RgbImage, size: usize, mode: &str, threshold: f32) -> RgbaImage {
    let base = downscale_rgb(base, size, mode);
    let edited = downscale_rgb(edited, size, mode);
    let mut patch = RgbaImage::new(size as u32, size as u32);
    for ((out, old), new) in patch.pixels_mut().zip(base.pixels()).zip(edited.pixels()) {
        let difference = (0..3).map(|i| new[i].abs_diff(old[i])).max().unwrap_or(0);
        if f32::from(difference) > threshold {
            *out = Rgba([new[0], new[1], new[2], 255]);
        }
    }
    patch
}

pub fn offset_rgb_rows(
    image: &mut RgbImage, indices: impl IntoIterator<Item = i32>, offsets: impl IntoIterator<Item = [i16; 3]>,
) {
    let data = image.as_mut();
    for (index, offset) in indices.into_iter().zip(offsets) {
        let start = 3 * index.max(0) as usize;
        if let Some(row) = data.get_mut(start..start + 3) {
            for (value, delta) in row.iter_mut().zip(offset) {
                *value = i16::from(*value).wrapping_add(delta).clamp(0, 255) as u8;
            }
        }
    }
}

/// Pure bytes-in variant of [`with_touch_ups`]: overlays 3D touch-ups from `paint_layer_npz`
/// projected onto `final_glb` onto `atlas` with zero disk I/O.
pub fn with_touch_ups_bytes(
    paint_layer_npz: Option<&[u8]>,
    final_glb: Option<&[u8]>,
    atlas: DynamicImage,
) -> DynamicImage {
    let layer = paint_layer_npz.and_then(super::paint_layer::layer_from_npz_bytes);
    let Some(layer) = layer.filter(|l| super::paint_layer::paint_count(Some(l)) > 0) else {
        return atlas;
    };
    let surf = final_glb.and_then(|b| super::glb_patch::read_surface(b).ok());
    match surf {
        Some(surf) => super::paint_layer::apply_layer(&atlas, &surf, &layer).0,
        None => atlas,
    }
}

/// The atlas with the outfit's 3D touch-ups (paint, cutouts) on top: what final.glb shows.
pub fn with_touch_ups(odir: &Path, final_glb: Option<&Path>, atlas: DynamicImage) -> DynamicImage {
    let layer_bytes = fs::read(super::paint_layer::paint_layer_path(odir)).ok();
    let glb_bytes = final_glb.and_then(|p| fs::read(p).ok());
    with_touch_ups_bytes(layer_bytes.as_deref(), glb_bytes.as_deref(), atlas)
}

#[inline]
fn swizzle_pos(p: [f32; 3]) -> [f32; 3] {
    [-p[0], p[2], -p[1]]
}

#[inline]
fn cross3f(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3f(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3f(v: [f32; 3]) -> [f32; 3] {
    let l = dot3f(v, v).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

pub fn normalized_swizzled_verts(positions: &[[f32; 3]], frame: LayoutFrame) -> Vec<[f32; 3]> {
    let k = MESH_RENDER_SCALE_FACTOR / frame.scale.max(1e-8);
    positions
        .iter()
        .map(|&p| {
            let s = swizzle_pos(p);
            [
                (s[0] - frame.center[0]) * k,
                (s[1] - frame.center[1]) * k,
                (s[2] - frame.center[2]) * k,
            ]
        })
        .collect()
}

fn mesh_render_camera(elev_deg: f32, azim_deg: f32, dist: f32) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let adj_elev = if (elev_deg - 90.0).abs() < 1e-3 {
        89.9
    } else if (elev_deg + 90.0).abs() < 1e-3 {
        -89.9
    } else {
        elev_deg
    };
    let el = (-adj_elev).to_radians();
    let az = (azim_deg + 90.0).to_radians();
    let cam_pos = [
        dist * el.cos() * az.cos(),
        dist * el.cos() * az.sin(),
        dist * el.sin(),
    ];
    let lookat = norm3f([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
    let world_up = [0.0f32, 0.0, 1.0];
    let right = norm3f(cross3f(lookat, world_up));
    let up = norm3f(cross3f(right, lookat));
    let neg_lookat = [-lookat[0], -lookat[1], -lookat[2]];
    (right, up, neg_lookat, cam_pos)
}

fn compute_mean_vertex_normals(verts: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f64; 3]; verts.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            continue;
        }
        let a = verts[i0];
        let b = verts[i1];
        let c = verts[i2];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = cross3f(e1, e2);
        let l = dot3f(cr, cr).sqrt().max(1e-12);
        let fnrm = [cr[0] as f64 / l as f64, cr[1] as f64 / l as f64, cr[2] as f64 / l as f64];
        for &idx in &[i0, i1, i2] {
            acc[idx][0] += fnrm[0];
            acc[idx][1] += fnrm[1];
            acc[idx][2] += fnrm[2];
        }
    }
    acc.into_iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 1e-12 {
                [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

fn project_mesh_render_view(
    vtx_pos: &[[f32; 3]],
    elev_deg: f32,
    azim_deg: f32,
) -> (Vec<f32>, Vec<[f32; 3]>, Vec<f32>) {
    let (right, up, neg_lookat, cam_pos) =
        mesh_render_camera(elev_deg, azim_deg, MESH_RENDER_CAMERA_DIST);
    let ortho_xy = 2.0 / MESH_RENDER_ORTHO_SCALE;
    let near = 0.1f32;
    let far = 100.0f32;
    let pz_scale = -2.0 / (far - near);
    let pz_off = -(far + near) / (far - near);

    let nv = vtx_pos.len();
    let mut pos_clip = Vec::with_capacity(nv * 4);
    let mut pos_cam3 = Vec::with_capacity(nv);
    let mut depth = Vec::with_capacity(nv);
    for &v in vtx_pos {
        let d = [v[0] - cam_pos[0], v[1] - cam_pos[1], v[2] - cam_pos[2]];
        let cx = dot3f(d, right);
        let cy = dot3f(d, up);
        let cz = dot3f(d, neg_lookat);
        pos_cam3.push([cx, cy, cz]);
        depth.push(cz);
        pos_clip.push(cx * ortho_xy);
        pos_clip.push(cy * ortho_xy);
        pos_clip.push(cz * pz_scale + pz_off);
        pos_clip.push(1.0);
    }
    (pos_clip, pos_cam3, depth)
}

pub fn render_uv_vis(
    vtx_pos: &[[f32; 3]],
    mesh: &MeshData,
    res: usize,
    elev: f32,
    azim: f32,
) -> Result<(Vec<f32>, Vec<u8>, Vec<f32>), String> {
    let nv = vtx_pos.len();
    let nf = mesh.indices.len() / 3;
    let pos_idx: Vec<i32> = mesh.indices.iter().map(|&i| i as i32).collect();
    let flat_uv: Vec<f32> = mesh.uvs.iter().flat_map(|u| u.iter().copied()).collect();
    let (pos_clip, pos_cam3, depth) = project_mesh_render_view(vtx_pos, elev, azim);
    let cam_nrm = compute_mean_vertex_normals(&pos_cam3, &mesh.indices);
    let flat_cam_nrm: Vec<f32> = cam_nrm.iter().flat_map(|n| n.iter().copied()).collect();
    let blob = render_view_fused(
        0,
        res,
        res,
        nv,
        nf,
        nv,
        &pos_clip,
        &pos_idx,
        &pos_idx,
        &flat_cam_nrm,
        &flat_uv,
        &depth,
    )?;
    let n_pix = res * res;
    let vis = blob[..n_pix].to_vec();
    let cos_z: Vec<f32> = blob[n_pix..n_pix + n_pix * 4]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let uv_off = n_pix + n_pix * 8;
    let uv: Vec<f32> = blob[uv_off..uv_off + n_pix * 8]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Ok((uv, vis, cos_z))
}

pub fn atlas_to_view(
    mask: &[f32],
    mw: usize,
    mh: usize,
    uv: &[f32],
    vis: &[u8],
    res: usize,
) -> Vec<f32> {
    let n = res * res;
    let mut out = vec![0.0f32; n];
    for p in 0..n {
        if vis[p] == 0 {
            continue;
        }
        let u = uv[p * 2];
        let v = uv[p * 2 + 1];
        if !u.is_finite() || !v.is_finite() {
            continue;
        }
        let col = ((u * mw as f32).floor() as isize).clamp(0, mw as isize - 1) as usize;
        let row = ((v * mh as f32).floor() as isize).clamp(0, mh as isize - 1) as usize;
        out[p] = mask[row * mw + col];
    }
    out
}

pub fn dilate_bool(src: &[bool], w: usize, h: usize, radius: isize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = (y as isize - radius).max(0) as usize;
        let y1 = (y as isize + radius).min(h as isize - 1) as usize;
        for x in 0..w {
            let x0 = (x as isize - radius).max(0) as usize;
            let x1 = (x as isize + radius).min(w as isize - 1) as usize;
            let mut hit = false;
            'outer: for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    if src[row + nx] {
                        hit = true;
                        break 'outer;
                    }
                }
            }
            out[y * w + x] = hit;
        }
    }
    out
}

fn erode_bool(src: &[bool], w: usize, h: usize, radius: isize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = (y as isize - radius).max(0) as usize;
        let y1 = (y as isize + radius).min(h as isize - 1) as usize;
        for x in 0..w {
            let x0 = (x as isize - radius).max(0) as usize;
            let x1 = (x as isize + radius).min(w as isize - 1) as usize;
            let mut all = true;
            'outer: for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    if !src[row + nx] {
                        all = false;
                        break 'outer;
                    }
                }
            }
            out[y * w + x] = all;
        }
    }
    out
}

pub fn view_to_atlas(mask_view: &[bool], uv: &[f32], vis: &[u8], res: usize, size: usize) -> Vec<bool> {
    let mut out = vec![false; size * size];
    for p in 0..(res * res) {
        if vis[p] == 0 || !mask_view[p] {
            continue;
        }
        let u = uv[p * 2];
        let v = uv[p * 2 + 1];
        if !u.is_finite() || !v.is_finite() {
            continue;
        }
        let col = ((u * size as f32).floor() as isize).clamp(0, size as isize - 1) as usize;
        let row = ((v * size as f32).floor() as isize).clamp(0, size as isize - 1) as usize;
        out[row * size + col] = true;
    }
    // Morphological close (5x5 -> radius 2)
    let d = dilate_bool(&out, size, size, 2);
    erode_bool(&d, size, size, 2)
}

pub fn crop_box(
    mask_view: &[f32],
    w: usize,
    h: usize,
    pad: f32,
    min_side: usize,
) -> Option<[usize; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask_view[row + x] > 0.5 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    let span = (x1 - x0 + 1).max(y1 - y0 + 1) as f32;
    let side = ((span * pad).round() as usize).max(min_side).min(w).min(h);
    let cx = (x0 + x1 + 1) / 2;
    let cy = (y0 + y1 + 1) / 2;
    let bx0 = cx.saturating_sub(side / 2).min(w.saturating_sub(side));
    let by0 = cy.saturating_sub(side / 2).min(h.saturating_sub(side));
    Some([bx0, by0, bx0 + side, by0 + side])
}

pub fn gen_size_for(side: usize) -> usize {
    let g = (((side * 4) as f32 / 16.0).round() as usize) * 16;
    g.clamp(GEN_MIN, GEN_MAX)
}

pub fn resize_f32_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v01 = src[y0 * sw + x1];
            let v10 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 * (1.0 - tx) + v01 * tx;
            let bot = v10 * (1.0 - tx) + v11 * tx;
            out[y * dw + x] = top * (1.0 - ty) + bot * ty;
        }
    }
    out
}

fn dilate_f32(src: &[f32], w: usize, h: usize, radius: isize) -> Vec<f32> {
    // Separable max filter (horizontal then vertical)
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = (x as isize - radius).max(0) as usize;
            let x1 = (x as isize + radius).min(w as isize - 1) as usize;
            let mut mx = 0.0f32;
            for nx in x0..=x1 {
                mx = mx.max(src[row + nx]);
            }
            tmp[row + x] = mx;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = (y as isize - radius).max(0) as usize;
        let y1 = (y as isize + radius).min(h as isize - 1) as usize;
        for x in 0..w {
            let mut mx = 0.0f32;
            for ny in y0..=y1 {
                mx = mx.max(tmp[ny * w + x]);
            }
            out[y * w + x] = mx;
        }
    }
    out
}

fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let rad = (sigma * 3.0).ceil() as isize;
    if rad <= 0 {
        return src.to_vec();
    }
    let klen = (2 * rad + 1) as usize;
    let mut kernel = vec![0.0f32; klen];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in 0..klen {
        let d = i as isize - rad;
        let v = (-(d * d) as f32 * inv2s2).exp();
        kernel[i] = v;
        sum += v;
    }
    for k in &mut kernel {
        *k /= sum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let nx = (x as isize + ki as isize - rad).clamp(0, w as isize - 1) as usize;
                acc += src[row + nx] * kw;
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let ny = (y as isize + ki as isize - rad).clamp(0, h as isize - 1) as usize;
                acc += tmp[ny * w + x] * kw;
            }
            out[y * w + x] = acc.clamp(0.0, 1.0);
        }
    }
    out
}

pub fn noise_mask_for(mask_crop: &[f32], side: usize, g: usize) -> Vec<f32> {
    let m = resize_f32_bilinear(mask_crop, side, side, g, g);
    let k = ((g as f32 / 45.0).round() as isize).max(3) | 1;
    let d = dilate_f32(&m, g, g, k / 2);
    gaussian_blur_f32(&d, g, g, (g as f32 / 128.0).max(1.0))
}

pub fn tone_match(init: &RgbImage, gen: &RgbImage, mask: &[f32]) -> RgbImage {
    let (w, h) = (init.width() as usize, init.height() as usize);
    let hw = w * h;
    let ir = init.as_raw();
    let gr = gen.as_raw();
    let mut gains = [1.0f32; 3];
    for c in 0..3 {
        let mut iv = Vec::new();
        let mut gv = Vec::new();
        for p in 0..hw {
            if mask[p] > 0.5 {
                iv.push(ir[p * 3 + c] as f32);
                gv.push(gr[p * 3 + c] as f32);
            }
        }
        if iv.is_empty() {
            return gen.clone();
        }
        iv.sort_by(|a, b| a.total_cmp(b));
        gv.sort_by(|a, b| a.total_cmp(b));
        let med_i = iv[iv.len() / 2];
        let med_g = gv[gv.len() / 2];
        gains[c] = ((med_i + 1.0) / (med_g + 1.0)).clamp(0.8, 1.25);
    }
    let mut out = RgbImage::new(w as u32, h as u32);
    for p in 0..hw {
        let x = (p % w) as u32;
        let y = (p / w) as u32;
        out.put_pixel(
            x,
            y,
            Rgb([
                (gr[p * 3] as f32 * gains[0]).round().clamp(0.0, 255.0) as u8,
                (gr[p * 3 + 1] as f32 * gains[1]).round().clamp(0.0, 255.0) as u8,
                (gr[p * 3 + 2] as f32 * gains[2]).round().clamp(0.0, 255.0) as u8,
            ]),
        );
    }
    out
}

pub fn paste_back(view: &RgbImage, gen: &RgbImage, nm: &[f32], g: usize, bx: [usize; 4]) -> RgbImage {
    let side = bx[2] - bx[0];
    let g_res = DynamicImage::ImageRgb8(gen.clone())
        .resize_exact(side as u32, side as u32, FilterType::Lanczos3)
        .to_rgb8();
    let m_res = resize_f32_bilinear(nm, g, g, side, side);
    let mut out = view.clone();
    for dy in 0..side {
        for dx in 0..side {
            let m = m_res[dy * side + dx].clamp(0.0, 1.0);
            let orig = out.get_pixel((bx[0] + dx) as u32, (bx[1] + dy) as u32);
            let gp = g_res.get_pixel(dx as u32, dy as u32);
            let blend = |a: u8, b: u8| -> u8 {
                (a as f32 * (1.0 - m) + b as f32 * m)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            out.put_pixel(
                (bx[0] + dx) as u32,
                (bx[1] + dy) as u32,
                Rgb([blend(orig[0], gp[0]), blend(orig[1], gp[1]), blend(orig[2], gp[2])]),
            );
        }
    }
    out
}

pub fn crop_rgb(img: &RgbImage, bx: [usize; 4]) -> RgbImage {
    let w = (bx[2] - bx[0]) as u32;
    let h = (bx[3] - bx[1]) as u32;
    let mut out = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            out.put_pixel(x, y, *img.get_pixel(bx[0] as u32 + x, bx[1] as u32 + y));
        }
    }
    out
}

pub fn backproject_single_view(
    vtx_pos: &[[f32; 3]],
    mesh: &MeshData,
    view: &RgbImage,
    elev: f32,
    azim: f32,
    tex_res: usize,
    cos_exp: f32,
    pole_mul: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let (vw, vh) = (view.width() as usize, view.height() as usize);
    let (uv, vis, cos_z) = render_uv_vis(vtx_pos, mesh, vw.max(vh), elev, azim)?;
    let n_pix = vw * vh;
    let raw = view.as_raw();
    let mut coords = Vec::with_capacity(n_pix * 2);
    let mut rgb_vals = Vec::with_capacity(n_pix * 3);
    let mut w_vals = Vec::with_capacity(n_pix);
    for p in 0..n_pix {
        if vis[p] == 0 || cos_z[p] <= 0.15 {
            continue;
        }
        let u = uv[p * 2];
        let v = uv[p * 2 + 1];
        if !u.is_finite() || !v.is_finite() {
            continue;
        }
        let w = cos_z[p].powf(cos_exp) * pole_mul;
        coords.push(v.clamp(0.0, 1.0));
        coords.push(u.clamp(0.0, 1.0));
        rgb_vals.push(raw[p * 3] as f32 / 255.0);
        rgb_vals.push(raw[p * 3 + 1] as f32 / 255.0);
        rgb_vals.push(raw[p * 3 + 2] as f32 / 255.0);
        w_vals.push(w);
    }
    let hw = tex_res * tex_res;
    if w_vals.is_empty() {
        return Ok((vec![0.0; hw * 3], vec![0.0; hw]));
    }
    let n_pts = w_vals.len();
    let tex = splat2d(tex_res, tex_res, n_pts, 3, &coords, &rgb_vals)?;
    let wt = splat2d(tex_res, tex_res, n_pts, 1, &coords, &w_vals)?;
    Ok((tex, wt))
}

// ======================================================================================
// Generate: the CPU steps before and after the image model
// ======================================================================================
//
// The expression workflow runs expression_front + expression_prepare,
// then the image model on the init crop with the noise mask, then expression_project.

/// The front view as the bake rendered it: normalized vertices, UV and visibility per pixel.
pub struct ExprFront {
    pub vtx_pos: Vec<[f32; 3]>,
    pub uv: Vec<f32>,
    pub vis: Vec<u8>,
    pub res: usize,
}

/// The layout frame the views were painted in (`views/cameras.json`), else the mesh's own.
pub fn expression_frame(positions: &[[f32; 3]], cams: Option<&SavedCameras>) -> LayoutFrame {
    cams.and_then(|sc| sc.frame)
        .unwrap_or_else(|| compute_layout_frame(positions))
}

/// The (elevation, azimuth) of each saved view, else the six default views.
pub fn expression_angles(cams: Option<&SavedCameras>) -> Vec<(f32, f32)> {
    cams.filter(|sc| !sc.views.is_empty())
        .map(|sc| sc.views.iter().map(|v| (v[0], v[1])).collect())
        .unwrap_or_else(|| DEFAULT_6_VIEWS.to_vec())
}

/// Front-view UV projection of `mesh` at `res` x `res`.
pub fn expression_front(mesh: &MeshData, frame: LayoutFrame, res: usize) -> Result<ExprFront, String> {
    let vtx_pos = normalized_swizzled_verts(&mesh.positions, frame);
    let (uv, vis, _) = render_uv_vis(&vtx_pos, mesh, res, 0.0, 0.0)?;
    Ok(ExprFront { vtx_pos, uv, vis, res })
}

/// What the image model gets: the crop box in the front view, the generation size, the noise
/// mask (g x g), the crop itself and the init image (the crop at g x g, Lanczos3).
pub struct ExprPrep {
    pub bx: [usize; 4],
    pub gen_size: usize,
    pub noise_mask: Vec<f32>,
    pub crop_before: RgbImage,
    pub init: RgbImage,
}

/// A face crop scaled to `g` x `g` (Lanczos3): the image model's init.
pub fn expression_init(crop_before: &RgbImage, g: usize) -> RgbImage {
    DynamicImage::ImageRgb8(crop_before.clone())
        .resize_exact(g as u32, g as u32, FilterType::Lanczos3)
        .to_rgb8()
}

/// The crop box, sizes, noise mask and init image for a face mask in atlas space
/// (`atlas_w` x `atlas_h`). None when no part of the mask shows in the front view.
pub fn expression_prepare(
    front: &ExprFront,
    front_view: &RgbImage,
    mask_atlas: &[f32],
    atlas_w: usize,
    atlas_h: usize,
) -> Option<ExprPrep> {
    let vres = front.res;
    let mask_view = atlas_to_view(mask_atlas, atlas_w, atlas_h, &front.uv, &front.vis, vres);
    let bx = crop_box(&mask_view, vres, vres, 1.7, 96)?;
    let side = bx[2] - bx[0];
    let g = gen_size_for(side);
    let mut mask_crop = vec![0.0f32; side * side];
    for dy in 0..side {
        for dx in 0..side {
            mask_crop[dy * side + dx] = mask_view[(bx[1] + dy) * vres + (bx[0] + dx)];
        }
    }
    let nm = noise_mask_for(&mask_crop, side, g);
    let crop_before = crop_rgb(front_view, bx);
    let init = expression_init(&crop_before, g);
    Some(ExprPrep { bx, gen_size: g, noise_mask: nm, crop_before, init })
}

/// The noise mask as the 8-bit picture the image model reads.
pub fn noise_mask_gray(nm: &[f32], g: usize) -> GrayImage {
    let mut mask_gray = GrayImage::new(g as u32, g as u32);
    for (p, px) in mask_gray.pixels_mut().enumerate() {
        *px = Luma([(nm[p].clamp(0.0, 1.0) * 255.0).round() as u8]);
    }
    mask_gray
}

/// A generated face put back on the model: the colour change on the raw atlas (`raw_size`^2 x 3,
/// in 0..255 units, the front view's share only), the texels it covers, and the edited crop.
pub struct ExprProjection {
    pub delta: Vec<f32>,
    pub region: Vec<bool>,
    pub crop_after: RgbImage,
}

/// Tone-match the generated image to the init, paste it into the front view and project the change
/// onto the raw atlas. `views[0]` is the front view `front` was made from; `angles` holds each
/// view's (elevation, azimuth).
#[allow(clippy::too_many_arguments)]
pub fn expression_project(
    front: &ExprFront,
    mesh: &MeshData,
    views: &[RgbImage],
    angles: &[(f32, f32)],
    is_prop: bool,
    raw_size: usize,
    init: &RgbImage,
    generated: &RgbImage,
    nm: &[f32],
    g: usize,
    bx: [usize; 4],
) -> Result<ExprProjection, String> {
    let vres = front.res;
    let vtx_pos = &front.vtx_pos;
    let matched = tone_match(init, generated, nm);
    let edited = paste_back(&views[0], &matched, nm, g, bx);
    let crop_after = crop_rgb(&edited, bx);

    let pole_w = if is_prop { 1.0f32 } else { 0.1f32 };
    let cos_exp = 6.0f32;
    let hw = raw_size * raw_size;
    let mut w_sum = vec![0.0f32; hw];
    let mut w_front = vec![0.0f32; hw];
    let mut front_tex = vec![0.0f32; hw * 3];

    let n_views = views.len().min(angles.len());
    for vi in 0..n_views {
        let (elev, azim) = angles[vi];
        let pm = if elev.abs() > 60.0 { pole_w } else { 1.0 };
        let (tex, wt) =
            backproject_single_view(vtx_pos, mesh, &views[vi], elev, azim, raw_size, cos_exp, pm)?;
        for p in 0..hw {
            w_sum[p] += wt[p];
        }
        if vi == 0 {
            w_front = wt;
            front_tex = tex;
        }
    }
    let (edited_tex, _) =
        backproject_single_view(vtx_pos, mesh, &edited, 0.0, 0.0, raw_size, cos_exp, 1.0)?;

    // Region in raw atlas space
    let side = bx[2] - bx[0];
    let nm_small = resize_f32_bilinear(nm, g, g, side, side);
    let mut nm_view = vec![false; vres * vres];
    for dy in 0..side {
        for dx in 0..side {
            if nm_small[dy * side + dx] > 0.02 {
                nm_view[(bx[1] + dy) * vres + (bx[0] + dx)] = true;
            }
        }
    }
    let reg_raw = view_to_atlas(&nm_view, &front.uv, &front.vis, vres, raw_size);
    let region = dilate_bool(&reg_raw, raw_size, raw_size, 4);

    let mut delta = vec![0.0f32; hw * 3];
    for p in 0..hw {
        if !region[p] {
            continue;
        }
        let share = w_front[p] / w_sum[p].max(1e-8);
        let o = p * 3;
        delta[o] = (edited_tex[o] - front_tex[o]) * 255.0 * share;
        delta[o + 1] = (edited_tex[o + 1] - front_tex[o + 1]) * 255.0 * share;
        delta[o + 2] = (edited_tex[o + 2] - front_tex[o + 2]) * 255.0 * share;
    }
    Ok(ExprProjection { delta, region, crop_after })
}

/// A 128 x 128 thumbnail of a face crop (Lanczos3), as the take and base thumbs are saved.
pub fn face_thumb(crop: &RgbImage) -> RgbImage {
    DynamicImage::ImageRgb8(crop.clone())
        .resize_exact(128, 128, FilterType::Lanczos3)
        .to_rgb8()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_npz_delta_roundtrip() {
        let size = 8usize;
        let mut delta = vec![0.0f32; size * size * 3];
        let mut reg = vec![false; size * size];
        reg[5] = true;
        delta[5 * 3] = 12.4;
        delta[5 * 3 + 1] = -7.6;
        delta[5 * 3 + 2] = 3.0;
        reg[10] = true; // zero delta -> dropped
        let (bytes, n) = delta_npz_bytes(size, &delta, &reg).unwrap();
        assert_eq!(n, 1);

        let loaded = parse_delta_npz(bytes).unwrap();
        assert_eq!(loaded.size, size);
        assert_eq!(loaded.idx, vec![5]);
        assert_eq!(loaded.val, vec![[12, -8, 3]]);

        let raw = RgbImage::from_pixel(size as u32, size as u32, Rgb([100, 100, 100]));
        let applied = apply_delta(&raw, &loaded).unwrap();
        assert_eq!(*applied.get_pixel(5, 0), Rgb([112, 92, 103]));
        assert_eq!(*applied.get_pixel(0, 0), Rgb([100, 100, 100]));
    }

    #[test]
    fn test_crop_box_and_tone_match() {
        let mut mv = vec![0.0f32; 128 * 128];
        for y in 40..60 {
            for x in 50..70 {
                mv[y * 128 + x] = 1.0;
            }
        }
        let bx = crop_box(&mv, 128, 128, 1.7, 32).unwrap();
        assert_eq!(bx[2] - bx[0], bx[3] - bx[1]);
        assert!(bx[0] <= 50 && bx[2] >= 70);

        let init = RgbImage::from_pixel(16, 16, Rgb([160, 120, 100]));
        let gen = RgbImage::from_pixel(16, 16, Rgb([140, 105, 88]));
        let mask = vec![1.0f32; 256];
        let matched = tone_match(&init, &gen, &mask);
        let p = matched.get_pixel(8, 8);
        assert!((p[0] as i32 - 160).abs() <= 2);

        // Pure bytes with_touch_ups_bytes returns atlas unchanged when no paint layer is present
        let untouched = with_touch_ups_bytes(None, None, DynamicImage::ImageRgb8(init.clone()));
        assert_eq!(untouched.to_rgb8().as_raw(), init.as_raw());
    }
}
