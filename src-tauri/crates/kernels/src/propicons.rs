//! Prop inventory icon rasterization and per-part visible pixel counts.
//!
//! Plugins own icon settings, project files and prop alignment orchestration.

use image::{RgbImage, Rgba, RgbaImage};

use super::glb_io::read_glb_bytes;
use super::pixel::remap_palette;
use super::pixel_post::apply_outline;

pub const PROP_ICON_SIZES: &[u32] = &[16, 32, 64, 128];
const ICON_RENDER_RES: usize = 512;

// ======================================================================================
// Orthographic CPU software rasterizer
// ======================================================================================

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn camera_basis(yaw_deg: f64, pitch_deg: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let y = yaw_deg.to_radians();
    let p = pitch_deg.to_radians();
    let d = [y.sin() * p.cos(), p.sin(), y.cos() * p.cos()];
    let f = [-d[0], -d[1], -d[2]];
    let r_raw = cross3(f, [0.0, 1.0, 0.0]);
    let rl = norm3(r_raw).max(1e-12);
    let r = [r_raw[0] / rl, r_raw[1] / rl, r_raw[2] / rl];
    let u = cross3(r, f);
    (d, r, u)
}

struct OrthoRaster {
    res: usize,
    mask: Vec<bool>,
    face: Vec<i32>,
    uv: Vec<[f64; 2]>,
}

fn project_ortho(
    positions: &[[f32; 3]],
    faces: &[[usize; 3]],
    res: usize,
    yaw_deg: f64,
    pitch_deg: f64,
    pad_px: f64,
    frame_turn: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (d, r, u) = camera_basis(yaw_deg, pitch_deg);
    let nv = positions.len();
    let mut sx = vec![0.0; nv];
    let mut sy = vec![0.0; nv];
    let mut depth = vec![0.0; nv];
    for (i, p) in positions.iter().enumerate() {
        let pf = [p[0] as f64, p[1] as f64, p[2] as f64];
        sx[i] = dot3(pf, r);
        sy[i] = dot3(pf, u);
        depth[i] = -dot3(pf, d);
    }

    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (sin_pitch, cos_pitch) = pitch_deg.to_radians().sin_cos();
    for f in faces {
        for &vi in f {
            if vi >= nv {
                continue;
            }
            if frame_turn {
                // Each vertex sweeps a circle about Y. Its projected vertical radius depends only on pitch.
                let [x, y, z] = positions[vi].map(f64::from);
                let radius = x.hypot(z);
                x0 = x0.min(-radius);
                x1 = x1.max(radius);
                y0 = y0.min(y * cos_pitch - radius * sin_pitch.abs());
                y1 = y1.max(y * cos_pitch + radius * sin_pitch.abs());
            } else {
                x0 = x0.min(sx[vi]);
                x1 = x1.max(sx[vi]);
                y0 = y0.min(sy[vi]);
                y1 = y1.max(sy[vi]);
            }
        }
    }
    let span = (x1 - x0).max(y1 - y0).max(1e-9);
    let scale = (res as f64 - 2.0 * pad_px) / span;
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let mut px = vec![0.0; nv];
    let mut py = vec![0.0; nv];
    for i in 0..nv {
        px[i] = (sx[i] - cx) * scale + res as f64 * 0.5 - 0.5;
        py[i] = res as f64 * 0.5 - (sy[i] - cy) * scale - 0.5;
    }
    (px, py, depth)
}

fn rasterize_ortho(
    positions: &[[f32; 3]],
    faces: &[[usize; 3]],
    uvs: &[[f32; 2]],
    res: usize,
    yaw_deg: f64,
    pitch_deg: f64,
    pad_px: f64,
    alpha: Option<&(usize, usize, Vec<bool>)>,
    cull: bool,
    frame_turn: bool,
) -> OrthoRaster {
    let n_pix = res * res;
    let mut mask = vec![false; n_pix];
    let mut face_id = vec![-1i32; n_pix];
    let mut uv_out = vec![[0.0f64; 2]; n_pix];
    if faces.is_empty() || positions.is_empty() {
        return OrthoRaster {
            res,
            mask,
            face: face_id,
            uv: uv_out,
        };
    }

    let (px, py, depth) = project_ortho(positions, faces, res, yaw_deg, pitch_deg, pad_px, frame_turn);
    let nv = positions.len();
    let has_uv = uvs.len() == nv;
    let mut zbuf = vec![f64::INFINITY; n_pix];

    for (fi, f) in faces.iter().enumerate() {
        let (i0, i1, i2) = (f[0], f[1], f[2]);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let (xa, ya, xb, yb, xc, yc) = (px[i0], py[i0], px[i1], py[i1], px[i2], py[i2]);
        let den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc);
        if den.abs() < 1e-12 {
            continue;
        }
        if cull && (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya) > 0.0 {
            continue;
        }
        let inv_den = 1.0 / den;
        let xmin = xa.min(xb).min(xc).ceil().max(0.0) as isize;
        let xmax = xa.max(xb).max(xc).floor().min(res as f64 - 1.0) as isize;
        let ymin = ya.min(yb).min(yc).ceil().max(0.0) as isize;
        let ymax = ya.max(yb).max(yc).floor().min(res as f64 - 1.0) as isize;
        if xmin > xmax || ymin > ymax {
            continue;
        }
        let (u0, v0, u1, v1, u2, v2) = if has_uv {
            (
                if uvs[i0][0].is_finite() { uvs[i0][0] as f64 } else { 0.0 },
                if uvs[i0][1].is_finite() { uvs[i0][1] as f64 } else { 0.0 },
                if uvs[i1][0].is_finite() { uvs[i1][0] as f64 } else { 0.0 },
                if uvs[i1][1].is_finite() { uvs[i1][1] as f64 } else { 0.0 },
                if uvs[i2][0].is_finite() { uvs[i2][0] as f64 } else { 0.0 },
                if uvs[i2][1].is_finite() { uvs[i2][1] as f64 } else { 0.0 },
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        for gy in ymin..=ymax {
            let gyf = gy as f64;
            let row = gy as usize * res;
            for gx in xmin..=xmax {
                let gxf = gx as f64;
                let w0 = ((yb - yc) * (gxf - xc) + (xc - xb) * (gyf - yc)) * inv_den;
                let w1 = ((yc - ya) * (gxf - xc) + (xa - xc) * (gyf - yc)) * inv_den;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9 {
                    continue;
                }
                let z = w0 * depth[i0] + w1 * depth[i1] + w2 * depth[i2];
                let pidx = row + gx as usize;
                if z >= zbuf[pidx] {
                    continue;
                }
                let fu = w0 * u0 + w1 * u1 + w2 * u2;
                let fv = w0 * v0 + w1 * v1 + w2 * v2;
                if let Some((tw, th, ref amap)) = alpha {
                    let tx = ((fu.rem_euclid(1.0) * *tw as f64).floor() as usize).min(tw - 1);
                    let ty = ((fv.rem_euclid(1.0) * *th as f64).floor() as usize).min(th - 1);
                    if !amap[ty * tw + tx] {
                        continue;
                    }
                }
                zbuf[pidx] = z;
                face_id[pidx] = fi as i32;
                uv_out[pidx] = [fu, fv];
                mask[pidx] = true;
            }
        }
    }

    OrthoRaster {
        res,
        mask,
        face: face_id,
        uv: uv_out,
    }
}

fn shade_raster(
    positions: &[[f32; 3]],
    faces: &[[usize; 3]],
    rast: &OrthoRaster,
    texture: Option<&RgbImage>,
    yaw_deg: f64,
    pitch_deg: f64,
    shading: &str,
) -> Vec<[f64; 3]> {
    let n_pix = rast.res * rast.res;
    let mut rgb = vec![[0.0f64; 3]; n_pix];

    let face_k: Option<Vec<f64>> = if shading != "none" {
        let (d, r, u) = camera_basis(yaw_deg, pitch_deg);
        let lraw = [
            -0.45 * r[0] + 0.75 * u[0] + 0.55 * d[0],
            -0.45 * r[1] + 0.75 * u[1] + 0.55 * d[1],
            -0.45 * r[2] + 0.75 * u[2] + 0.55 * d[2],
        ];
        let ll = norm3(lraw).max(1e-12);
        let light = [lraw[0] / ll, lraw[1] / ll, lraw[2] / ll];
        let ks: Vec<f64> = faces
            .iter()
            .map(|f| {
                let p0 = positions[f[0]];
                let p1 = positions[f[1]];
                let p2 = positions[f[2]];
                let e1 = [
                    (p1[0] - p0[0]) as f64,
                    (p1[1] - p0[1]) as f64,
                    (p1[2] - p0[2]) as f64,
                ];
                let e2 = [
                    (p2[0] - p0[0]) as f64,
                    (p2[1] - p0[1]) as f64,
                    (p2[2] - p0[2]) as f64,
                ];
                let mut fnrm = cross3(e1, e2);
                let l = norm3(fnrm).max(1e-20);
                fnrm = [fnrm[0] / l, fnrm[1] / l, fnrm[2] / l];
                if dot3(fnrm, d) < 0.0 {
                    fnrm = [-fnrm[0], -fnrm[1], -fnrm[2]];
                }
                let lam = dot3(fnrm, light).clamp(0.0, 1.0);
                if shading == "soft" {
                    0.62 + 0.38 * lam
                } else if lam > 0.45 {
                    1.0
                } else {
                    0.72
                }
            })
            .collect();
        Some(ks)
    } else {
        None
    };

    let tex_info = texture.map(|t| (t.width() as usize, t.height() as usize, t.as_raw()));

    for p in 0..n_pix {
        if !rast.mask[p] {
            continue;
        }
        let mut col = if let Some((tw, th, raw)) = tex_info {
            let u = rast.uv[p][0].rem_euclid(1.0);
            let v = rast.uv[p][1].rem_euclid(1.0);
            let tx = ((u * tw as f64).floor() as usize).min(tw - 1);
            let ty = ((v * th as f64).floor() as usize).min(th - 1);
            let o = (ty * tw + tx) * 3;
            [
                raw[o] as f64 / 255.0,
                raw[o + 1] as f64 / 255.0,
                raw[o + 2] as f64 / 255.0,
            ]
        } else {
            [0.78, 0.78, 0.78]
        };
        if let Some(ref ks) = face_k {
            let fi = rast.face[p];
            if fi >= 0 && (fi as usize) < ks.len() {
                let k = ks[fi as usize];
                col[0] *= k;
                col[1] *= k;
                col[2] *= k;
            }
        }
        rgb[p] = [
            col[0].clamp(0.0, 1.0),
            col[1].clamp(0.0, 1.0),
            col[2].clamp(0.0, 1.0),
        ];
    }
    rgb
}

fn downsample_icon(rgb: &[[f64; 3]], mask: &[bool], res: usize, size: usize, coverage: f64) -> RgbaImage {
    let ss = (res / size).max(1);
    let ss2 = (ss * ss) as f64;
    let mut out = RgbaImage::new(size as u32, size as u32);
    for y in 0..size {
        for x in 0..size {
            let (mut sr, mut sg, mut sb) = (0.0, 0.0, 0.0);
            let mut w = 0.0;
            for dy in 0..ss {
                let row = (y * ss + dy) * res;
                for dx in 0..ss {
                    let p = row + x * ss + dx;
                    if mask[p] {
                        sr += rgb[p][0];
                        sg += rgb[p][1];
                        sb += rgb[p][2];
                        w += 1.0;
                    }
                }
            }
            if w / ss2 >= coverage {
                let inv = 1.0 / w.max(1e-9);
                out.put_pixel(
                    x as u32,
                    y as u32,
                    Rgba([
                        ((sr * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((sg * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((sb * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                        255,
                    ]),
                );
            } else {
                out.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 0]));
            }
        }
    }
    out
}

pub fn render_icons(
    glb_bytes: &[u8],
    sizes: &[u32],
    yaw_deg: f64,
    pitch_deg: f64,
    shading: &str,
    palette: Option<&[[u8; 3]]>,
    outline: &str,
    outline_color: &str,
    outline_darken: f32,
    outline_hex: &str,
    frame_turn: bool,
) -> Result<Vec<(u32, RgbaImage)>, String> {
    let mesh = read_glb_bytes(glb_bytes)?;
    let faces: Vec<[usize; 3]> = mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .collect();
    if faces.is_empty() {
        return Err("The mesh has no triangles to render.".into());
    }

    let tex_dyn = mesh
        .texture_png
        .as_ref()
        .and_then(|png| image::load_from_memory(png).ok());
    let valid_uv = mesh.uvs.len() == mesh.positions.len()
        && mesh.uvs.iter().any(|u| u[0].is_finite() && u[1].is_finite());
    let tex_rgb = if valid_uv {
        tex_dyn.as_ref().map(|im| im.to_rgb8())
    } else {
        None
    };

    let mut alpha_map: Option<(usize, usize, Vec<bool>)> = None;
    let mut cull = false;
    if valid_uv && mesh.alpha_cutout {
        if let Some(ref td) = tex_dyn {
            let rgba = td.to_rgba8();
            let (tw, th) = (rgba.width() as usize, rgba.height() as usize);
            let bits: Vec<bool> = rgba.pixels().map(|p| p[3] >= 128).collect();
            if bits.iter().any(|&b| !b) {
                alpha_map = Some((tw, th, bits));
                cull = true;
            }
        }
    }

    let mut out = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        let size = sz as usize;
        let ss = (ICON_RENDER_RES / size.max(1)).clamp(1, 8);
        let res = size * ss;
        let border = 1 + if outline == "outer" { 1 } else { 0 };
        let pad_px = border as f64 * ss as f64 + 0.5 * ss as f64;
        let rast = rasterize_ortho(
            &mesh.positions,
            &faces,
            &mesh.uvs,
            res,
            yaw_deg,
            pitch_deg,
            pad_px,
            alpha_map.as_ref(),
            cull,
            frame_turn,
        );
        let rgb = shade_raster(
            &mesh.positions,
            &faces,
            &rast,
            tex_rgb.as_ref(),
            yaw_deg,
            pitch_deg,
            shading,
        );
        let mut rgba = downsample_icon(&rgb, &rast.mask, res, size, 0.4);
        if outline == "inner" || outline == "outer" {
            apply_outline(&mut rgba, outline, outline_color, outline_darken, outline_hex);
        }
        if let Some(pal) = palette.filter(|p| !p.is_empty()) {
            let mut flat_rgb = Vec::with_capacity(size * size * 3);
            for p in rgba.pixels() {
                flat_rgb.extend_from_slice(&[p[0], p[1], p[2]]);
            }
            let pal_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
            if let Ok(mapped) = remap_palette(size, size, &flat_rgb, &pal_flat, &pal_flat, true, 0, 0.0, 1) {
                for (i, p) in rgba.pixels_mut().enumerate() {
                    if p[3] > 127 {
                        p[0] = mapped[i * 3];
                        p[1] = mapped[i * 3 + 1];
                        p[2] = mapped[i * 3 + 2];
                    }
                }
            }
        }
        for p in rgba.pixels_mut() {
            if p[3] <= 127 {
                *p = Rgba([0, 0, 0, 0]);
            } else {
                p[3] = 255;
            }
        }
        out.push((sz, rgba));
    }
    Ok(out)
}

/// POLISH-A (B10): icon-pixel area each part covers as the front-most surface at `size`.
pub fn part_pixels(
    glb_bytes: &[u8],
    vertex_part: &[usize],
    n_parts: usize,
    size: u32,
    yaw_deg: f64,
    pitch_deg: f64,
) -> Option<Vec<f64>> {
    let mesh = read_glb_bytes(glb_bytes).ok()?;
    let faces: Vec<[usize; 3]> = mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .collect();
    if vertex_part.len() != mesh.positions.len() || faces.is_empty() {
        return None;
    }
    let sz = size as usize;
    let ss = (ICON_RENDER_RES / sz.max(1)).clamp(1, 8);
    let rast = rasterize_ortho(
        &mesh.positions,
        &faces,
        &mesh.uvs,
        sz * ss,
        yaw_deg,
        pitch_deg,
        2.0 * ss as f64 + 0.5 * ss as f64,
        None,
        false,
        false,
    );
    let mut counts = vec![0usize; n_parts];
    for p in 0..rast.mask.len() {
        if !rast.mask[p] {
            continue;
        }
        let fi = rast.face[p];
        if fi >= 0 && (fi as usize) < faces.len() {
            let v0 = faces[fi as usize][0];
            let part = vertex_part[v0];
            if part < n_parts {
                counts[part] += 1;
            }
        }
    }
    let div = (ss * ss) as f64;
    Some(counts.into_iter().map(|c| c as f64 / div).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::MeshData;

    fn unit_cube_glb() -> Vec<u8> {
        let mesh = MeshData {
            positions: vec![
                [-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.5, 1.0, -0.5], [-0.5, 1.0, -0.5],
                [-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [0.5, 1.0, 0.5], [-0.5, 1.0, 0.5],
            ],
            normals: vec![[0.0, 1.0, 0.0]; 8],
            uvs: vec![[0.5, 0.5]; 8],
            indices: vec![
                0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
                0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2,
                0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
            ],
            texture_png: None,
            alpha_cutout: false,
        };
        super::super::glb_io::write_glb_bytes(&mesh).unwrap()
    }

    #[test]
    fn turn_keeps_scale_and_axis_without_clipping() {
        let mesh = read_glb_bytes(&unit_cube_glb()).unwrap();
        let mut points = mesh.positions;
        for p in &mut points {
            p[0] = 4.0 * p[0] + 1.0;
            p[1] *= 3.0;
        }
        let faces: Vec<_> = mesh.indices.chunks_exact(3)
            .map(|f| [f[0] as usize, f[1] as usize, f[2] as usize])
            .collect();
        let axis = points.len();
        points.extend([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        for pitch in [0.0, 45.0] {
            let mut reference = None;
            for i in 0..8 {
                let (x, y, _) = project_ortho(&points, &faces, 128, i as f64 * 45.0, pitch, 1.5, true);
                assert_eq!(x[axis], 63.5);
                let scale = (y[axis] - y[axis + 1]) / pitch.to_radians().cos();
                let (ground, expected) = *reference.get_or_insert((y[axis], scale));
                assert_eq!(y[axis], ground);
                assert!(scale > 0.0 && (scale - expected).abs() < 1e-9);
                for &v in x[..axis].iter().chain(&y[..axis]) {
                    assert!((1.0..=126.0).contains(&v));
                }
            }
        }
    }

    #[test]
    fn test_render_icons_and_part_pixels() {
        let glb = unit_cube_glb();
        let icons = render_icons(
            &glb,
            &[16, 32, 64],
            45.0,
            30.0,
            "soft",
            None,
            "outer",
            "darker",
            0.5,
            "#141013",
            false,
        )
        .unwrap();
        assert_eq!(icons.len(), 3);
        assert_eq!(icons[0].1.dimensions(), (16, 16));
        assert_eq!(icons[2].1.dimensions(), (64, 64));
        assert!(icons[2].1.pixels().any(|p| p[3] == 255));
        assert!(icons[2].1.pixels().any(|p| p[3] == 0));

        let px = part_pixels(&glb, &[0; 8], 1, 32, 45.0, 30.0).unwrap();
        assert!(px[0] > 50.0);
    }
}
