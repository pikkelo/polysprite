//! Clean shaded interior fill for unseen knife-cut cap faces during texture baking.
//!
//! When a prop is sliced with the Knife tool before texturing, the painted views only see the closed
//! exterior silhouette, so unseen interior cut-cap faces would otherwise receive smeared exterior
//! edge colours from the geodesic fill. This pass detects the unseen texels on the active knife-cut
//! cap faces and fills them with a cohesive ambient-occluded shade derived from the adjacent exterior
//! seam colour.

use std::collections::HashMap;
use std::io::Cursor;

use image::{ImageFormat, RgbaImage};
use serde_json::Value;

use crate::glb_patch::{apply_glb_edits, read_base_texture_png, read_surface};
use crate::hidden_fill::{decode_mask_levels, GUTTER, SEEN, UNSEEN};

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(v: V3) -> Option<V3> {
    let n = dot(v, v).sqrt();
    (n.is_finite() && n >= 1e-8).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

fn vec3(value: Option<&Value>) -> Option<V3> {
    let items = value?.as_array()?;
    if items.len() != 3 {
        return None;
    }
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = item.as_f64()?;
    }
    Some(out)
}

fn number(cut: &Value, key: &str) -> Option<f64> {
    cut.get(key)?.as_f64().filter(|v| v.is_finite())
}

/// One cap group: the cap faces, the cap faces split by side, and the rim faces around them.
type CapGroup = (Vec<usize>, Vec<Vec<usize>>, Vec<usize>);

fn plane_caps(cut: &Value, fc: &[V3], fnorm: &[V3]) -> Vec<CapGroup> {
    let frame = (|| {
        let eye = vec3(cut.get("eye"))?;
        let r0 = unit(vec3(cut.get("r0"))?)?;
        let r1 = unit(vec3(cut.get("r1"))?)?;
        let dmin = number(cut, "dmin")?;
        let dmax = number(cut, "dmax")?;
        let gap = cut.get("gap").map_or(Some(0.012), |g| g.as_f64().filter(|v| v.is_finite()))?;
        let normal = unit(cross(r0, r1))?;
        let ray = unit([r0[0] + r1[0], r0[1] + r1[1], r0[2] + r1[2]])?;
        let n0 = unit(cross(normal, r0))?;
        let n1 = unit(cross(r1, normal))?;
        Some((eye, normal, ray, n0, n1, dmin.min(dmax), dmin.max(dmax), gap.max(0.004)))
    })();
    let Some((eye, normal, ray, n0, n1, dmin, dmax, gap)) = frame else { return Vec::new() };
    let slab = (gap * 2.2).max(0.025);
    let (mut cap_idx, mut rim_idx) = (Vec::new(), Vec::new());
    for i in 0..fc.len() {
        let rel = sub(fc[i], eye);
        let plane_dist = dot(rel, normal).abs();
        let depth = dot(rel, ray);
        let in_frustum = depth >= dmin - slab && depth <= dmax + slab
            && dot(rel, n0) >= -slab && dot(rel, n1) >= -slab;
        if !in_frustum {
            continue;
        }
        let facing = dot(fnorm[i], normal).abs();
        if plane_dist <= slab && facing >= 0.72 {
            cap_idx.push(i);
        }
        if plane_dist <= (slab * 4.0).max(0.12) && facing < 0.72 {
            rim_idx.push(i);
        }
    }
    if cap_idx.is_empty() {
        return Vec::new();
    }
    let front = cap_idx.iter().copied().filter(|&i| dot(fnorm[i], normal) >= 0.0).collect();
    let back = cap_idx.iter().copied().filter(|&i| dot(fnorm[i], normal) < 0.0).collect();
    vec![(cap_idx, vec![front, back], rim_idx)]
}

fn mirrored(v: V3) -> V3 {
    [-v[0], v[1], v[2]]
}

fn box_caps(cut: &Value, fc: &[V3], fnorm: &[V3]) -> Vec<CapGroup> {
    let parsed = (|| {
        let center = vec3(cut.get("center"))?;
        let half = vec3(cut.get("half"))?;
        let axis = |key: &str, default: V3| match cut.get(key) {
            None => Some(default),
            some => unit(vec3(some)?),
        };
        let u = axis("axis_u", [1.0, 0.0, 0.0])?;
        let v = axis("axis_v", [0.0, 1.0, 0.0])?;
        let w = axis("axis_w", [0.0, 0.0, 1.0])?;
        let gap = cut.get("gap").map_or(Some(0.012), |g| g.as_f64().filter(|x| x.is_finite()))?.max(0.004);
        Some((center, half, u, v, w, gap))
    })();
    let Some((center, half, u, v, w, gap)) = parsed else { return Vec::new() };
    let carve = cut.get("mode").and_then(Value::as_str) == Some("carve");
    let pad = if carve { 0.0 } else { 0.5 * gap };
    let eff = [half[0] + pad, half[1] + pad, half[2] + pad];
    let mut frames = vec![(center, u, v, w)];
    if cut.get("mirror_x").and_then(Value::as_bool).unwrap_or(false) && center[0].abs() > 1e-4 {
        frames.push((mirrored(center), mirrored(u), mirrored(v), mirrored(w)));
    }
    let slab = (gap * 2.2).max(0.025);
    let rim_band = (slab * 4.0).max(0.12);
    let mut out = Vec::new();
    for (c, au, av, aw) in frames {
        let mut group = Classifier::new(carve);
        for i in 0..fc.len() {
            let rel = sub(fc[i], c);
            let (lu, lv, lw) = (dot(rel, au), dot(rel, av), dot(rel, aw));
            let (du, dv, dw) = (eff[0] - lu.abs(), eff[1] - lv.abs(), eff[2] - lw.abs());
            let d = du.min(dv).min(dw);
            let use_u = du <= dv && du <= dw;
            let use_v = !use_u && dv <= dw;
            let box_n = if use_u {
                scale(au, lu)
            } else if use_v {
                scale(av, lv)
            } else {
                scale(aw, lw)
            };
            group.add(i, d, dot(fnorm[i], box_n), slab, rim_band);
        }
        out.extend(group.finish());
    }
    out
}

fn scale(axis: V3, sign_of: f64) -> V3 {
    let s = if sign_of >= 0.0 { 1.0 } else { -1.0 };
    [axis[0] * s, axis[1] * s, axis[2] * s]
}

fn cylinder_caps(cut: &Value, fc: &[V3], fnorm: &[V3]) -> Vec<CapGroup> {
    let parsed = (|| {
        let center = vec3(cut.get("center"))?;
        let axis = match cut.get("axis") {
            None => [0.0, 0.0, 1.0],
            some => unit(vec3(some)?)?,
        };
        let radius = number(cut, "radius")?;
        let half_h = number(cut, "half_height")?;
        let gap = cut.get("gap").map_or(Some(0.012), |g| g.as_f64().filter(|x| x.is_finite()))?.max(0.004);
        Some((center, axis, radius, half_h, gap))
    })();
    let Some((center, axis, radius, half_h, gap)) = parsed else { return Vec::new() };
    let carve = cut.get("mode").and_then(Value::as_str) == Some("carve");
    let pad = if carve { 0.0 } else { 0.5 * gap };
    let (eff_r, eff_h) = (radius + pad, half_h + pad);
    let mut frames = vec![(center, axis)];
    if cut.get("mirror_x").and_then(Value::as_bool).unwrap_or(false) && center[0].abs() > 1e-4 {
        frames.push((mirrored(center), mirrored(axis)));
    }
    let slab = (gap * 2.2).max(0.025);
    let rim_band = (slab * 4.0).max(0.12);
    let mut out = Vec::new();
    for (c, a) in frames {
        let mut group = Classifier::new(carve);
        for i in 0..fc.len() {
            let rel = sub(fc[i], c);
            let h = dot(rel, a);
            let rad_vec = [rel[0] - h * a[0], rel[1] - h * a[1], rel[2] - h * a[2]];
            let r = dot(rad_vec, rad_vec).sqrt();
            let (dr, dh) = (eff_r - r, eff_h - h.abs());
            let cyl_n = if dr <= dh {
                let r = r.max(1e-8);
                [rad_vec[0] / r, rad_vec[1] / r, rad_vec[2] / r]
            } else {
                scale(a, h)
            };
            group.add(i, dr.min(dh), dot(fnorm[i], cyl_n), slab, rim_band);
        }
        out.extend(group.finish());
    }
    out
}

/// Collects cap and rim faces for one box or cylinder instance.
struct Classifier {
    carve: bool,
    any_near: bool,
    cap: Vec<(usize, f64)>,
    rim: Vec<usize>,
}

impl Classifier {
    fn new(carve: bool) -> Self {
        Self { carve, any_near: false, cap: Vec::new(), rim: Vec::new() }
    }

    fn add(&mut self, face: usize, d: f64, ndot: f64, slab: f64, rim_band: f64) {
        let near = d.abs() <= slab;
        self.any_near |= near;
        let is_cap = if self.carve { near && ndot <= -0.15 } else { near && ndot.abs() >= 0.25 };
        if is_cap {
            self.cap.push((face, ndot));
        }
        if d.abs() <= rim_band && (!near || ndot.abs() < 0.25) {
            self.rim.push(face);
        }
    }

    fn finish(self) -> Option<CapGroup> {
        if !self.any_near || self.cap.is_empty() {
            return None;
        }
        let all: Vec<usize> = self.cap.iter().map(|c| c.0).collect();
        let sides = if self.carve {
            vec![all.clone()]
        } else {
            vec![
                self.cap.iter().filter(|c| c.1 >= 0.0).map(|c| c.0).collect(),
                self.cap.iter().filter(|c| c.1 < 0.0).map(|c| c.0).collect(),
            ]
        };
        Some((all, sides, self.rim))
    }
}

fn cut_cap_groups(cut: &Value, fc: &[V3], fnorm: &[V3]) -> Vec<CapGroup> {
    match cut.get("kind").and_then(Value::as_str) {
        Some("box") => box_caps(cut, fc, fnorm),
        Some("cylinder") => cylinder_caps(cut, fc, fnorm),
        _ => plane_caps(cut, fc, fnorm),
    }
}

/// Rasterize faces in glTF top-down UV coordinates `(u * w - 0.5, v * h - 0.5)`.
/// Returns the coverage mask and the interpolated 3D position of every covered texel.
fn rasterize_faces(uvs: &[[f32; 2]], positions: &[[f32; 3]], faces: &[[usize; 3]], w: usize, h: usize)
    -> (Vec<bool>, Vec<V3>)
{
    let mut mask = vec![false; w * h];
    let mut pos_map = vec![[0.0; 3]; w * h];
    let (wf, hf) = (w as f64, h as f64);
    for &[a, b, c] in faces {
        let px = |i: usize| (uvs[i][0] as f64 * wf - 0.5, uvs[i][1] as f64 * hf - 0.5);
        let ((u0, v0), (u1, v1), (u2, v2)) = (px(a), px(b), px(c));
        let x0 = u0.min(u1).min(u2).floor().max(0.0) as i64;
        let x1 = (u0.max(u1).max(u2).ceil().min(w as f64 - 1.0)) as i64;
        let y0 = v0.min(v1).min(v2).floor().max(0.0) as i64;
        let y1 = (v0.max(v1).max(v2).ceil().min(h as f64 - 1.0)) as i64;
        if x1 < x0 || y1 < y0 {
            continue;
        }
        let denom = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        if denom.abs() < 1e-8 {
            continue;
        }
        let inv = 1.0 / denom;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (dx, dy) = (x as f64 - u0, y as f64 - v0);
                let w1 = (dx * (v2 - v0) - (u2 - u0) * dy) * inv;
                let w2 = ((u1 - u0) * dy - dx * (v1 - v0)) * inv;
                let w0 = 1.0 - w1 - w2;
                if w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02 {
                    let at = y as usize * w + x as usize;
                    mask[at] = true;
                    let (pa, pb, pc) = (positions[a], positions[b], positions[c]);
                    for ch in 0..3 {
                        pos_map[at][ch] = w0 * pa[ch] as f64 + w1 * pb[ch] as f64 + w2 * pc[ch] as f64;
                    }
                }
            }
        }
    }
    (mask, pos_map)
}

/// Boundary edges of `cap_faces`, welded by quantized 3D position.
fn boundary_segments(positions: &[[f32; 3]], cap_faces: &[[usize; 3]]) -> Vec<(V3, V3)> {
    let mut indices: Vec<usize> = cap_faces.iter().flatten().copied().collect();
    indices.sort_unstable();
    indices.dedup();
    let mut key_to_weld: HashMap<[i64; 3], usize> = HashMap::new();
    let mut weld_of: HashMap<usize, usize> = HashMap::new();
    let mut weld_pos: Vec<V3> = Vec::new();
    for i in indices {
        let p = positions[i];
        let key = [0, 1, 2].map(|c| (p[c] as f64 * 2000.0).round_ties_even() as i64);
        let weld = *key_to_weld.entry(key).or_insert_with(|| {
            weld_pos.push([p[0] as f64, p[1] as f64, p[2] as f64]);
            weld_pos.len() - 1
        });
        weld_of.insert(i, weld);
    }
    let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
    let mut order = Vec::new();
    for &[a, b, c] in cap_faces {
        let (wa, wb, wc) = (weld_of[&a], weld_of[&b], weld_of[&c]);
        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            let count = edges.entry(key).or_insert(0);
            if *count == 0 {
                order.push(key);
            }
            *count += 1;
        }
    }
    order.into_iter().filter(|key| edges[key] == 1).map(|(u, v)| (weld_pos[u], weld_pos[v])).collect()
}

/// Pad newly painted cap pixels into the empty UV gutter so seam sampling never bleeds old colours.
fn dilate_into_gutter(atlas: &mut RgbaImage, painted: &[bool], gutter: &[bool], radius: usize) {
    let (w, h) = (atlas.width() as i64, atlas.height() as i64);
    let mut cur = painted.to_vec();
    for _ in 0..radius {
        let mut next = cur.clone();
        for (dy, dx) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let mut fills = Vec::new();
            for y in dy.max(0)..(h - (-dy).max(0)) {
                for x in dx.max(0)..(w - (-dx).max(0)) {
                    let dst = (y * w + x) as usize;
                    let src = ((y - dy) * w + (x - dx)) as usize;
                    if cur[src] && !next[dst] && gutter[dst] {
                        fills.push((dst, src));
                    }
                }
            }
            for (dst, src) in fills {
                let pixel = *atlas.get_pixel((src as i64 % w) as u32, (src as i64 / w) as u32);
                atlas.put_pixel((dst as i64 % w) as u32, (dst as i64 / w) as u32, pixel);
                next[dst] = true;
            }
        }
        cur = next;
    }
}

fn median(values: &mut [f32]) -> f32 {
    values.sort_by(f32::total_cmp);
    let n = values.len();
    if n % 2 == 1 { values[n / 2] } else { (values[n / 2 - 1] + values[n / 2]) / 2.0 }
}

/// Replace the smeared fill on unseen knife-cut cap texels with a clean shaded interior tone.
///
/// `seen_png` is the bake coverage mask; it is never changed by this pass, so Hidden Areas and
/// Fill > Hidden keep working. Seen texels are never modified. Returns `None` when nothing changed.
pub fn fill_knife_caps(glb: &[u8], seen_png: &[u8], cuts: &[Value]) -> Result<Option<Vec<u8>>, String> {
    let cuts: Vec<&Value> = cuts.iter()
        .filter(|c| c.is_object() && c.get("enabled").and_then(Value::as_bool).unwrap_or(true))
        .collect();
    if cuts.is_empty() {
        return Ok(None);
    }
    let Ok(surface) = read_surface(glb) else { return Ok(None) };
    let Some(base) = read_base_texture_png(glb).ok().flatten() else { return Ok(None) };
    let Ok(decoded) = image::load_from_memory(&base) else { return Ok(None) };
    let mut atlas = decoded.to_rgba8();
    let (w, h) = (atlas.width() as usize, atlas.height() as usize);
    let (positions, faces, uvs) = (&surface.positions, &surface.faces, &surface.uvs);
    if faces.is_empty() || positions.is_empty() || uvs.len() != positions.len() {
        return Ok(None);
    }
    let Some((levels, sw, sh)) = decode_mask_levels(seen_png) else { return Ok(None) };
    if (sw, sh) != (w, h) {
        return Ok(None);
    }
    let unseen: Vec<bool> = levels.iter().map(|&v| v == UNSEEN).collect();
    let seen: Vec<bool> = levels.iter().map(|&v| v == SEEN).collect();
    let gutter: Vec<bool> = levels.iter().map(|&v| v == GUTTER).collect();
    if !unseen.iter().any(|&v| v) || !seen.iter().any(|&v| v) {
        return Ok(None);
    }

    let p = |i: usize| -> V3 { [positions[i][0] as f64, positions[i][1] as f64, positions[i][2] as f64] };
    let mut fc = Vec::with_capacity(faces.len());
    let mut fnorm = Vec::with_capacity(faces.len());
    for &[a, b, c] in faces {
        let (p0, p1, p2) = (p(a), p(b), p(c));
        fc.push([(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0]);
        let n = cross(sub(p1, p0), sub(p2, p0));
        let len = dot(n, n).sqrt().max(1e-8);
        fnorm.push([n[0] / len, n[1] / len, n[2] / len]);
    }

    let mut total = vec![false; w * h];
    for cut in cuts {
        for (cap_idx, sides, rim_idx) in cut_cap_groups(cut, &fc, &fnorm) {
            let pick = |idx: &[usize]| -> Vec<[usize; 3]> { idx.iter().map(|&i| faces[i]).collect() };
            let (cap_mask, _) = rasterize_faces(uvs, positions, &pick(&cap_idx), w, h);
            if cap_mask.iter().zip(&unseen).filter(|(c, u)| **c && **u).count() < 16 {
                continue;
            }
            // Sample the adjacent seen exterior band around the cut for a material-matched tone.
            let mut samples: Vec<usize> = Vec::new();
            if !rim_idx.is_empty() {
                let (rim_mask, _) = rasterize_faces(uvs, positions, &pick(&rim_idx), w, h);
                samples = (0..w * h).filter(|&i| rim_mask[i] && seen[i]).collect();
            }
            if samples.len() < 32 {
                samples = (0..w * h).filter(|&i| seen[i]).collect();
            }
            let mut base_rgb = [0f32; 3];
            for (channel, slot) in base_rgb.iter_mut().enumerate() {
                let mut values: Vec<f32> = samples.iter()
                    .map(|&i| atlas.as_raw()[i * 4 + channel] as f32).collect();
                *slot = median(&mut values);
            }
            for side in sides {
                if side.is_empty() {
                    continue;
                }
                let side_faces = pick(&side);
                let (side_mask, side_pos) = rasterize_faces(uvs, positions, &side_faces, w, h);
                let paint: Vec<usize> = (0..w * h).filter(|&i| side_mask[i] && unseen[i]).collect();
                if paint.len() < 8 {
                    continue;
                }
                let segments = boundary_segments(positions, &side_faces);
                let dist: Vec<f32> = paint.iter().map(|&i| {
                    let pt = side_pos[i];
                    let best = segments.iter().map(|&(a, b)| {
                        let ab = sub(b, a);
                        let len2 = dot(ab, ab).max(1e-12);
                        let ap = sub(pt, a);
                        let t = (dot(ap, ab) / len2).clamp(0.0, 1.0);
                        let closest = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
                        dot(closest, closest)
                    }).fold(f64::INFINITY, f64::min);
                    best.sqrt() as f32
                }).collect();
                let max_d = dist.iter().copied().fold(0.0f32, f32::max).max(1e-4);
                for (&i, &d) in paint.iter().zip(&dist) {
                    let t = if segments.is_empty() { 0.6 } else { (d / max_d).clamp(0.0, 1.0) };
                    // The outer ~14% rim keeps a subtle warm bevel (~0.76x), easing into a clean
                    // ambient-occluded interior (~0.46x down to 0.34x toward the centre).
                    let shade = if t < 0.14 {
                        0.76 - 0.12 * (t / 0.14)
                    } else {
                        0.46 - 0.12 * ((t - 0.14) / 0.86).clamp(0.0, 1.0)
                    };
                    let pixel = atlas.get_pixel_mut((i % w) as u32, (i / w) as u32);
                    for channel in 0..3 {
                        pixel.0[channel] = (base_rgb[channel] * shade).round_ties_even().clamp(0.0, 255.0) as u8;
                    }
                    total[i] = true;
                }
            }
        }
    }
    if !total.iter().any(|&v| v) {
        return Ok(None);
    }
    dilate_into_gutter(&mut atlas, &total, &gutter, 2);
    let mut png = Cursor::new(Vec::new());
    atlas.write_to(&mut png, ImageFormat::Png).map_err(|e| e.to_string())?;
    apply_glb_edits(glb, Some(&png.into_inner()), None, None).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{read_glb_bytes, write_glb_bytes, MeshData};
    use image::{GrayImage, Luma, Rgba};
    use serde_json::json;

    fn png(image: &image::DynamicImage) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn unseen_cut_cap_is_shaded_and_seen_texels_stay() {
        let positions = vec![
            [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
            [-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
        ];
        let uvs = vec![
            [0.05, 0.05], [0.45, 0.05], [0.45, 0.45], [0.05, 0.45],
            [0.55, 0.55], [0.95, 0.55], [0.95, 0.95], [0.55, 0.95],
        ];
        let mut atlas = RgbaImage::from_pixel(64, 64, Rgba([0, 0, 0, 255]));
        for y in 0..32 { for x in 0..32 { atlas.put_pixel(x, y, Rgba([120, 125, 130, 255])); } }
        for y in 32..64 { for x in 32..64 { atlas.put_pixel(x, y, Rgba([180, 100, 50, 255])); } }
        let mesh = MeshData {
            positions, normals: Vec::new(), uvs, indices: vec![0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7],
            texture_png: Some(png(&image::DynamicImage::ImageRgba8(atlas))), alpha_cutout: false,
        };
        let glb = write_glb_bytes(&mesh).unwrap();
        let mut seen = GrayImage::from_pixel(64, 64, Luma([GUTTER]));
        for y in 4..28 { for x in 4..28 { seen.put_pixel(x, y, Luma([UNSEEN])); } }
        for y in 36..60 { for x in 36..60 { seen.put_pixel(x, y, Luma([SEEN])); } }
        let cut = json!({"eye": [-3.0, 0.5, 0.0], "r0": [1.0, 0.0, -0.25], "r1": [1.0, 0.0, 0.25],
            "dmin": 2.0, "dmax": 4.0, "gap": 0.012, "enabled": true});
        let out = fill_knife_caps(&glb, &png(&image::DynamicImage::ImageLuma8(seen)), &[cut]).unwrap()
            .expect("the cap is filled");
        let atlas = image::load_from_memory(&read_base_texture_png(&out).unwrap().unwrap()).unwrap().to_rgba8();
        assert_eq!(atlas.get_pixel(48, 48).0[..3], [180, 100, 50]);
        let centre = atlas.get_pixel(16, 16).0;
        assert!(centre[0] < 100 && centre[0] > centre[2] + 20, "{centre:?}");
        assert!(atlas.get_pixel(5, 16).0[0] > centre[0]);
        let _ = read_glb_bytes(&out).unwrap();
    }
}
