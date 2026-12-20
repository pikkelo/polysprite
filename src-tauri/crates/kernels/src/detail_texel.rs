//! Detail Brush (triangle density) and Texel Density (per-chart UV scaling + atlas remapping).

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;

use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde_json::{json, Value};

use super::glb_io::{read_glb_bytes, write_glb_bytes};
use super::glb_patch::{read_base_texture_png, read_surface, GlbSurface};
use super::uv_unwrap::{unwrap_mesh_uvs_weighted, ChartRect, ReservedChart};

pub const DETAIL_LOG2_LIMIT: f64 = 2.0; // 0.25x .. 4x
pub const TEXEL_LOG2_LIMIT: f64 = 3.0;  // 1/8x .. 8x
pub type Stamp = [f64; 6]; // [x, y, z, radius, strength, stroke]

// --------------------------------------------------------------------------------------
// Per-vertex log2 weights -> detail QEM weights & texel face weights
// --------------------------------------------------------------------------------------

#[inline]
fn falloff(d2: f64, r2: f64) -> f64 {
    if d2 >= r2 || r2 <= 0.0 {
        return 0.0;
    }
    let t = (1.0 - d2 / r2).clamp(0.0, 1.0);
    t * t
}

/// Per-vertex unclamped log2 weight (`detailweights.stamps_to_log2`), accelerated by a 3D cell grid.
pub fn stamps_to_log2(vertices: &[[f32; 3]], stamps: &[Stamp]) -> Vec<f64> {
    let nv = vertices.len();
    let mut out = vec![0.0f64; nv];
    if nv == 0 || stamps.is_empty() {
        return out;
    }

    // Build spatial hash grid keyed on cell size ~= median/max stamp radius
    let mut max_r = 0.01f64;
    for s in stamps {
        if s[3] > max_r {
            max_r = s[3];
        }
    }
    let cell = (max_r * 0.5).max(0.02);
    let inv_cell = 1.0 / cell;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(nv / 4 + 16);
    for (vi, p) in vertices.iter().enumerate() {
        let cx = (p[0] as f64 * inv_cell).floor() as i32;
        let cy = (p[1] as f64 * inv_cell).floor() as i32;
        let cz = (p[2] as f64 * inv_cell).floor() as i32;
        grid.entry((cx, cy, cz)).or_default().push(vi);
    }

    let mut by_stroke: HashMap<i64, Vec<&Stamp>> = HashMap::new();
    for s in stamps {
        by_stroke.entry(s[5] as i64).or_default().push(s);
    }

    let mut scratch = vec![0.0f64; nv];
    let mut touched_flag = vec![false; nv];
    let mut touched_list: Vec<usize> = Vec::new();

    // Strokes in ascending id order, so per-vertex sums do not depend on the hash seed.
    let mut stroke_ids: Vec<i64> = by_stroke.keys().copied().collect();
    stroke_ids.sort_unstable();
    for sid in &stroke_ids {
        let rows = &by_stroke[sid];
        touched_list.clear();
        for s in rows {
            let (sx, sy, sz, r, strength) = (s[0], s[1], s[2], s[3], s[4]);
            let r2 = r * r;
            let x0 = ((sx - r) * inv_cell).floor() as i32;
            let x1 = ((sx + r) * inv_cell).floor() as i32;
            let y0 = ((sy - r) * inv_cell).floor() as i32;
            let y1 = ((sy + r) * inv_cell).floor() as i32;
            let z0 = ((sz - r) * inv_cell).floor() as i32;
            let z1 = ((sz + r) * inv_cell).floor() as i32;
            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    for cz in z0..=z1 {
                        if let Some(bucket) = grid.get(&(cx, cy, cz)) {
                            for &vi in bucket {
                                let p = vertices[vi];
                                let dx = p[0] as f64 - sx;
                                let dy = p[1] as f64 - sy;
                                let dz = p[2] as f64 - sz;
                                let d2 = dx * dx + dy * dy + dz * dz;
                                if d2 < r2 {
                                    let f = falloff(d2, r2) * strength;
                                    if f.abs() > scratch[vi].abs() {
                                        scratch[vi] = f;
                                        if !touched_flag[vi] {
                                            touched_flag[vi] = true;
                                            touched_list.push(vi);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for &vi in &touched_list {
            out[vi] += scratch[vi];
            scratch[vi] = 0.0;
            touched_flag[vi] = false;
        }
    }
    out
}

/// Per-vertex QEM detail weights in `[0.25, 4.0]`, or `None` when no stamp touches the mesh.
pub fn detail_stamps_to_weights(vertices: &[[f32; 3]], stamps: &[Stamp]) -> Option<Vec<f32>> {
    if stamps.is_empty() || vertices.is_empty() {
        return None;
    }
    let lg = stamps_to_log2(vertices, stamps);
    if !lg.iter().any(|&v| v.abs() > 1e-9) {
        return None;
    }
    Some(
        lg.into_iter()
            .map(|v| v.clamp(-DETAIL_LOG2_LIMIT, DETAIL_LOG2_LIMIT).exp2() as f32)
            .collect(),
    )
}

/// Per-face texel-density weights in `[0.125, 8.0]`, or `None` when no stamp touches the mesh.
pub fn texel_face_weights(
    vertices: &[[f32; 3]],
    faces: &[[usize; 3]],
    stamps: &[Stamp],
) -> Option<Vec<f32>> {
    if stamps.is_empty() || vertices.is_empty() || faces.is_empty() {
        return None;
    }
    let lg: Vec<f64> = stamps_to_log2(vertices, stamps)
        .into_iter()
        .map(|v| v.clamp(-TEXEL_LOG2_LIMIT, TEXEL_LOG2_LIMIT))
        .collect();
    if !lg.iter().any(|&v| v.abs() > 1e-9) {
        return None;
    }
    let mut out = Vec::with_capacity(faces.len());
    for &[a, b, c] in faces {
        let m = (lg.get(a).copied().unwrap_or(0.0)
            + lg.get(b).copied().unwrap_or(0.0)
            + lg.get(c).copied().unwrap_or(0.0))
            / 3.0;
        out.push(m.exp2() as f32);
    }
    Some(out)
}

// --------------------------------------------------------------------------------------
// Old atlas -> new atlas UV remapping (same triangles, two UV layouts)
// --------------------------------------------------------------------------------------

/// Rasterize glTF UV faces to a `H x W` face-id buffer (`-1` = gutter).
/// Uses a conservative pass (1 px margin around edges so seams never have holes) + strict center pass.
pub fn rasterize_uv_faces(uvs: &[[f32; 2]], faces: &[[usize; 3]], w: usize, h: usize) -> Vec<i32> {
    let mut fid = vec![-1i32; w * h];
    if w == 0 || h == 0 || faces.is_empty() {
        return fid;
    }
    let wf = w as f64;
    let hf = h as f64;

    // Conservative pass: expand bbox by 1 px and accept texels within 0.75 px of triangle
    for (fi, &[a, b, c]) in faces.iter().enumerate() {
        if a >= uvs.len() || b >= uvs.len() || c >= uvs.len() {
            continue;
        }
        let (x0, y0) = (uvs[a][0] as f64 * wf - 0.5, uvs[a][1] as f64 * hf - 0.5);
        let (x1, y1) = (uvs[b][0] as f64 * wf - 0.5, uvs[b][1] as f64 * hf - 0.5);
        let (x2, y2) = (uvs[c][0] as f64 * wf - 0.5, uvs[c][1] as f64 * hf - 0.5);
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
            continue;
        }
        let den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if den.abs() < 1e-12 {
            continue;
        }
        let xmin = (x0.min(x1).min(x2).floor() as isize - 1).max(0) as usize;
        let xmax = (x0.max(x1).max(x2).ceil() as isize + 1).min(w as isize - 1);
        let ymin = (y0.min(y1).min(y2).floor() as isize - 1).max(0) as usize;
        let ymax = (y0.max(y1).max(y2).ceil() as isize + 1).min(h as isize - 1);
        if xmax < xmin as isize || ymax < ymin as isize {
            continue;
        }
        let inv_den = 1.0 / den;
        let edge_tol = 0.75 / den.abs().sqrt().max(1.0);
        for gy in ymin..=(ymax as usize) {
            let fy = gy as f64;
            for gx in xmin..=(xmax as usize) {
                let fx = gx as f64;
                let w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * inv_den;
                let w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * inv_den;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -edge_tol && w1 >= -edge_tol && w2 >= -edge_tol {
                    fid[gy * w + gx] = fi as i32;
                }
            }
        }
    }

    // Strict pass: texel centers strictly inside a triangle always win
    for (fi, &[a, b, c]) in faces.iter().enumerate() {
        if a >= uvs.len() || b >= uvs.len() || c >= uvs.len() {
            continue;
        }
        let (x0, y0) = (uvs[a][0] as f64 * wf - 0.5, uvs[a][1] as f64 * hf - 0.5);
        let (x1, y1) = (uvs[b][0] as f64 * wf - 0.5, uvs[b][1] as f64 * hf - 0.5);
        let (x2, y2) = (uvs[c][0] as f64 * wf - 0.5, uvs[c][1] as f64 * hf - 0.5);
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
                if w0 >= -1e-7 && w1 >= -1e-7 && w2 >= -1e-7 {
                    fid[gy * w + gx] = fi as i32;
                }
            }
        }
    }
    fid
}

/// Match each face of `new_surf` to the same 3D triangle in `old_surf` by centroid & corner order
/// (`texeldensity.match_faces`). Returns `[old_v0, old_v1, old_v2]` or `[-1, -1, -1]`.
pub fn match_faces(old_surf: &GlbSurface, new_surf: &GlbSurface) -> Vec<[i64; 3]> {
    let nf_new = new_surf.faces.len();
    let mut out = vec![[-1i64; 3]; nf_new];
    if old_surf.faces.is_empty() || nf_new == 0 {
        return out;
    }
    let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &old_surf.positions {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a] as f64);
            mx[a] = mx[a].max(p[a] as f64);
        }
    }
    let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2))
        .sqrt()
        .max(1e-9);
    let tol = 1e-4 * diag;
    let tol2 = tol * tol;
    let cell = (tol * 2.0).max(1e-6);
    let inv_cell = 1.0 / cell;

    let centroid = |pos: &[[f32; 3]], f: [usize; 3]| -> [f64; 3] {
        [
            (pos[f[0]][0] as f64 + pos[f[1]][0] as f64 + pos[f[2]][0] as f64) / 3.0,
            (pos[f[0]][1] as f64 + pos[f[1]][1] as f64 + pos[f[2]][1] as f64) / 3.0,
            (pos[f[0]][2] as f64 + pos[f[1]][2] as f64 + pos[f[2]][2] as f64) / 3.0,
        ]
    };

    let mut old_cens = Vec::with_capacity(old_surf.faces.len());
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(old_surf.faces.len());
    for (fi, &f) in old_surf.faces.iter().enumerate() {
        let c = centroid(&old_surf.positions, f);
        old_cens.push(c);
        let key = (
            (c[0] * inv_cell).floor() as i64,
            (c[1] * inv_cell).floor() as i64,
            (c[2] * inv_cell).floor() as i64,
        );
        grid.entry(key).or_default().push(fi);
    }

    for (nfi, &nf) in new_surf.faces.iter().enumerate() {
        let c = centroid(&new_surf.positions, nf);
        let cx = (c[0] * inv_cell).floor() as i64;
        let cy = (c[1] * inv_cell).floor() as i64;
        let cz = (c[2] * inv_cell).floor() as i64;
        let mut best_fi = None;
        let mut best_d2 = tol2;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &ofi in bucket {
                            let oc = old_cens[ofi];
                            let d2 = (oc[0] - c[0]).powi(2)
                                + (oc[1] - c[1]).powi(2)
                                + (oc[2] - c[2]).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_fi = Some(ofi);
                            }
                        }
                    }
                }
            }
        }
        if let Some(ofi) = best_fi {
            let of = old_surf.faces[ofi];
            for k in 0..3 {
                let q = new_surf.positions[nf[k]];
                let mut bk = 0usize;
                let mut bd = f64::INFINITY;
                for m in 0..3 {
                    let op = old_surf.positions[of[m]];
                    let d = (op[0] as f64 - q[0] as f64).powi(2)
                        + (op[1] as f64 - q[1] as f64).powi(2)
                        + (op[2] as f64 - q[2] as f64).powi(2);
                    if d < bd {
                        bd = d;
                        bk = m;
                    }
                }
                out[nfi][k] = of[bk] as i64;
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct TexelMap {
    pub w: usize,
    pub h: usize,
    pub valid: Vec<bool>,
    pub surface_match: Vec<bool>,
    pub map_x: Vec<f32>,
    pub map_y: Vec<f32>,
    pub faces: Vec<i32>,
}

// --------------------------------------------------------------------------------------
// 3D closest-surface BVH fallback (when topology changed: knife cut, re-decimation, sculpt)
// --------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BvhTri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    normal: [f32; 3],
    uv: [[f32; 2]; 3],
    mn: [f32; 3],
    mx: [f32; 3],
    cen: [f32; 3],
}

struct BvhNode {
    mn: [f32; 3],
    mx: [f32; 3],
    // Leaf when count > 0 (tris[start..start + count]); internal when count == 0 (left = start, right = left + 1).
    start: u32,
    count: u32,
}

struct SurfaceBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
    diag: f32,
}

#[inline]
fn dot3(u: [f32; 3], v: [f32; 3]) -> f32 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
fn sub3(u: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    [u[0] - v[0], u[1] - v[1], u[2] - v[2]]
}

#[inline]
fn face_unit_normal(pos: &[[f32; 3]], f: [usize; 3]) -> [f32; 3] {
    let a = pos[f[0]];
    let b = pos[f[1]];
    let c = pos[f[2]];
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let n = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 1e-12 {
        [n[0] / len, n[1] / len, n[2] / len]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Closest point on triangle `(a, b, c)` to `p` (Ericson, Real-Time Collision Detection §5.1.5).
/// Returns `(dist_sq, [b0, b1, b2])`.
#[inline]
fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dot3(ap, ap), [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dot3(bp, bp), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        let q = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        let pq = sub3(p, q);
        return (dot3(pq, pq), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dot3(cp, cp), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        let q = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        let pq = sub3(p, q);
        return (dot3(pq, pq), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = ((d4 - d3) + (d5 - d6)).max(1e-20);
        let w = (d4 - d3) / denom;
        let q = [
            b[0] + (c[0] - b[0]) * w,
            b[1] + (c[1] - b[1]) * w,
            b[2] + (c[2] - b[2]) * w,
        ];
        let pq = sub3(p, q);
        return (dot3(pq, pq), [0.0, 1.0 - w, w]);
    }
    let denom = (va + vb + vc).max(1e-20);
    let v = vb / denom;
    let w = vc / denom;
    let u = 1.0 - v - w;
    let q = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let pq = sub3(p, q);
    (dot3(pq, pq), [u, v, w])
}

#[inline]
fn aabb_dist_sq(p: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for a in 0..3 {
        if p[a] < mn[a] {
            let d = mn[a] - p[a];
            d2 += d * d;
        } else if p[a] > mx[a] {
            let d = p[a] - mx[a];
            d2 += d * d;
        }
    }
    d2
}

impl SurfaceBvh {
    fn build(surf: &GlbSurface) -> Option<Self> {
        let mut tris = Vec::with_capacity(surf.faces.len());
        let mut gmn = [f32::INFINITY; 3];
        let mut gmx = [f32::NEG_INFINITY; 3];
        for &f in &surf.faces {
            if f[0] >= surf.positions.len()
                || f[1] >= surf.positions.len()
                || f[2] >= surf.positions.len()
                || f[0] >= surf.uvs.len()
                || f[1] >= surf.uvs.len()
                || f[2] >= surf.uvs.len()
            {
                continue;
            }
            let a = surf.positions[f[0]];
            let b = surf.positions[f[1]];
            let c = surf.positions[f[2]];
            let mn = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])];
            let mx = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])];
            for k in 0..3 {
                gmn[k] = gmn[k].min(mn[k]);
                gmx[k] = gmx[k].max(mx[k]);
            }
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            tris.push(BvhTri {
                a,
                b,
                c,
                normal: face_unit_normal(&surf.positions, f),
                uv: [surf.uvs[f[0]], surf.uvs[f[1]], surf.uvs[f[2]]],
                mn,
                mx,
                cen,
            });
        }
        if tris.is_empty() {
            return None;
        }
        let diag = ((gmx[0] - gmn[0]).powi(2) + (gmx[1] - gmn[1]).powi(2) + (gmx[2] - gmn[2]).powi(2))
            .sqrt()
            .max(1e-6);
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        nodes.push(BvhNode { mn: gmn, mx: gmx, start: 0, count: 0 });
        let n_tris = tris.len();
        Self::build_node(&mut tris, &mut nodes, 0, 0, n_tris);
        Some(Self { tris, nodes, diag })
    }

    fn build_node(tris: &mut [BvhTri], nodes: &mut Vec<BvhNode>, node_idx: usize, start: usize, end: usize) {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        let mut cmn = [f32::INFINITY; 3];
        let mut cmx = [f32::NEG_INFINITY; 3];
        for t in &tris[start..end] {
            for k in 0..3 {
                mn[k] = mn[k].min(t.mn[k]);
                mx[k] = mx[k].max(t.mx[k]);
                cmn[k] = cmn[k].min(t.cen[k]);
                cmx[k] = cmx[k].max(t.cen[k]);
            }
        }
        nodes[node_idx].mn = mn;
        nodes[node_idx].mx = mx;
        let count = end - start;
        if count <= 4 {
            nodes[node_idx].start = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }
        let ext = [cmx[0] - cmn[0], cmx[1] - cmn[1], cmx[2] - cmn[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid_val = 0.5 * (cmn[axis] + cmx[axis]);
        let mut i = start;
        let mut j = end;
        while i < j {
            if tris[i].cen[axis] < mid_val {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
            }
        }
        let mid = if i == start || i == end { (start + end) / 2 } else { i };
        let left_idx = nodes.len();
        nodes.push(BvhNode { mn: [0.0; 3], mx: [0.0; 3], start: 0, count: 0 });
        nodes.push(BvhNode { mn: [0.0; 3], mx: [0.0; 3], start: 0, count: 0 });
        nodes[node_idx].start = left_idx as u32;
        nodes[node_idx].count = 0;
        Self::build_node(tris, nodes, left_idx, start, mid);
        Self::build_node(tris, nodes, left_idx + 1, mid, end);
    }

    /// Closest UV on `old_surf` for 3D point `p` with face normal `nn`.
    /// Prefers front-facing triangles (`dot(nn, old_n) >= 0.15`) within `best_any + aligned_slack`.
    /// Returns `(u, v, aligned_hit, dist)`.
    fn closest_uv(&self, p: [f32; 3], nn: [f32; 3], aligned_slack: f32) -> (f32, f32, bool, f32) {
        let mut best_aligned_d2 = f32::INFINITY;
        let mut best_aligned_uv = [0.0f32; 2];
        let mut best_any_d2 = f32::INFINITY;
        let mut best_any_uv = [0.0f32; 2];

        let mut stack = [(0usize, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, aabb_dist_sq(p, self.nodes[0].mn, self.nodes[0].mx));

        while sp > 0 {
            sp -= 1;
            let (ni, nd2) = stack[sp];
            let cap = if best_any_d2.is_finite() {
                let d = best_any_d2.sqrt() + aligned_slack;
                (d * d).min(best_aligned_d2)
            } else {
                best_aligned_d2
            };
            if nd2 >= cap {
                continue;
            }
            let node = &self.nodes[ni];
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for t in &self.tris[s..e] {
                    let (d2, b) = closest_point_on_triangle(p, t.a, t.b, t.c);
                    let need_any = d2 < best_any_d2;
                    let aligned = dot3(nn, t.normal) >= 0.15;
                    let need_aligned = aligned && d2 < best_aligned_d2;
                    if need_any || need_aligned {
                        let u = b[0] * t.uv[0][0] + b[1] * t.uv[1][0] + b[2] * t.uv[2][0];
                        let v = b[0] * t.uv[0][1] + b[1] * t.uv[1][1] + b[2] * t.uv[2][1];
                        if need_any {
                            best_any_d2 = d2;
                            best_any_uv = [u, v];
                        }
                        if need_aligned {
                            best_aligned_d2 = d2;
                            best_aligned_uv = [u, v];
                        }
                    }
                }
            } else {
                let l = node.start as usize;
                let r = l + 1;
                let dl = aabb_dist_sq(p, self.nodes[l].mn, self.nodes[l].mx);
                let dr = aabb_dist_sq(p, self.nodes[r].mn, self.nodes[r].mx);
                // Push farther child first so the closer child pops next.
                if dl <= dr {
                    if dr < cap && sp < stack.len() {
                        stack[sp] = (r, dr);
                        sp += 1;
                    }
                    if dl < cap && sp < stack.len() {
                        stack[sp] = (l, dl);
                        sp += 1;
                    }
                } else {
                    if dl < cap && sp < stack.len() {
                        stack[sp] = (l, dl);
                        sp += 1;
                    }
                    if dr < cap && sp < stack.len() {
                        stack[sp] = (r, dr);
                        sp += 1;
                    }
                }
            }
        }

        if best_aligned_d2.is_finite() {
            let aligned_d = best_aligned_d2.sqrt();
            if !best_any_d2.is_finite() || aligned_d <= best_any_d2.sqrt() + aligned_slack {
                return (best_aligned_uv[0], best_aligned_uv[1], true, aligned_d);
            }
        }
        (best_any_uv[0], best_any_uv[1], false, best_any_d2.sqrt())
    }
}

/// Build old-atlas coordinate lookup for every texel of the new `(w x h)` atlas (`texeldensity.texel_map`).
/// Uses exact triangle correspondence when triangles match, and falls back to normal-aware 3D closest-surface
/// projection (BVH) for faces whose triangulation changed (e.g. after a knife cut or re-decimation).
pub fn build_texel_map(
    old_surf: &GlbSurface,
    new_surf: &GlbSurface,
    w: usize,
    h: usize,
    old_w: usize,
    old_h: usize,
) -> TexelMap {
    let corr = match_faces(old_surf, new_surf);
    let mut fid = rasterize_uv_faces(&new_surf.uvs, &new_surf.faces, w, h);
    let n = w * h;
    let mut valid = vec![false; n];
    let mut surface_match = vec![false; n];
    let mut map_x = vec![0.0f32; n];
    let mut map_y = vec![0.0f32; n];

    let wf = w as f64;
    let hf = h as f64;
    let owf = old_w as f64;
    let ohf = old_h as f64;

    let has_unmatched = corr.iter().any(|c| c[0] < 0);
    let bvh = if has_unmatched { SurfaceBvh::build(old_surf) } else { None };
    let new_normals: Vec<[f32; 3]> = if bvh.is_some() {
        new_surf
            .faces
            .iter()
            .map(|&f| {
                if f[0] < new_surf.positions.len()
                    && f[1] < new_surf.positions.len()
                    && f[2] < new_surf.positions.len()
                {
                    face_unit_normal(&new_surf.positions, f)
                } else {
                    [0.0, 0.0, 0.0]
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let fill_range = |start: usize,
                      fid_s: &mut [i32],
                      val_s: &mut [bool],
                      sm_s: &mut [bool],
                      mx_s: &mut [f32],
                      my_s: &mut [f32]| {
        let aligned_slack = bvh.as_ref().map(|b| 0.025 * b.diag).unwrap_or(0.0);
        let surf_tol = bvh.as_ref().map(|b| 0.025 * b.diag).unwrap_or(0.0);
        for local in 0..fid_s.len() {
            let f = fid_s[local];
            if f < 0 {
                continue;
            }
            let fi = f as usize;
            let matched = corr[fi][0] >= 0;
            if !matched && bvh.is_none() {
                fid_s[local] = -1;
                continue;
            }
            let i = start + local;
            let nf = new_surf.faces[fi];
            let a = new_surf.uvs[nf[0]];
            let b = new_surf.uvs[nf[1]];
            let c = new_surf.uvs[nf[2]];
            let px = ((i % w) as f64 + 0.5) / wf;
            let py = ((i / w) as f64 + 0.5) / hf;
            let v0 = [b[0] as f64 - a[0] as f64, b[1] as f64 - a[1] as f64];
            let v1 = [c[0] as f64 - a[0] as f64, c[1] as f64 - a[1] as f64];
            let v2 = [px - a[0] as f64, py - a[1] as f64];
            let d00 = v0[0] * v0[0] + v0[1] * v0[1];
            let d01 = v0[0] * v1[0] + v0[1] * v1[1];
            let d11 = v1[0] * v1[0] + v1[1] * v1[1];
            let d20 = v2[0] * v0[0] + v2[1] * v0[1];
            let d21 = v2[0] * v1[0] + v2[1] * v1[1];
            let den = d00 * d11 - d01 * d01;
            let den = if den.abs() < 1e-30 { 1e-30 } else { den };
            let l1 = (d11 * d20 - d01 * d21) / den;
            let l2 = (d00 * d21 - d01 * d20) / den;
            let mut b0 = (1.0 - l1 - l2).max(0.0);
            let mut b1 = l1.max(0.0);
            let mut b2 = l2.max(0.0);
            let bs = (b0 + b1 + b2).max(1e-12);
            b0 /= bs;
            b1 /= bs;
            b2 /= bs;

            if matched {
                let oa = old_surf.uvs[corr[fi][0] as usize];
                let ob = old_surf.uvs[corr[fi][1] as usize];
                let oc = old_surf.uvs[corr[fi][2] as usize];
                let su = b0 * oa[0] as f64 + b1 * ob[0] as f64 + b2 * oc[0] as f64;
                let sv = b0 * oa[1] as f64 + b1 * ob[1] as f64 + b2 * oc[1] as f64;
                mx_s[local] = (su * owf - 0.5) as f32;
                my_s[local] = (sv * ohf - 0.5) as f32;
                val_s[local] = true;
                sm_s[local] = true;
            } else if let Some(ref tree) = bvh {
                let p0 = new_surf.positions[nf[0]];
                let p1 = new_surf.positions[nf[1]];
                let p2 = new_surf.positions[nf[2]];
                let p = [
                    (b0 * p0[0] as f64 + b1 * p1[0] as f64 + b2 * p2[0] as f64) as f32,
                    (b0 * p0[1] as f64 + b1 * p1[1] as f64 + b2 * p2[1] as f64) as f32,
                    (b0 * p0[2] as f64 + b1 * p1[2] as f64 + b2 * p2[2] as f64) as f32,
                ];
                let (su, sv, aligned_hit, dist) = tree.closest_uv(p, new_normals[fi], aligned_slack);
                mx_s[local] = (su as f64 * owf - 0.5) as f32;
                my_s[local] = (sv as f64 * ohf - 0.5) as f32;
                val_s[local] = true;
                sm_s[local] = aligned_hit && dist <= surf_tol;
            }
        }
    };

    if bvh.is_some() && n >= 4096 {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(4);
        let chunk = (n + threads - 1) / threads;
        std::thread::scope(|s| {
            let mut fid_rest = fid.as_mut_slice();
            let mut val_rest = valid.as_mut_slice();
            let mut sm_rest = surface_match.as_mut_slice();
            let mut mx_rest = map_x.as_mut_slice();
            let mut my_rest = map_y.as_mut_slice();
            let mut off = 0usize;
            while !fid_rest.is_empty() {
                let take = chunk.min(fid_rest.len());
                let (fc, fr) = fid_rest.split_at_mut(take);
                let (vc, vr) = val_rest.split_at_mut(take);
                let (sc, sr) = sm_rest.split_at_mut(take);
                let (xc, xr) = mx_rest.split_at_mut(take);
                let (yc, yr) = my_rest.split_at_mut(take);
                fid_rest = fr;
                val_rest = vr;
                sm_rest = sr;
                mx_rest = xr;
                my_rest = yr;
                let start = off;
                off += take;
                let fill_ref = &fill_range;
                s.spawn(move || fill_ref(start, fc, vc, sc, xc, yc));
            }
        });
    } else {
        fill_range(0, &mut fid, &mut valid, &mut surface_match, &mut map_x, &mut map_y);
    }

    // Fill gutters from nearest valid texel via multi-source BFS (fast exact Voronoi approximation)
    let mut filled = valid.clone();
    let mut q = VecDeque::new();
    for i in 0..n {
        if valid[i] {
            q.push_back(i);
        }
    }
    if !q.is_empty() && q.len() < n {
        while let Some(cur) = q.pop_front() {
            let cx = (cur % w) as isize;
            let cy = (cur / w) as isize;
            for (dy, dx) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
                let nx = cx + dx;
                let ny = cy + dy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let ni = ny as usize * w + nx as usize;
                    if !filled[ni] {
                        filled[ni] = true;
                        map_x[ni] = map_x[cur];
                        map_y[ni] = map_y[cur];
                        q.push_back(ni);
                    }
                }
            }
        }
    }

    TexelMap {
        w,
        h,
        valid,
        surface_match,
        map_x,
        map_y,
        faces: fid,
    }
}

pub fn remap_rgb_bilinear(old_img: &RgbImage, tmap: &TexelMap) -> RgbImage {
    let (ow, oh) = (old_img.width() as isize, old_img.height() as isize);
    let mut out = RgbImage::new(tmap.w as u32, tmap.h as u32);
    if ow == 0 || oh == 0 {
        return out;
    }
    let raw = old_img.as_raw();
    let owu = ow as usize;
    let sample = |x: isize, y: isize| -> [f32; 3] {
        let cx = x.clamp(0, ow - 1) as usize;
        let cy = y.clamp(0, oh - 1) as usize;
        let o = (cy * owu + cx) * 3;
        [raw[o] as f32, raw[o + 1] as f32, raw[o + 2] as f32]
    };
    for y in 0..tmap.h {
        for x in 0..tmap.w {
            let i = y * tmap.w + x;
            let fx = tmap.map_x[i];
            let fy = tmap.map_y[i];
            let x0 = fx.floor() as isize;
            let y0 = fy.floor() as isize;
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let c00 = sample(x0, y0);
            let c10 = sample(x0 + 1, y0);
            let c01 = sample(x0, y0 + 1);
            let c11 = sample(x0 + 1, y0 + 1);
            let mut rgb = [0u8; 3];
            for k in 0..3 {
                let top = c00[k] * (1.0 - tx) + c10[k] * tx;
                let bot = c01[k] * (1.0 - tx) + c11[k] * tx;
                rgb[k] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x as u32, y as u32, Rgb(rgb));
        }
    }
    out
}

pub fn remap_u8_nearest(old: &[u8], old_w: usize, old_h: usize, tmap: &TexelMap) -> Vec<u8> {
    let mut out = vec![0u8; tmap.w * tmap.h];
    if old_w == 0 || old_h == 0 || old.len() < old_w * old_h {
        return out;
    }
    for i in 0..out.len() {
        let sx = (tmap.map_x[i].round() as isize).clamp(0, old_w as isize - 1) as usize;
        let sy = (tmap.map_y[i].round() as isize).clamp(0, old_h as isize - 1) as usize;
        out[i] = old[sy * old_w + sx];
    }
    out
}

pub fn region_texels(surf: &GlbSurface, w: usize, h: usize, face_mask: &[bool]) -> usize {
    let fid = rasterize_uv_faces(&surf.uvs, &surf.faces, w, h);
    fid.into_iter()
        .filter(|&f| f >= 0 && face_mask.get(f as usize).copied().unwrap_or(false))
        .count()
}

/// Re-layout `lp_glb_bytes` with `stamps` and reserved `charts` (same triangles, new UVs), returning
/// `(new_lp_glb, new_surf, one ChartRect per chart)`.
pub fn relayout_lp_glb(
    lp_glb_bytes: &[u8],
    stamps: &[Stamp],
    mode: &str,
    charts: &[ReservedChart],
) -> Result<(Vec<u8>, GlbSurface, Vec<ChartRect>), String> {
    let mesh = read_glb_bytes(lp_glb_bytes)?;
    let faces: Vec<[usize; 3]> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect();
    let fw = texel_face_weights(&mesh.positions, &faces, stamps);
    let (unwrapped, rects) = unwrap_mesh_uvs_weighted(&mesh, mode, fw.as_deref(), charts)?;
    let glb = write_glb_bytes(&unwrapped)?;
    let surf = read_surface(&glb)?;
    Ok((glb, surf, rects))
}

/// Chart rects as JSON: `[{"rect": [u0, v0, u1, v1] or null, "faces": n}]`.
pub fn chart_rects_json(rects: &[ChartRect]) -> Value {
    Value::Array(rects.iter().map(|r| json!({"rect": r.rect, "faces": r.faces})).collect())
}

/// Apply texture density's first step (`/texture/apply-density`): `lp.glb` re-laid out on the same
/// triangles (`relayout_lp_glb`), and how many atlas texels (at `atlas_px` square) the "more" (weight
/// > 1.41) and "less" (< 0.71) detail regions get after, and before when `old_surf` (the old bake's
/// surface) is given. With reserved `charts`, stats also has `"charts"` (`chart_rects_json`, one per
/// chart in order). Returns (new lp.glb bytes, stats); stats is `{}` without stamps and charts.
pub fn relayout_with_stats(
    old_lp_glb: &[u8],
    stamps: &[Stamp],
    uv_layout: &str,
    atlas_px: usize,
    old_surf: Option<&GlbSurface>,
    charts: &[ReservedChart],
) -> Result<(Vec<u8>, Value), String> {
    let (new_lp_bytes, new_surf, rects) = relayout_lp_glb(old_lp_glb, stamps, uv_layout, charts)?;
    let mut stats = serde_json::Map::new();
    if !charts.is_empty() {
        stats.insert("charts".into(), chart_rects_json(&rects));
    }
    if let Some(nw) = texel_face_weights(&new_surf.positions, &new_surf.faces, stamps) {
        let more_m: Vec<bool> = nw.iter().map(|&w| w > 1.41).collect();
        let less_m: Vec<bool> = nw.iter().map(|&w| w < 0.71).collect();
        stats.insert("atlas_px".into(), json!(atlas_px));
        stats.insert("more_after".into(), json!(region_texels(&new_surf, atlas_px, atlas_px, &more_m)));
        stats.insert("less_after".into(), json!(region_texels(&new_surf, atlas_px, atlas_px, &less_m)));
        if let Some(os) = old_surf {
            if let Some(ow) = texel_face_weights(&os.positions, &os.faces, stamps) {
                let om: Vec<bool> = ow.iter().map(|&w| w > 1.41).collect();
                let ol: Vec<bool> = ow.iter().map(|&w| w < 0.71).collect();
                stats.insert("more_before".into(), json!(region_texels(os, atlas_px, atlas_px, &om)));
                stats.insert("less_before".into(), json!(region_texels(os, atlas_px, atlas_px, &ol)));
            }
        }
    }
    Ok((new_lp_bytes, Value::Object(stats)))
}

/// The hidden-area mask (`hidden_fill` levels, `w` x `h`) carried from `old_surf`'s UVs onto
/// `new_surf`'s, as apply texture density remaps `bake_seen.png` with the raw bake; texels the new
/// layout doesn't cover become gutter.
pub fn remap_bake_seen(enc: &[u8], w: usize, h: usize, old_surf: &GlbSurface, new_surf: &GlbSurface) -> Vec<u8> {
    let tm = build_texel_map(old_surf, new_surf, w, h, w, h);
    let mut remapped = remap_u8_nearest(enc, w, h, &tm);
    for i in 0..remapped.len() {
        if !tm.valid[i] {
            remapped[i] = super::hidden_fill::GUTTER;
        } else if !tm.surface_match[i] {
            remapped[i] = super::hidden_fill::UNSEEN;
        }
    }
    remapped
}

/// No-views fallback: resample `old_raw_glb` onto `new_lp_glb`'s UVs (`logic_texel._remap_raw_bake`).
pub fn remap_raw_bake_glb(old_raw_glb: &[u8], new_lp_glb: &[u8]) -> Result<(Vec<u8>, TexelMap), String> {
    let old_surf = read_surface(old_raw_glb)?;
    let old_png = read_base_texture_png(old_raw_glb)?
        .ok_or_else(|| "The old texture could not be read.".to_string())?;
    let old_img = image::load_from_memory(&old_png)
        .map_err(|e| format!("decode old texture: {}", e))?
        .to_rgb8();
    let (w, h) = (old_img.width() as usize, old_img.height() as usize);
    let new_surf = read_surface(new_lp_glb)?;
    let tm = build_texel_map(&old_surf, &new_surf, w, h, w, h);
    let new_img = remap_rgb_bilinear(&old_img, &tm);
    let mut new_png = Vec::new();
    DynamicImage::ImageRgb8(new_img)
        .write_to(&mut Cursor::new(&mut new_png), ImageFormat::Png)
        .map_err(|e| format!("encode remapped atlas: {}", e))?;
    let mut new_mesh = read_glb_bytes(new_lp_glb)?;
    new_mesh.texture_png = Some(new_png);
    let glb = write_glb_bytes(&new_mesh)?;
    Ok((glb, tm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detail_and_texel_stamps_math() {
        let st = vec![
            [0.0, 0.5, 0.0, 0.2, 1.0, 0.0],
            [0.0, 0.5, 0.0, 0.2, 0.5, 0.0], // same stroke: max wins
            [0.0, 0.5, 0.0, 0.2, 1.0, 1.0],
        ];
        let verts = vec![[0.0f32, 0.5, 0.0], [5.0, 5.0, 5.0]];
        let w = detail_stamps_to_weights(&verts, &st).unwrap();
        assert!((w[0] - 4.0).abs() < 1e-4); // 2^(1+1) = 4
        assert!((w[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn remap_across_re_triangulation_preserves_colors_and_marks_cut_cap_unseen() {
        // Old mesh: single 1x1 quad at z=0 split along diagonal (0-2), red on left (x<0.5), blue on right (x>=0.5).
        let old_surf = GlbSurface {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            faces: vec![[0, 1, 2], [0, 2, 3]],
            wiggle: None,
        };
        let sz = 64usize;
        let mut old_img = RgbImage::new(sz as u32, sz as u32);
        for y in 0..sz {
            for x in 0..sz {
                let c = if x < sz / 2 { Rgb([220, 30, 30]) } else { Rgb([30, 60, 220]) };
                old_img.put_pixel(x as u32, y as u32, c);
            }
        }
        let old_seen = vec![super::super::hidden_fill::SEEN; sz * sz];

        // New mesh: completely re-triangulated along opposite diagonal (1-3) in the left half of UV,
        // plus a perpendicular interior cut-cap quad at x=0.5 extending into z=-0.4 in the right half of UV.
        let new_surf = GlbSurface {
            positions: vec![
                // Exterior re-triangulated quad (0..4)
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                // Perpendicular cut-cap quad (4..8), normal = (+1, 0, 0)
                [0.5, 0.0, 0.0], [0.5, 0.0, -0.4], [0.5, 1.0, -0.4], [0.5, 1.0, 0.0],
            ],
            uvs: vec![
                [0.02, 0.02], [0.46, 0.02], [0.46, 0.98], [0.02, 0.98],
                [0.54, 0.02], [0.98, 0.02], [0.98, 0.98], [0.54, 0.98],
            ],
            faces: vec![[0, 1, 3], [1, 2, 3], [4, 5, 6], [4, 6, 7]],
            wiggle: None,
        };
        // Sanity check: match_faces finds 0 exact matches (different diagonals + new cap).
        let corr = match_faces(&old_surf, &new_surf);
        assert!(corr.iter().all(|c| c[0] < 0));

        let tm = build_texel_map(&old_surf, &new_surf, sz, sz, sz, sz);
        let out_img = remap_rgb_bilinear(&old_img, &tm);
        // Exterior left half (u~0.13) must stay red; exterior right half (u~0.35) must stay blue.
        let p_red = *out_img.get_pixel(8, 32);
        let p_blue = *out_img.get_pixel(22, 32);
        assert!(p_red[0] > 200 && p_red[2] < 50, "expected red, got {p_red:?}");
        assert!(p_blue[2] > 200 && p_blue[0] < 50, "expected blue, got {p_blue:?}");

        let out_seen = remap_bake_seen(&old_seen, sz, sz, &old_surf, &new_surf);
        assert_eq!(out_seen[32 * sz + 8], super::super::hidden_fill::SEEN);
        assert_eq!(out_seen[32 * sz + 22], super::super::hidden_fill::SEEN);
        // Interior cut-cap texel (deep inside z=-0.2, perpendicular normal) must be UNSEEN.
        assert_eq!(out_seen[32 * sz + 50], super::super::hidden_fill::UNSEEN);
    }
}
