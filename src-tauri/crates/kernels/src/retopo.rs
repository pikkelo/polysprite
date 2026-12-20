//! Pure-Rust low-poly mesh retopology pipeline built around `mesh_ops::decimate_qem`:
//! - Optional auto-detected bilateral X-symmetry (`clip_half_x_pos` -> decimate -> `mirror_and_weld_x`)
//! - Scale-aware Rolling Guidance normal filtering (Wang et al., SIGGRAPH Asia 2015) to erase
//!   high-frequency bump noise (tread cleats, wood grain, SDF ripples) while keeping macro creases sharp
//! - Fast 64^3 occupancy-grid external visibility / AO weighting so hidden crevices and ground-contact
//!   bottoms spend fewer triangles while visible silhouettes and focal details get more budget
//! - Post-decimation crease-preserving sliver edge flips

use std::collections::{HashMap, HashSet};

use super::glb_io::MeshData;
use super::mesh_ops::{
    compute_smooth_normals, decimate_qem, ensure_outward_winding, weld_and_drop_degenerate,
};

#[derive(Clone, Copy, Debug)]
pub struct RetopoOptions {
    /// Planar quadric regularization passed to `decimate_qem`.
    pub planar_weight: f64,
    /// Rolling Guidance spatial scale as a fraction of bounding-box diagonal (`0.0` = off).
    /// Typical: `0.015` for hard-surface props/vehicles, `0.008` for characters.
    pub rgf_sigma_frac: f32,
    /// Minimum QEM vertex weight for completely occluded / floor-contact vertices (`1.0` = off).
    /// Typical: `0.08` for props, `0.12` for characters.
    pub visibility_min_weight: f32,
    /// Gamma curve applied to visibility in `[0, 1]` before mapping to `[visibility_min_weight, 1]`.
    pub visibility_gamma: f32,
    /// When true, automatically detect bilateral X=0 symmetry on watertight high-poly meshes
    /// (skipped when custom per-vertex `detail_weights` are supplied).
    pub auto_symmetry: bool,
    /// When true, run post-decimation crease-preserving sliver edge flips.
    pub flip_slivers: bool,
}

impl Default for RetopoOptions {
    fn default() -> Self {
        Self {
            planar_weight: 0.0,
            rgf_sigma_frac: 0.0,
            visibility_min_weight: 1.0,
            visibility_gamma: 1.5,
            auto_symmetry: false,
            flip_slivers: false,
        }
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}
#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-12 {
        scale3(a, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn tri_normal_area(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> ([f32; 3], f32) {
    let c = cross3(sub3(p1, p0), sub3(p2, p0));
    let l = len3(c);
    if l > 1e-12 {
        (scale3(c, 1.0 / l), 0.5 * l)
    } else {
        ([0.0, 0.0, 0.0], 0.0)
    }
}

fn tri_aspect(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> f32 {
    let e0 = len3(sub3(p1, p0));
    let e1 = len3(sub3(p2, p1));
    let e2 = len3(sub3(p0, p2));
    let emax = e0.max(e1).max(e2);
    let area2 = len3(cross3(sub3(p1, p0), sub3(p2, p0)));
    if area2 <= 1e-12 {
        1e6
    } else {
        (emax * emax) / area2
    }
}

fn mesh_bbox(pos: &[[f32; 3]]) -> ([f32; 3], [f32; 3], f32) {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for &p in pos {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if !mn[0].is_finite() {
        return ([0.0; 3], [0.0; 3], 0.0);
    }
    (mn, mx, len3(sub3(mx, mn)))
}

fn compact_positions_indices(pos: &[[f32; 3]], idx: &[u32]) -> MeshData {
    let mut remap = vec![u32::MAX; pos.len()];
    let mut out_p = Vec::new();
    let mut out_i = Vec::with_capacity(idx.len());
    for &vi in idx {
        let v = vi as usize;
        let nv = if remap[v] == u32::MAX {
            let id = out_p.len() as u32;
            out_p.push(pos[v]);
            remap[v] = id;
            id
        } else {
            remap[v]
        };
        out_i.push(nv);
    }
    let mut m = MeshData {
        positions: out_p,
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: out_i,
        texture_png: None,
        alpha_cutout: false,
    };
    compute_smooth_normals(&mut m);
    m
}

fn has_open_boundary(mesh: &MeshData) -> bool {
    let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    edge_cnt.values().any(|&c| c == 1)
}

/// Pure-mesh 64^3 surface-voxel bilateral symmetry detector across `X = 0`.
/// Returns `(match_frac_within_1vox, far_unmatched_frac_beyond_2vox)`.
pub fn detect_x_symmetry(mesh: &MeshData) -> (f32, f32, bool) {
    let nf = mesh.indices.len() / 3;
    if nf < 100 || has_open_boundary(mesh) {
        return (0.0, 1.0, false);
    }
    let (mn, mx, diag) = mesh_bbox(&mesh.positions);
    if diag <= 1e-6 {
        return (0.0, 1.0, false);
    }
    let width = mx[0] - mn[0];
    if width <= 1e-5 {
        return (0.0, 1.0, false);
    }
    // Bounding box must already be centered near X = 0 (within 1.5% of width)
    let x_center = 0.5 * (mn[0] + mx[0]);
    if x_center.abs() > 0.015 * width {
        return (0.0, 1.0, false);
    }

    // Build a 96^3 surface occupancy grid symmetric around X = 0
    let res = 96usize;
    let half_x = mx[0].abs().max(mn[0].abs());
    let extent_y = mx[1] - mn[1];
    let extent_z = mx[2] - mn[2];
    let max_ext = (2.0 * half_x).max(extent_y).max(extent_z).max(1e-5);
    let pad = max_ext * 0.04;
    let span = max_ext + 2.0 * pad;
    let inv_vox = (res as f32) / span;
    let origin_x = -0.5 * span; // strictly symmetric: gx <-> (res - 1 - gx) mirrors x <-> -x
    let origin_y = 0.5 * (mn[1] + mx[1]) - 0.5 * span;
    let origin_z = 0.5 * (mn[2] + mx[2]) - 0.5 * span;

    let mut occ = vec![false; res * res * res];
    let mut mark = |p: [f32; 3]| {
        let gx = ((p[0] - origin_x) * inv_vox).floor() as isize;
        let gy = ((p[1] - origin_y) * inv_vox).floor() as isize;
        let gz = ((p[2] - origin_z) * inv_vox).floor() as isize;
        if gx >= 0 && gx < res as isize && gy >= 0 && gy < res as isize && gz >= 0 && gz < res as isize {
            occ[(gx as usize * res + gy as usize) * res + gz as usize] = true;
        }
    };
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        mark(p0);
        mark(p1);
        mark(p2);
        mark(scale3(add3(p0, p1), 0.5));
        mark(scale3(add3(p1, p2), 0.5));
        mark(scale3(add3(p2, p0), 0.5));
        mark(scale3(add3(add3(p0, p1), p2), 1.0 / 3.0));
    }

    let has_within = |gx: usize, gy: usize, gz: usize, r: isize| -> bool {
        let x0 = (gx as isize - r).max(0) as usize;
        let x1 = (gx as isize + r).min(res as isize - 1) as usize;
        let y0 = (gy as isize - r).max(0) as usize;
        let y1 = (gy as isize + r).min(res as isize - 1) as usize;
        let z0 = (gz as isize - r).max(0) as usize;
        let z1 = (gz as isize + r).min(res as isize - 1) as usize;
        for x in x0..=x1 {
            for y in y0..=y1 {
                let base = (x * res + y) * res;
                for z in z0..=z1 {
                    if occ[base + z] {
                        return true;
                    }
                }
            }
        }
        false
    };

    let mut total = 0usize;
    let mut matched_1 = 0usize;
    let mut unmatched_2 = 0usize;
    for gx in 0..res {
        let mx_i = res - 1 - gx;
        for gy in 0..res {
            let base = (gx * res + gy) * res;
            for gz in 0..res {
                if !occ[base + gz] {
                    continue;
                }
                total += 1;
                if has_within(mx_i, gy, gz, 1) {
                    matched_1 += 1;
                } else if !has_within(mx_i, gy, gz, 2) {
                    unmatched_2 += 1;
                }
            }
        }
    }
    if total == 0 {
        return (0.0, 1.0, false);
    }
    let sym_frac = matched_1 as f32 / total as f32;
    let far_asym = unmatched_2 as f32 / total as f32;
    // Require near-exact bilateral symmetry with zero localized protrusions (>2 voxels from mirror).
    let is_sym = sym_frac >= 0.985 && unmatched_2 == 0;
    (sym_frac, far_asym, is_sym)
}

/// Clip a mesh to the `X >= 0` half-space, creating clean cut vertices on `X = 0`.
fn clip_half_x_pos(mesh: &MeshData) -> MeshData {
    let mut pos = mesh.positions.clone();
    let mut idx = Vec::with_capacity(mesh.indices.len() / 2);
    let mut edge_cut: HashMap<(u32, u32), u32> = HashMap::new();
    for p in &mut pos {
        if p[0].abs() < 1e-5 {
            p[0] = 0.0;
        }
    }
    let mut cut_vert = |a: u32, b: u32, pos: &mut Vec<[f32; 3]>| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&v) = edge_cut.get(&key) {
            return v;
        }
        let pa = pos[a as usize];
        let pb = pos[b as usize];
        let denom = pb[0] - pa[0];
        let t = if denom.abs() > 1e-12 {
            (-pa[0] / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let p = [0.0, pa[1] + (pb[1] - pa[1]) * t, pa[2] + (pb[2] - pa[2]) * t];
        let id = pos.len() as u32;
        pos.push(p);
        edge_cut.insert(key, id);
        id
    };
    for tri in mesh.indices.chunks_exact(3) {
        let vs = [tri[0], tri[1], tri[2]];
        let xs = [
            pos[vs[0] as usize][0],
            pos[vs[1] as usize][0],
            pos[vs[2] as usize][0],
        ];
        let ins = [xs[0] >= 0.0, xs[1] >= 0.0, xs[2] >= 0.0];
        match ins.iter().filter(|&&b| b).count() {
            0 => {}
            3 => idx.extend_from_slice(&vs),
            1 => {
                let r = if ins[0] { 0 } else if ins[1] { 1 } else { 2 };
                let (v0, v1, v2) = (vs[r], vs[(r + 1) % 3], vs[(r + 2) % 3]);
                let c01 = cut_vert(v0, v1, &mut pos);
                let c20 = cut_vert(v2, v0, &mut pos);
                if v0 != c01 && c01 != c20 && c20 != v0 {
                    idx.extend_from_slice(&[v0, c01, c20]);
                }
            }
            2 => {
                let r = if !ins[0] { 0 } else if !ins[1] { 1 } else { 2 };
                let (v0, v1, v2) = (vs[r], vs[(r + 1) % 3], vs[(r + 2) % 3]);
                let c01 = cut_vert(v0, v1, &mut pos);
                let c20 = cut_vert(v2, v0, &mut pos);
                if c01 != v1 && v1 != v2 && v2 != c01 {
                    idx.extend_from_slice(&[c01, v1, v2]);
                }
                if c01 != v2 && v2 != c20 && c20 != c01 {
                    idx.extend_from_slice(&[c01, v2, c20]);
                }
            }
            _ => unreachable!(),
        }
    }
    weld_and_drop_degenerate(&compact_positions_indices(&pos, &idx))
}

/// Mirror a clipped `X >= 0` half-mesh across `X = 0` and weld strictly along its open boundary.
fn mirror_and_weld_x(half: &MeshData) -> MeshData {
    let nv = half.positions.len();
    let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::with_capacity(half.indices.len());
    for tri in half.indices.chunks_exact(3) {
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    let mut is_seam = vec![false; nv];
    for (&(a, b), &c) in &edge_cnt {
        if c == 1 {
            is_seam[a as usize] = true;
            is_seam[b as usize] = true;
        }
    }
    let mut pos = Vec::with_capacity(nv * 2);
    let mut mirror_map = vec![0u32; nv];
    for (i, &p) in half.positions.iter().enumerate() {
        let mut p_fix = p;
        if is_seam[i] {
            p_fix[0] = 0.0;
            mirror_map[i] = i as u32;
        } else {
            p_fix[0] = p_fix[0].abs().max(2e-4);
        }
        pos.push(p_fix);
    }
    for i in 0..nv {
        if !is_seam[i] {
            let id = pos.len() as u32;
            let p = pos[i];
            pos.push([-p[0], p[1], p[2]]);
            mirror_map[i] = id;
        }
    }
    let mut idx = Vec::with_capacity(half.indices.len() * 2);
    for tri in half.indices.chunks_exact(3) {
        if is_seam[tri[0] as usize] && is_seam[tri[1] as usize] && is_seam[tri[2] as usize] {
            continue;
        }
        idx.extend_from_slice(tri);
        let (ma, mb, mc) = (
            mirror_map[tri[0] as usize],
            mirror_map[tri[1] as usize],
            mirror_map[tri[2] as usize],
        );
        idx.extend_from_slice(&[ma, mc, mb]);
    }
    let mut out = weld_and_drop_degenerate(&compact_positions_indices(&pos, &idx));
    ensure_outward_winding(&mut out);
    compute_smooth_normals(&mut out);
    out
}

/// Rolling Guidance normal filtering (Wang et al., SIGGRAPH Asia 2015) with Sun et al. vertex update.
/// Deterministic (spatial buckets are filled and traversed in fixed face-index order).
pub fn rolling_guidance_normal_filter(
    mesh: &mut MeshData,
    sigma_s: f32,
    sigma_r: f32,
    rgf_iters: usize,
    vert_iters: usize,
    lock_x0_bdry: bool,
) {
    let nv = mesh.positions.len();
    let nf = mesh.indices.len() / 3;
    if nv == 0 || nf == 0 || sigma_s <= 1e-6 {
        return;
    }
    let tris: Vec<[usize; 3]> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect();

    let mut fnrms_raw = vec![[0.0f32; 3]; nf];
    let mut fareas = vec![0.0f32; nf];
    let mut fcents = vec![[0.0f32; 3]; nf];
    let mut v2f: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut edge_cnt: HashMap<(usize, usize), u32> = HashMap::with_capacity(nf * 2);

    for (fi, &t) in tris.iter().enumerate() {
        let (p0, p1, p2) = (mesh.positions[t[0]], mesh.positions[t[1]], mesh.positions[t[2]]);
        let (n, a) = tri_normal_area(p0, p1, p2);
        fnrms_raw[fi] = n;
        fareas[fi] = a;
        fcents[fi] = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        for k in 0..3 {
            v2f[t[k]].push(fi);
            let a_i = t[k];
            let b_i = t[(k + 1) % 3];
            let key = if a_i < b_i { (a_i, b_i) } else { (b_i, a_i) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    let mut is_bdry_v = vec![false; nv];
    for (&(a, b), &c) in &edge_cnt {
        if c == 1 {
            is_bdry_v[a] = true;
            is_bdry_v[b] = true;
        }
    }

    let cell = (sigma_s * 1.5).max(1e-4);
    let inv_cell = 1.0 / cell;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(nf / 4);
    for fi in 0..nf {
        let c = fcents[fi];
        let key = (
            (c[0] * inv_cell).floor() as i32,
            (c[1] * inv_cell).floor() as i32,
            (c[2] * inv_cell).floor() as i32,
        );
        grid.entry(key).or_default().push(fi);
    }

    let r_cut2 = (sigma_s * 2.0) * (sigma_s * 2.0);
    let inv_2s2 = 0.5 / (sigma_s * sigma_s);
    let inv_2r2 = 0.5 / (sigma_r * sigma_r);

    let mut guide = vec![[0.0f32; 3]; nf];
    for fi in 0..nf {
        let ci = fcents[fi];
        let gx = (ci[0] * inv_cell).floor() as i32;
        let gy = (ci[1] * inv_cell).floor() as i32;
        let gz = (ci[2] * inv_cell).floor() as i32;
        let mut acc = scale3(fnrms_raw[fi], fareas[fi]);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        let step = (bucket.len() / 24).max(1);
                        let mut idx = 0;
                        while idx < bucket.len() {
                            let nb = bucket[idx];
                            idx += step;
                            let d = sub3(ci, fcents[nb]);
                            let d2 = dot3(d, d);
                            if d2 <= r_cut2 {
                                let w = fareas[nb] * (-d2 * inv_2s2).exp();
                                acc = add3(acc, scale3(fnrms_raw[nb], w));
                            }
                        }
                    }
                }
            }
        }
        guide[fi] = norm3(acc);
    }

    let mut next_g = vec![[0.0f32; 3]; nf];
    for _ in 0..rgf_iters {
        for fi in 0..nf {
            let ci = fcents[fi];
            let gi = guide[fi];
            let gx = (ci[0] * inv_cell).floor() as i32;
            let gy = (ci[1] * inv_cell).floor() as i32;
            let gz = (ci[2] * inv_cell).floor() as i32;
            let mut acc = scale3(fnrms_raw[fi], fareas[fi]);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            let step = (bucket.len() / 24).max(1);
                            let mut idx = 0;
                            while idx < bucket.len() {
                                let nb = bucket[idx];
                                idx += step;
                                let d = sub3(ci, fcents[nb]);
                                let d2 = dot3(d, d);
                                if d2 <= r_cut2 {
                                    let dg = sub3(gi, guide[nb]);
                                    let r2 = dot3(dg, dg);
                                    let w = fareas[nb]
                                        * (-d2 * inv_2s2).exp()
                                        * (-r2 * inv_2r2).exp();
                                    acc = add3(acc, scale3(fnrms_raw[nb], w));
                                }
                            }
                        }
                    }
                }
            }
            next_g[fi] = norm3(acc);
        }
        std::mem::swap(&mut guide, &mut next_g);
    }

    let mut new_pos = mesh.positions.clone();
    for _ in 0..vert_iters {
        for (fi, &t) in tris.iter().enumerate() {
            let (p0, p1, p2) = (mesh.positions[t[0]], mesh.positions[t[1]], mesh.positions[t[2]]);
            fcents[fi] = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        }
        for vi in 0..nv {
            let fs = &v2f[vi];
            if fs.is_empty() {
                continue;
            }
            let p = mesh.positions[vi];
            let mut delta = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for &fi in fs {
                let n = guide[fi];
                let a = fareas[fi].max(1e-10);
                let proj = dot3(n, sub3(fcents[fi], p));
                delta = add3(delta, scale3(n, proj * a));
                wsum += a;
            }
            if wsum > 1e-12 {
                let mut np = add3(p, scale3(delta, 0.5 / wsum));
                if lock_x0_bdry && is_bdry_v[vi] {
                    np[0] = 0.0;
                }
                new_pos[vi] = np;
            }
        }
        mesh.positions.copy_from_slice(&new_pos);
    }
    compute_smooth_normals(mesh);
}

/// Fast 64^3 occupancy-grid external visibility / AO weights for QEM decimation.
/// When `mirror_x_occ` is true, each triangle is rasterized on both `+X` and `-X` so a clipped
/// half-mesh still sees occlusion from its mirrored side (e.g. inner wheel wells & underbelly).
pub fn compute_visibility_weights(
    mesh: &MeshData,
    min_weight: f32,
    gamma: f32,
    mirror_x_occ: bool,
) -> Vec<f32> {
    let nv = mesh.positions.len();
    if nv == 0 || min_weight >= 0.999 {
        return vec![1.0; nv];
    }
    let (mut mn, mut mx, mut diag) = mesh_bbox(&mesh.positions);
    if mirror_x_occ {
        let hx = mx[0].abs().max(mn[0].abs());
        mn[0] = -hx;
        mx[0] = hx;
        diag = len3(sub3(mx, mn));
    }
    if diag <= 1e-6 {
        return vec![1.0; nv];
    }
    let extent = sub3(mx, mn);
    let pad = diag * 0.02;
    let bmin = [mn[0] - pad, mn[1] - pad, mn[2] - pad];
    let bmax = [mx[0] + pad, mx[1] + pad, mx[2] + pad];
    let bext = sub3(bmax, bmin);
    let max_ext = bext[0].max(bext[1]).max(bext[2]).max(1e-5);
    let res = 64usize;
    let vox = max_ext / (res as f32);
    let inv_vox = 1.0 / vox;

    let mut occ = vec![false; res * res * res];
    let mut set_occ = |p: [f32; 3]| {
        let gx = ((p[0] - bmin[0]) * inv_vox).floor() as isize;
        let gy = ((p[1] - bmin[1]) * inv_vox).floor() as isize;
        let gz = ((p[2] - bmin[2]) * inv_vox).floor() as isize;
        if gx >= 0 && gx < res as isize && gy >= 0 && gy < res as isize && gz >= 0 && gz < res as isize {
            occ[(gx as usize * res + gy as usize) * res + gz as usize] = true;
        }
    };
    for t in mesh.indices.chunks_exact(3) {
        let (p0, p1, p2) = (
            mesh.positions[t[0] as usize],
            mesh.positions[t[1] as usize],
            mesh.positions[t[2] as usize],
        );
        let pts = [
            p0,
            p1,
            p2,
            scale3(add3(p0, p1), 0.5),
            scale3(add3(p1, p2), 0.5),
            scale3(add3(p2, p0), 0.5),
            scale3(add3(add3(p0, p1), p2), 1.0 / 3.0),
        ];
        for q in pts {
            set_occ(q);
            if mirror_x_occ {
                set_occ([-q[0], q[1], q[2]]);
            }
        }
    }

    let n_dirs = 32usize;
    let mut dirs = Vec::with_capacity(n_dirs);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n_dirs {
        let y = 1.0 - (i as f32 + 0.5) / (n_dirs as f32) * 1.25;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * (i as f32);
        dirs.push(norm3([theta.cos() * r, y, theta.sin() * r]));
    }

    let mut vis = vec![1.0f32; nv];
    let floor_y = mn[1] + extent[1] * 0.035;
    let step_len = vox * 0.85;
    let start_off = vox * 2.2;
    let max_steps = (res as f32 * 1.4) as usize;

    for vi in 0..nv {
        let p = mesh.positions[vi];
        let n = if vi < mesh.normals.len() {
            norm3(mesh.normals[vi])
        } else {
            [0.0, 1.0, 0.0]
        };
        if p[1] <= floor_y && n[1] < -0.45 {
            vis[vi] = 0.0;
            continue;
        }
        let mut open = 0u32;
        let mut total = 0u32;
        for &d in &dirs {
            if dot3(n, d) <= 0.05 {
                continue;
            }
            total += 1;
            let mut hit = false;
            for s in 0..max_steps {
                let dist = start_off + (s as f32) * step_len;
                let q = add3(p, scale3(d, dist));
                if q[1] < mn[1] - vox * 0.5 {
                    hit = true;
                    break;
                }
                let gx = ((q[0] - bmin[0]) * inv_vox).floor() as isize;
                let gy = ((q[1] - bmin[1]) * inv_vox).floor() as isize;
                let gz = ((q[2] - bmin[2]) * inv_vox).floor() as isize;
                if gx < 0 || gx >= res as isize || gy < 0 || gy >= res as isize || gz < 0 || gz >= res as isize {
                    break;
                }
                if occ[(gx as usize * res + gy as usize) * res + gz as usize] {
                    hit = true;
                    break;
                }
            }
            if !hit {
                open += 1;
            }
        }
        vis[vi] = if total > 0 { open as f32 / total as f32 } else { 0.0 };
    }

    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for t in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        nbrs[a].push(b);
        nbrs[a].push(c);
        nbrs[b].push(a);
        nbrs[b].push(c);
        nbrs[c].push(a);
        nbrs[c].push(b);
    }
    let mut next = vis.clone();
    for _ in 0..3 {
        for vi in 0..nv {
            if nbrs[vi].is_empty() {
                continue;
            }
            let sum: f32 = nbrs[vi].iter().map(|&j| vis[j]).sum();
            next[vi] = 0.5 * vis[vi] + 0.5 * (sum / nbrs[vi].len() as f32);
        }
        std::mem::swap(&mut vis, &mut next);
    }

    let mw = min_weight.clamp(0.05, 1.0);
    let g = gamma.max(0.1);
    vis.iter()
        .map(|&v| mw + (1.0 - mw) * v.clamp(0.0, 1.0).powf(g))
        .collect()
}

/// Crease-preserving, manifold-safe edge flips that reduce skinny sliver triangles.
/// Deterministic (iterates edges in sorted order and tracks newly created diagonals per pass).
pub fn flip_sliver_edges(mesh: &mut MeshData, max_dihedral_deg: f32, passes: usize, lock_x0: bool) -> usize {
    let nf = mesh.indices.len() / 3;
    if nf < 2 {
        return 0;
    }
    let mut tris: Vec<[u32; 3]> = mesh.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let cos_lim = max_dihedral_deg.to_radians().cos();
    let mut total_flips = 0usize;

    for _ in 0..passes {
        let mut edge_map: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::with_capacity(nf * 2);
        for (ti, &t) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b, opp) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                edge_map.entry(key).or_default().push((ti, opp));
            }
        }
        let mut created_edges: HashSet<(u32, u32)> = HashSet::new();
        let mut touched = vec![false; nf];
        let mut flips = 0usize;
        let mut keys: Vec<(u32, u32)> = edge_map.keys().copied().collect();
        keys.sort_unstable();

        for (a, b) in keys {
            let inc = &edge_map[&(a, b)];
            if inc.len() != 2 {
                continue;
            }
            if lock_x0 && mesh.positions[a as usize][0].abs() < 1e-4 && mesh.positions[b as usize][0].abs() < 1e-4 {
                continue;
            }
            let ((t0, c), (t1, d)) = (inc[0], inc[1]);
            if touched[t0] || touched[t1] || c == d {
                continue;
            }
            let dkey = if c < d { (c, d) } else { (d, c) };
            if edge_map.contains_key(&dkey) || created_edges.contains(&dkey) {
                continue;
            }
            if lock_x0 && mesh.positions[c as usize][0].abs() < 1e-4 && mesh.positions[d as usize][0].abs() < 1e-4 {
                continue;
            }
            let tr0 = tris[t0];
            let (u, v) = if (tr0[0] == a && tr0[1] == b)
                || (tr0[1] == a && tr0[2] == b)
                || (tr0[2] == a && tr0[0] == b)
            {
                (a, b)
            } else {
                (b, a)
            };
            let (pa, pb, pc, pd) = (
                mesh.positions[u as usize],
                mesh.positions[v as usize],
                mesh.positions[c as usize],
                mesh.positions[d as usize],
            );
            let (n0, a0) = tri_normal_area(pa, pb, pc);
            let (n1, a1) = tri_normal_area(pb, pa, pd);
            if a0 <= 1e-12 || a1 <= 1e-12 || dot3(n0, n1) < cos_lim {
                continue;
            }
            let (nn0, na0) = tri_normal_area(pa, pd, pc);
            let (nn1, na1) = tri_normal_area(pd, pb, pc);
            if na0 <= 1e-12 || na1 <= 1e-12 {
                continue;
            }
            let avg_old = norm3(add3(n0, n1));
            if dot3(nn0, avg_old) < cos_lim || dot3(nn1, avg_old) < cos_lim {
                continue;
            }
            let old_worst = tri_aspect(pa, pb, pc).max(tri_aspect(pb, pa, pd));
            let new_worst = tri_aspect(pa, pd, pc).max(tri_aspect(pd, pb, pc));
            if new_worst < old_worst * 0.85 {
                tris[t0] = [u, d, c];
                tris[t1] = [d, v, c];
                touched[t0] = true;
                touched[t1] = true;
                created_edges.insert(dkey);
                flips += 1;
            }
        }
        total_flips += flips;
        if flips == 0 {
            break;
        }
    }
    mesh.indices.clear();
    for t in tris {
        mesh.indices.extend_from_slice(&t);
    }
    compute_smooth_normals(mesh);
    total_flips
}

/// Transfer per-vertex weights from `src_pos` to `dst_pos` using a deterministic spatial hash
/// (for preserving user Detail Brush weights across a lossless pre-collapse).
fn transfer_vertex_weights(src_pos: &[[f32; 3]], src_w: &[f32], dst_pos: &[[f32; 3]], diag: f32) -> Vec<f32> {
    if src_pos.is_empty() || src_w.len() != src_pos.len() || dst_pos.is_empty() {
        return vec![1.0; dst_pos.len()];
    }
    let cell = (diag * 0.025).max(1e-4);
    let inv = 1.0 / cell;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(src_pos.len() / 4);
    for (i, &p) in src_pos.iter().enumerate() {
        let key = (
            (p[0] * inv).floor() as i32,
            (p[1] * inv).floor() as i32,
            (p[2] * inv).floor() as i32,
        );
        grid.entry(key).or_default().push(i);
    }
    dst_pos
        .iter()
        .map(|&p| {
            let gx = (p[0] * inv).floor() as i32;
            let gy = (p[1] * inv).floor() as i32;
            let gz = (p[2] * inv).floor() as i32;
            let mut best_d2 = f32::INFINITY;
            let mut best_w = 1.0f32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &si in bucket {
                                let d = sub3(p, src_pos[si]);
                                let d2 = dot3(d, d);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_w = src_w[si];
                                }
                            }
                        }
                    }
                }
            }
            best_w
        })
        .collect()
}

/// High-level low-poly decimation pipeline: combines optional auto-symmetry, Rolling Guidance
/// normal denoising, 64^3 external-visibility QEM weighting, `decimate_qem`, and sliver edge flips.
pub fn decimate_lowpoly(
    mesh: &MeshData,
    target_faces: usize,
    detail_weights: Option<&[f32]>,
    opts: RetopoOptions,
) -> MeshData {
    let nf_init = mesh.indices.len() / 3;
    if nf_init <= target_faces || target_faces < 4 {
        return mesh.clone();
    }

    let enhanced = opts.rgf_sigma_frac > 0.0
        || opts.visibility_min_weight < 0.999
        || opts.auto_symmetry
        || opts.flip_slivers;
    if !enhanced {
        return decimate_qem(mesh, target_faces, detail_weights, opts.planar_weight);
    }

    let has_custom_weights = detail_weights
        .map(|w| w.len() == mesh.positions.len() && w.iter().any(|&x| (x - 1.0).abs() > 1e-4))
        .unwrap_or(false);

    // Auto-symmetry only on high-poly watertight symmetric meshes without custom asymmetric detail stamps
    let use_sym = opts.auto_symmetry
        && !has_custom_weights
        && nf_init >= 8_000
        && target_faces >= 200
        && detect_x_symmetry(mesh).2;

    let (_, _, diag) = mesh_bbox(&mesh.positions);

    if use_sym {
        let half = clip_half_x_pos(mesh);
        let half_target = (target_faces / 2).max(4);
        let pre_target = 60_000usize.max(half_target * 8);
        let mut work = if half.indices.len() / 3 > pre_target {
            decimate_qem(&half, pre_target, None, 0.0)
        } else {
            half
        };
        if opts.rgf_sigma_frac > 0.0 && work.indices.len() / 3 >= 4_000 {
            rolling_guidance_normal_filter(
                &mut work,
                diag * opts.rgf_sigma_frac,
                0.25,
                4,
                15,
                true,
            );
        }
        let vis_w = if opts.visibility_min_weight < 0.999 && work.indices.len() / 3 >= 2_000 {
            Some(compute_visibility_weights(
                &work,
                opts.visibility_min_weight,
                opts.visibility_gamma,
                true,
            ))
        } else {
            None
        };
        let mut lp = decimate_qem(&work, half_target, vis_w.as_deref(), opts.planar_weight);
        if opts.flip_slivers {
            flip_sliver_edges(&mut lp, 22.0, 5, true);
        }
        return mirror_and_weld_x(&lp);
    }

    // Non-symmetric (or custom Detail Brush weights) path
    let do_rgf = opts.rgf_sigma_frac > 0.0 && nf_init >= 8_000;
    let pre_target = 100_000usize.max(target_faces * 8);
    let pre_collapsed = do_rgf && nf_init > pre_target;

    let mut work = if pre_collapsed {
        decimate_qem(mesh, pre_target, detail_weights, 0.0)
    } else {
        mesh.clone()
    };
    if do_rgf {
        rolling_guidance_normal_filter(
            &mut work,
            diag * opts.rgf_sigma_frac,
            0.25,
            4,
            12,
            false,
        );
    }

    let use_ao = opts.visibility_min_weight < 0.999 && work.indices.len() / 3 >= 4_000;
    let combined_w: Option<Vec<f32>> = match (use_ao, has_custom_weights) {
        (false, false) => None,
        (false, true) => {
            let dw = detail_weights.unwrap();
            if pre_collapsed {
                Some(transfer_vertex_weights(&mesh.positions, dw, &work.positions, diag))
            } else {
                Some(dw.to_vec())
            }
        }
        (true, false) => Some(compute_visibility_weights(
            &work,
            opts.visibility_min_weight,
            opts.visibility_gamma,
            false,
        )),
        (true, true) => {
            let ao = compute_visibility_weights(
                &work,
                opts.visibility_min_weight,
                opts.visibility_gamma,
                false,
            );
            let dw = detail_weights.unwrap();
            let user_w = if pre_collapsed {
                transfer_vertex_weights(&mesh.positions, dw, &work.positions, diag)
            } else {
                dw.to_vec()
            };
            Some(
                ao.iter()
                    .zip(user_w.iter())
                    .map(|(&a, &u)| (a * u).clamp(0.05, 50.0))
                    .collect(),
            )
        }
    };

    let mut lp = decimate_qem(&work, target_faces, combined_w.as_deref(), opts.planar_weight);
    if opts.flip_slivers {
        flip_sliver_edges(&mut lp, 22.0, 5, false);
    }
    lp
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uv_sphere(stacks: usize, slices: usize, cx: f32, cy: f32, cz: f32, r: f32) -> MeshData {
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        pos.push([cx, cy + r, cz]);
        for i in 1..stacks {
            let phi = std::f32::consts::PI * (i as f32) / (stacks as f32);
            let y = cy + r * phi.cos();
            let sr = r * phi.sin();
            for j in 0..slices {
                let th = 2.0 * std::f32::consts::PI * (j as f32) / (slices as f32);
                pos.push([cx + sr * th.cos(), y, cz + sr * th.sin()]);
            }
        }
        let south = pos.len() as u32;
        pos.push([cx, cy - r, cz]);
        for j in 0..slices {
            let jn = (j + 1) % slices;
            idx.extend_from_slice(&[0, 1 + jn as u32, 1 + j as u32]);
        }
        for i in 0..stacks - 2 {
            let r0 = 1 + i * slices;
            let r1 = 1 + (i + 1) * slices;
            for j in 0..slices {
                let jn = (j + 1) % slices;
                let (a, b, c, d) = ((r0 + j) as u32, (r0 + jn) as u32, (r1 + j) as u32, (r1 + jn) as u32);
                idx.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        let last = 1 + (stacks - 2) * slices;
        for j in 0..slices {
            let jn = (j + 1) % slices;
            idx.extend_from_slice(&[south, (last + j) as u32, (last + jn) as u32]);
        }
        let mut m = MeshData {
            positions: pos,
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: idx,
            texture_png: None,
            alpha_cutout: false,
        };
        ensure_outward_winding(&mut m);
        compute_smooth_normals(&mut m);
        m
    }

    fn merge_meshes(a: &MeshData, b: &MeshData) -> MeshData {
        let mut pos = a.positions.clone();
        let off = pos.len() as u32;
        pos.extend_from_slice(&b.positions);
        let mut idx = a.indices.clone();
        idx.extend(b.indices.iter().map(|&i| i + off));
        let mut m = MeshData {
            positions: pos,
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: idx,
            texture_png: None,
            alpha_cutout: false,
        };
        compute_smooth_normals(&mut m);
        m
    }

    fn count_boundary_nonmanifold(m: &MeshData) -> (usize, usize) {
        let mut ec: HashMap<(u32, u32), u32> = HashMap::new();
        for t in m.indices.chunks_exact(3) {
            for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let k = if a < b { (a, b) } else { (b, a) };
                *ec.entry(k).or_insert(0) += 1;
            }
        }
        let bnd = ec.values().filter(|&&c| c == 1).count();
        let nm = ec.values().filter(|&&c| c > 2).count();
        (bnd, nm)
    }

    #[test]
    fn detect_x_symmetry_accepts_symmetric_and_rejects_asymmetric() {
        let sym = uv_sphere(32, 48, 0.0, 1.0, 0.0, 1.0);
        let (frac, far, ok) = detect_x_symmetry(&sym);
        assert!(ok, "centered sphere should be symmetric (frac={frac}, far={far})");

        // Add an asymmetric staff on the +X side (centered bbox shifted or asymmetric protrusion)
        let staff = uv_sphere(16, 16, 1.25, 1.0, 0.0, 0.25);
        let asym = merge_meshes(&sym, &staff);
        let (_, _, ok_asym) = detect_x_symmetry(&asym);
        assert!(!ok_asym, "sphere with asymmetric side protrusion must not trigger auto-symmetry");

        // Small localized asymmetry inside the bounding box must also reject auto-symmetry
        let bump = uv_sphere(12, 12, 0.45, 1.85, 0.45, 0.14);
        let subtle_asym = merge_meshes(&sym, &bump);
        let (s_frac, s_far, ok_subtle) = detect_x_symmetry(&subtle_asym);
        assert!(
            !ok_subtle,
            "localized asymmetric detail must not trigger auto-symmetry (frac={s_frac}, far={s_far})"
        );
    }

    #[test]
    fn decimate_lowpoly_symmetric_is_watertight_and_deterministic() {
        let m = uv_sphere(64, 80, 0.0, 1.0, 0.0, 1.0); // ~10k tris -> exercises RGF + AO + auto-sym + flips
        let opts = RetopoOptions {
            planar_weight: 0.002,
            rgf_sigma_frac: 0.015,
            visibility_min_weight: 0.08,
            visibility_gamma: 1.5,
            auto_symmetry: true,
            flip_slivers: true,
        };
        let a = decimate_lowpoly(&m, 600, None, opts);
        let b = decimate_lowpoly(&m, 600, None, opts);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.indices, b.indices);
        assert!((550..=620).contains(&(a.indices.len() / 3)));
        let (bnd, nm) = count_boundary_nonmanifold(&a);
        assert_eq!((bnd, nm), (0, 0), "mirrored low-poly mesh must be watertight manifold");
    }

    #[test]
    fn decimate_lowpoly_preserves_custom_detail_weights() {
        let m = uv_sphere(64, 80, 0.0, 1.0, 0.0, 1.0);
        let opts = RetopoOptions {
            planar_weight: 0.002,
            rgf_sigma_frac: 0.008,
            visibility_min_weight: 0.12,
            visibility_gamma: 1.3,
            auto_symmetry: true,
            flip_slivers: true,
        };
        let plain = decimate_lowpoly(&m, 600, None, opts);
        // Heavy custom detail brush on +X side only
        let weights: Vec<f32> = m
            .positions
            .iter()
            .map(|p| if p[0] > 0.3 { 6.0 } else { 1.0 })
            .collect();
        let weighted = decimate_lowpoly(&m, 600, Some(&weights), opts);
        let pos_x_tris = |mesh: &MeshData| {
            mesh.indices
                .chunks_exact(3)
                .filter(|t| {
                    let cx = (mesh.positions[t[0] as usize][0]
                        + mesh.positions[t[1] as usize][0]
                        + mesh.positions[t[2] as usize][0])
                        / 3.0;
                    cx > 0.3
                })
                .count()
        };
        assert!(
            pos_x_tris(&weighted) > pos_x_tris(&plain) + 40,
            "user Detail Brush weights must allocate more faces on +X ({} vs {})",
            pos_x_tris(&weighted),
            pos_x_tris(&plain),
        );
    }
}
