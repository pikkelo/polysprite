//! Pure-Rust 3D mesh cleanup, Taubin smoothing, smooth normals, and QEM game-topo decimation.
//!
//! Fast, memory-safe procedural Rust with no C++ mesh-library dependency.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use super::glb_io::MeshData;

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
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

/// Weld coincident vertices (quantized to `1e-5`), drop topologically collapsed triangles.
pub fn weld_and_drop_degenerate(mesh: &MeshData) -> MeshData {
    let mut map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(mesh.positions.len());
    let mut new_pos: Vec<[f32; 3]> = Vec::with_capacity(mesh.positions.len());
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());

    for &p in &mesh.positions {
        let key = (
            (p[0] * 1e5).round() as i32,
            (p[1] * 1e5).round() as i32,
            (p[2] * 1e5).round() as i32,
        );
        let id = *map.entry(key).or_insert_with(|| {
            let idx = new_pos.len() as u32;
            new_pos.push(p);
            idx
        });
        remap.push(id);
    }

    let mut new_idx: Vec<u32> = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        new_idx.push(a);
        new_idx.push(b);
        new_idx.push(c);
    }

    compact_mesh(&new_pos, &new_idx)
}

fn compact_mesh(positions: &[[f32; 3]], indices: &[u32]) -> MeshData {
    let mut remap = vec![u32::MAX; positions.len()];
    let mut out_pos = Vec::new();
    let mut out_idx = Vec::with_capacity(indices.len());
    for &vi in indices {
        let v = vi as usize;
        let nv = if remap[v] == u32::MAX {
            let id = out_pos.len() as u32;
            out_pos.push(positions[v]);
            remap[v] = id;
            id
        } else {
            remap[v]
        };
        out_idx.push(nv);
    }
    MeshData {
        positions: out_pos,
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: out_idx,
        texture_png: None,
        alpha_cutout: false,
    }
}

/// Remove connected components smaller than `min_faces`.
pub fn remove_small_components(mesh: &MeshData, min_faces: usize) -> MeshData {
    let nf = mesh.indices.len() / 3;
    if nf == 0 {
        return mesh.clone();
    }
    let nv = mesh.positions.len();
    let mut v2f: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for f in 0..nf {
        v2f[mesh.indices[f * 3] as usize].push(f);
        v2f[mesh.indices[f * 3 + 1] as usize].push(f);
        v2f[mesh.indices[f * 3 + 2] as usize].push(f);
    }

    let mut comp = vec![usize::MAX; nf];
    let mut comp_sizes: Vec<usize> = Vec::new();
    let mut q = VecDeque::new();
    for f0 in 0..nf {
        if comp[f0] != usize::MAX {
            continue;
        }
        let cid = comp_sizes.len();
        let mut sz = 0usize;
        comp[f0] = cid;
        q.push_back(f0);
        while let Some(f) = q.pop_front() {
            sz += 1;
            for k in 0..3 {
                let v = mesh.indices[f * 3 + k] as usize;
                for &nb in &v2f[v] {
                    if comp[nb] == usize::MAX {
                        comp[nb] = cid;
                        q.push_back(nb);
                    }
                }
            }
        }
        comp_sizes.push(sz);
    }

    let max_sz = comp_sizes.iter().copied().max().unwrap_or(0);
    let thresh = min_faces.min(max_sz);
    let mut keep_idx = Vec::with_capacity(mesh.indices.len());
    for f in 0..nf {
        if comp_sizes[comp[f]] >= thresh {
            keep_idx.push(mesh.indices[f * 3]);
            keep_idx.push(mesh.indices[f * 3 + 1]);
            keep_idx.push(mesh.indices[f * 3 + 2]);
        }
    }
    compact_mesh(&mesh.positions, &keep_idx)
}

/// Taubin lambda/mu volume-preserving smoothing.
pub fn taubin_smooth(mesh: &mut MeshData, lambda: f32, mu: f32, steps: usize) {
    let nv = mesh.positions.len();
    if nv == 0 || steps == 0 {
        return;
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        adj[a as usize].push(b);
        adj[a as usize].push(c);
        adj[b as usize].push(a);
        adj[b as usize].push(c);
        adj[c as usize].push(a);
        adj[c as usize].push(b);
    }
    for nbs in &mut adj {
        nbs.sort_unstable();
        nbs.dedup();
    }

    let mut tmp = vec![[0.0f32; 3]; nv];
    for _ in 0..steps {
        for &factor in &[lambda, mu] {
            for v in 0..nv {
                let nbs = &adj[v];
                if nbs.is_empty() {
                    tmp[v] = mesh.positions[v];
                    continue;
                }
                let mut avg = [0.0f32; 3];
                for &nb in nbs {
                    avg = add3(avg, mesh.positions[nb as usize]);
                }
                avg = scale3(avg, 1.0 / (nbs.len() as f32));
                let delta = sub3(avg, mesh.positions[v]);
                tmp[v] = add3(mesh.positions[v], scale3(delta, factor));
            }
            mesh.positions.copy_from_slice(&tmp);
        }
    }
}

/// Remove outlier spike triangles whose longest edge exceeds `median_factor * median_edge_len`.
pub fn remove_spike_faces(mesh: &MeshData, median_factor: f32) -> MeshData {
    let nf = mesh.indices.len() / 3;
    if nf < 4 {
        return mesh.clone();
    }
    let mut lens: Vec<f32> = Vec::with_capacity(nf * 3);
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        lens.push(len3(sub3(p1, p0)));
        lens.push(len3(sub3(p2, p1)));
        lens.push(len3(sub3(p0, p2)));
    }
    lens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let med = lens[lens.len() / 2];
    let thresh = med * median_factor;
    if thresh <= 0.0 {
        return mesh.clone();
    }
    let mut keep = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let max_e = len3(sub3(p1, p0))
            .max(len3(sub3(p2, p1)))
            .max(len3(sub3(p0, p2)));
        if max_e < thresh {
            keep.push(tri[0]);
            keep.push(tri[1]);
            keep.push(tri[2]);
        }
    }
    compact_mesh(&mesh.positions, &keep)
}

/// Compute area-weighted smooth vertex normals, welding UV-split seam copies by 3D position
/// so UV chart borders never get hard shading creases.
pub fn compute_smooth_normals(mesh: &mut MeshData) {
    let nv = mesh.positions.len();
    if nv == 0 {
        mesh.normals.clear();
        return;
    }
    let mut weld_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nv);
    let mut v_to_w: Vec<usize> = Vec::with_capacity(nv);
    let mut welded_acc: Vec<[f32; 3]> = Vec::new();
    for &p in &mesh.positions {
        let key = (
            (p[0] as f64 * 1e5).round() as i64,
            (p[1] as f64 * 1e5).round() as i64,
            (p[2] as f64 * 1e5).round() as i64,
        );
        let wid = *weld_map.entry(key).or_insert_with(|| {
            let id = welded_acc.len();
            welded_acc.push([0.0, 0.0, 0.0]);
            id
        });
        v_to_w.push(wid);
    }
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= nv || b >= nv || c >= nv {
            continue;
        }
        let fn_vec = cross3(
            sub3(mesh.positions[b], mesh.positions[a]),
            sub3(mesh.positions[c], mesh.positions[a]),
        );
        let (wa, wb, wc) = (v_to_w[a], v_to_w[b], v_to_w[c]);
        welded_acc[wa] = add3(welded_acc[wa], fn_vec);
        welded_acc[wb] = add3(welded_acc[wb], fn_vec);
        welded_acc[wc] = add3(welded_acc[wc], fn_vec);
    }
    for n in &mut welded_acc {
        let l = len3(*n);
        if l > 1e-12 {
            *n = scale3(*n, 1.0 / l);
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    mesh.normals = v_to_w.into_iter().map(|w| welded_acc[w]).collect();
}

/// Ensure closed/mostly-closed meshes have positive signed volume (outward CCW winding).
pub fn ensure_outward_winding(mesh: &mut MeshData) {
    let mut vol6 = 0.0f64;
    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        vol6 += a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            + a[1] as f64 * (b[2] as f64 * c[0] as f64 - b[0] as f64 * c[2] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64);
    }
    if vol6 < 0.0 {
        for tri in mesh.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
}

fn mesh_bbox_diag(positions: &[[f32; 3]]) -> f32 {
    if positions.is_empty() {
        return 0.0;
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    len3(sub3(mx, mn))
}

/// Fill small pinhole boundary loops (`3..=max_loop_edges` edges with loop diagonal at most
/// `max_diag_ratio * mesh_diag`) without altering vertex positions or order.
pub fn fill_small_holes(mesh: &MeshData, max_loop_edges: usize, max_diag_ratio: f32) -> MeshData {
    if mesh.positions.is_empty() || mesh.indices.len() < 12 || max_loop_edges < 3 {
        return mesh.clone();
    }
    let mesh_diag = mesh_bbox_diag(&mesh.positions);
    if !mesh_diag.is_finite() || mesh_diag <= 1e-12 {
        return mesh.clone();
    }

    let mut half_cnt: HashMap<(u32, u32), u32> = HashMap::with_capacity(mesh.indices.len());
    let mut undir: HashSet<(u32, u32)> = HashSet::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            *half_cnt.entry((u, v)).or_insert(0) += 1;
            undir.insert(if u < v { (u, v) } else { (v, u) });
        }
    }

    let mut out_map: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut in_deg: HashMap<u32, usize> = HashMap::new();
    for (&(u, v), &cnt) in &half_cnt {
        if cnt == 1 && !half_cnt.contains_key(&(v, u)) {
            out_map.entry(v).or_default().push(u);
            *in_deg.entry(u).or_insert(0) += 1;
        }
    }
    if out_map.is_empty() {
        return mesh.clone();
    }

    let mut starts: Vec<u32> = out_map.keys().copied().collect();
    starts.sort_unstable();
    let mut visited: HashSet<u32> = HashSet::with_capacity(starts.len());
    let mut added: Vec<u32> = Vec::new();
    let max_span = max_diag_ratio * mesh_diag;
    let is_simple = |v: u32| -> bool {
        out_map.get(&v).is_some_and(|nbs| nbs.len() == 1) && in_deg.get(&v).copied().unwrap_or(0) == 1
    };

    for start in starts {
        if visited.contains(&start) || !is_simple(start) {
            continue;
        }
        let mut ring: Vec<u32> = Vec::with_capacity(max_loop_edges);
        let mut cur = start;
        let mut closed = false;
        for _ in 0..=max_loop_edges {
            if visited.contains(&cur) || !is_simple(cur) {
                break;
            }
            visited.insert(cur);
            ring.push(cur);
            let next = out_map[&cur][0];
            if next == start {
                closed = true;
                break;
            }
            cur = next;
        }
        if !closed || ring.len() < 3 || ring.len() > max_loop_edges {
            continue;
        }

        let mut lmn = [f32::INFINITY; 3];
        let mut lmx = [f32::NEG_INFINITY; 3];
        for &vi in &ring {
            let p = mesh.positions[vi as usize];
            for k in 0..3 {
                lmn[k] = lmn[k].min(p[k]);
                lmx[k] = lmx[k].max(p[k]);
            }
        }
        if len3(sub3(lmx, lmn)) > max_span {
            continue;
        }

        let k = ring.len();
        if k == 3 {
            added.extend_from_slice(&[ring[0], ring[1], ring[2]]);
            continue;
        }
        let pivot = (0..k).find(|&pi| {
            let p = ring[pi];
            (2..k - 1).all(|j| {
                let q = ring[(pi + j) % k];
                !undir.contains(&if p < q { (p, q) } else { (q, p) })
            })
        });
        if let Some(pi) = pivot {
            let p = ring[pi];
            for j in 2..k - 1 {
                let q = ring[(pi + j) % k];
                undir.insert(if p < q { (p, q) } else { (q, p) });
            }
            for j in 1..k - 1 {
                added.extend_from_slice(&[p, ring[(pi + j) % k], ring[(pi + j + 1) % k]]);
            }
        }
    }

    if added.is_empty() {
        return mesh.clone();
    }
    let mut out = mesh.clone();
    out.indices.extend_from_slice(&added);
    out
}

/// Full high-poly cleanup matching `PipelineManager._clean_mesh`.
pub fn clean_highpoly_mesh(mesh: &MeshData) -> MeshData {
    let m = weld_and_drop_degenerate(mesh);
    let nf = m.indices.len() / 3;
    let min_comp = ((nf as f32 * 0.005) as usize).max(25);
    let mut m = remove_small_components(&m, min_comp);
    taubin_smooth(&mut m, 0.5, -0.53, 5);
    let m = remove_spike_faces(&m, 20.0);
    let mut m = fill_small_holes(&m, 8, 0.05);
    ensure_outward_winding(&mut m);
    compute_smooth_normals(&mut m);
    m
}

// --- Garland-Heckbert Quadric Error Metric (QEM) Edge-Collapse Decimation ---

/// Symmetric 4x4 quadric stored as 10 upper-triangular f64 entries.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self([
            a * a, a * b, a * c, a * d,
                   b * b, b * c, b * d,
                          c * c, c * d,
                                 d * d,
        ])
    }

    fn add(&mut self, other: &Self) {
        for i in 0..10 {
            self.0[i] += other.0[i];
        }
    }

    fn scale(&self, s: f64) -> Self {
        let mut out = [0.0f64; 10];
        for i in 0..10 {
            out[i] = self.0[i] * s;
        }
        Self(out)
    }

    fn eval(&self, x: f64, y: f64, z: f64) -> f64 {
        let q = &self.0;
        q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
            + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
            + q[7] * z * z + 2.0 * q[8] * z
            + q[9]
    }

    fn optimal_pos(&self, p0: [f32; 3], p1: [f32; 3]) -> ([f32; 3], f64) {
        let q = &self.0;
        let a00 = q[0]; let a01 = q[1]; let a02 = q[2];
        let a11 = q[4]; let a12 = q[5]; let a22 = q[7];
        let det = a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02);
        if det.abs() > 1e-10 {
            let b0 = -q[3];
            let b1 = -q[6];
            let b2 = -q[8];
            let inv = 1.0 / det;
            let x = (b0 * (a11 * a22 - a12 * a12)
                - a01 * (b1 * a22 - a12 * b2)
                + a02 * (b1 * a12 - a11 * b2)) * inv;
            let y = (a00 * (b1 * a22 - a12 * b2)
                - b0 * (a01 * a22 - a12 * a02)
                + a02 * (a01 * b2 - b1 * a02)) * inv;
            let z = (a00 * (a11 * b2 - b1 * a12)
                - a01 * (a01 * b2 - b1 * a02)
                + b0 * (a01 * a12 - a11 * a02)) * inv;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                let c = [x as f32, y as f32, z as f32];
                let e = self.eval(x, y, z).max(0.0);
                // Guard against wild extrapolation far outside edge segment
                let mid = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5];
                let elen = len3(sub3(p1, p0)).max(1e-6);
                if len3(sub3(c, mid)) <= elen * 2.0 {
                    return (c, e);
                }
            }
        }
        // Fallback: best of endpoints or midpoint
        let mid = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5];
        let cands = [p0, p1, mid];
        let mut best_p = mid;
        let mut best_e = f64::INFINITY;
        for c in cands {
            let e = self.eval(c[0] as f64, c[1] as f64, c[2] as f64).max(0.0);
            if e < best_e {
                best_e = e;
                best_p = c;
            }
        }
        (best_p, best_e)
    }
}

#[derive(Clone, Copy)]
struct CollapseCand {
    cost: f64,
    v0: u32,
    v1: u32,
    pos: [f32; 3],
    ver0: u32,
    ver1: u32,
}

impl PartialEq for CollapseCand {
    fn eq(&self, other: &Self) -> bool { self.cost == other.cost }
}
impl Eq for CollapseCand {}
impl PartialOrd for CollapseCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        other.cost.partial_cmp(&self.cost) // min-heap
    }
}
impl Ord for CollapseCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

fn has_boundary_nbr(sorted: &[u32]) -> bool {
    let mut i = 0;
    while i < sorted.len() {
        let v = sorted[i];
        let start = i;
        while i < sorted.len() && sorted[i] == v {
            i += 1;
        }
        if i - start == 1 {
            return true;
        }
    }
    false
}

/// Split the closed CCW triangle ring at `v` along spokes `(v, next_v)` and `(v, prev_v)`.
/// Returns `(side1, side2)` where `side1` contains `[next_v -> ... -> prev_v]` and `side2` the rest.
fn split_vertex_fan(
    v: u32,
    next_v: u32,
    prev_v: u32,
    v2t: &[Vec<usize>],
    tris: &[[u32; 3]],
    tri_alive: &[bool],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut ring: Vec<(usize, u32, u32)> = Vec::new();
    for &ti in &v2t[v as usize] {
        if !tri_alive[ti] {
            continue;
        }
        let t = tris[ti];
        let (u, w) = if t[0] == v {
            (t[1], t[2])
        } else if t[1] == v {
            (t[2], t[0])
        } else if t[2] == v {
            (t[0], t[1])
        } else {
            continue;
        };
        if ring.iter().any(|&(_, eu, _)| eu == u) {
            return None;
        }
        ring.push((ti, u, w));
    }
    if ring.len() < 3 {
        return None;
    }

    let mut idx = ring.iter().position(|&(_, u, _)| u == next_v)?;
    let mut side1 = Vec::new();
    let mut side2 = Vec::new();
    let mut cur_w = loop {
        if side1.len() >= ring.len() {
            return None;
        }
        side1.push(ring[idx].0);
        let w = ring[idx].2;
        if w == prev_v {
            break w;
        }
        idx = ring.iter().position(|&(_, u, _)| u == w)?;
    };
    while cur_w != next_v {
        if side1.len() + side2.len() >= ring.len() {
            return None;
        }
        let next_idx = ring.iter().position(|&(_, u, _)| u == cur_w)?;
        side2.push(ring[next_idx].0);
        cur_w = ring[next_idx].2;
    }
    if side1.is_empty() || side2.is_empty() || side1.len() + side2.len() != ring.len() {
        return None;
    }
    Some((side1, side2))
}

fn tri_plane_quadric(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> Option<(Quadric, [f32; 3])> {
    let n = cross3(sub3(p1, p0), sub3(p2, p0));
    let area2 = len3(n);
    if area2 <= 1e-12 {
        return None;
    }
    let nx = (n[0] / area2) as f64;
    let ny = (n[1] / area2) as f64;
    let nz = (n[2] / area2) as f64;
    let d = -(nx * p0[0] as f64 + ny * p0[1] as f64 + nz * p0[2] as f64);
    Some((Quadric::from_plane(nx, ny, nz, d), [nx as f32, ny as f32, nz as f32]))
}

fn edge_planar_quadric(pa: [f32; 3], pb: [f32; 3], fnrm: [f32; 3], planar_weight: f64) -> Option<Quadric> {
    let pn = cross3(sub3(pb, pa), fnrm);
    let l = len3(pn);
    if l <= 1e-12 {
        return None;
    }
    let (px, py, pz) = ((pn[0] / l) as f64, (pn[1] / l) as f64, (pn[2] / l) as f64);
    let pd = -(px * pa[0] as f64 + py * pa[1] as f64 + pz * pa[2] as f64);
    Some(Quadric::from_plane(px, py, pz, pd).scale(planar_weight))
}

#[allow(clippy::too_many_arguments)]
fn recompute_vertex_quadric(
    u: usize,
    pos: &[[f32; 3]],
    v2t: &[Vec<usize>],
    tris: &[[u32; 3]],
    tri_alive: &[bool],
    planar_weight: f64,
    v_weight: f64,
    has_custom_weights: bool,
) -> Quadric {
    let mut q = Quadric::default();
    for &ti in &v2t[u] {
        if !tri_alive[ti] {
            continue;
        }
        let t = tris[ti];
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if let Some((fq, fnrm)) = tri_plane_quadric(pos[i0], pos[i1], pos[i2]) {
            q.add(&fq);
            if planar_weight > 0.0 {
                for (ea, eb) in [(i0, i1), (i1, i2), (i2, i0)] {
                    if ea == u || eb == u {
                        if let Some(pq) = edge_planar_quadric(pos[ea], pos[eb], fnrm, planar_weight) {
                            q.add(&pq);
                        }
                    }
                }
            }
        }
    }
    if has_custom_weights && (v_weight - 1.0).abs() > 1e-6 {
        q = q.scale(v_weight);
    }
    q
}

#[allow(clippy::too_many_arguments)]
fn retract_cap(
    verts: [u32; 3],
    side_tris: &[usize],
    cap_ti: usize,
    fallback_dir: [f32; 3],
    pos: &mut [[f32; 3]],
    v2t: &[Vec<usize>],
    tris: &[[u32; 3]],
    tri_alive: &[bool],
    min_sep: f32,
) {
    let orig = [pos[verts[0] as usize], pos[verts[1] as usize], pos[verts[2] as usize]];
    let mut dirs = [[0.0f32; 3]; 3];
    let mut nbr_ids: Vec<u32> = Vec::new();
    for idx in 0..3 {
        let v = verts[idx];
        nbr_ids.clear();
        for &ti in &v2t[v as usize] {
            if ti == cap_ti || !tri_alive[ti] {
                continue;
            }
            for &w in &tris[ti] {
                if w != verts[0] && w != verts[1] && w != verts[2] {
                    nbr_ids.push(w);
                }
            }
        }
        nbr_ids.sort_unstable();
        nbr_ids.dedup();
        let d = if !nbr_ids.is_empty() {
            let mut sum = [0.0f32; 3];
            for &w in &nbr_ids {
                sum = add3(sum, pos[w as usize]);
            }
            sub3(scale3(sum, 1.0 / nbr_ids.len() as f32), orig[idx])
        } else {
            [0.0; 3]
        };
        dirs[idx] = if len3(d) > 1e-12 {
            d
        } else {
            scale3(fallback_dir, min_sep * 4.0)
        };
    }

    for &t in &[0.20f32, 0.10, 0.04] {
        let mut cand = [[0.0f32; 3]; 3];
        for idx in 0..3 {
            let dl = len3(dirs[idx]);
            let step = if dl > min_sep * 2.0 {
                (t * dl).max(min_sep).min(dl * 0.45)
            } else {
                min_sep.min(dl * 0.45).max(t * dl)
            };
            cand[idx] = add3(orig[idx], scale3(dirs[idx], step / dl));
        }

        let pos_of = |w: u32| -> [f32; 3] {
            if w == verts[0] {
                cand[0]
            } else if w == verts[1] {
                cand[1]
            } else if w == verts[2] {
                cand[2]
            } else {
                pos[w as usize]
            }
        };

        let mut flipped = false;
        for &ti in side_tris.iter().chain(std::iter::once(&cap_ti)) {
            if !tri_alive[ti] {
                continue;
            }
            let tri = tris[ti];
            let old_n = cross3(
                sub3(pos[tri[1] as usize], pos[tri[0] as usize]),
                sub3(pos[tri[2] as usize], pos[tri[0] as usize]),
            );
            let pa = pos_of(tri[0]);
            let new_n = cross3(sub3(pos_of(tri[1]), pa), sub3(pos_of(tri[2]), pa));
            if dot3(old_n, old_n) > 1e-24 && dot3(old_n, new_n) <= 0.0 {
                flipped = true;
                break;
            }
        }
        if !flipped {
            for idx in 0..3 {
                pos[verts[idx] as usize] = cand[idx];
            }
            return;
        }
    }

    let delta = scale3(fallback_dir, min_sep);
    for &v in &verts {
        pos[v as usize] = add3(pos[v as usize], delta);
    }
}

#[allow(clippy::too_many_arguments)]
fn try_cut_handle_3cycle(
    a: u32,
    b: u32,
    c: u32,
    mesh_diag: f32,
    planar_weight: f64,
    has_custom_weights: bool,
    pos: &mut Vec<[f32; 3]>,
    quadrics: &mut Vec<Quadric>,
    v_weight: &mut Vec<f64>,
    vert_alive: &mut Vec<bool>,
    vert_ver: &mut Vec<u32>,
    v2t: &mut Vec<Vec<usize>>,
    tris: &mut Vec<[u32; 3]>,
    tri_alive: &mut Vec<bool>,
    alive_faces: &mut usize,
    bfs_stamp: &mut Vec<u32>,
    stamp: &mut u32,
    q1: &mut VecDeque<usize>,
    q2: &mut VecDeque<usize>,
) -> Option<[u32; 3]> {
    if a == b || b == c || c == a {
        return None;
    }
    if !vert_alive[a as usize] || !vert_alive[b as usize] || !vert_alive[c as usize] {
        return None;
    }

    let (s1_a, s2_a) = split_vertex_fan(a, b, c, v2t, tris, tri_alive)?;
    let (s1_b, s2_b) = split_vertex_fan(b, c, a, v2t, tris, tri_alive)?;
    let (s1_c, s2_c) = split_vertex_fan(c, a, b, v2t, tris, tri_alive)?;

    let mut side1_all: Vec<usize> = Vec::with_capacity(s1_a.len() + s1_b.len() + s1_c.len());
    side1_all.extend_from_slice(&s1_a);
    side1_all.extend_from_slice(&s1_b);
    side1_all.extend_from_slice(&s1_c);
    side1_all.sort_unstable();
    side1_all.dedup();

    let mut side2_all: Vec<usize> = Vec::with_capacity(s2_a.len() + s2_b.len() + s2_c.len());
    side2_all.extend_from_slice(&s2_a);
    side2_all.extend_from_slice(&s2_b);
    side2_all.extend_from_slice(&s2_c);
    side2_all.sort_unstable();
    side2_all.dedup();

    let (mut i, mut j) = (0usize, 0usize);
    while i < side1_all.len() && j < side2_all.len() {
        match side1_all[i].cmp(&side2_all[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => return None,
        }
    }

    // Dual-BFS without crossing the 3-cycle edges: only meets if the 3-cycle wraps a handle.
    if bfs_stamp.len() < tris.len() {
        bfs_stamp.resize(tris.len(), 0);
    }
    if *stamp >= u32::MAX - 3 {
        bfs_stamp.fill(0);
        *stamp = 0;
    }
    let m1 = *stamp + 1;
    let m2 = *stamp + 2;
    *stamp += 2;
    q1.clear();
    q2.clear();
    for &ti in &side1_all {
        bfs_stamp[ti] = m1;
        q1.push_back(ti);
    }
    for &ti in &side2_all {
        bfs_stamp[ti] = m2;
        q2.push_back(ti);
    }

    let is_cut_edge = |u: u32, v: u32| -> bool {
        (u == a || u == b || u == c) && (v == a || v == b || v == c)
    };
    let mut met = false;
    while !q1.is_empty() && !q2.is_empty() {
        let expand_1 = q1.len() <= q2.len();
        let (my_mark, other_mark) = if expand_1 { (m1, m2) } else { (m2, m1) };
        let ti = if expand_1 {
            q1.pop_front().unwrap()
        } else {
            q2.pop_front().unwrap()
        };
        let t = tris[ti];
        for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if is_cut_edge(u, v) {
                continue;
            }
            for &nb in &v2t[u as usize] {
                if nb == ti || !tri_alive[nb] {
                    continue;
                }
                let nt = tris[nb];
                if nt[0] != v && nt[1] != v && nt[2] != v {
                    continue;
                }
                let st = bfs_stamp[nb];
                if st == other_mark {
                    met = true;
                    break;
                }
                if st != my_mark {
                    bfs_stamp[nb] = my_mark;
                    if expand_1 {
                        q1.push_back(nb);
                    } else {
                        q2.push_back(nb);
                    }
                }
            }
            if met {
                break;
            }
        }
        if met {
            break;
        }
    }
    if !met {
        return None;
    }

    // Duplicate (a, b, c) for side 2 and close both openings with consistent CCW caps.
    let mut clone_vert = |orig: u32| -> u32 {
        let id = pos.len() as u32;
        pos.push(pos[orig as usize]);
        quadrics.push(quadrics[orig as usize]);
        v_weight.push(v_weight[orig as usize]);
        vert_alive.push(true);
        vert_ver.push(0);
        v2t.push(Vec::new());
        id
    };
    let a2 = clone_vert(a);
    let b2 = clone_vert(b);
    let c2 = clone_vert(c);

    for &ti in &side2_all {
        let t = &mut tris[ti];
        for k in 0..3 {
            if t[k] == a {
                t[k] = a2;
            } else if t[k] == b {
                t[k] = b2;
            } else if t[k] == c {
                t[k] = c2;
            }
        }
    }

    v2t[a as usize] = s1_a;
    v2t[b as usize] = s1_b;
    v2t[c as usize] = s1_c;
    v2t[a2 as usize] = s2_a;
    v2t[b2 as usize] = s2_b;
    v2t[c2 as usize] = s2_c;

    let ti1 = tris.len();
    tris.push([a, c, b]);
    tri_alive.push(true);
    let ti2 = tris.len();
    tris.push([a2, b2, c2]);
    tri_alive.push(true);
    *alive_faces += 2;

    for &v in &[a, c, b] {
        v2t[v as usize].push(ti1);
    }
    for &v in &[a2, b2, c2] {
        v2t[v as usize].push(ti2);
    }

    // Separate the two closed caps along each side's surface and recompute pure per-side quadrics
    // so the cut vertices do not weld together or stay pinned to the pre-cut seam.
    let min_sep = (mesh_diag * 1e-4).max(5e-5);
    let n1 = cross3(
        sub3(pos[c as usize], pos[a as usize]),
        sub3(pos[b as usize], pos[a as usize]),
    );
    let n1_len = len3(n1);
    let n1_hat = if n1_len > 1e-12 {
        scale3(n1, 1.0 / n1_len)
    } else {
        [1.0, 0.0, 0.0]
    };
    retract_cap(
        [a, b, c],
        &side1_all,
        ti1,
        scale3(n1_hat, -1.0),
        pos,
        v2t,
        tris,
        tri_alive,
        min_sep,
    );
    retract_cap(
        [a2, b2, c2],
        &side2_all,
        ti2,
        n1_hat,
        pos,
        v2t,
        tris,
        tri_alive,
        min_sep,
    );
    for &(u1, u2) in &[(a, a2), (b, b2), (c, c2)] {
        let diff = sub3(pos[u2 as usize], pos[u1 as usize]);
        let dist = len3(diff);
        if dist < 2.0 * min_sep {
            let sep = if dist > 1e-9 {
                scale3(diff, 1.0 / dist)
            } else {
                n1_hat
            };
            let need = min_sep - 0.5 * dist;
            pos[u1 as usize] = sub3(pos[u1 as usize], scale3(sep, need));
            pos[u2 as usize] = add3(pos[u2 as usize], scale3(sep, need));
        }
    }
    for &u in &[a, b, c, a2, b2, c2] {
        quadrics[u as usize] = recompute_vertex_quadric(
            u as usize,
            pos,
            v2t,
            tris,
            tri_alive,
            planar_weight,
            v_weight[u as usize],
            has_custom_weights,
        );
    }

    vert_ver[a as usize] = vert_ver[a as usize].wrapping_add(1);
    vert_ver[b as usize] = vert_ver[b as usize].wrapping_add(1);
    vert_ver[c as usize] = vert_ver[c as usize].wrapping_add(1);
    Some([a2, b2, c2])
}

/// Fast pure-Rust QEM decimation to `target_faces` (supports optional per-vertex `detail_weights`).
///
/// `planar_weight` > 0 adds MeshLab's "planar quadric" (`planarquadric`/`planarweight` in
/// MeshLab's QEM parameters): for every face edge, a plane through the edge at right
/// angles to the face, scaled by the weight. It keeps flat areas in evenly shaped triangles; a
/// lower weight lets near-coplanar faces merge into big ones (heuristics `decimate_planar_*`).
pub fn decimate_qem(
    mesh: &MeshData,
    target_faces: usize,
    detail_weights: Option<&[f32]>,
    planar_weight: f64,
) -> MeshData {
    let nf_init = mesh.indices.len() / 3;
    if nf_init <= target_faces || target_faces < 4 {
        return mesh.clone();
    }
    let filled_owned;
    let mesh = if nf_init >= 100 {
        filled_owned = fill_small_holes(mesh, 8, 0.05);
        &filled_owned
    } else {
        mesh
    };
    let nf_init = mesh.indices.len() / 3;

    let nv = mesh.positions.len();
    let mut pos = mesh.positions.clone();
    let mesh_diag = mesh_bbox_diag(&pos);
    let max_handle_edge = mesh_diag * 0.035;
    let mut tris: Vec<[u32; 3]> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let mut tri_alive = vec![true; tris.len()];
    let mut vert_alive = vec![true; nv];
    let mut vert_ver = vec![0u32; nv];
    let mut v2t: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut quadrics = vec![Quadric::default(); nv];
    let mut v_weight: Vec<f64> = match detail_weights {
        Some(w) if w.len() == nv => w.iter().map(|&x| (x as f64).clamp(0.05, 50.0)).collect(),
        _ => vec![1.0f64; nv],
    };
    let has_custom_weights = detail_weights.is_some()
        && v_weight.iter().any(|&w| (w - 1.0).abs() > 1e-6);

    // Build vertex->tri adjacency and accumulate face plane quadrics
    for (ti, t) in tris.iter().enumerate() {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        v2t[i0].push(ti);
        v2t[i1].push(ti);
        v2t[i2].push(ti);

        if let Some((fq, fnrm)) = tri_plane_quadric(pos[i0], pos[i1], pos[i2]) {
            quadrics[i0].add(&fq);
            quadrics[i1].add(&fq);
            quadrics[i2].add(&fq);
            if planar_weight > 0.0 {
                for (ea, eb) in [(i0, i1), (i1, i2), (i2, i0)] {
                    if let Some(pq) = edge_planar_quadric(pos[ea], pos[eb], fnrm, planar_weight) {
                        quadrics[ea].add(&pq);
                        quadrics[eb].add(&pq);
                    }
                }
            }
        }
    }

    // Add boundary edge preservation planes so open borders stay crisp
    let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
    for t in &tris {
        for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    // Sorted edge list: hash-map order changes per process, and both the boundary quadric sums
    // and the heap's tie-breaks depend on the order edges are visited in.
    let mut edge_list: Vec<((u32, u32), u32)> = edge_cnt.iter().map(|(&k, &c)| (k, c)).collect();
    edge_list.sort_unstable();
    for &((a, b), cnt) in &edge_list {
        if cnt == 1 {
            // Find incident face normal to build perpendicular boundary wall plane
            if let Some(&ti) = v2t[a as usize].iter().find(|&&ti| {
                let t = tris[ti];
                t[0] == b || t[1] == b || t[2] == b
            }) {
                let t = tris[ti];
                let fn_v = cross3(
                    sub3(pos[t[1] as usize], pos[t[0] as usize]),
                    sub3(pos[t[2] as usize], pos[t[0] as usize]),
                );
                let e_v = sub3(pos[b as usize], pos[a as usize]);
                let bn = cross3(e_v, fn_v);
                let l = len3(bn);
                if l > 1e-12 {
                    let nx = (bn[0] / l) as f64;
                    let ny = (bn[1] / l) as f64;
                    let nz = (bn[2] / l) as f64;
                    let pa = pos[a as usize];
                    let d = -(nx * pa[0] as f64 + ny * pa[1] as f64 + nz * pa[2] as f64);
                    let bq = Quadric::from_plane(nx, ny, nz, d).scale(2.0);
                    quadrics[a as usize].add(&bq);
                    quadrics[b as usize].add(&bq);
                }
            }
        }
    }

    // DETAIL-BRUSH: scale each vertex's initial quadric by its detail weight so collapsing
    // vertices naturally accumulates weighted error (matching VCG qualityweight=True).
    if has_custom_weights {
        for v in 0..nv {
            if (v_weight[v] - 1.0).abs() > 1e-6 {
                quadrics[v] = quadrics[v].scale(v_weight[v]);
            }
        }
    }

    let make_cand = |a: u32, b: u32, pos: &[[f32; 3]], quadrics: &[Quadric], vert_ver: &[u32], v_weight: &[f64]| -> CollapseCand {
        let mut q = quadrics[a as usize];
        q.add(&quadrics[b as usize]);
        let (opt_p, base_err) = q.optimal_pos(pos[a as usize], pos[b as usize]);
        let w = v_weight[a as usize].max(v_weight[b as usize]);
        // Slight edge-length regularization encourages uniform game-ready triangles (no long slivers)
        let elen = len3(sub3(pos[b as usize], pos[a as usize])) as f64;
        let cost = base_err + elen * elen * 1e-5 * w;
        CollapseCand {
            cost,
            v0: a,
            v1: b,
            pos: opt_p,
            ver0: vert_ver[a as usize],
            ver1: vert_ver[b as usize],
        }
    };

    let mut heap = BinaryHeap::with_capacity(edge_cnt.len());
    for &((a, b), _) in &edge_list {
        heap.push(make_cand(a, b, &pos, &quadrics, &vert_ver, &v_weight));
    }

    let mut alive_faces = nf_init;
    // Per-component face floor on multi-part meshes so small separated parts don't collapse into scraps.
    let mut comp_of_vert: Vec<u32> = Vec::new();
    let mut comp_faces: Vec<usize> = Vec::new();
    let mut comp_min: Vec<usize> = Vec::new();
    if nv > 0 && target_faces >= 128 {
        let mut cid_of = vec![u32::MAX; nv];
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut num_comps = 0u32;
        for start in 0..nv {
            if cid_of[start] != u32::MAX || v2t[start].is_empty() {
                continue;
            }
            let cid = num_comps;
            num_comps += 1;
            cid_of[start] = cid;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                for &ti in &v2t[u] {
                    for &w in &tris[ti] {
                        let wi = w as usize;
                        if cid_of[wi] == u32::MAX {
                            cid_of[wi] = cid;
                            queue.push_back(wi);
                        }
                    }
                }
            }
        }
        if num_comps >= 2 {
            let mut cfaces = vec![0usize; num_comps as usize];
            for t in &tris {
                let c = cid_of[t[0] as usize];
                if c != u32::MAX {
                    cfaces[c as usize] += 1;
                }
            }
            let max_per_part = 64usize.min(target_faces / 4);
            let mut cmin: Vec<usize> = cfaces
                .iter()
                .map(|&f| if f >= 24 { f.min(max_per_part) } else { 0 })
                .collect();
            let sum_min: usize = cmin.iter().sum();
            let budget_cap = target_faces / 2;
            if sum_min > budget_cap && sum_min > 0 {
                let ratio = budget_cap as f64 / sum_min as f64;
                for m in &mut cmin {
                    *m = ((*m as f64 * ratio).floor() as usize).max(if *m > 0 { 12 } else { 0 });
                }
            }
            if cmin.iter().any(|&m| m > 0) {
                comp_of_vert = cid_of;
                comp_faces = cfaces;
                comp_min = cmin;
            }
        }
    }
    let mut nbrs_buf: Vec<u32> = Vec::new();
    let mut n0_buf: Vec<u32> = Vec::new();
    let mut n1_buf: Vec<u32> = Vec::new();
    const MAX_SURGERIES: usize = 2048;
    let mut surgeries = 0usize;
    let mut bfs_stamp: Vec<u32> = Vec::new();
    let mut stamp = 0u32;
    let mut q1: VecDeque<usize> = VecDeque::new();
    let mut q2: VecDeque<usize> = VecDeque::new();

    while alive_faces > target_faces {
        let Some(cand) = heap.pop() else {
            break;
        };
        let (v0, v1) = (cand.v0 as usize, cand.v1 as usize);
        if !vert_alive[v0] || !vert_alive[v1] || v0 == v1 {
            continue;
        }
        if vert_ver[v0] != cand.ver0 || vert_ver[v1] != cand.ver1 {
            continue;
        }

        // Link condition: prevent non-manifold fin/double-triangle collapses
        n0_buf.clear();
        let mut shared_tris = 0usize;
        for &ti in &v2t[v0] {
            if !tri_alive[ti] {
                continue;
            }
            let t = tris[ti];
            let has1 = t[0] == cand.v1 || t[1] == cand.v1 || t[2] == cand.v1;
            if has1 {
                shared_tris += 1;
            }
            for k in 0..3 {
                if t[k] != cand.v0 && t[k] != cand.v1 {
                    n0_buf.push(t[k]);
                }
            }
        }
        if shared_tris == 0 {
            continue;
        }
        if !comp_min.is_empty() {
            let cid = comp_of_vert[v0] as usize;
            if cid < comp_min.len() && comp_faces[cid].saturating_sub(shared_tris) < comp_min[cid] {
                continue;
            }
        }
        n0_buf.sort_unstable();
        let v0_bdry = has_boundary_nbr(&n0_buf);
        n0_buf.dedup();
        n1_buf.clear();
        for &ti in &v2t[v1] {
            if !tri_alive[ti] {
                continue;
            }
            let t = tris[ti];
            for k in 0..3 {
                if t[k] != cand.v0 && t[k] != cand.v1 {
                    n1_buf.push(t[k]);
                }
            }
        }
        n1_buf.sort_unstable();
        let v1_bdry = has_boundary_nbr(&n1_buf);
        n1_buf.dedup();
        if shared_tris >= 2 && v0_bdry && v1_bdry {
            continue;
        }
        let mut common = 0usize;
        let (mut i, mut j) = (0usize, 0usize);
        while i < n0_buf.len() && j < n1_buf.len() {
            match n0_buf[i].cmp(&n1_buf[j]) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    common += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        if common > shared_tris {
            if shared_tris == 2
                && !v0_bdry
                && !v1_bdry
                && surgeries < MAX_SURGERIES
                && len3(sub3(pos[v1], pos[v0])) <= max_handle_edge
            {
                let mut opp = [u32::MAX; 2];
                let mut n_opp = 0usize;
                for &ti in &v2t[v0] {
                    if !tri_alive[ti] {
                        continue;
                    }
                    let t = tris[ti];
                    if t[0] == cand.v1 || t[1] == cand.v1 || t[2] == cand.v1 {
                        for k in 0..3 {
                            if t[k] != cand.v0 && t[k] != cand.v1 && n_opp < 2 {
                                opp[n_opp] = t[k];
                                n_opp += 1;
                            }
                        }
                    }
                }
                nbrs_buf.clear();
                let (mut ci, mut cj) = (0usize, 0usize);
                while ci < n0_buf.len() && cj < n1_buf.len() {
                    match n0_buf[ci].cmp(&n1_buf[cj]) {
                        Ordering::Less => ci += 1,
                        Ordering::Greater => cj += 1,
                        Ordering::Equal => {
                            let c = n0_buf[ci];
                            ci += 1;
                            cj += 1;
                            if (0..n_opp).any(|k| opp[k] == c) {
                                continue;
                            }
                            if len3(sub3(pos[c as usize], pos[v0])) <= max_handle_edge
                                && len3(sub3(pos[c as usize], pos[v1])) <= max_handle_edge
                            {
                                nbrs_buf.push(c);
                            }
                        }
                    }
                }
                let mut cut_verts = None;
                let mut cut_c = 0u32;
                for &c in &nbrs_buf {
                    if let Some(v2) = try_cut_handle_3cycle(
                        cand.v0,
                        cand.v1,
                        c,
                        mesh_diag,
                        planar_weight,
                        has_custom_weights,
                        &mut pos,
                        &mut quadrics,
                        &mut v_weight,
                        &mut vert_alive,
                        &mut vert_ver,
                        &mut v2t,
                        &mut tris,
                        &mut tri_alive,
                        &mut alive_faces,
                        &mut bfs_stamp,
                        &mut stamp,
                        &mut q1,
                        &mut q2,
                    ) {
                        cut_verts = Some(v2);
                        cut_c = c;
                        break;
                    }
                }
                if let Some([a2, b2, c2]) = cut_verts {
                    surgeries += 1;
                    if !comp_min.is_empty() {
                        let cid = comp_of_vert[v0];
                        while comp_of_vert.len() < pos.len() {
                            comp_of_vert.push(cid);
                        }
                        if (cid as usize) < comp_faces.len() {
                            comp_faces[cid as usize] += 2;
                        }
                    }
                    for &u in &[cand.v0, cand.v1, cut_c, a2, b2, c2] {
                        nbrs_buf.clear();
                        for &ti in &v2t[u as usize] {
                            if !tri_alive[ti] {
                                continue;
                            }
                            let t = tris[ti];
                            for k in 0..3 {
                                if t[k] != u && vert_alive[t[k] as usize] {
                                    nbrs_buf.push(t[k]);
                                }
                            }
                        }
                        nbrs_buf.sort_unstable();
                        nbrs_buf.dedup();
                        for &nb in &nbrs_buf {
                            heap.push(make_cand(u, nb, &pos, &quadrics, &vert_ver, &v_weight));
                        }
                    }
                }
            }
            continue;
        }

        // Reject fold-overs (face normal flip > 90 deg)
        let mut flipped = false;
        for &ti in v2t[v0].iter().chain(v2t[v1].iter()) {
            if !tri_alive[ti] {
                continue;
            }
            let t = tris[ti];
            let has0 = t[0] == cand.v0 || t[1] == cand.v0 || t[2] == cand.v0;
            let has1 = t[0] == cand.v1 || t[1] == cand.v1 || t[2] == cand.v1;
            if has0 && has1 {
                continue;
            }
            let old_n = cross3(
                sub3(pos[t[1] as usize], pos[t[0] as usize]),
                sub3(pos[t[2] as usize], pos[t[0] as usize]),
            );
            let p_a = if t[0] == cand.v0 || t[0] == cand.v1 { cand.pos } else { pos[t[0] as usize] };
            let p_b = if t[1] == cand.v0 || t[1] == cand.v1 { cand.pos } else { pos[t[1] as usize] };
            let p_c = if t[2] == cand.v0 || t[2] == cand.v1 { cand.pos } else { pos[t[2] as usize] };
            let new_n = cross3(sub3(p_b, p_a), sub3(p_c, p_a));
            if dot3(old_n, old_n) > 1e-24 && dot3(old_n, new_n) <= 0.0 {
                flipped = true;
                break;
            }
        }
        if flipped {
            continue;
        }

        // Collapse v1 -> v0
        pos[v0] = cand.pos;
        let q1 = quadrics[v1];
        quadrics[v0].add(&q1);
        v_weight[v0] = v_weight[v0].max(v_weight[v1]);
        vert_alive[v1] = false;
        vert_ver[v0] = vert_ver[v0].wrapping_add(1);

        let moved = std::mem::take(&mut v2t[v1]);
        for ti in moved {
            if !tri_alive[ti] {
                continue;
            }
            let t = &mut tris[ti];
            for k in 0..3 {
                if t[k] == cand.v1 {
                    t[k] = cand.v0;
                }
            }
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                tri_alive[ti] = false;
                alive_faces -= 1;
                if !comp_min.is_empty() {
                    let cid = comp_of_vert[v0] as usize;
                    if cid < comp_faces.len() {
                        comp_faces[cid] = comp_faces[cid].saturating_sub(1);
                    }
                }
            } else {
                v2t[v0].push(ti);
            }
        }
        v2t[v0].retain(|&ti| {
            if !tri_alive[ti] {
                return false;
            }
            let t = tris[ti];
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                tri_alive[ti] = false;
                alive_faces -= 1;
                if !comp_min.is_empty() {
                    let cid = comp_of_vert[v0] as usize;
                    if cid < comp_faces.len() {
                        comp_faces[cid] = comp_faces[cid].saturating_sub(1);
                    }
                }
                return false;
            }
            true
        });

        // Re-score incident edges around v0
        nbrs_buf.clear();
        for &ti in &v2t[v0] {
            let t = tris[ti];
            for k in 0..3 {
                if t[k] != cand.v0 && vert_alive[t[k] as usize] {
                    nbrs_buf.push(t[k]);
                }
            }
        }
        nbrs_buf.sort_unstable();
        nbrs_buf.dedup();
        for &nb in &nbrs_buf {
            heap.push(make_cand(cand.v0, nb, &pos, &quadrics, &vert_ver, &v_weight));
        }
    }

    let mut out_idx = Vec::with_capacity(alive_faces * 3);
    for (ti, t) in tris.iter().enumerate() {
        if tri_alive[ti] && t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
            out_idx.push(t[0]);
            out_idx.push(t[1]);
            out_idx.push(t[2]);
        }
    }
    let mut out = compact_mesh(&pos, &out_idx);
    compute_smooth_normals(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qem_decimate_grid() {
        // 16x16 subdivided grid (512 tris) -> decimate to 64 tris
        let n = 17usize;
        let mut pos = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let fx = x as f32 / (n - 1) as f32 - 0.5;
                let fy = y as f32 / (n - 1) as f32 - 0.5;
                let fz = 0.1 * (fx * 6.0).sin() * (fy * 6.0).cos();
                pos.push([fx, fy, fz]);
            }
        }
        let mut idx = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i00 = (y * n + x) as u32;
                let i10 = (y * n + x + 1) as u32;
                let i01 = ((y + 1) * n + x) as u32;
                let i11 = ((y + 1) * n + x + 1) as u32;
                idx.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }
        let m = MeshData { positions: pos, indices: idx, ..Default::default() };
        let dec = decimate_qem(&m, 64, None, 0.0);
        assert!(dec.indices.len() / 3 <= 70 && dec.indices.len() / 3 >= 40);
    }

    fn flat_grid(n: usize) -> MeshData {
        let mut pos = Vec::new();
        for y in 0..n {
            for x in 0..n {
                pos.push([x as f32 / (n - 1) as f32 - 0.5, y as f32 / (n - 1) as f32 - 0.5, 0.0]);
            }
        }
        let mut idx = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i00 = (y * n + x) as u32;
                let i10 = (y * n + x + 1) as u32;
                let i01 = ((y + 1) * n + x) as u32;
                let i11 = ((y + 1) * n + x + 1) as u32;
                idx.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }
        MeshData { positions: pos, indices: idx, ..Default::default() }
    }

    fn mean_min_angle_deg(m: &MeshData) -> f64 {
        let mut sum = 0.0;
        let tris: Vec<&[u32]> = m.indices.chunks_exact(3).collect();
        for t in &tris {
            let p = [m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]];
            let mut mn = 180.0f64;
            for k in 0..3 {
                let a = sub3(p[(k + 1) % 3], p[k]);
                let b = sub3(p[(k + 2) % 3], p[k]);
                let c = (dot3(a, b) as f64 / (len3(a) as f64 * len3(b) as f64).max(1e-12)).clamp(-1.0, 1.0);
                mn = mn.min(c.acos().to_degrees());
            }
            sum += mn;
        }
        sum / tris.len().max(1) as f64
    }

    #[test]
    fn planar_weight_keeps_flat_areas_in_even_triangles() {
        let m = flat_grid(33);
        let plain = decimate_qem(&m, 200, None, 0.0);
        let planar = decimate_qem(&m, 200, None, 0.0005);
        let nf = planar.indices.len() / 3;
        assert!((150..=220).contains(&nf), "{} faces", nf);
        assert!(planar.positions.iter().all(|p| p[2].abs() < 1e-6), "left the plane");
        let (a0, a1) = (mean_min_angle_deg(&plain), mean_min_angle_deg(&planar));
        assert!(a1 >= a0 - 0.5, "planar weight made triangles thinner: {:.1} -> {:.1} deg", a0, a1);
    }

    #[test]
    fn test_ensure_outward_winding_flips_inverted_cube() {
        let positions = vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        // Intentionally inverted (CW / negative volume) cube
        let indices = vec![
            0, 1, 2, 0, 2, 3,
            4, 6, 5, 4, 7, 6,
            0, 5, 1, 0, 4, 5,
            2, 7, 3, 2, 6, 7,
            0, 7, 4, 0, 3, 7,
            1, 6, 2, 1, 5, 6,
        ];
        let mut m = MeshData { positions, indices, ..Default::default() };
        ensure_outward_winding(&mut m);
        compute_smooth_normals(&mut m);
        // Every vertex normal on a centered unit cube must point outward (dot(p, n) > 0)
        for (p, n) in m.positions.iter().zip(m.normals.iter()) {
            assert!(dot3(*p, *n) > 0.5, "normal {:?} not outward at {:?}", n, p);
        }
    }

    #[test]
    fn decimate_qem_gives_the_same_mesh_every_run() {
        // A flat grid has many equal-cost collapses, so any order dependence shows up as a different mesh.
        let n = 24usize;
        let mut pos = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                let bump = if (x / 6 + y / 6) % 2 == 0 { 0.0 } else { 0.05 };
                pos.push([x as f32 / n as f32, y as f32 / n as f32, bump]);
            }
        }
        let mut idx = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let a = (y * (n + 1) + x) as u32;
                let b = a + 1;
                let c = a + (n as u32 + 1);
                let d = c + 1;
                idx.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        let m = MeshData { positions: pos, indices: idx, ..Default::default() };
        let first = decimate_qem(&m, 200, None, 0.0);
        for _ in 0..4 {
            let again = decimate_qem(&m, 200, None, 0.0);
            assert_eq!(first.indices, again.indices);
            assert!(first.positions == again.positions);
        }
    }

    fn topo_stats(m: &MeshData) -> (usize, usize, usize, usize, i64) {
        let mut edge_cnt: HashMap<(u32, u32), usize> = HashMap::new();
        let mut v_used: HashSet<u32> = HashSet::new();
        let mut bdry_deg: HashMap<u32, usize> = HashMap::new();
        let mut v2f: HashMap<u32, Vec<usize>> = HashMap::new();
        let nf = m.indices.len() / 3;
        for (fi, tri) in m.indices.chunks_exact(3).enumerate() {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            for &v in &[a, b, c] {
                v_used.insert(v);
                v2f.entry(v).or_default().push(fi);
            }
            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                let k = if u < v { (u, v) } else { (v, u) };
                *edge_cnt.entry(k).or_insert(0) += 1;
            }
        }
        let mut bdry = 0usize;
        let mut nonmanif = 0usize;
        for (&(u, v), &cnt) in &edge_cnt {
            if cnt == 1 {
                bdry += 1;
                *bdry_deg.entry(u).or_insert(0) += 1;
                *bdry_deg.entry(v).or_insert(0) += 1;
            } else if cnt > 2 {
                nonmanif += 1;
            }
        }
        let bowties = bdry_deg.values().filter(|&&d| d > 2).count();
        let mut seen = vec![false; nf];
        let mut comps = 0usize;
        let mut q = VecDeque::new();
        for start in 0..nf {
            if seen[start] {
                continue;
            }
            comps += 1;
            seen[start] = true;
            q.push_back(start);
            while let Some(f) = q.pop_front() {
                for k in 0..3 {
                    let v = m.indices[f * 3 + k];
                    for &nb in &v2f[&v] {
                        if !seen[nb] {
                            seen[nb] = true;
                            q.push_back(nb);
                        }
                    }
                }
            }
        }
        let chi = v_used.len() as i64 - edge_cnt.len() as i64 + nf as i64;
        let genus = if bdry == 0 && nonmanif == 0 {
            comps as i64 - chi / 2
        } else {
            -1
        };
        (bdry, nonmanif, bowties, comps, genus)
    }

    fn dist_point_seg(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
        let ab = sub3(b, a);
        let ap = sub3(p, a);
        let denom = dot3(ab, ab);
        let t = if denom > 1e-12 {
            (dot3(ap, ab) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        len3(sub3(p, add3(a, scale3(ab, t))))
    }

    fn subdivided_cube(n: usize) -> MeshData {
        let mut pos_map: HashMap<(i32, i32, i32), u32> = HashMap::new();
        let mut positions = Vec::new();
        let mut vertex = |p: [f32; 3]| -> u32 {
            let key = (
                (p[0] * 1e5).round() as i32,
                (p[1] * 1e5).round() as i32,
                (p[2] * 1e5).round() as i32,
            );
            *pos_map.entry(key).or_insert_with(|| {
                let id = positions.len() as u32;
                positions.push(p);
                id
            })
        };
        let mut indices = Vec::new();
        // 6 cube faces with outward CCW orientation when viewed from outside
        let axes: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ];
        for (normal, right, up) in axes {
            let base = scale3(normal, 0.5);
            for y in 0..n {
                for x in 0..n {
                    let mut pt = |u: usize, v: usize| -> u32 {
                        let fu = u as f32 / n as f32 - 0.5;
                        let fv = v as f32 / n as f32 - 0.5;
                        vertex(add3(base, add3(scale3(right, fu), scale3(up, fv))))
                    };
                    let a = pt(x, y);
                    let b = pt(x + 1, y);
                    let c = pt(x + 1, y + 1);
                    let d = pt(x, y + 1);
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
        }
        MeshData { positions, indices, ..Default::default() }
    }

    #[test]
    fn marching_cubes_sphere_clean_is_watertight() {
        let res = 64usize;
        let bounds = 1.0f32;
        let scale = (2.0 * bounds) / (res - 1) as f32;
        let mut grid = vec![0.0f32; res * res * res];
        for x in 0..res {
            for y in 0..res {
                for z in 0..res {
                    let p = [x as f32 * scale, y as f32 * scale, z as f32 * scale];
                    grid[(x * res + y) * res + z] = len3(sub3(p, [1.0, 1.0, 1.0])) - 0.72;
                }
            }
        }
        let soup = crate::isosurface::marching_cubes_soup(&grid, res, bounds);
        let indices: Vec<u32> = (0..soup.len() as u32).collect();
        let raw = MeshData { positions: soup, indices, ..Default::default() };
        let clean = clean_highpoly_mesh(&raw);
        assert_eq!(topo_stats(&clean), (0, 0, 0, 1, 0));
        let dec = decimate_qem(&clean, 1000, None, 0.0005);
        assert_eq!(topo_stats(&dec), (0, 0, 0, 1, 0));
    }

    #[test]
    fn decimate_with_open_holes_creates_no_bowtie_pinches() {
        let m = flat_grid(33);
        // Punch two nearby 4x4 grid cutouts (16 boundary edges each, > 8 so fill_small_holes keeps them open)
        let mut keep = Vec::new();
        for y in 0..32usize {
            for x in 0..32usize {
                let in_h1 = (8..12).contains(&x) && (12..16).contains(&y);
                let in_h2 = (14..18).contains(&x) && (12..16).contains(&y);
                let base = (y * 32 + x) * 6;
                if !in_h1 && !in_h2 {
                    keep.extend_from_slice(&m.indices[base..base + 6]);
                }
            }
        }
        let holed = compact_mesh(&m.positions, &keep);
        let dec = decimate_qem(&holed, 200, None, 0.0005);
        let (_bdry, nonmanif, bowties, comps, _) = topo_stats(&dec);
        assert_eq!(nonmanif, 0);
        assert_eq!(bowties, 0);
        assert_eq!(comps, 1);
    }

    #[test]
    fn decimate_closes_tiny_micro_tunnel_without_severing_limb() {
        let res = 64usize;
        let bounds = 1.0f32;
        let scale = (2.0 * bounds) / (res - 1) as f32;
        let mut grid = vec![0.0f32; res * res * res];
        for x in 0..res {
            for y in 0..res {
                for z in 0..res {
                    let p = [x as f32 * scale, y as f32 * scale, z as f32 * scale];
                    let d_body = len3(sub3(p, [1.0, 1.0, 1.0])) - 0.55;
                    let d_finger = dist_point_seg(p, [1.0, 1.45, 1.0], [1.0, 1.92, 1.0]) - 0.055;
                    let d_arch1 = dist_point_seg(p, [0.48, 0.88, 1.0], [0.35, 1.00, 1.0]) - 0.04;
                    let d_arch2 = dist_point_seg(p, [0.35, 1.00, 1.0], [0.48, 1.12, 1.0]) - 0.04;
                    grid[(x * res + y) * res + z] = d_body.min(d_finger).min(d_arch1).min(d_arch2);
                }
            }
        }
        let soup = crate::isosurface::marching_cubes_soup(&grid, res, bounds);
        let indices: Vec<u32> = (0..soup.len() as u32).collect();
        let raw = MeshData { positions: soup, indices, ..Default::default() };
        let clean = clean_highpoly_mesh(&raw);
        let (bdry0, nm0, _, c0, g0) = topo_stats(&clean);
        assert_eq!((bdry0, nm0, c0), (0, 0, 1));
        assert!(g0 >= 1, "expected handle genus >= 1, got {}", g0);

        let dec = decimate_qem(&clean, 300, None, 0.0005);
        let (bdry1, nm1, bw1, c1, g1) = topo_stats(&dec);
        assert_eq!((bdry1, nm1, bw1, c1), (0, 0, 0, 1));
        assert!(g1 < g0, "expected micro-tunnel handle closure: {} -> {}", g0, g1);
        let uniq_1e5: HashSet<(i32, i32, i32)> = dec
            .positions
            .iter()
            .map(|p| (
                (p[0] * 1e5).round() as i32,
                (p[1] * 1e5).round() as i32,
                (p[2] * 1e5).round() as i32,
            ))
            .collect();
        assert_eq!(uniq_1e5.len(), dec.positions.len(), "coincident cut vertices left behind");
        let welded = weld_and_drop_degenerate(&dec);
        let (bdryw, nmw, bww, cw, _) = topo_stats(&welded);
        assert_eq!((bdryw, nmw, bww, cw), (0, 0, 0, 1));
        // marching_cubes_soup centers coordinates around 0 (subtracts `bounds`): sphere top ~0.55, finger tip ~0.97.
        let max_y = dec.positions.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!(max_y >= 0.85, "protruding finger lost: max_y={}", max_y);
    }

    #[test]
    fn fill_small_holes_caps_pinholes_and_preserves_large_openings() {
        let mut m = subdivided_cube(32);
        // Remove a 1-triangle hole (3 edges), an adjacent 2-triangle quad (4 edges),
        // and a large 4x4 patch (32 tris, 16-edge perimeter).
        let drop_tri = |x: usize, y: usize, half: usize| -> usize { (y * 32 + x) * 2 + half };
        let mut drop = HashSet::new();
        drop.insert(drop_tri(5, 5, 0));
        drop.insert(drop_tri(15, 15, 0));
        drop.insert(drop_tri(15, 15, 1));
        for y in 22..26 {
            for x in 22..26 {
                drop.insert(drop_tri(x, y, 0));
                drop.insert(drop_tri(x, y, 1));
            }
        }
        let mut keep = Vec::with_capacity(m.indices.len());
        for (fi, tri) in m.indices.chunks_exact(3).enumerate() {
            if !drop.contains(&fi) {
                keep.extend_from_slice(tri);
            }
        }
        m.indices = keep;
        assert_eq!(topo_stats(&m).0, 3 + 4 + 16);

        let filled = fill_small_holes(&m, 8, 0.05);
        let (bdry, nonmanif, bowties, comps, _) = topo_stats(&filled);
        assert_eq!((bdry, nonmanif, bowties, comps), (16, 0, 0, 1));
        // Positive signed volume proves consistent CCW outward cap orientation.
        let mut vol6 = 0.0f64;
        for tri in filled.indices.chunks_exact(3) {
            let (a, b, c) = (
                filled.positions[tri[0] as usize],
                filled.positions[tri[1] as usize],
                filled.positions[tri[2] as usize],
            );
            vol6 += a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
                + a[1] as f64 * (b[2] as f64 * c[0] as f64 - b[0] as f64 * c[2] as f64)
                + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64);
        }
        assert!(vol6 > 5.0);
    }

    #[test]
    fn decimate_qem_preserves_small_separated_component_floor() {
        // Large host cube (16x16 per face = 3072 tris) + small separated cube (4x4 per face = 192 tris, 0.15x scale).
        let big = subdivided_cube(16);
        let mut small = subdivided_cube(4);
        for p in &mut small.positions {
            p[0] = p[0] * 0.15 + 2.0;
            p[1] = p[1] * 0.15;
            p[2] = p[2] * 0.15;
        }
        let off = big.positions.len() as u32;
        let mut positions = big.positions;
        positions.extend_from_slice(&small.positions);
        let mut indices = big.indices;
        indices.extend(small.indices.iter().map(|&i| i + off));
        let merged = MeshData {
            positions,
            normals: Vec::new(),
            uvs: Vec::new(),
            indices,
            texture_png: None,
            alpha_cutout: false,
        };
        let dec = decimate_qem(&merged, 400, None, 0.0);
        let mut small_tris = 0usize;
        let mut big_tris = 0usize;
        for tri in dec.indices.chunks_exact(3) {
            if dec.positions[tri[0] as usize][0] > 1.0 {
                small_tris += 1;
            } else {
                big_tris += 1;
            }
        }
        assert!(small_tris >= 60, "small separated part should keep its face floor, got {small_tris}");
        assert!(big_tris + small_tris <= 405, "total faces should still respect budget, got {}", big_tris + small_tris);
    }

    #[test]
    fn weld_merges_on_the_1e5_grid_and_keeps_collinear_slivers() {
        // 3 welds into 1 and 4 into 0, [0,4,1] collapses,
        // the collinear sliver [0,1,6] stays intact and vertex 5 is unused.
        let mesh = MeshData {
            positions: vec![
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.000001, 0.0, 0.0],
                [0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [2.0, 0.0, 0.0],
            ],
            indices: vec![0, 1, 2, 4, 3, 2, 0, 4, 1, 0, 1, 6],
            ..Default::default()
        };
        let welded = weld_and_drop_degenerate(&mesh);
        assert_eq!(welded.indices, vec![0, 1, 2, 0, 1, 2, 0, 1, 3]);
        assert_eq!(welded.positions, vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]);
        // Half-way points round away from zero.
        let rounded: Vec<i32> = [0.5f32, -0.5, 1.5, 2.4999].iter().map(|v| v.round() as i32).collect();
        assert_eq!(rounded, vec![1, -1, 2, 2]);
    }
}
