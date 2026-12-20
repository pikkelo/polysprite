//! Data-driven symmetry fill for unseen atlas texels.
//!
//! Measures mirror symmetry directly on the low-poly mesh surface:
//! 1. Area-weighted surface sampling + ICP plane refinement from world & principal axes.
//! 2. Per-face local region symmetry test so asymmetric accessories (swords, pauldrons) stay untouched.
//! 3. Per unseen island texel on a symmetric face: mirror 3D point & normal, find closest agreeing
//!    island texel within tolerance, and copy its colour as-is when that twin was seen.

use serde::{Deserialize, Serialize};

pub const TOL: f64 = 0.012;
pub const NORMAL_COS: f64 = 0.80;
pub const MIN_SCORE: f64 = 0.45;
pub const REGION_FRAC: f64 = 0.05;
pub const REGION_MIN: f64 = 0.60;
pub const MAX_PLANES: usize = 2;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MirrorPlane {
    pub normal: [f64; 3],
    pub offset: f64,
    pub score: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlaneStats {
    pub normal: [f64; 3],
    pub offset: f64,
    pub score: f64,
    pub region_faces_pct: f64,
    pub candidates: usize,
    pub copied: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SymFillStats {
    pub planes: Vec<PlaneStats>,
    pub unseen: usize,
    pub mirrored: usize,
}

// --- Lightweight deterministic PRNG (splitmix64) ---

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

// --- Vector math helpers ---

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[inline]
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn mirror_point(p: [f64; 3], n: [f64; 3], d: f64) -> [f64; 3] {
    let s = 2.0 * (dot3(p, n) - d);
    [p[0] - s * n[0], p[1] - s * n[1], p[2] - s * n[2]]
}

#[inline]
fn reflect_dir(v: [f64; 3], n: [f64; 3]) -> [f64; 3] {
    let s = 2.0 * dot3(v, n);
    [v[0] - s * n[0], v[1] - s * n[1], v[2] - s * n[2]]
}

fn median_f64(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, m, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *m;
    if n % 2 == 1 {
        hi
    } else {
        let lo = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

// --- Flat 3D KD-Tree (zero external deps, O(log N) queries) ---

#[derive(Clone, Copy)]
struct KdNode {
    point: [f64; 3],
    orig_idx: usize,
    axis: u8,
    left: i32,
    right: i32,
}

pub struct KdTree3 {
    nodes: Vec<KdNode>,
}

impl KdTree3 {
    pub fn build(points: &[[f64; 3]]) -> Self {
        let mut indices: Vec<usize> = (0..points.len()).collect();
        let mut nodes = Vec::with_capacity(points.len());
        if !indices.is_empty() {
            Self::build_rec(points, &mut indices, 0, &mut nodes);
        }
        Self { nodes }
    }

    fn build_rec(
        points: &[[f64; 3]],
        slice: &mut [usize],
        depth: usize,
        nodes: &mut Vec<KdNode>,
    ) -> i32 {
        if slice.is_empty() {
            return -1;
        }
        let axis = (depth % 3) as usize;
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |&a, &b| points[a][axis].total_cmp(&points[b][axis]));
        let orig = slice[mid];
        let my_idx = nodes.len() as i32;
        nodes.push(KdNode {
            point: points[orig],
            orig_idx: orig,
            axis: axis as u8,
            left: -1,
            right: -1,
        });
        let (left_sl, rest) = slice.split_at_mut(mid);
        let right_sl = &mut rest[1..];
        let l = Self::build_rec(points, left_sl, depth + 1, nodes);
        let r = Self::build_rec(points, right_sl, depth + 1, nodes);
        nodes[my_idx as usize].left = l;
        nodes[my_idx as usize].right = r;
        my_idx
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return `(euclidean_dist, orig_idx)` of nearest point.
    pub fn nearest_one(&self, q: [f64; 3]) -> (f64, usize) {
        if self.nodes.is_empty() {
            return (f64::INFINITY, 0);
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_idx = 0usize;
        let mut stack = [(0i32, 0.0f64); 64];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (ni_i32, lb_d2) = stack[sp];
            if lb_d2 >= best_d2 {
                continue;
            }
            let ni = ni_i32 as usize;
            let node = &self.nodes[ni];
            let d2 = dist_sq3(q, node.point);
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = node.orig_idx;
            }
            let diff = q[node.axis as usize] - node.point[node.axis as usize];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let d2_plane = diff * diff;
            if far >= 0 && d2_plane < best_d2 && sp < stack.len() {
                stack[sp] = (far, d2_plane);
                sp += 1;
            }
            if near >= 0 && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
        (best_d2.sqrt(), best_idx)
    }

    /// Squared search bound for callers that only keep hits with `dist <= max_dist`. It is a hair
    /// larger than `max_dist²`, so a hit the caller would accept is never cut off by rounding.
    pub fn bound_d2(max_dist: f64) -> f64 {
        max_dist * max_dist * (1.0 + 1e-9) + f64::MIN_POSITIVE
    }

    /// `nearest_one` limited to squared distance `< max_d2`. Walks the tree in the same order as
    /// `nearest_one`, so when the nearest point is inside the bound the answer is the same one;
    /// otherwise `None`. A query far from every point returns at once instead of scanning the tree.
    pub fn nearest_one_within(&self, q: [f64; 3], max_d2: f64) -> Option<(f64, usize)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = max_d2;
        let mut best_idx = usize::MAX;
        let mut stack = [(0i32, 0.0f64); 64];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (ni_i32, lb_d2) = stack[sp];
            if lb_d2 >= best_d2 {
                continue;
            }
            let node = &self.nodes[ni_i32 as usize];
            let d2 = dist_sq3(q, node.point);
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = node.orig_idx;
            }
            let diff = q[node.axis as usize] - node.point[node.axis as usize];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let d2_plane = diff * diff;
            if far >= 0 && d2_plane < best_d2 && sp < stack.len() {
                stack[sp] = (far, d2_plane);
                sp += 1;
            }
            if near >= 0 && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
        (best_idx != usize::MAX).then(|| (best_d2.sqrt(), best_idx))
    }

    /// Up to `k` nearest points with squared distance `< max_d2`, ascending by distance; points
    /// at exactly the same distance stay in the order the tree visits them.
    pub fn nearest_k_within(&self, q: [f64; 3], k: usize, max_d2: f64, out: &mut Vec<(f64, usize)>) {
        out.clear();
        if self.nodes.is_empty() || k == 0 {
            return;
        }
        let mut stack = [(0i32, 0.0f64); 64];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (ni_i32, lb_d2) = stack[sp];
            let worst = if out.len() == k { out[k - 1].0 } else { max_d2 };
            if lb_d2 >= worst {
                continue;
            }
            let node = &self.nodes[ni_i32 as usize];
            let d2 = dist_sq3(q, node.point);
            if d2 < worst {
                let pos = out.partition_point(|a| a.0 <= d2);
                if out.len() == k {
                    out.pop();
                }
                out.insert(pos, (d2, node.orig_idx));
            }
            let diff = q[node.axis as usize] - node.point[node.axis as usize];
            let diff2 = diff * diff;
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let worst = if out.len() == k { out[k - 1].0 } else { max_d2 };
            if far >= 0 && diff2 < worst && sp < stack.len() {
                stack[sp] = (far, diff2);
                sp += 1;
            }
            if near >= 0 && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
        for item in out.iter_mut() {
            item.0 = item.0.sqrt();
        }
    }

    /// Return up to `k` nearest `(euclidean_dist, orig_idx)` sorted ascending by distance.
    pub fn nearest_k(&self, q: [f64; 3], k: usize, out: &mut Vec<(f64, usize)>) {
        out.clear();
        if self.nodes.is_empty() || k == 0 {
            return;
        }
        let mut stack = [(0i32, 0.0f64); 64];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (ni_i32, lb_d2) = stack[sp];
            if out.len() == k && lb_d2 >= out[k - 1].0 {
                continue;
            }
            let node = &self.nodes[ni_i32 as usize];
            let d2 = dist_sq3(q, node.point);
            if out.len() < k || d2 < out[k - 1].0 {
                let pos = out
                    .binary_search_by(|a| a.0.total_cmp(&d2))
                    .unwrap_or_else(|e| e);
                if pos < k {
                    if out.len() == k {
                        out.pop();
                    }
                    out.insert(pos, (d2, node.orig_idx));
                }
            }
            let diff = q[node.axis as usize] - node.point[node.axis as usize];
            let diff2 = diff * diff;
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let worst = if out.len() == k {
                out[k - 1].0
            } else {
                f64::INFINITY
            };
            if far >= 0 && diff2 < worst && sp < stack.len() {
                stack[sp] = (far, diff2);
                sp += 1;
            }
            if near >= 0 && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
        for item in out.iter_mut() {
            item.0 = item.0.sqrt();
        }
    }

    /// Collect indices of all points within Euclidean radius `r`.
    pub fn radius_query(&self, q: [f64; 3], r: f64, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() || r < 0.0 {
            return;
        }
        let r2 = r * r;
        let mut stack = [0i32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if dist_sq3(q, node.point) <= r2 {
                out.push(node.orig_idx);
            }
            let diff = q[node.axis as usize] - node.point[node.axis as usize];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            if far >= 0 && diff * diff <= r2 && sp < stack.len() {
                stack[sp] = far;
                sp += 1;
            }
            if near >= 0 && sp < stack.len() {
                stack[sp] = near;
                sp += 1;
            }
        }
    }
}

// --- 3x3 symmetric covariance eigenvectors via Jacobi rotations ---

fn symmetric_3x3_eigenvectors(mut a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut mx = a[0][1].abs();
        if a[0][2].abs() > mx {
            mx = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > mx {
            mx = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if mx < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    // Return the 3 column eigenvectors
    [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ]
}

// --- Area-weighted surface sampling ---

fn surface_samples(
    verts: &[[f64; 3]],
    faces: &[[usize; 3]],
    n: usize,
    seed: u64,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let nf = faces.len();
    if nf == 0 || verts.is_empty() || n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut cdf = Vec::with_capacity(nf);
    let mut fnormals = Vec::with_capacity(nf);
    let mut total_area = 0.0f64;
    for &[i0, i1, i2] in faces {
        let p0 = verts[i0];
        let cr = cross3(sub3(verts[i1], p0), sub3(verts[i2], p0));
        let len = norm3(cr);
        let area = 0.5 * len;
        if area > 0.0 {
            total_area += area;
            fnormals.push([cr[0] / len, cr[1] / len, cr[2] / len]);
        } else {
            fnormals.push([0.0, 0.0, 0.0]);
        }
        cdf.push(total_area);
    }
    if total_area <= 0.0 {
        return (Vec::new(), Vec::new());
    }

    let mut rng = Rng64::new(seed);
    let mut pts = Vec::with_capacity(n);
    let mut nrms = Vec::with_capacity(n);
    for _ in 0..n {
        let u = rng.next_f64() * total_area;
        let fi = match cdf.binary_search_by(|c| c.total_cmp(&u)) {
            Ok(i) => i.min(nf - 1),
            Err(i) => i.min(nf - 1),
        };
        let [i0, i1, i2] = faces[fi];
        let r1 = rng.next_f64().sqrt();
        let r2 = rng.next_f64();
        let a = 1.0 - r1;
        let b = r1 * (1.0 - r2);
        let c = r1 * r2;
        let p0 = verts[i0];
        let p1 = verts[i1];
        let p2 = verts[i2];
        pts.push([
            a * p0[0] + b * p1[0] + c * p2[0],
            a * p0[1] + b * p1[1] + c * p2[1],
            a * p0[2] + b * p1[2] + c * p2[2],
        ]);
        nrms.push(fnormals[fi]);
    }
    (pts, nrms)
}

fn bbox_diag(verts: &[[f64; 3]]) -> f64 {
    if verts.is_empty() {
        return 1.0;
    }
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for p in verts {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    norm3(sub3(mx, mn)).max(1e-8)
}

fn sym_flags(
    tree: &KdTree3,
    pts: &[[f64; 3]],
    nrms: &[[f64; 3]],
    n: [f64; 3],
    d: f64,
    tol_abs: f64,
    normal_cos: f64,
) -> Vec<bool> {
    let mut out = vec![false; pts.len()];
    let max_d2 = KdTree3::bound_d2(tol_abs);
    super::par::par_rows_mut(&mut out, 1, |i0, band| {
        for (off, flag) in band.iter_mut().enumerate() {
            let i = i0 + off;
            let m = mirror_point(pts[i], n, d);
            let Some((dist, j)) = tree.nearest_one_within(m, max_d2) else {
                continue;
            };
            if dist <= tol_abs {
                let rn = reflect_dir(nrms[i], n);
                if dot3(rn, nrms[j]) >= normal_cos {
                    *flag = true;
                }
            }
        }
    });
    out
}

/// Detect up to `max_planes` dominant mirror planes of `(verts, faces)`.
pub fn detect_mirror_planes(
    verts: &[[f64; 3]],
    faces: &[[usize; 3]],
    samples: usize,
    tol: f64,
    normal_cos: f64,
    min_score: f64,
    max_planes: usize,
    iters: usize,
) -> Vec<MirrorPlane> {
    let (pts, nrms) = surface_samples(verts, faces, samples, 0);
    if pts.len() < 100 {
        return Vec::new();
    }
    let diag = bbox_diag(verts);
    let tol_abs = tol * diag;
    let tree = KdTree3::build(&pts);

    // Candidate planes: world axes + principal axes of sampled points
    let mut cands: Vec<[f64; 3]> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut mean = [0.0f64; 3];
    for p in &pts {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    let inv_n = 1.0 / pts.len() as f64;
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;
    let mut cov = [[0.0f64; 3]; 3];
    for p in &pts {
        let q = sub3(*p, mean);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += q[r] * q[c];
            }
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            cov[r][c] *= inv_n;
        }
    }
    let evecs = symmetric_3x3_eigenvectors(cov);
    for ev in &evecs {
        let l = norm3(*ev);
        if l <= 1e-12 {
            continue;
        }
        let u = [ev[0] / l, ev[1] / l, ev[2] / l];
        if cands.iter().all(|c| dot3(u, *c).abs() < 0.995) {
            cands.push(u);
        }
    }

    let cos_20 = 20.0f64.to_radians().cos();
    let cos_10 = 10.0f64.to_radians().cos();
    let mut proj_buf = Vec::with_capacity(pts.len());
    let mut mid_buf = Vec::with_capacity(pts.len());
    let mut twin_buf: Vec<u32> = Vec::with_capacity(pts.len());
    let mut found: Vec<MirrorPlane> = Vec::with_capacity(cands.len());

    for cand in cands {
        let mut n = cand;
        proj_buf.clear();
        for p in &pts {
            proj_buf.push(dot3(*p, n));
        }
        let mut d = median_f64(&mut proj_buf);

        for it in 0..iters {
            let gate = tol_abs.max((0.08 - 0.009 * it as f64) * diag);
            let mut good_count = 0usize;
            let mut sum_v = [0.0f64; 3];
            let mut close_count = 0usize;
            mid_buf.clear();

            // The nearest-point lookups run in parallel; the sums below are then folded in
            // sample order, so they come out the same.
            let gate_d2 = KdTree3::bound_d2(gate);
            twin_buf.clear();
            twin_buf.resize(pts.len(), u32::MAX);
            {
                let (pts_ref, tree_ref) = (&pts, &tree);
                super::par::par_rows_mut(&mut twin_buf, 1, |i0, band| {
                    for (off, slot) in band.iter_mut().enumerate() {
                        let m = mirror_point(pts_ref[i0 + off], n, d);
                        if let Some((dist, j)) = tree_ref.nearest_one_within(m, gate_d2) {
                            if dist <= gate {
                                *slot = j as u32;
                            }
                        }
                    }
                });
            }
            for (pi, &pg) in pts.iter().enumerate() {
                let j = twin_buf[pi];
                if j == u32::MAX {
                    continue;
                }
                let j = j as usize;
                good_count += 1;
                let q = pts[j];
                let vec = sub3(pg, q);
                let proj = dot3(vec, n);
                if proj.abs() > 0.02 * diag {
                    let sgn = if proj >= 0.0 { 1.0 } else { -1.0 };
                    let vf = [vec[0] * sgn, vec[1] * sgn, vec[2] * sgn];
                    let vl = norm3(vf);
                    if vl > 1e-12 {
                        let vn = [vf[0] / vl, vf[1] / vl, vf[2] / vl];
                        if dot3(vn, n) > cos_20 {
                            sum_v[0] += vf[0];
                            sum_v[1] += vf[1];
                            sum_v[2] += vf[2];
                            close_count += 1;
                        }
                    }
                }
                mid_buf.push([0.5 * (pg[0] + q[0]), 0.5 * (pg[1] + q[1]), 0.5 * (pg[2] + q[2])]);
            }
            if good_count < 50 {
                break;
            }
            if close_count > 50 {
                let sl = norm3(sum_v);
                if sl > 1e-12 {
                    let n_new = [sum_v[0] / sl, sum_v[1] / sl, sum_v[2] / sl];
                    if dot3(n_new, n) > cos_10 {
                        n = n_new;
                    }
                }
            }
            proj_buf.clear();
            for mp in &mid_buf {
                proj_buf.push(dot3(*mp, n));
            }
            d = median_f64(&mut proj_buf);
        }

        let flags = sym_flags(&tree, &pts, &nrms, n, d, tol_abs, normal_cos);
        let sym_cnt = flags.iter().filter(|&&b| b).count();
        let score = sym_cnt as f64 / pts.len() as f64;
        found.push(MirrorPlane {
            normal: n,
            offset: d,
            score,
        });
    }

    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out: Vec<MirrorPlane> = Vec::new();
    for r in found {
        if r.score < min_score {
            continue;
        }
        if out.iter().any(|o| dot3(r.normal, o.normal).abs() > 0.97) {
            continue;
        }
        out.push(r);
        if out.len() >= max_planes {
            break;
        }
    }
    out
}

/// Per-face boolean mask: true when at least `region_min` of surface samples within
/// `region_frac * diag` of the face centroid are symmetric across `plane`.
fn region_symmetric(
    verts: &[[f64; 3]],
    faces: &[[usize; 3]],
    plane: &MirrorPlane,
    tol: f64,
    normal_cos: f64,
    region_frac: f64,
    region_min: f64,
    samples: usize,
) -> Vec<bool> {
    let (pts, nrms) = surface_samples(verts, faces, samples, 1);
    if pts.is_empty() {
        return vec![false; faces.len()];
    }
    let diag = bbox_diag(verts);
    let tree = KdTree3::build(&pts);
    let flags = sym_flags(
        &tree,
        &pts,
        &nrms,
        plane.normal,
        plane.offset,
        tol * diag,
        normal_cos,
    );
    let radius = region_frac * diag;
    let mut nb = Vec::new();
    let mut reg = vec![false; faces.len()];
    for (fi, &[i0, i1, i2]) in faces.iter().enumerate() {
        let cen = [
            (verts[i0][0] + verts[i1][0] + verts[i2][0]) / 3.0,
            (verts[i0][1] + verts[i1][1] + verts[i2][1]) / 3.0,
            (verts[i0][2] + verts[i1][2] + verts[i2][2]) / 3.0,
        ];
        tree.radius_query(cen, radius, &mut nb);
        if !nb.is_empty() {
            let sym_cnt = nb.iter().filter(|&&id| flags[id]).count();
            if (sym_cnt as f64 / nb.len() as f64) >= region_min {
                reg[fi] = true;
            }
        }
    }
    reg
}

/// Copy the colour of each unseen island texel's seen mirror twin.
///
/// - `tex_rgb`: `[h * w * 3]` u8 RGB atlas (modified in place into returned Vec)
/// - `seen`: `[h * w]` bool camera-seen mask
/// - `fid`: `[h * w]` i32 face id per texel (`-1` = gutter)
/// - `texel_pos`: `[h * w]` `[f32; 3]` 3D surface point per texel (same coord frame as `verts`)
/// - `face_normals`: `[nf]` `[f32; 3]` unit face normals
/// - `verts`, `faces`: mesh geometry in the same coordinate frame as `texel_pos`
///
/// Returns `(filled_rgb, mirrored_mask, stats)`.
pub fn mirror_fill(
    tex_rgb: &[u8],
    seen: &[bool],
    fid: &[i32],
    texel_pos: &[[f32; 3]],
    face_normals: &[[f32; 3]],
    verts: &[[f32; 3]],
    faces: &[[usize; 3]],
) -> (Vec<u8>, Vec<bool>, SymFillStats) {
    let hw = seen.len();
    let mut out = tex_rgb.to_vec();
    let mut mirrored = vec![false; hw];
    let mut stats = SymFillStats::default();

    let mut todo_count = 0usize;
    let mut seen_in_count = 0usize;
    let mut left = vec![false; hw];
    for p in 0..hw {
        if fid[p] >= 0 {
            if seen[p] {
                seen_in_count += 1;
            } else {
                left[p] = true;
                todo_count += 1;
            }
        }
    }
    stats.unseen = todo_count;
    if todo_count == 0 || seen_in_count == 0 {
        return (out, mirrored, stats);
    }

    let timing = std::env::var_os("POLYSPRITE_BAKE_TIMING").is_some();
    let mut stage_t0 = std::time::Instant::now();
    let mut stage = |name: &str| {
        if timing {
            eprintln!("[BAKE-TIMING]   symfill {:<14} {:>8.1} ms", name, stage_t0.elapsed().as_secs_f64() * 1000.0);
        }
        stage_t0 = std::time::Instant::now();
    };
    let v64: Vec<[f64; 3]> = verts
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let planes = detect_mirror_planes(
        &v64,
        faces,
        24_000,
        TOL,
        NORMAL_COS,
        MIN_SCORE,
        MAX_PLANES,
        8,
    );
    if planes.is_empty() {
        return (out, mirrored, stats);
    }

    stage("detect planes");
    let diag = bbox_diag(&v64);
    let tol_abs = TOL * diag;

    // Build KD-Tree over island texel 3D positions
    let mut isl_idx = Vec::new();
    let mut isl_pts = Vec::new();
    for p in 0..hw {
        if fid[p] >= 0 {
            isl_idx.push(p);
            let tp = texel_pos[p];
            isl_pts.push([tp[0] as f64, tp[1] as f64, tp[2] as f64]);
        }
    }
    if isl_idx.is_empty() {
        return (out, mirrored, stats);
    }
    let tree = KdTree3::build(&isl_pts);
    let k_query = 8usize.min(isl_idx.len());
    // Twins farther than `tol_abs` are rejected below, so the search stops at that distance.
    let twin_d2 = KdTree3::bound_d2(tol_abs);
    stage("kd-tree build");

    for plane in &planes {
        let reg = region_symmetric(
            &v64,
            faces,
            plane,
            TOL,
            NORMAL_COS,
            REGION_FRAC,
            REGION_MIN,
            24_000,
        );
        let reg_pct = if reg.is_empty() {
            0.0
        } else {
            100.0 * (reg.iter().filter(|&&b| b).count() as f64) / (reg.len() as f64)
        };
        stage("region");
        let n = plane.normal;
        let d = plane.offset;
        let mut candidates = 0usize;
        let mut copied = 0usize;

        // Twin lookup per texel is read-only (tree, normals, `left` at its own index), so it runs
        // in parallel bands. Encoding: 0 = not a candidate, 1 = candidate without a twin,
        // 2 + texel = twin found.
        let mut twin_of = vec![0u32; hw];
        {
            let left_ref = &left;
            let reg_ref = &reg;
            let tree_ref = &tree;
            let isl_idx_ref = &isl_idx;
            super::par::par_rows_mut(&mut twin_of, 1, |p0, band| {
                let mut knn_buf: Vec<(f64, usize)> = Vec::with_capacity(k_query);
                for (off, slot) in band.iter_mut().enumerate() {
                    let p = p0 + off;
                    if !left_ref[p] {
                        continue;
                    }
                    let fi = fid[p] as usize;
                    if fi >= reg_ref.len() || !reg_ref[fi] {
                        continue;
                    }
                    *slot = 1;
                    let tp = texel_pos[p];
                    let m = mirror_point([tp[0] as f64, tp[1] as f64, tp[2] as f64], n, d);
                    let fn_p = face_normals[fi];
                    let nq = reflect_dir([fn_p[0] as f64, fn_p[1] as f64, fn_p[2] as f64], n);

                    tree_ref.nearest_k_within(m, k_query, twin_d2, &mut knn_buf);
                    for &(dist, local_j) in &knn_buf {
                        if dist > tol_abs {
                            break;
                        }
                        let cand_texel = isl_idx_ref[local_j];
                        let cfi = fid[cand_texel] as usize;
                        let cfn = face_normals[cfi];
                        let agree =
                            dot3(nq, [cfn[0] as f64, cfn[1] as f64, cfn[2] as f64]) >= NORMAL_COS;
                        if agree {
                            *slot = 2 + cand_texel as u32;
                            break;
                        }
                    }
                }
            });
        }
        for p in 0..hw {
            let code = twin_of[p];
            if code == 0 {
                continue;
            }
            candidates += 1;
            if code >= 2 {
                let twin = (code - 2) as usize;
                if seen[twin] {
                    out[p * 3] = tex_rgb[twin * 3];
                    out[p * 3 + 1] = tex_rgb[twin * 3 + 1];
                    out[p * 3 + 2] = tex_rgb[twin * 3 + 2];
                    mirrored[p] = true;
                    left[p] = false;
                    copied += 1;
                }
            }
        }

        stage("twin queries");
        stats.planes.push(PlaneStats {
            normal: n,
            offset: d,
            score: plane.score,
            region_faces_pct: reg_pct,
            candidates,
            copied,
        });
        stats.mirrored += copied;
    }

    (out, mirrored, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric_box() -> (Vec<[f32; 3]>, Vec<[usize; 3]>, Vec<[f32; 3]>) {
        // Centered 1x2x0.5 box symmetric across X=0, Y=0, Z=0
        let v = vec![
            [-0.5, -1.0, -0.25],
            [0.5, -1.0, -0.25],
            [0.5, 1.0, -0.25],
            [-0.5, 1.0, -0.25],
            [-0.5, -1.0, 0.25],
            [0.5, -1.0, 0.25],
            [0.5, 1.0, 0.25],
            [-0.5, 1.0, 0.25],
        ];
        let f = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        let fnrm: Vec<[f32; 3]> = f
            .iter()
            .map(|&[a, b, c]| {
                let p0 = [v[a][0] as f64, v[a][1] as f64, v[a][2] as f64];
                let p1 = [v[b][0] as f64, v[b][1] as f64, v[b][2] as f64];
                let p2 = [v[c][0] as f64, v[c][1] as f64, v[c][2] as f64];
                let cr = cross3(sub3(p1, p0), sub3(p2, p0));
                let l = norm3(cr).max(1e-12);
                [(cr[0] / l) as f32, (cr[1] / l) as f32, (cr[2] / l) as f32]
            })
            .collect();
        (v, f, fnrm)
    }

    #[test]
    fn test_detect_planes_and_mirror_fill() {
        let (v, f, fnrm) = symmetric_box();
        let v64: Vec<[f64; 3]> = v
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        let planes = detect_mirror_planes(&v64, &f, 16_000, TOL, NORMAL_COS, MIN_SCORE, 2, 6);
        assert!(!planes.is_empty());
        assert!(planes[0].score > 0.85);

        // Two texels on opposite sides of X=0 (faces 8 = -X left, 10 = +X right)
        let tex_rgb = vec![200, 40, 20, 0, 0, 0];
        let seen = vec![true, false];
        let fid = vec![8i32, 10i32];
        let tpos = vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let (out, mirrored, st) = mirror_fill(&tex_rgb, &seen, &fid, &tpos, &fnrm, &v, &f);
        assert_eq!(st.mirrored, 1);
        assert!(mirrored[1]);
        assert_eq!(&out[3..6], &[200, 40, 20]);
    }

    #[test]
    fn mirror_fill_is_identical_serial_and_threaded() {
        let (v, f, fnrm) = symmetric_box();
        let side = 70usize;
        let n = side * side;
        let mut tex_rgb = Vec::with_capacity(2 * n * 3);
        let mut seen = Vec::with_capacity(2 * n);
        let mut fid = Vec::with_capacity(2 * n);
        let mut tpos = Vec::with_capacity(2 * n);
        for half in 0..2 {
            for i in 0..n {
                let y = (i / side) as f32 / side as f32 - 0.5;
                let z = (i % side) as f32 / side as f32 - 0.5;
                if half == 0 {
                    tex_rgb.extend_from_slice(&[(i % 251) as u8, (i % 13 * 19) as u8, (i / 7 % 256) as u8]);
                    seen.push(i % 5 != 0);
                    fid.push(8i32);
                    tpos.push([-0.5, y, z]);
                } else {
                    tex_rgb.extend_from_slice(&[0, 0, 0]);
                    seen.push(false);
                    fid.push(10i32);
                    tpos.push([0.5, y, z]);
                }
            }
        }
        std::env::set_var("POLYSPRITE_THREADS", "1");
        let serial = mirror_fill(&tex_rgb, &seen, &fid, &tpos, &fnrm, &v, &f);
        std::env::set_var("POLYSPRITE_THREADS", "7");
        let threaded = mirror_fill(&tex_rgb, &seen, &fid, &tpos, &fnrm, &v, &f);
        std::env::remove_var("POLYSPRITE_THREADS");
        assert!(serial.2.mirrored > 1000, "expected many mirrored texels, got {}", serial.2.mirrored);
        assert_eq!(serial.2.mirrored, threaded.2.mirrored);
        assert!(serial.0 == threaded.0 && serial.1 == threaded.1);
    }

    #[test]
    fn bounded_kd_searches_match_unbounded_ones() {
        let mut rng = Rng64::new(5);
        let random: Vec<[f64; 3]> =
            (0..4000).map(|_| [rng.next_f64(), rng.next_f64(), rng.next_f64()]).collect();
        // One flat face on a regular grid: a shared coordinate and many equal distances.
        let mut grid = Vec::new();
        for y in 0..60 {
            for x in 0..60 {
                grid.push([x as f64 * 0.125, y as f64 * 0.125, 0.5]);
            }
        }
        for (pts, has_ties) in [(&random, false), (&grid, true)] {
            let tree = KdTree3::build(pts);
            let (mut bounded, mut full) = (Vec::new(), Vec::new());
            for qi in 0..600 {
                let q = match qi % 3 {
                    0 => pts[(qi * 37) % pts.len()],
                    1 => [rng.next_f64() * 8.0, rng.next_f64() * 8.0, rng.next_f64()],
                    _ => [rng.next_f64() * 40.0 - 20.0, rng.next_f64(), 3.0 + rng.next_f64()],
                };
                for &r in &[0.01f64, 0.07, 0.3, 2.0] {
                    let max_d2 = KdTree3::bound_d2(r);

                    let (d, j) = tree.nearest_one(q);
                    let got = tree.nearest_one_within(q, max_d2);
                    if d <= r {
                        assert_eq!(got.map(|(gd, gj)| (gd.to_bits(), gj)), Some((d.to_bits(), j)));
                    } else if let Some((gd, _)) = got {
                        assert!(gd > r, "a hit beyond r must still fail the caller's test");
                    }

                    for k in [1usize, 8] {
                        tree.nearest_k(q, k, &mut full);
                        tree.nearest_k_within(q, k, max_d2, &mut bounded);
                        let want: Vec<(u64, usize)> = full
                            .iter()
                            .filter(|&&(_, fj)| dist_sq3(q, pts[fj]) < max_d2)
                            .map(|&(fd, fj)| (fd.to_bits(), fj))
                            .collect();
                        let have: Vec<(u64, usize)> =
                            bounded.iter().map(|&(bd, bj)| (bd.to_bits(), bj)).collect();
                        if has_ties {
                            // Same distances; equally distant points may come in another order.
                            let wd: Vec<u64> = want.iter().map(|w| w.0).collect();
                            let hd: Vec<u64> = have.iter().map(|h| h.0).collect();
                            assert_eq!(hd, wd, "k={k} r={r} q={q:?}");
                            for &(bd, bj) in &bounded {
                                assert_eq!(bd.to_bits(), dist_sq3(q, pts[bj]).sqrt().to_bits());
                            }
                        } else {
                            assert_eq!(have, want, "k={k} r={r} q={q:?}");
                        }
                    }
                }
            }
        }
    }
}
