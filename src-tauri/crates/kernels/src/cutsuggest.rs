//! Suggest Cuts: geometry-based knife cut proposals that separate fused prop parts.
//!
//! Pure-Rust and procedural:
//! - Watertight triangle-to-voxel shell + 3D border BFS hole-fill (`Solid`)
//! - Vehicle: turret ring + barrel root
//! - Furniture / item / pickup / other: box lid seam (groove, dome, or 60% fallback)
//! - Generic fallback: narrowest interior neck along Y / X / Z
//! - Voxel-carving verification using the exact knife fan SDF (`_region_sdf`).

use std::collections::VecDeque;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};


const RES: usize = 112;
const MIN_PIECE: f64 = 0.004;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CutSpec {
    pub eye: [f64; 3],
    pub r0: [f64; 3],
    pub r1: [f64; 3],
    pub dmin: f64,
    pub dmax: f64,
    pub gap: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SuggestedCut {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub expect: Option<String>,
    pub confidence: f64,
    pub default_on: bool,
    pub why: String,
    pub pieces: Vec<f64>,
    pub cut: CutSpec,
}

fn round_n(v: f64, nd: i32) -> f64 {
    let f = 10.0f64.powi(nd);
    (v * f).round() / f
}

fn round3(v: [f64; 3], nd: i32) -> [f64; 3] {
    [round_n(v[0], nd), round_n(v[1], nd), round_n(v[2], nd)]
}

fn median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[m]
    } else {
        0.5 * (vals[m - 1] + vals[m])
    }
}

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

// ======================================================================================
// Knife fan SDF (matches `knife3d._cut_frame` & `knife3d._region_sdf`)
// ======================================================================================

struct CutFrame {
    eye: [f64; 3],
    n: [f64; 3],
    w0: [f64; 3],
    w1: [f64; 3],
}

fn cut_frame(c: &CutSpec) -> Option<CutFrame> {
    let l0 = norm3(c.r0).max(1e-12);
    let l1 = norm3(c.r1).max(1e-12);
    let r0 = [c.r0[0] / l0, c.r0[1] / l0, c.r0[2] / l0];
    let r1 = [c.r1[0] / l1, c.r1[1] / l1, c.r1[2] / l1];
    let n_raw = cross3(r0, r1);
    let n_len = norm3(n_raw);
    if n_len < 1e-6 {
        return None;
    }
    let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
    let w0 = cross3(n, r0);
    let w1 = cross3(r1, n);
    Some(CutFrame {
        eye: c.eye,
        n,
        w0,
        w1,
    })
}

fn region_sdf_point(p: [f64; 3], fr: &CutFrame, dmin: f64, dmax: f64, gap: f64) -> f64 {
    let d = [p[0] - fr.eye[0], p[1] - fr.eye[1], p[2] - fr.eye[2]];
    let s = dot3(d, fr.n);
    let a0 = dot3(d, fr.w0);
    let a1 = dot3(d, fr.w1);
    let dist = norm3(d);
    (0.5 * gap - s.abs())
        .min(a0)
        .min(a1)
        .min(dist - dmin)
        .min(dmax - dist)
}

// ======================================================================================
// Filled 3D Voxel Grid (`Solid`)
// ======================================================================================

struct Solid {
    nx: usize,
    ny: usize,
    nz: usize,
    pitch: f64,
    origin: [f64; 3],
    occ: Vec<bool>, // flat [x * ny * nz + y * nz + z]
    total: f64,
    shell_share: f64,
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Solid {
    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.ny + y) * self.nz + z
    }

    #[inline]
    fn shape(&self, axis: usize) -> usize {
        match axis {
            0 => self.nx,
            1 => self.ny,
            _ => self.nz,
        }
    }

    #[inline]
    fn coord(&self, axis: usize, k: usize) -> f64 {
        self.origin[axis] + k as f64 * self.pitch
    }

    fn from_mesh(verts: &[[f64; 3]], faces: &[[usize; 3]], res: usize) -> Self {
        let mut vlo = [f64::INFINITY; 3];
        let mut vhi = [f64::NEG_INFINITY; 3];
        for f in faces {
            for &vi in f {
                let p = verts[vi];
                for k in 0..3 {
                    vlo[k] = vlo[k].min(p[k]);
                    vhi[k] = vhi[k].max(p[k]);
                }
            }
        }
        let ext = [vhi[0] - vlo[0], vhi[1] - vlo[1], vhi[2] - vlo[2]];
        let max_ext = ext[0].max(ext[1]).max(ext[2]).max(1e-9);
        let pitch = max_ext / res as f64;
        // 1-voxel padding on both sides along every axis
        let nx = ((ext[0] / pitch).ceil() as usize + 3).max(4);
        let ny = ((ext[1] / pitch).ceil() as usize + 3).max(4);
        let nz = ((ext[2] / pitch).ceil() as usize + 3).max(4);
        let origin = [vlo[0] - pitch, vlo[1] - pitch, vlo[2] - pitch];

        let total_cells = nx * ny * nz;
        let mut shell = vec![false; total_cells];
        let idx = |x: usize, y: usize, z: usize| (x * ny + y) * nz + z;

        // Rasterize each triangle into the voxel shell by dense barycentric subdivision
        let step = 0.45 * pitch;
        for f in faces {
            let a = verts[f[0]];
            let b = verts[f[1]];
            let c = verts[f[2]];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
            let max_edge = norm3(ab).max(norm3(ac)).max(norm3(bc));
            let steps = ((max_edge / step).ceil() as usize).max(1).min(256);
            let inv = 1.0 / steps as f64;
            for i in 0..=steps {
                let u = i as f64 * inv;
                for j in 0..=(steps - i) {
                    let v = j as f64 * inv;
                    let px = a[0] + u * ab[0] + v * ac[0];
                    let py = a[1] + u * ab[1] + v * ac[1];
                    let pz = a[2] + u * ab[2] + v * ac[2];
                    let ix = (((px - origin[0]) / pitch).round() as isize)
                        .clamp(1, nx as isize - 2) as usize;
                    let iy = (((py - origin[1]) / pitch).round() as isize)
                        .clamp(1, ny as isize - 2) as usize;
                    let iz = (((pz - origin[2]) / pitch).round() as isize)
                        .clamp(1, nz as isize - 2) as usize;
                    shell[idx(ix, iy, iz)] = true;
                }
            }
        }

        // 3D 6-connected BFS flood fill from exterior corner (0, 0, 0)
        let mut outside = vec![false; total_cells];
        let mut q = VecDeque::new();
        outside[0] = true;
        q.push_back((0usize, 0usize, 0usize));
        while let Some((x, y, z)) = q.pop_front() {
            let nbrs = [
                (x.wrapping_sub(1), y, z, x > 0),
                (x + 1, y, z, x + 1 < nx),
                (x, y.wrapping_sub(1), z, y > 0),
                (x, y + 1, z, y + 1 < ny),
                (x, y, z.wrapping_sub(1), z > 0),
                (x, y, z + 1, z + 1 < nz),
            ];
            for (nx_, ny_, nz_, ok) in nbrs {
                if !ok {
                    continue;
                }
                let id = idx(nx_, ny_, nz_);
                if !outside[id] && !shell[id] {
                    outside[id] = true;
                    q.push_back((nx_, ny_, nz_));
                }
            }
        }

        let mut occ = vec![false; total_cells];
        let mut solid_cnt = 0usize;
        let mut shell_cnt = 0usize;
        let mut mlo = [usize::MAX; 3];
        let mut mhi = [0usize; 3];
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let id = idx(x, y, z);
                    if shell[id] {
                        shell_cnt += 1;
                    }
                    if !outside[id] {
                        occ[id] = true;
                        solid_cnt += 1;
                        mlo[0] = mlo[0].min(x);
                        mlo[1] = mlo[1].min(y);
                        mlo[2] = mlo[2].min(z);
                        mhi[0] = mhi[0].max(x);
                        mhi[1] = mhi[1].max(y);
                        mhi[2] = mhi[2].max(z);
                    }
                }
            }
        }
        let total = (solid_cnt as f64).max(1.0);
        let shell_share = shell_cnt as f64 / total;
        let (lo, hi) = if solid_cnt > 0 {
            (
                [
                    origin[0] + mlo[0] as f64 * pitch - 0.5 * pitch,
                    origin[1] + mlo[1] as f64 * pitch - 0.5 * pitch,
                    origin[2] + mlo[2] as f64 * pitch - 0.5 * pitch,
                ],
                [
                    origin[0] + mhi[0] as f64 * pitch + 0.5 * pitch,
                    origin[1] + mhi[1] as f64 * pitch + 0.5 * pitch,
                    origin[2] + mhi[2] as f64 * pitch + 0.5 * pitch,
                ],
            )
        } else {
            (vlo, vhi)
        };

        Self {
            nx,
            ny,
            nz,
            pitch,
            origin,
            occ,
            total,
            shell_share,
            lo,
            hi,
        }
    }

    fn profile(&self, axis: usize) -> Vec<f64> {
        let len = self.shape(axis);
        let mut cnt = vec![0usize; len];
        for x in 0..self.nx {
            for y in 0..self.ny {
                for z in 0..self.nz {
                    if self.occ[self.idx(x, y, z)] {
                        let k = match axis {
                            0 => x,
                            1 => y,
                            _ => z,
                        };
                        cnt[k] += 1;
                    }
                }
            }
        }
        let p2 = self.pitch * self.pitch;
        cnt.into_iter().map(|c| c as f64 * p2).collect()
    }

    /// 2D union of layers `k0..k1` along `axis` in `(o0, o1)` order.
    fn layers(&self, axis: usize, k0: usize, k1: usize) -> (usize, usize, Vec<bool>) {
        let (o0, o1) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let n0 = self.shape(o0);
        let n1 = self.shape(o1);
        let mut out = vec![false; n0 * n1];
        let end = k1.max(k0 + 1).min(self.shape(axis));
        for k in k0.min(self.shape(axis))..end {
            for a in 0..n0 {
                for b in 0..n1 {
                    let (x, y, z) = match axis {
                        0 => (k, a, b),
                        1 => (a, k, b),
                        _ => (a, b, k),
                    };
                    if self.occ[self.idx(x, y, z)] {
                        out[a * n1 + b] = true;
                    }
                }
            }
        }
        (n0, n1, out)
    }

    fn box2d(&self, axis: usize, n0: usize, n1: usize, mask: &[bool], open_iter: usize) -> Option<[f64; 4]> {
        if !mask.iter().any(|&v| v) {
            return None;
        }
        let mut cur = mask.to_vec();
        if open_iter > 0 {
            let mut opened = cur.clone();
            // Morphological opening = erode then dilate (3x3 square, `open_iter` times)
            for _ in 0..open_iter {
                let mut er = vec![false; n0 * n1];
                for i in 0..n0 {
                    for j in 0..n1 {
                        if !opened[i * n1 + j] {
                            continue;
                        }
                        let mut all = true;
                        'e: for di in -1isize..=1 {
                            for dj in -1isize..=1 {
                                let ni = i as isize + di;
                                let nj = j as isize + dj;
                                if ni < 0 || nj < 0 || ni >= n0 as isize || nj >= n1 as isize
                                    || !opened[ni as usize * n1 + nj as usize]
                                {
                                    all = false;
                                    break 'e;
                                }
                            }
                        }
                        er[i * n1 + j] = all;
                    }
                }
                opened = er;
            }
            for _ in 0..open_iter {
                let mut dl = vec![false; n0 * n1];
                for i in 0..n0 {
                    for j in 0..n1 {
                        let mut any = false;
                        'd: for di in -1isize..=1 {
                            for dj in -1isize..=1 {
                                let ni = i as isize + di;
                                let nj = j as isize + dj;
                                if ni >= 0 && nj >= 0 && ni < n0 as isize && nj < n1 as isize
                                    && opened[ni as usize * n1 + nj as usize]
                                {
                                    any = true;
                                    break 'd;
                                }
                            }
                        }
                        dl[i * n1 + j] = any;
                    }
                }
                opened = dl;
            }
            if opened.iter().any(|&v| v) {
                cur = opened;
            }
        }

        // Largest 4-connected blob
        let mut vis = vec![false; n0 * n1];
        let mut best_blob: Vec<(usize, usize)> = Vec::new();
        for i in 0..n0 {
            for j in 0..n1 {
                if !cur[i * n1 + j] || vis[i * n1 + j] {
                    continue;
                }
                let mut blob = Vec::new();
                let mut q = VecDeque::new();
                vis[i * n1 + j] = true;
                q.push_back((i, j));
                while let Some((ci, cj)) = q.pop_front() {
                    blob.push((ci, cj));
                    for (ni, nj, ok) in [
                        (ci.wrapping_sub(1), cj, ci > 0),
                        (ci + 1, cj, ci + 1 < n0),
                        (ci, cj.wrapping_sub(1), cj > 0),
                        (ci, cj + 1, cj + 1 < n1),
                    ] {
                        if ok && cur[ni * n1 + nj] && !vis[ni * n1 + nj] {
                            vis[ni * n1 + nj] = true;
                            q.push_back((ni, nj));
                        }
                    }
                }
                if blob.len() > best_blob.len() {
                    best_blob = blob;
                }
            }
        }
        if best_blob.is_empty() {
            return None;
        }
        let (mut r0_min, mut r0_max) = (usize::MAX, 0usize);
        let (mut r1_min, mut r1_max) = (usize::MAX, 0usize);
        for (i, j) in best_blob {
            r0_min = r0_min.min(i);
            r0_max = r0_max.max(i);
            r1_min = r1_min.min(j);
            r1_max = r1_max.max(j);
        }
        let (o0, o1) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let h = 0.5 * self.pitch;
        Some([
            self.origin[o0] + r0_min as f64 * self.pitch - h,
            self.origin[o0] + r0_max as f64 * self.pitch + h,
            self.origin[o1] + r1_min as f64 * self.pitch - h,
            self.origin[o1] + r1_max as f64 * self.pitch + h,
        ])
    }

    fn pieces_after(&self, cuts: &[CutSpec]) -> Vec<f64> {
        let frames: Vec<(CutFrame, f64, f64, f64)> = cuts
            .iter()
            .filter_map(|c| {
                let fr = cut_frame(c)?;
                let g = c.gap.max(1.2 * self.pitch);
                Some((fr, c.dmin, c.dmax, g))
            })
            .collect();

        let mut occ = self.occ.clone();
        for x in 0..self.nx {
            let px = self.origin[0] + x as f64 * self.pitch;
            for y in 0..self.ny {
                let py = self.origin[1] + y as f64 * self.pitch;
                for z in 0..self.nz {
                    let id = self.idx(x, y, z);
                    if !occ[id] {
                        continue;
                    }
                    let pz = self.origin[2] + z as f64 * self.pitch;
                    for (fr, dmin, dmax, g) in &frames {
                        if region_sdf_point([px, py, pz], fr, *dmin, *dmax, *g) > 0.0 {
                            occ[id] = false;
                            break;
                        }
                    }
                }
            }
        }

        // 6-connected 3D component labeling
        let mut vis = vec![false; occ.len()];
        let mut shares = Vec::new();
        for x in 0..self.nx {
            for y in 0..self.ny {
                for z in 0..self.nz {
                    let id = self.idx(x, y, z);
                    if !occ[id] || vis[id] {
                        continue;
                    }
                    let mut cnt = 0usize;
                    let mut q = VecDeque::new();
                    vis[id] = true;
                    q.push_back((x, y, z));
                    while let Some((cx, cy, cz)) = q.pop_front() {
                        cnt += 1;
                        let nbrs = [
                            (cx.wrapping_sub(1), cy, cz, cx > 0),
                            (cx + 1, cy, cz, cx + 1 < self.nx),
                            (cx, cy.wrapping_sub(1), cz, cy > 0),
                            (cx, cy + 1, cz, cy + 1 < self.ny),
                            (cx, cy, cz.wrapping_sub(1), cz > 0),
                            (cx, cy, cz + 1, cz + 1 < self.nz),
                        ];
                        for (nx_, ny_, nz_, ok) in nbrs {
                            if !ok {
                                continue;
                            }
                            let nid = self.idx(nx_, ny_, nz_);
                            if occ[nid] && !vis[nid] {
                                vis[nid] = true;
                                q.push_back((nx_, ny_, nz_));
                            }
                        }
                    }
                    let s = cnt as f64 / self.total;
                    if s >= MIN_PIECE {
                        shares.push(round_n(s, 4));
                    }
                }
            }
        }
        shares.sort_by(|a, b| b.total_cmp(a));
        shares
    }
}

fn plane_cut(
    normal_axis: usize,
    depth_axis: usize,
    center: [f64; 3],
    half_u: f64,
    half_v: f64,
    diag: f64,
    gap: f64,
) -> CutSpec {
    let u_axis = 3 - normal_axis - depth_axis;
    let mut v = [0.0; 3];
    v[depth_axis] = 1.0;
    let mut u = [0.0; 3];
    u[u_axis] = 1.0;
    let k = 3.0 * diag.max(1e-6);
    let eye = [
        center[0] - k * v[0],
        center[1] - k * v[1],
        center[2] - k * v[2],
    ];
    let widen = k / (k - half_v).max(1e-6);
    let pa = [
        center[0] - half_u * widen * u[0],
        center[1] - half_u * widen * u[1],
        center[2] - half_u * widen * u[2],
    ];
    let pb = [
        center[0] + half_u * widen * u[0],
        center[1] + half_u * widen * u[1],
        center[2] + half_u * widen * u[2],
    ];
    let d0 = [pa[0] - eye[0], pa[1] - eye[1], pa[2] - eye[2]];
    let d1 = [pb[0] - eye[0], pb[1] - eye[1], pb[2] - eye[2]];
    let l0 = norm3(d0).max(1e-12);
    let l1 = norm3(d1).max(1e-12);
    CutSpec {
        eye,
        r0: [d0[0] / l0, d0[1] / l0, d0[2] / l0],
        r1: [d1[0] / l1, d1[1] / l1, d1[2] / l1],
        dmin: (k - half_v).max(0.0),
        dmax: k + half_v,
        gap,
    }
}

// ======================================================================================
// Heuristic detectors: turret ring, barrel root, lid seam, narrow necks
// ======================================================================================

struct TurretRing {
    y: f64,
    k: usize,
    bx: [f64; 4], // x0, x1, z0, z1
    rel_area: f64,
    climbed: bool,
    confidence: f64,
}

fn turret_ring(s: &Solid) -> Option<TurretRing> {
    let area = s.profile(1);
    let h = s.hi[1] - s.lo[1];
    let occ_k: Vec<usize> = (0..area.len()).filter(|&k| area[k] > 0.0).collect();
    if occ_k.len() < 10 {
        return None;
    }
    let k_lo = occ_k[0];
    let k_hi = *occ_k.last().unwrap();
    let a_hull = (0..area.len())
        .filter(|&k| s.coord(1, k) < s.lo[1] + 0.5 * h)
        .map(|k| area[k])
        .fold(0.0f64, f64::max);
    if a_hull <= 0.0 {
        return None;
    }
    let run = ((0.06 * h / s.pitch).round() as usize).max(2);
    let mut start = None;
    if k_hi > run {
        for k in k_lo..(k_hi - run) {
            if s.coord(1, k) < s.lo[1] + 0.3 * h {
                continue;
            }
            if (k..k + run).all(|j| area[j] > 0.0 && area[j] < 0.6 * a_hull) {
                start = Some(k);
                break;
            }
        }
    }
    let start = start?;
    let top = (start + run.max((0.6 * (k_hi - start) as f64) as usize)).min(area.len());
    let a_turret = if top > start + 1 {
        let mut slice: Vec<f64> = area[start + 1..top].to_vec();
        median(&mut slice)
    } else {
        area[start]
    };
    if a_turret <= 0.0 {
        return None;
    }
    let mut ring = start;
    let limit = (start + (0.2 * h / s.pitch) as usize).min(area.len() - 1);
    while ring < limit && area[ring] > 1.2 * a_turret {
        ring += 1;
    }
    let climbed = ring > start;
    if s.hi[1] - s.coord(1, ring) < 0.12 * h {
        return None;
    }
    let y_ring = s.coord(1, ring) - 0.5 * s.pitch;
    let rel = a_turret / a_hull;
    let k_box = ((0.08 * h / s.pitch).round() as usize).max(2);
    let (n0, n1, lay) = s.layers(1, ring, ring + k_box);
    let bx = s.box2d(1, n0, n1, &lay, 2)?;
    let mut conf = 0.45 + 0.5 * ((0.6 - rel) / 0.4).clamp(0.0, 1.0);
    if climbed {
        conf -= 0.05;
    }
    Some(TurretRing {
        y: y_ring,
        k: ring,
        bx,
        rel_area: rel,
        climbed,
        confidence: conf.clamp(0.0, 0.95),
    })
}

struct BarrelRoot {
    z: f64,
    sgn: i32,
    bx: [f64; 4], // x0, x1, y0, y1
    length: f64,
    confidence: f64,
}

fn barrel_root(s: &Solid, ring: &TurretRing) -> Option<BarrelRoot> {
    let mut total_top = 0usize;
    let mut cnt = vec![0usize; s.nz];
    let mut wx = vec![0.0; s.nz];
    let mut wy = vec![0.0; s.nz];
    for z in 0..s.nz {
        let (mut xmin, mut xmax) = (usize::MAX, 0usize);
        let (mut ymin, mut ymax) = (usize::MAX, 0usize);
        for x in 0..s.nx {
            for y in ring.k..s.ny {
                if s.occ[s.idx(x, y, z)] {
                    cnt[z] += 1;
                    total_top += 1;
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                }
            }
        }
        if cnt[z] > 0 {
            wx[z] = (xmax - xmin + 1) as f64 * s.pitch;
            wy[z] = (ymax - ymin + 1) as f64 * s.pitch;
        }
    }
    if total_top < 50 {
        return None;
    }
    let [_, _, tz0, tz1] = ring.bx;
    let tcz = 0.5 * (tz0 + tz1);
    let mut in_wx = Vec::new();
    let mut in_wy = Vec::new();
    for z in 0..s.nz {
        let zc = s.coord(2, z);
        if zc > tz0 && zc < tz1 && cnt[z] > 0 {
            in_wx.push(wx[z]);
            in_wy.push(wy[z]);
        }
    }
    if in_wx.is_empty() {
        return None;
    }
    let core_x = median(&mut in_wx);
    let core_y = median(&mut in_wy);
    let thin: Vec<bool> = (0..s.nz)
        .map(|z| cnt[z] > 0 && wx[z] < 0.45 * core_x && wy[z] < 0.6 * core_y)
        .collect();
    let length_all = s.hi[2] - s.lo[2];

    let mut best: Option<(i32, usize, f64, f64, f64)> = None; // (sgn, root, cover, length, score)
    for sgn in [1i32, -1i32] {
        let sf = sgn as f64;
        let mut idx: Vec<usize> = (0..s.nz)
            .filter(|&z| s.coord(2, z) * sf > tcz * sf && cnt[z] > 0)
            .collect();
        idx.sort_by(|&a, &b| (s.coord(2, a) * sf).total_cmp(&(s.coord(2, b) * sf)));
        if idx.is_empty() {
            continue;
        }
        let mut root = None;
        let mut run = 0usize;
        let mut misses = 0usize;
        for &k in &idx {
            if thin[k] {
                if root.is_none() {
                    root = Some(k);
                }
                run += 1;
                misses = 0;
            } else if root.is_some() {
                misses += 1;
                if misses > 2 {
                    break;
                }
            }
        }
        let Some(rt) = root else { continue };
        if run < 3 {
            continue;
        }
        let rest: Vec<usize> = idx
            .iter()
            .copied()
            .filter(|&k| (s.coord(2, k) - s.coord(2, rt)) * sf >= 0.0)
            .collect();
        let cover = run as f64 / rest.len().max(1) as f64;
        let length = (s.coord(2, *rest.last().unwrap()) - s.coord(2, rt)).abs() + s.pitch;
        if cover < 0.6 || length < 0.08 * length_all {
            continue;
        }
        let score = run as f64 * if sgn > 0 { 1.0 } else { 0.6 };
        if best.map(|b| score > b.4).unwrap_or(true) {
            best = Some((sgn, rt, cover, length, score));
        }
    }
    let (sgn, root, cover, length, _) = best?;
    let z_root = s.coord(2, root) + sgn as f64 * 0.5 * s.pitch;
    let span_k = ((0.04 * length_all / s.pitch).round() as isize).max(3);
    let k_end = (root as isize + sgn as isize * span_k).clamp(0, s.nz as isize - 1) as usize;
    let (z0, z1) = (root.min(k_end), root.max(k_end));
    let (mut xmin, mut xmax) = (usize::MAX, 0usize);
    let (mut ymin, mut ymax) = (usize::MAX, 0usize);
    let mut any = false;
    for x in 0..s.nx {
        for y in ring.k..s.ny {
            for z in z0..=z1 {
                if s.occ[s.idx(x, y, z)] {
                    any = true;
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                }
            }
        }
    }
    if !any {
        return None;
    }
    let bx0 = s.coord(0, xmin) - 0.5 * s.pitch;
    let bx1 = s.coord(0, xmax) + 0.5 * s.pitch;
    let by0 = s.coord(1, ymin) - 0.5 * s.pitch;
    let by1 = s.coord(1, ymax) + 0.5 * s.pitch;
    let mut thin_wx: Vec<f64> = (0..s.nz).filter(|&z| thin[z]).map(|z| wx[z]).collect();
    let thin_ratio = median(&mut thin_wx) / core_x.max(1e-9);
    let mut conf = 0.5
        + 0.25 * cover.clamp(0.0, 1.0)
        + 0.2 * ((0.45 - thin_ratio) / 0.35).clamp(0.0, 1.0);
    if sgn < 0 {
        conf -= 0.2;
    }
    Some(BarrelRoot {
        z: z_root,
        sgn,
        bx: [bx0, bx1, by0, by1],
        length,
        confidence: conf.clamp(0.0, 0.95),
    })
}

struct LidSeam {
    y: f64,
    how: String,
    confidence: f64,
}

fn lid_seam(s: &Solid) -> Option<LidSeam> {
    let area = s.profile(1);
    let h = s.hi[1] - s.lo[1];
    if h <= 0.0 {
        return None;
    }
    let frac: Vec<f64> = (0..area.len()).map(|k| (s.coord(1, k) - s.lo[1]) / h).collect();
    let body: Vec<usize> = (0..area.len())
        .filter(|&k| frac[k] > 0.1 && frac[k] < 0.5 && area[k] > 0.0)
        .collect();
    if body.len() < 4 {
        return None;
    }
    let mut fill_ratios = Vec::with_capacity(body.len());
    let mut a_body = Vec::with_capacity(body.len());
    for &k in &body {
        let (mut xmin, mut xmax) = (usize::MAX, 0usize);
        let (mut zmin, mut zmax) = (usize::MAX, 0usize);
        for x in 0..s.nx {
            for z in 0..s.nz {
                if s.occ[s.idx(x, k, z)] {
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                    zmin = zmin.min(z);
                    zmax = zmax.max(z);
                }
            }
        }
        let ba = if xmin <= xmax && zmin <= zmax {
            (xmax - xmin + 1) as f64 * (zmax - zmin + 1) as f64 * s.pitch * s.pitch
        } else {
            1e-12
        };
        fill_ratios.push(area[k] / ba.max(1e-12));
        a_body.push(area[k]);
    }
    let fill = median(&mut fill_ratios);
    let mut xz_cnt = 0usize;
    for x in 0..s.nx {
        for z in 0..s.nz {
            if (0..s.ny).any(|y| s.occ[s.idx(x, y, z)]) {
                xz_cnt += 1;
            }
        }
    }
    let footprint = xz_cnt as f64 * s.pitch * s.pitch;
    let mean_a: f64 = a_body.iter().sum::<f64>() / a_body.len() as f64;
    let var_a: f64 = a_body.iter().map(|&a| (a - mean_a).powi(2)).sum::<f64>() / a_body.len() as f64;
    let steady = var_a.sqrt() / mean_a.max(1e-12);
    let a_ref = median(&mut a_body);
    let share = a_ref / footprint.max(1e-12);
    if !(fill > 0.72 && steady < 0.15 && share > 0.55) {
        return None;
    }

    // 1) Groove between 45% and 80% height
    let w = ((0.06 * h / s.pitch).round() as usize).max(2);
    let mut groove: Option<(usize, f64)> = None;
    for k in 0..area.len() {
        if !(frac[k] > 0.45 && frac[k] < 0.8 && area[k] > 0.0) {
            continue;
        }
        let l0 = k.saturating_sub(w);
        let r1 = (k + 1 + w).min(area.len());
        if l0 >= k || k + 1 >= r1 {
            continue;
        }
        let lmax = area[l0..k].iter().copied().fold(0.0f64, f64::max);
        let rmax = area[k + 1..r1].iter().copied().fold(0.0f64, f64::max);
        let dip = 1.0 - area[k] / lmax.min(rmax).max(1e-12);
        if dip > 0.05 && groove.map(|g| dip > g.1).unwrap_or(true) {
            groove = Some((k, dip));
        }
    }
    if let Some((k, dip)) = groove {
        return Some(LidSeam {
            y: s.coord(1, k),
            how: format!("a groove in the side profile ({:.0} % narrower)", dip * 100.0),
            confidence: (0.7 + dip).clamp(0.0, 0.9),
        });
    }

    // 2) Domed / sloped lid
    if let Some(dk) = (0..area.len()).find(|&k| frac[k] > 0.45 && area[k] > 0.0 && area[k] < 0.93 * a_ref) {
        if frac[dk] < 0.97 {
            let y_dome = s.coord(1, dk);
            let y = (y_dome - 0.18 * h).clamp(s.lo[1] + 0.5 * h, s.lo[1] + 0.72 * h);
            return Some(LidSeam {
                y,
                how: format!(
                    "a band below where the lid starts curving ({:.0} % height)",
                    (y_dome - s.lo[1]) / h * 100.0
                ),
                confidence: 0.62,
            });
        }
    }

    Some(LidSeam {
        y: s.lo[1] + 0.6 * h,
        how: "flat box, the usual lid height".into(),
        confidence: 0.45,
    })
}

struct Neck {
    axis: usize,
    pos: f64,
    ratio: f64,
    frac: f64,
    bx: Option<[f64; 4]>,
    confidence: f64,
}

fn find_necks(s: &Solid) -> Vec<Neck> {
    let mut out = Vec::new();
    for axis in [1usize, 0, 2] {
        let a = s.profile(axis);
        let occ_k: Vec<usize> = (0..a.len()).filter(|&k| a[k] > 0.0).collect();
        if occ_k.len() < 12 {
            continue;
        }
        let k0 = occ_k[0];
        let k1 = *occ_k.last().unwrap();
        let n = k1 - k0 + 1;
        let mut sm = vec![0.0; a.len()];
        for k in 0..a.len() {
            let prev = if k > 0 { a[k - 1] } else { 0.0 };
            let next = if k + 1 < a.len() { a[k + 1] } else { 0.0 };
            sm[k] = 0.25 * prev + 0.5 * a[k] + 0.25 * next;
        }
        let total = a.iter().sum::<f64>().max(1.0);
        let mut best: Option<(usize, f64)> = None;
        for k in (k0 + (0.1 * n as f64) as usize)..(k0 + (0.9 * n as f64) as usize) {
            if sm[k] <= 0.0 {
                continue;
            }
            let lmax = sm[k0..k].iter().copied().fold(0.0f64, f64::max);
            let rmax = sm[k + 1..=k1].iter().copied().fold(0.0f64, f64::max);
            let side = lmax.min(rmax);
            if side <= 0.0 {
                continue;
            }
            let ratio = sm[k] / side;
            let ls: f64 = a[k0..k].iter().sum();
            let rs: f64 = a[k + 1..=k1].iter().sum();
            let small_share = ls.min(rs) / total;
            if ratio < 0.45 && small_share > 0.06 && best.map(|b| ratio < b.1).unwrap_or(true) {
                best = Some((k, ratio));
            }
        }
        if let Some((k, ratio)) = best {
            let pos = s.coord(axis, k);
            let (n0, n1, lay) = s.layers(axis, k.saturating_sub(1), k + 2);
            let bx = s.box2d(axis, n0, n1, &lay, 0);
            out.push(Neck {
                axis,
                pos,
                ratio,
                frac: (pos - s.lo[axis]) / (s.hi[axis] - s.lo[axis]).max(1e-12),
                bx,
                confidence: (0.3 + 0.8 * (0.45 - ratio)).clamp(0.2, 0.75),
            });
        }
    }
    out.sort_by(|a, b| a.ratio.total_cmp(&b.ratio));
    out.truncate(2);
    out
}

// ======================================================================================
// Main entry point & API glue
// ======================================================================================

pub fn suggest_cuts(verts: &[[f64; 3]], faces: &[[usize; 3]], category: &str) -> Value {
    if faces.is_empty() {
        return json!({
            "cuts": [],
            "notes": ["The mesh has no triangles."],
            "model": {},
            "pieces_after": [],
        });
    }
    let s = Solid::from_mesh(verts, faces, RES);
    let lo = s.lo;
    let hi = s.hi;
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let diag = norm3(ext).max(1e-9);
    let h = if ext[1] > 1e-9 { ext[1] } else { diag };
    let gap = (0.01 * diag).clamp(0.003, 0.06);
    let m = 0.05 * diag;
    let cat = category.trim().to_ascii_lowercase();

    let mut cuts: Vec<SuggestedCut> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    if cat == "vehicle" {
        if let Some(ring) = turret_ring(&s) {
            let [x0, x1, z0, z1] = ring.bx;
            let cy = ring.y + 0.5 * gap;
            let c = plane_cut(
                1,
                0,
                [0.5 * (x0 + x1), cy, 0.5 * (z0 + z1)],
                0.5 * (z1 - z0) + m,
                0.5 * (x1 - x0) + m,
                diag,
                gap,
            );
            cuts.push(SuggestedCut {
                id: "turret_ring".into(),
                kind: "turret_ring".into(),
                label: "Turret ring".into(),
                expect: Some("turret".into()),
                confidence: ring.confidence,
                default_on: false,
                why: format!(
                    "Horizontal cut at {:.0} % of the height, where the cross-section shrinks to the turret ({:.0} % of the hull){}",
                    (cy - lo[1]) / h * 100.0,
                    ring.rel_area * 100.0,
                    if ring.climbed { ", just above the raised rear deck" } else { "" }
                ),
                pieces: Vec::new(),
                cut: c,
            });
            if let Some(bar) = barrel_root(&s, &ring) {
                let [bx0, bx1, by0, by1] = bar.bx;
                let y0 = (by0 - m).max(cy + gap);
                let y1 = by1 + m;
                let c = plane_cut(
                    2,
                    0,
                    [0.5 * (bx0 + bx1), 0.5 * (y0 + y1), bar.z],
                    0.5 * (y1 - y0),
                    0.5 * (bx1 - bx0) + m,
                    diag,
                    gap,
                );
                let side = if bar.sgn > 0 { "front" } else { "back" };
                cuts.push(SuggestedCut {
                    id: "barrel_root".into(),
                    kind: "barrel_root".into(),
                    label: "Barrel root".into(),
                    expect: Some("barrel".into()),
                    confidence: bar.confidence,
                    default_on: false,
                    why: format!(
                        "Vertical cut where the gun ({:.2} m long, pointing {}) leaves the turret",
                        bar.length, side
                    ),
                    pieces: Vec::new(),
                    cut: c,
                });
            } else {
                notes.push("No gun barrel found on the turret.".into());
            }
            notes.push("Road wheels and tracks stay with the hull: the shape model fuses them into the hull skirt, and cutting them out one by one isn't practical.".into());
        } else {
            notes.push("No turret found: the top isn't clearly smaller than the hull.".into());
        }
    }

    if matches!(cat.as_str(), "furniture" | "item" | "pickup" | "other" | "") {
        if let Some(lid) = lid_seam(&s) {
            let c = plane_cut(
                1,
                0,
                [0.5 * (lo[0] + hi[0]), lid.y, 0.5 * (lo[2] + hi[2])],
                0.5 * ext[2] + m,
                0.5 * ext[0] + m,
                diag,
                gap,
            );
            cuts.push(SuggestedCut {
                id: "lid_seam".into(),
                kind: "lid_seam".into(),
                label: "Lid seam".into(),
                expect: Some("lid".into()),
                confidence: lid.confidence,
                default_on: false,
                why: format!(
                    "Horizontal cut at {:.0} % of the height: {}",
                    (lid.y - lo[1]) / h * 100.0,
                    lid.how
                ),
                pieces: Vec::new(),
                cut: c,
            });
        } else if cat == "furniture" {
            notes.push("Not box-shaped, so no lid seam is suggested. Door seams are left to the Cut tool.".into());
        }
    }

    if cuts.is_empty() {
        let ax_names = ["X", "Y", "Z"];
        for (j, nk) in find_necks(&s).into_iter().enumerate() {
            let ax = nk.axis;
            let (o0, o1) = match ax {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let bx = nk.bx.unwrap_or([lo[o0], hi[o0], lo[o1], hi[o1]]);
            let mut centre = [0.0; 3];
            centre[ax] = nk.pos;
            centre[o0] = 0.5 * (bx[0] + bx[1]);
            centre[o1] = 0.5 * (bx[2] + bx[3]);
            let half_o0 = 0.5 * (bx[1] - bx[0]) + m;
            let half_o1 = 0.5 * (bx[3] - bx[2]) + m;
            let depth_axis = if ax != 0 { 0 } else { 2 };
            let u_axis = 3 - ax - depth_axis;
            let half_u = if u_axis == o0 { half_o0 } else { half_o1 };
            let half_v = if depth_axis == o0 { half_o0 } else { half_o1 };
            let c = plane_cut(ax, depth_axis, centre, half_u, half_v, diag, gap);
            let conf = nk.confidence * if cat == "weapon" { 0.6 } else { 1.0 };
            cuts.push(SuggestedCut {
                id: format!("neck_{}{}", ax_names[ax].to_ascii_lowercase(), j),
                kind: "neck".into(),
                label: format!("Narrow neck ({} {:.0} %)", ax_names[ax], nk.frac * 100.0),
                expect: None,
                confidence: conf,
                default_on: false,
                why: format!(
                    "The cross-section across {} narrows to {:.0} % of the pieces on either side",
                    ax_names[ax],
                    nk.ratio * 100.0
                ),
                pieces: Vec::new(),
                cut: c,
            });
        }
        if cat == "weapon" && !cuts.is_empty() {
            notes.push("Weapons usually stay one rigid part: tick a neck only if a piece should move on its own.".into());
        }
    }

    for c in &mut cuts {
        c.pieces = s.pieces_after(std::slice::from_ref(&c.cut));
        if c.pieces.len() < 2 {
            c.confidence *= 0.5;
            c.why
                .push_str(". It may not separate anything on its own: check it in the viewport");
        }
        c.confidence = round_n(c.confidence, 2);
        c.default_on = c.confidence >= 0.5;
    }
    cuts.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let ticked: Vec<CutSpec> = cuts
        .iter()
        .filter(|c| c.default_on)
        .map(|c| c.cut.clone())
        .collect();
    let pieces_after = if ticked.is_empty() {
        vec![1.0]
    } else {
        s.pieces_after(&ticked)
    };
    if cuts.is_empty() {
        notes.push("No clear place to cut: draw the cut yourself with the Cut tool (2 Mesh).".into());
    }
    json!({
        "cuts": cuts,
        "pieces_after": pieces_after,
        "notes": notes,
        "model": {
            "bbox": [round3(lo, 4), round3(hi, 4)],
            "diag": round_n(diag, 4),
            "gap": round_n(gap, 4),
            "voxel": round_n(s.pitch, 5),
            "shell_share": round_n(s.shell_share, 3),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_vf(lo: [f64; 3], hi: [f64; 3], off: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        let v = vec![
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ];
        let f = vec![
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ]
        .into_iter()
        .map(|t| [t[0] + off, t[1] + off, t[2] + off])
        .collect();
        (v, f)
    }

    #[test]
    fn test_suggest_lid_seam_on_chest() {
        let (v, f) = box_vf([-0.4, 0.0, -0.25], [0.4, 0.6, 0.25], 0);
        let res = suggest_cuts(&v, &f, "furniture");
        let cuts = res["cuts"].as_array().unwrap();
        assert!(!cuts.is_empty());
        assert_eq!(cuts[0]["kind"].as_str(), Some("lid_seam"));
        assert!(cuts[0]["pieces"].as_array().unwrap().len() >= 2);
    }

    #[test]
    fn test_suggest_turret_ring_on_tank() {
        let (mut v, mut f) = box_vf([-1.2, 0.0, -2.0], [1.2, 0.9, 2.0], 0);
        let (tv, tf) = box_vf([-0.55, 0.85, -0.55], [0.55, 1.6, 0.55], v.len());
        v.extend(tv);
        f.extend(tf);
        let res = suggest_cuts(&v, &f, "vehicle");
        let cuts = res["cuts"].as_array().unwrap();
        assert!(cuts.iter().any(|c| c["kind"].as_str() == Some("turret_ring")));
    }
}
