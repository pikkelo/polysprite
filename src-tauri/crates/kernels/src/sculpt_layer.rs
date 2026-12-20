//! Sculpt Layer & Deleted Parts Carry-Over across low-poly rebuilds.
//!
//! Stores per-vertex sculpt displacements (`sculpt_layer.npz`) and deleted-part points
//! (`removed_parts.npz`) so sculpting and Grab > Part deletions survive re-decimation,
//! knife cuts, and re-rigging.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use super::error::KernelError;
use super::glb_patch::{apply_glb_edits, read_surface, remove_glb_triangles};
use super::npz_io::{
    atomic_write_bytes, npy_from_f32, npy_from_i32_scalar, read_npz_bytes, write_npz_bytes,
};

pub const SCULPT_FILE_NAME: &str = "sculpt_layer.npz";
pub const REMOVED_FILE_NAME: &str = "removed_parts.npz";
pub const SCULPT_VERSION: i32 = 1;
pub const IDW_K: usize = 4;
pub const CUTOFF_FRAC: f64 = 0.05;
pub const NONE_FRAC: f64 = 1e-5;
pub const MATCH_FRAC: f64 = 1e-4;

#[derive(Clone, Debug)]
pub struct SculptLayer {
    pub pos: Vec<[f32; 3]>,
    pub disp: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub cur_base: Vec<[f32; 3]>,
    pub cur_disp: Vec<[f32; 3]>,
}

pub fn sculpt_layer_path(outfit_dir: &Path) -> PathBuf {
    outfit_dir.join(SCULPT_FILE_NAME)
}

pub fn removed_layer_path(outfit_dir: &Path) -> PathBuf {
    outfit_dir.join(REMOVED_FILE_NAME)
}

pub fn drop_sculpt_layer(outfit_dir: &Path) {
    let _ = fs::remove_file(sculpt_layer_path(outfit_dir));
}

pub fn mesh_height(pos: &[[f32; 3]]) -> f64 {
    if pos.is_empty() {
        return 1.0;
    }
    let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in pos {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a] as f64);
            mx[a] = mx[a].max(p[a] as f64);
        }
    }
    let h = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]);
    if h > 1e-12 { h } else { 1.0 }
}

/// Area-weighted normals on position-welded mesh so split seam vertices share one normal.
pub fn welded_vertex_normals(pos: &[[f32; 3]], faces: Option<&[[usize; 3]]>) -> Vec<[f32; 3]> {
    let nv = pos.len();
    let Some(fs) = faces else {
        return vec![[0.0, 0.0, 0.0]; nv];
    };
    if nv == 0 || fs.is_empty() {
        return vec![[0.0, 0.0, 0.0]; nv];
    }
    let step = (MATCH_FRAC * mesh_height(pos)).max(1e-9);
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nv);
    let mut weld = Vec::with_capacity(nv);
    let mut acc: Vec<[f64; 3]> = Vec::new();
    for p in pos {
        let key = (
            (p[0] as f64 / step).round() as i64,
            (p[1] as f64 / step).round() as i64,
            (p[2] as f64 / step).round() as i64,
        );
        let wid = *map.entry(key).or_insert_with(|| {
            let id = acc.len();
            acc.push([0.0, 0.0, 0.0]);
            id
        });
        weld.push(wid);
    }
    for &[a, b, c] in fs {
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
        let fn_v = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &w in &[weld[a], weld[b], weld[c]] {
            acc[w][0] += fn_v[0];
            acc[w][1] += fn_v[1];
            acc[w][2] += fn_v[2];
        }
    }
    for n in &mut acc {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
        n[0] /= l;
        n[1] /= l;
        n[2] /= l;
    }
    weld.into_iter()
        .map(|w| [acc[w][0] as f32, acc[w][1] as f32, acc[w][2] as f32])
        .collect()
}

pub fn make_layer(
    base: &[[f32; 3]],
    sculpted: &[[f32; 3]],
    faces: Option<&[[usize; 3]]>,
) -> Result<Option<SculptLayer>, String> {
    if base.len() != sculpted.len() || base.is_empty() {
        return Err("sculpt layer: base and sculpted positions differ in vertex count".into());
    }
    let thr = NONE_FRAC * mesh_height(base);
    let mut disp = Vec::with_capacity(base.len());
    let mut any_moved = false;
    for (b, s) in base.iter().zip(sculpted.iter()) {
        let d = [s[0] - b[0], s[1] - b[1], s[2] - b[2]];
        let l = ((d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2)).sqrt();
        if l > thr {
            any_moved = true;
        }
        disp.push(d);
    }
    if !any_moved {
        return Ok(None);
    }
    let nrm = welded_vertex_normals(base, faces);
    Ok(Some(SculptLayer {
        pos: base.to_vec(),
        disp: disp.clone(),
        nrm,
        cur_base: base.to_vec(),
        cur_disp: disp,
    }))
}

pub fn has_sculpt(layer: Option<&SculptLayer>, use_cur_disp: bool) -> bool {
    let Some(l) = layer else {
        return false;
    };
    let (d_arr, ref_arr) = if use_cur_disp {
        (&l.cur_disp, &l.cur_base)
    } else {
        (&l.disp, &l.pos)
    };
    if d_arr.is_empty() {
        return false;
    }
    let thr = NONE_FRAC * mesh_height(ref_arr);
    d_arr.iter().any(|d| {
        ((d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2)).sqrt() > thr
    })
}

/// Fast 3D spatial hash for k-NN queries in IDW transfer and removed-parts lookup.
struct Grid3 {
    inv_cell: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl Grid3 {
    fn build(pts: &[[f32; 3]], cell: f64) -> Self {
        let inv_cell = 1.0 / cell.max(1e-5);
        let mut cells: HashMap<(i32, i32, i32), Vec<usize>> =
            HashMap::with_capacity(pts.len() / 2 + 16);
        for (i, p) in pts.iter().enumerate() {
            let key = (
                (p[0] as f64 * inv_cell).floor() as i32,
                (p[1] as f64 * inv_cell).floor() as i32,
                (p[2] as f64 * inv_cell).floor() as i32,
            );
            cells.entry(key).or_default().push(i);
        }
        Self { inv_cell, cells }
    }

    fn query_radius_k(
        &self,
        pts: &[[f32; 3]],
        q: [f32; 3],
        radius: f64,
        k: usize,
        out: &mut Vec<(f64, usize)>,
    ) {
        out.clear();
        let r2 = radius * radius;
        let x0 = ((q[0] as f64 - radius) * self.inv_cell).floor() as i32;
        let x1 = ((q[0] as f64 + radius) * self.inv_cell).floor() as i32;
        let y0 = ((q[1] as f64 - radius) * self.inv_cell).floor() as i32;
        let y1 = ((q[1] as f64 + radius) * self.inv_cell).floor() as i32;
        let z0 = ((q[2] as f64 - radius) * self.inv_cell).floor() as i32;
        let z1 = ((q[2] as f64 + radius) * self.inv_cell).floor() as i32;
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                for cz in z0..=z1 {
                    if let Some(bucket) = self.cells.get(&(cx, cy, cz)) {
                        for &idx in bucket {
                            let p = pts[idx];
                            let d2 = (p[0] as f64 - q[0] as f64).powi(2)
                                + (p[1] as f64 - q[1] as f64).powi(2)
                                + (p[2] as f64 - q[2] as f64).powi(2);
                            if d2 <= r2 {
                                out.push((d2, idx));
                            }
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        if out.len() > k {
            out.truncate(k);
        }
    }
}

fn idw_transfer(
    src: &[[f32; 3]],
    src_disp: &[[f32; 3]],
    src_nrm: Option<&[[f32; 3]]>,
    dst: &[[f32; 3]],
    dst_nrm: Option<&[[f32; 3]]>,
    k: usize,
    cutoff_frac: f64,
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; dst.len()];
    if src.is_empty() || dst.is_empty() {
        return out;
    }
    let h = mesh_height(src).max(mesh_height(dst));
    // Estimate median vertex spacing of src (sampled up to 2048 pts for speed)
    let base_cell = (cutoff_frac * h).max(1e-4);
    let spacing = if src.len() > 1 {
        let sgrid = Grid3::build(src, base_cell * 0.5);
        let step = (src.len() / 2048).max(1);
        let mut dists = Vec::with_capacity(2048);
        let mut buf = Vec::new();
        for i in (0..src.len()).step_by(step) {
            sgrid.query_radius_k(src, src[i], base_cell * 2.0, 2, &mut buf);
            if let Some(&(d2, _)) = buf.iter().find(|&&(_, idx)| idx != i) {
                dists.push(d2.sqrt());
            }
        }
        if !dists.is_empty() {
            dists.sort_by(|a, b| a.total_cmp(b));
            dists[dists.len() / 2]
        } else {
            0.0
        }
    } else {
        0.0
    };
    let cutoff = (cutoff_frac * h).max(2.0 * spacing).max(1e-5);
    let grid = Grid3::build(src, cutoff);
    let kk = k.min(src.len());
    let mut cands = Vec::with_capacity(kk * 4);
    let eps = 1e-9 * h;

    for (di, &qp) in dst.iter().enumerate() {
        grid.query_radius_k(src, qp, cutoff, kk, &mut cands);
        if cands.is_empty() {
            continue;
        }
        let dmin = cands[0].0.sqrt();
        let taper = ((cutoff - dmin) / (0.5 * cutoff)).clamp(0.0, 1.0);
        if taper <= 0.0 {
            continue;
        }
        let dn = dst_nrm.map(|arr| arr[di]);
        let dn_ok = dn
            .map(|n| ((n[0] as f64).powi(2) + (n[1] as f64).powi(2) + (n[2] as f64).powi(2)).sqrt() > 0.5)
            .unwrap_or(false);
        let mut sw = 0.0f64;
        let mut acc = [0.0f64; 3];
        for &(d2, si) in &cands {
            let dist = d2.sqrt().max(eps);
            let mut w = 1.0 / (dist * dist);
            if let (Some(sn_arr), Some(dn_v)) = (src_nrm, dn) {
                if dn_ok {
                    let sn = sn_arr[si];
                    let sn_len = ((sn[0] as f64).powi(2) + (sn[1] as f64).powi(2) + (sn[2] as f64).powi(2)).sqrt();
                    if sn_len > 0.5 {
                        let agree = (sn[0] as f64 * dn_v[0] as f64
                            + sn[1] as f64 * dn_v[1] as f64
                            + sn[2] as f64 * dn_v[2] as f64)
                            .clamp(0.0, 1.0);
                        w *= agree;
                    }
                }
            }
            if w > 0.0 {
                sw += w;
                acc[0] += w * src_disp[si][0] as f64;
                acc[1] += w * src_disp[si][1] as f64;
                acc[2] += w * src_disp[si][2] as f64;
            }
        }
        if sw > 0.0 {
            out[di] = [
                (acc[0] / sw * taper) as f32,
                (acc[1] / sw * taper) as f32,
                (acc[2] / sw * taper) as f32,
            ];
        }
    }
    out
}

pub fn transfer(
    layer: &SculptLayer,
    dst_pos: &[[f32; 3]],
    dst_faces: Option<&[[usize; 3]]>,
) -> Vec<[f32; 3]> {
    let dn = dst_faces.map(|f| welded_vertex_normals(dst_pos, Some(f)));
    idw_transfer(
        &layer.pos,
        &layer.disp,
        Some(&layer.nrm),
        dst_pos,
        dn.as_deref(),
        IDW_K,
        CUTOFF_FRAC,
    )
}

/// Recover un-sculpted base positions for the current mesh (`sculptlayer.base_for`).
pub fn base_for(layer: Option<&SculptLayer>, cur_pos: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let Some(l) = layer else {
        return cur_pos.to_vec();
    };
    if l.cur_base.is_empty() || cur_pos.is_empty() {
        return cur_pos.to_vec();
    }
    let tol = MATCH_FRAC * mesh_height(cur_pos);
    if l.cur_base.len() == cur_pos.len() {
        let mut max_err = 0.0f64;
        for i in 0..cur_pos.len() {
            for a in 0..3 {
                let e = (l.cur_base[i][a] as f64 + l.cur_disp[i][a] as f64 - cur_pos[i][a] as f64).abs();
                if e > max_err {
                    max_err = e;
                }
            }
        }
        if max_err <= tol {
            return l.cur_base.clone();
        }
    }
    let ref_pts: Vec<[f32; 3]> = l
        .cur_base
        .iter()
        .zip(l.cur_disp.iter())
        .map(|(b, d)| [b[0] + d[0], b[1] + d[1], b[2] + d[2]])
        .collect();
    let grid = Grid3::build(&ref_pts, (tol * 2.0).max(1e-4));
    let mut disp = vec![[0.0f32; 3]; cur_pos.len()];
    let mut missed_idx = Vec::new();
    let mut missed_pts = Vec::new();
    let mut cands = Vec::new();
    for (i, &q) in cur_pos.iter().enumerate() {
        grid.query_radius_k(&ref_pts, q, tol, 1, &mut cands);
        if let Some(&(_, ri)) = cands.first() {
            disp[i] = l.cur_disp[ri];
        } else {
            missed_idx.push(i);
            missed_pts.push(q);
        }
    }
    if !missed_pts.is_empty() {
        let interp = idw_transfer(&ref_pts, &l.cur_disp, None, &missed_pts, None, IDW_K, CUTOFF_FRAC);
        for (i, d) in missed_idx.into_iter().zip(interp.into_iter()) {
            disp[i] = d;
        }
    }
    cur_pos
        .iter()
        .zip(disp.iter())
        .map(|(c, d)| [c[0] - d[0], c[1] - d[1], c[2] - d[2]])
        .collect()
}

pub fn with_current(layer: &SculptLayer, cur_base: Vec<[f32; 3]>, cur_disp: Vec<[f32; 3]>) -> SculptLayer {
    SculptLayer {
        pos: layer.pos.clone(),
        disp: layer.disp.clone(),
        nrm: layer.nrm.clone(),
        cur_base,
        cur_disp,
    }
}

pub fn transform_sculpt(layer: &SculptLayer, mat: &[f64; 16]) -> SculptLayer {
    let xform_pt = |p: &[f32; 3]| -> [f32; 3] {
        let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
        [
            (mat[0] * x + mat[1] * y + mat[2] * z + mat[3]) as f32,
            (mat[4] * x + mat[5] * y + mat[6] * z + mat[7]) as f32,
            (mat[8] * x + mat[9] * y + mat[10] * z + mat[11]) as f32,
        ]
    };
    let xform_vec = |v: &[f32; 3]| -> [f32; 3] {
        let (x, y, z) = (v[0] as f64, v[1] as f64, v[2] as f64);
        [
            (mat[0] * x + mat[1] * y + mat[2] * z) as f32,
            (mat[4] * x + mat[5] * y + mat[6] * z) as f32,
            (mat[8] * x + mat[9] * y + mat[10] * z) as f32,
        ]
    };
    let a = mat[0]; let b = mat[1]; let c = mat[2];
    let d = mat[4]; let e = mat[5]; let f = mat[6];
    let g = mat[8]; let h = mat[9]; let i = mat[10];
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    let inv = if det.abs() > 1e-18 { 1.0 / det } else { 1.0 };
    let nm = [
        c00 * inv, c01 * inv, c02 * inv,
        c10 * inv, c11 * inv, c12 * inv,
        c20 * inv, c21 * inv, c22 * inv,
    ];
    let nrm: Vec<[f32; 3]> = layer
        .nrm
        .iter()
        .map(|n| {
            let (x, y, z) = (n[0] as f64, n[1] as f64, n[2] as f64);
            let nx = nm[0] * x + nm[1] * y + nm[2] * z;
            let ny = nm[3] * x + nm[4] * y + nm[5] * z;
            let nz = nm[6] * x + nm[7] * y + nm[8] * z;
            let l = (nx * nx + ny * ny + nz * nz).sqrt();
            if l > 1e-20 {
                [(nx / l) as f32, (ny / l) as f32, (nz / l) as f32]
            } else {
                [0.0, 0.0, 0.0]
            }
        })
        .collect();
    SculptLayer {
        pos: layer.pos.iter().map(xform_pt).collect(),
        disp: layer.disp.iter().map(xform_vec).collect(),
        nrm,
        cur_base: layer.cur_base.iter().map(xform_pt).collect(),
        cur_disp: layer.cur_disp.iter().map(xform_vec).collect(),
    }
}

/// Encode a `SculptLayer` into compressed `.npz` bytes (pure, zero disk I/O).
pub fn encode_sculpt(layer: &SculptLayer) -> Result<Vec<u8>, KernelError> {
    let flat = |v: &[[f32; 3]]| -> Vec<f32> { v.iter().flat_map(|p| *p).collect() };
    write_npz_bytes(
        &[
            ("version", npy_from_i32_scalar(SCULPT_VERSION)),
            ("pos", npy_from_f32(&flat(&layer.pos), &[layer.pos.len(), 3])),
            ("disp", npy_from_f32(&flat(&layer.disp), &[layer.disp.len(), 3])),
            ("nrm", npy_from_f32(&flat(&layer.nrm), &[layer.nrm.len(), 3])),
            ("cur_base", npy_from_f32(&flat(&layer.cur_base), &[layer.cur_base.len(), 3])),
            ("cur_disp", npy_from_f32(&flat(&layer.cur_disp), &[layer.cur_disp.len(), 3])),
        ],
        true,
    )
    .map_err(KernelError::internal)
}

/// Decode a `SculptLayer` from `.npz` bytes (pure, zero disk I/O).
pub fn decode_sculpt(bytes: &[u8]) -> Option<SculptLayer> {
    let map = read_npz_bytes(bytes).ok()?;
    let read3 = |k: &str| -> Option<Vec<[f32; 3]>> {
        let f = map.get(k)?.as_f32_vec().ok()?;
        if f.len() % 3 != 0 || !f.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some(f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    };
    let pos = read3("pos")?;
    let disp = read3("disp")?;
    let nrm = read3("nrm")?;
    let cur_base = read3("cur_base")?;
    let cur_disp = read3("cur_disp")?;
    if disp.len() != pos.len() || nrm.len() != pos.len() || cur_disp.len() != cur_base.len() {
        return None;
    }
    Some(SculptLayer {
        pos,
        disp,
        nrm,
        cur_base,
        cur_disp,
    })
}

/// Apply a 4x4 transform to an encoded `sculpt_layer.npz` buffer (pure bytes-in/bytes-out).
pub fn transform_sculpt_bytes(layer_npz: &[u8], mat: &[f64; 16]) -> Result<Vec<u8>, KernelError> {
    let layer = decode_sculpt(layer_npz)
        .ok_or_else(|| KernelError::invalid("sculpt_layer: invalid sculpt NPZ bytes"))?;
    encode_sculpt(&transform_sculpt(&layer, mat))
}

pub fn save_sculpt(path: &Path, layer: &SculptLayer) -> Result<(), String> {
    let bytes = encode_sculpt(layer).map_err(|e| e.message)?;
    atomic_write_bytes(path, &bytes)
}

pub fn load_sculpt(path: &Path) -> Option<SculptLayer> {
    if !path.is_file() {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    decode_sculpt(&bytes)
}

/// Pure bytes-in/bytes-out sculpt recording: returns `Ok(Some(new_npz))` when displacements are
/// present, `Ok(None)` when displacements returned to zero (drop layer), or preserves `prev_npz`
/// when vertex count differs.
pub fn record_sculpt_layer_bytes(
    prev_npz: Option<&[u8]>,
    before_glb: &[u8],
    new_positions: &[[f32; 3]],
) -> Result<Option<Vec<u8>>, KernelError> {
    let surf = read_surface(before_glb).map_err(KernelError::invalid)?;
    if surf.positions.len() != new_positions.len() {
        return Ok(prev_npz.map(|b| b.to_vec()));
    }
    let prev = prev_npz.and_then(decode_sculpt);
    let base = base_for(prev.as_ref(), &surf.positions);
    match make_layer(&base, new_positions, Some(&surf.faces)).map_err(KernelError::invalid)? {
        None => Ok(None),
        Some(layer) => Ok(Some(encode_sculpt(&layer)?)),
    }
}

/// Record sculpt displacements on `save-edits` (`logic_carry._record_sculpt_layer`).
pub fn record_sculpt_layer(
    outfit_dir: &Path,
    before_glb: &[u8],
    new_positions: &[[f32; 3]],
) -> Result<bool, String> {
    let spath = sculpt_layer_path(outfit_dir);
    let prev_bytes = if spath.is_file() { fs::read(&spath).ok() } else { None };
    match record_sculpt_layer_bytes(prev_bytes.as_deref(), before_glb, new_positions)
        .map_err(|e| e.message)?
    {
        None => {
            drop_sculpt_layer(outfit_dir);
            Ok(false)
        }
        Some(bytes) => {
            if prev_bytes.as_deref() != Some(bytes.as_slice()) {
                atomic_write_bytes(&spath, &bytes)?;
            }
            Ok(true)
        }
    }
}

/// Pure bytes-in/bytes-out sculpt carry-over onto a rebuilt `lp_glb`.
/// Returns `(out_glb_bytes, updated_layer_npz_bytes, applied)`.
pub fn apply_sculpt_carry_bytes(
    lp_glb: &[u8],
    layer_npz: Option<&[u8]>,
) -> Result<(Vec<u8>, Option<Vec<u8>>, bool), KernelError> {
    let Some(raw_layer) = layer_npz else {
        return Ok((lp_glb.to_vec(), None, false));
    };
    let Some(l) = decode_sculpt(raw_layer) else {
        return Ok((lp_glb.to_vec(), Some(raw_layer.to_vec()), false));
    };
    let surf = read_surface(lp_glb).map_err(KernelError::invalid)?;
    if surf.positions.is_empty() {
        return Ok((lp_glb.to_vec(), Some(raw_layer.to_vec()), false));
    }
    let disp = transfer(&l, &surf.positions, Some(&surf.faces));
    let new_layer = with_current(&l, surf.positions.clone(), disp.clone());
    let (out_glb, applied) = if has_sculpt(Some(&new_layer), true) {
        let displaced: Vec<[f32; 3]> = surf
            .positions
            .iter()
            .zip(disp.iter())
            .map(|(b, d)| [b[0] + d[0], b[1] + d[1], b[2] + d[2]])
            .collect();
        let patched = apply_glb_edits(lp_glb, None, Some(&displaced), None)
            .map_err(KernelError::internal)?;
        (patched, true)
    } else {
        (lp_glb.to_vec(), false)
    };
    let new_npz = encode_sculpt(&new_layer)?;
    Ok((out_glb, Some(new_npz), applied))
}

/// Transfer stored sculpt layer onto a freshly rebuilt `lp.glb` (`logic_carry._apply_sculpt_carry`).
pub fn apply_sculpt_carry(
    outfit_dir: &Path,
    lp_path: &Path,
    layer: Option<&SculptLayer>,
) -> Result<bool, String> {
    let Some(l) = layer else {
        return Ok(false);
    };
    if !lp_path.is_file() {
        return Ok(false);
    }
    let glb = fs::read(lp_path).map_err(|e| format!("read {}: {}", lp_path.display(), e))?;
    let layer_bytes = encode_sculpt(l).map_err(|e| e.message)?;
    let (patched, new_npz, applied) =
        apply_sculpt_carry_bytes(&glb, Some(&layer_bytes)).map_err(|e| e.message)?;
    if applied {
        atomic_write_bytes(lp_path, &patched)?;
    }
    if let Some(npz) = new_npz {
        atomic_write_bytes(&sculpt_layer_path(outfit_dir), &npz)?;
    }
    Ok(applied)
}

// --------------------------------------------------------------------------------------
// GRAB-PART: Deleted parts persistence (`removed_parts.npz`)
// --------------------------------------------------------------------------------------

/// Encode deleted-part reference points into compressed `.npz` bytes (pure, zero disk I/O).
pub fn encode_removed_layer(pts: &[[f32; 3]]) -> Result<Vec<u8>, KernelError> {
    let flat: Vec<f32> = pts.iter().flat_map(|p| *p).collect();
    write_npz_bytes(&[("points", npy_from_f32(&flat, &[pts.len(), 3]))], true)
        .map_err(KernelError::internal)
}

/// Decode deleted-part reference points from `.npz` bytes (pure, zero disk I/O).
pub fn decode_removed_layer(bytes: &[u8]) -> Option<Vec<[f32; 3]>> {
    let map = read_npz_bytes(bytes).ok()?;
    let f = map.get("points")?.as_f32_vec().ok()?;
    if f.is_empty() || f.len() % 3 != 0 {
        return None;
    }
    Some(f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

/// Pure bytes-in/bytes-out append to deleted-part reference points.
pub fn record_removed_layer_bytes(
    prev_npz: Option<&[u8]>,
    pts: &[[f32; 3]],
) -> Result<Vec<u8>, KernelError> {
    let mut all = prev_npz.and_then(decode_removed_layer).unwrap_or_default();
    all.extend_from_slice(pts);
    encode_removed_layer(&all)
}

pub fn load_removed_layer(outfit_dir: &Path) -> Option<Vec<[f32; 3]>> {
    let p = removed_layer_path(outfit_dir);
    if !p.is_file() {
        return None;
    }
    let bytes = fs::read(&p).ok()?;
    decode_removed_layer(&bytes)
}

pub fn save_removed_layer(outfit_dir: &Path, pts: &[[f32; 3]]) -> Result<(), String> {
    let bytes = encode_removed_layer(pts).map_err(|e| e.message)?;
    atomic_write_bytes(&removed_layer_path(outfit_dir), &bytes)
}

pub fn record_removed_layer(outfit_dir: &Path, pts: &[[f32; 3]]) -> Result<(), String> {
    let mut all = load_removed_layer(outfit_dir).unwrap_or_default();
    all.extend_from_slice(pts);
    save_removed_layer(outfit_dir, &all)
}

/// Pure bytes-in/bytes-out deleted-parts carry-over on a rebuilt `lp_glb`.
/// Returns `(out_glb_bytes, dropped_triangle_count)`.
pub fn apply_removed_carry_bytes(
    lp_glb: &[u8],
    removed_npz: Option<&[u8]>,
) -> Result<(Vec<u8>, usize), KernelError> {
    let Some(pts) = removed_npz.and_then(decode_removed_layer) else {
        return Ok((lp_glb.to_vec(), 0));
    };
    prune_components_near_points(lp_glb, &pts, 0.012, 1e-5, 0.6, 1e-9, 1e-4)
}

/// Remove welded components where a specified fraction of vertices are near the sample points.
pub fn prune_components_near_points(
    lp_glb: &[u8],
    pts: &[[f32; 3]],
    radius_fraction: f64,
    weld_fraction: f64,
    coverage: f64,
    scale_floor: f64,
    patch_weld: f64,
) -> Result<(Vec<u8>, usize), KernelError> {
    if pts.is_empty() {
        return Ok((lp_glb.to_vec(), 0));
    }
    let surf = read_surface(lp_glb).map_err(KernelError::invalid)?;
    if surf.positions.is_empty() || surf.faces.is_empty() {
        return Ok((lp_glb.to_vec(), 0));
    }
    let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &surf.positions {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a] as f64);
            mx[a] = mx[a].max(p[a] as f64);
        }
    }
    let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2))
        .sqrt()
        .max(scale_floor);
    let tol = diag * radius_fraction;
    let weld_step = (diag * weld_fraction).max(scale_floor);

    let mut wmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(surf.positions.len());
    let mut inv = Vec::with_capacity(surf.positions.len());
    let mut n_welded = 0usize;
    for p in &surf.positions {
        let key = (
            (p[0] as f64 / weld_step).round() as i64,
            (p[1] as f64 / weld_step).round() as i64,
            (p[2] as f64 / weld_step).round() as i64,
        );
        let wid = *wmap.entry(key).or_insert_with(|| {
            let id = n_welded;
            n_welded += 1;
            id
        });
        inv.push(wid);
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_welded];
    let mut used = vec![false; n_welded];
    for &[a, b, c] in &surf.faces {
        let (wa, wb, wc) = (inv[a], inv[b], inv[c]);
        used[wa] = true; used[wb] = true; used[wc] = true;
        adj[wa].push(wb); adj[wb].push(wa);
        adj[wb].push(wc); adj[wc].push(wb);
        adj[wc].push(wa); adj[wa].push(wc);
    }

    let mut comp = vec![usize::MAX; n_welded];
    let mut n_comp = 0usize;
    let mut q = VecDeque::new();
    for w0 in 0..n_welded {
        if !used[w0] || comp[w0] != usize::MAX {
            continue;
        }
        comp[w0] = n_comp;
        q.push_back(w0);
        while let Some(w) = q.pop_front() {
            for &nb in &adj[w] {
                if comp[nb] == usize::MAX {
                    comp[nb] = n_comp;
                    q.push_back(nb);
                }
            }
        }
        n_comp += 1;
    }

    let grid = Grid3::build(pts, tol);
    let mut cands = Vec::new();
    let mut comp_total = vec![0usize; n_comp];
    let mut comp_near = vec![0usize; n_comp];
    for (vi, &p) in surf.positions.iter().enumerate() {
        let cid = comp[inv[vi]];
        if cid == usize::MAX {
            continue;
        }
        comp_total[cid] += 1;
        grid.query_radius_k(pts, p, tol, 1, &mut cands);
        if !cands.is_empty() {
            comp_near[cid] += 1;
        }
    }

    let mut drop_comp = vec![false; n_comp];
    for c in 0..n_comp {
        if comp_total[c] > 0 && (comp_near[c] as f64 / comp_total[c] as f64) >= coverage {
            drop_comp[c] = true;
        }
    }

    let mut mask = vec![false; surf.positions.len()];
    let mut any = false;
    for (vi, m) in mask.iter_mut().enumerate() {
        let cid = comp[inv[vi]];
        if cid != usize::MAX && drop_comp[cid] {
            *m = true;
            any = true;
        }
    }
    if !any {
        return Ok((lp_glb.to_vec(), 0));
    }
    let (out, dropped) = remove_glb_triangles(lp_glb, Some(&mask), None, patch_weld)
        .map_err(KernelError::internal)?;
    if dropped > 0 {
        Ok((out, dropped))
    } else {
        Ok((lp_glb.to_vec(), 0))
    }
}

/// Drop loose connected pieces of a rebuilt `lp.glb` that lie on stored deleted points
/// (`logic_carry._apply_removed_carry`).
pub fn apply_removed_carry(outfit_dir: &Path, lp_path: &Path) -> Result<usize, String> {
    let rpath = removed_layer_path(outfit_dir);
    if !rpath.is_file() || !lp_path.is_file() {
        return Ok(0);
    }
    let removed_bytes = fs::read(&rpath).map_err(|e| format!("read {}: {}", rpath.display(), e))?;
    let glb = fs::read(lp_path).map_err(|e| format!("read {}: {}", lp_path.display(), e))?;
    let (out, dropped) =
        apply_removed_carry_bytes(&glb, Some(&removed_bytes)).map_err(|e| e.message)?;
    if dropped > 0 {
        atomic_write_bytes(lp_path, &out)?;
    }
    Ok(dropped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{write_glb_bytes, MeshData};

    #[test]
    fn sculpt_and_removed_pure_bytes_roundtrip() {
        // Two separated triangles (two welded components)
        let mesh = MeshData {
            positions: vec![
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                [5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0],
            ],
            normals: vec![],
            uvs: vec![],
            indices: vec![0, 1, 2, 3, 4, 5],
            texture_png: None,
            alpha_cutout: false,
        };
        let glb = write_glb_bytes(&mesh).unwrap();

        // Record sculpt purely on bytes
        let mut moved = mesh.positions.clone();
        moved[2][2] += 0.25;
        let npz = record_sculpt_layer_bytes(None, &glb, &moved).unwrap().expect("sculpt recorded");
        let (carried_glb, updated_npz, applied) = apply_sculpt_carry_bytes(&glb, Some(&npz)).unwrap();
        assert!(applied);
        assert!(updated_npz.is_some());
        let surf = read_surface(&carried_glb).unwrap();
        assert!((surf.positions[2][2] - 0.25).abs() < 1e-3);

        // Transform sculpt purely on bytes (translate +1 in X)
        let mat = [
            1.0, 0.0, 0.0, 1.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let xformed = decode_sculpt(&transform_sculpt_bytes(&npz, &mat).unwrap()).unwrap();
        assert!((xformed.pos[0][0] - 1.0).abs() < 1e-5);

        // Record & carry removed component purely on bytes
        let rem_pts = &mesh.positions[3..6];
        let rem_npz = record_removed_layer_bytes(None, rem_pts).unwrap();
        let (pruned_glb, dropped) = apply_removed_carry_bytes(&glb, Some(&rem_npz)).unwrap();
        assert_eq!(dropped, 1);
        let pruned_surf = read_surface(&pruned_glb).unwrap();
        assert_eq!(pruned_surf.faces.len(), 1);
    }
}
