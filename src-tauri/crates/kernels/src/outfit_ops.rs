//! Modular & Standalone Outfits CPU kernels:
//! - `compact_glb_mesh`: drop unreferenced vertices after triangle deletion and pack buffers.
//! - `clear_base_body_clipping`: Grid3 signed-distance push-out + transition ring smoothing.
//! - `set_glb_double_sided`: toggle `doubleSided` on glTF materials cleanly.
//! - `merge_character_glbs`: merge multiple static or compatible-skeleton GLBs into one multi-material GLB.
//! - `transfer_skin_weights`: Grid3 normal-weighted IDW skin transfer + rigid loose parts + graph smoothing.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{json, Value};

use super::glb_io::{read_glb_bytes, write_glb_bytes, MeshData};
use super::glb_patch::GlbDoc;
use super::isosurface;
use super::knife3d::KnifeCutRaw;
use super::mesh_ops::clean_highpoly_mesh;
use super::par;
use super::rig3d::{
    self, read_accessor_f32, read_accessor_u32,
    RigBinding,
};
use super::weight_paint;

// =========================================================================
// Vector & Geometry Math Helpers
// =========================================================================

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_norm2(a: [f64; 3]) -> f64 {
    v3_dot(a, a)
}

#[inline]
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_norm2(a).sqrt()
}

#[inline]
fn v3_normalize(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = v3_norm(a);
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        fallback
    }
}

fn bbox_and_diag(verts: &[[f64; 3]]) -> ([f64; 3], [f64; 3], f64) {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for p in verts {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if !mn[0].is_finite() {
        return ([0.0; 3], [0.0; 3], 1.0);
    }
    let diag = v3_norm(v3_sub(mx, mn));
    (mn, mx, if diag > 1e-12 { diag } else { 1.0 })
}

/// Exact closest point on triangle `(a, b, c)` to point `p`, returning `(closest_pt, barycentric [u, v, w])`.
/// Standard Ericson Voronoi-region test.
fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = v3_sub(b, a);
    let ac = v3_sub(c, a);
    let ap = v3_sub(p, a);

    let d1 = v3_dot(ab, ap);
    let d2 = v3_dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = v3_sub(p, b);
    let d3 = v3_dot(ab, bp);
    let d4 = v3_dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-24);
        return (v3_add(a, v3_scale(ab, v)), [1.0 - v, v, 0.0]);
    }

    let cp = v3_sub(p, c);
    let d5 = v3_dot(ab, cp);
    let d6 = v3_dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-24);
        return (v3_add(a, v3_scale(ac, w)), [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-24);
        let bc = v3_sub(c, b);
        return (v3_add(b, v3_scale(bc, w)), [0.0, 1.0 - w, w]);
    }

    let denom = 1.0 / (va + vb + vc).max(1e-24);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let pt = v3_add(a, v3_add(v3_scale(ab, v), v3_scale(ac, w)));
    (pt, [u, v, w])
}

/// Weld vertices by quantized 3D coordinates, returning `(v_to_w, w_positions, w_groups)`.
fn weld_positions(
    verts: &[[f64; 3]],
    tol: f64,
) -> (Vec<usize>, Vec<[f64; 3]>, Vec<Vec<usize>>) {
    let inv_tol = 1.0 / tol.max(1e-9);
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(verts.len());
    let mut v_to_w = Vec::with_capacity(verts.len());
    let mut w_pos = Vec::new();
    let mut w_groups: Vec<Vec<usize>> = Vec::new();
    for (i, &p) in verts.iter().enumerate() {
        let key = (
            (p[0] * inv_tol).round() as i64,
            (p[1] * inv_tol).round() as i64,
            (p[2] * inv_tol).round() as i64,
        );
        let wid = *map.entry(key).or_insert_with(|| {
            let id = w_pos.len();
            w_pos.push(p);
            w_groups.push(Vec::new());
            id
        });
        v_to_w.push(wid);
        w_groups[wid].push(i);
    }
    (v_to_w, w_pos, w_groups)
}

/// Compute area-weighted welded vertex normals and unit face normals.
fn compute_welded_and_face_normals(
    verts: &[[f64; 3]],
    faces: &[[usize; 3]],
    v_to_w: &[usize],
    n_welded: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut w_acc = vec![[0.0f64; 3]; n_welded];
    let mut f_nrms = Vec::with_capacity(faces.len());
    for &[a, b, c] in faces {
        if a >= verts.len() || b >= verts.len() || c >= verts.len() {
            f_nrms.push([0.0, 1.0, 0.0]);
            continue;
        }
        let e1 = v3_sub(verts[b], verts[a]);
        let e2 = v3_sub(verts[c], verts[a]);
        let cr = v3_cross(e1, e2);
        for &vi in &[a, b, c] {
            let w = v_to_w[vi];
            w_acc[w] = v3_add(w_acc[w], cr);
        }
        f_nrms.push(v3_normalize(cr, [0.0, 1.0, 0.0]));
    }
    let w_nrms: Vec<[f64; 3]> = w_acc
        .into_iter()
        .map(|n| v3_normalize(n, [0.0, 1.0, 0.0]))
        .collect();
    (w_nrms, f_nrms)
}

fn build_welded_adjacency(faces: &[[usize; 3]], v_to_w: &[usize], n_welded: usize) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::<usize>::new(); n_welded];
    for &[a, b, c] in faces {
        if a >= v_to_w.len() || b >= v_to_w.len() || c >= v_to_w.len() {
            continue;
        }
        let wa = v_to_w[a];
        let wb = v_to_w[b];
        let wc = v_to_w[c];
        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            if u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
    }
    for nbs in &mut adj {
        nbs.sort_unstable();
        nbs.dedup();
    }
    adj
}

// =========================================================================
// Spatial Hash Grid over Triangles (`TriGrid3`)
// =========================================================================

struct TriGrid3 {
    cell_size: f64,
    inv_cell: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
    large_tris: Vec<usize>,
    verts: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    v_nrms: Vec<[f64; 3]>,
    f_nrms: Vec<[f64; 3]>,
}

struct TriHit {
    dist: f64,
    closest_pt: [f64; 3],
    normal: [f64; 3],
    tri_idx: usize,
    bary: [f64; 3],
}

impl TriGrid3 {
    fn build(verts: Vec<[f64; 3]>, faces: Vec<[usize; 3]>, cell_hint: f64) -> Self {
        let (_, _, diag) = bbox_and_diag(&verts);
        let tol = (diag * 1e-5).max(1e-9);
        let (v_to_w, _, _) = weld_positions(&verts, tol);
        let n_welded = v_to_w.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        let (w_nrms, f_nrms) = compute_welded_and_face_normals(&verts, &faces, &v_to_w, n_welded);
        let v_nrms: Vec<[f64; 3]> = (0..verts.len())
            .map(|i| w_nrms.get(v_to_w[i]).copied().unwrap_or([0.0, 1.0, 0.0]))
            .collect();

        let cell_size = cell_hint.max(diag * 0.03).max(0.005);
        let inv_cell = 1.0 / cell_size;
        let mut cells: HashMap<(i32, i32, i32), Vec<usize>> =
            HashMap::with_capacity(faces.len() + 16);
        let mut large_tris = Vec::new();

        for (ti, &[a, b, c]) in faces.iter().enumerate() {
            if a >= verts.len() || b >= verts.len() || c >= verts.len() {
                continue;
            }
            let pa = verts[a];
            let pb = verts[b];
            let pc = verts[c];
            let mn = [
                pa[0].min(pb[0]).min(pc[0]),
                pa[1].min(pb[1]).min(pc[1]),
                pa[2].min(pb[2]).min(pc[2]),
            ];
            let mx = [
                pa[0].max(pb[0]).max(pc[0]),
                pa[1].max(pb[1]).max(pc[1]),
                pa[2].max(pb[2]).max(pc[2]),
            ];
            let x0 = (mn[0] * inv_cell).floor() as i32;
            let x1 = (mx[0] * inv_cell).floor() as i32;
            let y0 = (mn[1] * inv_cell).floor() as i32;
            let y1 = (mx[1] * inv_cell).floor() as i32;
            let z0 = (mn[2] * inv_cell).floor() as i32;
            let z1 = (mx[2] * inv_cell).floor() as i32;
            let span = (x1 - x0 + 1).max(0) as i64
                * (y1 - y0 + 1).max(0) as i64
                * (z1 - z0 + 1).max(0) as i64;
            if span > 512 {
                large_tris.push(ti);
                continue;
            }
            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    for cz in z0..=z1 {
                        cells.entry((cx, cy, cz)).or_default().push(ti);
                    }
                }
            }
        }

        Self {
            cell_size,
            inv_cell,
            cells,
            large_tris,
            verts,
            faces,
            v_nrms,
            f_nrms,
        }
    }

    fn eval_tri(&self, q: [f64; 3], ti: usize) -> TriHit {
        let [a, b, c] = self.faces[ti];
        let (cp, bary) = closest_point_on_triangle(q, self.verts[a], self.verts[b], self.verts[c]);
        let d2 = v3_norm2(v3_sub(q, cp));
        let fnrm = self.f_nrms[ti];
        let min_b = bary[0].min(bary[1]).min(bary[2]);
        let nrm = if min_b > 1e-5 {
            fnrm
        } else {
            let interp = v3_add(
                v3_scale(self.v_nrms[a], bary[0]),
                v3_add(v3_scale(self.v_nrms[b], bary[1]), v3_scale(self.v_nrms[c], bary[2])),
            );
            let n = v3_normalize(interp, fnrm);
            if v3_dot(n, fnrm) < 0.0 { fnrm } else { n }
        };
        TriHit {
            dist: d2.sqrt(),
            closest_pt: cp,
            normal: nrm,
            tri_idx: ti,
            bary,
        }
    }

    fn k_nearest(&self, q: [f64; 3], k: usize) -> Vec<TriHit> {
        if self.faces.is_empty() || k == 0 {
            return Vec::new();
        }
        let cx0 = (q[0] * self.inv_cell).floor() as i32;
        let cy0 = (q[1] * self.inv_cell).floor() as i32;
        let cz0 = (q[2] * self.inv_cell).floor() as i32;

        let mut seen: HashSet<usize> = HashSet::with_capacity(64);
        let mut hits: Vec<TriHit> = Vec::with_capacity(64);

        for &ti in &self.large_tris {
            if seen.insert(ti) {
                hits.push(self.eval_tri(q, ti));
            }
        }

        let max_ring = 8i32;
        for ring in 0..=max_ring {
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if ring > 0 && dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        if let Some(bucket) = self.cells.get(&(cx0 + dx, cy0 + dy, cz0 + dz)) {
                            for &ti in bucket {
                                if seen.insert(ti) {
                                    hits.push(self.eval_tri(q, ti));
                                }
                            }
                        }
                    }
                }
            }
            if hits.len() >= k {
                hits.sort_by(|a, b| a.dist.total_cmp(&b.dist));
                let kth_dist = hits[k - 1].dist;
                // Lower bound distance from q to any cell outside `ring`
                let ring_bound = (ring as f64) * self.cell_size;
                if kth_dist <= ring_bound {
                    hits.truncate(k);
                    return hits;
                }
            }
        }

        if hits.len() < k {
            // Fallback scan over remaining triangles when query is far outside the grid
            for ti in 0..self.faces.len() {
                let [a, b, c] = self.faces[ti];
                if a < self.verts.len()
                    && b < self.verts.len()
                    && c < self.verts.len()
                    && seen.insert(ti)
                {
                    hits.push(self.eval_tri(q, ti));
                }
            }
        }
        hits.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        hits.truncate(k);
        hits
    }

    fn nearest(&self, q: [f64; 3]) -> Option<TriHit> {
        self.k_nearest(q, 1).into_iter().next()
    }

    fn nearest_within(&self, q: [f64; 3], max_dist: f64) -> Option<f64> {
        let mut best2 = max_dist * max_dist;
        let mut found = false;
        for &ti in &self.large_tris {
            let [a, b, c] = self.faces[ti];
            let (cp, _) = closest_point_on_triangle(q, self.verts[a], self.verts[b], self.verts[c]);
            let d2 = v3_norm2(v3_sub(q, cp));
            if d2 <= best2 {
                best2 = d2;
                found = true;
            }
        }
        let x0 = ((q[0] - max_dist) * self.inv_cell).floor() as i32;
        let x1 = ((q[0] + max_dist) * self.inv_cell).floor() as i32;
        let y0 = ((q[1] - max_dist) * self.inv_cell).floor() as i32;
        let y1 = ((q[1] + max_dist) * self.inv_cell).floor() as i32;
        let z0 = ((q[2] - max_dist) * self.inv_cell).floor() as i32;
        let z1 = ((q[2] + max_dist) * self.inv_cell).floor() as i32;
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                for cz in z0..=z1 {
                    if let Some(bucket) = self.cells.get(&(cx, cy, cz)) {
                        for &ti in bucket {
                            let [a, b, c] = self.faces[ti];
                            let (cp, _) =
                                closest_point_on_triangle(q, self.verts[a], self.verts[b], self.verts[c]);
                            let d2 = v3_norm2(v3_sub(q, cp));
                            if d2 <= best2 {
                                best2 = d2;
                                found = true;
                            }
                        }
                    }
                }
            }
        }
        found.then(|| best2.sqrt())
    }
}

// =========================================================================
// GLB Buffer Compaction & Primitive Read/Write Helpers
// =========================================================================

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

fn triangle_list(mode: u64, idx: &[u32]) -> Vec<[u32; 3]> {
    match mode {
        5 => (2..idx.len())
            .map(|i| {
                if i % 2 == 0 {
                    [idx[i - 2], idx[i - 1], idx[i]]
                } else {
                    [idx[i - 1], idx[i - 2], idx[i]]
                }
            })
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect(),
        6 => (2..idx.len()).map(|i| [idx[0], idx[i - 1], idx[i]]).collect(),
        _ => idx.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
    }
}

fn read_prim_uvec_attr(
    gltf: &Value,
    bin: &[u8],
    prim: &Value,
    name: &str,
    nv: usize,
    comps: usize,
) -> Result<Option<(Vec<u16>, u64)>, String> {
    let Some(ai) = prim["attributes"].get(name).and_then(|v| v.as_u64()).map(|v| v as usize) else {
        return Ok(None);
    };
    let comp = gltf["accessors"][ai]["componentType"].as_u64().unwrap_or(5123);
    let (raw, cnt, k) = read_accessor_u32(gltf, bin, ai)?;
    let mut out = vec![0u16; nv * comps];
    for i in 0..nv.min(cnt) {
        for c in 0..comps.min(k) {
            out[i * comps + c] = raw[i * k + c] as u16;
        }
    }
    Ok(Some((out, comp)))
}

fn read_prim_fvec_attr(
    gltf: &Value,
    bin: &[u8],
    prim: &Value,
    name: &str,
    nv: usize,
    comps: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(ai) = prim["attributes"].get(name).and_then(|v| v.as_u64()).map(|v| v as usize) else {
        return Ok(None);
    };
    let (raw, cnt, k) = read_accessor_f32(gltf, bin, ai)?;
    let mut out = vec![0.0f32; nv * comps];
    for i in 0..nv.min(cnt) {
        for c in 0..comps.min(k) {
            out[i * comps + c] = raw[i * k + c];
        }
    }
    Ok(Some(out))
}

/// Garbage-collect unreferenced accessors and bufferViews so modified GLBs stay compact
/// while preserving all live images, textures, skins, and animations.
fn compact_doc_buffers(doc: &mut GlbDoc) -> Result<(), String> {
    let mut live_accs: Vec<usize> = Vec::new();
    let mut acc_seen: HashMap<usize, usize> = HashMap::new();
    let mark_acc = |idx: usize, live: &mut Vec<usize>, seen: &mut HashMap<usize, usize>| -> usize {
        if let Some(&new_i) = seen.get(&idx) {
            new_i
        } else {
            let new_i = live.len();
            live.push(idx);
            seen.insert(idx, new_i);
            new_i
        }
    };

    if let Some(meshes) = doc.gltf["meshes"].as_array_mut() {
        for mesh in meshes {
            if let Some(prims) = mesh["primitives"].as_array_mut() {
                for prim in prims {
                    if let Some(idx) = prim["indices"].as_u64().map(|v| v as usize) {
                        prim["indices"] = json!(mark_acc(idx, &mut live_accs, &mut acc_seen));
                    }
                    if let Some(attrs) = prim["attributes"].as_object_mut() {
                        for (_, val) in attrs.iter_mut() {
                            if let Some(idx) = val.as_u64().map(|v| v as usize) {
                                *val = json!(mark_acc(idx, &mut live_accs, &mut acc_seen));
                            }
                        }
                    }
                    if let Some(targets) = prim.get_mut("targets").and_then(|v| v.as_array_mut()) {
                        for tgt in targets {
                            if let Some(obj) = tgt.as_object_mut() {
                                for (_, val) in obj.iter_mut() {
                                    if let Some(idx) = val.as_u64().map(|v| v as usize) {
                                        *val = json!(mark_acc(idx, &mut live_accs, &mut acc_seen));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(skins) = doc.gltf.get_mut("skins").and_then(|v| v.as_array_mut()) {
        for sk in skins {
            if let Some(idx) = sk["inverseBindMatrices"].as_u64().map(|v| v as usize) {
                sk["inverseBindMatrices"] = json!(mark_acc(idx, &mut live_accs, &mut acc_seen));
            }
        }
    }
    if let Some(anims) = doc.gltf.get_mut("animations").and_then(|v| v.as_array_mut()) {
        for anim in anims {
            if let Some(samps) = anim["samplers"].as_array_mut() {
                for s in samps {
                    if let Some(idx) = s["input"].as_u64().map(|v| v as usize) {
                        s["input"] = json!(mark_acc(idx, &mut live_accs, &mut acc_seen));
                    }
                    if let Some(idx) = s["output"].as_u64().map(|v| v as usize) {
                        s["output"] = json!(mark_acc(idx, &mut live_accs, &mut acc_seen));
                    }
                }
            }
        }
    }

    let old_accs = doc.gltf["accessors"].as_array().cloned().unwrap_or_default();
    let old_bvs = doc.gltf["bufferViews"].as_array().cloned().unwrap_or_default();
    let mut new_accs: Vec<Value> = Vec::with_capacity(live_accs.len());
    let mut live_bvs: Vec<usize> = Vec::new();
    let mut bv_seen: HashMap<usize, usize> = HashMap::new();
    let mut mark_bv = |idx: usize| -> usize {
        if let Some(&new_i) = bv_seen.get(&idx) {
            new_i
        } else {
            let new_i = live_bvs.len();
            live_bvs.push(idx);
            bv_seen.insert(idx, new_i);
            new_i
        }
    };

    for &old_ai in &live_accs {
        let mut acc = old_accs
            .get(old_ai)
            .cloned()
            .ok_or_else(|| format!("missing accessor {}", old_ai))?;
        if let Some(bv_i) = acc["bufferView"].as_u64().map(|v| v as usize) {
            acc["bufferView"] = json!(mark_bv(bv_i));
        }
        if let Some(sparse) = acc.get_mut("sparse").and_then(|v| v.as_object_mut()) {
            if let Some(idx_bv) = sparse
                .get("indices")
                .and_then(|v| v.get("bufferView"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
            {
                sparse["indices"]["bufferView"] = json!(mark_bv(idx_bv));
            }
            if let Some(val_bv) = sparse
                .get("values")
                .and_then(|v| v.get("bufferView"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
            {
                sparse["values"]["bufferView"] = json!(mark_bv(val_bv));
            }
        }
        new_accs.push(acc);
    }

    if let Some(images) = doc.gltf.get_mut("images").and_then(|v| v.as_array_mut()) {
        for img in images {
            if let Some(bv_i) = img["bufferView"].as_u64().map(|v| v as usize) {
                img["bufferView"] = json!(mark_bv(bv_i));
            }
        }
    }

    let mut new_bvs: Vec<Value> = Vec::with_capacity(live_bvs.len());
    let mut new_bin: Vec<u8> = Vec::new();
    for &old_bvi in &live_bvs {
        let mut bv = old_bvs
            .get(old_bvi)
            .cloned()
            .ok_or_else(|| format!("missing bufferView {}", old_bvi))?;
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
        let end = off.saturating_add(len).min(doc.bin.len());
        pad4(&mut new_bin);
        let new_off = new_bin.len();
        if off <= end {
            new_bin.extend_from_slice(&doc.bin[off..end]);
        }
        pad4(&mut new_bin);
        bv["buffer"] = json!(0);
        bv["byteOffset"] = json!(new_off);
        bv["byteLength"] = json!(end.saturating_sub(off));
        new_bvs.push(bv);
    }

    doc.bin = new_bin;
    doc.gltf["accessors"] = Value::Array(new_accs);
    doc.gltf["bufferViews"] = Value::Array(new_bvs);
    Ok(())
}

// =========================================================================
// 1. compact_glb_mesh
// =========================================================================

/// Drop unreferenced vertices (e.g. after `remove_triangles`), compacting `POSITION`, `NORMAL`,
/// `TEXCOORD_0`, `_WIGGLE`, `JOINTS_0`, `WEIGHTS_0`, `TANGENT`, `COLOR_0` and remapping indices.
/// Returns `(glb_bytes, {"verts_before": int, "verts_after": int, "tris": int})`.
pub fn compact_glb_mesh(glb_bytes: &[u8]) -> Result<(Vec<u8>, Value), String> {
    let mut doc = GlbDoc::from_bytes(glb_bytes)?;
    if doc.gltf["meshes"]
        .as_array()
        .map(|a| a.is_empty())
        .unwrap_or(true)
    {
        return Err("GLB contains no meshes to compact.".into());
    }

    let prims = doc.scene_dfs_primitives();
    if prims.is_empty() {
        return Err("GLB contains no mesh primitives.".into());
    }

    let mut verts_before = 0usize;
    let mut verts_after = 0usize;
    let mut total_tris = 0usize;

    for (mi, pi) in prims {
        let prim = doc.gltf["meshes"][mi]["primitives"][pi].clone();
        let mode = prim["mode"].as_u64().unwrap_or(4);
        if !(4..=6).contains(&mode) {
            continue;
        }
        let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let (raw_pos, nv, pos_k) = read_accessor_f32(&doc.gltf, &doc.bin, pos_acc)?;
        if pos_k < 3 || nv == 0 {
            continue;
        }
        verts_before += nv;

        let raw_idx: Vec<u32> = if let Some(idx_i) = prim["indices"].as_u64().map(|v| v as usize) {
            doc.read_accessor_u32(idx_i)?
        } else {
            (0..nv as u32).collect()
        };
        let all_tris = triangle_list(mode, &raw_idx);
        let real_tris: Vec<[u32; 3]> = all_tris
            .into_iter()
            .filter(|t| {
                t[0] != t[1]
                    && t[1] != t[2]
                    && t[0] != t[2]
                    && (t[0] as usize) < nv
                    && (t[1] as usize) < nv
                    && (t[2] as usize) < nv
            })
            .collect();

        let (kept_tris, prim_tris) = if real_tris.is_empty() {
            // glTF requires non-empty indices on an indexed primitive; keep vertex 0 placeholder.
            (vec![[0u32, 0, 0]], 0usize)
        } else {
            let n = real_tris.len();
            (real_tris, n)
        };
        total_tris += prim_tris;

        let mut used = vec![false; nv];
        for &[a, b, c] in &kept_tris {
            used[a as usize] = true;
            used[b as usize] = true;
            used[c as usize] = true;
        }
        let mut old_to_new = vec![u32::MAX; nv];
        let mut keep_order: Vec<usize> = Vec::with_capacity(nv);
        for (old_v, &is_used) in used.iter().enumerate() {
            if is_used {
                old_to_new[old_v] = keep_order.len() as u32;
                keep_order.push(old_v);
            }
        }
        let new_nv = keep_order.len();
        verts_after += new_nv;

        // Read optional attributes before mutating doc
        let nrm = read_prim_fvec_attr(&doc.gltf, &doc.bin, &prim, "NORMAL", nv, 3)?;
        let uv = read_prim_fvec_attr(&doc.gltf, &doc.bin, &prim, "TEXCOORD_0", nv, 2)?;
        let wig = read_prim_fvec_attr(&doc.gltf, &doc.bin, &prim, "_WIGGLE", nv, 3)?;
        let tan = read_prim_fvec_attr(&doc.gltf, &doc.bin, &prim, "TANGENT", nv, 4)?;
        let col = read_prim_fvec_attr(&doc.gltf, &doc.bin, &prim, "COLOR_0", nv, 4)?;
        let joints = read_prim_uvec_attr(&doc.gltf, &doc.bin, &prim, "JOINTS_0", nv, 4)?;
        let weights = read_prim_fvec_attr(&doc.gltf, &doc.bin, &prim, "WEIGHTS_0", nv, 4)?;

        let gather_f = |src: &[f32], stride: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(keep_order.len() * stride);
            for &ov in &keep_order {
                out.extend_from_slice(&src[ov * stride..ov * stride + stride]);
            }
            out
        };

        let mut pos_in = Vec::with_capacity(nv * 3);
        for i in 0..nv {
            pos_in.extend_from_slice(&raw_pos[i * pos_k..i * pos_k + 3]);
        }
        let new_pos = gather_f(&pos_in, 3);
        let pos_ai = doc.append_f32_accessor(&new_pos, "VEC3", Some(34962), true);

        let mut new_attrs = serde_json::Map::new();
        new_attrs.insert("POSITION".into(), json!(pos_ai));

        if let Some(ref s) = nrm {
            let v = gather_f(s, 3);
            new_attrs.insert(
                "NORMAL".into(),
                json!(doc.append_f32_accessor(&v, "VEC3", Some(34962), false)),
            );
        }
        if let Some(ref s) = uv {
            let v = gather_f(s, 2);
            new_attrs.insert(
                "TEXCOORD_0".into(),
                json!(doc.append_f32_accessor(&v, "VEC2", Some(34962), false)),
            );
        }
        if let Some(ref s) = wig {
            let v = gather_f(s, 3);
            new_attrs.insert(
                "_WIGGLE".into(),
                json!(doc.append_f32_accessor(&v, "VEC3", Some(34962), false)),
            );
        }
        if let Some(ref s) = tan {
            let v = gather_f(s, 4);
            new_attrs.insert(
                "TANGENT".into(),
                json!(doc.append_f32_accessor(&v, "VEC4", Some(34962), false)),
            );
        }
        if let Some(ref s) = col {
            let v = gather_f(s, 4);
            new_attrs.insert(
                "COLOR_0".into(),
                json!(doc.append_f32_accessor(&v, "VEC4", Some(34962), false)),
            );
        }
        if let Some((ref js, comp)) = joints {
            let mut j_rows = Vec::with_capacity(keep_order.len());
            let mut max_j = 0u16;
            for &ov in &keep_order {
                let row = [js[ov * 4], js[ov * 4 + 1], js[ov * 4 + 2], js[ov * 4 + 3]];
                max_j = max_j.max(row[0]).max(row[1]).max(row[2]).max(row[3]);
                j_rows.push(row);
            }
            let j_ai = if comp == 5121 && max_j <= 255 {
                let rows8: Vec<[u8; 4]> = j_rows
                    .iter()
                    .map(|r| [r[0] as u8, r[1] as u8, r[2] as u8, r[3] as u8])
                    .collect();
                doc.append_u8_vec4_accessor(&rows8, Some(34962))
            } else {
                doc.append_u16_vec4_accessor(&j_rows, Some(34962))
            };
            new_attrs.insert("JOINTS_0".into(), json!(j_ai));
        }
        if let Some(ref s) = weights {
            let v = gather_f(s, 4);
            new_attrs.insert(
                "WEIGHTS_0".into(),
                json!(doc.append_f32_accessor(&v, "VEC4", Some(34962), false)),
            );
        }

        let mut new_idx: Vec<u32> = Vec::with_capacity(kept_tris.len() * 3);
        for &[a, b, c] in &kept_tris {
            new_idx.push(old_to_new[a as usize]);
            new_idx.push(old_to_new[b as usize]);
            new_idx.push(old_to_new[c as usize]);
        }
        let idx_ai = if new_nv <= 65535 {
            let mut raw = Vec::with_capacity(new_idx.len() * 2);
            for &i in &new_idx {
                raw.extend_from_slice(&(i as u16).to_le_bytes());
            }
            let bv_idx = doc.append_buffer_view(&raw, Some(34963));
            let acc_idx = doc.gltf["accessors"].as_array().unwrap().len();
            doc.gltf["accessors"].as_array_mut().unwrap().push(json!({
                "bufferView": bv_idx,
                "componentType": 5123u64,
                "count": new_idx.len(),
                "type": "SCALAR",
            }));
            acc_idx
        } else {
            doc.append_u32_accessor(&new_idx, Some(34963))
        };

        let pmut = &mut doc.gltf["meshes"][mi]["primitives"][pi];
        pmut["attributes"] = Value::Object(new_attrs);
        pmut["indices"] = json!(idx_ai);
        pmut["mode"] = json!(4u64);
    }

    compact_doc_buffers(&mut doc)?;
    let out = doc.into_bytes()?;
    Ok((
        out,
        json!({
            "verts_before": verts_before,
            "verts_after": verts_after,
            "tris": total_tris,
        }),
    ))
}

// =========================================================================
// 3. clear_base_body_clipping
// =========================================================================

/// Push outfit vertices penetrating (or closer than `clearance_m` to) `base_glb` outward
/// along the base surface normal, then smooth the transition ring.
/// Returns `(glb_bytes, {"moved": int, "max_push_m": float})`.
pub fn clear_base_body_clipping(
    outfit_glb: &[u8],
    base_glb: &[u8],
    mask: Option<&[bool]>,
    clearance_m: f32,
    smooth_iters: usize,
) -> Result<(Vec<u8>, Value), String> {
    if !clearance_m.is_finite() || clearance_m < 0.0 {
        return Err("clearance_m must be a finite non-negative number.".into());
    }
    let mut doc = GlbDoc::from_bytes(outfit_glb)?;
    if doc.gltf["meshes"]
        .as_array()
        .map(|a| a.is_empty())
        .unwrap_or(true)
    {
        return Err("Outfit GLB contains no meshes.".into());
    }
    doc.bake_node_transforms();
    let prims = doc.scene_dfs_primitives();
    if prims.is_empty() {
        return Err("Outfit GLB contains no mesh primitives.".into());
    }

    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut prim_ranges: Vec<((usize, usize), usize, usize)> = Vec::new();

    for &(mi, pi) in &prims {
        let prim = &doc.gltf["meshes"][mi]["primitives"][pi];
        let mode = prim["mode"].as_u64().unwrap_or(4);
        if !(4..=6).contains(&mode) {
            continue;
        }
        let pos_ai = prim["attributes"]["POSITION"].as_u64().unwrap() as usize;
        let (raw_p, nv, k) = read_accessor_f32(&doc.gltf, &doc.bin, pos_ai)?;
        if k < 3 || nv == 0 {
            continue;
        }
        let off = positions.len();
        for i in 0..nv {
            positions.push([
                raw_p[i * k] as f64,
                raw_p[i * k + 1] as f64,
                raw_p[i * k + 2] as f64,
            ]);
        }
        let raw_idx = if let Some(idx_i) = prim["indices"].as_u64().map(|v| v as usize) {
            doc.read_accessor_u32(idx_i)?
        } else {
            (0..nv as u32).collect()
        };
        for t in triangle_list(mode, &raw_idx) {
            if (t[0] as usize) < nv && (t[1] as usize) < nv && (t[2] as usize) < nv {
                faces.push([off + t[0] as usize, off + t[1] as usize, off + t[2] as usize]);
            }
        }
        prim_ranges.push(((mi, pi), off, positions.len()));
    }

    let total_v = positions.len();
    if total_v == 0 {
        return Err("Outfit GLB contains zero vertices.".into());
    }
    if let Some(m) = mask {
        if m.len() != total_v {
            return Err(format!(
                "Vertex mask length mismatch: expected {}, got {}.",
                total_v,
                m.len()
            ));
        }
    }

    let base_mesh = read_glb_bytes(base_glb)?;
    if base_mesh.positions.is_empty() || base_mesh.indices.len() < 3 {
        return Err("Base GLB contains no triangles.".into());
    }
    let base_verts: Vec<[f64; 3]> = base_mesh
        .positions
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let base_faces: Vec<[usize; 3]> = base_mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .filter(|t| {
            t[0] < base_verts.len() && t[1] < base_verts.len() && t[2] < base_verts.len()
        })
        .collect();
    if base_faces.is_empty() {
        return Err("Base GLB contains no valid triangles.".into());
    }

    let (base_mn, base_mx, _) = bbox_and_diag(&base_verts);
    let pad = (clearance_m as f64 * 4.0).max(0.25);
    let inside_base_bbox = |p: [f64; 3]| -> bool {
        p[0] >= base_mn[0] - pad
            && p[0] <= base_mx[0] + pad
            && p[1] >= base_mn[1] - pad
            && p[1] <= base_mx[1] + pad
            && p[2] >= base_mn[2] - pad
            && p[2] <= base_mx[2] + pad
    };

    let grid = TriGrid3::build(base_verts, base_faces, (clearance_m as f64 * 4.0).max(0.02));
    let (_, _, out_diag) = bbox_and_diag(&positions);
    let weld_tol = (out_diag * 1e-5).max(1e-9);
    let (v_to_w, orig_w_pos, w_groups) = weld_positions(&positions, weld_tol);
    let n_welded = orig_w_pos.len();
    let mut w_pos = orig_w_pos.clone();

    let w_masked: Vec<bool> = match mask {
        None => vec![true; n_welded],
        Some(m) => w_groups
            .iter()
            .map(|grp| grp.iter().any(|&v| m[v]))
            .collect(),
    };

    let clear = clearance_m as f64;
    let mut pushed = vec![false; n_welded];

    let push_if_clipping = |p: [f64; 3]| -> Option<[f64; 3]> {
        let hit = grid.nearest(p)?;
        let diff = v3_sub(p, hit.closest_pt);
        let signed = if v3_dot(diff, hit.normal) >= 0.0 {
            hit.dist
        } else {
            -hit.dist
        };
        if signed < clear && (signed >= 0.0 || inside_base_bbox(p)) {
            Some(v3_add(hit.closest_pt, v3_scale(hit.normal, clear)))
        } else {
            None
        }
    };

    for w in 0..n_welded {
        if !w_masked[w] {
            continue;
        }
        if let Some(target) = push_if_clipping(w_pos[w]) {
            w_pos[w] = target;
            pushed[w] = true;
        }
    }

    if !pushed.iter().any(|&b| b) {
        return Ok((
            outfit_glb.to_vec(),
            json!({"moved": 0usize, "max_push_m": 0.0}),
        ));
    }

    if smooth_iters > 0 {
        let adj = build_welded_adjacency(&faces, &v_to_w, n_welded);
        // Transition ring: pushed vertices adjacent to an unpushed vertex, plus 1-ring unpushed
        // neighbors of pushed vertices.
        let mut is_transition = vec![false; n_welded];
        for w in 0..n_welded {
            if pushed[w] {
                if adj[w].iter().any(|&nb| !pushed[nb]) {
                    is_transition[w] = true;
                }
            } else if adj[w].iter().any(|&nb| pushed[nb]) {
                is_transition[w] = true;
            }
        }
        let mut next = w_pos.clone();
        for _ in 0..smooth_iters {
            for w in 0..n_welded {
                if !is_transition[w] || adj[w].is_empty() {
                    next[w] = w_pos[w];
                    continue;
                }
                let mut avg = [0.0f64; 3];
                for &nb in &adj[w] {
                    avg = v3_add(avg, w_pos[nb]);
                }
                avg = v3_scale(avg, 1.0 / adj[w].len() as f64);
                let mut cand = v3_add(v3_scale(w_pos[w], 0.5), v3_scale(avg, 0.5));
                if w_masked[w] {
                    if let Some(clamped) = push_if_clipping(cand) {
                        cand = clamped;
                    }
                }
                next[w] = cand;
            }
            w_pos.copy_from_slice(&next);
        }
    }

    let mut moved = 0usize;
    let mut max_push_m = 0.0f64;
    let mut new_positions: Vec<[f32; 3]> = Vec::with_capacity(total_v);
    for v in 0..total_v {
        let wp = w_pos[v_to_w[v]];
        let d = v3_norm(v3_sub(wp, positions[v]));
        if d > 1e-7 {
            moved += 1;
            if d > max_push_m {
                max_push_m = d;
            }
        }
        new_positions.push([wp[0] as f32, wp[1] as f32, wp[2] as f32]);
    }

    let new_verts_f64: Vec<[f64; 3]> = new_positions
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let (w_nrms, _) = compute_welded_and_face_normals(&new_verts_f64, &faces, &v_to_w, n_welded);
    let new_normals: Vec<[f32; 3]> = (0..total_v)
        .map(|v| {
            let n = w_nrms[v_to_w[v]];
            [n[0] as f32, n[1] as f32, n[2] as f32]
        })
        .collect();

    for ((mi, pi), s, e) in prim_ranges {
        let p_flat: Vec<f32> = new_positions[s..e].iter().flat_map(|p| p.iter().copied()).collect();
        let n_flat: Vec<f32> = new_normals[s..e].iter().flat_map(|n| n.iter().copied()).collect();
        let p_ai = doc.append_f32_accessor(&p_flat, "VEC3", Some(34962), true);
        let n_ai = doc.append_f32_accessor(&n_flat, "VEC3", Some(34962), false);
        let attrs = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]
            .as_object_mut()
            .ok_or("primitive missing attributes")?;
        attrs.insert("POSITION".into(), json!(p_ai));
        attrs.insert("NORMAL".into(), json!(n_ai));
    }

    compact_doc_buffers(&mut doc)?;
    let out = doc.into_bytes()?;
    Ok((
        out,
        json!({
            "moved": moved,
            "max_push_m": max_push_m,
        }),
    ))
}

// =========================================================================
// 6. set_glb_double_sided
// =========================================================================

/// Set `doubleSided` on all glTF materials cleanly without altering textures/skins/animations.
pub fn set_glb_double_sided(glb_bytes: &[u8], enabled: bool) -> Result<Vec<u8>, String> {
    let mut doc = GlbDoc::from_bytes(glb_bytes)?;
    let has_mats = doc
        .gltf
        .get("materials")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    if has_mats {
        if let Some(mats) = doc.gltf["materials"].as_array_mut() {
            for mat in mats {
                if let Some(obj) = mat.as_object_mut() {
                    obj.insert("doubleSided".into(), json!(enabled));
                    if let Some(ex) = obj.get_mut("extras").and_then(|v| v.as_object_mut()) {
                        if enabled {
                            ex.insert("ps_double_sided".into(), json!(true));
                        } else {
                            ex.remove("ps_double_sided");
                        }
                    }
                    if obj
                        .get("extras")
                        .and_then(|v| v.as_object())
                        .map(|o| o.is_empty())
                        .unwrap_or(false)
                    {
                        obj.remove("extras");
                    }
                }
            }
        }
    } else if enabled {
        doc.gltf["materials"] = json!([{"doubleSided": true}]);
        if let Some(meshes) = doc.gltf.get_mut("meshes").and_then(|v| v.as_array_mut()) {
            for mesh in meshes {
                if let Some(prims) = mesh.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                    for prim in prims {
                        if prim.get("material").is_none() {
                            prim["material"] = json!(0);
                        }
                    }
                }
            }
        }
    }

    doc.into_bytes()
}

// =========================================================================
// 8. merge_character_glbs
// =========================================================================

fn bare_bone_name(name: &str) -> String {
    let s = name.rsplit_once([':', '|']).map(|(_, tail)| tail).unwrap_or(name);
    let low = s.to_ascii_lowercase();
    low.strip_prefix("mixamorig").unwrap_or(&low).to_string()
}

fn copy_prim_attr_f32(
    src_doc: &GlbDoc,
    dst_doc: &mut GlbDoc,
    prim: &Value,
    name: &str,
    nv: usize,
    comps: usize,
    acc_type: &str,
    with_minmax: bool,
) -> Result<Option<usize>, String> {
    let Some(v) = read_prim_fvec_attr(&src_doc.gltf, &src_doc.bin, prim, name, nv, comps)? else {
        return Ok(None);
    };
    Ok(Some(dst_doc.append_f32_accessor(&v, acc_type, Some(34962), with_minmax)))
}

fn remap_tex_ref(obj: &mut serde_json::Map<String, Value>, field: &str, tex_offset: usize) {
    if let Some(tr) = obj.get_mut(field).and_then(|v| v.as_object_mut()) {
        if let Some(ti) = tr.get("index").and_then(|v| v.as_u64()) {
            tr.insert("index".into(), json!(ti as usize + tex_offset));
        }
    }
}

fn push_mesh_node(out: &mut GlbDoc, name: &str, prims: Vec<Value>, skin: Option<usize>) -> usize {
    let meshes = out.gltf["meshes"].as_array_mut().unwrap();
    let mut node = json!({"name": name, "mesh": meshes.len()});
    meshes.push(json!({"name": name, "primitives": prims}));
    if let Some(skin) = skin {
        node["skin"] = json!(skin);
    }
    let nodes = out.gltf["nodes"].as_array_mut().unwrap();
    nodes.push(node);
    nodes.len() - 1
}

/// Merge named GLBs sharing a compatible skeleton (or static meshes) into one GLB with one
/// unified skeleton and animation clips, preserving each outfit's crisp pixel atlas. Each input
/// is a mesh node of its own name, so a game can show one outfit and hide the others.
pub fn merge_character_glbs(glbs: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    if glbs.is_empty() {
        return Err("merge_character_glbs: provide at least one GLB.".into());
    }
    let mut docs: Vec<GlbDoc> = Vec::with_capacity(glbs.len());
    for (idx, (_, raw)) in glbs.iter().enumerate() {
        let mut doc = GlbDoc::from_bytes(raw)
            .map_err(|e| format!("merge_character_glbs: GLB {}: {}", idx, e))?;
        doc.bake_node_transforms();
        docs.push(doc);
    }

    let ref_skin_doc_idx = docs.iter().position(|d| {
        d.gltf
            .get("skins")
            .and_then(|v| v.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false)
    });

    let mut out = GlbDoc::new_empty("Polysprite Rust");
    let mut ref_bones: Vec<String> = Vec::new();
    let mut ref_bone_map: HashMap<String, usize> = HashMap::new();
    let mut ref_bare_map: HashMap<String, usize> = HashMap::new();
    let mut unified_joint_nodes: Vec<usize> = Vec::new();

    // 1. Unified skeleton & animations from the first skinned GLB
    if let Some(ri) = ref_skin_doc_idx {
        let ref_doc = &docs[ri];
        let ref_skin = &ref_doc.gltf["skins"][0];
        let old_joint_nodes: Vec<usize> = ref_skin["joints"]
            .as_array()
            .ok_or("Reference skinned GLB has no joints.")?
            .iter()
            .filter_map(|v| v.as_u64().map(|u| u as usize))
            .collect();
        if old_joint_nodes.is_empty() {
            return Err("Reference skinned GLB has empty joints list.".into());
        }
        let mut old_to_new_node: HashMap<usize, usize> = HashMap::with_capacity(old_joint_nodes.len());
        for (ji, &old_ni) in old_joint_nodes.iter().enumerate() {
            let new_ni = out.gltf["nodes"].as_array().unwrap().len();
            old_to_new_node.insert(old_ni, new_ni);
            unified_joint_nodes.push(new_ni);
            let nd = ref_doc.gltf["nodes"]
                .get(old_ni)
                .ok_or("Reference joint node index out of range.")?;
            let bname = nd["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("bone_{}", ji));
            ref_bone_map.insert(bname.clone(), ji);
            ref_bare_map.entry(bare_bone_name(&bname)).or_insert(ji);
            ref_bones.push(bname);
            out.gltf["nodes"].as_array_mut().unwrap().push(nd.clone());
        }
        for &new_ni in &unified_joint_nodes {
            let remapped_chs: Option<Vec<Value>> = out.gltf["nodes"][new_ni]
                .get("children")
                .and_then(|v| v.as_array())
                .map(|chs| {
                    chs.iter()
                        .filter_map(|c| c.as_u64().and_then(|ci| old_to_new_node.get(&(ci as usize))))
                        .map(|&ni| json!(ni))
                        .collect()
                });
            if let Some(obj) = out.gltf["nodes"][new_ni].as_object_mut() {
                obj.remove("mesh");
                obj.remove("skin");
                match remapped_chs {
                    Some(v) if !v.is_empty() => {
                        obj.insert("children".into(), Value::Array(v));
                    }
                    _ => {
                        obj.remove("children");
                    }
                }
            }
        }

        // Copy exact inverseBindMatrices floats when present
        let ibm_acc = if let Some(old_ibm) = ref_skin["inverseBindMatrices"].as_u64().map(|v| v as usize) {
            let (raw_ibm, _, _) = read_accessor_f32(&ref_doc.gltf, &ref_doc.bin, old_ibm)?;
            out.append_f32_accessor(&raw_ibm, "MAT4", None, false)
        } else {
            let binding = rig3d::read_rig_glb(glbs[ri].1)?;
            let mut ibm = Vec::with_capacity(binding.joint_positions.len() * 16);
            for j in &binding.joint_positions {
                ibm.extend_from_slice(&[
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -j[0], -j[1], -j[2], 1.0,
                ]);
            }
            out.append_f32_accessor(&ibm, "MAT4", None, false)
        };

        let skel_root = ref_skin["skeleton"]
            .as_u64()
            .and_then(|s| old_to_new_node.get(&(s as usize)).copied())
            .unwrap_or(unified_joint_nodes[0]);
        out.gltf["skins"] = json!([{
            "name": ref_skin["name"].as_str().unwrap_or("Armature"),
            "joints": unified_joint_nodes,
            "inverseBindMatrices": ibm_acc,
            "skeleton": skel_root,
        }]);

        // Copy animations from the first skinned GLB that has animations
        let anim_doc_idx = docs
            .iter()
            .position(|d| {
                d.gltf
                    .get("animations")
                    .and_then(|v| v.as_array())
                    .map(|a| !a.is_empty())
                    .unwrap_or(false)
            })
            .unwrap_or(ri);
        let anim_doc = &docs[anim_doc_idx];
        let mut anim_node_map: HashMap<usize, usize> = HashMap::new();
        if let Some(a_joints) = anim_doc.gltf["skins"][0]["joints"].as_array() {
            for (aj_idx, v) in a_joints.iter().enumerate() {
                if let Some(old_ni) = v.as_u64().map(|u| u as usize) {
                    let bname = anim_doc.gltf["nodes"][old_ni]["name"]
                        .as_str()
                        .unwrap_or("");
                    let target_ji = ref_bone_map
                        .get(bname)
                        .copied()
                        .or_else(|| ref_bare_map.get(&bare_bone_name(bname)).copied())
                        .or_else(|| (aj_idx < unified_joint_nodes.len()).then_some(aj_idx));
                    if let Some(ji) = target_ji {
                        anim_node_map.insert(old_ni, unified_joint_nodes[ji]);
                    }
                }
            }
        }
        if let Some(anims) = anim_doc.gltf.get("animations").and_then(|v| v.as_array()) {
            let mut new_anims = Vec::new();
            for anim in anims {
                let mut acc_remap: HashMap<usize, usize> = HashMap::new();
                let mut new_samps = Vec::new();
                let mut samp_remap: HashMap<usize, usize> = HashMap::new();
                let old_samps = anim["samplers"].as_array().map(|v| v.as_slice()).unwrap_or(&[]);
                let old_chans = anim["channels"].as_array().map(|v| v.as_slice()).unwrap_or(&[]);
                let mut new_chans = Vec::new();
                for ch in old_chans {
                    let Some(old_target_node) = ch["target"]["node"].as_u64().map(|v| v as usize) else {
                        continue;
                    };
                    let Some(&new_target_node) = anim_node_map.get(&old_target_node) else {
                        continue;
                    };
                    let Some(old_si) = ch["sampler"].as_u64().map(|v| v as usize) else {
                        continue;
                    };
                    let Some(old_s) = old_samps.get(old_si) else {
                        continue;
                    };
                    let new_si = if let Some(&si) = samp_remap.get(&old_si) {
                        si
                    } else {
                        let copy_anim_acc = |old_ai: usize, out_doc: &mut GlbDoc, map: &mut HashMap<usize, usize>| -> Result<usize, String> {
                            if let Some(&na) = map.get(&old_ai) {
                                return Ok(na);
                            }
                            let acc_type = anim_doc.gltf["accessors"][old_ai]["type"]
                                .as_str()
                                .unwrap_or("SCALAR");
                            let has_mm = anim_doc.gltf["accessors"][old_ai].get("min").is_some();
                            let (data, _, _) = read_accessor_f32(&anim_doc.gltf, &anim_doc.bin, old_ai)?;
                            let na = out_doc.append_f32_accessor(&data, acc_type, None, has_mm);
                            map.insert(old_ai, na);
                            Ok(na)
                        };
                        let in_ai = old_s["input"].as_u64().ok_or("animation sampler missing input")? as usize;
                        let out_ai = old_s["output"].as_u64().ok_or("animation sampler missing output")? as usize;
                        let new_in = copy_anim_acc(in_ai, &mut out, &mut acc_remap)?;
                        let new_out = copy_anim_acc(out_ai, &mut out, &mut acc_remap)?;
                        let mut ns = old_s.clone();
                        ns["input"] = json!(new_in);
                        ns["output"] = json!(new_out);
                        let si = new_samps.len();
                        new_samps.push(ns);
                        samp_remap.insert(old_si, si);
                        si
                    };
                    let mut nch = ch.clone();
                    nch["sampler"] = json!(new_si);
                    nch["target"]["node"] = json!(new_target_node);
                    new_chans.push(nch);
                }
                if !new_chans.is_empty() {
                    let mut na = anim.clone();
                    na["samplers"] = Value::Array(new_samps);
                    na["channels"] = Value::Array(new_chans);
                    new_anims.push(na);
                }
            }
            if !new_anims.is_empty() {
                out.gltf["animations"] = Value::Array(new_anims);
            }
        }
    }

    // 2. Append samplers, images, textures, materials, and primitives from each GLB
    let mut samplers_out: Vec<Value> = Vec::new();
    let mut images_out: Vec<Value> = Vec::new();
    let mut textures_out: Vec<Value> = Vec::new();
    let mut materials_out: Vec<Value> = Vec::new();
    let mut scene_nodes: Vec<usize> = unified_joint_nodes.first().copied().into_iter().collect();

    for (doc_idx, doc) in docs.iter().enumerate() {
        let mut skinned_prims: Vec<Value> = Vec::new();
        let mut static_prims: Vec<Value> = Vec::new();
        let samp_off = samplers_out.len();
        if let Some(samps) = doc.gltf.get("samplers").and_then(|v| v.as_array()) {
            samplers_out.extend(samps.iter().cloned());
        }

        let img_off = images_out.len();
        if let Some(imgs) = doc.gltf.get("images").and_then(|v| v.as_array()) {
            for img in imgs {
                let mut ni = img.clone();
                if let Some(old_bv) = img["bufferView"].as_u64().map(|v| v as usize) {
                    if let Some(bv) = doc.gltf["bufferViews"].get(old_bv) {
                        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
                        let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
                        let end = off.saturating_add(len).min(doc.bin.len());
                        let new_bv = out.append_buffer_view(&doc.bin[off..end], None);
                        ni["bufferView"] = json!(new_bv);
                    }
                }
                images_out.push(ni);
            }
        }

        let tex_off = textures_out.len();
        if let Some(texs) = doc.gltf.get("textures").and_then(|v| v.as_array()) {
            for tex in texs {
                let mut nt = tex.clone();
                if let Some(si) = nt["source"].as_u64() {
                    nt["source"] = json!(si as usize + img_off);
                }
                if let Some(smi) = nt["sampler"].as_u64() {
                    nt["sampler"] = json!(smi as usize + samp_off);
                }
                textures_out.push(nt);
            }
        }

        let mat_off = materials_out.len();
        if let Some(mats) = doc.gltf.get("materials").and_then(|v| v.as_array()) {
            for mat in mats {
                let mut nm = mat.clone();
                if let Some(obj) = nm.as_object_mut() {
                    if let Some(pbr) = obj
                        .get_mut("pbrMetallicRoughness")
                        .and_then(|v| v.as_object_mut())
                    {
                        remap_tex_ref(pbr, "baseColorTexture", tex_off);
                        remap_tex_ref(pbr, "metallicRoughnessTexture", tex_off);
                    }
                    remap_tex_ref(obj, "normalTexture", tex_off);
                    remap_tex_ref(obj, "occlusionTexture", tex_off);
                    remap_tex_ref(obj, "emissiveTexture", tex_off);
                }
                materials_out.push(nm);
            }
        }

        // Build bone-index remap for this doc if skinned
        let doc_has_skin = doc
            .gltf
            .get("skins")
            .and_then(|v| v.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        let joint_remap: Option<Vec<u16>> = if doc_has_skin && !ref_bones.is_empty() {
            let j_nodes = doc.gltf["skins"][0]["joints"]
                .as_array()
                .ok_or("Skinned GLB has no joints.")?;
            let mut rmap = Vec::with_capacity(j_nodes.len());
            for (ji, v) in j_nodes.iter().enumerate() {
                let ni = v.as_u64().ok_or("Invalid joint index.")? as usize;
                let bname = doc.gltf["nodes"][ni]["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("bone_{}", ji));
                let target = ref_bone_map
                    .get(&bname)
                    .copied()
                    .or_else(|| ref_bare_map.get(&bare_bone_name(&bname)).copied())
                    .ok_or_else(|| {
                        format!(
                            "Cannot merge GLBs with incompatible skeletons: GLB {} bone '{}' not found in base skeleton.",
                            doc_idx, bname
                        )
                    })?;
                rmap.push(target as u16);
            }
            Some(rmap)
        } else {
            None
        };

        for (mi, pi) in doc.scene_dfs_primitives() {
            let prim = &doc.gltf["meshes"][mi]["primitives"][pi];
            let mode = prim["mode"].as_u64().unwrap_or(4);
            if !(4..=6).contains(&mode) {
                continue;
            }
            let pos_ai = prim["attributes"]["POSITION"].as_u64().unwrap() as usize;
            let (raw_pos, nv, pos_k) = read_accessor_f32(&doc.gltf, &doc.bin, pos_ai)?;
            if pos_k < 3 || nv == 0 {
                continue;
            }
            let mut pos_v = Vec::with_capacity(nv * 3);
            for i in 0..nv {
                pos_v.extend_from_slice(&raw_pos[i * pos_k..i * pos_k + 3]);
            }
            let mut attrs = serde_json::Map::new();
            attrs.insert(
                "POSITION".into(),
                json!(out.append_f32_accessor(&pos_v, "VEC3", Some(34962), true)),
            );
            for (aname, comps, atype) in [
                ("NORMAL", 3, "VEC3"),
                ("TEXCOORD_0", 2, "VEC2"),
                ("_WIGGLE", 3, "VEC3"),
                ("TANGENT", 4, "VEC4"),
                ("COLOR_0", 4, "VEC4"),
            ] {
                if let Some(ai) = copy_prim_attr_f32(doc, &mut out, prim, aname, nv, comps, atype, false)? {
                    attrs.insert(aname.into(), json!(ai));
                }
            }

            let mut prim_is_skinned = false;
            if let Some(ref rmap) = joint_remap {
                if let (Some((j_raw, j_comp)), Some(w_raw)) = (
                    read_prim_uvec_attr(&doc.gltf, &doc.bin, prim, "JOINTS_0", nv, 4)?,
                    read_prim_fvec_attr(&doc.gltf, &doc.bin, prim, "WEIGHTS_0", nv, 4)?,
                ) {
                    let mut j_rows: Vec<[u16; 4]> = Vec::with_capacity(nv);
                    let mut max_j = 0u16;
                    for i in 0..nv {
                        let mut row = [0u16; 4];
                        for c in 0..4 {
                            let old_j = j_raw[i * 4 + c] as usize;
                            let mapped = rmap.get(old_j).copied().ok_or_else(|| {
                                format!("GLB {} JOINTS_0 index {} out of range.", doc_idx, old_j)
                            })?;
                            row[c] = mapped;
                            max_j = max_j.max(mapped);
                        }
                        j_rows.push(row);
                    }
                    let j_ai = if j_comp == 5121 && max_j <= 255 {
                        let rows8: Vec<[u8; 4]> = j_rows
                            .iter()
                            .map(|r| [r[0] as u8, r[1] as u8, r[2] as u8, r[3] as u8])
                            .collect();
                        out.append_u8_vec4_accessor(&rows8, Some(34962))
                    } else {
                        out.append_u16_vec4_accessor(&j_rows, Some(34962))
                    };
                    let w_ai = out.append_f32_accessor(&w_raw, "VEC4", Some(34962), false);
                    attrs.insert("JOINTS_0".into(), json!(j_ai));
                    attrs.insert("WEIGHTS_0".into(), json!(w_ai));
                    prim_is_skinned = true;
                }
            }

            let raw_idx = if let Some(idx_i) = prim["indices"].as_u64().map(|v| v as usize) {
                doc.read_accessor_u32(idx_i)?
            } else {
                (0..nv as u32).collect()
            };
            let tris = triangle_list(mode, &raw_idx);
            let flat_idx: Vec<u32> = tris.into_iter().flat_map(|t| t).collect();
            let idx_ai = if nv <= 65535 {
                let mut raw = Vec::with_capacity(flat_idx.len() * 2);
                for &i in &flat_idx {
                    raw.extend_from_slice(&(i as u16).to_le_bytes());
                }
                let bv_idx = out.append_buffer_view(&raw, Some(34963));
                let acc_idx = out.gltf["accessors"].as_array().unwrap().len();
                out.gltf["accessors"].as_array_mut().unwrap().push(json!({
                    "bufferView": bv_idx,
                    "componentType": 5123u64,
                    "count": flat_idx.len(),
                    "type": "SCALAR",
                }));
                acc_idx
            } else {
                out.append_u32_accessor(&flat_idx, Some(34963))
            };

            let mut new_prim = json!({
                "attributes": Value::Object(attrs),
                "indices": idx_ai,
                "mode": 4u64,
            });
            if let Some(old_mat) = prim["material"].as_u64().map(|v| v as usize) {
                new_prim["material"] = json!(old_mat + mat_off);
            }
            if prim_is_skinned {
                skinned_prims.push(new_prim);
            } else {
                static_prims.push(new_prim);
            }
        }

        let name = glbs[doc_idx].0;
        let skinned = !skinned_prims.is_empty();
        if skinned {
            scene_nodes.push(push_mesh_node(&mut out, name, skinned_prims, Some(0)));
        }
        if !static_prims.is_empty() {
            let name = if skinned { format!("{name}_attachments") } else { name.to_string() };
            scene_nodes.push(push_mesh_node(&mut out, &name, static_prims, None));
        }
    }

    if out.gltf["meshes"].as_array().unwrap().is_empty() {
        return Err("merge_character_glbs: no mesh primitives found.".into());
    }

    if !samplers_out.is_empty() {
        out.gltf["samplers"] = Value::Array(samplers_out);
    }
    if !images_out.is_empty() {
        out.gltf["images"] = Value::Array(images_out);
    }
    if !textures_out.is_empty() {
        out.gltf["textures"] = Value::Array(textures_out);
    }
    if !materials_out.is_empty() {
        out.gltf["materials"] = Value::Array(materials_out);
    }

    out.gltf["scenes"] = json!([{"nodes": scene_nodes}]);
    out.gltf["scene"] = json!(0);

    out.into_bytes()
}

// =========================================================================
// 9. transfer_skin_weights
// =========================================================================

fn dense_to_top4(dense: &[f64]) -> ([u16; 4], [f32; 4]) {
    let mut pairs: Vec<(usize, f64)> = dense
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 1e-8)
        .map(|(i, &w)| (i, w))
        .collect();
    if pairs.is_empty() {
        return ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(4);
    let mut j = [0u16; 4];
    let mut w = [0.0f32; 4];
    let sum64: f64 = pairs.iter().map(|p| p.1).sum();
    if sum64 <= 1e-12 {
        return ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    for (k, &(bi, bw)) in pairs.iter().enumerate() {
        j[k] = bi as u16;
        w[k] = (bw / sum64) as f32;
    }
    let sum32: f32 = w.iter().sum();
    if sum32 > 1e-6 {
        for x in &mut w {
            *x /= sum32;
        }
    } else {
        w = [1.0, 0.0, 0.0, 0.0];
    }
    (j, w)
}

fn exact_base_joint_positions(base_rigged_glb: &[u8], fallback: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let Ok(doc) = GlbDoc::from_bytes(base_rigged_glb) else {
        return fallback.to_vec();
    };
    let Some(ibm_ai) = doc.gltf["skins"][0]["inverseBindMatrices"].as_u64().map(|v| v as usize) else {
        return fallback.to_vec();
    };
    let Ok((raw, cnt, comps)) = read_accessor_f32(&doc.gltf, &doc.bin, ibm_ai) else {
        return fallback.to_vec();
    };
    if comps != 16 || cnt != fallback.len() {
        return fallback.to_vec();
    }
    let mut out = Vec::with_capacity(cnt);
    for i in 0..cnt {
        let m = &raw[i * 16..(i + 1) * 16];
        let mut is_rot_id = true;
        for col in 0..3 {
            for row in 0..3 {
                let expect = if col == row { 1.0 } else { 0.0 };
                if (m[col * 4 + row] - expect).abs() > 1e-5 {
                    is_rot_id = false;
                    break;
                }
            }
        }
        if !is_rot_id {
            return fallback.to_vec();
        }
        out.push([-m[12], -m[13], -m[14]]);
    }
    out
}

/// Transfer skin weights from `base_rigged_glb` onto `outfit_glb` via Grid3 normal-weighted
/// k=4 surface IDW, averaging small disconnected parts when `rigid_loose_parts=true` and
/// smoothing along the garment edge graph.
///
/// Returns a `RigBinding` preserving exact `bones`, `parents`, and `joint_positions` so
/// `rig3d::assemble_rig_glb` produces bit-identical `inverseBindMatrices`.
pub fn transfer_skin_weights(
    outfit_glb: &[u8],
    base_rigged_glb: &[u8],
    rigid_loose_parts: bool,
    smooth_iters: usize,
) -> Result<RigBinding, String> {
    let base_binding = rig3d::read_rig_glb(base_rigged_glb)?;
    let joint_positions = exact_base_joint_positions(base_rigged_glb, &base_binding.joint_positions);
    let base_skin = weight_paint::read_skin(base_rigged_glb)?;
    let n_bones = base_binding.bones.len();
    if n_bones == 0 || base_skin.faces.is_empty() {
        return Err("Base rigged GLB has no bones or triangles.".into());
    }

    let (_, _, out_verts_f32, out_faces, _) = rig3d::load_glb_for_rig(outfit_glb, "free")?;
    let n_out = out_verts_f32.len();
    let out_verts: Vec<[f64; 3]> = out_verts_f32
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();

    let (_, _, out_diag) = bbox_and_diag(&out_verts);
    let out_tol = (out_diag * 1e-5).max(1e-9);
    let (v_to_w, w_pos, _) = weld_positions(&out_verts, out_tol);
    let n_welded = w_pos.len();
    let (w_nrms, _) = compute_welded_and_face_normals(&out_verts, &out_faces, &v_to_w, n_welded);

    let grid = TriGrid3::build(base_skin.positions, base_skin.faces, 0.04);
    let mut dense_w: Vec<Vec<f64>> = vec![vec![0.0f64; n_bones]; n_welded];

    for w in 0..n_welded {
        let q = w_pos[w];
        let q_nrm = w_nrms[w];
        let hits = grid.k_nearest(q, 4);
        if hits.is_empty() {
            dense_w[w][0] = 1.0;
            continue;
        }
        let mut total_w = 0.0f64;
        for hit in &hits {
            let d = hit.dist.max(1e-6);
            let n_factor = 0.25 + 0.75 * v3_dot(q_nrm, hit.normal).max(0.0);
            let sample_w = n_factor / (d * d);
            total_w += sample_w;

            let tri = grid.faces[hit.tri_idx];
            for corner in 0..3 {
                let bv = tri[corner];
                let bc = hit.bary[corner].max(0.0);
                if bc <= 1e-9 {
                    continue;
                }
                for slot in 0..4 {
                    let bi = base_skin.joints[bv][slot] as usize;
                    let bw = base_skin.weights[bv][slot];
                    if bi < n_bones && bw > 0.0 {
                        dense_w[w][bi] += sample_w * bc * bw;
                    }
                }
            }
        }
        let sum: f64 = dense_w[w].iter().sum();
        if sum > 1e-12 && total_w > 0.0 {
            for x in &mut dense_w[w] {
                *x /= sum;
            }
        } else {
            dense_w[w].fill(0.0);
            dense_w[w][0] = 1.0;
        }
    }

    let adj = build_welded_adjacency(&out_faces, &v_to_w, n_welded);
    let mut is_rigid = vec![false; n_welded];

    if rigid_loose_parts && n_welded > 0 {
        let mut seen = vec![false; n_welded];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        let mut queue = VecDeque::new();
        for start in 0..n_welded {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            queue.push_back(start);
            let mut comp = Vec::new();
            while let Some(u) = queue.pop_front() {
                comp.push(u);
                for &v in &adj[u] {
                    if !seen[v] {
                        seen[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            comps.push(comp);
        }
        if comps.len() > 1 {
            let threshold = ((0.05 * n_welded as f64).ceil() as usize).max(1);
            for comp in comps {
                if comp.len() < threshold {
                    let mut avg = vec![0.0f64; n_bones];
                    for &u in &comp {
                        for b in 0..n_bones {
                            avg[b] += dense_w[u][b];
                        }
                    }
                    let sum: f64 = avg.iter().sum();
                    if sum > 1e-12 {
                        for x in &mut avg {
                            *x /= sum;
                        }
                    } else {
                        avg[0] = 1.0;
                    }
                    for &u in &comp {
                        dense_w[u].copy_from_slice(&avg);
                        is_rigid[u] = true;
                    }
                }
            }
        }
    }

    if smooth_iters > 0 {
        let mut next = dense_w.clone();
        for _ in 0..smooth_iters {
            for w in 0..n_welded {
                if is_rigid[w] || adj[w].is_empty() {
                    next[w].copy_from_slice(&dense_w[w]);
                    continue;
                }
                let inv_deg = 1.0 / adj[w].len() as f64;
                for b in 0..n_bones {
                    let nb_sum: f64 = adj[w].iter().map(|&nb| dense_w[nb][b]).sum();
                    next[w][b] = 0.5 * dense_w[w][b] + 0.5 * nb_sum * inv_deg;
                }
                let sum: f64 = next[w].iter().sum();
                if sum > 1e-12 {
                    for x in &mut next[w] {
                        *x /= sum;
                    }
                }
            }
            std::mem::swap(&mut dense_w, &mut next);
        }
    }

    let w_top4: Vec<([u16; 4], [f32; 4])> = dense_w.iter().map(|d| dense_to_top4(d)).collect();
    let mut joints = Vec::with_capacity(n_out);
    let mut weights = Vec::with_capacity(n_out);
    for v in 0..n_out {
        let (j, w) = w_top4[v_to_w[v]];
        joints.push(j);
        weights.push(w);
    }

    Ok(RigBinding {
        bones: base_binding.bones,
        parents: base_binding.parents,
        joint_positions,
        joints,
        weights,
    })
}

// =========================================================================
// 10. mesh_to_sdf_grid & carve_sdf_grid_and_extract ("Remesh as Solid")
// =========================================================================

fn detect_open_boundary(verts: &[[f64; 3]], faces: &[[usize; 3]]) -> bool {
    let (_, _, diag) = bbox_and_diag(verts);
    let tol = (diag * 1e-5).max(1e-9);
    let (v_to_w, _, _) = weld_positions(verts, tol);
    let mut edge_counts: HashMap<(usize, usize), u32> = HashMap::with_capacity(faces.len() * 2);
    for &[a, b, c] in faces {
        if a >= v_to_w.len() || b >= v_to_w.len() || c >= v_to_w.len() {
            continue;
        }
        let wa = v_to_w[a];
        let wb = v_to_w[b];
        let wc = v_to_w[c];
        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
    }
    edge_counts.values().any(|&cnt| cnt == 1)
}

fn ray_z_crossings(
    rx: f64,
    ry: f64,
    cand_tris: &[usize],
    verts: &[[f64; 3]],
    faces: &[[usize; 3]],
) -> Vec<(f64, i32)> {
    let mut hits = Vec::new();
    for &ti in cand_tris {
        let [ia, ib, ic] = faces[ti];
        let a = verts[ia];
        let b = verts[ib];
        let c = verts[ic];
        let e0 = (b[0] - a[0]) * (ry - a[1]) - (b[1] - a[1]) * (rx - a[0]);
        let e1 = (c[0] - b[0]) * (ry - b[1]) - (c[1] - b[1]) * (rx - b[0]);
        let e2 = (a[0] - c[0]) * (ry - c[1]) - (a[1] - c[1]) * (rx - c[0]);
        let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area2.abs() <= 1e-18 {
            continue;
        }
        if area2 > 0.0 {
            if e0 < 0.0 || e1 < 0.0 || e2 < 0.0 {
                continue;
            }
        } else if e0 > 0.0 || e1 > 0.0 || e2 > 0.0 {
            continue;
        }
        let inv = 1.0 / area2;
        let u = e1 * inv;
        let v = e2 * inv;
        let w = 1.0 - u - v;
        let z_hit = u * a[2] + v * b[2] + w * c[2];
        // Entering along +Z when fnrm.z (= area2) < 0 -> +1; exiting when fnrm.z > 0 -> -1.
        let sign = if area2 < 0.0 { 1 } else { -1 };
        hits.push((z_hit, sign));
    }
    hits.sort_by(|x, y| x.0.total_cmp(&y.0));
    hits
}

/// Normalize a mesh into `[-1.0, 1.0]` and rasterize a positive-inside SDF grid (`> 0` inside,
/// `< 0` outside) with `bounds = 1.05`.
///
/// Closed meshes use `TriGrid3` narrow-band distance + Z-ray winding parity.
/// Meshes with open boundary edges use `half_thickness - dist` (`half_thickness = max(shell_thickness * 0.5, 0.008)`
/// clamped above `0.75 * step` at coarse grids) to produce a watertight solid shell.
///
/// Returns `(grid_f32_len_res3, bounds, to_aligned_mat16, info_json)`.
pub fn mesh_to_sdf_grid(
    positions: &[[f32; 3]],
    indices: &[u32],
    res: usize,
    shell_thickness: f32,
) -> Result<(Vec<f32>, f32, Vec<f64>, Value), String> {
    if res < 4 || res > 512 {
        return Err(format!("mesh_to_sdf_grid: res must be in 4..=512, got {}", res));
    }
    if !shell_thickness.is_finite() || shell_thickness < 0.0 {
        return Err("mesh_to_sdf_grid: shell_thickness must be finite and >= 0".into());
    }
    if positions.is_empty() || indices.len() < 3 {
        return Err("mesh_to_sdf_grid: empty mesh".into());
    }

    let faces_raw: Vec<[usize; 3]> = indices
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .filter(|t| {
            t[0] < positions.len()
                && t[1] < positions.len()
                && t[2] < positions.len()
                && t[0] != t[1]
                && t[1] != t[2]
                && t[0] != t[2]
        })
        .collect();
    if faces_raw.is_empty() {
        return Err("mesh_to_sdf_grid: mesh has no valid triangles".into());
    }

    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for &[a, b, c] in &faces_raw {
        for vi in [a, b, c] {
            let p = positions[vi];
            for k in 0..3 {
                let v = p[k] as f64;
                mn[k] = mn[k].min(v);
                mx[k] = mx[k].max(v);
            }
        }
    }
    let center = [
        0.5 * (mn[0] + mx[0]),
        0.5 * (mn[1] + mx[1]),
        0.5 * (mn[2] + mx[2]),
    ];
    let extent = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]);
    let half_ext = (0.5 * extent).max(1e-6);
    let inv_half = 1.0 / half_ext;

    let norm_verts: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| {
            [
                (p[0] as f64 - center[0]) * inv_half,
                (p[1] as f64 - center[1]) * inv_half,
                (p[2] as f64 - center[2]) * inv_half,
            ]
        })
        .collect();

    let to_aligned = vec![
        half_ext, 0.0, 0.0, center[0],
        0.0, half_ext, 0.0, center[1],
        0.0, 0.0, half_ext, center[2],
        0.0, 0.0, 0.0, 1.0,
    ];

    let is_open_sheet = detect_open_boundary(&norm_verts, &faces_raw);
    let bounds = 1.05f32;
    let bounds64 = bounds as f64;
    let step = (2.0 * bounds64) / ((res - 1) as f64);

    let half_thickness = if is_open_sheet {
        (shell_thickness as f64 * 0.5).max(0.008).max(0.75 * step)
    } else {
        0.0
    };
    let band = (half_thickness + 2.5 * step).max(3.0 * step);

    let (nmn, nmx, _) = bbox_and_diag(&norm_verts);
    let mut vol6 = 0.0f64;
    for &[ia, ib, ic] in &faces_raw {
        let a = norm_verts[ia];
        let b = norm_verts[ib];
        let c = norm_verts[ic];
        vol6 += a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    let vol_sign: i32 = if vol6 >= 0.0 { 1 } else { -1 };

    // Build 2D XY triangle acceleration grid for closed-mesh inside parity
    let xy_res = res.min(128);
    let xy_step = (2.0 * bounds64) / (xy_res as f64);
    let inv_xy = 1.0 / xy_step;
    let mut xy_buckets: Vec<Vec<usize>> = if !is_open_sheet {
        let mut b = vec![Vec::<usize>::new(); xy_res * xy_res];
        for (ti, &[ia, ib, ic]) in faces_raw.iter().enumerate() {
            let pa = norm_verts[ia];
            let pb = norm_verts[ib];
            let pc = norm_verts[ic];
            let xmn = pa[0].min(pb[0]).min(pc[0]);
            let xmx = pa[0].max(pb[0]).max(pc[0]);
            let ymn = pa[1].min(pb[1]).min(pc[1]);
            let ymx = pa[1].max(pb[1]).max(pc[1]);
            let ix0 = (((xmn + bounds64) * inv_xy).floor() as isize).clamp(0, xy_res as isize - 1) as usize;
            let ix1 = (((xmx + bounds64) * inv_xy).floor() as isize).clamp(0, xy_res as isize - 1) as usize;
            let iy0 = (((ymn + bounds64) * inv_xy).floor() as isize).clamp(0, xy_res as isize - 1) as usize;
            let iy1 = (((ymx + bounds64) * inv_xy).floor() as isize).clamp(0, xy_res as isize - 1) as usize;
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    b[ix * xy_res + iy].push(ti);
                }
            }
        }
        b
    } else {
        Vec::new()
    };
    let _ = &mut xy_buckets;

    let grid_helper = TriGrid3::build(norm_verts.clone(), faces_raw.clone(), band);

    let slabs: Vec<Vec<f32>> = par::par_map(res, par::threads(), |x| {
        let vx = x as f64 * step - bounds64;
        let mut slab = vec![-(band as f32); res * res];
        if vx < nmn[0] - band || vx > nmx[0] + band {
            return slab;
        }
        let ix = (((vx + bounds64) * inv_xy).floor() as isize).clamp(0, xy_res as isize - 1) as usize;
        for y in 0..res {
            let vy = y as f64 * step - bounds64;
            if vy < nmn[1] - band || vy > nmx[1] + band {
                continue;
            }
            let row_off = y * res;
            if is_open_sheet {
                for z in 0..res {
                    let vz = z as f64 * step - bounds64;
                    if vz < nmn[2] - band || vz > nmx[2] + band {
                        continue;
                    }
                    if let Some(d) = grid_helper.nearest_within([vx, vy, vz], band) {
                        slab[row_off + z] = (half_thickness - d) as f32;
                    } else {
                        slab[row_off + z] = (half_thickness - band) as f32;
                    }
                }
            } else {
                let iy = (((vy + bounds64) * inv_xy).floor() as isize).clamp(0, xy_res as isize - 1) as usize;
                let hits = ray_z_crossings(
                    vx + 1.37e-7,
                    vy + 2.91e-7,
                    &xy_buckets[ix * xy_res + iy],
                    &norm_verts,
                    &faces_raw,
                );
                let mut h_idx = 0usize;
                let mut winding = 0i32;
                for z in 0..res {
                    let vz = z as f64 * step - bounds64;
                    while h_idx < hits.len() && hits[h_idx].0 <= vz {
                        winding += hits[h_idx].1;
                        h_idx += 1;
                    }
                    let inside = winding * vol_sign > 0;
                    if vz < nmn[2] - band || vz > nmx[2] + band {
                        slab[row_off + z] = if inside { band as f32 } else { -(band as f32) };
                        continue;
                    }
                    let val = match grid_helper.nearest_within([vx, vy, vz], band) {
                        Some(d) => if inside { d } else { -d },
                        None => if inside { band } else { -band },
                    };
                    slab[row_off + z] = val as f32;
                }
            }
        }
        slab
    });

    let mut grid = Vec::with_capacity(res * res * res);
    for s in slabs {
        grid.extend_from_slice(&s);
    }

    let reported_thickness = if is_open_sheet {
        (half_thickness * 2.0) as f32
    } else {
        shell_thickness
    };
    let info = json!({
        "res": res,
        "is_open_sheet": is_open_sheet,
        "shell_thickness": reported_thickness,
    });
    Ok((grid, bounds, to_aligned, info))
}

/// Subtract `KnifeCutRaw` slabs on a copy of `grid_f32` (`hy3d.rs:679-783`), run
/// `isosurface::marching_cubes_soup`, clean via `mesh_ops::clean_highpoly_mesh`,
/// and return `(raw_hp_glb_bytes, carved_voxels)`.
pub fn carve_sdf_grid_and_extract(
    grid_f32: &[f32],
    res: usize,
    bounds: f32,
    cuts_raw: &[KnifeCutRaw],
) -> Result<(Vec<u8>, usize), String> {
    if res < 2 {
        return Err(format!("carve_sdf_grid_and_extract: res must be >= 2, got {}", res));
    }
    if !bounds.is_finite() || bounds <= 0.0 {
        return Err("carve_sdf_grid_and_extract: bounds must be positive and finite".into());
    }
    let expected = res
        .checked_mul(res)
        .and_then(|v| v.checked_mul(res))
        .ok_or("carve_sdf_grid_and_extract: grid size overflow")?;
    if grid_f32.len() != expected {
        return Err(format!(
            "carve_sdf_grid_and_extract: expected {} floats for res={}, got {}",
            expected,
            res,
            grid_f32.len()
        ));
    }

    let mut carved = grid_f32.to_vec();
    let carved_voxels = super::knife3d::carve_sdf_grid(&mut carved, res, bounds, cuts_raw);

    let verts = isosurface::marching_cubes_soup(&carved, res, bounds);
    if verts.is_empty() {
        return Err("carve_sdf_grid_and_extract: no surface extracted".into());
    }
    let mut indices: Vec<u32> = (0..verts.len() as u32).collect();
    let mut vol6 = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let a = verts[tri[0] as usize];
        let b = verts[tri[1] as usize];
        let c = verts[tri[2] as usize];
        vol6 += a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            + a[1] as f64 * (b[2] as f64 * c[0] as f64 - b[0] as f64 * c[2] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64);
    }
    if vol6 < 0.0 {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
    let raw_md = MeshData {
        positions: verts,
        normals: Vec::new(),
        uvs: Vec::new(),
        indices,
        texture_png: None,
        alpha_cutout: false,
    };
    let cleaned = clean_highpoly_mesh(&raw_md);
    if cleaned.positions.is_empty() || cleaned.indices.is_empty() {
        return Err("carve_sdf_grid_and_extract: empty mesh after cleanup".into());
    }
    let glb = write_glb_bytes(&cleaned)?;
    Ok((glb, carved_voxels))
}

// =========================================================================
// Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{write_glb_bytes, MeshData};
    use crate::glb_patch::{read_surface, remove_glb_triangles};
    use crate::rig3d::{assemble_rig_glb, MIXAMO_22_SPEC};

    fn dummy_png(rgba: [u8; 4]) -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba(rgba));
        let mut out = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    fn box_mesh(mn: [f32; 3], mx: [f32; 3], png: Option<Vec<u8>>) -> Vec<u8> {
        let [x0, y0, z0] = mn;
        let [x1, y1, z1] = mx;
        let positions = vec![
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], // 0..3 back (-Z)
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], // 4..7 front (+Z)
        ];
        // Outward-wound triangles
        let indices = vec![
            4, 5, 6, 4, 6, 7, // +Z
            1, 0, 3, 1, 3, 2, // -Z
            0, 4, 7, 0, 7, 3, // -X
            5, 1, 2, 5, 2, 6, // +X
            3, 7, 6, 3, 6, 2, // +Y
            0, 1, 5, 0, 5, 4, // -Y
        ];
        let mut md = MeshData {
            positions,
            normals: Vec::new(),
            uvs: vec![
                [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
                [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
            ],
            indices,
            texture_png: png,
            alpha_cutout: false,
        };
        crate::mesh_ops::compute_smooth_normals(&mut md);
        write_glb_bytes(&md).unwrap()
    }

    fn two_tri_quad_glb(png: Option<Vec<u8>>) -> Vec<u8> {
        let md = MeshData {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 2.0, 0.0], // extra unreferenced vertex via 2nd tri below
            ],
            normals: vec![[0.0, 0.0, 1.0]; 5],
            uvs: vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
                [0.5, 0.5],
            ],
            indices: vec![0, 1, 2, 0, 2, 3, 2, 4, 3],
            texture_png: png,
            alpha_cutout: false,
        };
        write_glb_bytes(&md).unwrap()
    }

    fn mixamo_test_binding(n_verts: usize, positions: &[[f32; 3]]) -> RigBinding {
        let bones: Vec<String> = MIXAMO_22_SPEC.iter().map(|(n, _)| (*n).to_string()).collect();
        let parents: Vec<i32> = MIXAMO_22_SPEC.iter().map(|(_, p)| *p).collect();
        let mut joint_positions = vec![[0.0f32; 3]; 22];
        for (i, j) in joint_positions.iter_mut().enumerate() {
            j[1] = 0.08 * i as f32;
        }
        // Assign hips (0) for y < 0.9, spine2 (3) for y >= 0.9
        let mut joints = Vec::with_capacity(n_verts);
        let mut weights = Vec::with_capacity(n_verts);
        for p in positions {
            if p[1] < 0.9 {
                joints.push([0, 1, 0, 0]);
                weights.push([0.8, 0.2, 0.0, 0.0]);
            } else {
                joints.push([3, 5, 0, 0]);
                weights.push([0.7, 0.3, 0.0, 0.0]);
            }
        }
        RigBinding {
            bones,
            parents,
            joint_positions,
            joints,
            weights,
        }
    }

    #[test]
    fn compact_glb_mesh_drops_orphan_verts_and_preserves_skin_and_wiggle() {
        let base = two_tri_quad_glb(Some(dummy_png([10, 20, 30, 255])));
        let surf = read_surface(&base).unwrap();
        let wig: Vec<[f32; 3]> = (0..surf.positions.len())
            .map(|i| [0.1 * i as f32, 0.2, 0.3])
            .collect();
        let with_wig = crate::glb_patch::apply_glb_edits(&base, None, None, Some(&wig)).unwrap();
        let binding = mixamo_test_binding(surf.positions.len(), &surf.positions);
        let (rigged, _) = assemble_rig_glb(
            &with_wig,
            &binding,
            "mixamo_22",
            false,
            None,
            None,
            &[],
            false,
        )
        .unwrap();

        // Remove vertices 2,3,4 -> drops triangle [2, 4, 3] (all 3 masked), keeping [0,1,2] & [0,2,3], leaving vertex 4 orphaned.
        let mask = [false, false, true, true, true];
        let (trimmed, n_drop) = remove_glb_triangles(&rigged, Some(&mask), None, 1e-4).unwrap();
        assert_eq!(n_drop, 1);

        let (compacted, report) = compact_glb_mesh(&trimmed).unwrap();
        assert_eq!(report["verts_before"], 5);
        assert_eq!(report["verts_after"], 4);
        assert_eq!(report["tris"], 2);

        let surf2 = read_surface(&compacted).unwrap();
        assert_eq!(surf2.positions.len(), 4);
        assert_eq!(surf2.faces.len(), 2);
        assert_eq!(surf2.wiggle.unwrap().len(), 4);

        let rb = rig3d::read_rig_glb(&compacted).unwrap();
        assert_eq!(rb.joints.len(), 4);
        assert_eq!(rb.weights.len(), 4);
        assert_eq!(rb.bones.len(), 22);
    }

    #[test]
    fn clear_base_body_clipping_pushes_penetrating_vertices_outward() {
        let base_glb = box_mesh([-0.2, 0.0, -0.2], [0.2, 1.0, 0.2], None);
        // Outfit front quad sits at z = 0.195 (0.005 inside base front face z = 0.200)
        // plus one vertex outside at x = 0.35, z = 0.195 (far outside base X bounds)
        let md = MeshData {
            positions: vec![
                [-0.1, 0.2, 0.195],
                [0.1, 0.2, 0.195],
                [0.1, 0.8, 0.195],
                [-0.1, 0.8, 0.195],
                [0.35, 0.5, 0.195],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 5],
            uvs: vec![[0.0, 0.0]; 5],
            indices: vec![0, 1, 2, 0, 2, 3, 1, 4, 2],
            texture_png: None,
            alpha_cutout: false,
        };
        let outfit_glb = write_glb_bytes(&md).unwrap();

        let (cleared, report) =
            clear_base_body_clipping(&outfit_glb, &base_glb, None, 0.004, 0).unwrap();
        let moved = report["moved"].as_u64().unwrap();
        let max_push = report["max_push_m"].as_f64().unwrap();
        assert_eq!(moved, 4);
        assert!((max_push - 0.009).abs() < 1e-4, "max_push={}", max_push);

        let surf = read_surface(&cleared).unwrap();
        for i in 0..4 {
            assert!(
                surf.positions[i][2] >= 0.2039,
                "vertex {} z={} did not reach 0.204",
                i,
                surf.positions[i][2]
            );
        }
        assert!((surf.positions[4][0] - 0.35).abs() < 1e-5);

        // Mask test: only vertex 0 masked
        let mask = [true, false, false, false, false];
        let (masked_out, mrep) =
            clear_base_body_clipping(&outfit_glb, &base_glb, Some(&mask), 0.004, 0).unwrap();
        assert_eq!(mrep["moved"], 1);
        let msurf = read_surface(&masked_out).unwrap();
        assert!(msurf.positions[0][2] >= 0.2039);
        assert!((msurf.positions[1][2] - 0.195).abs() < 1e-5);
    }

    #[test]
    fn set_glb_double_sided_toggles_material_flag_without_dropping_skin() {
        let box_g = box_mesh([-0.2, 0.0, -0.2], [0.2, 1.8, 0.2], Some(dummy_png([255, 0, 0, 255])));
        let surf = read_surface(&box_g).unwrap();
        let binding = mixamo_test_binding(surf.positions.len(), &surf.positions);
        let (rigged, _) =
            assemble_rig_glb(&box_g, &binding, "mixamo_22", false, None, None, &[], false).unwrap();

        let ds_on = set_glb_double_sided(&rigged, true).unwrap();
        let doc_on = GlbDoc::from_bytes(&ds_on).unwrap();
        assert_eq!(doc_on.gltf["materials"][0]["doubleSided"], true);
        assert_eq!(doc_on.gltf["skins"].as_array().unwrap().len(), 1);
        assert!(doc_on.base_color_png().is_some());

        let ds_off = set_glb_double_sided(&ds_on, false).unwrap();
        let doc_off = GlbDoc::from_bytes(&ds_off).unwrap();
        assert_eq!(doc_off.gltf["materials"][0]["doubleSided"], false);
    }

    #[test]
    fn transfer_skin_weights_preserves_ibm_bit_for_bit_and_rigid_parts() {
        let base_g = box_mesh([-0.2, 0.0, -0.2], [0.2, 1.8, 0.2], None);
        let bsurf = read_surface(&base_g).unwrap();
        let mut base_binding = mixamo_test_binding(bsurf.positions.len(), &bsurf.positions);
        // Slightly non-round joint positions to test bit-identical roundtrip
        base_binding.joint_positions[0] = [0.00123456, 0.8765432, -0.00234567];
        base_binding.joint_positions[3] = [-0.00098765, 1.2345678, 0.00111111];
        let (base_rigged, _) =
            assemble_rig_glb(&base_g, &base_binding, "mixamo_22", false, None, None, &[], false)
                .unwrap();

        // Garment: large torso shell (24 verts) + tiny loose buckle (3 verts < 5%)
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        // 3x8 grid on front face at z = 0.22 spanning y = 0.8..1.3
        for r in 0..4 {
            for c in 0..8 {
                positions.push([
                    -0.18 + 0.36 * (c as f32 / 7.0),
                    0.8 + 0.5 * (r as f32 / 3.0),
                    0.22,
                ]);
            }
        }
        for r in 0..3 {
            for c in 0..7 {
                let i0 = (r * 8 + c) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + 8;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
            }
        }
        // Small loose triangle (1 tri, 3 verts out of 35 => ~8% if 35, so make grid 70+ verts!)
        let grid_base = positions.len();
        assert_eq!(grid_base, 32);
        // Add 35 more dummy verts on the same shell so 3 / 67 < 5%
        for k in 0..35 {
            let x = -0.18 + 0.36 * (k as f32 / 34.0);
            positions.push([x, 1.35, 0.22]);
        }
        for k in 0..34 {
            let i0 = (3 * 8 + (k * 7 / 34)) as u32;
            let i1 = (grid_base + k) as u32;
            let i2 = (grid_base + k + 1) as u32;
            indices.extend_from_slice(&[i0, i1, i2]);
        }
        // Now tiny loose part (3 vertices out of 70 < 5%)
        let b0 = positions.len() as u32;
        positions.push([-0.02, 0.85, 0.23]);
        positions.push([0.02, 0.85, 0.23]);
        positions.push([0.0, 0.92, 0.23]);
        indices.extend_from_slice(&[b0, b0 + 1, b0 + 2]);

        let outfit_g = write_glb_bytes(&MeshData {
            positions,
            indices,
            ..Default::default()
        })
        .unwrap();

        let transferred = transfer_skin_weights(&outfit_g, &base_rigged, true, 2).unwrap();
        assert_eq!(transferred.bones, base_binding.bones);
        assert_eq!(transferred.parents, base_binding.parents);
        for (a, b) in transferred
            .joint_positions
            .iter()
            .zip(base_binding.joint_positions.iter())
        {
            assert_eq!(a[0].to_bits(), b[0].to_bits());
            assert_eq!(a[1].to_bits(), b[1].to_bits());
            assert_eq!(a[2].to_bits(), b[2].to_bits());
        }

        // Rigid loose part vertices must have identical weights & joints
        let idx0 = b0 as usize;
        assert_eq!(transferred.joints[idx0], transferred.joints[idx0 + 1]);
        assert_eq!(transferred.joints[idx0], transferred.joints[idx0 + 2]);
        assert_eq!(transferred.weights[idx0], transferred.weights[idx0 + 1]);
        assert_eq!(transferred.weights[idx0], transferred.weights[idx0 + 2]);

        let (outfit_rigged, _) = assemble_rig_glb(
            &outfit_g,
            &transferred,
            "mixamo_22",
            false,
            None,
            None,
            &[],
            false,
        )
        .unwrap();

        // Verify inverseBindMatrices match base_rigged bit-for-bit
        let doc_base = GlbDoc::from_bytes(&base_rigged).unwrap();
        let doc_out = GlbDoc::from_bytes(&outfit_rigged).unwrap();
        let ibm_a = read_accessor_f32(
            &doc_base.gltf,
            &doc_base.bin,
            doc_base.gltf["skins"][0]["inverseBindMatrices"].as_u64().unwrap() as usize,
        )
        .unwrap()
        .0;
        let ibm_b = read_accessor_f32(
            &doc_out.gltf,
            &doc_out.bin,
            doc_out.gltf["skins"][0]["inverseBindMatrices"].as_u64().unwrap() as usize,
        )
        .unwrap()
        .0;
        assert_eq!(ibm_a.len(), ibm_b.len());
        for (fa, fb) in ibm_a.iter().zip(ibm_b.iter()) {
            assert_eq!(fa.to_bits(), fb.to_bits());
        }
    }

    #[test]
    fn merge_character_glbs_preserves_materials_atlases_and_unified_skeleton() {
        let png_a = dummy_png([255, 0, 0, 255]);
        let png_b = dummy_png([0, 255, 0, 255]);
        let g_a = box_mesh([-0.2, 0.0, -0.2], [0.2, 1.8, 0.2], Some(png_a.clone()));
        let g_b = box_mesh([-0.25, 0.8, -0.25], [0.25, 1.4, 0.25], Some(png_b.clone()));

        let bind_a = mixamo_test_binding(8, &read_surface(&g_a).unwrap().positions);
        let bind_b = mixamo_test_binding(8, &read_surface(&g_b).unwrap().positions);
        let (rig_a, _) =
            assemble_rig_glb(&g_a, &bind_a, "mixamo_22", true, None, None, &[], false).unwrap();
        let (rig_b, _) =
            assemble_rig_glb(&g_b, &bind_b, "mixamo_22", false, None, None, &[], false).unwrap();

        let merged = merge_character_glbs(&[("coat", &rig_a), ("dress", &rig_b)]).unwrap();
        let mdoc = GlbDoc::from_bytes(&merged).unwrap();

        assert_eq!(mdoc.gltf["skins"].as_array().unwrap().len(), 1);
        let outfits: Vec<&Value> = mdoc.gltf["nodes"].as_array().unwrap().iter().filter(|n| n.get("mesh").is_some()).collect();
        assert_eq!(outfits.iter().map(|n| n["name"].as_str().unwrap()).collect::<Vec<_>>(), ["coat", "dress"]);
        assert!(outfits.iter().all(|n| n["skin"] == 0), "both outfits follow the one skeleton");
        assert_eq!(mdoc.gltf["materials"].as_array().unwrap().len(), 2);
        assert_eq!(mdoc.gltf["images"].as_array().unwrap().len(), 2);
        assert!(
            !mdoc.gltf["animations"].as_array().unwrap().is_empty(),
            "animations should be preserved from rigged input"
        );
        // Verify each outfit points to its distinct material (0 and 1)
        assert_eq!(mdoc.gltf["meshes"][0]["primitives"][0]["material"], 0);
        assert_eq!(mdoc.gltf["meshes"][1]["primitives"][0]["material"], 1);
        // Verify both PNGs are preserved intact
        let bv0 = &mdoc.gltf["bufferViews"][mdoc.gltf["images"][0]["bufferView"].as_u64().unwrap() as usize];
        let bv1 = &mdoc.gltf["bufferViews"][mdoc.gltf["images"][1]["bufferView"].as_u64().unwrap() as usize];
        let s0 = bv0["byteOffset"].as_u64().unwrap() as usize;
        let l0 = bv0["byteLength"].as_u64().unwrap() as usize;
        let s1 = bv1["byteOffset"].as_u64().unwrap() as usize;
        let l1 = bv1["byteLength"].as_u64().unwrap() as usize;
        assert_eq!(&mdoc.bin[s0..s0 + l0], png_a.as_slice());
        assert_eq!(&mdoc.bin[s1..s1 + l1], png_b.as_slice());
    }

    #[test]
    fn clear_base_body_clipping_smooths_transition_ring_and_welds_uv_seams() {
        let base_glb = box_mesh([-0.2, 0.0, -0.2], [0.2, 1.0, 0.2], None);
        // Split UV seam at x=0: vertices 1 and 2 have identical 3D coords [0.0, 0.5, 0.192]
        let md = MeshData {
            positions: vec![
                [-0.1, 0.5, 0.192], // 0: inside
                [0.0, 0.5, 0.192],  // 1: seam A
                [0.0, 0.5, 0.192],  // 2: seam B
                [0.1, 0.5, 0.220],  // 3: outside
                [0.0, 0.8, 0.205],  // 4: clear
            ],
            normals: vec![[0.0, 0.0, 1.0]; 5],
            uvs: vec![[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [1.0, 0.0], [0.5, 0.5]],
            indices: vec![0, 1, 4, 2, 3, 4],
            texture_png: None,
            alpha_cutout: false,
        };
        let outfit_glb = write_glb_bytes(&md).unwrap();
        let (cleared, report) =
            clear_base_body_clipping(&outfit_glb, &base_glb, None, 0.004, 2).unwrap();
        assert!(report["moved"].as_u64().unwrap() >= 3);
        let surf = read_surface(&cleared).unwrap();
        // Seam copies 1 and 2 must stay welded at identical 3D positions
        assert_eq!(surf.positions[1], surf.positions[2]);
        // Masked/penetrating vertices stay >= clearance_m outside z=0.200
        assert!(surf.positions[0][2] >= 0.2039);
        assert!(surf.positions[1][2] >= 0.2039);
    }

    #[test]
    fn merge_character_glbs_handles_static_and_rejects_incompatible_skeletons() {
        let g_a = box_mesh([-0.2, 0.0, -0.2], [0.2, 1.0, 0.2], Some(dummy_png([1, 2, 3, 255])));
        let g_b = box_mesh([-0.3, 0.5, -0.3], [0.3, 0.9, 0.3], Some(dummy_png([4, 5, 6, 255])));
        let merged_static = merge_character_glbs(&[("coat", &g_a), ("dress", &g_b)]).unwrap();
        let sdoc = GlbDoc::from_bytes(&merged_static).unwrap();
        assert_eq!(sdoc.gltf["meshes"].as_array().unwrap().len(), 2);
        assert_eq!(sdoc.gltf["materials"].as_array().unwrap().len(), 2);
        assert!(sdoc.gltf.get("skins").and_then(|v| v.as_array()).map_or(true, |a| a.is_empty()));

        let bind_a = mixamo_test_binding(8, &read_surface(&g_a).unwrap().positions);
        let (rig_a, _) =
            assemble_rig_glb(&g_a, &bind_a, "mixamo_22", false, None, None, &[], false).unwrap();
        let mut bind_other = RigBinding {
            bones: vec!["CustomRoot".into(), "CustomTip".into()],
            parents: vec![-1, 0],
            joint_positions: vec![[0.0; 3], [0.0, 1.0, 0.0]],
            joints: vec![[0, 1, 0, 0]; 8],
            weights: vec![[0.6, 0.4, 0.0, 0.0]; 8],
        };
        let (rig_other, _) =
            assemble_rig_glb(&g_b, &bind_other, "free", false, None, None, &[], false).unwrap();
        let err = merge_character_glbs(&[("coat", &rig_a), ("dress", &rig_other)]).unwrap_err();
        assert!(err.contains("incompatible skeletons"), "unexpected err: {}", err);
        let _ = &mut bind_other;
    }

    #[test]
    fn set_glb_double_sided_on_untextured_glb_creates_material() {
        let g = box_mesh([-0.1, 0.0, -0.1], [0.1, 0.2, 0.1], None);
        let ds = set_glb_double_sided(&g, true).unwrap();
        let doc = GlbDoc::from_bytes(&ds).unwrap();
        assert_eq!(doc.gltf["materials"][0]["doubleSided"], true);
        assert_eq!(doc.gltf["meshes"][0]["primitives"][0]["material"], 0);
    }

    #[test]
    fn compact_glb_mesh_handles_all_triangles_removed() {
        let g = two_tri_quad_glb(None);
        let mask = [true; 5];
        let (removed, dropped) = remove_glb_triangles(&g, Some(&mask), None, 1e-4).unwrap();
        assert_eq!(dropped, 3);
        let (compacted, rep) = compact_glb_mesh(&removed).unwrap();
        assert_eq!(rep["tris"], 0);
        assert_eq!(rep["verts_after"], 1);
        let doc = GlbDoc::from_bytes(&compacted).unwrap();
        assert_eq!(doc.gltf["meshes"][0]["primitives"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn mesh_to_sdf_grid_closed_cube_and_slab_carve_separates_into_two_pieces() {
        let cube_glb = box_mesh([-0.5, 0.2, -0.4], [0.5, 1.2, 0.4], None);
        let m = read_glb_bytes(&cube_glb).unwrap();
        let (grid, bounds, to_aligned, info) =
            mesh_to_sdf_grid(&m.positions, &m.indices, 48, 0.0).unwrap();
        assert_eq!(grid.len(), 48 * 48 * 48);
        assert!((bounds - 1.05).abs() < 1e-6);
        assert_eq!(to_aligned.len(), 16);
        assert_eq!(info["res"], 48);
        assert_eq!(info["is_open_sheet"], false);

        // Extract uncarved mesh and verify bounding box maps back to original cube via to_aligned
        let (raw_glb, carved0) = carve_sdf_grid_and_extract(&grid, 48, bounds, &[]).unwrap();
        assert_eq!(carved0, 0);
        let mut mat = [0.0f64; 16];
        mat.copy_from_slice(&to_aligned);
        let aligned_glb = crate::glb_patch::transform_glb_bytes(&raw_glb, &mat).unwrap();
        let surf = read_surface(&aligned_glb).unwrap();
        assert!(!surf.faces.is_empty());
        let min_y = surf.positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max_y = surf.positions.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!((min_y - 0.2).abs() < 0.08, "min_y={}", min_y);
        assert!((max_y - 1.2).abs() < 0.08, "max_y={}", max_y);

        // Carve horizontally across y = 0 in normalized SDF space (eye on +Z looking toward -Z)
        let cut = KnifeCutRaw::Plane(crate::knife3d::PlaneCutRaw {
            eye: [0.0, 0.0, 5.0],
            r0: [-2.0, 0.0, -5.0],
            r1: [2.0, 0.0, -5.0],
            dmin: 2.0,
            dmax: 8.0,
            gap: 0.18,
        });
        let (carved_glb, carved_voxels) =
            carve_sdf_grid_and_extract(&grid, 48, bounds, &[cut]).unwrap();
        assert!(carved_voxels > 0);
        let ctx = crate::parts3d::MeshContext::from_glb_bytes(&carved_glb, 0.02, 0.04).unwrap();
        assert_eq!(ctx.ncomp, 2, "expected 2 separated pieces after carve, got {}", ctx.ncomp);
    }

    #[test]
    fn mesh_to_sdf_grid_open_sheet_creates_closed_solid_volume() {
        // Single-sided open quad sheet (4 vertices, 2 triangles, 4 open boundary edges)
        let positions = vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        let (grid, bounds, _to_aligned, info) =
            mesh_to_sdf_grid(&positions, &indices, 48, 0.0).unwrap();
        assert_eq!(info["is_open_sheet"], true);
        assert!(grid.iter().any(|&v| v > 0.0), "open sheet must have positive interior voxels");
        assert!(grid.iter().any(|&v| v < 0.0), "open sheet must have negative exterior voxels");

        let (solid_glb, _) = carve_sdf_grid_and_extract(&grid, 48, bounds, &[]).unwrap();
        let m = read_glb_bytes(&solid_glb).unwrap();
        assert!(m.indices.len() / 3 >= 50, "expected solid shell triangles, got {}", m.indices.len() / 3);
        let verts64: Vec<[f64; 3]> = m
            .positions
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        let faces: Vec<[usize; 3]> = m
            .indices
            .chunks_exact(3)
            .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
            .collect();
        assert!(!detect_open_boundary(&verts64, &faces), "remeshed solid should be watertight");
    }
}
