//! Pure-Rust UV unwrapping (`xatlas-rs-v2`) with `"xatlas"`, `"axis"`, `"panels"` layout modes
//! and per-face texel-density weighting.

use std::collections::{HashMap, VecDeque};

use xatlas_rs_v2::{ChartOptions, IndexData, MeshData as XaMeshData, MeshDecl, PackOptions, Xatlas};

use super::glb_io::MeshData;
use super::mesh_ops::compute_smooth_normals;

const PAD_PX: u32 = 4;
const PACK_RES: u32 = 1024;
const PANEL_DEG: f32 = 4.0;
const CONE_DEG: f32 = 6.0;
const MIN_PANEL_FRAC_PANELS: f64 = 0.005;
const CHART_SCALE_MIN: f64 = 0.5;
const CHART_SCALE_MAX: f64 = 3.0;
const SPLIT_LOG2: f64 = 0.5;
const SPLIT_MIN_FRAC: f64 = 0.002;

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

/// Weld coincident 3D vertices (quantized to `1e-6`) so old UV seams are ignored when re-unwrapping.
/// Returns `(welded_positions, welded_faces, rep_orig_vert_index)`.
fn weld_positions(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<[f32; 3]>, Vec<[usize; 3]>, Vec<usize>) {
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(positions.len());
    let mut inv: Vec<usize> = Vec::with_capacity(positions.len());
    let mut welded_pos: Vec<[f32; 3]> = Vec::new();
    let mut rep: Vec<usize> = Vec::new();
    for (vi, &p) in positions.iter().enumerate() {
        let key = (
            (p[0] as f64 * 1e6).round() as i64,
            (p[1] as f64 * 1e6).round() as i64,
            (p[2] as f64 * 1e6).round() as i64,
        );
        let wid = *map.entry(key).or_insert_with(|| {
            let id = welded_pos.len();
            welded_pos.push(p);
            rep.push(vi);
            id
        });
        inv.push(wid);
    }
    let mut faces = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < inv.len() && b < inv.len() && c < inv.len() {
            faces.push([inv[a], inv[b], inv[c]]);
        }
    }
    (welded_pos, faces, rep)
}

/// Run raw `xatlas` charting + packing, returning `(xref, new_indices, uvs, chart_ids_per_vertex)`.
fn run_xatlas_raw(
    positions: &[[f32; 3]],
    indices: &[u32],
    padding: u32,
    resolution: u32,
) -> Result<(Vec<u32>, Vec<u32>, Vec<[f32; 2]>, Vec<i32>), String> {
    if positions.is_empty() || indices.len() < 3 {
        return Err("Empty mesh for UV unwrap".to_string());
    }
    let flat_pos: Vec<f32> = positions.iter().flat_map(|p| p.iter().copied()).collect();
    let decl = MeshDecl {
        vertex_position_data: XaMeshData::Contiguous(&flat_pos),
        index_data: Some(IndexData::U32(indices)),
        face_count: (indices.len() / 3) as u32,
        ..Default::default()
    };

    let mut atlas = Xatlas::new();
    atlas
        .add_mesh(&decl)
        .map_err(|e| format!("xatlas add_mesh failed: {:?}", e))?;

    let co = ChartOptions::default();
    let po = PackOptions {
        padding,
        resolution,
        ..Default::default()
    };
    atlas.generate(&co, &po);

    let aw = atlas.width().max(1) as f32;
    let ah = atlas.height().max(1) as f32;
    let meshes = atlas.meshes();
    let Some(m) = meshes.first() else {
        return Err("xatlas produced no output mesh".to_string());
    };

    let mut xref = Vec::with_capacity(m.vertex_array.len());
    let mut uvs = Vec::with_capacity(m.vertex_array.len());
    let mut chart_ids = Vec::with_capacity(m.vertex_array.len());
    for v in &m.vertex_array {
        xref.push(v.xref);
        uvs.push([v.uv[0] / aw, v.uv[1] / ah]);
        chart_ids.push(v.chart_index);
    }
    let out_indices = m.index_array.to_vec();
    Ok((xref, out_indices, uvs, chart_ids))
}

/// Connected UV charts per face via shared output vertices.
fn uv_chart_ids_by_connectivity(indices: &[u32], nv: usize) -> Vec<usize> {
    let nf = indices.len() / 3;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < nv && b < nv && c < nv {
            adj[a].push(b);
            adj[b].push(a);
            adj[b].push(c);
            adj[c].push(b);
        }
    }
    let mut vlab = vec![usize::MAX; nv];
    let mut q = VecDeque::new();
    let mut cid = 0usize;
    for v0 in 0..nv {
        if vlab[v0] != usize::MAX {
            continue;
        }
        vlab[v0] = cid;
        q.push_back(v0);
        while let Some(v) = q.pop_front() {
            for &nb in &adj[v] {
                if vlab[nb] == usize::MAX {
                    vlab[nb] = cid;
                    q.push_back(nb);
                }
            }
        }
        cid += 1;
    }
    let mut flab = Vec::with_capacity(nf);
    for tri in indices.chunks_exact(3) {
        let a = tri[0] as usize;
        flab.push(if a < nv { vlab[a] } else { 0 });
    }
    flab
}

/// Shared interior edges `(f0, f1, c0, c1)` and boundary edges `(f, corner)` on welded faces.
fn build_edge_pairs(
    faces: &[[usize; 3]],
) -> (Vec<(usize, usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut edge_map: HashMap<(usize, usize), Vec<(usize, usize)>> =
        HashMap::with_capacity(faces.len() * 2);
    for (fi, f) in faces.iter().enumerate() {
        for c in 0..3 {
            let u = f[c];
            let v = f[(c + 1) % 3];
            let key = if u < v { (u, v) } else { (v, u) };
            edge_map.entry(key).or_default().push((fi, c));
        }
    }
    let mut pairs = Vec::new();
    let mut bnd = Vec::new();
    // Visit edges in sorted key order (as `uvlayout._edge_pairs` does), not hash-map order.
    let mut edge_keys: Vec<(usize, usize)> = edge_map.keys().copied().collect();
    edge_keys.sort_unstable();
    for key in &edge_keys {
        let list = &edge_map[key];
        if list.len() == 2 {
            pairs.push((list[0].0, list[1].0, list[0].1, list[1].1));
        } else if list.len() == 1 {
            bnd.push(list[0]);
        }
    }
    (pairs, bnd)
}

/// Compute the dominant world-axis angle (rad, modulo 90°) for a UV chart, matching
/// `uvlayout._chart_axis_angle`.
fn chart_axis_angle_corners(
    face_pos: &[[[f32; 3]; 3]],
    face_uv: &[[[f32; 2]; 3]],
) -> Option<f32> {
    let world_axes = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut sn = 0.0f64;
    let mut cs = 0.0f64;

    for (p, uv) in face_pos.iter().zip(face_uv.iter()) {
        let e1 = sub3(p[1], p[0]);
        let e2 = sub3(p[2], p[0]);
        let cr = cross3(e1, e2);
        let a2 = len3(cr);
        if a2 <= 1e-12 {
            continue;
        }
        let area = 0.5 * a2;
        let fnrm = [cr[0] / a2, cr[1] / a2, cr[2] / a2];

        let g00 = dot3(e1, e1);
        let g01 = dot3(e1, e2);
        let g11 = dot3(e2, e2);
        let det = g00 * g11 - g01 * g01;
        if det.abs() <= 1e-18 {
            continue;
        }
        let inv_det = 1.0 / det;
        let gi00 = g11 * inv_det;
        let gi01 = -g01 * inv_det;
        let gi11 = g00 * inv_det;

        let du1 = [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]];
        let du2 = [uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]];

        let mut j = [[0.0f32; 3]; 2];
        for r in 0..2 {
            let ug0 = du1[r] * gi00 + du2[r] * gi01;
            let ug1 = du1[r] * gi01 + du2[r] * gi11;
            for c in 0..3 {
                j[r][c] = ug0 * e1[c] + ug1 * e2[c];
            }
        }

        for ax in &world_axes {
            let d = dot3(fnrm, *ax);
            let ap = [ax[0] - d * fnrm[0], ax[1] - d * fnrm[1], ax[2] - d * fnrm[2]];
            let ap_n2 = dot3(ap, ap);
            let w = (area * ap_n2 * ap_n2) as f64;
            if w <= 1e-18 {
                continue;
            }
            let du = (j[0][0] * ap[0] + j[0][1] * ap[1] + j[0][2] * ap[2]) as f64;
            let dv = (j[1][0] * ap[0] + j[1][1] * ap[1] + j[1][2] * ap[2]) as f64;
            let ang = dv.atan2(du);
            sn += w * (4.0 * ang).sin();
            cs += w * (4.0 * ang).cos();
        }
    }

    if sn.abs() + cs.abs() <= 1e-18 {
        None
    } else {
        Some((sn.atan2(cs) / 4.0) as f32)
    }
}

/// Sanitize per-face texel weights (returns `None` when absent or all neutral ~1.0).
fn sanitize_face_weights(face_weights: Option<&[f32]>, nf: usize) -> Option<Vec<f64>> {
    let raw = face_weights?;
    if raw.len() != nf {
        return None;
    }
    let w: Vec<f64> = raw
        .iter()
        .map(|&v| {
            let x = v as f64;
            if x.is_finite() && x > 0.0 {
                x
            } else {
                1.0
            }
        })
        .collect();
    if w.iter().all(|&x| (x - 1.0).abs() < 1e-6) {
        None
    } else {
        Some(w)
    }
}

/// Linear UV scale of a chart with face weights `w` and 3D face areas `area`.
fn chart_scale(face_ids: &[usize], fw: &[f64], areas: &[f64]) -> f64 {
    let mut sum_a = 0.0f64;
    let mut sum_wa = 0.0f64;
    for &fi in face_ids {
        let a = areas[fi];
        sum_a += a;
        sum_wa += fw[fi] * a;
    }
    let mw = if sum_a > 0.0 {
        sum_wa / sum_a
    } else if !face_ids.is_empty() {
        face_ids.iter().map(|&fi| fw[fi]).sum::<f64>() / (face_ids.len() as f64)
    } else {
        1.0
    };
    mw.max(1e-12).sqrt().clamp(CHART_SCALE_MIN, CHART_SCALE_MAX)
}

/// Weight classes (-1, 0, +1) so no chart straddles a strongly weighted boundary.
fn compute_weight_classes(
    fw: &[f64],
    areas: &[f64],
    pairs: &[(usize, usize, usize, usize)],
) -> Option<Vec<i8>> {
    let nf = fw.len();
    let mut cls = vec![0i8; nf];
    let mut any_non_zero = false;
    for i in 0..nf {
        let lg = fw[i].log2();
        if lg > SPLIT_LOG2 {
            cls[i] = 1;
            any_non_zero = true;
        } else if lg < -SPLIT_LOG2 {
            cls[i] = -1;
            any_non_zero = true;
        }
    }
    if !any_non_zero {
        return None;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for &(a, b, _, _) in pairs {
        if cls[a] == cls[b] {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let mut comp = vec![usize::MAX; nf];
    let mut comp_area: Vec<f64> = Vec::new();
    let mut q = VecDeque::new();
    for f0 in 0..nf {
        if comp[f0] != usize::MAX {
            continue;
        }
        let cid = comp_area.len();
        let mut ca = 0.0;
        comp[f0] = cid;
        q.push_back(f0);
        while let Some(f) = q.pop_front() {
            ca += areas[f];
            for &nb in &adj[f] {
                if comp[nb] == usize::MAX {
                    comp[nb] = cid;
                    q.push_back(nb);
                }
            }
        }
        comp_area.push(ca);
    }
    let total_area: f64 = areas.iter().sum();
    let min_area = SPLIT_MIN_FRAC * total_area;
    let mut still_any = false;
    for i in 0..nf {
        if cls[i] != 0 && comp_area[comp[i]] < min_area {
            cls[i] = 0;
        }
        if cls[i] != 0 {
            still_any = true;
        }
    }
    if still_any { Some(cls) } else { None }
}

/// Region-grow flat panels across creases under `panel_deg` while normal stays within `cone_deg` of seed.
fn detect_flat_panels(
    fnrms: &[[f32; 3]],
    areas: &[f64],
    pairs: &[(usize, usize, usize, usize)],
    pair_angs: &[f32],
    panel_deg: f32,
    cone_deg: f32,
) -> Vec<usize> {
    let nf = fnrms.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for (&(a, b, _, _), &ang) in pairs.iter().zip(pair_angs.iter()) {
        if ang < panel_deg {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));
    let mut lab = vec![usize::MAX; nf];
    let cos_cone = cone_deg.to_radians().cos();
    let mut nxt = 0usize;
    let mut stack = Vec::new();
    for s in order {
        if lab[s] != usize::MAX {
            continue;
        }
        lab[s] = nxt;
        let n0 = fnrms[s];
        stack.push(s);
        while let Some(f) = stack.pop() {
            for &g in &adj[f] {
                if lab[g] == usize::MAX && dot3(fnrms[g], n0) >= cos_cone {
                    lab[g] = nxt;
                    stack.push(g);
                }
            }
        }
        nxt += 1;
    }
    lab
}

/// A set of triangles that gets one flat UV chart of its own: every welded triangle whose centroid
/// lies inside one of the `stamps` spheres (`[x, y, z, radius]`) and whose normal is within
/// `max_angle_deg` of `axis`. An earlier chart keeps a triangle a later one also selects.
#[derive(Clone, Debug)]
pub struct ReservedChart {
    pub stamps: Vec<[f32; 4]>,
    pub axis: [f32; 3],
    pub max_angle_deg: f32,
}

/// Where a reserved chart ended up: its UV bounds `[u_min, v_min, u_max, v_max]` over its output
/// vertices (`None` when it selected no triangle) and how many triangles it holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChartRect {
    pub rect: Option<[f32; 4]>,
    pub faces: usize,
}

const NO_CHART: usize = usize::MAX;

/// Per welded face, the reserved chart that takes it (`NO_CHART` for none), and the face count per chart.
fn select_reserved_faces(
    vw: &[[f32; 3]],
    faces: &[[usize; 3]],
    fnrms: &[[f32; 3]],
    charts: &[ReservedChart],
) -> Result<(Vec<usize>, Vec<usize>), String> {
    let mut owner = vec![NO_CHART; faces.len()];
    let mut counts = vec![0usize; charts.len()];
    for (ci, ch) in charts.iter().enumerate() {
        let al = len3(ch.axis);
        if !al.is_finite() || al < 1e-9 {
            return Err(format!("reserved chart {}: axis must be a non-zero direction", ci));
        }
        if !ch.max_angle_deg.is_finite() {
            return Err(format!("reserved chart {}: max angle must be a number of degrees", ci));
        }
        let axis = [ch.axis[0] / al, ch.axis[1] / al, ch.axis[2] / al];
        let cos_max = ch.max_angle_deg.clamp(0.0, 180.0).to_radians().cos();
        for (fi, f) in faces.iter().enumerate() {
            if owner[fi] != NO_CHART || dot3(fnrms[fi], axis) < cos_max - 1e-6 {
                continue;
            }
            let c = [
                (vw[f[0]][0] + vw[f[1]][0] + vw[f[2]][0]) / 3.0,
                (vw[f[0]][1] + vw[f[1]][1] + vw[f[2]][1]) / 3.0,
                (vw[f[0]][2] + vw[f[1]][2] + vw[f[2]][2]) / 3.0,
            ];
            let inside = ch.stamps.iter().any(|s| {
                let d = sub3(c, [s[0], s[1], s[2]]);
                s[3] > 0.0 && dot3(d, d) <= s[3] * s[3]
            });
            if inside {
                owner[fi] = ci;
                counts[ci] += 1;
            }
        }
    }
    Ok((owner, counts))
}

/// Image-upright planar basis for a chart facing `n`: `u` grows along `t` (the viewer's right when
/// looking at the chart along `-n`) and `v` along `-b` (glTF UVs grow downwards; `b` is about world
/// +Y, or -Z when `n` is near ±Y).
fn chart_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let nl = len3(n).max(1e-12);
    let n = [n[0] / nl, n[1] / nl, n[2] / nl];
    let up = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, -1.0] };
    let t_raw = cross3(up, n);
    let tl = len3(t_raw).max(1e-12);
    let t = [t_raw[0] / tl, t_raw[1] / tl, t_raw[2] / tl];
    let b = cross3(n, t);
    (t, b)
}

#[inline]
fn tri_area_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f64 {
    0.5 * (((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) as f64).abs()
}

/// Pack charts given by their input UVs (`use_input_mesh_uvs`): `(xref, uvs in [0, 1], indices)`,
/// or `None` when xatlas gives nothing back.
fn repack_charts(
    pos: &[[f32; 3]],
    uv: &[[f32; 2]],
    idx: &[u32],
    mat: &[u32],
    rotate: bool,
) -> Option<(Vec<u32>, Vec<[f32; 2]>, Vec<u32>)> {
    let flat_pos: Vec<f32> = pos.iter().flat_map(|p| p.iter().copied()).collect();
    let flat_uv: Vec<f32> = uv.iter().flat_map(|u| u.iter().copied()).collect();
    let uv_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(flat_uv.as_ptr() as *const u8, flat_uv.len() * 4)
    };
    let decl = MeshDecl {
        vertex_position_data: XaMeshData::Contiguous(&flat_pos),
        vertex_uv_data: Some(XaMeshData::WithStride {
            data: uv_bytes,
            stride: 8,
        }),
        face_material_data: Some(mat),
        index_data: Some(IndexData::U32(idx)),
        face_count: (idx.len() / 3) as u32,
        ..Default::default()
    };
    let mut repack = Xatlas::new();
    repack.add_mesh(&decl).ok()?;
    let co = ChartOptions {
        use_input_mesh_uvs: true,
        ..Default::default()
    };
    let po = PackOptions {
        padding: PAD_PX,
        resolution: PACK_RES,
        rotate_charts_to_axis: false,
        rotate_charts: rotate,
        brute_force: true,
        ..Default::default()
    };
    repack.generate(&co, &po);
    let aw = repack.width().max(1) as f32;
    let ah = repack.height().max(1) as f32;
    let meshes = repack.meshes();
    let rm = meshes.first()?;
    if rm.vertex_array.is_empty() || rm.index_array.is_empty() {
        return None;
    }
    let xref: Vec<u32> = rm.vertex_array.iter().map(|v| v.xref).collect();
    let uvs: Vec<[f32; 2]> = rm.vertex_array.iter().map(|v| [v.uv[0] / aw, v.uv[1] / ah]).collect();
    Some((xref, uvs, rm.index_array.to_vec()))
}

/// Unwrap `mesh` using `xatlas` with optional per-face texel-density weights (`face_weights`) and
/// reserved charts (`charts`: each becomes exactly one flat chart, projected along its axis, at the
/// same texel density as the rest and kept out of every other chart's UV bounds).
/// `mode`: `"xatlas"`, `"axis"`, or `"panels"`; weights or a
/// reserved chart with triangles use the `"axis"` path when `mode` is `"xatlas"`.
/// Returns the new mesh and one [`ChartRect`] per entry of `charts`.
pub fn unwrap_mesh_uvs_weighted(
    mesh: &MeshData,
    mode: &str,
    face_weights: Option<&[f32]>,
    charts: &[ReservedChart],
) -> Result<(MeshData, Vec<ChartRect>), String> {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err("Empty mesh for UV unwrap".to_string());
    }
    let (vw, fw_faces, rep) = weld_positions(&mesh.positions, &mesh.indices);
    let nf = fw_faces.len();
    let fw = sanitize_face_weights(face_weights, nf);

    // Face normals & areas on welded surface
    let mut fnrms = Vec::with_capacity(nf);
    let mut areas = Vec::with_capacity(nf);
    for f in &fw_faces {
        let cr = cross3(sub3(vw[f[1]], vw[f[0]]), sub3(vw[f[2]], vw[f[0]]));
        let a2 = len3(cr);
        areas.push(0.5 * a2 as f64);
        if a2 > 1e-12 {
            fnrms.push([cr[0] / a2, cr[1] / a2, cr[2] / a2]);
        } else {
            fnrms.push([0.0, 1.0, 0.0]);
        }
    }

    let (reserved, counts) = select_reserved_faces(&vw, &fw_faces, &fnrms, charts)?;
    let any_reserved = counts.iter().any(|&c| c > 0);
    let mut rects: Vec<ChartRect> = counts.iter().map(|&n| ChartRect { rect: None, faces: n }).collect();

    let eff_mode = if (fw.is_some() || any_reserved)
        && !mode.eq_ignore_ascii_case("axis")
        && !mode.eq_ignore_ascii_case("panels")
    {
        "axis"
    } else {
        mode
    };

    if !eff_mode.eq_ignore_ascii_case("axis") && !eff_mode.eq_ignore_ascii_case("panels") {
        let flat_idx: Vec<u32> = fw_faces
            .iter()
            .flat_map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
            .collect();
        let (xref, out_indices, uvs, _) = run_xatlas_raw(&vw, &flat_idx, PAD_PX, PACK_RES)?;
        let out_pos: Vec<[f32; 3]> = xref
            .iter()
            .map(|&orig| mesh.positions[rep[orig as usize]])
            .collect();
        let mut out = MeshData {
            positions: out_pos,
            normals: Vec::new(),
            uvs,
            indices: out_indices,
            texture_png: mesh.texture_png.clone(),
            alpha_cutout: mesh.alpha_cutout,
        };
        compute_smooth_normals(&mut out);
        return Ok((out, rects));
    }

    let total_area: f64 = areas.iter().sum();
    let (pairs, bnd) = build_edge_pairs(&fw_faces);
    let mut pair_angs: Vec<f32> = pairs
        .iter()
        .map(|&(a, b, _, _)| dot3(fnrms[a], fnrms[b]).clamp(-1.0, 1.0).acos().to_degrees())
        .collect();

    let wclass = fw
        .as_deref()
        .and_then(|w| compute_weight_classes(w, &areas, &pairs));
    for (idx, &(a, b, _, _)) in pairs.iter().enumerate() {
        let split_w = wclass.as_ref().map(|wc| wc[a] != wc[b]).unwrap_or(false);
        if split_w || reserved[a] != reserved[b] {
            pair_angs[idx] = 180.0;
        }
    }

    let use_panels = eff_mode.eq_ignore_ascii_case("panels");
    let mut in_panel = vec![false; nf];
    let mut chart_faces: Vec<Vec<usize>> = Vec::new();
    let mut chart_uvs: Vec<Vec<[[f32; 2]; 3]>> = Vec::new();

    if use_panels && total_area > 0.0 {
        let plab = detect_flat_panels(&fnrms, &areas, &pairs, &pair_angs, PANEL_DEG, CONE_DEG);
        let n_panels = plab.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        let mut p_area = vec![0.0f64; n_panels];
        let mut p_faces: Vec<Vec<usize>> = vec![Vec::new(); n_panels];
        for (fi, &p) in plab.iter().enumerate() {
            if reserved[fi] != NO_CHART {
                continue;
            }
            p_area[p] += areas[fi];
            p_faces[p].push(fi);
        }
        let min_pa = MIN_PANEL_FRAC_PANELS * total_area;
        for p in 0..n_panels {
            if p_area[p] < min_pa || p_faces[p].is_empty() {
                continue;
            }
            let fs = &p_faces[p];
            let mut n_acc = [0.0f64; 3];
            for &fi in fs {
                in_panel[fi] = true;
                for k in 0..3 {
                    n_acc[k] += fnrms[fi][k] as f64 * areas[fi];
                }
            }
            let nl = (n_acc[0] * n_acc[0] + n_acc[1] * n_acc[1] + n_acc[2] * n_acc[2])
                .sqrt()
                .max(1e-20);
            let n = [(n_acc[0] / nl) as f32, (n_acc[1] / nl) as f32, (n_acc[2] / nl) as f32];
            let up = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            let t_raw = cross3(n, up);
            let tl = len3(t_raw).max(1e-12);
            let t = [t_raw[0] / tl, t_raw[1] / tl, t_raw[2] / tl];
            let b = cross3(n, t);
            let mut cu = Vec::with_capacity(fs.len());
            for &fi in fs {
                let f = fw_faces[fi];
                let p0 = vw[f[0]];
                let p1 = vw[f[1]];
                let p2 = vw[f[2]];
                cu.push([
                    [dot3(p0, t), dot3(p0, b)],
                    [dot3(p1, t), dot3(p1, b)],
                    [dot3(p2, t), dot3(p2, b)],
                ]);
            }
            chart_faces.push(fs.clone());
            chart_uvs.push(cu);
        }
    }

    // Group remaining (non-panel) faces by weight class (1 group if unweighted)
    let mut groups: Vec<Vec<usize>> = Vec::new();
    if let Some(ref wc) = wclass {
        for cls_val in [-1i8, 0, 1] {
            let g: Vec<usize> = (0..nf)
                .filter(|&fi| !in_panel[fi] && reserved[fi] == NO_CHART && wc[fi] == cls_val)
                .collect();
            if !g.is_empty() {
                groups.push(g);
            }
        }
    } else {
        let g: Vec<usize> = (0..nf).filter(|&fi| !in_panel[fi] && reserved[fi] == NO_CHART).collect();
        if !g.is_empty() {
            groups.push(g);
        }
    }

    for rest in groups {
        let mut sub_map: HashMap<usize, u32> = HashMap::new();
        let mut sub_pos: Vec<[f32; 3]> = Vec::new();
        let mut sub_idx: Vec<u32> = Vec::with_capacity(rest.len() * 3);
        for &fi in &rest {
            for k in 0..3 {
                let wv = fw_faces[fi][k];
                let local = *sub_map.entry(wv).or_insert_with(|| {
                    let id = sub_pos.len() as u32;
                    sub_pos.push(vw[wv]);
                    id
                });
                sub_idx.push(local);
            }
        }
        let (_xref, out_idx, uvs, _cids) = run_xatlas_raw(&sub_pos, &sub_idx, PAD_PX, PACK_RES)?;
        let ch_ids = uv_chart_ids_by_connectivity(&out_idx, uvs.len());
        let mut by_ch: HashMap<usize, (Vec<usize>, Vec<[[f32; 2]; 3]>)> = HashMap::new();
        for (local_fi, &orig_fi) in rest.iter().enumerate() {
            if local_fi * 3 + 2 >= out_idx.len() {
                break;
            }
            let cid = ch_ids[local_fi];
            let i0 = out_idx[local_fi * 3] as usize;
            let i1 = out_idx[local_fi * 3 + 1] as usize;
            let i2 = out_idx[local_fi * 3 + 2] as usize;
            let entry = by_ch.entry(cid).or_default();
            entry.0.push(orig_fi);
            entry.1.push([uvs[i0], uvs[i1], uvs[i2]]);
        }
        let mut keys: Vec<usize> = by_ch.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            let (fs, cu) = by_ch.remove(&k).unwrap();
            chart_faces.push(fs);
            chart_uvs.push(cu);
        }
    }

    // Reserved charts: one planar projection along each chart's axis, never rotated
    let n_free = chart_faces.len();
    let mut reserved_cids: Vec<(usize, usize)> = Vec::new(); // (chart id, reserved chart index)
    for (ci, ch) in charts.iter().enumerate() {
        let fs: Vec<usize> = (0..nf).filter(|&fi| reserved[fi] == ci).collect();
        if fs.is_empty() {
            continue;
        }
        let (t, b) = chart_basis(ch.axis);
        let cu: Vec<[[f32; 2]; 3]> = fs
            .iter()
            .map(|&fi| {
                let f = fw_faces[fi];
                let p = [vw[f[0]], vw[f[1]], vw[f[2]]];
                [
                    [dot3(p[0], t), -dot3(p[0], b)],
                    [dot3(p[1], t), -dot3(p[1], b)],
                    [dot3(p[2], t), -dot3(p[2], b)],
                ]
            })
            .collect();
        reserved_cids.push((chart_faces.len(), ci));
        chart_faces.push(fs);
        chart_uvs.push(cu);
    }

    // Rotate each chart onto world axes (with border/crease dominant-edge fallback) & equalize density
    let mut fset = vec![false; nf];
    let mut floc = vec![usize::MAX; nf];
    for (cid, (fs, cu)) in chart_faces.iter().zip(chart_uvs.iter_mut()).enumerate() {
        let mut area_3d = 0.0f64;
        let mut area_uv = 0.0f64;
        let mut fpos = Vec::with_capacity(fs.len());
        for (&fi, u) in fs.iter().zip(cu.iter()) {
            area_3d += areas[fi];
            let du1 = u[1][0] - u[0][0];
            let dv1 = u[1][1] - u[0][1];
            let du2 = u[2][0] - u[0][0];
            let dv2 = u[2][1] - u[0][1];
            area_uv += 0.5 * ((du1 * dv2 - dv1 * du2).abs() as f64);
            let f = fw_faces[fi];
            fpos.push([vw[f[0]], vw[f[1]], vw[f[2]]]);
        }

        let phi = match if cid >= n_free { Some(0.0) } else { chart_axis_angle_corners(&fpos, cu) } {
            Some(a) => a,
            None => {
                // Edge-direction fallback (chart borders or creases > 20 deg)
                for (li, &fi) in fs.iter().enumerate() {
                    fset[fi] = true;
                    floc[fi] = li;
                }
                let mut sn = 0.0f64;
                let mut cs = 0.0f64;
                for (&(fa, fb, ca, cb), &ang) in pairs.iter().zip(pair_angs.iter()) {
                    for &(f, o, c) in &[(fa, fb, ca), (fb, fa, cb)] {
                        if fset[f] && (!fset[o] || ang > 20.0) {
                            let li = floc[f];
                            let u0 = cu[li][c];
                            let u1 = cu[li][(c + 1) % 3];
                            let du = (u1[0] - u0[0]) as f64;
                            let dv = (u1[1] - u0[1]) as f64;
                            let p0 = vw[fw_faces[f][c]];
                            let p1 = vw[fw_faces[f][(c + 1) % 3]];
                            let l = len3(sub3(p1, p0)) as f64;
                            let w = l * l;
                            let a = dv.atan2(du);
                            sn += w * (4.0 * a).sin();
                            cs += w * (4.0 * a).cos();
                        }
                    }
                }
                for &(f, c) in &bnd {
                    if fset[f] {
                        let li = floc[f];
                        let u0 = cu[li][c];
                        let u1 = cu[li][(c + 1) % 3];
                        let du = (u1[0] - u0[0]) as f64;
                        let dv = (u1[1] - u0[1]) as f64;
                        let p0 = vw[fw_faces[f][c]];
                        let p1 = vw[fw_faces[f][(c + 1) % 3]];
                        let l = len3(sub3(p1, p0)) as f64;
                        let w = l * l;
                        let a = dv.atan2(du);
                        sn += w * (4.0 * a).sin();
                        cs += w * (4.0 * a).cos();
                    }
                }
                for &fi in fs {
                    fset[fi] = false;
                    floc[fi] = usize::MAX;
                }
                if sn.abs() + cs.abs() > 1e-18 {
                    (sn.atan2(cs) / 4.0) as f32
                } else {
                    0.0
                }
            }
        };

        let (sin_a, cos_a) = (-phi).sin_cos();
        let scale = if area_uv > 1e-12 && area_3d > 1e-12 {
            (area_3d / area_uv).sqrt() as f32
        } else {
            1.0
        };
        for tri_uv in cu.iter_mut() {
            for uv in tri_uv.iter_mut() {
                let u = uv[0];
                let v = uv[1];
                uv[0] = (u * cos_a - v * sin_a) * scale;
                uv[1] = (u * sin_a + v * cos_a) * scale;
            }
        }
    }

    // Assemble per-chart unique vertices & scale pack_pos around each chart centroid for texel density
    let mut vmap: Vec<usize> = Vec::new();
    let mut uv0: Vec<[f32; 2]> = Vec::new();
    let mut pack_pos: Vec<[f32; 3]> = Vec::new();
    let mut out_indices = vec![0u32; nf * 3];
    let mut face_mat = vec![0u32; nf];
    let mut chart_vstart: Vec<usize> = Vec::with_capacity(chart_faces.len() + 1);

    for (cid, (fs, cu)) in chart_faces.iter().zip(chart_uvs.iter()).enumerate() {
        let start_v = vmap.len();
        chart_vstart.push(start_v);
        let mut local_map: HashMap<usize, u32> = HashMap::new();
        for (&fi, tri_uv) in fs.iter().zip(cu.iter()) {
            face_mat[fi] = cid as u32;
            for k in 0..3 {
                let wv = fw_faces[fi][k];
                let idx = *local_map.entry(wv).or_insert_with(|| {
                    let id = vmap.len() as u32;
                    vmap.push(rep[wv]);
                    uv0.push(tri_uv[k]);
                    pack_pos.push(vw[wv]);
                    id
                });
                out_indices[fi * 3 + k] = idx;
            }
        }
        if let Some(ref fw_slice) = fw {
            let k_scale = chart_scale(fs, fw_slice, &areas) as f32;
            let count = vmap.len() - start_v;
            if count > 0 && (k_scale - 1.0).abs() > 1e-5 {
                let mut cen = [0.0f64; 3];
                for v in start_v..vmap.len() {
                    cen[0] += pack_pos[v][0] as f64;
                    cen[1] += pack_pos[v][1] as f64;
                    cen[2] += pack_pos[v][2] as f64;
                }
                let inv_c = 1.0 / count as f64;
                let c = [(cen[0] * inv_c) as f32, (cen[1] * inv_c) as f32, (cen[2] * inv_c) as f32];
                for v in start_v..vmap.len() {
                    pack_pos[v] = [
                        c[0] + (pack_pos[v][0] - c[0]) * k_scale,
                        c[1] + (pack_pos[v][1] - c[1]) * k_scale,
                        c[2] + (pack_pos[v][2] - c[2]) * k_scale,
                    ];
                }
            }
        }
    }

    // Normalize uv0 into [0, 1] before passing to xatlas packer
    let mut min_u = f32::INFINITY;
    let mut min_v = f32::INFINITY;
    for u in &uv0 {
        min_u = min_u.min(u[0]);
        min_v = min_v.min(u[1]);
    }
    let mut max_uv = 1e-12f32;
    for u in &mut uv0 {
        u[0] -= min_u;
        u[1] -= min_v;
        max_uv = max_uv.max(u[0]).max(u[1]);
    }
    for u in &mut uv0 {
        u[0] /= max_uv;
        u[1] /= max_uv;
    }

    chart_vstart.push(vmap.len());

    if !any_reserved {
        if let Some((xref, final_uvs, final_idx)) = repack_charts(&pack_pos, &uv0, &out_indices, &face_mat, true) {
            let final_pos = xref.iter().map(|&x| mesh.positions[vmap[x as usize]]).collect();
            let mut out = MeshData {
                positions: final_pos,
                normals: Vec::new(),
                uvs: final_uvs,
                indices: final_idx,
                texture_png: mesh.texture_png.clone(),
                alpha_cutout: mesh.alpha_cutout,
            };
            compute_smooth_normals(&mut out);
            return Ok((out, rects));
        }
    } else {
        let (out, placed) = pack_with_reserved(
            mesh, &vmap, &uv0, &pack_pos, &out_indices, &face_mat, &reserved, &chart_faces,
            &chart_vstart, &reserved_cids,
        )?;
        for (ci, r) in placed {
            rects[ci].rect = Some(r);
        }
        return Ok((out, rects));
    }

    // Fallback to plain xatlas if repack failed
    let flat_idx: Vec<u32> = fw_faces
        .iter()
        .flat_map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
        .collect();
    let (xref, fb_idx, fb_uvs, _) = run_xatlas_raw(&vw, &flat_idx, PAD_PX, PACK_RES)?;
    let fb_pos: Vec<[f32; 3]> = xref
        .iter()
        .map(|&orig| mesh.positions[rep[orig as usize]])
        .collect();
    let mut out = MeshData {
        positions: fb_pos,
        normals: Vec::new(),
        uvs: fb_uvs,
        indices: fb_idx,
        texture_png: mesh.texture_png.clone(),
        alpha_cutout: mesh.alpha_cutout,
    };
    compute_smooth_normals(&mut out);
    Ok((out, rects))
}

/// The repack when reserved charts hold triangles. Each reserved chart goes to xatlas as a stand-in
/// rectangle (its UV bounds, at its texel density), so the packer keeps every other chart out of
/// that whole rectangle; the chart's own triangles are then mapped into the placed rectangle.
/// Rotation is off for this pack so a reserved chart keeps its upright orientation. Returns the mesh
/// (faces in the welded face order) and `(reserved chart index, final rect)` per placed chart.
#[allow(clippy::too_many_arguments)]
fn pack_with_reserved(
    mesh: &MeshData,
    vmap: &[usize],
    uv0: &[[f32; 2]],
    pack_pos: &[[f32; 3]],
    out_indices: &[u32],
    face_mat: &[u32],
    reserved: &[usize],
    chart_faces: &[Vec<usize>],
    chart_vstart: &[usize],
    reserved_cids: &[(usize, usize)],
) -> Result<(MeshData, Vec<(usize, [f32; 4])>), String> {
    let nf = reserved.len();
    // xatlas input: the free charts' faces (welded order) then two stand-in triangles per reserved chart
    let mut x_of = vec![u32::MAX; vmap.len()];
    let mut x_src: Vec<usize> = Vec::new(); // vmap index, or NO_CHART for a stand-in corner
    let mut x_pos: Vec<[f32; 3]> = Vec::new();
    let mut x_uv: Vec<[f32; 2]> = Vec::new();
    let mut x_idx: Vec<u32> = Vec::new();
    let mut x_mat: Vec<u32> = Vec::new();
    let mut x_face: Vec<usize> = Vec::new();
    for fi in 0..nf {
        if reserved[fi] != NO_CHART {
            continue;
        }
        for k in 0..3 {
            let v = out_indices[fi * 3 + k] as usize;
            if x_of[v] == u32::MAX {
                x_of[v] = x_pos.len() as u32;
                x_src.push(v);
                x_pos.push(pack_pos[v]);
                x_uv.push(uv0[v]);
            }
            x_idx.push(x_of[v]);
        }
        x_mat.push(face_mat[fi]);
        x_face.push(fi);
    }
    let n_free_faces = x_face.len();
    let mut corner_x: Vec<usize> = Vec::with_capacity(reserved_cids.len()); // first stand-in corner
    let mut bounds: Vec<[f32; 4]> = Vec::with_capacity(reserved_cids.len());
    for &(cid, _) in reserved_cids {
        let (vs, ve) = (chart_vstart[cid], chart_vstart[cid + 1]);
        let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for u in &uv0[vs..ve] {
            b = [b[0].min(u[0]), b[1].min(u[1]), b[2].max(u[0]), b[3].max(u[1])];
        }
        let w = (b[2] - b[0]).max(1e-6);
        let h = (b[3] - b[1]).max(1e-6);
        let (mut a3, mut auv) = (0.0f64, 0.0f64);
        for &fi in &chart_faces[cid] {
            let i = [out_indices[fi * 3] as usize, out_indices[fi * 3 + 1] as usize, out_indices[fi * 3 + 2] as usize];
            a3 += 0.5 * len3(cross3(sub3(pack_pos[i[1]], pack_pos[i[0]]), sub3(pack_pos[i[2]], pack_pos[i[0]]))) as f64;
            auv += tri_area_2d(uv0[i[0]], uv0[i[1]], uv0[i[2]]);
        }
        // the stand-in keeps the chart's surface/UV area ratio, so xatlas gives it the chart's density
        let rho = if auv > 1e-12 { a3 / auv } else { a3 / (w as f64 * h as f64) };
        let s = rho.max(1e-12).sqrt() as f32;
        let c0 = x_pos.len() as u32;
        corner_x.push(c0 as usize);
        bounds.push([b[0], b[1], w, h]);
        for (du, dv) in [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)] {
            x_src.push(NO_CHART);
            x_pos.push([du * s, dv * s, 0.0]);
            x_uv.push([b[0] + du, b[1] + dv]);
        }
        x_idx.extend_from_slice(&[c0, c0 + 1, c0 + 2, c0, c0 + 2, c0 + 3]);
        x_mat.extend_from_slice(&[cid as u32, cid as u32]);
    }

    let (xref, ouv, oidx) = repack_charts(&x_pos, &x_uv, &x_idx, &x_mat, false)
        .ok_or_else(|| "UV packing failed, so the reserved chart could not be laid out".to_string())?;
    if oidx.len() != x_idx.len() {
        return Err("UV packing changed the triangle count".to_string());
    }

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(xref.len());
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(xref.len());
    let mut out_map = vec![u32::MAX; xref.len()];
    let mut corner_uv: Vec<[Option<[f32; 2]>; 4]> = vec![[None; 4]; reserved_cids.len()];
    for (oi, &x) in xref.iter().enumerate() {
        let x = x as usize;
        if x_src[x] != NO_CHART {
            out_map[oi] = positions.len() as u32;
            positions.push(mesh.positions[vmap[x_src[x]]]);
            uvs.push(ouv[oi]);
        } else if let Some(slot) = corner_x.iter().rposition(|&c0| c0 <= x) {
            corner_uv[slot][x - corner_x[slot]] = Some(ouv[oi]);
        }
    }
    let mut indices = vec![0u32; nf * 3];
    for k in 0..n_free_faces {
        let fi = x_face[k];
        for c in 0..3 {
            let o = out_map[oidx[k * 3 + c] as usize];
            if o == u32::MAX {
                return Err("UV packing mixed up the charts".to_string());
            }
            indices[fi * 3 + c] = o;
        }
    }

    let mut placed = Vec::with_capacity(reserved_cids.len());
    for (slot, &(cid, ci)) in reserved_cids.iter().enumerate() {
        let [Some(p0), Some(p1), _, Some(p3)] = corner_uv[slot] else {
            return Err("UV packing dropped a reserved chart".to_string());
        };
        let [u0, v0, w, h] = bounds[slot];
        let (vs, ve) = (chart_vstart[cid], chart_vstart[cid + 1]);
        let base = positions.len() as u32;
        let mut r = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for v in vs..ve {
            let a = (uv0[v][0] - u0) / w;
            let b = (uv0[v][1] - v0) / h;
            let uv = [
                p0[0] + (p1[0] - p0[0]) * a + (p3[0] - p0[0]) * b,
                p0[1] + (p1[1] - p0[1]) * a + (p3[1] - p0[1]) * b,
            ];
            r = [r[0].min(uv[0]), r[1].min(uv[1]), r[2].max(uv[0]), r[3].max(uv[1])];
            positions.push(mesh.positions[vmap[v]]);
            uvs.push(uv);
        }
        for &fi in &chart_faces[cid] {
            for c in 0..3 {
                indices[fi * 3 + c] = base + (out_indices[fi * 3 + c] - vs as u32);
            }
        }
        placed.push((ci, r));
    }

    let mut out = MeshData {
        positions,
        normals: Vec::new(),
        uvs,
        indices,
        texture_png: mesh.texture_png.clone(),
        alpha_cutout: mesh.alpha_cutout,
    };
    compute_smooth_normals(&mut out);
    Ok((out, placed))
}

/// Unwrap `mesh` using `xatlas`.
/// `mode`: `"xatlas"`, `"axis"`, or `"panels"`.
pub fn unwrap_mesh_uvs(mesh: &MeshData, mode: &str) -> Result<MeshData, String> {
    unwrap_mesh_uvs_weighted(mesh, mode, None, &[]).map(|(m, _)| m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube() -> MeshData {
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
        let indices = vec![
            0, 2, 1, 0, 3, 2, // back
            4, 5, 6, 4, 6, 7, // front
            0, 1, 5, 0, 5, 4, // bottom
            2, 3, 7, 2, 7, 6, // top
            0, 4, 7, 0, 7, 3, // left
            1, 2, 6, 1, 6, 5, // right
        ];
        MeshData {
            positions,
            normals: Vec::new(),
            uvs: Vec::new(),
            indices,
            texture_png: None,
            alpha_cutout: false,
        }
    }

    #[test]
    fn test_uv_unwrap_cube_modes_and_weights() {
        let cube = unit_cube();
        for mode in ["xatlas", "axis", "panels"] {
            let out = unwrap_mesh_uvs(&cube, mode).expect("unwrap cube");
            assert_eq!(out.indices.len(), 36);
            assert_eq!(out.positions.len(), out.uvs.len());
            assert_eq!(out.positions.len(), out.normals.len());
            for uv in &out.uvs {
                assert!(uv[0].is_finite() && uv[1].is_finite());
                assert!(uv[0] >= -1e-4 && uv[0] <= 1.0001);
                assert!(uv[1] >= -1e-4 && uv[1] <= 1.0001);
            }
        }
        // Weighted unwrap: front faces 4x weight
        let mut fw = vec![1.0f32; 12];
        fw[2] = 4.0;
        fw[3] = 4.0;
        let (out_w, rects) = unwrap_mesh_uvs_weighted(&cube, "axis", Some(&fw), &[]).expect("weighted unwrap");
        assert_eq!(out_w.indices.len(), 36);
        assert!(rects.is_empty());
    }

    /// A UV sphere (+Y up), `rings` x `segs` quads, radius 1.
    fn uv_sphere(rings: usize, segs: usize) -> MeshData {
        let mut positions = Vec::new();
        for r in 0..=rings {
            let th = std::f32::consts::PI * r as f32 / rings as f32;
            for s in 0..segs {
                let ph = 2.0 * std::f32::consts::PI * s as f32 / segs as f32;
                positions.push([th.sin() * ph.sin(), th.cos(), th.sin() * ph.cos()]);
            }
        }
        let mut indices = Vec::new();
        for r in 0..rings {
            for s in 0..segs {
                let a = (r * segs + s) as u32;
                let b = (r * segs + (s + 1) % segs) as u32;
                let c = ((r + 1) * segs + s) as u32;
                let d = ((r + 1) * segs + (s + 1) % segs) as u32;
                // outward winding (normal away from the centre)
                if r != 0 {
                    indices.extend_from_slice(&[a, c, b]);
                }
                if r != rings - 1 {
                    indices.extend_from_slice(&[b, c, d]);
                }
            }
        }
        MeshData {
            positions,
            normals: Vec::new(),
            uvs: Vec::new(),
            indices,
            texture_png: None,
            alpha_cutout: false,
        }
    }

    fn tri_area3(p: &[[f32; 3]], t: &[u32]) -> f64 {
        let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
        0.5 * len3(cross3(sub3(b, a), sub3(c, a))) as f64
    }

    fn tri_area_uv(u: &[[f32; 2]], t: &[u32]) -> f64 {
        tri_area_2d(u[t[0] as usize], u[t[1] as usize], u[t[2] as usize])
    }

    fn centroid(p: &[[f32; 3]], t: &[u32]) -> [f32; 3] {
        let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
        [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
    }

    fn face_normal(p: &[[f32; 3]], t: &[u32]) -> [f32; 3] {
        let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
        let n = cross3(sub3(b, a), sub3(c, a));
        let l = len3(n).max(1e-12);
        [n[0] / l, n[1] / l, n[2] / l]
    }

    #[test]
    fn test_reserved_chart_is_one_flat_chart_at_body_density() {
        let sphere = uv_sphere(16, 24);
        let chart = ReservedChart { stamps: vec![[0.0, 0.2, 1.0, 0.55]], axis: [0.0, 0.0, 2.0], max_angle_deg: 60.0 };
        for mode in ["xatlas", "axis", "panels"] {
            let (out, rects) = unwrap_mesh_uvs_weighted(&sphere, mode, None, std::slice::from_ref(&chart)).unwrap();
            assert_eq!(out.indices.len(), sphere.indices.len(), "{mode}: same triangles");
            assert_eq!(rects.len(), 1);
            let r = rects[0].rect.expect("the chart got triangles");
            let tris: Vec<&[u32]> = out.indices.chunks_exact(3).collect();
            // which output triangles the chart should hold (same rule, on the output positions)
            let picked: Vec<bool> = tris
                .iter()
                .map(|t| {
                    let c = centroid(&out.positions, t);
                    let d = sub3(c, [0.0, 0.2, 1.0]);
                    dot3(d, d) <= 0.55 * 0.55 && face_normal(&out.positions, t)[2] >= 60f32.to_radians().cos() - 1e-6
                })
                .collect();
            let n_picked = picked.iter().filter(|&&p| p).count();
            assert!(n_picked > 4, "{mode}: the stamp covers several triangles");
            assert_eq!(rects[0].faces, n_picked, "{mode}");
            let eps = 1e-5;
            let inside = |uv: [f32; 2]| uv[0] >= r[0] - eps && uv[0] <= r[2] + eps && uv[1] >= r[1] - eps && uv[1] <= r[3] + eps;
            let mut chart_verts = std::collections::HashSet::new();
            let (mut a3_in, mut auv_in, mut a3_out, mut auv_out) = (0.0, 0.0, 0.0, 0.0);
            for (t, &p) in tris.iter().zip(&picked) {
                let cu = [
                    (out.uvs[t[0] as usize][0] + out.uvs[t[1] as usize][0] + out.uvs[t[2] as usize][0]) / 3.0,
                    (out.uvs[t[0] as usize][1] + out.uvs[t[1] as usize][1] + out.uvs[t[2] as usize][1]) / 3.0,
                ];
                if p {
                    for &v in t.iter() {
                        assert!(inside(out.uvs[v as usize]), "{mode}: chart vertex outside its rect");
                        chart_verts.insert(v);
                    }
                    a3_in += tri_area3(&out.positions, t);
                    auv_in += tri_area_uv(&out.uvs, t);
                } else {
                    assert!(!inside(cu), "{mode}: another triangle lies in the reserved rect");
                    a3_out += tri_area3(&out.positions, t);
                    auv_out += tri_area_uv(&out.uvs, t);
                }
            }
            // no other triangle's vertex is shared with the chart
            for (t, &p) in tris.iter().zip(&picked) {
                if !p {
                    assert!(t.iter().all(|v| !chart_verts.contains(v)), "{mode}: chart shares vertices");
                }
            }
            // one connected chart: the picked triangles connect through shared output vertices
            let pt: Vec<&&[u32]> = tris.iter().zip(&picked).filter(|(_, &p)| p).map(|(t, _)| t).collect();
            let mut seen = vec![false; pt.len()];
            let mut stack = vec![0usize];
            seen[0] = true;
            while let Some(i) = stack.pop() {
                for j in 0..pt.len() {
                    if !seen[j] && pt[i].iter().any(|v| pt[j].contains(v)) {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            assert!(seen.iter().all(|&s| s), "{mode}: the chart is one connected piece");
            // upright, unmirrored: u grows with +X, v grows with -Y (glTF UVs run downwards)
            let (mut sx, mut sy) = (0.0f64, 0.0f64);
            for t in &pt {
                for &v in t.iter() {
                    let p = out.positions[v as usize];
                    let uv = out.uvs[v as usize];
                    sx += (p[0] * (uv[0] - (r[0] + r[2]) / 2.0)) as f64;
                    sy += (p[1] * (uv[1] - (r[1] + r[3]) / 2.0)) as f64;
                }
            }
            assert!(sx > 0.0 && sy < 0.0, "{mode}: chart orientation");
            // texel density within 10% of the rest (planar projection keeps the chart's area ratio)
            let d_in = auv_in / a3_in;
            let d_out = auv_out / a3_out;
            assert!((d_in / d_out - 1.0).abs() < 0.10, "{mode}: density {d_in} vs {d_out}");
            for uv in &out.uvs {
                assert!(uv[0] >= -1e-4 && uv[0] <= 1.0001 && uv[1] >= -1e-4 && uv[1] <= 1.0001);
            }
        }
    }

    #[test]
    fn test_reserved_chart_none_selected_and_no_charts_match_plain() {
        let sphere = uv_sphere(8, 12);
        for mode in ["xatlas", "axis", "panels"] {
            let plain = unwrap_mesh_uvs(&sphere, mode).unwrap();
            let (none, rects) = unwrap_mesh_uvs_weighted(&sphere, mode, None, &[]).unwrap();
            assert!(rects.is_empty());
            assert_eq!(plain.uvs, none.uvs, "{mode}");
            assert_eq!(plain.indices, none.indices, "{mode}");
            // a chart that selects nothing changes nothing
            let far = ReservedChart { stamps: vec![[9.0, 9.0, 9.0, 0.5]], axis: [0.0, 0.0, 1.0], max_angle_deg: 45.0 };
            let (miss, rects) = unwrap_mesh_uvs_weighted(&sphere, mode, None, &[far]).unwrap();
            assert_eq!(rects, vec![ChartRect { rect: None, faces: 0 }]);
            assert_eq!(plain.uvs, miss.uvs, "{mode}");
            assert_eq!(plain.indices, miss.indices, "{mode}");
        }
        // weights still apply with a reserved chart; an earlier chart keeps its triangles
        let a = ReservedChart { stamps: vec![[0.0, 0.0, 1.0, 0.6]], axis: [0.0, 0.0, 1.0], max_angle_deg: 70.0 };
        let b = ReservedChart { stamps: vec![[0.0, 0.0, 1.0, 0.9]], axis: [0.0, 0.0, 1.0], max_angle_deg: 80.0 };
        let fw: Vec<f32> = (0..sphere.indices.len() / 3).map(|i| if i % 3 == 0 { 3.0 } else { 1.0 }).collect();
        let (out, rects) = unwrap_mesh_uvs_weighted(&sphere, "axis", Some(&fw), &[a, b]).unwrap();
        assert_eq!(out.indices.len(), sphere.indices.len());
        let (ra, rb) = (rects[0].rect.unwrap(), rects[1].rect.unwrap());
        assert!(rects[0].faces > 0 && rects[1].faces > 0);
        let overlap = ra[0] < rb[2] && rb[0] < ra[2] && ra[1] < rb[3] && rb[1] < ra[3];
        assert!(!overlap, "reserved rects overlap: {ra:?} {rb:?}");
        let bad = ReservedChart { stamps: vec![], axis: [0.0, 0.0, 0.0], max_angle_deg: 10.0 };
        assert!(unwrap_mesh_uvs_weighted(&sphere, "axis", None, &[bad]).is_err());
    }
}
