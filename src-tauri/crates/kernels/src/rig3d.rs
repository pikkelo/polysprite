//! Learned-rig validation and assembly, skin preservation,
//! auto-wiggle seeding, and glTF 2.0 SKIN + procedural/custom animation exporter.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::anim3d::{self, AnimClip};

pub const RIG_PRESETS: &[&str] = &["mixamo_22", "free"];

pub const MIXAMO_22_SPEC: &[(&str, i32)] = &[
    ("mixamorig:Hips", -1),         // 0
    ("mixamorig:Spine", 0),         // 1
    ("mixamorig:Spine1", 1),        // 2
    ("mixamorig:Spine2", 2),        // 3
    ("mixamorig:Neck", 3),          // 4
    ("mixamorig:Head", 4),          // 5
    ("mixamorig:LeftShoulder", 3),  // 6
    ("mixamorig:LeftArm", 6),       // 7
    ("mixamorig:LeftForeArm", 7),   // 8
    ("mixamorig:LeftHand", 8),      // 9
    ("mixamorig:RightShoulder", 3), // 10
    ("mixamorig:RightArm", 10),     // 11
    ("mixamorig:RightForeArm", 11), // 12
    ("mixamorig:RightHand", 12),    // 13
    ("mixamorig:LeftUpLeg", 0),     // 14
    ("mixamorig:LeftLeg", 14),      // 15
    ("mixamorig:LeftFoot", 15),     // 16
    ("mixamorig:LeftToeBase", 16),  // 17
    ("mixamorig:RightUpLeg", 0),    // 18
    ("mixamorig:RightLeg", 18),     // 19
    ("mixamorig:RightFoot", 19),    // 20
    ("mixamorig:RightToeBase", 20), // 21
];

// =========================================================================
// Typed Public Structs (Requests, Responses, Rig Metadata)
// =========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigInfo {
    pub preset: String,
    pub bone_count: usize,
    pub bones: Vec<String>,
    pub parents: Vec<i32>,
    pub animations: Vec<String>,
    pub joint_positions: Vec<[f32; 3]>,
    pub auto_joint_positions: Vec<[f32; 3]>,
    pub has_custom_joints: bool,
    pub has_wiggle: bool,
    pub wiggle_active_verts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_fixes: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WiggleSeedInfo {
    pub vertex_count: usize,
    pub wiggle_active_verts: usize,
    pub has_wiggle: bool,
}

// =========================================================================
// Math & Statistics Helpers
// =========================================================================

fn percentile_f64(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (vals.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let f = idx - lo as f64;
    vals[lo] * (1.0 - f) + vals[hi] * f
}

fn median_f64(vals: &mut [f64]) -> f64 {
    percentile_f64(vals, 50.0)
}



fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}



fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

fn v3_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    v3_norm(v3_sub(a, b))
}

fn round5(v: f32) -> f32 {
    (v as f64 * 1e5).round() as f32 / 1e5
}

fn round_joints(j: &[[f32; 3]]) -> Vec<[f32; 3]> {
    j.iter()
        .map(|p| [round5(p[0]), round5(p[1]), round5(p[2])])
        .collect()
}

fn interp1(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    for i in 0..last {
        if x >= xs[i] && x <= xs[i + 1] {
            let span = (xs[i + 1] - xs[i]).max(1e-12);
            let t = (x - xs[i]) / span;
            return ys[i] + t * (ys[i + 1] - ys[i]);
        }
    }
    ys[last]
}

// =========================================================================
// Geometry helpers for jiggle seeding
// =========================================================================

fn estimate_crown_y_rig(pts: &[[f64; 3]], min_y: f64, max_y: f64) -> f64 {
    let raw_h = max_y - min_y;
    if raw_h <= 1e-6 || pts.len() < 16 {
        return max_y;
    }
    let num_slices = 100usize;
    let x_min = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let bin_w = (raw_h / 80.0).max(1e-5);
    let mut filled_w = vec![0.0f64; num_slices];
    let mut bins = HashSet::<i64>::new();

    for i in 0..num_slices {
        let lo = min_y + raw_h * (i as f64 / num_slices as f64);
        let hi = min_y + raw_h * ((i + 1) as f64 / num_slices as f64);
        bins.clear();
        for p in pts {
            let in_s = if i == num_slices - 1 {
                p[1] >= lo && p[1] <= hi
            } else {
                p[1] >= lo && p[1] < hi
            };
            if in_s {
                bins.insert(((p[0] - x_min) / bin_w).floor() as i64);
            }
        }
        filled_w[i] = bins.len() as f64 * bin_w;
    }

    let upper_start = (0.65 * num_slices as f64) as usize;
    let upper_end = (0.95 * num_slices as f64) as usize;
    let mut valid: Vec<f64> = filled_w[upper_start..upper_end]
        .iter()
        .copied()
        .filter(|&w| w > 0.03 * raw_h && w < 0.22 * raw_h)
        .collect();
    if valid.len() < 4 {
        valid = filled_w
            .iter()
            .copied()
            .filter(|&w| w > 0.03 * raw_h && w < 0.25 * raw_h)
            .collect();
    }
    if valid.is_empty() {
        return max_y;
    }
    let w_ref = percentile_f64(&mut valid, 75.0);
    if w_ref <= 1e-6 {
        return max_y;
    }

    let solid_thresh = 0.55 * w_ref;
    let mut i_solid: isize = -1;
    for i in (upper_start..num_slices).rev() {
        if filled_w[i] >= solid_thresh {
            i_solid = i as isize;
            break;
        }
    }
    if i_solid < 0 || (i_solid as usize) >= num_slices - 2 {
        return max_y;
    }
    let edge_of = |idx: usize| min_y + raw_h * (idx as f64 / num_slices as f64);
    let tail_h = max_y - edge_of(i_solid as usize + 1);
    if tail_h <= (0.06 * raw_h).max(0.35 * w_ref) {
        return max_y;
    }

    let head_thresh = 0.78 * w_ref;
    let search_lo = upper_start.max((i_solid as usize).saturating_sub((0.25 * num_slices as f64) as usize));
    let mut i_head = i_solid as usize;
    for i in (search_lo..=i_solid as usize).rev() {
        if filled_w[i] > 1.25 * w_ref && i + 1 < num_slices && filled_w[i + 1] < 0.85 * filled_w[i] {
            return edge_of(i + 1).max(min_y + 0.1 * raw_h).min(max_y);
        }
        if filled_w[i] >= head_thresh && i_head == i_solid as usize {
            i_head = i;
        }
    }

    let dome_pad = (0.22 * w_ref).min(0.04 * raw_h);
    let crown_y = edge_of(i_head + 1) + dome_pad;
    if crown_y >= max_y - 0.02 * raw_h {
        return max_y;
    }
    crown_y.max(min_y + 0.1 * raw_h)
}







/// Detect 22 Mixamo humanoid joint positions on a canonical Y-up T/A-pose mesh.
pub fn validate_and_apply_joint_overrides(
    auto_joints: &[[f32; 3]],
    bone_names: &[String],
    overrides: Option<&Value>,
) -> Result<(Vec<[f32; 3]>, bool), String> {
    if auto_joints.len() != bone_names.len() {
        return Err("Joint names and positions must have the same length.".into());
    }
    let mut joints = auto_joints.to_vec();
    let Some(ov) = overrides else {
        return Ok((joints, false));
    };
    if ov.is_null() {
        return Ok((joints, false));
    }

    if let Some(map) = ov.as_object() {
        let name_to_idx: HashMap<&str, usize> = bone_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        for (key, raw_xyz) in map {
            let idx = name_to_idx.get(key.as_str()).copied().or_else(|| {
                if !key.starts_with("mixamorig:") {
                    let prefixed = format!("mixamorig:{}", key);
                    name_to_idx.get(prefixed.as_str()).copied()
                } else {
                    None
                }
            });
            let Some(i) = idx else {
                return Err(format!("Unknown joint override bone name: '{}'", key));
            };
            let arr = raw_xyz
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| format!("Invalid finite 3D coordinates for joint '{}'", key))?;
            let mut xyz = [0.0f32; 3];
            for k in 0..3 {
                let v = arr[k]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("Invalid finite 3D coordinates for joint '{}'", key))?;
                xyz[k] = v as f32;
            }
            joints[i] = xyz;
        }
    } else if let Some(arr) = ov.as_array() {
        if arr.len() != bone_names.len() {
            return Err(format!(
                "Expected finite ({}, 3) joint_positions, got length {}.",
                bone_names.len(),
                arr.len()
            ));
        }
        for (i, row) in arr.iter().enumerate() {
            let coords = row
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| format!("Invalid finite (N, 3) joint_positions at row {}.", i))?;
            for k in 0..3 {
                let v = coords[k]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("Non-finite coordinate in joint_positions at row {}.", i))?;
                joints[i][k] = v as f32;
            }
        }
    } else {
        return Err("Invalid joint_positions: expected list of [x,y,z] or bone map.".into());
    }

    let has_overrides = joints.iter().zip(auto_joints.iter()).any(|(a, b)| {
        (a[0] - b[0]).abs() > 1e-4 || (a[1] - b[1]).abs() > 1e-4 || (a[2] - b[2]).abs() > 1e-4
    });
    Ok((joints, has_overrides))
}

fn bone_segments(joints: &[[f64; 3]], parents: &[i32]) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let j_count = joints.len();
    let mut children = vec![Vec::<usize>::new(); j_count];
    for (idx, &p) in parents.iter().enumerate() {
        if p >= 0 && (p as usize) < j_count {
            children[p as usize].push(idx);
        }
    }
    let char_h = if j_count >= 6 {
        (v3_dist(joints[5], joints[0]) * 2.2).max(0.2)
    } else {
        1.8
    };

    let mut seg_a = vec![[0.0f64; 3]; j_count];
    let mut seg_b = vec![[0.0f64; 3]; j_count];
    for j in 0..j_count {
        let p0 = joints[j];
        if j == 0 && j_count > 1 {
            seg_a[j] = p0;
            seg_b[j] = v3_add(v3_scale(p0, 0.65), v3_scale(joints[1], 0.35));
        } else if j == 3 && j_count > 4 {
            seg_a[j] = p0;
            seg_b[j] = joints[4];
        } else if (j == 6 || j == 10) && !children[j].is_empty() {
            let ch0 = joints[children[j][0]];
            seg_a[j] = v3_add(v3_scale(p0, 0.45), v3_scale(ch0, 0.55));
            seg_b[j] = ch0;
        } else if !children[j].is_empty() {
            seg_a[j] = p0;
            seg_b[j] = joints[children[j][0]];
        } else {
            let p_idx = parents[j];
            let dir_raw = if p_idx >= 0 {
                v3_sub(p0, joints[p_idx as usize])
            } else {
                [0.0, 1.0, 0.0]
            };
            let n = v3_norm(dir_raw);
            let dir = if n > 1e-6 {
                v3_scale(dir_raw, 1.0 / n)
            } else {
                [0.0, 1.0, 0.0]
            };
            let tip_len = if j == 5 { 0.10 * char_h } else { 0.055 * char_h };
            seg_a[j] = p0;
            seg_b[j] = v3_add(p0, v3_scale(dir, tip_len));
        }
    }
    (seg_a, seg_b)
}

fn dist_point_to_seg(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = v3_sub(b, a);
    let len2 = v3_dot(ab, ab);
    let t = if len2 > 1e-12 {
        (v3_dot(v3_sub(p, a), ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let proj = v3_add(a, v3_scale(ab, t));
    v3_dist(p, proj)
}

fn point_to_segments_distance(
    verts: &[[f64; 3]],
    seg_a: &[[f64; 3]],
    seg_b: &[[f64; 3]],
) -> Vec<Vec<f64>> {
    let nj = seg_a.len();
    verts
        .iter()
        .map(|&p| (0..nj).map(|j| dist_point_to_seg(p, seg_a[j], seg_b[j])).collect())
        .collect()
}

type AdjGraph = Vec<Vec<(usize, f64)>>;

fn build_edge_graph(verts: &[[f64; 3]], faces: &[[usize; 3]]) -> AdjGraph {
    let n = verts.len();
    let mut edge_set = HashSet::<(usize, usize)>::new();
    for &[a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v && u < n && v < n {
                edge_set.insert(if u < v { (u, v) } else { (v, u) });
            }
        }
    }
    // Sorted by edge because hash-set order changes per process.
    let mut edge_list: Vec<(usize, usize)> = edge_set.into_iter().collect();
    edge_list.sort_unstable();
    let mut adj: AdjGraph = vec![Vec::new(); n];
    for (u, v) in edge_list {
        let len = v3_dist(verts[u], verts[v]);
        adj[u].push((v, len));
        adj[v].push((u, len));
    }
    adj
}

fn graph_has_edges(adj: &AdjGraph) -> bool {
    adj.iter().any(|l| !l.is_empty())
}



/// Connected components on the induced subgraph of `mask`.
fn connected_components_masked(adj: &AdjGraph, mask: &[bool]) -> Vec<Vec<usize>> {
    let n = adj.len();
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..n {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &(v, _) in &adj[u] {
                if mask[v] && !seen[v] {
                    seen[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comps.push(comp);
    }
    comps
}

fn detect_posterior_tail_mask(
    verts: &[[f64; 3]],
    adj: &AdjGraph,
    joints: &[[f64; 3]],
    d_euc: &[Vec<f64>],
) -> Vec<bool> {
    let n = verts.len();
    let mut tail_mask = vec![false; n];
    if n == 0 || joints.len() < 22 {
        return tail_mask;
    }
    let min_y = verts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let max_y = verts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let char_h = ((joints[5][1] - min_y) / 0.92).max(max_y - min_y).max(0.2);
    let cx = joints[0][0];
    let hips_y = joints[0][1];
    let hips_z = joints[0][2];
    let crotch_y = joints[14][1].min(joints[18][1]) - 0.025 * char_h;
    let knee_y = 0.5 * (joints[15][1] + joints[19][1]);
    let up_leg_y = 0.5 * (joints[14][1] + joints[18][1]);
    let mid_thigh_y = 0.65 * up_leg_y + 0.35 * knee_y;
    let mut leg_zs = [joints[14][2], joints[15][2], joints[16][2], joints[18][2], joints[19][2], joints[20][2]];
    let z_anchor = hips_z.min(median_f64(&mut leg_zs));

    if graph_has_edges(adj) {
        for y_cut in [crotch_y + 0.02 * char_h, mid_thigh_y] {
            let mask: Vec<bool> = verts.iter().map(|p| p[1] <= y_cut).collect();
            for comp in connected_components_masked(adj, &mask) {
                if comp.len() < 4 {
                    continue;
                }
                let min_cy = comp.iter().map(|&v| verts[v][1]).fold(f64::INFINITY, f64::min);
                let min_d_foot = comp
                    .iter()
                    .map(|&v| d_euc[v][16].min(d_euc[v][17]).min(d_euc[v][20]).min(d_euc[v][21]))
                    .fold(f64::INFINITY, f64::min);
                let reaches_floor = min_cy <= min_y + 0.08 * char_h && min_d_foot <= 0.09 * char_h;

                let min_d_leg = comp
                    .iter()
                    .map(|&v| d_euc[v][14].min(d_euc[v][15]).min(d_euc[v][18]).min(d_euc[v][19]))
                    .fold(f64::INFINITY, f64::min);
                let mut czs: Vec<f64> = comp.iter().map(|&v| verts[v][2]).collect();
                let med_z = median_f64(&mut czs);
                let wraps_leg = min_d_leg <= 0.065 * char_h && med_z >= hips_z - 0.065 * char_h;
                if reaches_floor || wraps_leg {
                    continue;
                }
                let mut cys: Vec<f64> = comp.iter().map(|&v| verts[v][1]).collect();
                let top_cut = percentile_f64(&mut cys, 80.0);
                let mut top_zs: Vec<f64> = comp
                    .iter()
                    .filter(|&&v| verts[v][1] >= top_cut)
                    .map(|&v| verts[v][2])
                    .collect();
                let top_z = median_f64(&mut top_zs);
                if top_z < z_anchor - 0.035 * char_h {
                    for v in comp {
                        tail_mask[v] = true;
                    }
                }
            }
        }
        // Expand 3 graph rings upward into posterior pelvis root
        if tail_mask.iter().any(|&b| b) {
            let mut frontier: Vec<usize> = (0..n).filter(|&i| tail_mask[i]).collect();
            for _ in 0..3 {
                let mut next = Vec::new();
                for &u in &frontier {
                    for &(v, _) in &adj[u] {
                        if !tail_mask[v]
                            && verts[v][1] <= hips_y + 0.06 * char_h
                            && verts[v][2] < hips_z - 0.05 * char_h
                        {
                            tail_mask[v] = true;
                            next.push(v);
                        }
                    }
                }
                if next.is_empty() {
                    break;
                }
                frontier = next;
            }
        }
    }

    // Posterior Z-plane fallback
    let yl = [joints[16][1], joints[15][1], joints[14][1]];
    let zl = [joints[16][2], joints[15][2], joints[14][2]];
    let yr = [joints[20][1], joints[19][1], joints[18][1]];
    let zr = [joints[20][2], joints[19][2], joints[18][2]];
    for i in 0..n {
        let y = verts[i][1];
        if y > hips_y + 0.05 * char_h {
            continue;
        }
        let d_foot = d_euc[i][16].min(d_euc[i][17]).min(d_euc[i][20]).min(d_euc[i][21]);
        if y < min_y + 0.12 * char_h && d_foot < 0.095 * char_h {
            continue;
        }
        let leg_z = if verts[i][0] >= cx {
            interp1(y, &yl, &zl)
        } else {
            interp1(y, &yr, &zr)
        };
        let leg_back_z = leg_z - 0.065 * char_h;
        if verts[i][2] < leg_back_z - 0.045 * char_h {
            tail_mask[i] = true;
        }
    }
    tail_mask
}





















/// Seed secondary-motion weights from the saved humanoid joints.
pub fn compute_auto_wiggle_weights(
    vertices: &[[f32; 3]],
    faces: &[[usize; 3]],
    joints_f32: &[[f32; 3]],
    intensity: f32,
) -> Vec<[f32; 3]> {
    let n = vertices.len();
    if n == 0 || joints_f32.len() < 22 {
        return vec![[0.0; 3]; n];
    }
    let verts: Vec<[f64; 3]> = vertices
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let j_arr: Vec<[f64; 3]> = joints_f32
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let min_y = verts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let max_y = verts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let raw_crown_y = estimate_crown_y_rig(&verts, min_y, max_y);
    let char_h = ((j_arr[5][1] - min_y) / 0.92).max(raw_crown_y - min_y).max(0.2);
    let skull_top_y = raw_crown_y.max(j_arr[5][1] + 0.052 * char_h).min(max_y);

    let parents: Vec<i32> = MIXAMO_22_SPEC.iter().map(|&(_, p)| p).collect();
    let (seg_a, seg_b) = bone_segments(&j_arr, &parents);
    let d_euc = point_to_segments_distance(&verts, &seg_a, &seg_b);
    let adj = build_edge_graph(&verts, faces);

    let mut flex = vec![0.0f64; n];
    let mut sway = vec![0.0f64; n];
    let mut phase = vec![0.0f64; n];

    let cx = j_arr[0][0];
    let hips_y = j_arr[0][1];
    let spine2_y = j_arr[3][1];
    let neck_y = j_arr[4][1];
    let head_y = j_arr[5][1];
    let head_z = j_arr[5][2];
    let knee_y = 0.5 * (j_arr[15][1] + j_arr[19][1]);

    // 1. Posterior Tail / Sash
    let tail_mask = detect_posterior_tail_mask(&verts, &adj, &j_arr, &d_euc);
    let mut tail_dhips: Vec<f64> = (0..n)
        .filter(|&i| tail_mask[i])
        .map(|i| v3_dist(verts[i], j_arr[0]))
        .collect();
    if !tail_dhips.is_empty() {
        let d_lo = percentile_f64(&mut tail_dhips, 8.0);
        let d_hi = (d_lo + 0.04 * char_h).max(percentile_f64(&mut tail_dhips, 97.0));
        for i in 0..n {
            if tail_mask[i] {
                let d = v3_dist(verts[i], j_arr[0]);
                let t = ((d - d_lo) / (d_hi - d_lo)).clamp(0.0, 1.0);
                let f = t.powf(1.15) * 0.95;
                flex[i] = flex[i].max(f);
                sway[i] = sway[i].max(0.85 * f);
                phase[i] = 0.35 + 0.25 * t;
            }
        }
    }

    // 2. Hair Strands, Back Curtain, Side Locks & Crown Ears
    let mut head_zs: Vec<f64> = (0..n)
        .filter(|&i| verts[i][1] >= neck_y && (verts[i][0] - cx).abs() <= 0.16 * char_h)
        .map(|i| verts[i][2])
        .collect();
    let face_front_z = if head_zs.len() >= 6 {
        percentile_f64(&mut head_zs, 92.0)
    } else {
        head_z + 0.06 * char_h
    };

    let mut sp_knots = [
        (j_arr[0][1], j_arr[0][2]),
        (j_arr[2][1], j_arr[2][2]),
        (neck_y, j_arr[4][2]),
        (head_y, head_z),
    ];
    sp_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sp_y = [sp_knots[0].0, sp_knots[1].0, sp_knots[2].0, sp_knots[3].0];
    let sp_z = [sp_knots[0].1, sp_knots[1].1, sp_knots[2].1, sp_knots[3].1];

    let mut rigid_shield = vec![false; n];
    for i in 0..n {
        let [x, y, z] = verts[i];
        let dx = (x - cx).abs();
        let d_arms = [7usize, 8, 9, 11, 12, 13]
            .iter()
            .map(|&b| d_euc[i][b])
            .fold(f64::INFINITY, f64::min);
        let not_arm = dx <= 0.21 * char_h && d_arms > 0.055 * char_h;
        let spine_z = interp1(y, &sp_y, &sp_z);

        // 2a. Back hair
        let back_upper = not_arm && y >= spine2_y - 0.02 * char_h && y <= head_y + 0.045 * char_h && z < spine_z - 0.032 * char_h;
        let back_lower = not_arm && y >= hips_y + 0.03 * char_h && y < spine2_y - 0.02 * char_h && z < spine_z - 0.065 * char_h;
        if back_upper || back_lower {
            let t_drop = ((head_y + 0.04 * char_h - y) / (0.28 * char_h)).clamp(0.0, 1.0);
            let depth_back = ((spine_z - 0.025 * char_h - z) / (0.06 * char_h)).clamp(0.25, 1.0);
            let fb = t_drop.powf(1.1) * depth_back * 0.88;
            flex[i] = flex[i].max(fb);
            sway[i] = sway[i].max(0.75 * fb);
            phase[i] = if x >= cx { 0.12 } else { 0.62 };
        }

        // 2b. Side locks
        if not_arm
            && y >= spine2_y - 0.03 * char_h
            && y <= head_y + 0.03 * char_h
            && dx >= 0.078 * char_h
            && dx <= 0.185 * char_h
            && z < face_front_z - 0.022 * char_h
        {
            let ts = ((head_y + 0.03 * char_h - y) / (0.19 * char_h)).clamp(0.0, 1.0);
            let fs = ts.powf(1.15) * 0.68;
            flex[i] = flex[i].max(fs);
            sway[i] = sway[i].max(0.72 * fs);
            phase[i] = if x >= cx { 0.20 } else { 0.70 };
        }

        // 2c. Crown ears / ahoge
        if max_y > skull_top_y + 0.012 * char_h {
            let ear_base = skull_top_y - 0.012 * char_h;
            if not_arm && y > ear_base {
                let te = ((y - ear_base) / (0.025 * char_h).max(max_y - ear_base)).clamp(0.0, 1.0);
                let fe = te.powf(1.35) * 0.56;
                flex[i] = flex[i].max(fe);
                sway[i] = sway[i].max(0.68 * fe);
                phase[i] = if x >= cx { 0.05 } else { 0.55 };
            }
        }

        // 3. Flared skirt / coat hem
        let d_legs = d_euc[i][14].min(d_euc[i][15]).min(d_euc[i][18]).min(d_euc[i][19]);
        if !tail_mask[i]
            && d_arms > 0.06 * char_h
            && y >= knee_y - 0.04 * char_h
            && y <= hips_y + 0.01 * char_h
            && d_legs > 0.078 * char_h
        {
            let flare = ((d_legs - 0.078 * char_h) / (0.065 * char_h)).clamp(0.0, 1.0);
            let drop_hem = ((hips_y + 0.01 * char_h - y) / (0.08 * char_h).max(hips_y - knee_y + 0.03 * char_h))
                .clamp(0.0, 1.0);
            let fk = flare * drop_hem.powf(1.1) * 0.56;
            flex[i] = flex[i].max(fk);
            sway[i] = sway[i].max(0.65 * fk);
            phase[i] = ((z - j_arr[0][2]).atan2(x - cx) / (2.0 * std::f64::consts::PI)).rem_euclid(1.0);
        }

        // Strict rigid shield (front face/chest, hands, feet)
        let face_shield = y >= spine2_y && y <= skull_top_y - 0.008 * char_h && dx <= 0.086 * char_h && z >= head_z - 0.005 * char_h;
        let d_hand = d_euc[i][8].min(d_euc[i][9]).min(d_euc[i][12]).min(d_euc[i][13]);
        let hand_foot_shield = d_hand < 0.055 * char_h || y < min_y + 0.11 * char_h;
        if face_shield || hand_foot_shield {
            rigid_shield[i] = true;
            flex[i] = 0.0;
            sway[i] = 0.0;
        }
    }

    // 2 passes of topological edge smoothing
    if graph_has_edges(&adj) {
        let mut nf = vec![0.0f64; n];
        let mut ns = vec![0.0f64; n];
        for _ in 0..2 {
            for i in 0..n {
                if rigid_shield[i] {
                    nf[i] = 0.0;
                    ns[i] = 0.0;
                } else if !adj[i].is_empty() {
                    let inv = 1.0 / adj[i].len() as f64;
                    let sf: f64 = adj[i].iter().map(|&(u, _)| flex[u]).sum();
                    let ss: f64 = adj[i].iter().map(|&(u, _)| sway[u]).sum();
                    nf[i] = 0.55 * flex[i] + 0.45 * sf * inv;
                    ns[i] = 0.55 * sway[i] + 0.45 * ss * inv;
                } else {
                    nf[i] = flex[i];
                    ns[i] = sway[i];
                }
            }
            std::mem::swap(&mut flex, &mut nf);
            std::mem::swap(&mut sway, &mut ns);
        }
    }

    let gain = (intensity as f64).clamp(0.0, 2.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut fx = (flex[i] * gain).clamp(0.0, 1.0) as f32;
        let mut sy = (sway[i] * gain).clamp(0.0, 1.0) as f32;
        let ph = phase[i].clamp(0.0, 1.0) as f32;
        if fx < 0.015 {
            fx = 0.0;
            sy = 0.0;
        }
        out.push([fx, sy, ph]);
    }
    out
}

// =========================================================================
// Low-Level GLB Parsing, World-Transform Baking, Clean Re-Rigging & Patching
// =========================================================================

pub fn parse_glb_chunks(raw: &[u8]) -> Result<(Value, Vec<u8>), String> {
    if raw.len() < 20 || &raw[0..4] != b"glTF" {
        return Err("Not a valid GLB file.".into());
    }
    let j_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    if &raw[16..20] != b"JSON" || 20 + j_len > raw.len() {
        return Err("Corrupt GLB JSON chunk.".into());
    }
    let gltf: Value =
        serde_json::from_slice(&raw[20..20 + j_len]).map_err(|e| format!("GLB JSON: {}", e))?;
    let b_off = 20 + j_len;
    let bin = if b_off + 8 <= raw.len() && &raw[b_off + 4..b_off + 8] == b"BIN\0" {
        let b_len = u32::from_le_bytes(raw[b_off..b_off + 4].try_into().unwrap()) as usize;
        let end = (b_off + 8 + b_len).min(raw.len());
        raw[b_off + 8..end].to_vec()
    } else {
        Vec::new()
    };
    Ok((gltf, bin))
}

pub fn encode_glb_chunks(gltf: &mut Value, bin: &mut Vec<u8>) -> Result<Vec<u8>, String> {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    if gltf.get("buffers").and_then(|b| b.as_array()).map(|a| a.is_empty()).unwrap_or(true) {
        gltf["buffers"] = json!([{"byteLength": bin.len()}]);
    } else {
        gltf["buffers"][0]["byteLength"] = json!(bin.len());
    }
    let mut json_bytes = serde_json::to_vec(gltf).map_err(|e| format!("encode gltf: {}", e))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    Ok(out)
}

fn ensure_array<'a>(gltf: &'a mut Value, key: &str) -> &'a mut Vec<Value> {
    if !gltf.get(key).map(|v| v.is_array()).unwrap_or(false) {
        gltf[key] = json!([]);
    }
    gltf[key].as_array_mut().unwrap()
}

fn append_bin_aligned(bin: &mut Vec<u8>, bytes: &[u8]) -> usize {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let off = bin.len();
    bin.extend_from_slice(bytes);
    off
}

pub fn append_f32_accessor(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    data: &[f32],
    acc_type: &str,
    comps: usize,
    target: Option<u32>,
    with_minmax: bool,
) -> usize {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let off = append_bin_aligned(bin, &raw);
    let bvs = ensure_array(gltf, "bufferViews");
    let bv_idx = bvs.len();
    let mut bv = json!({"buffer": 0, "byteOffset": off, "byteLength": raw.len()});
    if let Some(t) = target {
        bv["target"] = json!(t);
    }
    bvs.push(bv);
    let count = data.len() / comps;
    let mut acc = json!({
        "bufferView": bv_idx,
        "componentType": 5126,
        "count": count,
        "type": acc_type,
    });
    if with_minmax && count > 0 {
        let mut mn = vec![f32::INFINITY; comps];
        let mut mx = vec![f32::NEG_INFINITY; comps];
        for c in data.chunks_exact(comps) {
            for k in 0..comps {
                mn[k] = mn[k].min(c[k]);
                mx[k] = mx[k].max(c[k]);
            }
        }
        acc["min"] = json!(mn);
        acc["max"] = json!(mx);
    }
    let accs = ensure_array(gltf, "accessors");
    let acc_idx = accs.len();
    accs.push(acc);
    acc_idx
}

pub fn append_u16_vec4_accessor(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    data: &[[u16; 4]],
) -> usize {
    let mut raw = Vec::with_capacity(data.len() * 8);
    for q in data {
        for &v in q {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let off = append_bin_aligned(bin, &raw);
    let bvs = ensure_array(gltf, "bufferViews");
    let bv_idx = bvs.len();
    bvs.push(json!({
        "buffer": 0,
        "byteOffset": off,
        "byteLength": raw.len(),
        "target": 34962,
    }));
    let accs = ensure_array(gltf, "accessors");
    let acc_idx = accs.len();
    accs.push(json!({
        "bufferView": bv_idx,
        "componentType": 5123,
        "count": data.len(),
        "type": "VEC4",
    }));
    acc_idx
}

pub fn read_accessor_f32(
    gltf: &Value,
    bin: &[u8],
    acc_idx: usize,
) -> Result<(Vec<f32>, usize, usize), String> {
    let layout = crate::glb_io::accessor_layout(gltf, bin.len(), acc_idx, None)?;
    let (count, comps, csize, comp) = (layout.count, layout.components, layout.component_size, layout.component_type);
    let normalized = layout.normalized;
    let mut out = Vec::new();
    out.try_reserve_exact(count * comps).map_err(|_| "accessor is too large")?;
    for i in 0..count {
        let row = layout.start + i * layout.stride;
        for c in 0..comps {
            let o = row + c * csize;
            let v = match comp {
                5126 => f32::from_le_bytes(bin[o..o + 4].try_into().unwrap()),
                5125 => u32::from_le_bytes(bin[o..o + 4].try_into().unwrap()) as f32,
                5123 => {
                    let r = u16::from_le_bytes(bin[o..o + 2].try_into().unwrap()) as f32;
                    if normalized { r / 65535.0 } else { r }
                }
                5122 => {
                    let r = i16::from_le_bytes(bin[o..o + 2].try_into().unwrap()) as f32;
                    if normalized { (r / 32767.0).max(-1.0) } else { r }
                }
                5121 => {
                    let r = bin[o] as f32;
                    if normalized { r / 255.0 } else { r }
                }
                5120 => {
                    let r = (bin[o] as i8) as f32;
                    if normalized { (r / 127.0).max(-1.0) } else { r }
                }
                _ => 0.0,
            };
            out.push(v);
        }
    }
    Ok((out, count, comps))
}

pub fn read_accessor_u32(
    gltf: &Value,
    bin: &[u8],
    acc_idx: usize,
) -> Result<(Vec<u32>, usize, usize), String> {
    let layout = crate::glb_io::accessor_layout(gltf, bin.len(), acc_idx, None)?;
    let (count, comps, csize, comp) = (layout.count, layout.components, layout.component_size, layout.component_type);
    if !matches!(comp, 5121 | 5123 | 5125) {
        return Err(format!("unsupported uint componentType {}", comp));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count * comps).map_err(|_| "accessor is too large")?;
    for i in 0..count {
        let row = layout.start + i * layout.stride;
        for c in 0..comps {
            let o = row + c * csize;
            let v = match comp {
                5125 => u32::from_le_bytes(bin[o..o + 4].try_into().unwrap()),
                5123 => u16::from_le_bytes(bin[o..o + 2].try_into().unwrap()) as u32,
                5121 => bin[o] as u32,
                _ => 0,
            };
            out.push(v);
        }
    }
    Ok((out, count, comps))
}

pub fn read_primitive_triangles(
    gltf: &Value,
    bin: &[u8],
    prim: &Value,
    n_verts: usize,
) -> Vec<[usize; 3]> {
    if let Some(idx_acc) = prim["indices"].as_u64() {
        if let Ok((idx, _, _)) = read_accessor_u32(gltf, bin, idx_acc as usize) {
            return idx
                .chunks_exact(3)
                .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
                .collect();
        }
    }
    (0..(n_verts / 3))
        .map(|t| [t * 3, t * 3 + 1, t * 3 + 2])
        .collect()
}

/// Scene-graph DFS order of `(mesh_idx, prim_idx)` matching Three.js traverse & `pixelpost._glb_ordered_primitives`.
pub fn scene_dfs_prim_refs(gltf: &Value) -> (Vec<(usize, usize)>, Vec<usize>) {
    let nodes = gltf["nodes"].as_array().map(|v| v.as_slice()).unwrap_or(&[]);
    let n_meshes = gltf["meshes"].as_array().map(|v| v.len()).unwrap_or(0);
    let mut ordered_meshes = Vec::new();
    let mut mesh_nodes = Vec::new();
    let mut visited = vec![false; nodes.len()];

    fn visit(
        ni: usize,
        nodes: &[Value],
        n_meshes: usize,
        visited: &mut [bool],
        ordered_meshes: &mut Vec<usize>,
        mesh_nodes: &mut Vec<usize>,
    ) {
        if ni >= nodes.len() || visited[ni] {
            return;
        }
        visited[ni] = true;
        if let Some(mi) = nodes[ni]["mesh"].as_u64().map(|v| v as usize) {
            if mi < n_meshes {
                ordered_meshes.push(mi);
                mesh_nodes.push(ni);
            }
        }
        if let Some(chs) = nodes[ni]["children"].as_array() {
            for ch in chs {
                if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                    visit(ci, nodes, n_meshes, visited, ordered_meshes, mesh_nodes);
                }
            }
        }
    }

    if let Some(scenes) = gltf["scenes"].as_array() {
        if !scenes.is_empty() {
            let si = gltf["scene"].as_u64().map(|v| v as usize).filter(|&i| i < scenes.len()).unwrap_or(0);
            if let Some(roots) = scenes[si]["nodes"].as_array() {
                for r in roots {
                    if let Some(ni) = r.as_u64().map(|v| v as usize) {
                        visit(ni, nodes, n_meshes, &mut visited, &mut ordered_meshes, &mut mesh_nodes);
                    }
                }
            }
        }
    }

    let seen: HashSet<usize> = ordered_meshes.iter().copied().collect();
    for mi in 0..n_meshes {
        if !seen.contains(&mi) {
            ordered_meshes.push(mi);
        }
    }

    let mut prim_refs = Vec::new();
    if let Some(meshes) = gltf["meshes"].as_array() {
        for mi in ordered_meshes {
            if let Some(prims) = meshes[mi]["primitives"].as_array() {
                for (pi, p) in prims.iter().enumerate() {
                    if p["attributes"]["POSITION"].as_u64().is_some() {
                        prim_refs.push((mi, pi));
                    }
                }
            }
        }
    }
    (prim_refs, mesh_nodes)
}

// --- 4x4 row-major matrix helpers for node world transforms ---

type Mat4 = [[f64; 4]; 4];

fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn mat4_is_identity(m: &Mat4) -> bool {
    let id = mat4_identity();
    for r in 0..4 {
        for c in 0..4 {
            if (m[r][c] - id[r][c]).abs() > 1e-6 {
                return false;
            }
        }
    }
    true
}

fn mat3_inv_transpose(m: &Mat4) -> [[f64; 3]; 3] {
    let a = m[0][0]; let b = m[0][1]; let c = m[0][2];
    let d = m[1][0]; let e = m[1][1]; let f = m[1][2];
    let g = m[2][0]; let h = m[2][1]; let k = m[2][2];
    let c00 = e * k - f * h;
    let c01 = -(d * k - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * k - c * h);
    let c11 = a * k - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / det;
    // Inverse-transpose is cofactor matrix / det
    [
        [c00 * inv, c01 * inv, c02 * inv],
        [c10 * inv, c11 * inv, c12 * inv],
        [c20 * inv, c21 * inv, c22 * inv],
    ]
}

fn node_local_matrix(node: &Value) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_array()) {
        if m.len() == 16 {
            let mut out = [[0.0f64; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    out[r][c] = m[c * 4 + r].as_f64().unwrap_or(0.0);
                }
            }
            return out;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)])
        .unwrap_or([0.0; 3]);
    let q = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0), a[3].as_f64().unwrap_or(1.0)])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(1.0), a[1].as_f64().unwrap_or(1.0), a[2].as_f64().unwrap_or(1.0)])
        .unwrap_or([1.0; 3]);

    let [x, y, z, w] = q;
    let rot: Mat4 = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), 0.0],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), 0.0],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let scale_m: Mat4 = [
        [s[0], 0.0, 0.0, 0.0],
        [0.0, s[1], 0.0, 0.0],
        [0.0, 0.0, s[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut trans_m = mat4_identity();
    trans_m[0][3] = t[0];
    trans_m[1][3] = t[1];
    trans_m[2][3] = t[2];
    mat4_mul(&trans_m, &mat4_mul(&rot, &scale_m))
}

fn compute_world_matrices(gltf: &Value) -> Vec<Mat4> {
    let nodes = gltf["nodes"].as_array().map(|v| v.as_slice()).unwrap_or(&[]);
    let n = nodes.len();
    let mut parents = vec![None::<usize>; n];
    for (pi, nd) in nodes.iter().enumerate() {
        if let Some(chs) = nd["children"].as_array() {
            for ch in chs {
                if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                    if ci < n {
                        parents[ci] = Some(pi);
                    }
                }
            }
        }
    }
    let mut world: Vec<Option<Mat4>> = vec![None; n];
    fn get_w(i: usize, nodes: &[Value], parents: &[Option<usize>], world: &mut [Option<Mat4>], depth: usize) -> Mat4 {
        if let Some(m) = world[i] {
            return m;
        }
        let local = node_local_matrix(&nodes[i]);
        let w = if depth < nodes.len() {
            if let Some(p) = parents[i] {
                let pw = get_w(p, nodes, parents, world, depth + 1);
                mat4_mul(&pw, &local)
            } else {
                local
            }
        } else {
            local
        };
        world[i] = Some(w);
        w
    }
    for i in 0..n {
        get_w(i, nodes, &parents, &mut world, 0);
    }
    world.into_iter().map(|m| m.unwrap_or_else(mat4_identity)).collect()
}

fn bake_mesh_nodes_world_transforms(gltf: &mut Value, bin: &mut Vec<u8>) {
    let world_mats = compute_world_matrices(gltf);
    let mut mesh_to_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    if let Some(nodes) = gltf["nodes"].as_array() {
        for (ni, nd) in nodes.iter().enumerate() {
            if let Some(mi) = nd["mesh"].as_u64().map(|v| v as usize) {
                mesh_to_nodes.entry(mi).or_default().push(ni);
            }
        }
    }

    for (mesh_idx, node_indices) in mesh_to_nodes {
        let m_world = world_mats[node_indices[0]];
        if !mat4_is_identity(&m_world) {
            let rot_inv_t = mat3_inv_transpose(&m_world);
            let prim_count = gltf["meshes"][mesh_idx]["primitives"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            let mut remapped: HashMap<usize, usize> = HashMap::new();
            for pi in 0..prim_count {
                let pos_acc = gltf["meshes"][mesh_idx]["primitives"][pi]["attributes"]["POSITION"].as_u64().map(|v| v as usize);
                if let Some(pa) = pos_acc {
                    let new_acc = if let Some(&existing) = remapped.get(&pa) {
                        existing
                    } else if let Ok((raw, cnt, 3)) = read_accessor_f32(gltf, bin, pa) {
                        let mut out = Vec::with_capacity(cnt * 3);
                        for c in raw.chunks_exact(3) {
                            let (x, y, z) = (c[0] as f64, c[1] as f64, c[2] as f64);
                            out.push((m_world[0][0] * x + m_world[0][1] * y + m_world[0][2] * z + m_world[0][3]) as f32);
                            out.push((m_world[1][0] * x + m_world[1][1] * y + m_world[1][2] * z + m_world[1][3]) as f32);
                            out.push((m_world[2][0] * x + m_world[2][1] * y + m_world[2][2] * z + m_world[2][3]) as f32);
                        }
                        let na = append_f32_accessor(gltf, bin, &out, "VEC3", 3, Some(34962), true);
                        remapped.insert(pa, na);
                        na
                    } else {
                        pa
                    };
                    gltf["meshes"][mesh_idx]["primitives"][pi]["attributes"]["POSITION"] = json!(new_acc);
                }

                let nrm_acc = gltf["meshes"][mesh_idx]["primitives"][pi]["attributes"]["NORMAL"].as_u64().map(|v| v as usize);
                if let Some(na_old) = nrm_acc {
                    let new_acc = if let Some(&existing) = remapped.get(&na_old) {
                        existing
                    } else if let Ok((raw, cnt, 3)) = read_accessor_f32(gltf, bin, na_old) {
                        let mut out = Vec::with_capacity(cnt * 3);
                        for c in raw.chunks_exact(3) {
                            let (x, y, z) = (c[0] as f64, c[1] as f64, c[2] as f64);
                            let nx = rot_inv_t[0][0] * x + rot_inv_t[0][1] * y + rot_inv_t[0][2] * z;
                            let ny = rot_inv_t[1][0] * x + rot_inv_t[1][1] * y + rot_inv_t[1][2] * z;
                            let nz = rot_inv_t[2][0] * x + rot_inv_t[2][1] * y + rot_inv_t[2][2] * z;
                            let l = (nx * nx + ny * ny + nz * nz).sqrt();
                            let inv = if l > 1e-12 { 1.0 / l } else { 1.0 };
                            out.push((nx * inv) as f32);
                            out.push((ny * inv) as f32);
                            out.push((nz * inv) as f32);
                        }
                        let na = append_f32_accessor(gltf, bin, &out, "VEC3", 3, Some(34962), false);
                        remapped.insert(na_old, na);
                        na
                    } else {
                        na_old
                    };
                    gltf["meshes"][mesh_idx]["primitives"][pi]["attributes"]["NORMAL"] = json!(new_acc);
                }
            }
        }
        if let Some(nodes) = gltf["nodes"].as_array_mut() {
            for ni in node_indices {
                if let Some(obj) = nodes.get_mut(ni).and_then(|v| v.as_object_mut()) {
                    obj.remove("matrix");
                    obj.remove("translation");
                    obj.remove("rotation");
                    obj.remove("scale");
                }
            }
        }
    }
}

/// Remove orphaned joint-only skeleton nodes from previous skins so re-rigging never leaks nodes.
fn prune_previous_skin_nodes(gltf: &mut Value) {
    let mut old_joints = HashSet::<usize>::new();
    if let Some(skins) = gltf["skins"].as_array() {
        for sk in skins {
            if let Some(js) = sk["joints"].as_array() {
                for j in js {
                    if let Some(idx) = j.as_u64() {
                        old_joints.insert(idx as usize);
                    }
                }
            }
            if let Some(root) = sk["skeleton"].as_u64() {
                old_joints.insert(root as usize);
            }
        }
    }
    if old_joints.is_empty() {
        return;
    }
    let Some(nodes) = gltf["nodes"].as_array() else {
        return;
    };
    let n = nodes.len();
    // Only prune nodes that are old joints AND have no mesh/camera/non-joint descendants
    let mut keep = vec![true; n];
    for &ji in &old_joints {
        if ji < n && nodes[ji].get("mesh").is_none() && nodes[ji].get("camera").is_none() {
            keep[ji] = false;
        }
    }
    // If any kept node is a child of a pruned node, keep its ancestor too
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            if !keep[i] {
                if let Some(chs) = nodes[i]["children"].as_array() {
                    if chs.iter().any(|c| c.as_u64().map(|ci| (ci as usize) < n && keep[ci as usize]).unwrap_or(false)) {
                        keep[i] = true;
                        changed = true;
                    }
                }
            }
        }
    }
    if keep.iter().all(|&k| k) {
        return;
    }
    let mut remap = vec![None::<usize>; n];
    let mut new_nodes = Vec::new();
    for i in 0..n {
        if keep[i] {
            remap[i] = Some(new_nodes.len());
            new_nodes.push(nodes[i].clone());
        }
    }
    for nd in &mut new_nodes {
        let filtered_opt = nd.get("children").and_then(|v| v.as_array()).map(|chs| {
            chs.iter()
                .filter_map(|c| c.as_u64().and_then(|ci| remap.get(ci as usize).and_then(|r| *r)))
                .map(|ni| json!(ni))
                .collect::<Vec<Value>>()
        });
        if let Some(filtered) = filtered_opt {
            if let Some(obj) = nd.as_object_mut() {
                if filtered.is_empty() {
                    obj.remove("children");
                } else {
                    obj.insert("children".into(), Value::Array(filtered));
                }
            }
        }
    }
    gltf["nodes"] = Value::Array(new_nodes);
    if let Some(scenes) = gltf["scenes"].as_array_mut() {
        for sc in scenes {
            if let Some(s_nodes) = sc.get_mut("nodes").and_then(|v| v.as_array_mut()) {
                *s_nodes = s_nodes
                    .iter()
                    .filter_map(|c| c.as_u64().and_then(|ci| remap.get(ci as usize).and_then(|r| *r)))
                    .map(|ni| json!(ni))
                    .collect();
            }
        }
    }
}



fn add_animation_clip(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    name: &str,
    times: &[f32],
    rot_nodes: &[(usize, Vec<[f32; 4]>)],
    trans_nodes: &[(usize, Vec<[f32; 3]>)],
) {
    add_animation_clip_interp(gltf, bin, name, times, rot_nodes, trans_nodes, &[], "LINEAR");
}

fn quat_mul_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

pub fn add_animation_clip_interp(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    name: &str,
    times: &[f32],
    rot_nodes: &[(usize, Vec<[f32; 4]>)],
    trans_nodes: &[(usize, Vec<[f32; 3]>)],
    scale_nodes: &[(usize, Vec<[f32; 3]>)],
    interpolation: &str,
) {
    let t_acc = append_f32_accessor(gltf, bin, times, "SCALAR", 1, None, true);
    let mut samplers = Vec::new();
    let mut channels = Vec::new();

    for (node_idx, quats) in rot_nodes {
        let flat: Vec<f32> = quats.iter().flat_map(|q| q.iter().copied()).collect();
        let q_acc = append_f32_accessor(gltf, bin, &flat, "VEC4", 4, None, false);
        let s_idx = samplers.len();
        samplers.push(json!({"input": t_acc, "output": q_acc, "interpolation": interpolation}));
        channels.push(json!({"sampler": s_idx, "target": {"node": node_idx, "path": "rotation"}}));
    }
    for (node_idx, trans) in trans_nodes {
        let flat: Vec<f32> = trans.iter().flat_map(|t| t.iter().copied()).collect();
        let tr_acc = append_f32_accessor(gltf, bin, &flat, "VEC3", 3, None, false);
        let s_idx = samplers.len();
        samplers.push(json!({"input": t_acc, "output": tr_acc, "interpolation": interpolation}));
        channels.push(json!({"sampler": s_idx, "target": {"node": node_idx, "path": "translation"}}));
    }
    for (node_idx, scales) in scale_nodes {
        let flat: Vec<f32> = scales.iter().flat_map(|s| s.iter().copied()).collect();
        let sc_acc = append_f32_accessor(gltf, bin, &flat, "VEC3", 3, None, false);
        let s_idx = samplers.len();
        samplers.push(json!({"input": t_acc, "output": sc_acc, "interpolation": interpolation}));
        channels.push(json!({"sampler": s_idx, "target": {"node": node_idx, "path": "scale"}}));
    }
    ensure_array(gltf, "animations").push(json!({
        "name": name,
        "channels": channels,
        "samplers": samplers,
    }));
}

/// Embed unified clips into any rigged or node-hierarchy GLB, supporting both `LINEAR` and
/// stepped-FPS `STEP` samplers. In `local_delta` space (default), `r` is composed as
/// `q_rest * q_delta`, `t`/`root` as `t_rest + t_delta`, and `s` as `s_rest * s_delta`.
pub fn embed_unified_clips_in_glb(
    glb_bytes: &[u8],
    clips: &[anim3d::UnifiedClip],
    replace: bool,
) -> Result<(Vec<u8>, Vec<String>), String> {
    let (mut gltf, mut bin) = parse_glb_chunks(glb_bytes)?;
    if replace {
        gltf["animations"] = json!([]);
    }

    // Build node lookup maps (exact, bare without mixamorig:, lowercase) and rest TRS.
    let mut exact_map: HashMap<String, usize> = HashMap::new();
    let mut bare_map: HashMap<String, usize> = HashMap::new();
    let mut lower_map: HashMap<String, usize> = HashMap::new();
    let mut rest_trans: Vec<[f32; 3]> = Vec::new();
    let mut rest_rot: Vec<[f32; 4]> = Vec::new();
    let mut rest_scale: Vec<[f32; 3]> = Vec::new();
    if let Some(nodes) = gltf["nodes"].as_array() {
        rest_trans.resize(nodes.len(), [0.0, 0.0, 0.0]);
        rest_rot.resize(nodes.len(), [0.0, 0.0, 0.0, 1.0]);
        rest_scale.resize(nodes.len(), [1.0, 1.0, 1.0]);
        for (ni, nd) in nodes.iter().enumerate() {
            if let Some(arr) = nd["translation"].as_array() {
                if arr.len() >= 3 {
                    rest_trans[ni] = [
                        arr[0].as_f64().unwrap_or(0.0) as f32,
                        arr[1].as_f64().unwrap_or(0.0) as f32,
                        arr[2].as_f64().unwrap_or(0.0) as f32,
                    ];
                }
            }
            if let Some(arr) = nd["rotation"].as_array() {
                if arr.len() >= 4 {
                    rest_rot[ni] = [
                        arr[0].as_f64().unwrap_or(0.0) as f32,
                        arr[1].as_f64().unwrap_or(0.0) as f32,
                        arr[2].as_f64().unwrap_or(0.0) as f32,
                        arr[3].as_f64().unwrap_or(1.0) as f32,
                    ];
                }
            }
            if let Some(arr) = nd["scale"].as_array() {
                if arr.len() >= 3 {
                    rest_scale[ni] = [
                        arr[0].as_f64().unwrap_or(1.0) as f32,
                        arr[1].as_f64().unwrap_or(1.0) as f32,
                        arr[2].as_f64().unwrap_or(1.0) as f32,
                    ];
                }
            }
            if let Some(nm) = nd["name"].as_str() {
                exact_map.entry(nm.to_string()).or_insert(ni);
                let bare = nm.strip_prefix("mixamorig:").unwrap_or(nm);
                bare_map.entry(bare.to_string()).or_insert(ni);
                lower_map.entry(bare.to_lowercase()).or_insert(ni);
            }
        }
    }

    // Resolve skeleton root node (skin.skeleton -> skin.joints[0] -> "Root" -> node 0)
    let root_node: Option<usize> = gltf["skins"]
        .as_array()
        .and_then(|s| s.first())
        .and_then(|sk| {
            sk["skeleton"]
                .as_u64()
                .map(|v| v as usize)
                .or_else(|| {
                    sk["joints"]
                        .as_array()
                        .and_then(|j| j.first())
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                })
        })
        .or_else(|| exact_map.get("Root").copied())
        .or_else(|| lower_map.get("root").copied());

    let resolve_node = |jname: &str| -> Option<usize> {
        exact_map
            .get(jname)
            .copied()
            .or_else(|| {
                let bare = jname.strip_prefix("mixamorig:").unwrap_or(jname);
                bare_map
                    .get(bare)
                    .copied()
                    .or_else(|| lower_map.get(&bare.to_lowercase()).copied())
            })
    };

    let incoming_names: HashSet<String> = clips
        .iter()
        .map(|c| if c.name.is_empty() { c.id.clone() } else { c.name.clone() })
        .filter(|n| !n.is_empty())
        .collect();
    if !replace && !incoming_names.is_empty() {
        if let Some(arr) = gltf["animations"].as_array_mut() {
            arr.retain(|a| {
                a["name"]
                    .as_str()
                    .map_or(true, |nm| !incoming_names.contains(nm))
            });
        }
    }

    let mut seen: HashSet<String> = HashSet::new();
    if let Some(existing) = gltf["animations"].as_array() {
        for a in existing {
            if let Some(nm) = a["name"].as_str() {
                seen.insert(nm.to_string());
            }
        }
    }

    let mut anim_names: Vec<String> = seen.iter().cloned().collect();
    for clip in clips {
        let cname = if clip.name.is_empty() {
            clip.id.clone()
        } else {
            clip.name.clone()
        };
        if cname.is_empty() || !seen.insert(cname.clone()) {
            continue;
        }
        let (times, joints, root, is_stepped) = anim3d::sample_unified_clip(clip);
        if times.len() < 2 {
            continue;
        }
        let interp = if is_stepped { "STEP" } else { "LINEAR" };
        let is_delta = clip.space.is_empty() || clip.space == "local_delta";
        let mut rot_nodes: Vec<(usize, Vec<[f32; 4]>)> = Vec::new();
        let mut trans_nodes: Vec<(usize, Vec<[f32; 3]>)> = Vec::new();
        let mut scale_nodes: Vec<(usize, Vec<[f32; 3]>)> = Vec::new();
        let mut root_has_trans = false;

        for (jname, tr) in joints {
            let Some(ni) = resolve_node(&jname) else {
                continue;
            };
            if tr.r.len() == times.len() {
                let rq = rest_rot.get(ni).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let out_r: Vec<[f32; 4]> = if is_delta {
                    tr.r.iter().map(|&dq| quat_mul_f32(rq, dq)).collect()
                } else {
                    tr.r
                };
                rot_nodes.push((ni, out_r));
            }
            if let Some(ts) = tr.t {
                if ts.len() == times.len() {
                    let base = rest_trans.get(ni).copied().unwrap_or([0.0, 0.0, 0.0]);
                    let abs_t: Vec<[f32; 3]> = ts
                        .iter()
                        .map(|d| [base[0] + d[0], base[1] + d[1], base[2] + d[2]])
                        .collect();
                    if Some(ni) == root_node {
                        root_has_trans = true;
                    }
                    trans_nodes.push((ni, abs_t));
                }
            }
            if let Some(ss) = tr.s {
                if ss.len() == times.len() {
                    let bs = rest_scale.get(ni).copied().unwrap_or([1.0, 1.0, 1.0]);
                    let abs_s: Vec<[f32; 3]> = ss
                        .iter()
                        .map(|d| [bs[0] * d[0], bs[1] * d[1], bs[2] * d[2]])
                        .collect();
                    scale_nodes.push((ni, abs_s));
                }
            }
        }
        if !root_has_trans {
            if let (Some(rn), Some(rtrack)) = (root_node, root) {
                if rtrack.len() == times.len() {
                    let base = rest_trans.get(rn).copied().unwrap_or([0.0, 0.0, 0.0]);
                    let abs_r: Vec<[f32; 3]> = rtrack
                        .iter()
                        .map(|d| [base[0] + d[0], base[1] + d[1], base[2] + d[2]])
                        .collect();
                    trans_nodes.push((rn, abs_r));
                }
            }
        }
        if rot_nodes.is_empty() && trans_nodes.is_empty() && scale_nodes.is_empty() {
            continue;
        }
        add_animation_clip_interp(&mut gltf, &mut bin, &cname, &times, &rot_nodes, &trans_nodes, &scale_nodes, interp);
        anim_names.push(cname);
    }

    let out = encode_glb_chunks(&mut gltf, &mut bin)?;
    Ok((out, anim_names))
}

// =========================================================================
// Public GLB Rigging, Joint Detection & Auto-Wiggle APIs
// =========================================================================

pub(crate) fn load_glb_for_rig(
    glb_bytes: &[u8],
    preset: &str,
) -> Result<(Value, Vec<u8>, Vec<[f32; 3]>, Vec<[usize; 3]>, Vec<((usize, usize), usize, usize)>), String> {
    if !RIG_PRESETS.contains(&preset) {
        return Err(format!("Unknown rig preset '{}'; expected one of {:?}", preset, RIG_PRESETS));
    }
    let (mut gltf, mut bin) = parse_glb_chunks(glb_bytes)?;
    if gltf["meshes"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
        return Err("GLB contains no meshes to rig.".into());
    }
    bake_mesh_nodes_world_transforms(&mut gltf, &mut bin);

    let (prim_refs, _) = scene_dfs_prim_refs(&gltf);
    let mut all_verts: Vec<[f32; 3]> = Vec::new();
    let mut all_faces: Vec<[usize; 3]> = Vec::new();
    let mut prim_slices: Vec<((usize, usize), usize, usize)> = Vec::new();

    for (mi, pi) in prim_refs {
        let prim = &gltf["meshes"][mi]["primitives"][pi];
        let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let (raw_p, cnt, comps) = read_accessor_f32(&gltf, &bin, pos_acc)?;
        if comps < 3 || cnt == 0 {
            continue;
        }
        let v_off = all_verts.len();
        for k in 0..cnt {
            all_verts.push([raw_p[k * comps], raw_p[k * comps + 1], raw_p[k * comps + 2]]);
        }
        for f in read_primitive_triangles(&gltf, &bin, prim, cnt) {
            all_faces.push([f[0] + v_off, f[1] + v_off, f[2] + v_off]);
        }
        prim_slices.push(((mi, pi), v_off, all_verts.len()));
    }
    if all_verts.is_empty() {
        return Err("GLB meshes contain no vertex positions.".into());
    }
    Ok((gltf, bin, all_verts, all_faces, prim_slices))
}

pub struct SceneGeometry {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub primitive_layout: Vec<(usize, u64)>,
}

/// Flatten transformed geometry in scene order, retaining each primitive's length and mode.
pub fn scene_geometry(bytes: &[u8]) -> Result<SceneGeometry, String> {
    let (doc, _, positions, triangles, slices) = load_glb_for_rig(bytes, "free")?;
    let primitive_layout = slices.into_iter().map(|((mesh, primitive), start, end)| {
        let mode = doc["meshes"][mesh]["primitives"][primitive]["mode"].as_u64().unwrap_or(4);
        (end - start, mode)
    }).collect();
    Ok(SceneGeometry { positions, triangles, primitive_layout })
}

/// A learned binding in the prepared mesh's DFS vertex order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigBinding {
    pub bones: Vec<String>,
    pub parents: Vec<i32>,
    pub joint_positions: Vec<[f32; 3]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

pub fn prepare_rig_glb(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let (mut gltf, mut bin, _, _, _) = load_glb_for_rig(bytes, "free")?;
    prune_previous_skin_nodes(&mut gltf);
    gltf["skins"] = json!([]); gltf["animations"] = json!([]);
    encode_glb_chunks(&mut gltf, &mut bin)
}

pub fn read_rig_glb(bytes: &[u8]) -> Result<RigBinding, String> {
    let (gltf, _) = parse_glb_chunks(bytes)?;
    if gltf["skins"].as_array().map_or(0, |s| s.len()) != 1 {
        return Err("The model must contain one skeleton.".into());
    }
    let skin = super::weight_paint::read_skin(bytes)?;
    let worlds = compute_world_matrices(&gltf);
    let nodes = gltf["skins"][0]["joints"].as_array().ok_or("The rig has no joints.")?;
    let mut joint_positions = Vec::new();
    for node in nodes {
        let ni = node.as_u64().ok_or("Invalid joint index.")? as usize;
        let m = worlds.get(ni).ok_or("Joint index outside scene.")?;
        for r in 0..3 { for c in 0..3 {
            if (m[r][c] - if r == c { 1.0 } else { 0.0 }).abs() > 1e-5 {
                return Err("The rig must have identity bind rotations and scales.".into());
            }
        }}
        joint_positions.push([m[0][3] as f32, m[1][3] as f32, m[2][3] as f32]);
    }
    let mut joints = Vec::new();
    for row in skin.joints {
        let mut out = [0u16; 4];
        for i in 0..4 { out[i] = u16::try_from(row[i]).map_err(|_| "Invalid skin joint index.")?; }
        joints.push(out);
    }
    Ok(RigBinding { bones: skin.bones, parents: skin.parents, joint_positions, joints,
        weights: skin.weights.iter().map(|w| w.map(|x| x as f32)).collect() })
}

fn validate_binding(b: &RigBinding, vertices: &[[f32; 3]], preset: &str) -> Result<(), String> {
    let n = b.bones.len();
    if n == 0 || n > 256 || b.parents.len() != n || b.joint_positions.len() != n {
        return Err("The generated skeleton has invalid joint arrays.".into());
    }
    if b.parents[0] != -1 || b.parents.iter().enumerate().skip(1).any(|(i, &p)| p < 0 || p as usize >= i) {
        return Err("The skeleton must be one tree with parents before children.".into());
    }
    let unique: HashSet<&str> = b.bones.iter().map(String::as_str).collect();
    if unique.len() != n || b.bones.iter().any(|s| s.trim().is_empty()) || b.joint_positions.iter().flatten().any(|x| !x.is_finite()) {
        return Err("The skeleton has invalid names or positions.".into());
    }
    if preset == "mixamo_22" && (n != 22 || MIXAMO_22_SPEC.iter().enumerate().any(|(i, &(name, parent))| b.bones[i] != name || b.parents[i] != parent)) {
        return Err("Humanoid generation must return the Mixamo-22 hierarchy.".into());
    }
    if b.joints.len() != vertices.len() || b.weights.len() != vertices.len() {
        return Err("Generated weights do not match the mesh vertex count.".into());
    }
    for (j, w) in b.joints.iter().zip(&b.weights) {
        if j.iter().any(|&v| v as usize >= n) || w.iter().any(|&v| !v.is_finite() || v < 0.0) || (w.iter().sum::<f32>() - 1.0).abs() > 1e-4 {
            return Err("Generated weights contain invalid joint indices or influences.".into());
        }
    }
    Ok(())
}

pub(crate) fn active_wiggle_verts(weights: &[[f32; 3]]) -> usize {
    weights.iter().filter(|w| w[0] > 0.015).count()
}

/// Assemble a learned binding into the original GLB, preserving attributes and baking requested clips.
pub fn assemble_rig_glb(
    glb_bytes: &[u8],
    binding: &RigBinding,
    preset: &str,
    include_test_anims: bool,
    joint_overrides: Option<&Value>,
    selected_clips: Option<&[String]>,
    custom_clips: &[AnimClip],
    auto_seed_wiggle: bool,
) -> Result<(Vec<u8>, RigInfo), String> {
    let (mut gltf, mut bin, all_verts, all_faces, prim_slices) = load_glb_for_rig(glb_bytes, preset)?;

    // Cleanly remove old skins/animations & orphaned joint nodes when re-rigging.
    prune_previous_skin_nodes(&mut gltf);
    gltf["skins"] = json!([]);
    gltf["animations"] = json!([]);

    validate_binding(binding, &all_verts, preset)?;
    let auto_joints = binding.joint_positions.clone();
    let bone_names = binding.bones.clone(); let parents = binding.parents.clone();
    let (joints, has_overrides) = validate_and_apply_joint_overrides(&auto_joints, &bone_names, joint_overrides)?;
    let joints_0 = &binding.joints; let weights_0 = &binding.weights;

    // Preserve existing `_WIGGLE` attributes if present, else auto-seed if enabled.
    let has_existing_wiggle = prim_slices.iter().any(|&((mi, pi), _, _)| {
        gltf["meshes"][mi]["primitives"][pi]["attributes"]
            .get("_WIGGLE")
            .and_then(|v| v.as_u64())
            .is_some()
    });
    let seeded_wiggle = if !has_existing_wiggle && auto_seed_wiggle && preset == "mixamo_22" {
        Some(compute_auto_wiggle_weights(&all_verts, &all_faces, &joints, 1.0))
    } else {
        None
    };

    let mut wiggle_active_verts = 0usize;
    for &((mi, pi), s, e) in &prim_slices {
        let j_acc = append_u16_vec4_accessor(&mut gltf, &mut bin, &joints_0[s..e]);
        let flat_w: Vec<f32> = weights_0[s..e].iter().flat_map(|w| w.iter().copied()).collect();
        let w_acc = append_f32_accessor(&mut gltf, &mut bin, &flat_w, "VEC4", 4, Some(34962), false);

        let existing_wig = gltf["meshes"][mi]["primitives"][pi]["attributes"]
            .get("_WIGGLE")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let mut new_wig_acc = None;
        if let Some(wa) = existing_wig {
            if let Ok((raw, cnt, comps)) = read_accessor_f32(&gltf, &bin, wa) {
                if comps >= 1 {
                    for k in 0..cnt {
                        if raw[k * comps] > 0.015 {
                            wiggle_active_verts += 1;
                        }
                    }
                }
            }
        } else if let Some(ref sw) = seeded_wiggle {
            let slice = &sw[s..e];
            wiggle_active_verts += active_wiggle_verts(slice);
            let flat: Vec<f32> = slice.iter().flat_map(|w| w.iter().copied()).collect();
            new_wig_acc = Some(append_f32_accessor(&mut gltf, &mut bin, &flat, "VEC3", 3, Some(34962), false));
        }

        if let Some(attrs) = gltf["meshes"][mi]["primitives"][pi]["attributes"].as_object_mut() {
            attrs.insert("JOINTS_0".into(), json!(j_acc));
            attrs.insert("WEIGHTS_0".into(), json!(w_acc));
            if let Some(wa) = new_wig_acc {
                attrs.insert("_WIGGLE".into(), json!(wa));
            }
        }
    }

    // Build 22 joint hierarchy nodes in topological order
    let base_node_idx = ensure_array(&mut gltf, "nodes").len();
    let joint_node_ids: Vec<usize> = (0..joints.len()).map(|i| base_node_idx + i).collect();
    let mut children_map = vec![Vec::<usize>::new(); joints.len()];
    for (i, &p) in parents.iter().enumerate() {
        if p >= 0 {
            children_map[p as usize].push(joint_node_ids[i]);
        }
    }
    {
        let nodes = ensure_array(&mut gltf, "nodes");
        for i in 0..joints.len() {
            let p = parents[i];
            let local_t = if p >= 0 {
                let pp = joints[p as usize];
                [joints[i][0] - pp[0], joints[i][1] - pp[1], joints[i][2] - pp[2]]
            } else {
                joints[i]
            };
            let mut node = json!({
                "name": bone_names[i],
                "translation": local_t,
            });
            if !children_map[i].is_empty() {
                node["children"] = json!(children_map[i]);
            }
            nodes.push(node);
        }
    }

    // Column-major inverseBindMatrices (translation by -joint_world_pos)
    let mut ibm = Vec::with_capacity(joints.len() * 16);
    for j in &joints {
        ibm.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            -j[0], -j[1], -j[2], 1.0,
        ]);
    }
    let ibm_acc = append_f32_accessor(&mut gltf, &mut bin, &ibm, "MAT4", 16, None, false);

    let skin_idx = ensure_array(&mut gltf, "skins").len();
    ensure_array(&mut gltf, "skins").push(json!({
        "name": "Armature",
        "joints": joint_node_ids,
        "inverseBindMatrices": ibm_acc,
        "skeleton": joint_node_ids[0],
    }));

    // Ensure active scene exists and contains skeleton root + all mesh nodes attached to skin
    if gltf["scenes"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
        gltf["scenes"] = json!([{"nodes": []}]);
        gltf["scene"] = json!(0);
    }
    let scene_idx = gltf["scene"]
        .as_u64()
        .map(|v| v as usize)
        .filter(|&i| i < gltf["scenes"].as_array().map(|a| a.len()).unwrap_or(0))
        .unwrap_or(0);

    // Compute which existing nodes are children of another node before mutating scenes
    let mut is_child = vec![false; base_node_idx];
    let mut mesh_node_indices = Vec::new();
    if let Some(nodes) = gltf["nodes"].as_array_mut() {
        for ni in 0..base_node_idx {
            if let Some(chs) = nodes[ni]["children"].as_array() {
                for ch in chs {
                    if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                        if ci < base_node_idx {
                            is_child[ci] = true;
                        }
                    }
                }
            }
            if nodes[ni].get("mesh").and_then(|v| v.as_u64()).is_some() {
                nodes[ni]["skin"] = json!(skin_idx);
                mesh_node_indices.push(ni);
            }
        }
    }
    {
        if !gltf["scenes"][scene_idx]["nodes"].is_array() {
            gltf["scenes"][scene_idx]["nodes"] = json!([]);
        }
        let sc_nodes = gltf["scenes"][scene_idx]["nodes"].as_array_mut().unwrap();
        let has_node = |list: &[Value], target: usize| {
            list.iter().any(|v| v.as_u64() == Some(target as u64))
        };
        if !has_node(sc_nodes, joint_node_ids[0]) {
            sc_nodes.push(json!(joint_node_ids[0]));
        }
        for ni in mesh_node_indices {
            if !is_child[ni] && !has_node(sc_nodes, ni) {
                sc_nodes.push(json!(ni));
            }
        }
    }

    // Embed selected built-in clips & custom clips (honoring explicit empty selected_clips: Some(&[]))
    let mut anim_names = Vec::new();
    if include_test_anims && preset == "mixamo_22" {
        let clip_ids: Vec<String> = match selected_clips {
            Some(list) => list.to_vec(),
            None => anim3d::default_selected_clips(),
        };
        let mut seen = HashSet::<String>::new();
        for cid in &clip_ids {
            if let Some(built) =
                anim3d::build_builtin_clip(cid, joints[0], Some(&joints), Some(&all_verts))
            {
                if seen.insert(built.name.clone()) {
                    let rot_nodes: Vec<(usize, Vec<[f32; 4]>)> = built
                        .rotations
                        .into_iter()
                        .filter(|&(bi, _)| bi < joint_node_ids.len())
                        .map(|(bi, qs)| (joint_node_ids[bi], qs))
                        .collect();
                    let trans_nodes = vec![(joint_node_ids[0], built.hips_translation)];
                    add_animation_clip(&mut gltf, &mut bin, &built.name, &built.times, &rot_nodes, &trans_nodes);
                    anim_names.push(built.name);
                }
            }
        }
        for cclip in custom_clips {
            let cname = if cclip.name.is_empty() {
                cclip.id.clone()
            } else {
                cclip.name.clone()
            };
            if cclip.times.len() < 2 || !seen.insert(cname.clone()) {
                continue;
            }
            let rot_nodes: Vec<(usize, Vec<[f32; 4]>)> = cclip
                .rotations
                .iter()
                .filter(|&(&bi, _)| bi < joint_node_ids.len())
                .map(|(&bi, qs)| (joint_node_ids[bi], qs.clone()))
                .collect();
            let trans_nodes = if cclip.hips_offset.len() == cclip.times.len() {
                let h: Vec<[f32; 3]> = cclip
                    .hips_offset
                    .iter()
                    .map(|off| [joints[0][0] + off[0], joints[0][1] + off[1], joints[0][2] + off[2]])
                    .collect();
                vec![(joint_node_ids[0], h)]
            } else {
                Vec::new()
            };
            add_animation_clip(&mut gltf, &mut bin, &cname, &cclip.times, &rot_nodes, &trans_nodes);
            anim_names.push(cname);
        }
    }

    let out_bytes = encode_glb_chunks(&mut gltf, &mut bin)?;
    let info = RigInfo {
        preset: preset.to_string(),
        bone_count: bone_names.len(),
        bones: bone_names,
        parents,
        animations: anim_names,
        joint_positions: round_joints(&joints),
        auto_joint_positions: round_joints(&auto_joints),
        has_custom_joints: has_overrides,
        has_wiggle: wiggle_active_verts > 0,
        wiggle_active_verts,
        weight_fixes: None,
    };
    Ok((out_bytes, info))
}

/// Compute and inject/overwrite `_WIGGLE` in-place on an unrigged or rigged GLB.
pub fn auto_seed_glb_wiggle(
    glb_bytes: &[u8],
    intensity: f32,
    joint_overrides: Option<&Value>,
) -> Result<(Vec<u8>, WiggleSeedInfo), String> {
    let (mut gltf, mut bin) = parse_glb_chunks(glb_bytes)?;
    if gltf["meshes"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
        return Err("GLB contains no meshes for wiggle seeding.".into());
    }

    let world_mats = compute_world_matrices(&gltf);
    let mut mesh_world: HashMap<usize, Mat4> = HashMap::new();
    if let Some(nodes) = gltf["nodes"].as_array() {
        for (ni, nd) in nodes.iter().enumerate() {
            if let Some(mi) = nd["mesh"].as_u64().map(|v| v as usize) {
                mesh_world.entry(mi).or_insert_with(|| {
                    if nd.get("skin").and_then(|v| v.as_u64()).is_some() {
                        mat4_identity()
                    } else {
                        world_mats[ni]
                    }
                });
            }
        }
    }

    let (prim_refs, _) = scene_dfs_prim_refs(&gltf);
    let mut all_verts: Vec<[f32; 3]> = Vec::new();
    let mut all_faces: Vec<[usize; 3]> = Vec::new();
    let mut prim_slices: Vec<((usize, usize), usize, usize)> = Vec::new();

    for (mi, pi) in prim_refs {
        let prim = &gltf["meshes"][mi]["primitives"][pi];
        let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let (raw_p, cnt, comps) = read_accessor_f32(&gltf, &bin, pos_acc)?;
        if comps < 3 || cnt == 0 {
            continue;
        }
        let mw = mesh_world.get(&mi).copied().unwrap_or_else(mat4_identity);
        let is_id = mat4_is_identity(&mw);
        let v_off = all_verts.len();
        for k in 0..cnt {
            let (x, y, z) = (raw_p[k * comps] as f64, raw_p[k * comps + 1] as f64, raw_p[k * comps + 2] as f64);
            if is_id {
                all_verts.push([x as f32, y as f32, z as f32]);
            } else {
                all_verts.push([
                    (mw[0][0] * x + mw[0][1] * y + mw[0][2] * z + mw[0][3]) as f32,
                    (mw[1][0] * x + mw[1][1] * y + mw[1][2] * z + mw[1][3]) as f32,
                    (mw[2][0] * x + mw[2][1] * y + mw[2][2] * z + mw[2][3]) as f32,
                ]);
            }
        }
        for f in read_primitive_triangles(&gltf, &bin, prim, cnt) {
            all_faces.push([f[0] + v_off, f[1] + v_off, f[2] + v_off]);
        }
        prim_slices.push(((mi, pi), v_off, all_verts.len()));
    }
    if all_verts.is_empty() {
        return Err("GLB contains zero vertices.".into());
    }

    let binding = if gltf["skins"].as_array().is_some_and(|a| !a.is_empty()) {
        read_rig_glb(glb_bytes)?
    } else {
        let names: Vec<String> = MIXAMO_22_SPEC.iter().map(|(n,_)| n.to_string()).collect();
        if joint_overrides.is_none() { return Err("Generate a humanoid rig before seeding jiggle.".into()); }
        let (positions, _) = validate_and_apply_joint_overrides(&vec![[0.0;3];22], &names, joint_overrides)?;
        RigBinding { bones:names, parents:MIXAMO_22_SPEC.iter().map(|(_,p)|*p).collect(),
            joint_positions:positions, joints:Vec::new(), weights:Vec::new() }
    };
    if binding.bones.iter().map(String::as_str).ne(MIXAMO_22_SPEC.iter().map(|(name, _)| *name)) {
        return Err("Automatic jiggle needs a humanoid rig. Paint jiggle on free rigs.".into());
    }
    let (joints, _) = validate_and_apply_joint_overrides(&binding.joint_positions, &binding.bones, joint_overrides)?;
    let wig = compute_auto_wiggle_weights(&all_verts, &all_faces, &joints, intensity);

    for &((mi, pi), s, e) in &prim_slices {
        let slice = &wig[s..e];
        let mut raw = Vec::with_capacity(slice.len() * 12);
        for w in slice {
            raw.extend_from_slice(&w[0].to_le_bytes());
            raw.extend_from_slice(&w[1].to_le_bytes());
            raw.extend_from_slice(&w[2].to_le_bytes());
        }
        let old_idx = gltf["meshes"][mi]["primitives"][pi]["attributes"]
            .get("_WIGGLE")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let mut reused = false;
        if let Some(oi) = old_idx {
            if let Ok(layout) = crate::glb_io::accessor_layout(&gltf, bin.len(), oi, Some(3)) {
                if layout.component_type == 5126 && layout.count == slice.len() && layout.stride == 12 {
                    bin[layout.start..layout.start + raw.len()].copy_from_slice(&raw);
                    reused = true;
                }
            }
        }
        if !reused {
            let flat: Vec<f32> = slice.iter().flat_map(|w| w.iter().copied()).collect();
            let wa = append_f32_accessor(&mut gltf, &mut bin, &flat, "VEC3", 3, Some(34962), false);
            if let Some(attrs) = gltf["meshes"][mi]["primitives"][pi]["attributes"].as_object_mut() {
                attrs.insert("_WIGGLE".into(), json!(wa));
            }
        }
    }

    let out_bytes = encode_glb_chunks(&mut gltf, &mut bin)?;
    let active_cnt = active_wiggle_verts(&wig);
    Ok((
        out_bytes,
        WiggleSeedInfo {
            vertex_count: all_verts.len(),
            wiggle_active_verts: active_cnt,
            has_wiggle: active_cnt > 0,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learned_binding_rejects_invalid_tree_and_weights() {
        let mut b = RigBinding { bones: vec!["root".into(), "tip".into()], parents: vec![-1, 0],
            joint_positions: vec![[0.0; 3], [0.0, 1.0, 0.0]], joints: vec![[0, 1, 0, 0]], weights: vec![[0.5, 0.5, 0.0, 0.0]] };
        assert!(validate_binding(&b, &[[0.0; 3]], "free").is_ok());
        assert!(validate_binding(&b, &[[0.0; 3]], "mixamo_22").is_err());
        b.parents[1] = 1;
        assert!(validate_binding(&b, &[[0.0; 3]], "free").is_err());
        b.parents[1] = 0; b.weights[0][0] = f32::NAN;
        assert!(validate_binding(&b, &[[0.0; 3]], "free").is_err());
    }
}
