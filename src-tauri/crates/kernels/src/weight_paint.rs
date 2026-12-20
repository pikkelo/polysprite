//! Skin weight touch-up painting, per-vertex override persistence (`weight_fixes.npz` v2
//! with 3-ring seam blending), and engine-side smooth/assign tools.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::anim3d::{
    encode_npy, encode_npy_u32_str_array, read_npz_bytes, write_npz_bytes,
};
use super::rig3d::{
    append_f32_accessor, append_u16_vec4_accessor, encode_glb_chunks, parse_glb_chunks,
    read_accessor_f32, read_accessor_u32, read_primitive_triangles, scene_dfs_prim_refs, RigInfo,
};

pub const MAX_INFLUENCES: usize = 4;
pub const FIXES_FILE: &str = "weight_fixes.npz";
pub const PRUNE_EPS: f64 = 1e-4;
pub const PART_MAX_FRAC: f64 = 0.35;
pub const FORMAT_VERSION: i32 = 2;
pub const SMOOTH_SEED_W: f64 = 0.5;
pub const PART_TAU: f64 = 48.0;
pub const PART_TAU_MEAN: f64 = 70.0;
pub const RING_RINGS: usize = 3;
pub const POS_STALE_FRAC: f64 = 0.02;
pub const SIMILARITY_TOL_FRAC: f64 = 0.01;

// =========================================================================
// Typed Request & Response Structs
// =========================================================================

#[derive(Clone, Debug, Deserialize)]
pub struct WeightSaveReq {
    #[serde(default)]
    pub outfit_id: Option<String>,
    pub vertex_count: usize,
    #[serde(default)]
    pub bones: Vec<String>,
    pub vidx_b64: String,
    pub joints_b64: String,
    pub weights_b64: String,
}

fn default_edit_op() -> String {
    "smooth".to_string()
}
fn default_iterations() -> usize {
    4
}
fn default_strength() -> f64 {
    0.5
}

#[derive(Clone, Debug, Deserialize)]
pub struct WeightEditReq {
    #[serde(default)]
    pub outfit_id: Option<String>,
    #[serde(default = "default_edit_op")]
    pub op: String,
    #[serde(default)]
    pub bone: Option<String>,
    #[serde(default)]
    pub center: Option<Vec<f64>>,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub whole_parts: bool,
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    #[serde(default = "default_strength")]
    pub strength: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WeightOutfitReq {
    #[serde(default)]
    pub outfit_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightBoneInfo {
    pub name: String,
    pub label: String,
    pub parent: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightFixesReport {
    pub count: usize,
    pub status: String,
    pub applied: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vcount: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh_vcount: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ring: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightFixesSummary {
    pub count: usize,
    pub status: String,
    pub applied: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightInfoResponse {
    pub outfit_id: String,
    pub bones: Vec<WeightBoneInfo>,
    pub vertex_count: usize,
    pub weight_fixes: Option<WeightFixesSummary>,
}

// =========================================================================
// Bone Name Utilities
// =========================================================================

pub fn mirror_bone_name(name: &str) -> String {
    for (pat, rep) in [
        ("Left", "Right"),
        ("Right", "Left"),
        ("left", "right"),
        ("right", "left"),
    ] {
        if let Some(pos) = name.find(pat) {
            let mut out = String::with_capacity(name.len() + 1);
            out.push_str(&name[..pos]);
            out.push_str(rep);
            out.push_str(&name[pos + pat.len()..]);
            return out;
        }
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 {
        let sep = bytes[bytes.len() - 2] as char;
        let side = bytes[bytes.len() - 1] as char;
        if matches!(sep, '.' | '_' | '-' | ' ') {
            let swapped = match side {
                'L' => Some('R'),
                'R' => Some('L'),
                'l' => Some('r'),
                'r' => Some('l'),
                _ => None,
            };
            if let Some(s) = swapped {
                let mut out = name[..name.len() - 1].to_string();
                out.push(s);
                return out;
            }
        }
    }
    name.to_string()
}

fn strip_prefix_token(name: &str) -> &str {
    let mut s = name.rsplit_once([':', '|']).map(|(_, tail)| tail).unwrap_or(name);
    if s.len() >= 9 && s[..9].eq_ignore_ascii_case("mixamorig") {
        s = &s[9..];
        s = s.trim_start_matches(|c: char| c.is_ascii_digit() || c == '_');
    }
    s
}

/// `mixamorig:LeftArm` -> `UpperArm.L`, `mixamorig:Spine2` -> `Chest`.
pub fn friendly_bone_name(name: &str) -> String {
    let tok = strip_prefix_token(name);
    let (side, core) = if let Some(rest) = tok.strip_prefix("Left") {
        if !rest.is_empty() { (".L", rest) } else { ("", tok) }
    } else if let Some(rest) = tok.strip_prefix("Right") {
        if !rest.is_empty() { (".R", rest) } else { ("", tok) }
    } else {
        ("", tok)
    };
    let label = match core {
        "Hips" => "Hips",
        "Spine" => "Spine",
        "Spine1" => "Spine 2",
        "Spine2" => "Chest",
        "Neck" => "Neck",
        "Head" => "Head",
        "Shoulder" => "Shoulder",
        "Arm" => "UpperArm",
        "ForeArm" => "Forearm",
        "Hand" => "Hand",
        "UpLeg" => "Thigh",
        "Leg" => "Shin",
        "Foot" => "Foot",
        "ToeBase" => "Toe",
        other => other,
    };
    format!("{}{}", label, side)
}

/// Resolve exact, bare/stripped Mixamo, or friendly bone name into `0..names.len()`.
pub fn resolve_bone(query: &str, names: &[String]) -> Result<usize, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("No bone given.".into());
    }
    let low = q.to_ascii_lowercase();
    for (i, n) in names.iter().enumerate() {
        if n == q || n.eq_ignore_ascii_case(&low) {
            return Ok(i);
        }
    }
    for (i, n) in names.iter().enumerate() {
        let bare = n.rsplit_once([':', '|']).map(|(_, t)| t).unwrap_or(n);
        let bare_low = bare.to_ascii_lowercase();
        let stripped = bare_low.strip_prefix("mixamorig").unwrap_or(&bare_low);
        if bare_low == low || bare_low == format!("mixamorig{}", low) || stripped == low {
            return Ok(i);
        }
    }
    for (i, n) in names.iter().enumerate() {
        if friendly_bone_name(n).eq_ignore_ascii_case(&low) {
            return Ok(i);
        }
    }
    let list: Vec<String> = names.iter().map(|n| friendly_bone_name(n)).collect();
    Err(format!("Unknown bone '{}'. Bones: {}", query, list.join(", ")))
}

/// Three.js `PropertyBinding.sanitizeNodeName`: whitespace -> `_`, strips `[] . : /`.
pub fn sanitize_node_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        let c = if ch.is_whitespace() { '_' } else { ch };
        if !matches!(c, '[' | ']' | '.' | ':' | '/') {
            out.push(c);
        }
    }
    out
}

// =========================================================================
// Dense <-> glTF Sparse Rows
// =========================================================================

pub fn dense_to_rows(
    dense: &[Vec<f64>],
    fallback: Option<&[usize]>,
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let n = dense.len();
    let mut jo = Vec::with_capacity(n);
    let mut wo = Vec::with_capacity(n);
    let mut ranked: Vec<(usize, f64)> = Vec::new();

    for (i, row) in dense.iter().enumerate() {
        ranked.clear();
        for (b, &val) in row.iter().enumerate() {
            let v = val.max(0.0);
            if v >= PRUNE_EPS {
                ranked.push((b, v));
            }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(MAX_INFLUENCES);

        let sum: f64 = ranked.iter().map(|&(_, v)| v).sum();
        let mut jj = [0u16; 4];
        let mut wf = [0.0f32; 4];
        if sum <= 1e-12 {
            let fb = fallback.and_then(|f| f.get(i).copied()).unwrap_or(0);
            jj[0] = fb as u16;
            wf[0] = 1.0;
        } else {
            for (k, &(b, v)) in ranked.iter().enumerate() {
                jj[k] = b as u16;
                wf[k] = (v / sum) as f32;
            }
            let resid = 1.0f32 - (wf[0] + wf[1] + wf[2] + wf[3]);
            wf[0] = (wf[0] + resid).clamp(0.0, 1.0);
        }
        jo.push(jj);
        wo.push(wf);
    }
    (jo, wo)
}

pub fn limit_rows(
    joints: &[[i64; 4]],
    weights: &[[f64; 4]],
    fallback: Option<&[usize]>,
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let n = joints.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut max_j = 0usize;
    for row in joints {
        for &j in row {
            if j > max_j as i64 {
                max_j = j as usize;
            }
        }
    }
    let nb = max_j + 1;
    let dense = rows_to_dense(joints, weights, nb);
    dense_to_rows(&dense, fallback)
}

pub fn rows_to_dense(joints: &[[i64; 4]], weights: &[[f64; 4]], n_bones: usize) -> Vec<Vec<f64>> {
    let mut dense = vec![vec![0.0f64; n_bones]; joints.len()];
    for (r, (jr, wr)) in joints.iter().zip(weights.iter()).enumerate() {
        for c in 0..4 {
            let b = jr[c];
            let w = wr[c].max(0.0);
            if b >= 0 && (b as usize) < n_bones && w > 0.0 {
                dense[r][b as usize] += w;
            }
        }
    }
    dense
}

fn set_bone_channel_row(row: &mut [f64], bone: usize, target_val: f64, fallback_bone: usize) {
    let mut v = target_val.clamp(0.0, 1.0);
    let mut others_sum = 0.0f64;
    for (b, val) in row.iter().enumerate() {
        if b != bone {
            others_sum += *val;
        }
    }
    let rest = 1.0 - v;
    if others_sum > 1e-12 {
        let s = rest / others_sum;
        for (b, val) in row.iter_mut().enumerate() {
            if b != bone {
                *val *= s;
            }
        }
    } else if rest > 1e-12 {
        for val in row.iter_mut() {
            *val = 0.0;
        }
        if fallback_bone != bone && fallback_bone < row.len() {
            row[fallback_bone] = rest;
        } else {
            v = 1.0;
        }
    }
    row[bone] = v;
}

// =========================================================================
// glTF Skin I/O (Viewer DFS Vertex Order)
// =========================================================================

#[derive(Clone, Debug)]
pub struct SkinData {
    pub positions: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
    pub joints: Vec<[i64; 4]>,
    pub weights: Vec<[f64; 4]>,
    pub bones: Vec<String>,
    pub parents: Vec<i32>,
    pub vcount: usize,
}

fn skin_parents(gltf: &Value, joint_nodes: &[usize]) -> Vec<i32> {
    let pos: HashMap<usize, usize> = joint_nodes
        .iter()
        .enumerate()
        .map(|(i, &ni)| (ni, i))
        .collect();
    let mut parents = vec![-1i32; joint_nodes.len()];
    if let Some(nodes) = gltf["nodes"].as_array() {
        for (ni, nd) in nodes.iter().enumerate() {
            let Some(&pi) = pos.get(&ni) else {
                continue;
            };
            if let Some(chs) = nd["children"].as_array() {
                for ch in chs {
                    if let Some(ci) = ch.as_u64().and_then(|v| pos.get(&(v as usize)).copied()) {
                        parents[ci] = pi as i32;
                    }
                }
            }
        }
    }
    parents
}

/// Read skin data from a rigged GLB in Three.js DFS vertex order.
pub fn read_skin(glb_bytes: &[u8]) -> Result<SkinData, String> {
    let (gltf, bin) = parse_glb_chunks(glb_bytes)?;
    let skins = gltf["skins"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("This mesh has no skin: rig it first.")?;
    let (prim_refs, _) = scene_dfs_prim_refs(&gltf);

    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();

    for (mi, pi) in prim_refs {
        let prim = &gltf["meshes"][mi]["primitives"][pi];
        let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let (raw_p, cnt, comps) = read_accessor_f32(&gltf, &bin, pos_acc)?;
        if comps < 3 || cnt == 0 {
            continue;
        }
        let off = positions.len();
        for k in 0..cnt {
            positions.push([
                raw_p[k * comps] as f64,
                raw_p[k * comps + 1] as f64,
                raw_p[k * comps + 2] as f64,
            ]);
        }
        let ja = prim["attributes"]["JOINTS_0"].as_u64().map(|v| v as usize);
        let wa = prim["attributes"]["WEIGHTS_0"].as_u64().map(|v| v as usize);
        if let (Some(j_idx), Some(w_idx)) = (ja, wa) {
            let (raw_j, _, jc) = read_accessor_u32(&gltf, &bin, j_idx)?;
            let (raw_w, _, wc) = read_accessor_f32(&gltf, &bin, w_idx)?;
            for k in 0..cnt {
                let mut jr = [0i64; 4];
                let mut wr = [0.0f64; 4];
                for c in 0..4.min(jc) {
                    jr[c] = raw_j[k * jc + c] as i64;
                }
                for c in 0..4.min(wc) {
                    wr[c] = raw_w[k * wc + c] as f64;
                }
                joints.push(jr);
                weights.push(wr);
            }
        } else {
            for _ in 0..cnt {
                joints.push([0, 0, 0, 0]);
                weights.push([1.0, 0.0, 0.0, 0.0]);
            }
        }
        for f in read_primitive_triangles(&gltf, &bin, prim, cnt) {
            faces.push([f[0] + off, f[1] + off, f[2] + off]);
        }
    }

    if positions.is_empty() {
        return Err("The rigged mesh has no vertices.".into());
    }
    let joint_nodes: Vec<usize> = skins[0]["joints"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect())
        .unwrap_or_default();
    let nodes = gltf["nodes"].as_array().map(|v| v.as_slice()).unwrap_or(&[]);
    let bones: Vec<String> = joint_nodes
        .iter()
        .enumerate()
        .map(|(i, &ni)| {
            nodes
                .get(ni)
                .and_then(|nd| nd["name"].as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("bone_{}", i))
        })
        .collect();
    let parents = skin_parents(&gltf, &joint_nodes);
    let vcount = positions.len();
    Ok(SkinData {
        positions,
        faces,
        joints,
        weights,
        bones,
        parents,
        vcount,
    })
}

fn write_vec4_u16_inplace_or_append(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    old_acc: Option<usize>,
    data: &[[u16; 4]],
) -> usize {
    if let Some(ai) = old_acc {
        if let Some(acc) = gltf["accessors"].get(ai) {
            let bv_idx = acc["bufferView"].as_u64().map(|v| v as usize);
            if let Some(bvi) = bv_idx {
                if let Some(bv) = gltf["bufferViews"].get(bvi) {
                    let stride = bv["byteStride"].as_u64().unwrap_or(0);
                    let norm = acc["normalized"].as_bool().unwrap_or(false);
                    if acc["componentType"].as_u64() == Some(5123)
                        && acc["type"].as_str() == Some("VEC4")
                        && acc["count"].as_u64() == Some(data.len() as u64)
                        && (stride == 0 || stride == 8)
                        && !norm
                        && acc.get("sparse").is_none()
                    {
                        let start = bv["byteOffset"].as_u64().unwrap_or(0) as usize
                            + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
                        let need = data.len() * 8;
                        if start + need <= bin.len() {
                            for (i, row) in data.iter().enumerate() {
                                let o = start + i * 8;
                                for c in 0..4 {
                                    bin[o + c * 2..o + c * 2 + 2]
                                        .copy_from_slice(&row[c].to_le_bytes());
                                }
                            }
                            return ai;
                        }
                    }
                }
            }
        }
    }
    append_u16_vec4_accessor(gltf, bin, data)
}

fn write_vec4_f32_inplace_or_append(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    old_acc: Option<usize>,
    data: &[[f32; 4]],
) -> usize {
    if let Some(ai) = old_acc {
        if let Some(acc) = gltf["accessors"].get(ai) {
            let bv_idx = acc["bufferView"].as_u64().map(|v| v as usize);
            if let Some(bvi) = bv_idx {
                if let Some(bv) = gltf["bufferViews"].get(bvi) {
                    let stride = bv["byteStride"].as_u64().unwrap_or(0);
                    let norm = acc["normalized"].as_bool().unwrap_or(false);
                    if acc["componentType"].as_u64() == Some(5126)
                        && acc["type"].as_str() == Some("VEC4")
                        && acc["count"].as_u64() == Some(data.len() as u64)
                        && (stride == 0 || stride == 16)
                        && !norm
                        && acc.get("sparse").is_none()
                    {
                        let start = bv["byteOffset"].as_u64().unwrap_or(0) as usize
                            + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
                        let need = data.len() * 16;
                        if start + need <= bin.len() {
                            for (i, row) in data.iter().enumerate() {
                                let o = start + i * 16;
                                for c in 0..4 {
                                    bin[o + c * 4..o + c * 4 + 4]
                                        .copy_from_slice(&row[c].to_le_bytes());
                                }
                            }
                            return ai;
                        }
                    }
                }
            }
        }
    }
    let flat: Vec<f32> = data.iter().flat_map(|r| r.iter().copied()).collect();
    append_f32_accessor(gltf, bin, &flat, "VEC4", 4, Some(34962), false)
}

/// Write `JOINTS_0` / `WEIGHTS_0` into a rigged GLB (viewer DFS order) without touching
/// geometry, UVs, texture, clips, `_WIGGLE`, or the skeleton.
pub fn write_skin(
    glb_bytes: &[u8],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
) -> Result<Vec<u8>, String> {
    let (mut gltf, mut bin) = parse_glb_chunks(glb_bytes)?;
    let (prim_refs, _) = scene_dfs_prim_refs(&gltf);
    let mut counts = Vec::with_capacity(prim_refs.len());
    for &(mi, pi) in &prim_refs {
        let pos_acc = gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"]
            .as_u64()
            .ok_or("primitive missing POSITION")? as usize;
        let cnt = gltf["accessors"][pos_acc]["count"]
            .as_u64()
            .ok_or("accessor missing count")? as usize;
        counts.push(cnt);
    }
    let total: usize = counts.iter().sum();
    if total != joints.len() || joints.len() != weights.len() {
        return Err(format!(
            "Weight rows ({}) do not match the mesh ({} vertices).",
            joints.len(),
            total
        ));
    }
    let mut off = 0usize;
    for (&(mi, pi), cnt) in prim_refs.iter().zip(counts.into_iter()) {
        let old_j = gltf["meshes"][mi]["primitives"][pi]["attributes"]["JOINTS_0"]
            .as_u64()
            .map(|v| v as usize);
        let old_w = gltf["meshes"][mi]["primitives"][pi]["attributes"]["WEIGHTS_0"]
            .as_u64()
            .map(|v| v as usize);
        let nj = write_vec4_u16_inplace_or_append(&mut gltf, &mut bin, old_j, &joints[off..off + cnt]);
        let nw = write_vec4_f32_inplace_or_append(&mut gltf, &mut bin, old_w, &weights[off..off + cnt]);
        if let Some(attrs) = gltf["meshes"][mi]["primitives"][pi]["attributes"].as_object_mut() {
            attrs.insert("JOINTS_0".into(), json!(nj));
            attrs.insert("WEIGHTS_0".into(), json!(nw));
        }
        off += cnt;
    }
    encode_glb_chunks(&mut gltf, &mut bin)
}

// =========================================================================
// Topology, Colour Region & SkinEdit
// =========================================================================

pub fn weld_groups(positions: &[[f64; 3]]) -> (Vec<usize>, usize) {
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(positions.len());
    let mut groups = Vec::with_capacity(positions.len());
    for p in positions {
        let k = (
            (p[0] * 1e5).round() as i64,
            (p[1] * 1e5).round() as i64,
            (p[2] * 1e5).round() as i64,
        );
        let g = if let Some(&id) = map.get(&k) {
            id
        } else {
            let id = map.len();
            map.insert(k, id);
            id
        };
        groups.push(g);
    }
    (groups, map.len())
}

fn group_adjacency(faces: &[[usize; 3]], groups: &[usize], ng: usize) -> Vec<Vec<usize>> {
    let mut edges = HashSet::<(usize, usize)>::new();
    for &[a, b, c] in faces {
        if a < groups.len() && b < groups.len() && c < groups.len() {
            let (ga, gb, gc) = (groups[a], groups[b], groups[c]);
            for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
                if u != v {
                    edges.insert(if u < v { (u, v) } else { (v, u) });
                }
            }
        }
    }
    let mut edge_list: Vec<(usize, usize)> = edges.into_iter().collect();
    edge_list.sort_unstable();
    let mut adj = vec![Vec::new(); ng];
    for (u, v) in edge_list {
        adj[u].push(v);
        adj[v].push(u);
    }
    adj
}

fn connected_parts(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len();
    let mut labels = vec![usize::MAX; n];
    let mut cid = 0usize;
    let mut stack = Vec::new();
    for s in 0..n {
        if labels[s] != usize::MAX {
            continue;
        }
        labels[s] = cid;
        stack.push(s);
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if labels[v] == usize::MAX {
                    labels[v] = cid;
                    stack.push(v);
                }
            }
        }
        cid += 1;
    }
    labels
}

pub fn face_colours(glb_bytes: &[u8], skin: &SkinData) -> Option<Vec<Option<[f64; 3]>>> {
    let (gltf, bin) = parse_glb_chunks(glb_bytes).ok()?;
    let (prim_refs, _) = scene_dfs_prim_refs(&gltf);
    let bary = [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.6, 0.2, 0.2],
        [0.2, 0.6, 0.2],
        [0.2, 0.2, 0.6],
    ];
    let mut tex_cache: HashMap<usize, Option<image::RgbImage>> = HashMap::new();
    let mut cols: Vec<Option<[f64; 3]>> = Vec::new();
    let mut any_valid = false;

    for (mi, pi) in prim_refs {
        let prim = &gltf["meshes"][mi]["primitives"][pi];
        let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let cnt = gltf["accessors"][pos_acc]["count"].as_u64().unwrap_or(0) as usize;
        let tris = read_primitive_triangles(&gltf, &bin, prim, cnt);

        let uv_acc = prim["attributes"]["TEXCOORD_0"].as_u64().map(|v| v as usize);
        let mat_idx = prim["material"].as_u64().map(|v| v as usize);

        let mut tex_opt: Option<&image::RgbImage> = None;
        if let (Some(m), Some(_)) = (mat_idx, uv_acc) {
            tex_cache.entry(m).or_insert_with(|| {
                let ti = gltf["materials"][m]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                    .as_u64()? as usize;
                let si = gltf["textures"][ti]["source"].as_u64()? as usize;
                let bvi = gltf["images"][si]["bufferView"].as_u64()? as usize;
                let bv = &gltf["bufferViews"][bvi];
                let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
                let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
                if off + len > bin.len() {
                    return None;
                }
                image::load_from_memory(&bin[off..off + len]).ok().map(|im| im.to_rgb8())
            });
            tex_opt = tex_cache.get(&m).and_then(|o| o.as_ref());
        }

        let (Some(tex), Some(ua)) = (tex_opt, uv_acc) else {
            cols.extend(std::iter::repeat(None).take(tris.len()));
            continue;
        };
        let Ok((uvs, _, ucomps)) = read_accessor_f32(&gltf, &bin, ua) else {
            cols.extend(std::iter::repeat(None).take(tris.len()));
            continue;
        };
        if ucomps < 2 {
            cols.extend(std::iter::repeat(None).take(tris.len()));
            continue;
        }
        let (tw, th) = (tex.width() as f64, tex.height() as f64);
        for [a, b, c] in tris {
            let mut acc = [0.0f64; 3];
            for [ba, bb, bc] in bary {
                let u = (ba * uvs[a * ucomps] as f64 + bb * uvs[b * ucomps] as f64 + bc * uvs[c * ucomps] as f64).rem_euclid(1.0);
                let v = (ba * uvs[a * ucomps + 1] as f64 + bb * uvs[b * ucomps + 1] as f64 + bc * uvs[c * ucomps + 1] as f64).rem_euclid(1.0);
                let x = ((u * tw).floor() as i64).clamp(0, tex.width() as i64 - 1) as u32;
                let y = ((v * th).floor() as i64).clamp(0, tex.height() as i64 - 1) as u32;
                let p = tex.get_pixel(x, y).0;
                acc[0] += p[0] as f64;
                acc[1] += p[1] as f64;
                acc[2] += p[2] as f64;
            }
            cols.push(Some([acc[0] / 4.0, acc[1] / 4.0, acc[2] / 4.0]));
            any_valid = true;
        }
    }

    if cols.len() == skin.faces.len() && any_valid {
        Some(cols)
    } else {
        None
    }
}

fn colour_region(
    face_groups: &[[usize; 3]],
    gpos: &[[f64; 3]],
    fcol: Option<&[Option<[f64; 3]>]>,
    seed_group: usize,
    center: [f64; 3],
    radius: f64,
) -> Vec<bool> {
    let ng = gpos.len();
    let nf = face_groups.len();
    let mut out = vec![false; ng];
    if seed_group < ng {
        out[seed_group] = true;
    }
    let dist_cen = |f: [usize; 3]| -> f64 {
        let p = [
            (gpos[f[0]][0] + gpos[f[1]][0] + gpos[f[2]][0]) / 3.0,
            (gpos[f[0]][1] + gpos[f[1]][1] + gpos[f[2]][1]) / 3.0,
            (gpos[f[0]][2] + gpos[f[1]][2] + gpos[f[2]][2]) / 3.0,
        ];
        ((p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2) + (p[2] - center[2]).powi(2)).sqrt()
    };

    let mut seed_faces = Vec::new();
    let mut inside_f = vec![false; nf];
    for (fi, &fg) in face_groups.iter().enumerate() {
        inside_f[fi] = dist_cen(fg) <= radius;
        if fg[0] == seed_group || fg[1] == seed_group || fg[2] == seed_group {
            seed_faces.push(fi);
        }
    }
    if seed_faces.is_empty() {
        return out;
    }

    // Face adjacency over shared weld-group edges
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, &fg) in face_groups.iter().enumerate() {
        for (a, b) in [(fg[0], fg[1]), (fg[1], fg[2]), (fg[2], fg[0])] {
            if a != b {
                let key = if a < b { (a, b) } else { (b, a) };
                edge_faces.entry(key).or_default().push(fi);
            }
        }
    }
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for list in edge_faces.values() {
        for &a in list {
            for &b in list {
                if a != b {
                    nbrs[a].push(b);
                }
            }
        }
    }

    let seed = *seed_faces
        .iter()
        .min_by(|&&a, &&b| dist_cen(face_groups[a]).total_cmp(&dist_cen(face_groups[b])))
        .unwrap();
    let have_col = fcol
        .map(|fc| seed_faces.iter().all(|&fi| fc.get(fi).and_then(|c| *c).is_some()))
        .unwrap_or(false);

    let mut seen = vec![false; nf];
    seen[seed] = true;
    let mut region = vec![seed];
    let mut stack = vec![seed];
    let mut msum = if have_col {
        fcol.unwrap()[seed].unwrap()
    } else {
        [0.0; 3]
    };
    let cdist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    while let Some(f) = stack.pop() {
        for &h in &nbrs[f] {
            if seen[h] {
                continue;
            }
            seen[h] = true;
            if !inside_f[h] {
                continue;
            }
            if have_col {
                let fc = fcol.unwrap();
                let (Some(cf), Some(ch)) = (fc[f], fc[h]) else {
                    continue;
                };
                let n_reg = region.len() as f64;
                let mean = [msum[0] / n_reg, msum[1] / n_reg, msum[2] / n_reg];
                if cdist(ch, cf) > PART_TAU || cdist(ch, mean) > PART_TAU_MEAN {
                    continue;
                }
                msum[0] += ch[0];
                msum[1] += ch[1];
                msum[2] += ch[2];
            }
            region.push(h);
            stack.push(h);
        }
    }

    for fi in region {
        for g in face_groups[fi] {
            out[g] = true;
        }
    }
    out
}

pub struct SkinEdit {
    pub bones: Vec<String>,
    pub parents: Vec<i32>,
    pub nb: usize,
    pub groups: Vec<usize>,
    pub ng: usize,
    pub dense: Vec<Vec<f64>>,
    pub orig: Vec<Vec<f64>>,
    pub adj: Vec<Vec<usize>>,
    pub gpos: Vec<[f64; 3]>,
    pub face_groups: Vec<[usize; 3]>,
    pub face_cols: Option<Vec<Option<[f64; 3]>>>,
}

impl SkinEdit {
    pub fn new(skin: &SkinData, face_cols: Option<Vec<Option<[f64; 3]>>>) -> Self {
        let nb = skin.bones.len();
        let (groups, ng) = weld_groups(&skin.positions);
        let dense_v = rows_to_dense(&skin.joints, &skin.weights, nb);
        let mut cnt = vec![0.0f64; ng];
        let mut dense = vec![vec![0.0f64; nb]; ng];
        let mut gpos = vec![[0.0f64; 3]; ng];

        for (v, &g) in groups.iter().enumerate() {
            cnt[g] += 1.0;
            for b in 0..nb {
                dense[g][b] += dense_v[v][b];
            }
            for k in 0..3 {
                gpos[g][k] += skin.positions[v][k];
            }
        }
        for g in 0..ng {
            let c = cnt[g].max(1.0);
            for k in 0..3 {
                gpos[g][k] /= c;
            }
            let mut sum = 0.0f64;
            for b in 0..nb {
                dense[g][b] /= c;
                sum += dense[g][b];
            }
            if sum > 1e-12 {
                for b in 0..nb {
                    dense[g][b] /= sum;
                }
            }
        }
        let orig = dense.clone();
        let adj = group_adjacency(&skin.faces, &groups, ng);
        let face_groups: Vec<[usize; 3]> = skin
            .faces
            .iter()
            .filter(|f| f[0] < groups.len() && f[1] < groups.len() && f[2] < groups.len())
            .map(|f| [groups[f[0]], groups[f[1]], groups[f[2]]])
            .collect();

        Self {
            bones: skin.bones.clone(),
            parents: skin.parents.clone(),
            nb,
            groups,
            ng,
            dense,
            orig,
            adj,
            gpos,
            face_groups,
            face_cols,
        }
    }

    pub fn fallback_of(&self, bone: usize) -> usize {
        if let Some(&p) = self.parents.get(bone) {
            if p >= 0 {
                return p as usize;
            }
        }
        for (i, &p) in self.parents.iter().enumerate() {
            if p == bone as i32 {
                return i;
            }
        }
        bone
    }

    pub fn region_mask(
        &self,
        center: Option<[f64; 3]>,
        radius: Option<f64>,
        bone: Option<usize>,
        whole_parts: bool,
    ) -> Vec<bool> {
        let mut m = if let (Some(c), Some(r)) = (center, radius) {
            (0..self.ng)
                .map(|g| {
                    ((self.gpos[g][0] - c[0]).powi(2)
                        + (self.gpos[g][1] - c[1]).powi(2)
                        + (self.gpos[g][2] - c[2]).powi(2))
                    .sqrt()
                        <= r
                })
                .collect()
        } else if let Some(b) = bone {
            let base: Vec<bool> = (0..self.ng).map(|g| self.dense[g][b] > PRUNE_EPS).collect();
            (0..self.ng)
                .map(|g| base[g] || self.adj[g].iter().any(|&nb| base[nb]))
                .collect()
        } else {
            vec![true; self.ng]
        };

        if whole_parts && m.iter().any(|&v| v) {
            let labels = connected_parts(&self.adj);
            let mut sizes: HashMap<usize, usize> = HashMap::new();
            for &l in &labels {
                *sizes.entry(l).or_insert(0) += 1;
            }
            let max_small = ((PART_MAX_FRAC * self.ng as f64) as usize).max(8);
            let small_labels: HashSet<usize> = sizes
                .iter()
                .filter(|&(_, &sz)| sz <= max_small)
                .map(|(&l, _)| l)
                .collect();
            let touched_small: HashSet<usize> = (0..self.ng)
                .filter(|&g| m[g] && small_labels.contains(&labels[g]))
                .map(|g| labels[g])
                .collect();
            for g in 0..self.ng {
                if touched_small.contains(&labels[g]) {
                    m[g] = true;
                }
            }

            if let (Some(c), Some(r)) = (center, radius) {
                let any_big = (0..self.ng).any(|g| m[g] && !small_labels.contains(&labels[g]));
                if any_big {
                    let near = (0..self.ng)
                        .min_by(|&a, &b| {
                            let da = (self.gpos[a][0] - c[0]).powi(2)
                                + (self.gpos[a][1] - c[1]).powi(2)
                                + (self.gpos[a][2] - c[2]).powi(2);
                            let db = (self.gpos[b][0] - c[0]).powi(2)
                                + (self.gpos[b][1] - c[1]).powi(2)
                                + (self.gpos[b][2] - c[2]).powi(2);
                            da.total_cmp(&db)
                        })
                        .unwrap_or(0);
                    if !small_labels.contains(&labels[near]) {
                        let reg = colour_region(
                            &self.face_groups,
                            &self.gpos,
                            self.face_cols.as_deref(),
                            near,
                            c,
                            r,
                        );
                        for g in 0..self.ng {
                            if !small_labels.contains(&labels[g]) {
                                m[g] = reg[g];
                            }
                        }
                    } else {
                        for g in 0..self.ng {
                            if !small_labels.contains(&labels[g]) {
                                m[g] = false;
                            }
                        }
                    }
                }
            }
        }
        m
    }

    pub fn smooth(
        &mut self,
        mask: &[bool],
        bone: Option<usize>,
        iterations: usize,
        strength: f64,
    ) -> usize {
        let s = strength.clamp(0.0, 1.0);
        let rows: Vec<usize> = (0..self.ng)
            .filter(|&g| mask[g] && !self.adj[g].is_empty())
            .collect();
        for _ in 0..iterations.max(1) {
            let prev = self.dense.clone();
            if let Some(b) = bone {
                let fb = self.fallback_of(b);
                for &g in &rows {
                    let nb_mean: f64 = self.adj[g].iter().map(|&u| prev[u][b]).sum::<f64>()
                        / self.adj[g].len() as f64;
                    let v = prev[g][b] * (1.0 - s) + nb_mean * s;
                    set_bone_channel_row(&mut self.dense[g], b, v, fb);
                }
            } else {
                for &g in &rows {
                    let inv_deg = 1.0 / self.adj[g].len() as f64;
                    let mut new_row = vec![0.0f64; self.nb];
                    let mut tot = 0.0f64;
                    for b in 0..self.nb {
                        let allowed = prev[g][b] > PRUNE_EPS
                            || self.adj[g].iter().any(|&u| prev[u][b] >= SMOOTH_SEED_W);
                        if !allowed {
                            continue;
                        }
                        let nb_mean = self.adj[g].iter().map(|&u| prev[u][b]).sum::<f64>() * inv_deg;
                        let val = prev[g][b] * (1.0 - s) + nb_mean * s;
                        new_row[b] = val;
                        tot += val;
                    }
                    if tot > 1e-12 {
                        for b in 0..self.nb {
                            self.dense[g][b] = new_row[b] / tot;
                        }
                    }
                }
            }
        }
        self.changed_group_count()
    }

    pub fn assign(&mut self, mask: &[bool], bone: usize) -> usize {
        for g in 0..self.ng {
            if mask[g] {
                self.dense[g].fill(0.0);
                self.dense[g][bone] = 1.0;
            }
        }
        self.changed_group_count()
    }

    fn changed_group_count(&self) -> usize {
        (0..self.ng)
            .filter(|&g| {
                (0..self.nb).any(|b| (self.dense[g][b] - self.orig[g][b]).abs() > 1e-5)
            })
            .count()
    }

    pub fn changed_rows(&self) -> (Vec<i32>, Vec<[u16; 4]>, Vec<[f32; 4]>) {
        let g_changed: Vec<bool> = (0..self.ng)
            .map(|g| (0..self.nb).any(|b| (self.dense[g][b] - self.orig[g][b]).abs() > 1e-5))
            .collect();
        let verts: Vec<usize> = (0..self.groups.len())
            .filter(|&v| g_changed[self.groups[v]])
            .collect();
        if verts.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let rows_dense: Vec<Vec<f64>> = verts.iter().map(|&v| self.dense[self.groups[v]].clone()).collect();
        let (j, w) = dense_to_rows(&rows_dense, None);
        let vidx = verts.into_iter().map(|v| v as i32).collect();
        (vidx, j, w)
    }
}

// =========================================================================
// WeightFixes Store, Seam Ring & .npz Persistence
// =========================================================================

#[derive(Clone, Debug, Default)]
pub struct WeightFixes {
    pub vidx: Vec<i32>,
    pub pos: Vec<[f32; 3]>,
    pub bones: Vec<String>,
    pub j: Vec<[i16; 4]>,
    pub w: Vec<[f32; 4]>,
    pub vcount: usize,
    // The seam ring; empty (and not stored) when the fixes have no unpainted neighbours
    pub ring_vidx: Vec<i32>,
    pub ring_bones: Vec<String>,
    pub ring_j: Vec<[i16; 4]>,
    pub ring_w: Vec<[f32; 4]>,
}

impl WeightFixes {
    pub fn count(&self) -> usize {
        self.vidx.len()
    }
    pub fn ring_count(&self) -> usize {
        self.ring_vidx.len()
    }
}

pub fn make_fixes(
    vidx: &[i32],
    positions: &[[f64; 3]],
    joints: &[[i64; 4]],
    weights: &[[f64; 4]],
    skin_bones: &[String],
    vcount: usize,
) -> WeightFixes {
    if vidx.is_empty() {
        return WeightFixes {
            vcount,
            ..Default::default()
        };
    }
    let (jl, wl) = limit_rows(joints, weights, None);
    let mut used_set: Vec<usize> = Vec::new();
    for (jr, wr) in jl.iter().zip(wl.iter()) {
        for c in 0..4 {
            if wr[c] > 0.0 {
                used_set.push(jr[c] as usize);
            }
        }
    }
    used_set.sort_unstable();
    used_set.dedup();
    let remap: HashMap<usize, i16> = used_set
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, i as i16))
        .collect();

    let mut jj = Vec::with_capacity(vidx.len());
    let mut ww = Vec::with_capacity(vidx.len());
    let mut pos = Vec::with_capacity(vidx.len());
    for (r, &v) in vidx.iter().enumerate() {
        let p = positions[v as usize];
        pos.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        let mut jr = [-1i16; 4];
        let mut wr = [0.0f32; 4];
        for c in 0..4 {
            if wl[r][c] > 0.0 {
                jr[c] = remap[&(jl[r][c] as usize)];
                wr[c] = wl[r][c];
            }
        }
        jj.push(jr);
        ww.push(wr);
    }

    WeightFixes {
        vidx: vidx.to_vec(),
        pos,
        bones: used_set
            .into_iter()
            .map(|b| skin_bones.get(b).cloned().unwrap_or_else(|| format!("bone_{}", b)))
            .collect(),
        j: jj,
        w: ww,
        vcount,
        ..Default::default()
    }
}

fn rows_by_name(fx: &WeightFixes) -> HashMap<i32, ([f32; 3], Vec<(String, f64)>)> {
    let mut out = HashMap::with_capacity(fx.vidx.len());
    for (r, &v) in fx.vidx.iter().enumerate() {
        let mut infl = Vec::new();
        for c in 0..4 {
            let b = fx.j[r][c];
            let x = fx.w[r][c] as f64;
            if b >= 0 && x > 0.0 {
                if let Some(name) = fx.bones.get(b as usize) {
                    infl.push((name.clone(), x));
                }
            }
        }
        out.insert(v, (fx.pos[r], infl));
    }
    out
}

fn fixes_from_named(
    rows: &HashMap<i32, ([f32; 3], Vec<(String, f64)>)>,
    vcount: usize,
) -> WeightFixes {
    if rows.is_empty() {
        return WeightFixes {
            vcount,
            ..Default::default()
        };
    }
    let mut names: Vec<String> = rows
        .values()
        .flat_map(|(_, infl)| infl.iter().map(|(n, _)| n.clone()))
        .collect();
    names.sort();
    names.dedup();
    let nidx: HashMap<&str, i16> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i16))
        .collect();

    let mut keys: Vec<i32> = rows.keys().copied().collect();
    keys.sort_unstable();

    let mut pos = Vec::with_capacity(keys.len());
    let mut j = Vec::with_capacity(keys.len());
    let mut w = Vec::with_capacity(keys.len());
    for &v in &keys {
        let (p, ref raw_infl) = rows[&v];
        pos.push(p);
        let mut infl = raw_infl.clone();
        infl.sort_by(|a, b| b.1.total_cmp(&a.1));
        infl.truncate(MAX_INFLUENCES);
        let tot: f64 = infl.iter().map(|&(_, x)| x).sum();
        let norm = if tot > 0.0 { tot } else { 1.0 };
        let mut jr = [-1i16; 4];
        let mut wr = [0.0f32; 4];
        for (c, (n, x)) in infl.iter().enumerate() {
            jr[c] = nidx[n.as_str()];
            wr[c] = (*x / norm) as f32;
        }
        j.push(jr);
        w.push(wr);
    }

    WeightFixes {
        vidx: keys,
        pos,
        bones: names,
        j,
        w,
        vcount,
        ..Default::default()
    }
}

pub fn merge_fixes(old: Option<&WeightFixes>, new: &WeightFixes) -> Result<WeightFixes, String> {
    let Some(o) = old.filter(|f| f.count() > 0) else {
        return Ok(new.clone());
    };
    if o.vcount != new.vcount {
        return Err("Weight fixes are for a different mesh: re-apply or discard them first.".into());
    }
    let mut rows = rows_by_name(o);
    rows.extend(rows_by_name(new));
    Ok(fixes_from_named(&rows, new.vcount))
}

/// The `weight_fixes.npz` bytes `save_fixes` writes.
pub fn encode_fixes(fx: &WeightFixes) -> Result<Vec<u8>, String> {
    let mut vidx_raw = Vec::with_capacity(fx.vidx.len() * 4);
    for &v in &fx.vidx {
        vidx_raw.extend_from_slice(&v.to_le_bytes());
    }
    let mut pos_raw = Vec::with_capacity(fx.pos.len() * 12);
    for p in &fx.pos {
        for c in p {
            pos_raw.extend_from_slice(&c.to_le_bytes());
        }
    }
    let mut j_raw = Vec::with_capacity(fx.j.len() * 8);
    for row in &fx.j {
        for c in row {
            j_raw.extend_from_slice(&c.to_le_bytes());
        }
    }
    let mut w_raw = Vec::with_capacity(fx.w.len() * 16);
    for row in &fx.w {
        for c in row {
            w_raw.extend_from_slice(&c.to_le_bytes());
        }
    }
    let ver_raw = FORMAT_VERSION.to_le_bytes().to_vec();
    let vc_raw = (fx.vcount as i64).to_le_bytes().to_vec();

    let mut entries = vec![
        ("version.npy", encode_npy("<i4", &[], &ver_raw)),
        ("vidx.npy", encode_npy("<i4", &[fx.vidx.len()], &vidx_raw)),
        ("pos.npy", encode_npy("<f4", &[fx.pos.len(), 3], &pos_raw)),
        (
            "bones.npy",
            encode_npy_u32_str_array(&fx.bones, if fx.bones.is_empty() { 1 } else { 128 }),
        ),
        ("j.npy", encode_npy("<i2", &[fx.j.len(), 4], &j_raw)),
        ("w.npy", encode_npy("<f4", &[fx.w.len(), 4], &w_raw)),
        ("vcount.npy", encode_npy("<i8", &[], &vc_raw)),
    ];

    if fx.ring_count() > 0 {
        let mut rv_raw = Vec::with_capacity(fx.ring_vidx.len() * 4);
        for &v in &fx.ring_vidx {
            rv_raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut rj_raw = Vec::with_capacity(fx.ring_j.len() * 8);
        for row in &fx.ring_j {
            for c in row {
                rj_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
        let mut rw_raw = Vec::with_capacity(fx.ring_w.len() * 16);
        for row in &fx.ring_w {
            for c in row {
                rw_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
        entries.push(("ring_vidx.npy", encode_npy("<i4", &[fx.ring_vidx.len()], &rv_raw)));
        entries.push((
            "ring_bones.npy",
            encode_npy_u32_str_array(&fx.ring_bones, if fx.ring_bones.is_empty() { 1 } else { 128 }),
        ));
        entries.push(("ring_j.npy", encode_npy("<i2", &[fx.ring_j.len(), 4], &rj_raw)));
        entries.push(("ring_w.npy", encode_npy("<f4", &[fx.ring_w.len(), 4], &rw_raw)));
    }

    write_npz_bytes(&entries)
}

pub fn save_fixes(path: &Path, fx: &WeightFixes) -> Result<(), String> {
    let bytes = encode_fixes(fx)?;
    super::fsio::atomic_write_bytes(path, &bytes)
}

pub fn load_fixes(path: &Path, strict: bool) -> Result<Option<WeightFixes>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let res = fs::read(path)
        .map_err(|e| format!("read {}: {}", path.display(), e))
        .and_then(|raw| decode_fixes_raw(&raw));
    match res {
        Ok(fx) => Ok(Some(fx)),
        Err(e) => {
            if strict {
                Err(fixes_read_error(&e))
            } else {
                Ok(None)
            }
        }
    }
}

fn fixes_read_error(e: &str) -> String {
    format!("The saved weight fixes ({}) could not be read: {}", FIXES_FILE, e)
}

/// `load_fixes(path, strict=true)` on the bytes of a `weight_fixes.npz` (None: no file).
pub fn load_fixes_bytes(raw: Option<&[u8]>) -> Result<Option<WeightFixes>, String> {
    match raw {
        None => Ok(None),
        Some(b) => decode_fixes_raw(b).map(Some).map_err(|e| fixes_read_error(&e)),
    }
}

fn decode_fixes_raw(raw: &[u8]) -> Result<WeightFixes, String> {
    {
        let map = read_npz_bytes(raw)?;
        let version = match map.get("version") {
            Some(v) => v.as_i64_vec()?.first().copied().unwrap_or(-1),
            None => -1,
        };
        if version != FORMAT_VERSION as i64 {
            return Err(format!("format version {}, not {}", version, FORMAT_VERSION));
        }
        let vidx: Vec<i32> = map
            .get("vidx")
            .ok_or("missing vidx")?
            .as_i64_vec()?
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let pos_flat = map.get("pos").ok_or("missing pos")?.as_f32_vec()?;
        let pos: Vec<[f32; 3]> = pos_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let bones = map.get("bones").ok_or("missing bones")?.as_strings()?;
        let j_flat = map.get("j").ok_or("missing j")?.as_i64_vec()?;
        let j: Vec<[i16; 4]> = j_flat
            .chunks_exact(4)
            .map(|c| [c[0] as i16, c[1] as i16, c[2] as i16, c[3] as i16])
            .collect();
        let w_flat = map.get("w").ok_or("missing w")?.as_f32_vec()?;
        let w: Vec<[f32; 4]> = w_flat
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        let vcount = map
            .get("vcount")
            .ok_or("missing vcount")?
            .as_i64_vec()?
            .first()
            .copied()
            .unwrap_or(0) as usize;
        if vidx.len() != pos.len() || vidx.len() != j.len() || vidx.len() != w.len() {
            return Err("inconsistent weight_fixes array lengths".into());
        }

        let mut fx = WeightFixes {
            vidx,
            pos,
            bones,
            j,
            w,
            vcount,
            ..Default::default()
        };
        if let Some(rv) = map.get("ring_vidx") {
            let ring_vidx: Vec<i32> = rv.as_i64_vec()?.into_iter().map(|v| v as i32).collect();
            let ring_bones = map.get("ring_bones").ok_or("missing ring_bones")?.as_strings()?;
            let rj_flat = map.get("ring_j").ok_or("missing ring_j")?.as_i64_vec()?;
            let ring_j: Vec<[i16; 4]> = rj_flat
                .chunks_exact(4)
                .map(|c| [c[0] as i16, c[1] as i16, c[2] as i16, c[3] as i16])
                .collect();
            let rw_flat = map.get("ring_w").ok_or("missing ring_w")?.as_f32_vec()?;
            let ring_w: Vec<[f32; 4]> = rw_flat
                .chunks_exact(4)
                .map(|c| [c[0], c[1], c[2], c[3]])
                .collect();
            if ring_vidx.len() == ring_j.len() && ring_vidx.len() == ring_w.len() {
                fx.ring_vidx = ring_vidx;
                fx.ring_bones = ring_bones;
                fx.ring_j = ring_j;
                fx.ring_w = ring_w;
            }
        }
        Ok(fx)
    }
}

// =========================================================================
// Follow-Mesh, Staleness, Seam Ring & Nearest-Position Transfer
// =========================================================================

pub fn transform_fixes(fx: &WeightFixes, mat: &[[f64; 4]; 4]) -> WeightFixes {
    let mut out = fx.clone();
    for p in &mut out.pos {
        let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
        p[0] = (mat[0][0] * x + mat[0][1] * y + mat[0][2] * z + mat[0][3]) as f32;
        p[1] = (mat[1][0] * x + mat[1][1] * y + mat[1][2] * z + mat[1][3]) as f32;
        p[2] = (mat[2][0] * x + mat[2][1] * y + mat[2][2] * z + mat[2][3]) as f32;
    }
    out
}

pub fn fixes_follow_positions(fx: &WeightFixes, positions: &[[f64; 3]]) -> Option<WeightFixes> {
    if fx.count() == 0 || fx.vcount != positions.len() {
        return None;
    }
    if fx.vidx.iter().any(|&v| v < 0 || (v as usize) >= positions.len()) {
        return None;
    }
    let mut out = fx.clone();
    for (r, &v) in fx.vidx.iter().enumerate() {
        let p = positions[v as usize];
        out.pos[r] = [p[0] as f32, p[1] as f32, p[2] as f32];
    }
    Some(out)
}

pub fn transfer_too_small(old: Option<&WeightFixes>, new: Option<&WeightFixes>) -> bool {
    let n_old = old.map(|f| f.count()).unwrap_or(0);
    let n_new = new.map(|f| f.count()).unwrap_or(0);
    n_old > 0 && n_new < ((0.05 * n_old as f64) as usize).max(1)
}

pub fn same_vertices_moved(fx: &WeightFixes, positions: &[[f64; 3]]) -> bool {
    if fx.count() < 3 || fx.vcount != positions.len() {
        return false;
    }
    if fx.vidx.iter().any(|&v| v < 0 || (v as usize) >= positions.len()) {
        return false;
    }
    let n = fx.count() as f64;
    let mut mean_o = [0.0f64; 3];
    let mut mean_n = [0.0f64; 3];
    for (r, &v) in fx.vidx.iter().enumerate() {
        for k in 0..3 {
            mean_o[k] += fx.pos[r][k] as f64;
            mean_n[k] += positions[v as usize][k];
        }
    }
    for k in 0..3 {
        mean_o[k] /= n;
        mean_n[k] /= n;
    }
    let mut denom = 0.0f64;
    let mut num = 0.0f64;
    for (r, &v) in fx.vidx.iter().enumerate() {
        for k in 0..3 {
            let co = fx.pos[r][k] as f64 - mean_o[k];
            let cn = positions[v as usize][k] - mean_n[k];
            denom += co * co;
            num += co * cn;
        }
    }
    if denom <= 1e-12 {
        return false;
    }
    let s = num / denom;
    if s <= 1e-3 {
        return false;
    }
    let min_y = positions.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let max_y = positions.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let height = if max_y > min_y { max_y - min_y } else { 1.0 };

    let mut resids = Vec::with_capacity(fx.count());
    for (r, &v) in fx.vidx.iter().enumerate() {
        let mut d2 = 0.0f64;
        for k in 0..3 {
            let co = fx.pos[r][k] as f64 - mean_o[k];
            let cn = positions[v as usize][k] - mean_n[k];
            let diff = cn - s * co;
            d2 += diff * diff;
        }
        resids.push(d2.sqrt());
    }
    resids.sort_by(|a, b| a.total_cmp(b));
    let p95_idx = ((0.95 * (resids.len() - 1) as f64).round() as usize).min(resids.len() - 1);
    resids[p95_idx] <= SIMILARITY_TOL_FRAC * height
}

pub fn status_of(
    fx: Option<&WeightFixes>,
    vcount: usize,
    bones: &[String],
    positions: Option<&[[f64; 3]]>,
) -> &'static str {
    let Some(f) = fx.filter(|f| f.count() > 0) else {
        return "none";
    };
    if f.vcount != vcount || f.vidx.iter().any(|&v| v < 0 || (v as usize) >= vcount) {
        return "stale";
    }
    let known: HashSet<&str> = bones.iter().map(|s| s.as_str()).collect();
    if !f.bones.iter().all(|b| known.contains(b.as_str())) {
        return "stale";
    }
    if let Some(pos) = positions {
        if pos.len() == vcount {
            let min_y = pos.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            let max_y = pos.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
            let height = max_y - min_y;
            if height > 0.0 {
                let mut dists: Vec<f64> = f
                    .vidx
                    .iter()
                    .enumerate()
                    .map(|(r, &v)| {
                        let p = pos[v as usize];
                        let q = f.pos[r];
                        ((p[0] - q[0] as f64).powi(2)
                            + (p[1] - q[1] as f64).powi(2)
                            + (p[2] - q[2] as f64).powi(2))
                        .sqrt()
                    })
                    .collect();
                dists.sort_by(|a, b| a.total_cmp(b));
                let med = dists[dists.len() / 2];
                if med > POS_STALE_FRAC * height {
                    return "stale";
                }
            }
        }
    }
    "ok"
}

fn ring_distances(skin: &SkinData, vidx: &[i32], rings: usize) -> (Vec<usize>, Vec<usize>) {
    let (groups, ng) = weld_groups(&skin.positions);
    let adj = group_adjacency(&skin.faces, &groups, ng);
    let mut dist = vec![-1i32; ng];
    let mut front = Vec::new();
    let mut painted = vec![false; groups.len()];
    for &v in vidx {
        if v >= 0 && (v as usize) < groups.len() {
            let vi = v as usize;
            painted[vi] = true;
            let g = groups[vi];
            if dist[g] < 0 {
                dist[g] = 0;
                front.push(g);
            }
        }
    }
    for d in 1..=(rings as i32) {
        let mut next = Vec::new();
        for &u in &front {
            for &nb in &adj[u] {
                if dist[nb] < 0 {
                    dist[nb] = d;
                    next.push(nb);
                }
            }
        }
        front = next;
    }
    let mut out_v = Vec::new();
    let mut out_d = Vec::new();
    for v in 0..groups.len() {
        let dv = dist[groups[v]];
        if dv >= 1 && !painted[v] {
            out_v.push(v);
            out_d.push(dv as usize);
        }
    }
    (out_v, out_d)
}

pub fn capture_ring(
    fx: &WeightFixes,
    skin: &SkinData,
    prev: Option<&WeightFixes>,
) -> WeightFixes {
    let mut out = fx.clone();
    out.ring_vidx.clear();
    out.ring_bones.clear();
    out.ring_j.clear();
    out.ring_w.clear();
    if fx.count() == 0 {
        return out;
    }
    let (verts, _) = ring_distances(skin, &fx.vidx, RING_RINGS);
    if verts.is_empty() {
        return out;
    }
    let mut old_ring: HashMap<usize, Vec<(String, f64)>> = HashMap::new();
    if let Some(p) = prev {
        if p.ring_count() > 0 && p.vcount == skin.vcount {
            for (r, &v) in p.ring_vidx.iter().enumerate() {
                let mut infl = Vec::new();
                for c in 0..4 {
                    let b = p.ring_j[r][c];
                    let x = p.ring_w[r][c] as f64;
                    if b >= 0 && x > 0.0 {
                        if let Some(name) = p.ring_bones.get(b as usize) {
                            infl.push((name.clone(), x));
                        }
                    }
                }
                if !infl.is_empty() {
                    old_ring.insert(v as usize, infl);
                }
            }
        }
    }

    let mut rows: Vec<Vec<(String, f64)>> = Vec::with_capacity(verts.len());
    for &v in &verts {
        if let Some(prev_row) = old_ring.get(&v) {
            rows.push(prev_row.clone());
        } else {
            let mut infl = Vec::new();
            for c in 0..4 {
                let b = skin.joints[v][c];
                let x = skin.weights[v][c];
                if b >= 0 && x > 0.0 {
                    if let Some(name) = skin.bones.get(b as usize) {
                        infl.push((name.clone(), x));
                    }
                }
            }
            rows.push(infl);
        }
    }

    let mut names: Vec<String> = rows
        .iter()
        .flat_map(|r| r.iter().map(|(n, _)| n.clone()))
        .collect();
    names.sort();
    names.dedup();
    let nidx: HashMap<&str, i16> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i16))
        .collect();

    let mut rj = Vec::with_capacity(verts.len());
    let mut rw = Vec::with_capacity(verts.len());
    for row in &mut rows {
        row.sort_by(|a, b| b.1.total_cmp(&a.1));
        row.truncate(MAX_INFLUENCES);
        let tot: f64 = row.iter().map(|&(_, x)| x).sum();
        let norm = if tot > 0.0 { tot } else { 1.0 };
        let mut jr = [-1i16; 4];
        let mut wr = [0.0f32; 4];
        for (c, (n, x)) in row.iter().enumerate() {
            jr[c] = nidx[n.as_str()];
            wr[c] = (*x / norm) as f32;
        }
        rj.push(jr);
        rw.push(wr);
    }

    out.ring_vidx = verts.into_iter().map(|v| v as i32).collect();
    out.ring_bones = names;
    out.ring_j = rj;
    out.ring_w = rw;
    out
}

fn blend_ring(
    skin: &SkinData,
    fx: &WeightFixes,
    j: &mut [[i64; 4]],
    w: &mut [[f64; 4]],
) {
    if fx.ring_count() == 0 {
        return;
    }
    let name_idx: HashMap<&str, usize> = skin
        .bones
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut saved: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    for (r, &v) in fx.ring_vidx.iter().enumerate() {
        let mut infl = Vec::new();
        for c in 0..4 {
            let b = fx.ring_j[r][c];
            let x = fx.ring_w[r][c] as f64;
            if b >= 0 && x > 0.0 {
                if let Some(&bi) = fx.ring_bones.get(b as usize).and_then(|n| name_idx.get(n.as_str())) {
                    infl.push((bi, x));
                }
            }
        }
        if !infl.is_empty() {
            saved.insert(v as usize, infl);
        }
    }
    let (verts, dists) = ring_distances(skin, &fx.vidx, RING_RINGS);
    let nb = skin.bones.len();

    let mut blended_verts = Vec::new();
    let mut blended_dense = Vec::new();
    let mut fallbacks = Vec::new();
    for (v, d) in verts.into_iter().zip(dists.into_iter()) {
        let Some(sv_infl) = saved.get(&v) else {
            continue;
        };
        let mut auto = vec![0.0f64; nb];
        for c in 0..4 {
            let b = j[v][c];
            if b >= 0 && (b as usize) < nb && w[v][c] > 0.0 {
                auto[b as usize] += w[v][c];
            }
        }
        let sa: f64 = auto.iter().sum();
        if sa > 1e-12 {
            for val in &mut auto {
                *val /= sa;
            }
        }
        let mut sv = vec![0.0f64; nb];
        for &(bi, x) in sv_infl {
            sv[bi] += x;
        }
        let ss: f64 = sv.iter().sum();
        if ss > 1e-12 {
            for val in &mut sv {
                *val /= ss;
            }
        } else {
            sv.copy_from_slice(&auto);
        }
        let t = 1.0 - (d as f64) / ((RING_RINGS + 1) as f64);
        let row: Vec<f64> = (0..nb).map(|b| t * sv[b] + (1.0 - t) * auto[b]).collect();
        blended_verts.push(v);
        blended_dense.push(row);
        fallbacks.push(j[v][0].max(0) as usize);
    }
    if blended_verts.is_empty() {
        return;
    }
    let (jj, ww) = dense_to_rows(&blended_dense, Some(&fallbacks));
    for (idx, v) in blended_verts.into_iter().enumerate() {
        for c in 0..4 {
            j[v][c] = jj[idx][c] as i64;
            w[v][c] = ww[idx][c] as f64;
        }
    }
}

pub fn apply_rows(skin: &SkinData, fx: &WeightFixes) -> (Vec<[u16; 4]>, Vec<[f32; 4]>, usize) {
    let name_idx: HashMap<&str, usize> = skin
        .bones
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut j = skin.joints.clone();
    let mut w = skin.weights.clone();
    let mut applied = 0usize;

    for (r, &v_i32) in fx.vidx.iter().enumerate() {
        if v_i32 < 0 || (v_i32 as usize) >= j.len() {
            continue;
        }
        let v = v_i32 as usize;
        let mut rj = [0i64; 4];
        let mut rw = [0.0f64; 4];
        let mut k = 0usize;
        for c in 0..4 {
            let b = fx.j[r][c];
            let x = fx.w[r][c] as f64;
            if b >= 0 && x > 0.0 {
                if let Some(&bi) = fx.bones.get(b as usize).and_then(|n| name_idx.get(n.as_str())) {
                    if k < 4 {
                        rj[k] = bi as i64;
                        rw[k] = x;
                        k += 1;
                    }
                }
            }
        }
        if k == 0 {
            continue;
        }
        j[v] = rj;
        w[v] = rw;
        applied += 1;
    }

    blend_ring(skin, fx, &mut j, &mut w);
    let fallbacks: Vec<usize> = j.iter().map(|r| r[0].max(0) as usize).collect();
    let (jl, wl) = limit_rows(&j, &w, Some(&fallbacks));
    (jl, wl, applied)
}

pub fn apply_fixes(
    glb_bytes: &[u8],
    fx: Option<&WeightFixes>,
) -> Result<(Vec<u8>, WeightFixesReport), String> {
    let Some(f) = fx.filter(|f| f.count() > 0) else {
        return Ok((
            glb_bytes.to_vec(),
            WeightFixesReport {
                count: 0,
                status: "none".into(),
                applied: 0,
                vcount: None,
                mesh_vcount: None,
                ring: None,
                message: None,
            },
        ));
    };
    let skin = read_skin(glb_bytes)?;
    let st = status_of(Some(f), skin.vcount, &skin.bones, Some(&skin.positions));
    let mut rep = WeightFixesReport {
        count: f.count(),
        status: st.to_string(),
        applied: 0,
        vcount: Some(f.vcount),
        mesh_vcount: Some(skin.vcount),
        ring: None,
        message: None,
    };
    if st != "ok" {
        return Ok((glb_bytes.to_vec(), rep));
    }
    let (jl, wl, n) = apply_rows(&skin, f);
    rep.applied = n;
    rep.ring = Some(f.ring_count());
    let out = write_skin(glb_bytes, &jl, &wl)?;
    Ok((out, rep))
}

pub fn transfer_fixes(fx: &WeightFixes, skin: &SkinData, tol_frac: f64) -> WeightFixes {
    if fx.count() == 0 || skin.positions.is_empty() {
        return WeightFixes {
            vcount: skin.vcount,
            ..Default::default()
        };
    }
    let min_y = skin.positions.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let max_y = skin.positions.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let height = if max_y > min_y { max_y - min_y } else { 1.0 };
    let tol2 = (tol_frac * height).powi(2);

    let known: HashSet<&str> = skin.bones.iter().map(|s| s.as_str()).collect();
    let mut rows: HashMap<i32, ([f32; 3], Vec<(String, f64)>)> = HashMap::new();

    for (v, p) in skin.positions.iter().enumerate() {
        let mut best_r = None;
        let mut best_d2 = tol2;
        for (r, q) in fx.pos.iter().enumerate() {
            let d2 = (p[0] - q[0] as f64).powi(2)
                + (p[1] - q[1] as f64).powi(2)
                + (p[2] - q[2] as f64).powi(2);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_r = Some(r);
            }
        }
        if let Some(r) = best_r {
            let mut infl = Vec::new();
            for c in 0..4 {
                let b = fx.j[r][c];
                let x = fx.w[r][c] as f64;
                if b >= 0 && x > 0.0 {
                    if let Some(name) = fx.bones.get(b as usize) {
                        if known.contains(name.as_str()) {
                            infl.push((name.clone(), x));
                        }
                    }
                }
            }
            if !infl.is_empty() {
                rows.insert(v as i32, ([p[0] as f32, p[1] as f32, p[2] as f32], infl));
            }
        }
    }
    fixes_from_named(&rows, skin.vcount)
}

// =========================================================================
// High-Level Outfit Helpers (Routes, Session & Carry-Over)
// =========================================================================

pub fn fixes_path(outfit_dir: &Path) -> PathBuf {
    outfit_dir.join(FIXES_FILE)
}

/// Apply saved weight fixes automatically after every humanoid rig.
pub fn weight_fixes_after_rig(outfit_dir: &Path, rigged_bytes: Vec<u8>, rig_info: RigInfo) -> (Vec<u8>, RigInfo) {
    let fpath = fixes_path(outfit_dir);
    if !fpath.is_file() {
        return (rigged_bytes, rig_info);
    }
    weight_fixes_after_rig_bytes(load_fixes(&fpath, true), rigged_bytes, rig_info)
}

/// `weight_fixes_after_rig` on data: `fixes` as `load_fixes(.., strict=true)` read them (Ok(None):
/// no file). Returns the GLB and the rig info.
pub fn weight_fixes_after_rig_bytes(
    fixes: Result<Option<WeightFixes>, String>,
    rigged_bytes: Vec<u8>,
    mut rig_info: RigInfo,
) -> (Vec<u8>, RigInfo) {
    let fx = match fixes {
        Ok(Some(f)) => f,
        Ok(None) => return (rigged_bytes, rig_info),
        Err(msg) => {
            rig_info.weight_fixes = serde_json::to_value(WeightFixesReport {
                count: 0,
                status: "error".into(),
                applied: 0,
                vcount: None,
                mesh_vcount: None,
                ring: None,
                message: Some(msg),
            })
            .ok();
            return (rigged_bytes, rig_info);
        }
    };

    apply_fixes_to_rig(rigged_bytes, rig_info, &fx)
}

fn apply_fixes_to_rig(rigged_bytes: Vec<u8>, mut rig_info: RigInfo, fx: &WeightFixes) -> (Vec<u8>, RigInfo) {
    match apply_fixes(&rigged_bytes, Some(fx)) {
        Ok((out, rep)) => {
            rig_info.weight_fixes = serde_json::to_value(rep).ok();
            (out, rig_info)
        }
        Err(msg) => {
            rig_info.weight_fixes = serde_json::to_value(WeightFixesReport {
                count: fx.count(),
                status: "error".into(),
                applied: 0,
                vcount: None,
                mesh_vcount: None,
                ring: None,
                message: Some(msg),
            })
            .ok();
            (rigged_bytes, rig_info)
        }
    }
}

/// Pure bytes-in variant of `weight_fixes_after_rig`: accepts optional `weight_fixes.npz` bytes.
pub fn weight_fixes_after_rig_npz(
    fixes_npz: Option<&[u8]>,
    rigged_bytes: Vec<u8>,
    rig_info: RigInfo,
) -> (Vec<u8>, RigInfo) {
    weight_fixes_after_rig_bytes(load_fixes_bytes(fixes_npz), rigged_bytes, rig_info)
}

/// Pure bytes-in/bytes-out variant of `weight_fixes_follow_positions`: moves saved weight fixes'
/// bind positions with an edited mesh. Returns `Ok(Some(updated_npz))` when updated, or `Ok(None)`
/// when the fixes didn't match / weren't moved.
pub fn weight_fixes_follow_positions_bytes(
    fixes_npz: &[u8],
    positions: &[[f64; 3]],
) -> Result<Option<Vec<u8>>, crate::error::KernelError> {
    let fx = load_fixes_bytes(Some(fixes_npz))
        .map_err(crate::error::KernelError::invalid)?;
    let Some(fx) = fx else {
        return Ok(None);
    };
    let Some(moved) = fixes_follow_positions(&fx, positions) else {
        return Ok(None);
    };
    encode_fixes(&moved)
        .map(Some)
        .map_err(crate::error::KernelError::internal)
}

/// Move saved weight fixes' bind positions with a sculpt save or Fit-to-Height transform.
pub fn weight_fixes_follow_positions(outfit_dir: &Path, positions: &[[f64; 3]]) {
    let fpath = fixes_path(outfit_dir);
    if let Ok(raw) = fs::read(&fpath) {
        if let Ok(Some(updated)) = weight_fixes_follow_positions_bytes(&raw, positions) {
            let _ = super::fsio::atomic_write_bytes(&fpath, &updated);
        }
    }
}

fn kernel_err_to_http(err: crate::error::KernelError) -> (u16, String) {
    let status = match err.kind {
        crate::error::KernelErrorKind::InvalidInput => 400,
        crate::error::KernelErrorKind::NotFound => 404,
        crate::error::KernelErrorKind::Conflict => 409,
        crate::error::KernelErrorKind::Internal => 500,
    };
    (status, err.message)
}

/// Pure `KernelError` variant of `validate_save_rows` (zero HTTP status codes).
pub fn validate_save_rows_pure(
    skin: &SkinData,
    vertex_count: usize,
    bones: &[String],
    vidx: &[i32],
    jj: &[[u16; 4]],
    ww: &[[f64; 4]],
) -> Result<WeightFixes, crate::error::KernelError> {
    let req_bones = bones;
    if vertex_count != skin.vcount {
        return Err(crate::error::KernelError::conflict(
            "The rigged mesh changed since the viewer loaded it: reload and paint again.",
        ));
    }
    if vidx.is_empty() || vidx.len() != jj.len() || vidx.len() != ww.len() {
        return Err(crate::error::KernelError::invalid("No weight rows to save."));
    }
    if vidx.iter().any(|&v| v < 0 || (v as usize) >= skin.vcount)
        || ww.iter().any(|r| r.iter().any(|x| !x.is_finite()))
    {
        return Err(crate::error::KernelError::invalid("Weight rows out of range."));
    }

    let san: Vec<String> = skin.bones.iter().map(|n| sanitize_node_name(n)).collect();
    let mut remap = Vec::with_capacity(req_bones.len());
    for (i, name) in req_bones.iter().enumerate() {
        if san.get(i).map(|s| s == name).unwrap_or(false) {
            remap.push(i as i64);
        } else if let Some(pos) = san.iter().position(|s| s == name) {
            remap.push(pos as i64);
        } else {
            return Err(crate::error::KernelError::conflict(format!(
                "Bone '{}' is not in the rig any more: reload and paint again.",
                name
            )));
        }
    }
    if remap.is_empty() {
        remap.push(0);
    }
    let mut remapped_j = Vec::with_capacity(jj.len());
    for row in jj {
        let mut out = [0i64; 4];
        for c in 0..4 {
            let idx = row[c] as usize;
            if idx >= remap.len() {
                return Err(crate::error::KernelError::invalid(
                    "Weight rows refer to an unknown bone.",
                ));
            }
            out[c] = remap[idx];
        }
        remapped_j.push(out);
    }

    Ok(make_fixes(vidx, &skin.positions, &remapped_j, ww, &skin.bones, skin.vcount))
}

/// The checks and bone remapping of `decode_save_fixes` on decoded rows: the painted rows as weight
/// fixes (409 when the rig changed since the viewer loaded it).
pub fn validate_save_rows(
    skin: &SkinData,
    vertex_count: usize,
    bones: &[String],
    vidx: &[i32],
    jj: &[[u16; 4]],
    ww: &[[f64; 4]],
) -> Result<WeightFixes, (u16, String)> {
    validate_save_rows_pure(skin, vertex_count, bones, vidx, jj, ww).map_err(kernel_err_to_http)
}

fn fixes_kept_kernel_error(e: String) -> crate::error::KernelError {
    crate::error::KernelError::conflict(format!(
        "{}. The file was kept: Discard the weight fixes to start over.",
        e
    ))
}

/// Pure `KernelError` variant of `merge_saved_fixes` (zero HTTP status codes).
pub fn merge_saved_fixes_pure(
    old: Result<Option<WeightFixes>, String>,
    skin: &SkinData,
    new_fx: &WeightFixes,
) -> Result<(WeightFixes, usize), crate::error::KernelError> {
    let mut old = old.map_err(fixes_kept_kernel_error)?;
    let mut carried = 0usize;
    if let Some(ref o) = old {
        if status_of(Some(o), skin.vcount, &skin.bones, Some(&skin.positions)) == "stale" {
            let moved = transfer_fixes(o, skin, 0.012);
            if transfer_too_small(Some(o), Some(&moved)) {
                return Err(crate::error::KernelError::conflict(format!(
                    "The {} saved weight fixes do not match this mesh (it was rebuilt, moved or resized). Re-apply or Discard them first; they were kept.",
                    o.count()
                )));
            }
            carried = moved.count();
            old = Some(moved);
        }
    }
    let merged = merge_fixes(old.as_ref(), new_fx).map_err(crate::error::KernelError::invalid)?;
    let merged = capture_ring(&merged, skin, old.as_ref());
    Ok((merged, carried))
}

/// Pure bytes-in/bytes-out commit of weight fixes (zero disk I/O, zero HTTP status codes).
/// Returns `(patched_glb, merged_fixes_npz, report, carried_count)`.
pub fn commit_fixes_bytes(
    old_npz: Option<&[u8]>,
    glb_bytes: &[u8],
    skin: &SkinData,
    new_fx: &WeightFixes,
) -> Result<(Vec<u8>, Vec<u8>, WeightFixesReport, usize), crate::error::KernelError> {
    let (merged, carried) = merge_saved_fixes_pure(load_fixes_bytes(old_npz), skin, new_fx)?;
    let merged_npz = encode_fixes(&merged).map_err(crate::error::KernelError::internal)?;
    let (out, rep) = apply_fixes(glb_bytes, Some(&merged)).map_err(crate::error::KernelError::internal)?;
    Ok((out, merged_npz, rep, carried))
}

/// Merge `new_fx` into `weight_fixes.npz` (carrying stale fixes when valid), capture seam ring,
/// write `weight_fixes.npz`, and return `(patched_glb, report, carried_count)`.
pub fn commit_fixes(
    outfit_dir: &Path,
    glb_bytes: &[u8],
    skin: &SkinData,
    new_fx: &WeightFixes,
) -> Result<(Vec<u8>, WeightFixesReport, usize), (u16, String)> {
    let fpath = fixes_path(outfit_dir);
    let (merged, carried) = merge_saved_fixes(load_fixes(&fpath, true), skin, new_fx)?;
    save_fixes(&fpath, &merged).map_err(|e| (500, e))?;
    let (out, rep) = apply_fixes(glb_bytes, Some(&merged)).map_err(|e| (500, e))?;
    Ok((out, rep, carried))
}

/// What `commit_fixes` saves, on data: `new_fx` merged into the saved fixes `old` (as `load_fixes`
/// read them; carried onto the mesh first when stale), with the seam ring. Also the carried count.
pub fn merge_saved_fixes(
    old: Result<Option<WeightFixes>, String>,
    skin: &SkinData,
    new_fx: &WeightFixes,
) -> Result<(WeightFixes, usize), (u16, String)> {
    merge_saved_fixes_pure(old, skin, new_fx).map_err(kernel_err_to_http)
}

/// Pure `KernelError` variant of `weight_edit_rows` (zero HTTP status codes).
pub fn weight_edit_rows_pure(
    glb_bytes: &[u8],
    req: &WeightEditReq,
) -> Result<Option<(SkinData, WeightFixes, usize)>, crate::error::KernelError> {
    let skin = read_skin(glb_bytes).map_err(crate::error::KernelError::invalid)?;
    let fcols = if req.whole_parts {
        face_colours(glb_bytes, &skin)
    } else {
        None
    };
    let mut ed = SkinEdit::new(&skin, fcols);
    let b = match req.bone.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(name) => Some(resolve_bone(name, &skin.bones).map_err(crate::error::KernelError::invalid)?),
        None => None,
    };
    let center = match (&req.center, req.radius) {
        (Some(c), Some(r)) => {
            if c.len() != 3 || !(r > 0.0) || !r.is_finite() || c.iter().any(|x| !x.is_finite()) {
                return Err(crate::error::KernelError::invalid(
                    "region needs center [x, y, z] and radius > 0.",
                ));
            }
            Some(([c[0], c[1], c[2]], r))
        }
        _ => None,
    };

    let op = req.op.trim().to_ascii_lowercase();
    match op.as_str() {
        "smooth" => {
            if b.is_none() && center.is_none() {
                return Err(crate::error::KernelError::invalid(
                    "smooth needs a bone, a region or both.",
                ));
            }
            let mask = ed.region_mask(
                center.map(|(c, _)| c),
                center.map(|(_, r)| r),
                if center.is_some() { None } else { b },
                req.whole_parts,
            );
            ed.smooth(
                &mask,
                b,
                req.iterations.clamp(1, 20),
                req.strength.clamp(0.05, 1.0),
            );
        }
        "assign" => {
            let (Some(bone_i), Some((c, r))) = (b, center) else {
                return Err(crate::error::KernelError::invalid(
                    "assign needs a bone and a region (center, radius).",
                ));
            };
            let mask = ed.region_mask(Some(c), Some(r), None, req.whole_parts);
            ed.assign(&mask, bone_i);
        }
        _ => return Err(crate::error::KernelError::invalid("op must be smooth | assign.")),
    }

    let (vidx, jj_u16, ww_f32) = ed.changed_rows();
    if vidx.is_empty() {
        return Ok(None);
    }
    let jj: Vec<[i64; 4]> = jj_u16
        .iter()
        .map(|r| [r[0] as i64, r[1] as i64, r[2] as i64, r[3] as i64])
        .collect();
    let ww: Vec<[f64; 4]> = ww_f32
        .iter()
        .map(|r| [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64])
        .collect();
    let new_fx = make_fixes(&vidx, &skin.positions, &jj, &ww, &skin.bones, skin.vcount);
    let changed = vidx.len();
    Ok(Some((skin, new_fx, changed)))
}

/// Pure bytes-in/bytes-out smooth/assign weight edit (zero disk I/O, zero HTTP status codes).
/// Returns `Ok(Some((patched_glb, new_fixes_npz, changed, report, carried)))` or `Ok(None)`.
pub fn run_weight_edit_bytes(
    old_npz: Option<&[u8]>,
    glb_bytes: &[u8],
    req: &WeightEditReq,
) -> Result<Option<(Vec<u8>, Vec<u8>, usize, WeightFixesReport, usize)>, crate::error::KernelError> {
    let Some((skin, new_fx, changed)) = weight_edit_rows_pure(glb_bytes, req)? else {
        return Ok(None);
    };
    let (out, npz, rep, carried) = commit_fixes_bytes(old_npz, glb_bytes, &skin, &new_fx)?;
    Ok(Some((out, npz, changed, rep, carried)))
}

/// Execute `POST /mesh/weights/edit` (`smooth` or `assign`).
pub fn run_weight_edit(
    outfit_dir: &Path,
    glb_bytes: &[u8],
    req: &WeightEditReq,
) -> Result<(Option<Vec<u8>>, usize, Option<WeightFixesReport>, usize), (u16, String)> {
    let Some((skin, new_fx, changed)) = weight_edit_rows(glb_bytes, req)? else {
        return Ok((None, 0, None, 0));
    };
    let (out, rep, carried) = commit_fixes(outfit_dir, glb_bytes, &skin, &new_fx)?;
    Ok((Some(out), changed, Some(rep), carried))
}

/// The rows a smooth / assign edit changes, as weight fixes (with the skin and the changed count);
/// None when it changes nothing.
pub fn weight_edit_rows(
    glb_bytes: &[u8],
    req: &WeightEditReq,
) -> Result<Option<(SkinData, WeightFixes, usize)>, (u16, String)> {
    weight_edit_rows_pure(glb_bytes, req).map_err(kernel_err_to_http)
}

/// Pure `KernelError` variant of `reapplied_fixes` (zero HTTP status codes).
pub fn reapplied_fixes_pure(
    fixes: Result<Option<WeightFixes>, String>,
    glb_bytes: &[u8],
) -> Result<(WeightFixes, usize), crate::error::KernelError> {
    let mut fx = fixes
        .map_err(fixes_kept_kernel_error)?
        .filter(|f| f.count() > 0)
        .ok_or_else(|| crate::error::KernelError::invalid("This outfit has no saved weight fixes."))?;

    let skin = read_skin(glb_bytes).map_err(crate::error::KernelError::invalid)?;
    let before = fx.count();
    if status_of(Some(&fx), skin.vcount, &skin.bones, Some(&skin.positions)) == "stale" {
        let mut moved = transfer_fixes(&fx, &skin, 0.012);
        if transfer_too_small(Some(&fx), Some(&moved)) {
            let same_mesh = status_of(Some(&fx), skin.vcount, &skin.bones, None) == "ok"
                && same_vertices_moved(&fx, &skin.positions);
            if !same_mesh {
                return Err(crate::error::KernelError::conflict(format!(
                    "Only {} of the {} painted vertices were found on this mesh (it was rebuilt, moved or resized). The weight fixes were kept unchanged; Discard them to start over.",
                    moved.count(),
                    before
                )));
            }
            if let Some(followed) = fixes_follow_positions(&fx, &skin.positions) {
                moved = followed;
            }
        }
        fx = moved;
    }
    fx = capture_ring(&fx, &skin, Some(&fx));
    Ok((fx, before))
}

/// Pure bytes-in/bytes-out reapply of saved weight fixes (zero disk I/O, zero HTTP status codes).
/// Returns `(patched_glb, updated_fixes_npz, report, before_count)`.
pub fn reapply_fixes_bytes(
    old_npz: Option<&[u8]>,
    glb_bytes: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, WeightFixesReport, usize), crate::error::KernelError> {
    let (fx, before) = reapplied_fixes_pure(load_fixes_bytes(old_npz), glb_bytes)?;
    let npz = encode_fixes(&fx).map_err(crate::error::KernelError::internal)?;
    let (out, rep) = apply_fixes(glb_bytes, Some(&fx)).map_err(crate::error::KernelError::internal)?;
    Ok((out, npz, rep, before))
}

/// Execute `POST /mesh/weights/reapply` (transfer stale fixes onto rebuilt mesh).
pub fn reapply_fixes_on_glb(
    outfit_dir: &Path,
    glb_bytes: &[u8],
) -> Result<(Vec<u8>, WeightFixesReport, usize), (u16, String)> {
    let fpath = fixes_path(outfit_dir);
    let (fx, before) = reapplied_fixes(load_fixes(&fpath, true), glb_bytes)?;
    save_fixes(&fpath, &fx).map_err(|e| (500, e))?;
    let (out, rep) = apply_fixes(glb_bytes, Some(&fx)).map_err(|e| (500, e))?;
    Ok((out, rep, before))
}

/// What `reapply_fixes_on_glb` saves, on data: the saved fixes `fixes` (as `load_fixes` read them)
/// moved onto the rigged mesh `glb_bytes`, with the seam ring, and their count before.
pub fn reapplied_fixes(
    fixes: Result<Option<WeightFixes>, String>,
    glb_bytes: &[u8],
) -> Result<(WeightFixes, usize), (u16, String)> {
    reapplied_fixes_pure(fixes, glb_bytes).map_err(kernel_err_to_http)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{write_glb_bytes, MeshData};
    use crate::rig3d::{assemble_rig_glb, RigBinding, MIXAMO_22_SPEC};

    fn test_rigged_glb() -> Vec<u8> {
        let mesh = MeshData {
            positions: vec![
                [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.9, 0.0],
                [-0.5, 1.4, 0.0], [0.5, 1.4, 0.0], [0.0, 1.8, 0.0],
            ],
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: vec![0, 1, 2, 2, 3, 5, 2, 5, 4],
            texture_png: None,
            alpha_cutout: false,
        };
        let raw = write_glb_bytes(&mesh).unwrap();
        let binding = RigBinding {
            bones: MIXAMO_22_SPEC.iter().map(|(name, _)| name.to_string()).collect(),
            parents: MIXAMO_22_SPEC.iter().map(|(_, p)| *p).collect(),
            joint_positions: (0..22).map(|j| [0.0, 0.08 * j as f32, 0.0]).collect(),
            joints: vec![[0, 0, 0, 0]; 6], weights: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        };
        assemble_rig_glb(&raw, &binding, "mixamo_22", false, None, Some(&[]), &[], false)
            .unwrap()
            .0
    }

    #[test]
    fn test_bone_names_and_sanitization() {
        assert_eq!(friendly_bone_name("mixamorig:LeftArm"), "UpperArm.L");
        assert_eq!(friendly_bone_name("mixamorig:Spine2"), "Chest");
        assert_eq!(sanitize_node_name("mixamorig:LeftArm"), "mixamorigLeftArm");
        assert_eq!(mirror_bone_name("mixamorig:LeftUpLeg"), "mixamorig:RightUpLeg");
        let names = vec!["mixamorig:Hips".to_string(), "mixamorig:LeftArm".to_string()];
        assert_eq!(resolve_bone("UpperArm.L", &names).unwrap(), 1);
        assert_eq!(resolve_bone("LeftArm", &names).unwrap(), 1);
    }

    #[test]
    fn test_skin_edit_and_npz_roundtrip() {
        let glb = test_rigged_glb();
        let skin = read_skin(&glb).unwrap();
        assert_eq!(skin.vcount, 6);
        assert_eq!(skin.bones.len(), 22);

        let mut ed = SkinEdit::new(&skin, None);
        let mask = ed.region_mask(Some([0.0, 1.8, 0.0]), Some(0.15), None, false);
        assert!(ed.assign(&mask, 5) > 0);
        let (vidx, jj_u16, ww_f32) = ed.changed_rows();
        assert!(!vidx.is_empty());

        let jj: Vec<[i64; 4]> = jj_u16.iter().map(|r| [r[0] as i64, r[1] as i64, r[2] as i64, r[3] as i64]).collect();
        let ww: Vec<[f64; 4]> = ww_f32.iter().map(|r| [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64]).collect();
        let fx = make_fixes(&vidx, &skin.positions, &jj, &ww, &skin.bones, skin.vcount);
        let fx = capture_ring(&fx, &skin, None);

        let tmp_dir = std::env::temp_dir().join("polysprite_wp_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let fpath = tmp_dir.join(FIXES_FILE);
        save_fixes(&fpath, &fx).unwrap();
        let loaded = load_fixes(&fpath, true).unwrap().unwrap();
        assert_eq!(loaded.count(), fx.count());
        assert_eq!(loaded.vcount, fx.vcount);
        assert_eq!(loaded.ring_count(), fx.ring_count());

        let (patched, rep) = apply_fixes(&glb, Some(&loaded)).unwrap();
        assert_eq!(rep.status, "ok");
        assert_eq!(rep.applied, fx.count());
        let skin2 = read_skin(&patched).unwrap();
        assert_eq!(skin2.joints[5][0], 5);
        assert!((skin2.weights[5][0] - 1.0).abs() < 1e-5);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_weight_paint_pure_bytes_and_kernel_error_kinds() {
        let glb = test_rigged_glb();
        let req = WeightEditReq {
            outfit_id: None,
            op: "assign".into(),
            bone: Some("Head".into()),
            center: Some(vec![0.0, 1.8, 0.0]),
            radius: Some(0.15),
            iterations: 1,
            strength: 1.0,
            whole_parts: false,
        };
        let (patched_glb, fixes_npz, changed, rep, carried) =
            run_weight_edit_bytes(None, &glb, &req).unwrap().expect("edit should change head vertex");
        assert!(changed >= 1);
        assert_eq!(carried, 0);
        assert_eq!(rep.status, "ok");

        // Reapply purely on bytes
        let (re_glb, _re_npz, re_rep, before) =
            reapply_fixes_bytes(Some(&fixes_npz), &patched_glb).unwrap();
        assert_eq!(before, changed);
        assert_eq!(re_rep.status, "ok");
        assert!(!re_glb.is_empty());

        // Error kinds have domain semantics (Conflict vs InvalidInput, zero HTTP codes)
        let skin = read_skin(&glb).unwrap();
        let conflict = validate_save_rows_pure(&skin, skin.vcount + 1, &[], &[], &[], &[]).unwrap_err();
        assert_eq!(conflict.kind, crate::error::KernelErrorKind::Conflict);
        let bad = validate_save_rows_pure(&skin, skin.vcount, &[], &[], &[], &[]).unwrap_err();
        assert_eq!(bad.kind, crate::error::KernelErrorKind::InvalidInput);
    }
}
