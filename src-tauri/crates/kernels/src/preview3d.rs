//! Headless CPU preview renderer for agents.
//!
//! Renders GLB meshes to PNG views with zero GPU/GL context:
//! - Full glTF 2.0 node hierarchy, generic skinning (`skins`/`JOINTS_0`/`WEIGHTS_0`),
//!   and animation clip sampling (`LINEAR` / `STEP` / `CUBICSPLINE`) — works for both
//!   22-bone Mixamo character rigs and prop Parts & Motion rigs.
//! - Orthographic z-buffer rasterizer with 2x supersampling (box filter downscale),
//!   nearest-neighbor pixel-art texture sampling, slight Lambert shading or warm clay,
//!   wireframe edge overlay, and `alphaMode == "MASK"` cutout + `!doubleSided` backface culling.
//! - Labelled contact sheets rendered with a compact zero-dependency 5x7 ASCII bitmap font.

use std::collections::HashMap;
use std::io::Cursor;

use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::KernelError;
use crate::rig3d::read_accessor_f32;

pub const BG: [u8; 3] = [36, 36, 42];
const SHEET_BG: [u8; 3] = [24, 24, 28];
const UNSEEN_MAGENTA: [u8; 3] = [255, 44, 186];

pub fn view_yaw_and_label(raw: &str) -> Option<(f32, &'static str)> {
    let key = raw
        .trim()
        .to_ascii_lowercase()
        .replace("3/4", "three_quarter")
        .replace([' ', '-'], "_");
    match key.as_str() {
        "front" => Some((0.0, "front")),
        "three_quarter" => Some((-45.0, "3/4")),
        "side" => Some((-90.0, "side (left)")),
        "back" => Some((180.0, "back")),
        "right" => Some((90.0, "side (right)")),
        "three_quarter_back" => Some((-135.0, "3/4 back")),
        _ => None,
    }
}

/// Resolve a named view to `(yaw_deg, pitch_deg, label)`, including `"top"` and `"under"`.
/// Horizontal views use `default_pitch_deg`.
pub fn view_angles_and_label(raw: &str, default_pitch_deg: f32) -> Option<(f32, f32, &'static str)> {
    let key = raw
        .trim()
        .to_ascii_lowercase()
        .replace("3/4", "three_quarter")
        .replace([' ', '-'], "_");
    match key.as_str() {
        "top" => Some((0.0, 90.0, "top")),
        "under" | "bottom" => Some((0.0, -90.0, "under")),
        _ => view_yaw_and_label(raw).map(|(yaw, label)| (yaw, default_pitch_deg, label)),
    }
}

pub const ALL_VIEW_NAMES: &str = "front, three_quarter, side, back, right, three_quarter_back, top, under";

// --------------------------------------------------------------------------- Math helpers (4x4 row-major)

type Mat4 = [[f32; 4]; 4];
type Mat3 = [[f32; 3]; 3];

fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][0] * b[0][c]
                + a[r][1] * b[1][c]
                + a[r][2] * b[2][c]
                + a[r][3] * b[3][c];
        }
    }
    out
}

fn mat4_from_col_major(arr: &[f32; 16]) -> Mat4 {
    // glTF stores 4x4 matrices in column-major order; transpose to row-major.
    [
        [arr[0], arr[4], arr[8], arr[12]],
        [arr[1], arr[5], arr[9], arr[13]],
        [arr[2], arr[6], arr[10], arr[14]],
        [arr[3], arr[7], arr[11], arr[15]],
    ]
}

fn quat_to_mat3(q: [f32; 4]) -> Mat3 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt() + 1e-12;
    let (x, y, z, w) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn trs_to_mat4(t: [f32; 3], r: [f32; 4], s: [f32; 3]) -> Mat4 {
    let rm = quat_to_mat3(r);
    [
        [rm[0][0] * s[0], rm[0][1] * s[1], rm[0][2] * s[2], t[0]],
        [rm[1][0] * s[0], rm[1][1] * s[1], rm[1][2] * s[2], t[1]],
        [rm[2][0] * s[0], rm[2][1] * s[1], rm[2][2] * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_vec(m: &Mat3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_t_vec(m: &Mat3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn rot_y(deg: f32) -> Mat3 {
    let a = deg.to_radians();
    let (c, s) = (a.cos(), a.sin());
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn rot_x(deg: f32) -> Mat3 {
    let a = deg.to_radians();
    let (c, s) = (a.cos(), a.sin());
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

fn unit3(x: f32, y: f32, z: f32) -> [f32; 3] {
    let l = (x * x + y * y + z * z).sqrt().max(1e-12);
    [x / l, y / l, z / l]
}

// --------------------------------------------------------------------------- GLB parsing (with nodes, skins, clips)

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[derive(Clone)]
struct RestNode {
    translation: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
    matrix: Option<Mat4>,
}

#[derive(Clone)]
struct Track {
    times: Vec<f32>,
    values: Vec<Vec<f32>>,
    interp: String,
}

impl Track {
    fn sample(&self, t: f32) -> Vec<f32> {
        if self.times.is_empty() || self.values.is_empty() {
            return Vec::new();
        }
        if self.times.len() == 1 || t <= self.times[0] {
            return self.values[0].clone();
        }
        let last = self.times.len() - 1;
        if t >= self.times[last] {
            return self.values[last].clone();
        }
        let idx = match self.times.binary_search_by(|v| v.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Less)) {
            Ok(i) => return self.values[i].clone(),
            Err(i) => i.saturating_sub(1),
        };
        if self.interp == "STEP" {
            return self.values[idx].clone();
        }
        let dt = (self.times[idx + 1] - self.times[idx]).max(1e-9);
        let f = (t - self.times[idx]) / dt;
        let a = &self.values[idx];
        let b = &self.values[idx + 1];
        if a.len() == 4 {
            let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            let sign = if dot < 0.0 { -1.0 } else { 1.0 };
            let mut v = [
                a[0] * (1.0 - f) + sign * b[0] * f,
                a[1] * (1.0 - f) + sign * b[1] * f,
                a[2] * (1.0 - f) + sign * b[2] * f,
                a[3] * (1.0 - f) + sign * b[3] * f,
            ];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt().max(1e-12);
            for x in &mut v {
                *x /= n;
            }
            v.to_vec()
        } else {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| x * (1.0 - f) + y * f)
                .collect()
        }
    }
}

struct ClipData {
    duration: f32,
    /// node_index -> (translation, rotation, scale)
    channels: HashMap<usize, (Option<Track>, Option<Track>, Option<Track>)>,
}

struct MeshNodeSpan {
    node_idx: usize,
    base: usize,
    count: usize,
    skinned: bool,
}

pub struct Model {
    parent: Vec<i32>,
    rest: Vec<RestNode>,
    v0: Vec<[f32; 3]>,
    faces: Vec<[usize; 3]>,
    uvs: Vec<[f32; 2]>,
    has_uvs: bool,
    textures: Vec<RgbImage>,
    /// Per-texture opaque alpha mask (`width * height` bools) if texture has transparency.
    tex_alpha: Vec<Option<(usize, usize, Vec<bool>)>>,
    face_tex: Vec<i32>,
    face_cutout: Vec<bool>,
    face_cull: Vec<bool>,
    mesh_nodes: Vec<MeshNodeSpan>,
    joints: Vec<[usize; 4]>,
    weights: Vec<[f32; 4]>,
    skin_nodes: Vec<usize>,
    ibm: Vec<Mat4>,
    clip_order: Vec<String>,
    clips: HashMap<String, ClipData>,
}

impl Model {
    pub fn from_glb_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 20 || &data[0..4] != b"glTF" {
            return Err("Not a valid GLB file.".into());
        }
        let json_len = read_u32_le(data, 12) as usize;
        if &data[16..20] != b"JSON" || 20 + json_len > data.len() {
            return Err("Corrupt GLB JSON chunk.".into());
        }
        let gltf: Value = serde_json::from_slice(&data[20..20 + json_len])
            .map_err(|e| format!("GLB JSON parse: {}", e))?;

        let bin_off = 20 + json_len;
        let bin: &[u8] =
            if bin_off + 8 <= data.len() && &data[bin_off + 4..bin_off + 8] == b"BIN\0" {
                let bin_len = read_u32_le(data, bin_off) as usize;
                let end = (bin_off + 8 + bin_len).min(data.len());
                &data[bin_off + 8..end]
            } else {
                &[]
            };

        let nodes = gltf["nodes"].as_array().cloned().unwrap_or_default();
        let n_nodes = nodes.len();
        let mut parent = vec![-1i32; n_nodes];
        let mut rest = Vec::with_capacity(n_nodes);
        for (i, nd) in nodes.iter().enumerate() {
            if let Some(ch) = nd["children"].as_array() {
                for c in ch {
                    if let Some(ci) = c.as_u64() {
                        if (ci as usize) < n_nodes {
                            parent[ci as usize] = i as i32;
                        }
                    }
                }
            }
            let t = parse_vec3(&nd["translation"], [0.0, 0.0, 0.0]);
            let r = parse_vec4(&nd["rotation"], [0.0, 0.0, 0.0, 1.0]);
            let s = parse_vec3(&nd["scale"], [1.0, 1.0, 1.0]);
            let matrix = nd["matrix"].as_array().and_then(|arr| {
                if arr.len() == 16 {
                    let mut m = [0.0f32; 16];
                    for (k, v) in arr.iter().enumerate() {
                        m[k] = v.as_f64().unwrap_or(0.0) as f32;
                    }
                    Some(mat4_from_col_major(&m))
                } else {
                    None
                }
            });
            rest.push(RestNode {
                translation: t,
                rotation: r,
                scale: s,
                matrix,
            });
        }

        let mut textures: Vec<RgbImage> = Vec::new();
        let mut tex_alpha: Vec<Option<(usize, usize, Vec<bool>)>> = Vec::new();
        let mut tex_of_mat: HashMap<usize, i32> = HashMap::new();

        let mut load_material_tex = |mi: Option<usize>| -> (i32, bool) {
            let Some(mi) = mi else { return (-1, false) };
            if let Some(&cached) = tex_of_mat.get(&mi) {
                let has_a = cached >= 0 && tex_alpha[cached as usize].is_some();
                return (cached, has_a);
            }
            let mut tid = -1i32;
            let mut has_a = false;
            if let Some(mat) = gltf["materials"].get(mi) {
                if let Some(tex_idx) = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64() {
                    if let Some(src_idx) = gltf["textures"].get(tex_idx as usize).and_then(|t| t["source"].as_u64()) {
                        if let Some(bv_idx) = gltf["images"].get(src_idx as usize).and_then(|im| im["bufferView"].as_u64()) {
                            if let Some(bv) = gltf["bufferViews"].get(bv_idx as usize) {
                                let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
                                let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
                                if off <= bin.len() && len <= bin.len() - off {
                                    if let Ok(dyn_im) = image::load_from_memory(&bin[off..off + len]) {
                                        let rgb = dyn_im.to_rgb8();
                                        let rgba = dyn_im.to_rgba8();
                                        let (tw, th) = (rgba.width() as usize, rgba.height() as usize);
                                        let mask: Vec<bool> = rgba.pixels().map(|p| p[3] >= 128).collect();
                                        let all_opaque = mask.iter().all(|&b| b);
                                        has_a = !all_opaque;
                                        textures.push(rgb);
                                        tex_alpha.push(if all_opaque { None } else { Some((tw, th, mask)) });
                                        tid = (textures.len() - 1) as i32;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            tex_of_mat.insert(mi, tid);
            (tid, has_a)
        };

        let material_cutout = |mi: Option<usize>| -> (bool, bool) {
            let Some(mi) = mi else { return (false, false) };
            let Some(mat) = gltf["materials"].get(mi) else {
                return (false, false);
            };
            let mask = mat["alphaMode"].as_str().unwrap_or("OPAQUE") == "MASK";
            let double_sided = mat["doubleSided"].as_bool().unwrap_or(false);
            (mask, mask && !double_sided)
        };

        let mut v0: Vec<[f32; 3]> = Vec::new();
        let mut faces: Vec<[usize; 3]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut has_uvs = false;
        let mut joints: Vec<[usize; 4]> = Vec::new();
        let mut weights: Vec<[f32; 4]> = Vec::new();
        let mut face_tex: Vec<i32> = Vec::new();
        let mut face_cutout: Vec<bool> = Vec::new();
        let mut face_cull: Vec<bool> = Vec::new();
        let mut mesh_nodes: Vec<MeshNodeSpan> = Vec::new();
        let mut skin_index: Option<usize> = None;

        for (ni, node) in nodes.iter().enumerate() {
            let Some(mesh_idx) = node["mesh"].as_u64().map(|x| x as usize) else {
                continue;
            };
            let node_skin = node["skin"].as_u64().map(|x| x as usize);
            if node_skin.is_some() && skin_index.is_none() {
                skin_index = node_skin;
            }
            let Some(prims) = gltf["meshes"]
                .get(mesh_idx)
                .and_then(|m| m["primitives"].as_array())
            else {
                continue;
            };
            for prim in prims {
                let mode = prim["mode"].as_u64().unwrap_or(4);
                if mode != 4 {
                    continue;
                }
                let Some(pos_idx) = prim["attributes"]["POSITION"].as_u64().map(|x| x as usize) else {
                    continue;
                };
                let (pos_raw, cnt, 3) = read_accessor_f32(&gltf, bin, pos_idx)? else {
                    return Err("POSITION must be VEC3".into());
                };
                let base = v0.len();
                for i in 0..cnt {
                    v0.push([pos_raw[i * 3], pos_raw[i * 3 + 1], pos_raw[i * 3 + 2]]);
                }

                if let Some(uv_idx) = prim["attributes"]["TEXCOORD_0"].as_u64().map(|x| x as usize) {
                    if let Ok((uv_raw, ucnt, 2)) = read_accessor_f32(&gltf, bin, uv_idx) {
                        has_uvs = true;
                        for i in 0..cnt {
                            if i < ucnt {
                                uvs.push([uv_raw[i * 2], uv_raw[i * 2 + 1]]);
                            } else {
                                uvs.push([0.0, 0.0]);
                            }
                        }
                    } else {
                        uvs.resize(base + cnt, [0.0, 0.0]);
                    }
                } else {
                    uvs.resize(base + cnt, [0.0, 0.0]);
                }

                let mut is_skinned = false;
                if node_skin.is_some() {
                    if let (Some(j_idx), Some(w_idx)) = (
                        prim["attributes"]["JOINTS_0"].as_u64().map(|x| x as usize),
                        prim["attributes"]["WEIGHTS_0"].as_u64().map(|x| x as usize),
                    ) {
                        if let (Ok((j_raw, jcnt, jnc)), Ok((w_raw, wcnt, wnc))) = (
                            read_accessor_f32(&gltf, bin, j_idx),
                            read_accessor_f32(&gltf, bin, w_idx),
                        ) {
                            is_skinned = true;
                            for i in 0..cnt {
                                let mut jj = [0usize; 4];
                                let mut ww = [0.0f32; 4];
                                if i < jcnt && i < wcnt {
                                    let kmax = jnc.min(wnc).min(4);
                                    let mut sum = 0.0f32;
                                    for k in 0..kmax {
                                        jj[k] = j_raw[i * jnc + k].max(0.0) as usize;
                                        ww[k] = w_raw[i * wnc + k].max(0.0);
                                        sum += ww[k];
                                    }
                                    if sum > 1e-12 {
                                        for k in 0..kmax {
                                            ww[k] /= sum;
                                        }
                                    }
                                }
                                joints.push(jj);
                                weights.push(ww);
                            }
                        }
                    }
                }
                if !is_skinned {
                    joints.resize(base + cnt, [0; 4]);
                    weights.resize(base + cnt, [0.0; 4]);
                }

                let prim_faces: Vec<[usize; 3]> =
                    if let Some(i_idx) = prim["indices"].as_u64().map(|x| x as usize) {
                        let (iraw, icnt, _) = read_accessor_f32(&gltf, bin, i_idx)?;
                        (0..icnt / 3)
                            .map(|f| {
                                [
                                    base + iraw[f * 3] as usize,
                                    base + iraw[f * 3 + 1] as usize,
                                    base + iraw[f * 3 + 2] as usize,
                                ]
                            })
                            .collect()
                    } else {
                        (0..cnt / 3)
                            .map(|f| [base + f * 3, base + f * 3 + 1, base + f * 3 + 2])
                            .collect()
                    };

                let mat_idx = prim["material"].as_u64().map(|x| x as usize);
                let (tid, has_alpha_tex) = load_material_tex(mat_idx);
                let (mcut, mcull) = material_cutout(mat_idx);
                for tri in prim_faces {
                    faces.push(tri);
                    face_tex.push(tid);
                    face_cutout.push(mcut && has_alpha_tex);
                    face_cull.push(mcull);
                }

                mesh_nodes.push(MeshNodeSpan {
                    node_idx: ni,
                    base,
                    count: cnt,
                    skinned: is_skinned,
                });
            }
        }

        if v0.is_empty() || faces.is_empty() {
            return Err("The GLB has no triangle mesh.".into());
        }

        let mut skin_nodes: Vec<usize> = Vec::new();
        let mut ibm: Vec<Mat4> = Vec::new();
        if let Some(si) = skin_index {
            if let Some(skin) = gltf["skins"].get(si) {
                if let Some(jarr) = skin["joints"].as_array() {
                    skin_nodes = jarr.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
                }
                if let Some(ibm_idx) = skin["inverseBindMatrices"].as_u64().map(|x| x as usize) {
                    if let Ok((raw, cnt, 16)) = read_accessor_f32(&gltf, bin, ibm_idx) {
                        for i in 0..cnt {
                            let mut arr = [0.0f32; 16];
                            arr.copy_from_slice(&raw[i * 16..(i + 1) * 16]);
                            ibm.push(mat4_from_col_major(&arr));
                        }
                    }
                }
                while ibm.len() < skin_nodes.len() {
                    ibm.push(mat4_identity());
                }
            }
        }

        let mut clip_order: Vec<String> = Vec::new();
        let mut clips: HashMap<String, ClipData> = HashMap::new();
        if let Some(anims) = gltf["animations"].as_array() {
            for (ai, anim) in anims.iter().enumerate() {
                let mut ch_map: HashMap<usize, (Option<Track>, Option<Track>, Option<Track>)> =
                    HashMap::new();
                let mut dur = 0.0f32;
                let samplers = anim["samplers"].as_array();
                if let (Some(chans), Some(samps)) = (anim["channels"].as_array(), samplers) {
                    for c in chans {
                        let Some(target_node) = c["target"]["node"].as_u64().map(|x| x as usize) else {
                            continue;
                        };
                        let path = c["target"]["path"].as_str().unwrap_or("");
                        if !matches!(path, "translation" | "rotation" | "scale") {
                            continue;
                        }
                        let Some(samp_idx) = c["sampler"].as_u64().map(|x| x as usize) else {
                            continue;
                        };
                        let Some(samp) = samps.get(samp_idx) else {
                            continue;
                        };
                        let (Some(in_acc), Some(out_acc)) = (
                            samp["input"].as_u64().map(|x| x as usize),
                            samp["output"].as_u64().map(|x| x as usize),
                        ) else {
                            continue;
                        };
                        let Ok((times, t_cnt, _)) = read_accessor_f32(&gltf, bin, in_acc) else {
                            continue;
                        };
                        let Ok((vals_raw, v_cnt, v_nc)) = read_accessor_f32(&gltf, bin, out_acc) else {
                            continue;
                        };
                        let interp = samp["interpolation"].as_str().unwrap_or("LINEAR").to_string();
                        let mut values: Vec<Vec<f32>> = Vec::with_capacity(t_cnt);
                        if interp == "CUBICSPLINE" && v_cnt >= t_cnt * 3 {
                            for k in 0..t_cnt {
                                let mid = (k * 3 + 1) * v_nc;
                                values.push(vals_raw[mid..mid + v_nc].to_vec());
                            }
                        } else {
                            for k in 0..t_cnt.min(v_cnt) {
                                let s = k * v_nc;
                                values.push(vals_raw[s..s + v_nc].to_vec());
                            }
                        }
                        if let Some(&tmax) = times.iter().max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)) {
                            dur = dur.max(tmax);
                        }
                        let tr = Track { times, values, interp };
                        let entry = ch_map.entry(target_node).or_insert((None, None, None));
                        match path {
                            "translation" => entry.0 = Some(tr),
                            "rotation" => entry.1 = Some(tr),
                            "scale" => entry.2 = Some(tr),
                            _ => {}
                        }
                    }
                }
                let name = anim["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("clip{}", ai));
                if !clips.contains_key(&name) {
                    clip_order.push(name.clone());
                }
                clips.insert(name, ClipData { duration: dur, channels: ch_map });
            }
        }

        Ok(Self {
            parent,
            rest,
            v0,
            faces,
            uvs,
            has_uvs,
            textures,
            tex_alpha,
            face_tex,
            face_cutout,
            face_cull,
            mesh_nodes,
            joints,
            weights,
            skin_nodes,
            ibm,
            clip_order,
            clips,
        })
    }

    pub fn clip_names(&self) -> Vec<String> {
        self.clip_order.clone()
    }

    pub fn find_clip(&self, name: &str) -> Option<String> {
        let q = name.trim();
        if q.is_empty() {
            return None;
        }
        if self.clips.contains_key(q) {
            return Some(q.to_string());
        }
        let low = q.to_ascii_lowercase();
        for k in &self.clip_order {
            if k.to_ascii_lowercase() == low {
                return Some(k.clone());
            }
        }
        for k in &self.clip_order {
            if k.to_ascii_lowercase().contains(&low) {
                return Some(k.clone());
            }
        }
        None
    }

    fn node_world(&self, clip: Option<&ClipData>, t: f32) -> Vec<Mat4> {
        let n = self.rest.len();
        let mut world: Vec<Option<Mat4>> = vec![None; n];

        fn eval(
            i: usize,
            rest: &[RestNode],
            parent: &[i32],
            clip: Option<&ClipData>,
            t: f32,
            world: &mut [Option<Mat4>],
        ) -> Mat4 {
            if let Some(m) = world[i] {
                return m;
            }
            let r = &rest[i];
            let tr = clip.and_then(|c| c.channels.get(&i));
            let local = if let (Some(mat), None) = (r.matrix, tr) {
                mat
            } else {
                let mut trans = r.translation;
                let mut rot = r.rotation;
                let mut scl = r.scale;
                if let Some((ct, cr, cs)) = tr {
                    if let Some(track) = ct {
                        let v = track.sample(t);
                        if v.len() >= 3 {
                            trans = [v[0], v[1], v[2]];
                        }
                    }
                    if let Some(track) = cr {
                        let v = track.sample(t);
                        if v.len() >= 4 {
                            rot = [v[0], v[1], v[2], v[3]];
                        }
                    }
                    if let Some(track) = cs {
                        let v = track.sample(t);
                        if v.len() >= 3 {
                            scl = [v[0], v[1], v[2]];
                        }
                    }
                }
                trs_to_mat4(trans, rot, scl)
            };
            let p = parent[i];
            let w = if p >= 0 {
                let pm = eval(p as usize, rest, parent, clip, t, world);
                mat4_mul(&pm, &local)
            } else {
                local
            };
            world[i] = Some(w);
            w
        }

        for i in 0..n {
            eval(i, &self.rest, &self.parent, clip, t, &mut world);
        }
        world.into_iter().map(|m| m.unwrap_or_else(mat4_identity)).collect()
    }

    pub fn positions(&self, clip_name: Option<&str>, frac: f32) -> Vec<[f32; 3]> {
        let clip_data = clip_name.and_then(|n| self.clips.get(n));
        let t = clip_data
            .map(|c| frac.clamp(0.0, 1.0) * c.duration)
            .unwrap_or(0.0);
        let world = self.node_world(clip_data, t);
        let mut skin_mats: Vec<Mat4> = Vec::with_capacity(self.skin_nodes.len());
        for (s, &nd) in self.skin_nodes.iter().enumerate() {
            let wm = world.get(nd).copied().unwrap_or_else(mat4_identity);
            skin_mats.push(mat4_mul(&wm, &self.ibm[s]));
        }

        let mut out = vec![[0.0f32; 3]; self.v0.len()];
        for span in &self.mesh_nodes {
            if span.skinned && !skin_mats.is_empty() {
                let sm_max = skin_mats.len() - 1;
                for vi in span.base..span.base + span.count {
                    let p = self.v0[vi];
                    let jj = self.joints[vi];
                    let ww = self.weights[vi];
                    let mut acc = [0.0f32; 3];
                    for k in 0..4 {
                        let w = ww[k];
                        if w == 0.0 {
                            continue;
                        }
                        let m = &skin_mats[jj[k].min(sm_max)];
                        let tp = mat4_transform_point(m, p);
                        acc[0] += w * tp[0];
                        acc[1] += w * tp[1];
                        acc[2] += w * tp[2];
                    }
                    out[vi] = acc;
                }
            } else {
                let m = world.get(span.node_idx).copied().unwrap_or_else(mat4_identity);
                for vi in span.base..span.base + span.count {
                    out[vi] = mat4_transform_point(&m, self.v0[vi]);
                }
            }
        }
        out
    }

    fn has_cutout(&self) -> bool {
        self.face_cutout.iter().any(|&b| b) || self.face_cull.iter().any(|&b| b)
    }

    #[inline]
    fn alpha_pass(&self, f: usize, l0: f32, l1: f32, l2: f32) -> bool {
        if !self.face_cutout[f] {
            return true;
        }
        let ti = self.face_tex[f];
        if ti < 0 {
            return true;
        }
        let Some((tw, th, ref mask)) = self.tex_alpha[ti as usize] else {
            return true;
        };
        let tri = self.faces[f];
        let u0 = self.uvs[tri[0]];
        let u1 = self.uvs[tri[1]];
        let u2 = self.uvs[tri[2]];
        let u = (l0 * u0[0] + l1 * u1[0] + l2 * u2[0]).rem_euclid(1.0);
        let v = (l0 * u0[1] + l1 * u1[1] + l2 * u2[1]).rem_euclid(1.0);
        let px = ((u * tw as f32) as usize).min(tw - 1);
        let py = ((v * th as f32) as usize).min(th - 1);
        mask[py * tw + px]
    }
}

fn parse_vec3(v: &Value, def: [f32; 3]) -> [f32; 3] {
    v.as_array()
        .filter(|a| a.len() >= 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                a[2].as_f64().unwrap_or(def[2] as f64) as f32,
            ]
        })
        .unwrap_or(def)
}

fn parse_vec4(v: &Value, def: [f32; 4]) -> [f32; 4] {
    v.as_array()
        .filter(|a| a.len() >= 4)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                a[2].as_f64().unwrap_or(def[2] as f64) as f32,
                a[3].as_f64().unwrap_or(def[3] as f64) as f32,
            ]
        })
        .unwrap_or(def)
}

// --------------------------------------------------------------------------- Orthographic z-buffer rasterizer

#[inline]
fn wrap_uv(u: f32) -> f32 {
    if !(0.0..=1.0).contains(&u) {
        u.rem_euclid(1.0)
    } else {
        u
    }
}

fn bounds_of(verts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

fn frame_from_bounds(lo: [f32; 3], hi: [f32; 3], margin: f32) -> ([f32; 3], f32) {
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let span = (hi[1] - lo[1])
        .max(hi[0] - lo[0])
        .max(hi[2] - lo[2])
        .max(1e-6)
        * margin;
    (center, span)
}

fn compute_frame(
    rest: &[[f32; 3]],
    posed: &[[f32; 3]],
    focus_box: Option<([f32; 3], [f32; 3])>,
) -> Result<([f32; 3], f32), KernelError> {
    if let Some((flo, fhi)) = focus_box {
        if !flo.iter().chain(fhi.iter()).all(|v| v.is_finite()) {
            return Err(KernelError::invalid("preview3d: focus_box coordinates must be finite"));
        }
        let lo = [flo[0].min(fhi[0]), flo[1].min(fhi[1]), flo[2].min(fhi[2])];
        let hi = [flo[0].max(fhi[0]), flo[1].max(fhi[1]), flo[2].max(fhi[2])];
        return Ok(frame_from_bounds(lo, hi, 1.1));
    }
    let (lo0, hi0) = bounds_of(rest);
    let (lo1, hi1) = bounds_of(posed);
    let lo = [lo0[0].min(lo1[0]), lo0[1].min(lo1[1]), lo0[2].min(lo1[2])];
    let hi = [hi0[0].max(hi1[0]), hi0[1].max(hi1[1]), hi0[2].max(hi1[2])];
    Ok(frame_from_bounds(lo, hi, 1.1))
}

fn camera_rot(yaw_deg: f32, pitch_deg: f32) -> Result<Mat3, KernelError> {
    if !yaw_deg.is_finite() || !pitch_deg.is_finite() {
        return Err(KernelError::invalid("preview3d: yaw_deg and pitch_deg must be finite"));
    }
    let mut rot = rot_y(yaw_deg);
    if pitch_deg != 0.0 {
        rot = mat3_mul(&rot_x(pitch_deg), &rot);
    }
    Ok(rot)
}

struct UnseenGrid {
    width: usize,
    height: usize,
    unseen: Vec<bool>,
}

impl UnseenGrid {
    fn is_unseen(&self, u: f32, v: f32) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let tx = ((wrap_uv(u) * self.width as f32) as usize).min(self.width - 1);
        let ty = ((wrap_uv(v) * self.height as f32) as usize).min(self.height - 1);
        self.unseen[ty * self.width + tx]
    }
}

fn png_has_text_key(png: &[u8], key: &str) -> bool {
    if png.len() < 24 || &png[0..8] != b"\x89PNG\r\n\x1a\n" {
        return false;
    }
    let mut pos = 8usize;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(len);
        if body_end + 4 > png.len() {
            break;
        }
        if ctype == b"tEXt" {
            let body = &png[body_start..body_end];
            if let Some(nul) = body.iter().position(|&b| b == 0) {
                if &body[..nul] == key.as_bytes() {
                    return true;
                }
            }
        }
        pos = body_end + 4;
    }
    false
}

/// Convert a `hidden_fill` encoded `bake_seen` buffer (`128 = UNSEEN`) into a flat binary unseen mask (`255 = unseen, 0 = seen`).
pub fn unseen_mask_from_bake_seen(enc: &[u8]) -> Vec<u8> {
    enc.iter()
        .map(|&v| if v == crate::hidden_fill::UNSEEN { 255 } else { 0 })
        .collect()
}

/// Decode `overlay_unseen` from either:
/// - a `bake_seen.png` PNG with `polysprite-bake-seen` metadata (`128 = UNSEEN`),
/// - any grayscale/RGBA PNG mask (`luma > 0` = unseen), or
/// - a flat row-major byte slice (`byte != 0` = unseen, sized to `fallback_wh` or square `s * s`).
fn decode_unseen_overlay(
    bytes: &[u8],
    fallback_wh: Option<(usize, usize)>,
) -> Result<UnseenGrid, KernelError> {
    if bytes.is_empty() {
        return Err(KernelError::invalid("preview3d: overlay_unseen buffer is empty"));
    }
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        if png_has_text_key(bytes, "polysprite-bake-seen") {
            let (enc, w, h, _) = crate::hidden_fill::decode_mask_png(bytes)
                .ok_or_else(|| KernelError::invalid("preview3d: corrupt bake_seen PNG"))?;
            return Ok(UnseenGrid {
                width: w,
                height: h,
                unseen: enc.into_iter().map(|v| v == crate::hidden_fill::UNSEEN).collect(),
            });
        }
        let img = image::load_from_memory(bytes)
            .map_err(|e| KernelError::invalid(format!("preview3d: decode overlay_unseen PNG: {}", e)))?
            .to_luma8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        return Ok(UnseenGrid {
            width: w,
            height: h,
            unseen: img.into_raw().into_iter().map(|v| v > 0).collect(),
        });
    }
    if let Some((fw, fh)) = fallback_wh {
        if fw > 0 && fh > 0 && fw.checked_mul(fh) == Some(bytes.len()) {
            return Ok(UnseenGrid {
                width: fw,
                height: fh,
                unseen: bytes.iter().map(|&v| v != 0).collect(),
            });
        }
    }
    let side = (bytes.len() as f64).sqrt().round() as usize;
    if side > 0 && side.checked_mul(side) == Some(bytes.len()) {
        return Ok(UnseenGrid {
            width: side,
            height: side,
            unseen: bytes.iter().map(|&v| v != 0).collect(),
        });
    }
    Err(KernelError::invalid(format!(
        "preview3d: overlay_unseen length {} is neither a PNG nor a matching WxH/square mask",
        bytes.len()
    )))
}

struct RasterBuf {
    width: usize,
    height: usize,
    fid: Vec<i32>,
    bary: Vec<[f32; 3]>,
    rot: Mat3,
}

fn project_vertices(
    verts: &[[f32; 3]],
    width: usize,
    height: usize,
    rot: &Mat3,
    center: [f32; 3],
    span: f32,
) -> Vec<[f32; 3]> {
    let scale = width.min(height) as f32 / span;
    let half_w = 0.5 * width as f32;
    let half_h = 0.5 * height as f32;
    let mut screen = Vec::with_capacity(verts.len());
    for p in verts {
        let q = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
        let r = mat3_vec(rot, q);
        let sx = r[0] * scale + half_w;
        let sy = half_h - r[1] * scale;
        let dz = -r[2];
        screen.push([sx, sy, dz]);
    }
    screen
}

#[allow(clippy::too_many_arguments)]
fn rasterize(
    verts: &[[f32; 3]],
    model: &Model,
    width: usize,
    height: usize,
    rot: Mat3,
    center: [f32; 3],
    span: f32,
    use_cutout: bool,
) -> RasterBuf {
    let screen = project_vertices(verts, width, height, &rot, center, span);

    let npix = width * height;
    let mut fid = vec![-1i32; npix];
    let mut bary = vec![[0.0f32; 3]; npix];
    let mut zbuf = vec![f32::INFINITY; npix];
    let max_x_i = (width as isize) - 1;
    let max_y_i = (height as isize) - 1;

    for (f, &[i0, i1, i2]) in model.faces.iter().enumerate() {
        let p0 = screen[i0];
        let p1 = screen[i1];
        let p2 = screen[i2];
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() <= 1e-9 {
            continue;
        }
        if use_cutout && model.face_cull[f] && area > 0.0 {
            continue;
        }
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().clamp(0.0, max_x_i as f32) as isize;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().clamp(0.0, max_x_i as f32) as isize;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().clamp(0.0, max_y_i as f32) as isize;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().clamp(0.0, max_y_i as f32) as isize;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let inv_area = 1.0 / area;
        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            let row = (py as usize) * width;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let l0 = ((p1[0] - cx) * (p2[1] - cy) - (p2[0] - cx) * (p1[1] - cy)) * inv_area;
                let l1 = ((p2[0] - cx) * (p0[1] - cy) - (p0[0] - cx) * (p2[1] - cy)) * inv_area;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6 {
                    continue;
                }
                let zz = l0 * p0[2] + l1 * p1[2] + l2 * p2[2];
                let pidx = row + px as usize;
                if zz >= zbuf[pidx] {
                    continue;
                }
                if use_cutout && !model.alpha_pass(f, l0, l1, l2) {
                    continue;
                }
                zbuf[pidx] = zz;
                fid[pidx] = f as i32;
                bary[pidx] = [l0, l1, l2];
            }
        }
    }

    RasterBuf { width, height, fid, bary, rot }
}

fn face_normals(verts: &[[f32; 3]], faces: &[[usize; 3]]) -> Vec<[f32; 3]> {
    faces
        .iter()
        .map(|&[i0, i1, i2]| {
            let a = verts[i0];
            let b = verts[i1];
            let c = verts[i2];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() + 1e-12;
            [n[0] / l, n[1] / l, n[2] / l]
        })
        .collect()
}

fn shade(
    rb: &RasterBuf,
    verts: &[[f32; 3]],
    model: &Model,
    mode: &str,
    wireframe: bool,
) -> RgbImage {
    let (w, h) = (rb.width, rb.height);
    let mut img = RgbImage::from_pixel(w as u32, h as u32, Rgb(BG));
    let fns = face_normals(verts, &model.faces);
    let light = mat3_t_vec(&rb.rot, unit3(-0.35, 0.55, 1.0));
    let use_tex = mode == "texture" && !model.textures.is_empty();

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let pidx = row + x;
            let fi = rb.fid[pidx];
            if fi < 0 {
                continue;
            }
            let f = fi as usize;
            let n = fns[f];
            let lam = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).abs();
            let rgb = if use_tex {
                let ti = model.face_tex[f];
                let base = if ti >= 0 {
                    let tex = &model.textures[ti as usize];
                    let (tw, th) = (tex.width() as usize, tex.height() as usize);
                    let b = rb.bary[pidx];
                    let tri = model.faces[f];
                    let u0 = model.uvs[tri[0]];
                    let u1 = model.uvs[tri[1]];
                    let u2 = model.uvs[tri[2]];
                    let u = wrap_uv(b[0] * u0[0] + b[1] * u1[0] + b[2] * u2[0]);
                    let v = wrap_uv(b[0] * u0[1] + b[1] * u1[1] + b[2] * u2[1]);
                    let tx = ((u * tw as f32) as usize).min(tw - 1) as u32;
                    let ty = ((v * th as f32) as usize).min(th - 1) as u32;
                    let p = tex.get_pixel(tx, ty);
                    [p[0] as f32, p[1] as f32, p[2] as f32]
                } else {
                    [150.0, 150.0, 150.0]
                };
                let k = 0.82 + 0.18 * lam;
                [
                    (base[0] * k).clamp(0.0, 255.0) as u8,
                    (base[1] * k).clamp(0.0, 255.0) as u8,
                    (base[2] * k).clamp(0.0, 255.0) as u8,
                ]
            } else {
                let g = 60.0 + 175.0 * (0.25 + 0.75 * lam);
                [
                    (g * 1.0).clamp(0.0, 255.0) as u8,
                    (g * 0.97).clamp(0.0, 255.0) as u8,
                    (g * 0.92).clamp(0.0, 255.0) as u8,
                ]
            };
            img.put_pixel(x as u32, y as u32, Rgb(rgb));
        }
    }

    if wireframe {
        let wc = [20.0f32, 20.0, 24.0];
        let alpha = 0.75f32;
        for y in 0..h {
            for x in 0..w {
                let cur = rb.fid[y * w + x];
                let left = if x > 0 { rb.fid[y * w + (x - 1)] } else { cur };
                let up = if y > 0 { rb.fid[(y - 1) * w + x] } else { cur };
                let diff = (x > 0 && cur != left) || (y > 0 && cur != up);
                let any_fg = cur >= 0 || left >= 0 || up >= 0;
                if diff && any_fg {
                    let p = img.get_pixel(x as u32, y as u32);
                    let r = (p[0] as f32 * (1.0 - alpha) + wc[0] * alpha).clamp(0.0, 255.0) as u8;
                    let g = (p[1] as f32 * (1.0 - alpha) + wc[1] * alpha).clamp(0.0, 255.0) as u8;
                    let b = (p[2] as f32 * (1.0 - alpha) + wc[2] * alpha).clamp(0.0, 255.0) as u8;
                    img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
                }
            }
        }
    }
    img
}

fn apply_unseen_overlay(img: &mut RgbImage, rb: &RasterBuf, model: &Model, mask: &UnseenGrid) {
    if !model.has_uvs {
        return;
    }
    let (w, h) = (rb.width, rb.height);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let pidx = row + x;
            let fi = rb.fid[pidx];
            if fi < 0 {
                continue;
            }
            let tri = model.faces[fi as usize];
            let b = rb.bary[pidx];
            let u0 = model.uvs[tri[0]];
            let u1 = model.uvs[tri[1]];
            let u2 = model.uvs[tri[2]];
            let u = b[0] * u0[0] + b[1] * u1[0] + b[2] * u2[0];
            let v = b[0] * u0[1] + b[1] * u1[1] + b[2] * u2[1];
            if mask.is_unseen(u, v) {
                img.put_pixel(x as u32, y as u32, Rgb(UNSEEN_MAGENTA));
            } else {
                let p = img.get_pixel(x as u32, y as u32);
                img.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb([
                        (p[0] as f32 * 0.55).clamp(0.0, 255.0) as u8,
                        (p[1] as f32 * 0.55).clamp(0.0, 255.0) as u8,
                        (p[2] as f32 * 0.55).clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
    }
}

fn box_downsample(src: &RgbImage, dst_w: u32, dst_h: u32, ss: u32) -> RgbImage {
    if ss <= 1 {
        return src.clone();
    }
    let mut out = RgbImage::new(dst_w, dst_h);
    let area = ss * ss;
    for y in 0..dst_h {
        for x in 0..dst_w {
            let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
            for dy in 0..ss {
                for dx in 0..ss {
                    let p = src.get_pixel(x * ss + dx, y * ss + dy);
                    r += p[0] as u32;
                    g += p[1] as u32;
                    b += p[2] as u32;
                }
            }
            out.put_pixel(x, y, Rgb([(r / area) as u8, (g / area) as u8, (b / area) as u8]));
        }
    }
    out
}

// --------------------------------------------------------------------------- Public render & ray-pick API

/// Exact orthographic ray-pick hit on a GLB mesh.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PickHit {
    /// World-space 3D hit point `[x, y, z]`.
    pub position: [f32; 3],
    /// Unit face normal `[nx, ny, nz]` in world space.
    pub normal: [f32; 3],
    /// Triangle/face index in the flattened mesh.
    pub face_index: usize,
    /// Wrapped UV coordinates `[u, v]` in `[0, 1]`, if the mesh has UVs.
    pub uv: Option<[f32; 2]>,
    /// Sampled atlas texel `[tx, ty]`, if textured with UVs.
    pub texel: Option<[u32; 2]>,
    /// Sampled atlas RGB color, if textured with UVs.
    pub rgb: Option<[u8; 3]>,
    /// Whether the hit UV texel is marked unseen in `overlay_unseen` (`false` if no mask).
    pub unseen: bool,
    /// Barycentric weights `[b0, b1, b2]` on the hit triangle.
    pub barycentric: [f32; 3],
}

/// Parameters for rendering a single arbitrary orthographic view via [`render_view`].
#[derive(Clone, Copy, Debug)]
pub struct ViewParams<'a> {
    pub width: u32,
    pub height: u32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub focus_box: Option<([f32; 3], [f32; 3])>,
    pub shading: &'a str,
    pub wireframe: bool,
    pub clip: Option<&'a str>,
    pub clip_frac: f32,
    pub supersample: u32,
    pub texture_override: Option<&'a RgbImage>,
    pub overlay_unseen: Option<&'a [u8]>,
}

impl Default for ViewParams<'_> {
    fn default() -> Self {
        Self {
            width: 384,
            height: 384,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            focus_box: None,
            shading: "texture",
            wireframe: false,
            clip: None,
            clip_frac: 0.5,
            supersample: 2,
            texture_override: None,
            overlay_unseen: None,
        }
    }
}

/// Output of [`render_view_detailed`], including camera framing and mesh metadata.
pub struct RenderViewResult {
    pub image: RgbImage,
    pub center: [f32; 3],
    pub span: f32,
    pub clip: Option<String>,
    pub clips: Vec<String>,
    pub textured: bool,
    pub faces: usize,
}

pub struct RenderResult {
    pub tiles: Vec<(String, RgbImage)>,
    pub clip: Option<String>,
    pub clips: Vec<String>,
    pub textured: bool,
    pub faces: usize,
}

impl Model {
    fn resolve_clip_name(&self, clip: Option<&str>) -> Result<Option<String>, KernelError> {
        match clip {
            Some(c) if !c.trim().is_empty() => {
                let Some(found) = self.find_clip(c) else {
                    let avail = if self.clip_order.is_empty() {
                        "none".to_string()
                    } else {
                        self.clip_order.join(", ")
                    };
                    return Err(KernelError::not_found(format!(
                        "No clip named '{}' in this model. Clips: {}.",
                        c, avail
                    )));
                };
                Ok(Some(found))
            }
            _ => Ok(None),
        }
    }

    fn first_tex_wh(&self) -> Option<(usize, usize)> {
        self.textures
            .first()
            .map(|t| (t.width() as usize, t.height() as usize))
    }

    /// Exact orthographic ray pick at screen pixel coordinates `(x, y)` in `[0..width, 0..height]`
    /// using the exact same camera basis, framing, and alpha-cutout culling as [`render_view`].
    #[allow(clippy::too_many_arguments)]
    pub fn ray_pick(
        &self,
        width: u32,
        height: u32,
        yaw_deg: f32,
        pitch_deg: f32,
        x: f32,
        y: f32,
        focus_box: Option<([f32; 3], [f32; 3])>,
        clip: Option<&str>,
        clip_frac: f32,
        overlay_unseen: Option<&[u8]>,
    ) -> Result<Option<PickHit>, KernelError> {
        if width == 0 || height == 0 {
            return Err(KernelError::invalid("ray_pick: width and height must be positive"));
        }
        if !x.is_finite() || !y.is_finite() {
            return Err(KernelError::invalid("ray_pick: x and y must be finite"));
        }
        let rot = camera_rot(yaw_deg, pitch_deg)?;
        let resolved = self.resolve_clip_name(clip)?;
        let rest = self.positions(None, 0.0);
        let posed = match &resolved {
            Some(name) => self.positions(Some(name), clip_frac),
            None => rest.clone(),
        };
        let (center, span) = compute_frame(&rest, &posed, focus_box)?;

        if x < 0.0 || x > width as f32 || y < 0.0 || y > height as f32 {
            return Ok(None);
        }

        let unseen_grid = match overlay_unseen {
            Some(raw) => Some(decode_unseen_overlay(raw, self.first_tex_wh())?),
            None => None,
        };

        let screen = project_vertices(&posed, width as usize, height as usize, &rot, center, span);
        let use_cutout = self.has_cutout();

        let mut best: Option<(f32, usize, [f32; 3])> = None;
        for (f, &[i0, i1, i2]) in self.faces.iter().enumerate() {
            let p0 = screen[i0];
            let p1 = screen[i1];
            let p2 = screen[i2];
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if area.abs() <= 1e-9 {
                continue;
            }
            if use_cutout && self.face_cull[f] && area > 0.0 {
                continue;
            }
            let inv_area = 1.0 / area;
            let l0 = ((p1[0] - x) * (p2[1] - y) - (p2[0] - x) * (p1[1] - y)) * inv_area;
            let l1 = ((p2[0] - x) * (p0[1] - y) - (p0[0] - x) * (p2[1] - y)) * inv_area;
            let l2 = 1.0 - l0 - l1;
            if l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6 {
                continue;
            }
            let zz = l0 * p0[2] + l1 * p1[2] + l2 * p2[2];
            if let Some((best_z, _, _)) = best {
                if zz >= best_z {
                    continue;
                }
            }
            if use_cutout && !self.alpha_pass(f, l0, l1, l2) {
                continue;
            }
            best = Some((zz, f, [l0, l1, l2]));
        }

        let Some((_, fi, bary)) = best else {
            return Ok(None);
        };
        let [i0, i1, i2] = self.faces[fi];
        let a = posed[i0];
        let b = posed[i1];
        let c = posed[i2];
        let position = [
            bary[0] * a[0] + bary[1] * b[0] + bary[2] * c[0],
            bary[0] * a[1] + bary[1] * b[1] + bary[2] * c[1],
            bary[0] * a[2] + bary[1] * b[2] + bary[2] * c[2],
        ];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let nlen = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-12);
        let normal = [cr[0] / nlen, cr[1] / nlen, cr[2] / nlen];

        let mut uv_out = None;
        let mut texel_out = None;
        let mut rgb_out = None;
        let mut unseen = false;

        if self.has_uvs {
            let u0 = self.uvs[i0];
            let u1 = self.uvs[i1];
            let u2 = self.uvs[i2];
            let u = wrap_uv(bary[0] * u0[0] + bary[1] * u1[0] + bary[2] * u2[0]);
            let v = wrap_uv(bary[0] * u0[1] + bary[1] * u1[1] + bary[2] * u2[1]);
            uv_out = Some([u, v]);

            let ti = self.face_tex[fi];
            if ti >= 0 {
                let tex = &self.textures[ti as usize];
                let (tw, th) = (tex.width() as usize, tex.height() as usize);
                if tw > 0 && th > 0 {
                    let tx = ((u * tw as f32) as usize).min(tw - 1) as u32;
                    let ty = ((v * th as f32) as usize).min(th - 1) as u32;
                    let px = tex.get_pixel(tx, ty);
                    texel_out = Some([tx, ty]);
                    rgb_out = Some([px[0], px[1], px[2]]);
                }
            }
            if let Some(ref grid) = unseen_grid {
                unseen = grid.is_unseen(u, v);
            }
        }

        Ok(Some(PickHit {
            position,
            normal,
            face_index: fi,
            uv: uv_out,
            texel: texel_out,
            rgb: rgb_out,
            unseen,
            barycentric: bary,
        }))
    }
}

/// Exact orthographic ray pick against a GLB mesh at continuous pixel coordinates `(x, y)` in `[0..width, 0..height]`.
#[allow(clippy::too_many_arguments)]
pub fn ray_pick(
    glb_bytes: &[u8],
    width: u32,
    height: u32,
    yaw_deg: f32,
    pitch_deg: f32,
    x: f32,
    y: f32,
    focus_box: Option<([f32; 3], [f32; 3])>,
    clip: Option<&str>,
    clip_frac: f32,
    overlay_unseen: Option<&[u8]>,
) -> Result<Option<PickHit>, KernelError> {
    let model = Model::from_glb_bytes(glb_bytes).map_err(KernelError::invalid)?;
    model.ray_pick(
        width,
        height,
        yaw_deg,
        pitch_deg,
        x,
        y,
        focus_box,
        clip,
        clip_frac,
        overlay_unseen,
    )
}

/// Render a single orthographic view with arbitrary `(width, height)`, `yaw_deg`, `pitch_deg`,
/// optional `focus_box`, and optional `overlay_unseen` mask, returning image + framing metadata.
pub fn render_view_detailed(
    glb_bytes: &[u8],
    params: &ViewParams<'_>,
) -> Result<RenderViewResult, KernelError> {
    if params.width == 0 || params.height == 0 {
        return Err(KernelError::invalid("preview3d: width and height must be positive"));
    }
    let rot = camera_rot(params.yaw_deg, params.pitch_deg)?;
    let mut model = Model::from_glb_bytes(glb_bytes).map_err(KernelError::invalid)?;
    if let Some(ov) = params.texture_override {
        if !model.textures.is_empty() {
            for t in &mut model.textures {
                *t = ov.clone();
            }
        }
    }
    let unseen_grid = match params.overlay_unseen {
        Some(raw) => Some(decode_unseen_overlay(raw, model.first_tex_wh())?),
        None => None,
    };

    let rest = model.positions(None, 0.0);
    let resolved = model.resolve_clip_name(params.clip)?;
    let posed = match &resolved {
        Some(name) => model.positions(Some(name), params.clip_frac),
        None => rest.clone(),
    };
    let (center, span) = compute_frame(&rest, &posed, params.focus_box)?;

    let ss = params.supersample.max(1);
    let rw = (params.width as usize)
        .checked_mul(ss as usize)
        .ok_or_else(|| KernelError::invalid("preview3d: render width overflow"))?;
    let rh = (params.height as usize)
        .checked_mul(ss as usize)
        .ok_or_else(|| KernelError::invalid("preview3d: render height overflow"))?;
    let use_cutout = model.has_cutout() && params.shading == "texture";

    let rb = rasterize(&posed, &model, rw, rh, rot, center, span, use_cutout);
    let raw = shade(&rb, &posed, &model, params.shading, params.wireframe);
    let mut image = box_downsample(&raw, params.width, params.height, ss);

    if let Some(ref grid) = unseen_grid {
        if ss > 1 {
            let rb1 = rasterize(
                &posed,
                &model,
                params.width as usize,
                params.height as usize,
                rot,
                center,
                span,
                use_cutout,
            );
            apply_unseen_overlay(&mut image, &rb1, &model, grid);
        } else {
            apply_unseen_overlay(&mut image, &rb, &model, grid);
        }
    }

    Ok(RenderViewResult {
        image,
        center,
        span,
        clip: resolved,
        clips: model.clip_names(),
        textured: !model.textures.is_empty(),
        faces: model.faces.len(),
    })
}

/// Render a single orthographic view with arbitrary `(width, height)`, `yaw_deg`, `pitch_deg`,
/// optional `focus_box`, and optional `overlay_unseen`.
pub fn render_view(glb_bytes: &[u8], params: &ViewParams<'_>) -> Result<RgbImage, KernelError> {
    render_view_detailed(glb_bytes, params).map(|r| r.image)
}

/// Render named views with `pitch_deg`, optional `focus_box`, and optional `overlay_unseen`.
#[allow(clippy::too_many_arguments)]
pub fn render_views_opts(
    glb_bytes: &[u8],
    views: &[&str],
    size: u32,
    pitch_deg: f32,
    focus_box: Option<([f32; 3], [f32; 3])>,
    shading: &str,
    wireframe: bool,
    clip: Option<&str>,
    clip_frac: f32,
    supersample: u32,
    texture_override: Option<&RgbImage>,
    overlay_unseen: Option<&[u8]>,
) -> Result<RenderResult, KernelError> {
    if size == 0 {
        return Err(KernelError::invalid("preview3d: size must be positive"));
    }
    if !pitch_deg.is_finite() {
        return Err(KernelError::invalid("preview3d: pitch_deg must be finite"));
    }
    let mut model = Model::from_glb_bytes(glb_bytes).map_err(KernelError::invalid)?;
    if let Some(ov) = texture_override {
        if !model.textures.is_empty() {
            for t in &mut model.textures {
                *t = ov.clone();
            }
        }
    }
    let unseen_grid = match overlay_unseen {
        Some(raw) => Some(decode_unseen_overlay(raw, model.first_tex_wh())?),
        None => None,
    };

    let rest = model.positions(None, 0.0);
    let resolved = model.resolve_clip_name(clip)?;
    let posed = match &resolved {
        Some(name) => model.positions(Some(name), clip_frac),
        None => rest.clone(),
    };
    let (center, span) = compute_frame(&rest, &posed, focus_box)?;

    let ss = supersample.max(1);
    let rs = (size as usize)
        .checked_mul(ss as usize)
        .ok_or_else(|| KernelError::invalid("preview3d: render size overflow"))?;
    let use_cutout = model.has_cutout() && shading == "texture";

    let mut tiles = Vec::with_capacity(views.len());
    for &name in views {
        let Some((yaw, eff_pitch, base_label)) = view_angles_and_label(name, pitch_deg) else {
            return Err(KernelError::invalid(format!(
                "Unknown view '{}'. Views: {}.",
                name, ALL_VIEW_NAMES
            )));
        };
        let rot = camera_rot(yaw, eff_pitch)?;
        let rb = rasterize(&posed, &model, rs, rs, rot, center, span, use_cutout);
        let raw = shade(&rb, &posed, &model, shading, wireframe);
        let mut tile = box_downsample(&raw, size, size, ss);
        if let Some(ref grid) = unseen_grid {
            if ss > 1 {
                let rb1 = rasterize(&posed, &model, size as usize, size as usize, rot, center, span, use_cutout);
                apply_unseen_overlay(&mut tile, &rb1, &model, grid);
            } else {
                apply_unseen_overlay(&mut tile, &rb, &model, grid);
            }
        }
        let label = match &resolved {
            Some(c) => format!("{} · {} @ {}%", base_label, c, (clip_frac * 100.0).round() as i32),
            None => base_label.to_string(),
        };
        tiles.push((label, tile));
    }

    Ok(RenderResult {
        tiles,
        clip: resolved,
        clips: model.clip_names(),
        textured: !model.textures.is_empty(),
        faces: model.faces.len(),
    })
}

pub fn render_views(
    glb_bytes: &[u8],
    views: &[&str],
    size: u32,
    shading: &str,
    wireframe: bool,
    clip: Option<&str>,
    clip_frac: f32,
    supersample: u32,
    texture_override: Option<&RgbImage>,
) -> Result<RenderResult, String> {
    render_views_opts(
        glb_bytes,
        views,
        size,
        0.0,
        None,
        shading,
        wireframe,
        clip,
        clip_frac,
        supersample,
        texture_override,
        None,
    )
    .map_err(|e| e.message)
}

/// Square tile of a 2D image (transparent -> BG), nearest scaling for upscaled pixel art.
pub fn fit_image(img: &DynamicImage, size: u32) -> RgbImage {
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width().max(1), rgba.height().max(1));
    let scale = size as f32 / w.max(h) as f32;
    let nw = ((w as f32 * scale).round() as u32).max(1).min(size);
    let nh = ((h as f32 * scale).round() as u32).max(1).min(size);
    let filter = if scale >= 1.0 {
        FilterType::Nearest
    } else {
        FilterType::Lanczos3
    };
    let resized: RgbaImage = image::imageops::resize(&rgba, nw, nh, filter);
    let mut out = RgbImage::from_pixel(size, size, Rgb(BG));
    let ox = (size - nw) / 2;
    let oy = (size - nh) / 2;
    for y in 0..nh {
        for x in 0..nw {
            let p = resized.get_pixel(x, y);
            let a = p[3] as f32 / 255.0;
            let inv = 1.0 - a;
            let r = (p[0] as f32 * a + BG[0] as f32 * inv).round() as u8;
            let g = (p[1] as f32 * a + BG[1] as f32 * inv).round() as u8;
            let b = (p[2] as f32 * a + BG[2] as f32 * inv).round() as u8;
            out.put_pixel(ox + x, oy + y, Rgb([r, g, b]));
        }
    }
    out
}

/// Labelled grid of square tiles using an embedded 5x7 ASCII bitmap font.
pub fn contact_sheet(tiles: &[(String, RgbImage)], title: &str, cols: usize) -> Result<RgbImage, String> {
    if tiles.is_empty() {
        return Err("Nothing to show.".into());
    }
    let size = tiles[0].1.width();
    let cols = cols.clamp(1, tiles.len()) as u32;
    let rows = ((tiles.len() as u32) + cols - 1) / cols;
    let lab_h = (size / 14).max(16);
    let title_h = if title.is_empty() { 0 } else { lab_h + 8 };
    let pad = 4u32;
    let total_w = cols * size + (cols + 1) * pad;
    let total_h = title_h + rows * (size + lab_h) + (rows + 1) * pad;

    let mut sheet = RgbImage::from_pixel(total_w, total_h, Rgb(SHEET_BG));
    let font_scale = if lab_h >= 22 { 2u32 } else { 1u32 };
    if !title.is_empty() {
        draw_text(&mut sheet, pad + 2, 5, title, [235, 225, 205], font_scale);
    }
    for (i, (label, im)) in tiles.iter().enumerate() {
        let r = (i as u32) / cols;
        let c = (i as u32) % cols;
        let x = pad + c * (size + pad);
        let y = title_h + pad + r * (size + lab_h + pad);
        let tile = if im.width() != size || im.height() != size {
            image::imageops::resize(im, size, size, FilterType::Nearest)
        } else {
            im.clone()
        };
        for ty in 0..size {
            for tx in 0..size {
                sheet.put_pixel(x + tx, y + ty, *tile.get_pixel(tx, ty));
            }
        }
        let max_chars = (size / (6 * font_scale)).max(4) as usize;
        let clipped = if label.chars().count() > max_chars {
            label.chars().take(max_chars).collect::<String>()
        } else {
            label.clone()
        };
        draw_text(&mut sheet, x + 3, y + size + 3, &clipped, [210, 205, 195], font_scale);
    }
    Ok(sheet)
}

pub fn encode_png_rgb(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .map_err(|e| format!("encode png: {}", e))?;
    Ok(buf)
}

/// Canonical 6-view `(yaw_deg, pitch_deg)` matching `MvLiveCube` (Front, Right, Back, Left, Top, Under).
/// Under uses `yaw = 180, pitch = -90` (back at top, -X at right) so CSS's 180° flip on `.mv-cube-face-under`
/// aligns it seamlessly with the four side faces.
const CLAY_CUBE_VIEWS: [(f32, f32); 6] = [
    (0.0, 0.0),     // Front
    (-90.0, 0.0),   // Right
    (180.0, 0.0),   // Back
    (90.0, 0.0),    // Left
    (0.0, 90.0),    // Top
    (180.0, -90.0), // Under
];

fn rasterize_clay_soup_view(
    verts: &[[f32; 3]],
    face_norms: &[[f32; 3]],
    size: usize,
    yaw_deg: f32,
    pitch_deg: f32,
    center: [f32; 3],
    span: f32,
) -> RgbImage {
    let mut rot = rot_y(yaw_deg);
    if pitch_deg != 0.0 {
        rot = mat3_mul(&rot_x(pitch_deg), &rot);
    }

    let sf = size as f32;
    let inv_span = 1.0 / span;
    let npix = size * size;
    let mut zbuf = vec![f32::INFINITY; npix];
    let mut img = RgbImage::from_pixel(size as u32, size as u32, Rgb(BG));
    let max_i = (size as isize) - 1;
    let light = mat3_t_vec(&rot, unit3(-0.35, 0.55, 1.0));

    let project = |p: [f32; 3]| -> [f32; 3] {
        let q = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
        let r = mat3_vec(&rot, q);
        [(r[0] * inv_span + 0.5) * sf, (0.5 - r[1] * inv_span) * sf, -r[2]]
    };

    for (f, tri) in verts.chunks_exact(3).enumerate() {
        let p0 = project(tri[0]);
        let p1 = project(tri[1]);
        let p2 = project(tri[2]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() <= 1e-9 {
            continue;
        }
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().clamp(0.0, max_i as f32) as isize;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().clamp(0.0, max_i as f32) as isize;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().clamp(0.0, max_i as f32) as isize;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().clamp(0.0, max_i as f32) as isize;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let n = face_norms[f];
        let lam = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).abs();
        let g = 60.0 + 175.0 * (0.25 + 0.75 * lam);
        let rgb = Rgb([
            (g * 1.0).clamp(0.0, 255.0) as u8,
            (g * 0.97).clamp(0.0, 255.0) as u8,
            (g * 0.92).clamp(0.0, 255.0) as u8,
        ]);
        let inv_area = 1.0 / area;
        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            let row = (py as usize) * size;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let l0 = ((p1[0] - cx) * (p2[1] - cy) - (p2[0] - cx) * (p1[1] - cy)) * inv_area;
                let l1 = ((p2[0] - cx) * (p0[1] - cy) - (p0[0] - cx) * (p2[1] - cy)) * inv_area;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6 {
                    continue;
                }
                let zz = l0 * p0[2] + l1 * p1[2] + l2 * p2[2];
                let pidx = row + px as usize;
                if zz >= zbuf[pidx] {
                    continue;
                }
                zbuf[pidx] = zz;
                img.put_pixel(px as u32, py as u32, rgb);
            }
        }
    }
    img
}

/// Render a 1x6 vertical clay strip (`size` × `6 * size`) of a triangle soup (`3` vertices per face)
/// for `MvLiveCube` (Front, Right, Back, Left, Top, Under).
pub fn render_clay_cube_strip_from_soup(verts: &[[f32; 3]], size: u32) -> Result<RgbImage, String> {
    if verts.len() < 3 || size == 0 {
        return Err("Empty mesh or zero preview size.".into());
    }
    let n_faces = verts.len() / 3;
    let used = &verts[..n_faces * 3];
    let (lo, hi) = bounds_of(used);
    let (center, span) = frame_from_bounds(lo, hi, 1.15);

    let face_norms: Vec<[f32; 3]> = used
        .chunks_exact(3)
        .map(|tri| {
            let a = tri[0];
            let b = tri[1];
            let c = tri[2];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() + 1e-12;
            [n[0] / l, n[1] / l, n[2] / l]
        })
        .collect();

    let sz = size as usize;
    let views: Vec<RgbImage> = crate::par::par_map(6, 6, |vi| {
        let (yaw, pitch) = CLAY_CUBE_VIEWS[vi];
        rasterize_clay_soup_view(used, &face_norms, sz, yaw, pitch, center, span)
    });

    let mut strip = RgbImage::new(size, size * 6);
    for (vi, view) in views.iter().enumerate() {
        let oy = (vi as u32) * size;
        for y in 0..size {
            for x in 0..size {
                strip.put_pixel(x, oy + y, *view.get_pixel(x, y));
            }
        }
    }
    Ok(strip)
}

// --------------------------------------------------------------------------- Minimal 5x7 ASCII bitmap font

pub(crate) fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0F, 0x10, 0x10, 0x10, 0x0F],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '·' => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
        ' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

fn draw_text(img: &mut RgbImage, x0: u32, y0: u32, text: &str, color: [u8; 3], scale: u32) {
    let (w, h) = (img.width(), img.height());
    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + (ry as u32) * scale + sy;
                            if px < w && py < h {
                                img.put_pixel(px, py, Rgb(color));
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
        if cx >= w {
            break;
        }
    }
}

// --------------------------------------------------------------------------- Unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{write_glb_bytes, MeshData};

    #[test]
    fn test_render_textured_quad_and_contact_sheet() {
        let mut tex = RgbaImage::new(4, 4);
        for p in tex.pixels_mut() {
            *p = image::Rgba([220, 80, 40, 255]);
        }
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(tex)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let mesh = MeshData {
            positions: vec![
                [-0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [-0.5, 1.0, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            texture_png: Some(png),
            alpha_cutout: false,
        };
        let glb = write_glb_bytes(&mesh).unwrap();
        let res = render_views(&glb, &["front", "3/4"], 128, "texture", true, None, 0.5, 2, None)
            .unwrap();
        assert_eq!(res.tiles.len(), 2);
        assert!(res.textured);
        assert_eq!(res.faces, 2);
        // Center pixel of front view should be shaded orange-ish, not BG
        let center = res.tiles[0].1.get_pixel(64, 64);
        assert!(center[0] > 150 && center[2] < 80);

        let sheet = contact_sheet(&res.tiles, "hero · default", 2).unwrap();
        assert!(sheet.width() > 256);
        assert!(sheet.height() > 128);
    }

    #[test]
    fn test_alpha_mask_cutout_discard() {
        // Transparent texture on a MASK material: center pixel must show BG, not mesh
        let tex = RgbaImage::from_pixel(4, 4, image::Rgba([255, 0, 0, 0]));
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(tex)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let mesh = MeshData {
            positions: vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]],
            indices: vec![0, 1, 2],
            texture_png: Some(png),
            alpha_cutout: true,
        };
        let glb = write_glb_bytes(&mesh).unwrap();
        let res = render_views(&glb, &["front"], 64, "texture", false, None, 0.5, 1, None).unwrap();
        assert_eq!(*res.tiles[0].1.get_pixel(32, 32), Rgb(BG));
    }

    #[test]
    fn test_render_clay_cube_strip_from_soup() {
        // Unit cube centered at origin (12 triangles, 36 soup vertices)
        let c = [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let tris = [
            [4, 5, 6], [4, 6, 7], // +Z front
            [1, 0, 3], [1, 3, 2], // -Z back
            [5, 1, 2], [5, 2, 6], // +X right
            [0, 4, 7], [0, 7, 3], // -X left
            [7, 6, 2], [7, 2, 3], // +Y top
            [0, 1, 5], [0, 5, 4], // -Y under
        ];
        let mut soup = Vec::with_capacity(tris.len() * 3);
        for [a, b, d] in tris {
            soup.push(c[a]);
            soup.push(c[b]);
            soup.push(c[d]);
        }
        let strip = render_clay_cube_strip_from_soup(&soup, 64).unwrap();
        assert_eq!(strip.width(), 64);
        assert_eq!(strip.height(), 64 * 6);
        for face in 0..6u32 {
            assert_ne!(*strip.get_pixel(32, face * 64 + 32), Rgb(BG), "face {} should be shaded clay", face);
        }
        assert!(render_clay_cube_strip_from_soup(&[], 64).is_err());
    }

    #[test]
    fn test_preview3d_pitch_focus_ray_pick_and_unseen_overlay() {
        // Two separated quads:
        // - Lower front quad at y in [0..1], z = 0, red texture left half, green right half
        // - Upper horizontal roof quad at y = 2, x in [-0.5..0.5], z in [-0.5..0.5], blue texture
        let mut tex = RgbaImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let col = if y < 2 {
                    if x < 2 { [220, 40, 40, 255] } else { [40, 220, 40, 255] }
                } else {
                    [40, 80, 230, 255]
                };
                tex.put_pixel(x, y, image::Rgba(col));
            }
        }
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(tex)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();

        let mesh = MeshData {
            positions: vec![
                // Lower front quad (y: 0..1, z: 0)
                [-0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [-0.5, 1.0, 0.0],
                // Top roof quad (y: 2.0, x: -0.5..0.5, z: -0.5..0.5), normal +Y
                [-0.5, 2.0, 0.5],
                [0.5, 2.0, 0.5],
                [0.5, 2.0, -0.5],
                [-0.5, 2.0, -0.5],
            ],
            normals: vec![],
            uvs: vec![
                [0.0, 0.45], [1.0, 0.45], [1.0, 0.05], [0.0, 0.05],
                [0.0, 0.95], [1.0, 0.95], [1.0, 0.55], [0.0, 0.55],
            ],
            indices: vec![
                0, 1, 2, 0, 2, 3,
                4, 5, 6, 4, 6, 7,
            ],
            texture_png: Some(png),
            alpha_cutout: false,
        };
        let glb = write_glb_bytes(&mesh).unwrap();

        // 1. Pitch +90 (top view) hits the blue roof quad at y = 2.0 with normal +Y
        let top_img = render_view(
            &glb,
            &ViewParams {
                width: 128,
                height: 128,
                yaw_deg: 0.0,
                pitch_deg: 90.0,
                supersample: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let top_px = top_img.get_pixel(64, 64);
        assert!(top_px[2] > 170 && top_px[0] < 80, "expected blue roof from top view, got {:?}", top_px);

        let top_hit = ray_pick(&glb, 128, 128, 0.0, 90.0, 64.0, 64.0, None, None, 0.5, None)
            .unwrap()
            .expect("top center should hit roof");
        assert!((top_hit.position[1] - 2.0).abs() < 1e-4, "expected y=2.0, got {:?}", top_hit.position);
        assert!((top_hit.normal[1] - 1.0).abs() < 1e-4, "expected +Y normal, got {:?}", top_hit.normal);
        assert!(top_hit.face_index == 2 || top_hit.face_index == 3);
        assert!(top_hit.uv.is_some());
        assert!(!top_hit.unseen);

        // 2. Focus box zoomed tightly onto lower front quad (y in 0..1)
        let focus = Some(([-0.5, 0.0, -0.1], [0.5, 1.0, 0.1]));
        let hit_left = ray_pick(&glb, 128, 96, 0.0, 0.0, 48.0, 48.0, focus, None, 0.5, None)
            .unwrap()
            .expect("left side of focused front quad should hit");
        assert!(hit_left.position[0] < -0.05 && (hit_left.position[1] - 0.5).abs() < 0.05);
        assert!((hit_left.normal[2] - 1.0).abs() < 1e-4);
        assert_eq!(hit_left.rgb, Some([220, 40, 40]));

        // Corner miss returns None
        let miss = ray_pick(&glb, 128, 128, 0.0, 0.0, 0.5, 0.5, focus, None, 0.5, None).unwrap();
        assert!(miss.is_none());

        // 3. Unseen overlay (both flat mask and tagged bake_seen PNG)
        // Mark right half of top 2 rows (u >= 0.5, v < 0.5) as unseen in a 4x4 mask
        let mut raw_mask = vec![0u8; 4 * 4];
        for y in 0..2 {
            for x in 2..4 {
                raw_mask[y * 4 + x] = 255;
            }
        }
        let hit_unseen = ray_pick(
            &glb,
            128,
            128,
            0.0,
            0.0,
            80.0,
            64.0,
            focus,
            None,
            0.5,
            Some(&raw_mask),
        )
        .unwrap()
        .expect("right side of focused quad should hit");
        assert!(hit_unseen.unseen, "right half texel should report unseen=true");

        let hit_seen = ray_pick(
            &glb,
            128,
            128,
            0.0,
            0.0,
            48.0,
            64.0,
            focus,
            None,
            0.5,
            Some(&raw_mask),
        )
        .unwrap()
        .expect("left side of focused quad should hit");
        assert!(!hit_seen.unseen, "left half texel should report unseen=false");

        // Render with unseen overlay -> right half becomes UNSEEN_MAGENTA, left half dimmed
        let ov_img = render_view(
            &glb,
            &ViewParams {
                width: 128,
                height: 128,
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                focus_box: focus,
                supersample: 2,
                overlay_unseen: Some(&raw_mask),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(*ov_img.get_pixel(80, 64), Rgb(UNSEEN_MAGENTA));
        let left_px = ov_img.get_pixel(48, 64);
        assert_ne!(*left_px, Rgb(UNSEEN_MAGENTA));
        assert!(left_px[0] > 80 && left_px[0] < 160, "seen red region should be dimmed, got {:?}", left_px);

        // Also test bake_seen.png tagged format directly in overlay_unseen
        let mut bake_enc = vec![crate::hidden_fill::SEEN; 4 * 4];
        for y in 0..2 {
            for x in 2..4 {
                bake_enc[y * 4 + x] = crate::hidden_fill::UNSEEN;
            }
        }
        let bake_png = crate::hidden_fill::encode_mask_png(&bake_enc, 4, 4, "bake").unwrap();
        let hit_bake = ray_pick(&glb, 128, 128, 0.0, 0.0, 80.0, 64.0, focus, None, 0.5, Some(&bake_png))
            .unwrap()
            .unwrap();
        assert!(hit_bake.unseen);
        let hit_bake_seen = ray_pick(&glb, 128, 128, 0.0, 0.0, 48.0, 64.0, focus, None, 0.5, Some(&bake_png))
            .unwrap()
            .unwrap();
        assert!(!hit_bake_seen.unseen);
    }
}
