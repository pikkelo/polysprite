//! Complete zero-dependency binary glTF 2.0 (`.glb`) reader and writer.
//!
//! Loads and exports Polysprite high-poly, low-poly, UV-unwrapped, and textured
//! `.glb` meshes in pure Rust.

use std::fs;
use std::path::Path;

use serde_json::{json, Value};

use crate::error::KernelError;

#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub texture_png: Option<Vec<u8>>,
    pub alpha_cutout: bool,
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_i8_le(buf: &[u8], off: usize) -> i8 {
    buf[off] as i8
}

fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_comp_f32(buf: &[u8], off: usize, comp: u64, normalized: bool) -> f32 {
    match comp {
        5126 => read_f32_le(buf, off),
        5121 => {
            let v = buf[off] as f32;
            if normalized { v / 255.0 } else { v }
        }
        5123 => {
            let v = read_u16_le(buf, off) as f32;
            if normalized { v / 65535.0 } else { v }
        }
        5120 => {
            let v = read_i8_le(buf, off) as f32;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5122 => {
            let v = read_i16_le(buf, off) as f32;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        _ => 0.0,
    }
}

pub(crate) struct AccessorLayout {
    pub start: usize,
    pub count: usize,
    pub stride: usize,
    pub components: usize,
    pub component_type: u64,
    pub component_size: usize,
    pub normalized: bool,
}

/// Validate the last complete element against both the declared view and the actual BIN.
pub(crate) fn accessor_layout(
    gltf: &Value,
    bin_len: usize,
    index: usize,
    expected_components: Option<usize>,
) -> Result<AccessorLayout, String> {
    let acc = gltf["accessors"].get(index).ok_or_else(|| format!("missing accessor {}", index))?;
    let view = acc["bufferView"].as_u64().and_then(|v| usize::try_from(v).ok())
        .and_then(|i| gltf["bufferViews"].get(i)).ok_or("accessor missing bufferView")?;
    let components = match acc["type"].as_str() {
        Some("SCALAR") => 1,
        Some("VEC2") => 2,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        Some("MAT4") => 16,
        _ => return Err(format!("unsupported type for accessor {}", index)),
    };
    if expected_components.is_some_and(|k| k != components) {
        return Err(format!("unexpected component count for accessor {}", index));
    }
    let component_type = acc["componentType"].as_u64().ok_or("accessor missing componentType")?;
    let component_size = match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => return Err(format!("unsupported componentType {}", component_type)),
    };
    let size = |v: &Value| {
        v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("invalid accessor length or offset")
    };
    let optional_size = |v: &Value, key: &str| v.get(key).map(size).transpose();
    let count = size(&acc["count"])?;
    let view_start = optional_size(view, "byteOffset")?.unwrap_or(0);
    let view_len = size(&view["byteLength"])?;
    let offset = optional_size(acc, "byteOffset")?.unwrap_or(0);
    let elem = component_size * components;
    let stride = optional_size(view, "byteStride")?.filter(|&s| s != 0).unwrap_or(elem);
    if optional_size(view, "buffer")?.unwrap_or(0) != 0
        || view_start > bin_len || view_len > bin_len - view_start
        || offset > view_len || stride < elem
    {
        return Err(format!("accessor {} out of bounds", index));
    }
    let available = view_len - offset;
    if count != 0 && (available < elem || count - 1 > (available - elem) / stride) {
        return Err(format!("accessor {} out of bounds", index));
    }
    Ok(AccessorLayout {
        start: view_start + offset, count, stride, components, component_size, component_type,
        normalized: acc["normalized"].as_bool().unwrap_or(false),
    })
}

fn mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = s;
        }
    }
    out
}

fn node_local_matrix(node: &Value) -> [f64; 16] {
    if let Some(arr) = node["matrix"].as_array() {
        if arr.len() == 16 {
            // glTF stores column-major; convert to row-major
            let mut m = [0.0f64; 16];
            for col in 0..4 {
                for row in 0..4 {
                    m[row * 4 + col] = arr[col * 4 + row].as_f64().unwrap_or(if row == col { 1.0 } else { 0.0 });
                }
            }
            return m;
        }
    }
    let t = node["translation"].as_array().map(|a| {
        [
            a.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
        ]
    }).unwrap_or([0.0, 0.0, 0.0]);
    let s = node["scale"].as_array().map(|a| {
        [
            a.first().and_then(|v| v.as_f64()).unwrap_or(1.0),
            a.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0),
            a.get(2).and_then(|v| v.as_f64()).unwrap_or(1.0),
        ]
    }).unwrap_or([1.0, 1.0, 1.0]);
    let r = node["rotation"].as_array().map(|a| {
        [
            a.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0),
        ]
    }).unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let (qx, qy, qz, qw) = (r[0], r[1], r[2], r[3]);
    let qn = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    let (x, y, z, w) = if qn > 1e-12 {
        (qx / qn, qy / qn, qz / qn, qw / qn)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r01 = 2.0 * (x * y - z * w);
    let r02 = 2.0 * (x * z + y * w);
    let r10 = 2.0 * (x * y + z * w);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r12 = 2.0 * (y * z - x * w);
    let r20 = 2.0 * (x * z - y * w);
    let r21 = 2.0 * (y * z + x * w);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    [
        r00 * s[0], r01 * s[1], r02 * s[2], t[0],
        r10 * s[0], r11 * s[1], r12 * s[2], t[1],
        r20 * s[0], r21 * s[1], r22 * s[2], t[2],
        0.0,        0.0,        0.0,        1.0,
    ]
}

fn mat3_inv_transpose(m: &[f64; 16]) -> [f64; 9] {
    let a = m[0]; let b = m[1]; let c = m[2];
    let d = m[4]; let e = m[5]; let f = m[6];
    let g = m[8]; let h = m[9]; let i = m[10];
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
    if det.abs() <= 1e-18 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / det;
    // Cofactor matrix / det is already (M^-1)^T
    [
        c00 * inv, c01 * inv, c02 * inv,
        c10 * inv, c11 * inv, c12 * inv,
        c20 * inv, c21 * inv, c22 * inv,
    ]
}

fn is_identity_mat4(m: &[f64; 16]) -> bool {
    let id = mat4_identity();
    m.iter().zip(id.iter()).all(|(a, b)| (a - b).abs() <= 1e-6)
}

fn base_color_image_index(gltf: &Value) -> Option<usize> {
    if let Some(mats) = gltf["materials"].as_array() {
        let textures = gltf["textures"].as_array();
        let images = gltf["images"].as_array();
        for mat in mats {
            if let Some(ti) = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64() {
                if let Some(tex) = textures.and_then(|ts| ts.get(ti as usize)) {
                    if let Some(si) = tex["source"].as_u64() {
                        if images.map(|im| (si as usize) < im.len()).unwrap_or(false) {
                            return Some(si as usize);
                        }
                    }
                }
            }
        }
    }
    gltf["images"].as_array().filter(|a| !a.is_empty()).map(|_| 0)
}

/// Parse a binary `.glb` buffer into `MeshData` (merging all primitives in scene-graph DFS
/// order with world node transforms baked, matching Three.js).
/// Triangles of a glTF primitive: 4 = list, 5 = strip, 6 = fan. A list's stray last indices are
/// dropped so they can't shift every later triangle.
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

pub fn read_glb_bytes(data: &[u8]) -> Result<MeshData, String> {
    read_glb_with_wiggle(data, None)
}

pub(crate) fn read_glb_with_wiggle(data: &[u8], mut wiggle: Option<&mut Vec<[f32; 3]>>) -> Result<MeshData, String> {
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err("not a valid GLB file".into());
    }
    let json_len = read_u32_le(data, 12) as usize;
    if &data[16..20] != b"JSON" || 20 + json_len > data.len() {
        return Err("corrupt GLB JSON chunk".into());
    }
    let gltf: Value = serde_json::from_slice(&data[20..20 + json_len])
        .map_err(|e| format!("GLB JSON parse: {}", e))?;

    let bin_off = 20 + json_len;
    let bin: &[u8] = if bin_off + 8 <= data.len() && &data[bin_off + 4..bin_off + 8] == b"BIN\0" {
        let bin_len = read_u32_le(data, bin_off) as usize;
        let end = (bin_off + 8 + bin_len).min(data.len());
        &data[bin_off + 8..end]
    } else {
        &[]
    };

    // Scene-graph DFS traversal to match Three.js `root.traverse()` + node world transforms
    let mut ordered_meshes: Vec<(usize, [f64; 16])> = Vec::new();
    let mut visited_nodes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut seen_meshes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let n_meshes = gltf["meshes"].as_array().map(|a| a.len()).unwrap_or(0);

    if let Some(nodes) = gltf["nodes"].as_array() {
        fn visit(
            ni: usize,
            parent_m: [f64; 16],
            nodes: &[Value],
            n_meshes: usize,
            visited: &mut std::collections::HashSet<usize>,
            seen_meshes: &mut std::collections::HashSet<usize>,
            out: &mut Vec<(usize, [f64; 16])>,
        ) {
            if !visited.insert(ni) || ni >= nodes.len() {
                return;
            }
            let nd = &nodes[ni];
            let world = mat4_mul(&parent_m, &node_local_matrix(nd));
            if let Some(mi) = nd["mesh"].as_u64().map(|v| v as usize) {
                if mi < n_meshes {
                    seen_meshes.insert(mi);
                    out.push((mi, world));
                }
            }
            if let Some(children) = nd["children"].as_array() {
                for ch in children {
                    if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                        visit(ci, world, nodes, n_meshes, visited, seen_meshes, out);
                    }
                }
            }
        }

        if let Some(scenes) = gltf["scenes"].as_array() {
            if !scenes.is_empty() {
                let s_idx = gltf["scene"]
                    .as_u64()
                    .map(|v| v as usize)
                    .filter(|&i| i < scenes.len())
                    .unwrap_or(0);
                if let Some(roots) = scenes[s_idx]["nodes"].as_array() {
                    for r in roots {
                        if let Some(ri) = r.as_u64().map(|v| v as usize) {
                            visit(
                                ri,
                                mat4_identity(),
                                nodes,
                                n_meshes,
                                &mut visited_nodes,
                                &mut seen_meshes,
                                &mut ordered_meshes,
                            );
                        }
                    }
                }
            }
        }
    }
    for mi in 0..n_meshes {
        if !seen_meshes.contains(&mi) {
            ordered_meshes.push((mi, mat4_identity()));
        }
    }

    let mut out = MeshData::default();
    let mut any_normals = false;
    let mut any_uvs = false;
    if let Some(meshes) = gltf["meshes"].as_array() {
        for (mi, world_m) in ordered_meshes {
            let mesh = &meshes[mi];
            let Some(prims) = mesh["primitives"].as_array() else {
                continue;
            };
            let has_xform = !is_identity_mat4(&world_m);
            let nrm_m = if has_xform {
                mat3_inv_transpose(&world_m)
            } else {
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            };
            for prim in prims {
                // 0-3 are points and lines: no surface, so not part of the mesh (RB-37)
                let mode = prim["mode"].as_u64().unwrap_or(4);
                if mode > 6 || mode < 4 {
                    continue;
                }
                let base_vert = out.positions.len() as u32;
                let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64() else {
                    continue;
                };
                let pos = accessor_layout(&gltf, bin.len(), pos_acc as usize, Some(3))?;
                let (cs, pcomp, pnorm) = (pos.component_size, pos.component_type, pos.normalized);
                for i in 0..pos.count {
                    let o = pos.start + i * pos.stride;
                    let px = read_comp_f32(bin, o, pcomp, pnorm) as f64;
                    let py = read_comp_f32(bin, o + cs, pcomp, pnorm) as f64;
                    let pz = read_comp_f32(bin, o + cs * 2, pcomp, pnorm) as f64;
                    if has_xform {
                        out.positions.push([
                            (world_m[0] * px + world_m[1] * py + world_m[2] * pz + world_m[3]) as f32,
                            (world_m[4] * px + world_m[5] * py + world_m[6] * pz + world_m[7]) as f32,
                            (world_m[8] * px + world_m[9] * py + world_m[10] * pz + world_m[11]) as f32,
                        ]);
                    } else {
                        out.positions.push([px as f32, py as f32, pz as f32]);
                    }
                }
                let added = out.positions.len() - base_vert as usize;
                if let Some(rows) = wiggle.as_deref_mut() {
                    if let Some(index) = prim["attributes"]["_WIGGLE"].as_u64() {
                        let layout = accessor_layout(&gltf, bin.len(), index as usize, Some(3))?;
                        rows.resize(base_vert as usize, [0.0; 3]);
                        for i in 0..added.min(layout.count) {
                            let start = layout.start + i * layout.stride;
                            rows.push(std::array::from_fn(|c| read_comp_f32(
                                bin, start + c * layout.component_size, layout.component_type, layout.normalized,
                            )));
                        }
                    }
                    if !rows.is_empty() {
                        rows.resize(out.positions.len(), [0.0; 3]);
                    }
                }

                if let Some(n_acc) = prim["attributes"]["NORMAL"].as_u64() {
                    if let Ok(n) = accessor_layout(&gltf, bin.len(), n_acc as usize, Some(3)) {
                        any_normals = true;
                        let (ncs, ncomp, nnorm) = (n.component_size, n.component_type, n.normalized);
                        for i in 0..added.min(n.count) {
                            let o = n.start + i * n.stride;
                            let nx = read_comp_f32(bin, o, ncomp, nnorm) as f64;
                            let ny = read_comp_f32(bin, o + ncs, ncomp, nnorm) as f64;
                            let nz = read_comp_f32(bin, o + ncs * 2, ncomp, nnorm) as f64;
                            if has_xform {
                                let tx = nrm_m[0] * nx + nrm_m[1] * ny + nrm_m[2] * nz;
                                let ty = nrm_m[3] * nx + nrm_m[4] * ny + nrm_m[5] * nz;
                                let tz = nrm_m[6] * nx + nrm_m[7] * ny + nrm_m[8] * nz;
                                let l = (tx * tx + ty * ty + tz * tz).sqrt();
                                if l > 1e-12 {
                                    out.normals.push([(tx / l) as f32, (ty / l) as f32, (tz / l) as f32]);
                                } else {
                                    out.normals.push([0.0, 1.0, 0.0]);
                                }
                            } else {
                                out.normals.push([nx as f32, ny as f32, nz as f32]);
                            }
                        }
                        while out.normals.len() < out.positions.len() {
                            out.normals.push([0.0, 1.0, 0.0]);
                        }
                    } else {
                        out.normals.resize(out.positions.len(), [0.0, 1.0, 0.0]);
                    }
                } else {
                    out.normals.resize(out.positions.len(), [0.0, 1.0, 0.0]);
                }

                if let Some(uv_acc) = prim["attributes"]["TEXCOORD_0"].as_u64() {
                    if let Ok(uv) = accessor_layout(&gltf, bin.len(), uv_acc as usize, Some(2)) {
                        any_uvs = true;
                        let (ucs, ucomp, unorm) = (uv.component_size, uv.component_type, uv.normalized);
                        for i in 0..added.min(uv.count) {
                            let o = uv.start + i * uv.stride;
                            out.uvs.push([
                                read_comp_f32(bin, o, ucomp, unorm),
                                read_comp_f32(bin, o + ucs, ucomp, unorm),
                            ]);
                        }
                        while out.uvs.len() < out.positions.len() {
                            out.uvs.push([0.0, 0.0]);
                        }
                    } else {
                        out.uvs.resize(out.positions.len(), [0.0, 0.0]);
                    }
                } else {
                    out.uvs.resize(out.positions.len(), [0.0, 0.0]);
                }

                let mut prim_idx: Vec<u32> = Vec::new();
                if let Some(idx_acc) = prim["indices"].as_u64() {
                    let indices = accessor_layout(&gltf, bin.len(), idx_acc as usize, Some(1))?;
                    for i in 0..indices.count {
                        let o = indices.start + i * indices.stride;
                        prim_idx.push(match indices.component_type {
                            5125 => read_u32_le(bin, o),
                            5123 => read_u16_le(bin, o) as u32,
                            5121 => bin[o] as u32,
                            comp => return Err(format!("unsupported index componentType {}", comp)),
                        });
                    }
                } else {
                    prim_idx.extend(0..added as u32);
                }
                for t in triangle_list(mode, &prim_idx) {
                    if t.iter().all(|&i| (i as usize) < added) {
                        out.indices.extend(t.iter().map(|&i| base_vert + i));
                    }
                }
            }
        }
    }
    if !any_normals {
        out.normals.clear();
    }
    if !any_uvs {
        out.uvs.clear();
    }

    // Extract embedded baseColor texture PNG via materials -> textures -> images (fallback images[0])
    if let Some(img_idx) = base_color_image_index(&gltf) {
        if let Some(img0) = gltf["images"].get(img_idx) {
            if let Some(bv_idx) = img0["bufferView"].as_u64() {
                if let Some(bv) = gltf["bufferViews"].get(bv_idx as usize) {
                    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
                    let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
                    if off <= bin.len() && len <= bin.len() - off {
                        out.texture_png = Some(bin[off..off + len].to_vec());
                    }
                }
            }
        }
    }
    if let Some(mats) = gltf["materials"].as_array() {
        out.alpha_cutout = mats
            .iter()
            .any(|m| m["alphaMode"].as_str() == Some("MASK"));
    }

    Ok(out)
}

pub fn read_glb_file(path: &Path) -> Result<MeshData, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    read_glb_bytes(&data)
}

/// Encode `MeshData` into binary glTF 2.0 `.glb` bytes with explicit `include_normals` control.
/// When `include_normals` is `false`, `NORMAL` is omitted even if `mesh.normals` is populated.
pub fn write_glb_bytes_opts(mesh: &MeshData, include_normals: bool) -> Result<Vec<u8>, KernelError> {
    write_glb(mesh, include_normals, false)
}

/// Bakes retain the JSON ordering used by the reference texture pipeline.
pub(crate) fn write_baked_glb(mesh: &MeshData) -> Result<Vec<u8>, KernelError> {
    write_glb(mesh, true, true)
}

fn write_glb(mesh: &MeshData, include_normals: bool, sort_keys: bool) -> Result<Vec<u8>, KernelError> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Err(KernelError::invalid("write_glb_bytes: empty mesh"));
    }

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut attrs = serde_json::Map::new();

    let pad4 = |b: &mut Vec<u8>| {
        while b.len() % 4 != 0 {
            b.push(0);
        }
    };

    // 0: POSITION
    let pos_off = bin.len();
    for p in &mesh.positions {
        for v in p {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;
    pad4(&mut bin);
    let pos_bv = buffer_views.len();
    buffer_views.push(json!({"buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962}));
    let pos_acc = accessors.len();
    accessors.push(json!({
        "bufferView": pos_bv,
        "componentType": 5126,
        "count": mesh.positions.len(),
        "type": "VEC3",
        "min": min_p,
        "max": max_p,
    }));
    attrs.insert("POSITION".into(), json!(pos_acc));

    // Optional NORMAL
    if include_normals && mesh.normals.len() == mesh.positions.len() {
        let n_off = bin.len();
        for n in &mesh.normals {
            for v in n {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let n_len = bin.len() - n_off;
        pad4(&mut bin);
        let n_bv = buffer_views.len();
        buffer_views.push(json!({"buffer": 0, "byteOffset": n_off, "byteLength": n_len, "target": 34962}));
        let n_acc = accessors.len();
        accessors.push(json!({
            "bufferView": n_bv,
            "componentType": 5126,
            "count": mesh.normals.len(),
            "type": "VEC3",
        }));
        attrs.insert("NORMAL".into(), json!(n_acc));
    }

    // Optional TEXCOORD_0
    if mesh.uvs.len() == mesh.positions.len() {
        let u_off = bin.len();
        for uv in &mesh.uvs {
            bin.extend_from_slice(&uv[0].to_le_bytes());
            bin.extend_from_slice(&uv[1].to_le_bytes());
        }
        let u_len = bin.len() - u_off;
        pad4(&mut bin);
        let u_bv = buffer_views.len();
        buffer_views.push(json!({"buffer": 0, "byteOffset": u_off, "byteLength": u_len, "target": 34962}));
        let u_acc = accessors.len();
        accessors.push(json!({
            "bufferView": u_bv,
            "componentType": 5126,
            "count": mesh.uvs.len(),
            "type": "VEC2",
        }));
        attrs.insert("TEXCOORD_0".into(), json!(u_acc));
    }

    // INDICES (u32)
    let idx_off = bin.len();
    for &i in &mesh.indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    pad4(&mut bin);
    let idx_bv = buffer_views.len();
    buffer_views.push(json!({"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963}));
    let idx_acc = accessors.len();
    accessors.push(json!({
        "bufferView": idx_bv,
        "componentType": 5125,
        "count": mesh.indices.len(),
        "type": "SCALAR",
    }));

    let mut prim = json!({
        "attributes": Value::Object(attrs),
        "indices": idx_acc,
        "mode": 4,
    });

    let mut root = json!({
        "asset": {"version": "2.0", "generator": "Polysprite Rust"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": []}],
        "buffers": [{"byteLength": 0}],
        "bufferViews": [],
        "accessors": [],
    });

    if let Some(ref png) = mesh.texture_png {
        let img_off = bin.len();
        bin.extend_from_slice(png);
        let img_len = png.len();
        pad4(&mut bin);
        let img_bv = buffer_views.len();
        buffer_views.push(json!({"buffer": 0, "byteOffset": img_off, "byteLength": img_len}));
        prim["material"] = json!(0);
        let mut mat = json!({
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": false,
        });
        if mesh.alpha_cutout {
            mat["alphaMode"] = json!("MASK");
            mat["alphaCutoff"] = json!(0.5);
        }
        root["materials"] = json!([mat]);
        root["textures"] = json!([{"source": 0, "sampler": 0}]);
        root["samplers"] = json!([{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}]);
        root["images"] = json!([{"bufferView": img_bv, "mimeType": "image/png"}]);
    }

    root["meshes"][0]["primitives"] = json!([prim]);
    root["buffers"][0]["byteLength"] = json!(bin.len());
    root["bufferViews"] = Value::Array(buffer_views);
    root["accessors"] = Value::Array(accessors);

    if sort_keys {
        root.sort_all_objects();
    }
    let mut json_bytes = serde_json::to_vec(&root).map_err(|e| KernelError::internal(e.to_string()))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    Ok(glb)
}

/// Encode `MeshData` into binary glTF 2.0 `.glb` bytes with explicit `include_normals` toggle.
pub fn save_glb_opts(mesh: &MeshData, include_normals: bool) -> Result<Vec<u8>, KernelError> {
    write_glb_bytes_opts(mesh, include_normals)
}

/// Encode `MeshData` into binary glTF 2.0 `.glb` bytes (delegates to `save_glb_opts(..., true)`).
pub fn save_glb(mesh: &MeshData) -> Result<Vec<u8>, KernelError> {
    save_glb_opts(mesh, true)
}

/// Encode `MeshData` into binary glTF 2.0 `.glb` bytes (with optional normals, UVs, and embedded PNG texture).
pub fn write_glb_bytes(mesh: &MeshData) -> Result<Vec<u8>, String> {
    write_glb_bytes_opts(mesh, true).map_err(|e| e.message)
}

pub fn write_glb_file(path: &Path, mesh: &MeshData) -> Result<(), String> {
    let bytes = write_glb_bytes(mesh)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir: {}", e))?;
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {}", path.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_accessor_ends_at_its_own_view_boundary() {
        let mut gltf = json!({
            "bufferViews": [{"buffer": 0, "byteOffset": 2, "byteLength": 8, "byteStride": 4}],
            "accessors": [{"bufferView": 0, "byteOffset": 2, "count": 2,
                           "componentType": 5123, "type": "SCALAR"}],
        });
        let bytes = [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 99, 99];
        let (values, _, _) = crate::rig3d::read_accessor_u32(&gltf, &bytes, 0).unwrap();
        assert_eq!(values, [1, 2]);
        gltf["bufferViews"][0]["byteLength"] = json!(7);
        assert!(crate::rig3d::read_accessor_u32(&gltf, &bytes, 0).is_err());
    }

    #[test]
    fn test_glb_roundtrip_with_texture() {
        let mut img = image::RgbaImage::new(4, 4);
        for p in img.pixels_mut() {
            *p = image::Rgba([200, 120, 60, 255]);
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();

        let mesh = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            texture_png: Some(png.clone()),
            alpha_cutout: true,
        };
        let bytes = write_glb_bytes(&mesh).expect("write glb");
        let parsed = read_glb_bytes(&bytes).expect("read glb");
        assert_eq!(parsed.positions.len(), 3);
        assert_eq!(parsed.indices, vec![0, 1, 2]);
        assert_eq!(parsed.uvs.len(), 3);
        assert_eq!(parsed.texture_png.as_deref(), Some(png.as_slice()));
        assert!(parsed.alpha_cutout);
        // cutouts cull back faces, as CONTENTS.txt tells the user (RB-22)
        let gltf = super::super::glb_patch::GlbDoc::json_from_bytes(&bytes).unwrap();
        assert_eq!(gltf["materials"][0]["doubleSided"], false);
        assert_eq!(gltf["materials"][0]["alphaMode"], "MASK");
    }

    #[test]
    fn strips_fans_and_lines_are_read_as_what_they_are() {
        // RB-37
        assert_eq!(triangle_list(5, &[0, 1, 2, 3]), vec![[0, 1, 2], [2, 1, 3]]);
        assert_eq!(triangle_list(6, &[0, 1, 2, 3]), vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(triangle_list(4, &[0, 1, 2, 3]), vec![[0, 1, 2]]);
        let quad = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            indices: vec![0, 1, 2, 2, 1, 3],
            ..Default::default()
        };
        let mut gltf = super::super::glb_patch::GlbDoc::from_bytes(&write_glb_bytes(&quad).unwrap()).unwrap();
        // a second primitive drawn as lines on the same vertices
        let mut lines = gltf.gltf["meshes"][0]["primitives"][0].clone();
        lines["mode"] = serde_json::json!(1);
        gltf.gltf["meshes"][0]["primitives"].as_array_mut().unwrap().push(lines);
        let m = read_glb_bytes(&gltf.to_bytes().unwrap()).unwrap();
        assert_eq!(m.indices.len(), 6, "the lines became triangles");
        assert_eq!(m.positions.len(), 4);
    }

    #[test]
    fn save_glb_opts_respects_include_normals_flag() {
        let mesh = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            texture_png: None,
            alpha_cutout: false,
        };

        // Default save_glb includes normals
        let with_n = save_glb(&mesh).unwrap();
        let gltf_with = super::super::glb_patch::GlbDoc::json_from_bytes(&with_n).unwrap();
        assert!(gltf_with["meshes"][0]["primitives"][0]["attributes"].get("NORMAL").is_some());
        let parsed_with = read_glb_bytes(&with_n).unwrap();
        assert_eq!(parsed_with.normals.len(), 3);

        // save_glb_opts(include_normals = false) omits NORMAL completely
        let without_n = save_glb_opts(&mesh, false).unwrap();
        let gltf_without = super::super::glb_patch::GlbDoc::json_from_bytes(&without_n).unwrap();
        assert!(gltf_without["meshes"][0]["primitives"][0]["attributes"].get("NORMAL").is_none());
        assert!(gltf_without["meshes"][0]["primitives"][0]["attributes"].get("POSITION").is_some());
        assert!(gltf_without["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some());
        let parsed_without = read_glb_bytes(&without_n).unwrap();
        assert!(parsed_without.normals.is_empty());
        assert_eq!(parsed_without.positions.len(), 3);
        assert_eq!(parsed_without.uvs.len(), 3);
        assert!(without_n.len() < with_n.len());
    }
}
