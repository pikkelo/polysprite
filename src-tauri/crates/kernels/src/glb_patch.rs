//! In-place binary glTF 2.0 (`.glb`) surface reader and non-destructive patcher.
//!
//! Preserves skins, animations, materials, samplers, extra nodes, and `_WIGGLE` attributes.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::Path;

use serde_json::{json, Value};

#[derive(Clone, Debug, Default)]
pub struct GlbSurface {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[usize; 3]>,
    pub wiggle: Option<Vec<[f32; 3]>>,
}

/// Shared procedural binary glTF 2.0 (`.glb`) document helper.
/// Used by `glb_patch`, `pixel_post`, `rig3d`, `expressions`, `parts3d`, and `routes_palette`.
#[derive(Clone, Debug)]
pub struct GlbDoc {
    pub gltf: Value,
    pub bin: Vec<u8>,
}

/// `GlbDoc` under a format-neutral name (the studio kernel names no file format).
pub type ModelDoc = GlbDoc;

impl GlbDoc {
    /// Construct a fresh minimal glTF 2.0 document with an empty binary chunk.
    pub fn new_empty(generator: &str) -> Self {
        Self {
            gltf: json!({
                "asset": {"version": "2.0", "generator": generator},
                "scene": 0,
                "scenes": [],
                "nodes": [],
                "meshes": [],
                "buffers": [{"byteLength": 0}],
                "bufferViews": [],
                "accessors": [],
            }),
            bin: Vec::new(),
        }
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        parse_glb(data)
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        Self::from_bytes(&data)
    }

    /// Parse only the glTF JSON chunk from GLB bytes without copying the BIN chunk.
    pub fn json_from_bytes(data: &[u8]) -> Result<Value, String> {
        parse_glb_json(data).map(|(gltf, _)| gltf)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        encode_glb(self.clone())
    }

    pub fn into_bytes(self) -> Result<Vec<u8>, String> {
        encode_glb(self)
    }

    pub fn write_file(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_bytes()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
        }
        fs::write(path, bytes).map_err(|e| format!("write {}: {}", path.display(), e))
    }

    /// Append raw bytes (4-byte aligned) as a new `bufferView` on buffer 0.
    pub fn append_buffer_view(&mut self, raw: &[u8], target: Option<u64>) -> usize {
        pad4(&mut self.bin);
        let off = self.bin.len();
        self.bin.extend_from_slice(raw);
        pad4(&mut self.bin);
        if self.gltf.get("bufferViews").and_then(|v| v.as_array()).is_none() {
            self.gltf["bufferViews"] = json!([]);
        }
        let mut bv = json!({"buffer": 0, "byteOffset": off, "byteLength": raw.len()});
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        let bv_idx = self.gltf["bufferViews"].as_array().unwrap().len();
        self.gltf["bufferViews"].as_array_mut().unwrap().push(bv);
        bv_idx
    }

    /// Append a `FLOAT` (5126) accessor (`"SCALAR"`, `"VEC2"`, `"VEC3"`, `"VEC4"`, `"MAT4"`).
    /// When `with_minmax` is true and `values` is non-empty, populates `min`/`max`.
    pub fn append_f32_accessor(
        &mut self,
        values: &[f32],
        acc_type: &str,
        target: Option<u64>,
        with_minmax: bool,
    ) -> usize {
        let k = match acc_type {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => 1,
        };
        let count = values.len() / k;
        let mut raw = Vec::with_capacity(count * k * 4);
        let mut mn = vec![f32::INFINITY; k];
        let mut mx = vec![f32::NEG_INFINITY; k];
        for i in 0..count {
            for c in 0..k {
                let v = values[i * k + c];
                raw.extend_from_slice(&v.to_le_bytes());
                if with_minmax {
                    if v < mn[c] {
                        mn[c] = v;
                    }
                    if v > mx[c] {
                        mx[c] = v;
                    }
                }
            }
        }
        let bv_idx = self.append_buffer_view(&raw, target);
        if self.gltf.get("accessors").and_then(|v| v.as_array()).is_none() {
            self.gltf["accessors"] = json!([]);
        }
        let mut acc = json!({
            "bufferView": bv_idx,
            "componentType": 5126u64,
            "count": count,
            "type": acc_type,
        });
        if with_minmax && count > 0 {
            acc["min"] = json!(mn);
            acc["max"] = json!(mx);
        }
        let acc_idx = self.gltf["accessors"].as_array().unwrap().len();
        self.gltf["accessors"].as_array_mut().unwrap().push(acc);
        acc_idx
    }

    /// Append an `UNSIGNED_BYTE` (5121) `VEC4` accessor (e.g. compact `JOINTS_0`).
    pub fn append_u8_vec4_accessor(
        &mut self,
        values: &[[u8; 4]],
        target: Option<u64>,
    ) -> usize {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for v in values {
            raw.extend_from_slice(v);
        }
        append_accessor(
            &mut self.gltf,
            &mut self.bin,
            &raw,
            values.len(),
            5121,
            "VEC4",
            target,
            None,
        )
    }

    /// Append an `UNSIGNED_SHORT` (5123) `VEC4` accessor (e.g. `JOINTS_0`).
    pub fn append_u16_vec4_accessor(
        &mut self,
        values: &[[u16; 4]],
        target: Option<u64>,
    ) -> usize {
        let mut raw = Vec::with_capacity(values.len() * 8);
        for v in values {
            for &c in v {
                raw.extend_from_slice(&c.to_le_bytes());
            }
        }
        append_accessor(
            &mut self.gltf,
            &mut self.bin,
            &raw,
            values.len(),
            5123,
            "VEC4",
            target,
            None,
        )
    }

    /// Append an `UNSIGNED_INT` (5125) `SCALAR` accessor (e.g. mesh `indices`).
    pub fn append_u32_accessor(&mut self, values: &[u32], target: Option<u64>) -> usize {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        append_accessor(
            &mut self.gltf,
            &mut self.bin,
            &raw,
            values.len(),
            5125,
            "SCALAR",
            target,
            None,
        )
    }

    pub fn read_accessor_f32(&self, acc_idx: usize, k: usize) -> Result<Vec<f32>, String> {
        read_accessor_f32_n(&self.gltf, &self.bin, acc_idx, k)
    }

    pub fn read_accessor_u32(&self, acc_idx: usize) -> Result<Vec<u32>, String> {
        read_accessor_u32(&self.gltf, &self.bin, acc_idx)
    }

    pub fn base_color_image_index(&self) -> Option<usize> {
        base_color_image_index(&self.gltf)
    }

    pub fn base_color_png(&self) -> Option<Vec<u8>> {
        let ii = self.base_color_image_index()?;
        let bv_idx = self.gltf["images"][ii]["bufferView"].as_u64()? as usize;
        let bv = self.gltf["bufferViews"].get(bv_idx)?;
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
        if off > self.bin.len() || len > self.bin.len() - off {
            return None;
        }
        Some(self.bin[off..off + len].to_vec())
    }

    /// Splice (or attach) a PNG as the baseColor image, shifting later `bufferView` offsets.
    pub fn splice_image_png(&mut self, png_bytes: &[u8]) {
        set_base_color_png(&mut self.gltf, &mut self.bin, png_bytes);
    }

    /// Sync glTF material `alphaMode` / `alphaCutoff` / `doubleSided` for cutout alpha.
    pub fn sync_alpha_mode(&mut self, has_cutout: bool) {
        sync_gltf_alpha_mode(&mut self.gltf, has_cutout);
    }

    /// Set `magFilter` and `minFilter` on glTF samplers (`9728` NEAREST vs `9729` LINEAR).
    /// Creates sampler 0 and links any samplerless textures when no samplers exist.
    pub fn set_sampler_nearest(&mut self, nearest: bool) {
        let filt = if nearest { 9728 } else { 9729 };
        if self
            .gltf
            .get("samplers")
            .and_then(|s| s.as_array())
            .map(|a| a.is_empty())
            .unwrap_or(true)
        {
            self.gltf["samplers"] = json!([{"magFilter": filt, "minFilter": filt}]);
            if let Some(texs) = self.gltf.get_mut("textures").and_then(|t| t.as_array_mut()) {
                for t in texs {
                    if t.get("sampler").is_none() {
                        t["sampler"] = json!(0);
                    }
                }
            }
        } else if let Some(samps) = self.gltf.get_mut("samplers").and_then(|s| s.as_array_mut()) {
            for s in samps {
                s["magFilter"] = json!(filt);
                s["minFilter"] = json!(filt);
            }
        }
    }

    /// Return true if the baseColor texture's sampler (or sampler 0) uses NEAREST filtering (`9728`).
    pub fn is_sampler_nearest(&self) -> bool {
        let sampler_idx = base_color_texture_index(&self.gltf)
            .and_then(|ti| {
                self.gltf
                    .get("textures")
                    .and_then(|ts| ts.get(ti))
                    .and_then(|t| t.get("sampler"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
            })
            .unwrap_or(0);
        self.gltf
            .get("samplers")
            .and_then(|s| s.get(sampler_idx).or_else(|| s.get(0)))
            .and_then(|s| s.get("magFilter").or_else(|| s.get("minFilter")))
            .and_then(|v| v.as_u64())
            .map(|f| f == 9728)
            .unwrap_or(false)
    }

    /// Return `(mesh_idx, prim_idx)` pairs in scene-graph DFS order (matching Three.js `traverse`).
    pub fn scene_dfs_primitives(&self) -> Vec<(usize, usize)> {
        ordered_primitives(&self.gltf)
    }

    /// Bake non-identity mesh node world transforms into `POSITION`/`NORMAL` and clear them.
    pub fn bake_node_transforms(&mut self) {
        clear_mesh_transforms(&mut self.gltf, &mut self.bin);
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

fn parse_glb_json(data: &[u8]) -> Result<(Value, usize), String> {
    if data.len() < 20 || &data[0..4] != b"glTF" || read_u32_le(data, 4) != 2 {
        return Err("not a valid GLB file".into());
    }
    let json_len = read_u32_le(data, 12) as usize;
    if &data[16..20] != b"JSON" || 20 + json_len > data.len() {
        return Err("corrupt GLB JSON chunk".into());
    }
    let gltf: Value = serde_json::from_slice(&data[20..20 + json_len])
        .map_err(|e| format!("GLB JSON parse: {}", e))?;
    Ok((gltf, 20 + json_len))
}

fn parse_glb(data: &[u8]) -> Result<GlbDoc, String> {
    let (gltf, bin_off) = parse_glb_json(data)?;
    let bin = if bin_off + 8 <= data.len() && &data[bin_off + 4..bin_off + 8] == b"BIN\0" {
        let bin_len = read_u32_le(data, bin_off) as usize;
        let end = (bin_off + 8 + bin_len).min(data.len());
        data[bin_off + 8..end].to_vec()
    } else {
        Vec::new()
    };
    Ok(GlbDoc { gltf, bin })
}

fn encode_glb(mut doc: GlbDoc) -> Result<Vec<u8>, String> {
    pad4(&mut doc.bin);
    if doc.gltf.get("buffers").and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(true) {
        doc.gltf["buffers"] = json!([{"byteLength": doc.bin.len()}]);
    } else {
        doc.gltf["buffers"][0]["byteLength"] = json!(doc.bin.len());
    }
    let mut json_bytes = serde_json::to_vec(&doc.gltf).map_err(|e| format!("encode gltf: {}", e))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + doc.bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(doc.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&doc.bin);
    Ok(out)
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
            for k in 0..4 {
                out[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
            }
        }
    }
    out
}

fn is_identity_mat4(m: &[f64; 16]) -> bool {
    let id = mat4_identity();
    m.iter().zip(id.iter()).all(|(a, b)| (a - b).abs() <= 1e-6)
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
    [
        c00 * inv, c01 * inv, c02 * inv,
        c10 * inv, c11 * inv, c12 * inv,
        c20 * inv, c21 * inv, c22 * inv,
    ]
}

fn node_local_matrix(node: &Value) -> [f64; 16] {
    if let Some(arr) = node["matrix"].as_array() {
        if arr.len() == 16 {
            let mut m = [0.0f64; 16];
            for col in 0..4 {
                for row in 0..4 {
                    m[row * 4 + col] = arr[col * 4 + row]
                        .as_f64()
                        .unwrap_or(if row == col { 1.0 } else { 0.0 });
                }
            }
            return m;
        }
    }
    let t = node["translation"]
        .as_array()
        .map(|a| [
            a.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
        ])
        .unwrap_or([0.0, 0.0, 0.0]);
    let s = node["scale"]
        .as_array()
        .map(|a| [
            a.first().and_then(|v| v.as_f64()).unwrap_or(1.0),
            a.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0),
            a.get(2).and_then(|v| v.as_f64()).unwrap_or(1.0),
        ])
        .unwrap_or([1.0, 1.0, 1.0]);
    let r = node["rotation"]
        .as_array()
        .map(|a| [
            a.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
            a.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0),
        ])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let qn = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
    let (x, y, z, w) = if qn > 1e-12 {
        (r[0] / qn, r[1] / qn, r[2] / qn, r[3] / qn)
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

fn read_comp_f64(buf: &[u8], off: usize, comp: u64, normalized: bool) -> f64 {
    match comp {
        5126 => read_f32_le(buf, off) as f64,
        5121 => {
            let v = buf[off] as f64;
            if normalized { v / 255.0 } else { v }
        }
        5123 => {
            let v = read_u16_le(buf, off) as f64;
            if normalized { v / 65535.0 } else { v }
        }
        5120 => {
            let v = (buf[off] as i8) as f64;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5122 => {
            let v = read_i16_le(buf, off) as f64;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        _ => 0.0,
    }
}

fn read_accessor_f32_n(gltf: &Value, bin: &[u8], acc_idx: usize, k: usize) -> Result<Vec<f32>, String> {
    let layout = crate::glb_io::accessor_layout(gltf, bin.len(), acc_idx, Some(k))?;
    let (cs, comp, norm) = (layout.component_size, layout.component_type, layout.normalized);
    let mut out = Vec::new();
    out.try_reserve_exact(layout.count * k).map_err(|_| "accessor is too large")?;
    for i in 0..layout.count {
        let base = layout.start + i * layout.stride;
        for c in 0..k {
            out.push(read_comp_f64(bin, base + c * cs, comp, norm) as f32);
        }
    }
    Ok(out)
}

fn read_accessor_u32(gltf: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<u32>, String> {
    let layout = crate::glb_io::accessor_layout(gltf, bin.len(), acc_idx, Some(1))?;
    let mut out = Vec::new();
    out.try_reserve_exact(layout.count).map_err(|_| "accessor is too large")?;
    for i in 0..layout.count {
        let o = layout.start + i * layout.stride;
        out.push(match layout.component_type {
            5125 => read_u32_le(bin, o),
            5123 => read_u16_le(bin, o) as u32,
            5121 => bin[o] as u32,
            comp => return Err(format!("unsupported index componentType {}", comp)),
        });
    }
    Ok(out)
}

fn append_accessor(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    raw: &[u8],
    count: usize,
    comp_type: u64,
    acc_type: &str,
    target: Option<u64>,
    min_max: Option<([f32; 3], [f32; 3])>,
) -> usize {
    pad4(bin);
    let off = bin.len();
    bin.extend_from_slice(raw);
    pad4(bin);
    if gltf.get("bufferViews").and_then(|v| v.as_array()).is_none() {
        gltf["bufferViews"] = json!([]);
    }
    if gltf.get("accessors").and_then(|v| v.as_array()).is_none() {
        gltf["accessors"] = json!([]);
    }
    let mut bv = json!({"buffer": 0, "byteOffset": off, "byteLength": raw.len()});
    if let Some(t) = target {
        bv["target"] = json!(t);
    }
    let bv_idx = gltf["bufferViews"].as_array().unwrap().len();
    gltf["bufferViews"].as_array_mut().unwrap().push(bv);
    let mut acc = json!({
        "bufferView": bv_idx,
        "componentType": comp_type,
        "count": count,
        "type": acc_type,
    });
    if let Some((mn, mx)) = min_max {
        acc["min"] = json!(mn);
        acc["max"] = json!(mx);
    }
    let acc_idx = gltf["accessors"].as_array().unwrap().len();
    gltf["accessors"].as_array_mut().unwrap().push(acc);
    acc_idx
}

fn write_vec3_accessor(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    existing_idx: Option<usize>,
    vecs: &[[f32; 3]],
    with_minmax: bool,
) -> usize {
    let mut raw = Vec::with_capacity(vecs.len() * 12);
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for v in vecs {
        for a in 0..3 {
            raw.extend_from_slice(&v[a].to_le_bytes());
            mn[a] = mn[a].min(v[a]);
            mx[a] = mx[a].max(v[a]);
        }
    }
    // Try overwriting in-place when layout is tightly packed FLOAT VEC3 of same count
    if let Some(ai) = existing_idx {
        let can_inplace = crate::glb_io::accessor_layout(gltf, bin.len(), ai, Some(3)).ok()
            .filter(|layout| layout.component_type == 5126 && layout.count == vecs.len() && layout.stride == 12)
            .map(|layout| layout.start);
        if let Some(start) = can_inplace {
            bin[start..start + raw.len()].copy_from_slice(&raw);
            if with_minmax && !vecs.is_empty() {
                gltf["accessors"][ai]["min"] = json!(mn);
                gltf["accessors"][ai]["max"] = json!(mx);
            }
            return ai;
        }
    }
    let mm = if with_minmax && !vecs.is_empty() { Some((mn, mx)) } else { None };
    append_accessor(gltf, bin, &raw, vecs.len(), 5126, "VEC3", Some(34962), mm)
}

/// Return `(mesh_idx, prim_idx)` pairs in scene-graph DFS order (matching Three.js `traverse`).
fn ordered_primitives(gltf: &Value) -> Vec<(usize, usize)> {
    let n_meshes = gltf["meshes"].as_array().map(|a| a.len()).unwrap_or(0);
    let mut ordered_meshes: Vec<usize> = Vec::new();
    let mut visited: HashSet<usize> = HashSet::new();

    if let Some(nodes) = gltf["nodes"].as_array() {
        fn visit(
            ni: usize,
            nodes: &[Value],
            n_meshes: usize,
            visited: &mut HashSet<usize>,
            out: &mut Vec<usize>,
        ) {
            if !visited.insert(ni) || ni >= nodes.len() {
                return;
            }
            if let Some(mi) = nodes[ni]["mesh"].as_u64().map(|v| v as usize) {
                if mi < n_meshes {
                    out.push(mi);
                }
            }
            if let Some(chs) = nodes[ni]["children"].as_array() {
                for ch in chs {
                    if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                        visit(ci, nodes, n_meshes, visited, out);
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
                            visit(ri, nodes, n_meshes, &mut visited, &mut ordered_meshes);
                        }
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
    let mut out = Vec::new();
    if let Some(meshes) = gltf["meshes"].as_array() {
        for mi in ordered_meshes {
            if let Some(prims) = meshes[mi]["primitives"].as_array() {
                for (pi, p) in prims.iter().enumerate() {
                    if p["attributes"]["POSITION"].as_u64().is_some() {
                        out.push((mi, pi));
                    }
                }
            }
        }
    }
    out
}

/// Bake non-identity mesh node world transforms into POSITION/NORMAL and clear them
/// (`pixelpost._glb_clear_mesh_transforms`).
fn clear_mesh_transforms(gltf: &mut Value, bin: &mut Vec<u8>) {
    let n_nodes = gltf["nodes"].as_array().map(|a| a.len()).unwrap_or(0);
    if n_nodes == 0 {
        return;
    }
    let mut parents: HashMap<usize, usize> = HashMap::new();
    let mut local_mats = Vec::with_capacity(n_nodes);
    let mut mesh_to_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    if let Some(nodes) = gltf["nodes"].as_array() {
        for (pi, nd) in nodes.iter().enumerate() {
            local_mats.push(node_local_matrix(nd));
            if let Some(mi) = nd["mesh"].as_u64().map(|v| v as usize) {
                mesh_to_nodes.entry(mi).or_default().push(pi);
            }
            if let Some(chs) = nd["children"].as_array() {
                for ch in chs {
                    if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                        parents.insert(ci, pi);
                    }
                }
            }
        }
    }
    let mut joint_nodes: HashSet<usize> = HashSet::new();
    if let Some(skins) = gltf["skins"].as_array() {
        for s in skins {
            if let Some(js) = s["joints"].as_array() {
                for j in js {
                    if let Some(ji) = j.as_u64().map(|v| v as usize) {
                        joint_nodes.insert(ji);
                    }
                }
            }
        }
    }
    let world_of = |ni: usize| -> [f64; 16] {
        let mut chain = Vec::new();
        let mut cur = Some(ni);
        let mut guard = 0;
        while let Some(c) = cur {
            chain.push(c);
            cur = parents.get(&c).copied();
            guard += 1;
            if guard > n_nodes {
                break;
            }
        }
        let mut w = mat4_identity();
        for &c in chain.iter().rev() {
            w = mat4_mul(&w, &local_mats[c]);
        }
        w
    };

    for (mi, n_indices) in mesh_to_nodes {
        let mw = world_of(n_indices[0]);
        if !is_identity_mat4(&mw) {
            let nrm_m = mat3_inv_transpose(&mw);
            let n_prims = gltf["meshes"][mi]["primitives"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            let mut done_accs: HashSet<usize> = HashSet::new();
            for pi in 0..n_prims {
                if let Some(pos_i) = gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"]
                    .as_u64()
                    .map(|v| v as usize)
                {
                    if done_accs.insert(pos_i) {
                        if let Ok(raw_p) = read_accessor_f32_n(gltf, bin, pos_i, 3) {
                            let transformed: Vec<[f32; 3]> = raw_p
                                .chunks_exact(3)
                                .map(|c| {
                                    let (x, y, z) = (c[0] as f64, c[1] as f64, c[2] as f64);
                                    [
                                        (mw[0] * x + mw[1] * y + mw[2] * z + mw[3]) as f32,
                                        (mw[4] * x + mw[5] * y + mw[6] * z + mw[7]) as f32,
                                        (mw[8] * x + mw[9] * y + mw[10] * z + mw[11]) as f32,
                                    ]
                                })
                                .collect();
                            let new_i = write_vec3_accessor(gltf, bin, Some(pos_i), &transformed, true);
                            gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"] = json!(new_i);
                            done_accs.insert(new_i);
                        }
                    }
                }
                if let Some(nrm_i) = gltf["meshes"][mi]["primitives"][pi]["attributes"]["NORMAL"]
                    .as_u64()
                    .map(|v| v as usize)
                {
                    if done_accs.insert(nrm_i) {
                        if let Ok(raw_n) = read_accessor_f32_n(gltf, bin, nrm_i, 3) {
                            let transformed: Vec<[f32; 3]> = raw_n
                                .chunks_exact(3)
                                .map(|c| {
                                    let (x, y, z) = (c[0] as f64, c[1] as f64, c[2] as f64);
                                    let nx = nrm_m[0] * x + nrm_m[1] * y + nrm_m[2] * z;
                                    let ny = nrm_m[3] * x + nrm_m[4] * y + nrm_m[5] * z;
                                    let nz = nrm_m[6] * x + nrm_m[7] * y + nrm_m[8] * z;
                                    let l = (nx * nx + ny * ny + nz * nz).sqrt();
                                    if l > 1e-12 {
                                        [(nx / l) as f32, (ny / l) as f32, (nz / l) as f32]
                                    } else {
                                        [0.0, 1.0, 0.0]
                                    }
                                })
                                .collect();
                            let new_i = write_vec3_accessor(gltf, bin, Some(nrm_i), &transformed, false);
                            gltf["meshes"][mi]["primitives"][pi]["attributes"]["NORMAL"] = json!(new_i);
                            done_accs.insert(new_i);
                        }
                    }
                }
            }
        }
        for ni in n_indices {
            let mut cur = Some(ni);
            let mut guard = 0;
            while let Some(c) = cur {
                if !joint_nodes.contains(&c) {
                    if let Some(obj) = gltf["nodes"][c].as_object_mut() {
                        obj.remove("matrix");
                        obj.remove("translation");
                        obj.remove("rotation");
                        obj.remove("scale");
                    }
                }
                cur = parents.get(&c).copied();
                guard += 1;
                if guard > n_nodes {
                    break;
                }
            }
        }
    }
}

fn base_color_texture_index(gltf: &Value) -> Option<usize> {
    let mats = gltf["materials"].as_array()?;
    for mat in mats {
        if let Some(ti) = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64() {
            return Some(ti as usize);
        }
    }
    None
}

fn base_color_image_index(gltf: &Value) -> Option<usize> {
    if let Some(ti) = base_color_texture_index(gltf) {
        let textures = gltf["textures"].as_array();
        let images = gltf["images"].as_array();
        if let Some(tex) = textures.and_then(|ts| ts.get(ti)) {
            if let Some(si) = tex["source"].as_u64() {
                if images.map(|im| (si as usize) < im.len()).unwrap_or(false) {
                    return Some(si as usize);
                }
            }
        }
    }
    gltf["images"].as_array().filter(|a| !a.is_empty()).map(|_| 0)
}

/// Return true if a PNG has any pixel with alpha < 128 (`pixelpost.png_has_cutout`).
pub fn png_has_cutout(png_bytes: &[u8]) -> bool {
    let Ok(img) = image::load_from_memory(png_bytes) else {
        return false;
    };
    if !img.color().has_alpha() {
        return false;
    }
    let rgba = img.to_rgba8();
    rgba.pixels().any(|p| p[3] < 128)
}

/// Sync glTF material `alphaMode` / `alphaCutoff` / `doubleSided` (`pixelpost._json_sync_alpha_mode`),
/// preserving original `doubleSided: true` via `extras.ps_double_sided`.
pub fn sync_gltf_alpha_mode(gltf: &mut Value, has_cutout: bool) {
    let Some(mats) = gltf.get_mut("materials").and_then(|v| v.as_array_mut()) else {
        return;
    };
    for mat in mats {
        let Some(m) = mat.as_object_mut() else {
            continue;
        };
        if has_cutout {
            if m.get("doubleSided").and_then(|v| v.as_bool()).unwrap_or(false) {
                let extras = m
                    .entry("extras".to_string())
                    .or_insert_with(|| json!({}));
                if let Some(ex) = extras.as_object_mut() {
                    ex.insert("ps_double_sided".into(), json!(true));
                }
            }
            m.insert("alphaMode".into(), json!("MASK"));
            m.insert("alphaCutoff".into(), json!(0.5));
            m.insert("doubleSided".into(), json!(false));
        } else if m.get("alphaMode").and_then(|v| v.as_str()) == Some("MASK") {
            m.remove("alphaMode");
            m.remove("alphaCutoff");
            let mut restore_ds = false;
            let mut drop_extras = false;
            if let Some(ex) = m.get_mut("extras").and_then(|v| v.as_object_mut()) {
                if ex
                    .remove("ps_double_sided")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    restore_ds = true;
                }
                if ex.is_empty() {
                    drop_extras = true;
                }
            }
            if restore_ds {
                m.insert("doubleSided".into(), json!(true));
            } else {
                m.remove("doubleSided");
            }
            if drop_extras {
                m.remove("extras");
            }
        }
    }
}

fn set_base_color_png(gltf: &mut Value, bin: &mut Vec<u8>, png_bytes: &[u8]) {
    let img_idx = base_color_image_index(gltf);
    if let Some(mats) = gltf.get_mut("materials").and_then(|v| v.as_array_mut()) {
        for mat in mats {
            if let Some(pbr) = mat.get_mut("pbrMetallicRoughness").and_then(|v| v.as_object_mut()) {
                if pbr.contains_key("baseColorTexture") {
                    pbr.insert("baseColorFactor".into(), json!([1.0, 1.0, 1.0, 1.0]));
                }
            }
        }
    }

    if let Some(ii) = img_idx {
        if let Some(bv_idx) = gltf["images"][ii]["bufferView"].as_u64().map(|v| v as usize) {
            let old_off = gltf["bufferViews"][bv_idx]["byteOffset"].as_u64().unwrap_or(0) as usize;
            let old_len = gltf["bufferViews"][bv_idx]["byteLength"].as_u64().unwrap_or(0) as usize;
            let mut next_off = bin.len();
            if let Some(bvs) = gltf["bufferViews"].as_array() {
                for (i, v) in bvs.iter().enumerate() {
                    if i != bv_idx {
                        let o = v["byteOffset"].as_u64().unwrap_or(0) as usize;
                        if o > old_off && o < next_off {
                            next_off = o;
                        }
                    }
                }
            }
            if old_len > 0 && old_off <= next_off && old_len <= next_off - old_off {
                let padded_len = (png_bytes.len() + 3) & !3;
                let mut new_slice = png_bytes.to_vec();
                new_slice.resize(padded_len, 0);
                let delta = new_slice.len() as isize - (next_off - old_off) as isize;
                bin.splice(old_off..next_off, new_slice);
                if let Some(bvs) = gltf["bufferViews"].as_array_mut() {
                    bvs[bv_idx]["byteLength"] = json!(png_bytes.len());
                    for (i, v) in bvs.iter_mut().enumerate() {
                        if i != bv_idx {
                            let o = v["byteOffset"].as_u64().unwrap_or(0) as usize;
                            if o > old_off {
                                v["byteOffset"] = json!((o as isize + delta) as usize);
                            }
                        }
                    }
                }
                gltf["images"][ii]["mimeType"] = json!("image/png");
                return;
            }
        }
    }

    // Append as new BufferView (untextured GLB or external URI)
    pad4(bin);
    let off = bin.len();
    bin.extend_from_slice(png_bytes);
    pad4(bin);
    if gltf.get("bufferViews").and_then(|v| v.as_array()).is_none() {
        gltf["bufferViews"] = json!([]);
    }
    let bv_idx = gltf["bufferViews"].as_array().unwrap().len();
    gltf["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer": 0, "byteOffset": off, "byteLength": png_bytes.len()}));

    if let Some(ii) = img_idx {
        gltf["images"][ii]["bufferView"] = json!(bv_idx);
        if let Some(o) = gltf["images"][ii].as_object_mut() {
            o.remove("uri");
        }
        gltf["images"][ii]["mimeType"] = json!("image/png");
        return;
    }

    if gltf.get("images").and_then(|v| v.as_array()).is_none() {
        gltf["images"] = json!([]);
    }
    if gltf.get("textures").and_then(|v| v.as_array()).is_none() {
        gltf["textures"] = json!([]);
    }
    let new_img_idx = gltf["images"].as_array().unwrap().len();
    gltf["images"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView": bv_idx, "mimeType": "image/png"}));
    let has_sampler = gltf
        .get("samplers")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let new_tex_idx = gltf["textures"].as_array().unwrap().len();
    let mut tex_obj = json!({"source": new_img_idx});
    if has_sampler {
        tex_obj["sampler"] = json!(0);
    }
    gltf["textures"].as_array_mut().unwrap().push(tex_obj);

    if gltf.get("materials").and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(true) {
        gltf["materials"] = json!([{
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
                "baseColorTexture": {"index": new_tex_idx, "texCoord": 0},
            }
        }]);
    } else if let Some(mats) = gltf["materials"].as_array_mut() {
        for mat in mats {
            if mat.get("pbrMetallicRoughness").is_none() {
                mat["pbrMetallicRoughness"] = json!({});
            }
            mat["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 1.0]);
            if mat["pbrMetallicRoughness"].get("baseColorTexture").is_none() {
                mat["pbrMetallicRoughness"]["baseColorTexture"] =
                    json!({"index": new_tex_idx, "texCoord": 0});
            }
        }
    }
    if let Some(meshes) = gltf["meshes"].as_array_mut() {
        for mesh in meshes {
            if let Some(prims) = mesh["primitives"].as_array_mut() {
                for prim in prims {
                    if prim.get("material").is_none() {
                        prim["material"] = json!(0);
                    }
                }
            }
        }
    }
}

/// Read world-space positions, glTF UVs, faces, and optional `_WIGGLE` in scene DFS order
/// (`paintlayer.read_surface`).
pub fn read_surface(glb_bytes: &[u8]) -> Result<GlbSurface, String> {
    read_surface_vectors(glb_bytes, "_WIGGLE")
}

pub fn read_surface_vectors(glb_bytes: &[u8], attribute: &str) -> Result<GlbSurface, String> {
    let mut doc = parse_glb(glb_bytes)?;
    clear_mesh_transforms(&mut doc.gltf, &mut doc.bin);
    let prims = ordered_primitives(&doc.gltf);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut wig_parts: Vec<Option<Vec<[f32; 3]>>> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();

    for (mi, pi) in prims {
        let prim = &doc.gltf["meshes"][mi]["primitives"][pi];
        let pos_i = prim["attributes"]["POSITION"].as_u64().unwrap() as usize;
        let raw_p = read_accessor_f32_n(&doc.gltf, &doc.bin, pos_i, 3)?;
        let n = raw_p.len() / 3;
        let off = positions.len();
        for c in raw_p.chunks_exact(3) {
            positions.push([c[0], c[1], c[2]]);
        }
        counts.push(n);

        if let Some(uv_i) = prim["attributes"]["TEXCOORD_0"].as_u64().map(|v| v as usize) {
            let raw_u = read_accessor_f32_n(&doc.gltf, &doc.bin, uv_i, 2)?;
            for i in 0..n {
                if i * 2 + 1 < raw_u.len() {
                    uvs.push([raw_u[i * 2], raw_u[i * 2 + 1]]);
                } else {
                    uvs.push([f32::NAN, f32::NAN]);
                }
            }
        } else {
            for _ in 0..n {
                uvs.push([f32::NAN, f32::NAN]);
            }
        }

        if let Some(wig_i) = prim["attributes"][attribute].as_u64().map(|v| v as usize) {
            if let Ok(raw_w) = read_accessor_f32_n(&doc.gltf, &doc.bin, wig_i, 3) {
                let mut wv = Vec::with_capacity(n);
                for i in 0..n {
                    if i * 3 + 2 < raw_w.len() {
                        wv.push([raw_w[i * 3], raw_w[i * 3 + 1], raw_w[i * 3 + 2]]);
                    } else {
                        wv.push([0.0, 0.0, 0.0]);
                    }
                }
                wig_parts.push(Some(wv));
            } else {
                wig_parts.push(None);
            }
        } else {
            wig_parts.push(None);
        }

        if let Some(idx_i) = prim["indices"].as_u64().map(|v| v as usize) {
            let idx = read_accessor_u32(&doc.gltf, &doc.bin, idx_i)?;
            for tri in idx.chunks_exact(3) {
                faces.push([off + tri[0] as usize, off + tri[1] as usize, off + tri[2] as usize]);
            }
        } else {
            for t in 0..(n / 3) {
                faces.push([off + t * 3, off + t * 3 + 1, off + t * 3 + 2]);
            }
        }
    }

    let wiggle = if wig_parts.iter().any(|w| w.is_some()) && !positions.is_empty() {
        let mut out_w = Vec::with_capacity(positions.len());
        for (part, cnt) in wig_parts.into_iter().zip(counts.into_iter()) {
            if let Some(wv) = part {
                out_w.extend(wv);
            } else {
                out_w.resize(out_w.len() + cnt, [0.0, 0.0, 0.0]);
            }
        }
        Some(out_w)
    } else {
        None
    };

    Ok(GlbSurface {
        positions,
        uvs,
        faces,
        wiggle,
    })
}

/// Read the embedded baseColor image as PNG, leaving an existing PNG byte-for-byte intact.
pub fn read_base_texture_png(glb_bytes: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let doc = parse_glb(glb_bytes)?;
    let Some(ii) = base_color_image_index(&doc.gltf) else {
        return Ok(None);
    };
    let Some(bv_idx) = doc.gltf["images"][ii]["bufferView"].as_u64().map(|v| v as usize) else {
        return Ok(None);
    };
    let bv = &doc.gltf["bufferViews"][bv_idx];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
    if off > doc.bin.len() || len > doc.bin.len() - off {
        return Ok(None);
    }
    let bytes = &doc.bin[off..off + len];
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(Some(bytes.to_vec()));
    }
    let Ok(image) = image::load_from_memory(bytes) else {
        return Ok(None);
    };
    let mut png = Cursor::new(Vec::new());
    if image.write_to(&mut png, image::ImageFormat::Png).is_err() {
        return Ok(None);
    }
    Ok(Some(png.into_inner()))
}

fn position_counts(doc: &GlbDoc, prims: &[(usize, usize)]) -> Result<(Vec<usize>, usize), String> {
    let mut counts = Vec::with_capacity(prims.len());
    let mut total = 0usize;
    for &(mi, pi) in prims {
        let index = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"]
            .as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("invalid POSITION accessor")?;
        let count = crate::glb_io::accessor_layout(&doc.gltf, doc.bin.len(), index, Some(3))?.count;
        total = total.checked_add(count).ok_or("too many vertices")?;
        counts.push(count);
    }
    Ok((counts, total))
}

/// Total vertex count across all primitives in scene DFS order (`pixelpost.count_glb_vertices`).
pub fn count_glb_vertices(glb_bytes: &[u8]) -> Result<usize, String> {
    let doc = parse_glb(glb_bytes)?;
    let prims = ordered_primitives(&doc.gltf);
    let (_, total) = position_counts(&doc, &prims)?;
    Ok(total)
}

/// Patch world-space `POSITION` (+ 3D-welded smooth `NORMAL`), `_WIGGLE`, and/or `baseColorTexture`
/// in-place (`pixelpost.apply_glb_edits`).
pub fn apply_glb_edits(
    glb_bytes: &[u8],
    texture_png: Option<&[u8]>,
    new_positions: Option<&[[f32; 3]]>,
    new_wiggle: Option<&[[f32; 3]]>,
) -> Result<Vec<u8>, String> {
    let mut doc = parse_glb(glb_bytes)?;
    if doc.gltf["meshes"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
        return Err("GLB contains no meshes to edit.".into());
    }

    if let Some(pos_arr) = new_positions {
        clear_mesh_transforms(&mut doc.gltf, &mut doc.bin);
        let prims = ordered_primitives(&doc.gltf);
        let (counts, total_v) = position_counts(&doc, &prims)?;
        if pos_arr.len() != total_v {
            return Err(format!(
                "Vertex count mismatch: expected {}, got {}",
                total_v,
                pos_arr.len()
            ));
        }

        // Accumulate face normals per vertex across all primitives, then weld by quantized 3D position
        let mut all_vn = vec![[0.0f64; 3]; total_v];
        let mut offset = 0usize;
        for (&(mi, pi), &cnt) in prims.iter().zip(counts.iter()) {
            let pv = &pos_arr[offset..offset + cnt];
            let prim = &doc.gltf["meshes"][mi]["primitives"][pi];
            let indices: Vec<u32> = if let Some(idx_i) = prim["indices"].as_u64().map(|v| v as usize) {
                read_accessor_u32(&doc.gltf, &doc.bin, idx_i)?
            } else {
                (0..cnt as u32).collect()
            };
            for tri in indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if a >= cnt || b >= cnt || c >= cnt {
                    continue;
                }
                let e1 = [
                    pv[b][0] as f64 - pv[a][0] as f64,
                    pv[b][1] as f64 - pv[a][1] as f64,
                    pv[b][2] as f64 - pv[a][2] as f64,
                ];
                let e2 = [
                    pv[c][0] as f64 - pv[a][0] as f64,
                    pv[c][1] as f64 - pv[a][1] as f64,
                    pv[c][2] as f64 - pv[a][2] as f64,
                ];
                let fn_v = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                for k in 0..3 {
                    all_vn[offset + a][k] += fn_v[k];
                    all_vn[offset + b][k] += fn_v[k];
                    all_vn[offset + c][k] += fn_v[k];
                }
            }
            offset += cnt;
        }

        let mut weld_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(total_v);
        let mut inv = Vec::with_capacity(total_v);
        let mut welded_vn: Vec<[f64; 3]> = Vec::new();
        for (i, p) in pos_arr.iter().enumerate() {
            let key = (
                (p[0] as f64 * 1e5).round() as i64,
                (p[1] as f64 * 1e5).round() as i64,
                (p[2] as f64 * 1e5).round() as i64,
            );
            let wid = *weld_map.entry(key).or_insert_with(|| {
                let id = welded_vn.len();
                welded_vn.push([0.0, 0.0, 0.0]);
                id
            });
            for k in 0..3 {
                welded_vn[wid][k] += all_vn[i][k];
            }
            inv.push(wid);
        }
        let smooth_f32: Vec<[f32; 3]> = inv
            .into_iter()
            .map(|wid| {
                let n = welded_vn[wid];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if l > 1e-12 {
                    [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
                } else {
                    [0.0, 1.0, 0.0]
                }
            })
            .collect();

        offset = 0;
        for (&(mi, pi), &cnt) in prims.iter().zip(counts.iter()) {
            let old_pos = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"]
                .as_u64()
                .map(|v| v as usize);
            let old_nrm = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["NORMAL"]
                .as_u64()
                .map(|v| v as usize);
            let new_pos = write_vec3_accessor(
                &mut doc.gltf,
                &mut doc.bin,
                old_pos,
                &pos_arr[offset..offset + cnt],
                true,
            );
            let new_nrm = write_vec3_accessor(
                &mut doc.gltf,
                &mut doc.bin,
                old_nrm,
                &smooth_f32[offset..offset + cnt],
                false,
            );
            doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"] = json!(new_pos);
            doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["NORMAL"] = json!(new_nrm);
            offset += cnt;
        }
    }

    if let Some(wig_in) = new_wiggle {
        patch_vertex_vectors(&mut doc, "_WIGGLE", wig_in, true)?;
    }

    if let Some(png) = texture_png {
        set_base_color_png(&mut doc.gltf, &mut doc.bin, png);
        sync_gltf_alpha_mode(&mut doc.gltf, png_has_cutout(png));
    }

    encode_glb(doc)
}

fn patch_vertex_vectors(doc: &mut GlbDoc, attribute: &str, values: &[[f32; 3]], unit_interval: bool) -> Result<(), String> {
    let prims = ordered_primitives(&doc.gltf);
    let (counts, total_v) = position_counts(doc, &prims)?;
    if values.len() != total_v {
        let name = if attribute == "_WIGGLE" { "Wiggle" } else { attribute };
        return Err(format!("{name} vertex count mismatch: expected {total_v}, got {}", values.len()));
    }
    let clamped;
    let values = if unit_interval {
        clamped = values.iter().map(|v| v.map(|c| c.clamp(0.0, 1.0))).collect::<Vec<_>>();
        clamped.as_slice()
    } else {
        values
    };
    let mut offset = 0;
    for ((mi, pi), cnt) in prims.into_iter().zip(counts) {
        let old = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"][attribute].as_u64().map(|v| v as usize);
        let new = write_vec3_accessor(&mut doc.gltf, &mut doc.bin, old, &values[offset..offset + cnt], false);
        doc.gltf["meshes"][mi]["primitives"][pi]["attributes"][attribute] = json!(new);
        offset += cnt;
    }
    Ok(())
}

pub fn write_surface_vectors(
    bytes: &[u8], attribute: &str, values: &[[f32; 3]], unit_interval: bool,
) -> Result<Vec<u8>, String> {
    if !attribute.starts_with('_') {
        return Err("Custom vertex attributes must start with an underscore.".into());
    }
    let mut doc = parse_glb(bytes)?;
    if doc.gltf["meshes"].as_array().is_none_or(Vec::is_empty) {
        return Err("GLB contains no meshes to edit.".into());
    }
    patch_vertex_vectors(&mut doc, attribute, values, unit_interval)?;
    encode_glb(doc)
}

/// `apply_glb_edits` under a format-neutral name (the studio kernel names no file format).
pub use self::apply_glb_edits as apply_model_edits;
pub use self::remove_glb_triangles as remove_model_triangles;

fn pos_key(p: [f32; 3], tol: f64) -> (i64, i64, i64) {
    (
        (p[0] as f64 / tol).round() as i64,
        (p[1] as f64 / tol).round() as i64,
        (p[2] as f64 / tol).round() as i64,
    )
}

/// Drop every triangle whose three corners are removed (`pixelpost.remove_glb_triangles`).
/// Vertices remain intact so per-vertex attributes stay aligned.
pub fn remove_glb_triangles(
    glb_bytes: &[u8],
    vertex_mask: Option<&[bool]>,
    positions: Option<&[[f32; 3]]>,
    tol: f64,
) -> Result<(Vec<u8>, usize), String> {
    let mut doc = parse_glb(glb_bytes)?;
    if doc.gltf["meshes"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
        return Err("GLB contains no meshes to edit.".into());
    }
    let prims = ordered_primitives(&doc.gltf);
    let (counts, total_v) = position_counts(&doc, &prims)?;

    let mask: Vec<bool> = if let Some(vm) = vertex_mask {
        if vm.len() != total_v {
            return Err(format!(
                "Vertex count mismatch: expected {}, got {}",
                total_v,
                vm.len()
            ));
        }
        vm.to_vec()
    } else if let Some(pts) = positions {
        if pts.is_empty() {
            return Ok((glb_bytes.to_vec(), 0));
        }
        let gone: HashSet<(i64, i64, i64)> = pts.iter().map(|&p| pos_key(p, tol)).collect();
        let mut out = Vec::with_capacity(total_v);
        for &(mi, pi) in &prims {
            let acc = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"]
                .as_u64()
                .unwrap() as usize;
            let raw_p = read_accessor_f32_n(&doc.gltf, &doc.bin, acc, 3)?;
            for c in raw_p.chunks_exact(3) {
                out.push(gone.contains(&pos_key([c[0], c[1], c[2]], tol)));
            }
        }
        out
    } else {
        return Ok((glb_bytes.to_vec(), 0));
    };

    let mut dropped = 0usize;
    let mut offset = 0usize;
    for (&(mi, pi), &cnt) in prims.iter().zip(counts.iter()) {
        let m = &mask[offset..offset + cnt];
        offset += cnt;
        if !m.iter().any(|&b| b) {
            continue;
        }
        let idx: Vec<u32> = if let Some(idx_i) = doc.gltf["meshes"][mi]["primitives"][pi]["indices"]
            .as_u64()
            .map(|v| v as usize)
        {
            read_accessor_u32(&doc.gltf, &doc.bin, idx_i)?
        } else {
            (0..cnt as u32).collect()
        };
        let mut kept: Vec<u32> = Vec::with_capacity(idx.len());
        let mut prim_dropped = 0usize;
        for tri in idx.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a < cnt && b < cnt && c < cnt && m[a] && m[b] && m[c] {
                prim_dropped += 1;
            } else {
                kept.push(tri[0]);
                kept.push(tri[1]);
                kept.push(tri[2]);
            }
        }
        if prim_dropped == 0 {
            continue;
        }
        dropped += prim_dropped;
        if kept.is_empty() {
            // glTF wants at least one index: one degenerate triangle
            kept.extend_from_slice(&[0, 0, 0]);
        }
        let (raw, comp) = if cnt <= 65535 {
            let mut b = Vec::with_capacity(kept.len() * 2);
            for &i in &kept {
                b.extend_from_slice(&(i as u16).to_le_bytes());
            }
            (b, 5123u64)
        } else {
            let mut b = Vec::with_capacity(kept.len() * 4);
            for &i in &kept {
                b.extend_from_slice(&i.to_le_bytes());
            }
            (b, 5125u64)
        };
        let new_idx = append_accessor(
            &mut doc.gltf,
            &mut doc.bin,
            &raw,
            kept.len(),
            comp,
            "SCALAR",
            Some(34963),
            None,
        );
        doc.gltf["meshes"][mi]["primitives"][pi]["indices"] = json!(new_idx);
    }
    if dropped == 0 {
        return Ok((glb_bytes.to_vec(), 0));
    }
    Ok((encode_glb(doc)?, dropped))
}

/// Apply a row-major 4×4 similarity transform to a GLB while preserving UVs, textures,
/// samplers, `_WIGGLE`, and materials (`align3d.transform_glb_bytes`).
/// Unskinned meshes bake the transform into POSITION/NORMAL/TANGENT; skinned GLBs wrap a `PropRoot` node.
pub fn transform_glb_bytes(glb_bytes: &[u8], mat: &[f64; 16]) -> Result<Vec<u8>, String> {
    let mut doc = parse_glb(glb_bytes)?;
    if doc.gltf["meshes"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
        return Err("GLB contains no meshes.".into());
    }
    let has_skins = doc
        .gltf
        .get("skins")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    if has_skins {
        let s_idx = doc.gltf["scene"].as_u64().unwrap_or(0) as usize;
        let scene = doc.gltf["scenes"].get(s_idx).filter(|s| s.is_object()).ok_or("invalid GLB scene index")?;
        let old_roots = scene["nodes"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        // Column-major matrix for glTF node
        let mut col_maj = Vec::with_capacity(16);
        for col in 0..4 {
            for row in 0..4 {
                col_maj.push(mat[row * 4 + col]);
            }
        }
        if doc.gltf.get("nodes").and_then(|v| v.as_array()).is_none() {
            doc.gltf["nodes"] = json!([]);
        }
        let root_idx = doc.gltf["nodes"].as_array().unwrap().len();
        doc.gltf["nodes"].as_array_mut().unwrap().push(json!({
            "name": "PropRoot",
            "children": old_roots,
            "matrix": col_maj,
        }));
        doc.gltf["scenes"][s_idx]["nodes"] = json!([root_idx]);
        return encode_glb(doc);
    }

    clear_mesh_transforms(&mut doc.gltf, &mut doc.bin);
    let nrm_m = mat3_inv_transpose(mat);
    let n_meshes = doc.gltf["meshes"].as_array().map(|a| a.len()).unwrap_or(0);
    let mut done_pos: HashSet<usize> = HashSet::new();
    let mut done_nrm: HashSet<usize> = HashSet::new();
    let mut done_tan: HashSet<usize> = HashSet::new();

    for mi in 0..n_meshes {
        let n_prims = doc.gltf["meshes"][mi]["primitives"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);
        for pi in 0..n_prims {
            if let Some(pos_i) = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"]
                .as_u64()
                .map(|v| v as usize)
            {
                if done_pos.insert(pos_i) {
                    let raw = read_accessor_f32_n(&doc.gltf, &doc.bin, pos_i, 3)?;
                    let out: Vec<[f32; 3]> = raw
                        .chunks_exact(3)
                        .map(|c| {
                            let (x, y, z) = (c[0] as f64, c[1] as f64, c[2] as f64);
                            [
                                (mat[0] * x + mat[1] * y + mat[2] * z + mat[3]) as f32,
                                (mat[4] * x + mat[5] * y + mat[6] * z + mat[7]) as f32,
                                (mat[8] * x + mat[9] * y + mat[10] * z + mat[11]) as f32,
                            ]
                        })
                        .collect();
                    let new_i = write_vec3_accessor(&mut doc.gltf, &mut doc.bin, Some(pos_i), &out, true);
                    doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["POSITION"] = json!(new_i);
                    done_pos.insert(new_i);
                }
            }
            if let Some(nrm_i) = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["NORMAL"]
                .as_u64()
                .map(|v| v as usize)
            {
                if done_nrm.insert(nrm_i) {
                    if let Ok(raw) = read_accessor_f32_n(&doc.gltf, &doc.bin, nrm_i, 3) {
                        let out: Vec<[f32; 3]> = raw
                            .chunks_exact(3)
                            .map(|c| {
                                let (x, y, z) = (c[0] as f64, c[1] as f64, c[2] as f64);
                                let nx = nrm_m[0] * x + nrm_m[1] * y + nrm_m[2] * z;
                                let ny = nrm_m[3] * x + nrm_m[4] * y + nrm_m[5] * z;
                                let nz = nrm_m[6] * x + nrm_m[7] * y + nrm_m[8] * z;
                                let l = (nx * nx + ny * ny + nz * nz).sqrt();
                                if l > 1e-12 {
                                    [(nx / l) as f32, (ny / l) as f32, (nz / l) as f32]
                                } else {
                                    [0.0, 1.0, 0.0]
                                }
                            })
                            .collect();
                        let new_i = write_vec3_accessor(&mut doc.gltf, &mut doc.bin, Some(nrm_i), &out, false);
                        doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["NORMAL"] = json!(new_i);
                        done_nrm.insert(new_i);
                    }
                }
            }
            if let Some(tan_i) = doc.gltf["meshes"][mi]["primitives"][pi]["attributes"]["TANGENT"]
                .as_u64()
                .map(|v| v as usize)
            {
                if done_tan.insert(tan_i) {
                    let can_edit = crate::glb_io::accessor_layout(&doc.gltf, doc.bin.len(), tan_i, Some(4)).ok()
                        .filter(|layout| layout.component_type == 5126 && layout.stride == 16)
                        .map(|layout| (layout.start, layout.count));
                    if let Some((start, count)) = can_edit {
                        for k in 0..count {
                            let o = start + k * 16;
                            let x = read_f32_le(&doc.bin, o) as f64;
                            let y = read_f32_le(&doc.bin, o + 4) as f64;
                            let z = read_f32_le(&doc.bin, o + 8) as f64;
                            let tx = mat[0] * x + mat[1] * y + mat[2] * z;
                            let ty = mat[4] * x + mat[5] * y + mat[6] * z;
                            let tz = mat[8] * x + mat[9] * y + mat[10] * z;
                            let l = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
                            doc.bin[o..o + 4].copy_from_slice(&((tx / l) as f32).to_le_bytes());
                            doc.bin[o + 4..o + 8].copy_from_slice(&((ty / l) as f32).to_le_bytes());
                            doc.bin[o + 8..o + 12].copy_from_slice(&((tz / l) as f32).to_le_bytes());
                        }
                    }
                }
            }
        }
    }

    encode_glb(doc)
}

fn type_components(t: &str) -> usize {
    match t {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" | "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => 0,
    }
}

/// A copy of accessor `acc_idx` holding only the elements `used` (in that order). `map_uv` rewrites a
/// 2-component accessor into float UVs. Vertex attributes keep 4-byte aligned elements; `min`/`max`
/// are recomputed when the source has them.
fn copy_accessor_subset(
    gltf: &mut Value,
    bin: &mut Vec<u8>,
    acc_idx: usize,
    used: &[u32],
    map_uv: Option<&dyn Fn([f32; 2]) -> [f32; 2]>,
) -> Result<usize, String> {
    let acc = gltf["accessors"]
        .get(acc_idx)
        .cloned()
        .ok_or_else(|| format!("missing accessor {}", acc_idx))?;
    if acc.get("sparse").is_some() {
        return Err("GLB uses sparse accessors, which splitting does not support".into());
    }
    let comp = acc["componentType"].as_u64().ok_or("accessor missing componentType")?;
    let k = type_components(acc["type"].as_str().unwrap_or(""));
    let count = acc["count"].as_u64().ok_or("accessor missing count")? as usize;
    if k == 0 {
        return Err(format!("accessor {} has an unknown type", acc_idx));
    }
    if let Some(&bad) = used.iter().find(|&&v| v as usize >= count) {
        return Err(format!("vertex {} is past accessor {} ({} elements)", bad, acc_idx, count));
    }
    let mut new_acc = acc.clone();
    if let Some(o) = new_acc.as_object_mut() {
        o.remove("byteOffset");
        o.remove("min");
        o.remove("max");
    }
    new_acc["count"] = json!(used.len());

    if let Some(f) = map_uv {
        if k != 2 {
            return Err("TEXCOORD_0 must have two components".into());
        }
        let src = read_accessor_f32_n(gltf, bin, acc_idx, 2)?;
        let mut raw = Vec::with_capacity(used.len() * 8);
        for &v in used {
            let i = v as usize * 2;
            let uv = f([src.get(i).copied().unwrap_or(0.0), src.get(i + 1).copied().unwrap_or(0.0)]);
            raw.extend_from_slice(&uv[0].to_le_bytes());
            raw.extend_from_slice(&uv[1].to_le_bytes());
        }
        let ai = append_accessor(gltf, bin, &raw, used.len(), 5126, "VEC2", Some(34962), None);
        if let Some(name) = acc.get("name") {
            gltf["accessors"][ai]["name"] = name.clone();
        }
        return Ok(ai);
    }

    let Some(bv_idx) = acc["bufferView"].as_u64().map(|v| v as usize) else {
        // no bufferView: all zeros, nothing to copy
        if let Some(o) = new_acc.as_object_mut() {
            o.remove("bufferView");
        }
        let ai = gltf["accessors"].as_array().map(|a| a.len()).unwrap_or(0);
        gltf["accessors"].as_array_mut().ok_or("GLB has no accessors")?.push(new_acc);
        return Ok(ai);
    };
    // The validated layout bounds every element against its view and the BIN.
    let layout = crate::glb_io::accessor_layout(gltf, bin.len(), acc_idx, Some(k))?;
    let (cs, start, step) = (layout.component_size, layout.start, layout.stride);
    let elem = cs * k;
    let bv = gltf["bufferViews"]
        .get(bv_idx)
        .cloned()
        .ok_or_else(|| format!("missing bufferView {}", bv_idx))?;
    let out_stride = (elem + 3) & !3;
    let mut raw = Vec::with_capacity(used.len() * out_stride);
    let mut mn = vec![f64::INFINITY; k];
    let mut mx = vec![f64::NEG_INFINITY; k];
    for &v in used {
        let o = start + v as usize * step;
        if o + elem > bin.len() {
            return Err(format!("accessor {} runs past the binary chunk", acc_idx));
        }
        raw.extend_from_slice(&bin[o..o + elem]);
        raw.resize(raw.len() + (out_stride - elem), 0);
        for c in 0..k {
            let x = read_comp_f64(bin, o + c * cs, comp, false);
            mn[c] = mn[c].min(x);
            mx[c] = mx[c].max(x);
        }
    }
    pad4(bin);
    let off = bin.len();
    bin.extend_from_slice(&raw);
    pad4(bin);
    let mut new_bv = json!({"buffer": 0, "byteOffset": off, "byteLength": raw.len()});
    if let Some(t) = bv.get("target") {
        new_bv["target"] = t.clone();
    }
    if out_stride != elem {
        new_bv["byteStride"] = json!(out_stride);
    }
    let new_bv_idx = gltf["bufferViews"].as_array().map(|a| a.len()).unwrap_or(0);
    gltf["bufferViews"].as_array_mut().ok_or("GLB has no bufferViews")?.push(new_bv);
    new_acc["bufferView"] = json!(new_bv_idx);
    if acc.get("min").is_some() && acc.get("max").is_some() && !used.is_empty() {
        let as_num = |x: f64| if comp == 5126 { json!(x as f32) } else { json!(x as i64) };
        new_acc["min"] = Value::Array(mn.iter().map(|&x| as_num(x)).collect());
        new_acc["max"] = Value::Array(mx.iter().map(|&x| as_num(x)).collect());
    }
    let ai = gltf["accessors"].as_array().map(|a| a.len()).unwrap_or(0);
    gltf["accessors"].as_array_mut().ok_or("GLB has no accessors")?.push(new_acc);
    Ok(ai)
}

fn write_indices(gltf: &mut Value, bin: &mut Vec<u8>, idx: &[u32], n_verts: usize) -> usize {
    let (raw, comp) = if n_verts <= 65535 {
        (idx.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect::<Vec<u8>>(), 5123u64)
    } else {
        (idx.iter().flat_map(|&i| i.to_le_bytes()).collect::<Vec<u8>>(), 5125u64)
    };
    append_accessor(gltf, bin, &raw, idx.len(), comp, "SCALAR", Some(34963), None)
}

/// Move the triangles whose TEXCOORD_0 centroid lies in `rect` (`[u0, v0, u1, v1]`, inclusive) into a
/// new primitive of the same mesh (so the same node and skin), for every triangle primitive with
/// UVs. The new primitive has its own vertices with every attribute (skin, colours, `_WIGGLE`, ...)
/// and morph target copied, TEXCOORD_0 remapped to `(uv - rect.min) / rect.size`, and a new material
/// named `name`: a copy of the source material whose base colour samples `png` (a new image and
/// texture in the binary chunk, on the source texture's sampler) with factor 1. The source keeps its
/// vertices; only its indices lose the moved triangles. Errors when no triangle is in `rect`.
pub fn split_uv_rect(glb_bytes: &[u8], rect: [f32; 4], png: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let [u0, v0, u1, v1] = rect;
    if !rect.iter().all(|x| x.is_finite()) || u1 <= u0 || v1 <= v0 {
        return Err(format!("The UV rect {:?} is empty; it needs u0 < u1 and v0 < v1.", rect));
    }
    if png.is_empty() {
        return Err("The tile image is empty.".into());
    }
    let mut doc = parse_glb(glb_bytes)?;
    let (gltf, bin) = (&mut doc.gltf, &mut doc.bin);
    let map = move |uv: [f32; 2]| [(uv[0] - u0) / (u1 - u0), (uv[1] - v0) / (v1 - v0)];
    let n_meshes = gltf["meshes"].as_array().map(|a| a.len()).unwrap_or(0);
    let mut texture: Option<usize> = None;
    let mut materials: HashMap<Option<u64>, usize> = HashMap::new();
    let mut moved = 0usize;

    for mi in 0..n_meshes {
        let n_prims = gltf["meshes"][mi]["primitives"].as_array().map(|a| a.len()).unwrap_or(0);
        let mut new_prims: Vec<Value> = Vec::new();
        for pi in 0..n_prims {
            let prim = gltf["meshes"][mi]["primitives"][pi].clone();
            if prim["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let Some(uv_acc) = prim["attributes"]["TEXCOORD_0"].as_u64().map(|v| v as usize) else {
                continue;
            };
            let Some(pos_acc) = prim["attributes"]["POSITION"].as_u64().map(|v| v as usize) else {
                continue;
            };
            let nv = gltf["accessors"][pos_acc]["count"].as_u64().unwrap_or(0) as usize;
            let idx: Vec<u32> = match prim["indices"].as_u64() {
                Some(ii) => read_accessor_u32(gltf, bin, ii as usize)?,
                None => (0..nv as u32).collect(),
            };
            let uvs = read_accessor_f32_n(gltf, bin, uv_acc, 2)?;
            let (mut kept, mut taken) = (Vec::with_capacity(idx.len()), Vec::new());
            for t in idx.chunks_exact(3) {
                let ok = t.iter().all(|&i| (i as usize) < nv && (i as usize) * 2 + 1 < uvs.len());
                let inside = ok && {
                    let cu = t.iter().map(|&i| uvs[i as usize * 2]).sum::<f32>() / 3.0;
                    let cv = t.iter().map(|&i| uvs[i as usize * 2 + 1]).sum::<f32>() / 3.0;
                    cu >= u0 && cu <= u1 && cv >= v0 && cv <= v1
                };
                (if inside { &mut taken } else { &mut kept }).extend_from_slice(t);
            }
            if taken.is_empty() {
                continue;
            }
            moved += taken.len() / 3;

            // the moved triangles' vertices, in first-use order
            let mut new_of = vec![u32::MAX; nv];
            let mut used: Vec<u32> = Vec::new();
            let new_idx: Vec<u32> = taken
                .iter()
                .map(|&i| {
                    if new_of[i as usize] == u32::MAX {
                        new_of[i as usize] = used.len() as u32;
                        used.push(i);
                    }
                    new_of[i as usize]
                })
                .collect();

            let mut attrs = serde_json::Map::new();
            if let Some(src) = prim["attributes"].as_object() {
                for (key, a) in src {
                    let ai = a.as_u64().ok_or_else(|| format!("attribute {} has no accessor", key))? as usize;
                    let f: Option<&dyn Fn([f32; 2]) -> [f32; 2]> = if key == "TEXCOORD_0" { Some(&map) } else { None };
                    attrs.insert(key.clone(), json!(copy_accessor_subset(gltf, bin, ai, &used, f)?));
                }
            }
            let mut targets: Vec<Value> = Vec::new();
            for t in prim["targets"].as_array().cloned().unwrap_or_default() {
                let mut tm = serde_json::Map::new();
                if let Some(o) = t.as_object() {
                    for (key, a) in o {
                        let ai = a.as_u64().ok_or_else(|| format!("morph target {} has no accessor", key))? as usize;
                        tm.insert(key.clone(), json!(copy_accessor_subset(gltf, bin, ai, &used, None)?));
                    }
                }
                targets.push(Value::Object(tm));
            }

            if kept.is_empty() {
                kept.extend_from_slice(&[0, 0, 0]); // glTF wants at least one index
            }
            let kept_acc = write_indices(gltf, bin, &kept, nv);
            gltf["meshes"][mi]["primitives"][pi]["indices"] = json!(kept_acc);
            let new_idx_acc = write_indices(gltf, bin, &new_idx, used.len());

            // one image + texture for the tile, one material per source material
            let src_mat = prim["material"].as_u64();
            let tex = match texture {
                Some(t) => t,
                None => {
                    let src_tex = src_mat
                        .and_then(|m| gltf["materials"][m as usize]["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64())
                        .map(|t| t as usize)
                        .or_else(|| base_color_texture_index(gltf));
                    let sampler = match src_tex.and_then(|t| gltf["textures"][t]["sampler"].as_u64()) {
                        Some(s) => s as usize,
                        None => {
                            if gltf.get("samplers").and_then(|v| v.as_array()).is_none() {
                                gltf["samplers"] = json!([]);
                            }
                            let s = gltf["samplers"].as_array().unwrap().len();
                            gltf["samplers"].as_array_mut().unwrap().push(
                                json!({"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}),
                            );
                            s
                        }
                    };
                    pad4(bin);
                    let off = bin.len();
                    bin.extend_from_slice(png);
                    pad4(bin);
                    let bv = gltf["bufferViews"].as_array().map(|a| a.len()).unwrap_or(0);
                    gltf["bufferViews"]
                        .as_array_mut()
                        .ok_or("GLB has no bufferViews")?
                        .push(json!({"buffer": 0, "byteOffset": off, "byteLength": png.len()}));
                    for key in ["images", "textures"] {
                        if gltf.get(key).and_then(|v| v.as_array()).is_none() {
                            gltf[key] = json!([]);
                        }
                    }
                    let img = gltf["images"].as_array().unwrap().len();
                    gltf["images"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({"bufferView": bv, "mimeType": "image/png", "name": name}));
                    let t = gltf["textures"].as_array().unwrap().len();
                    gltf["textures"].as_array_mut().unwrap().push(json!({"source": img, "sampler": sampler, "name": name}));
                    texture = Some(t);
                    t
                }
            };
            let mat = match materials.get(&src_mat) {
                Some(&m) => m,
                None => {
                    let mut m = src_mat
                        .and_then(|m| gltf["materials"].get(m as usize).cloned())
                        .filter(|m| m.is_object())
                        .unwrap_or_else(|| json!({}));
                    m["name"] = json!(name);
                    if !m["pbrMetallicRoughness"].is_object() {
                        m["pbrMetallicRoughness"] = json!({});
                    }
                    m["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index": tex, "texCoord": 0});
                    m["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 1.0]);
                    if gltf.get("materials").and_then(|v| v.as_array()).is_none() {
                        gltf["materials"] = json!([]);
                    }
                    let mi_new = gltf["materials"].as_array().unwrap().len();
                    gltf["materials"].as_array_mut().unwrap().push(m);
                    materials.insert(src_mat, mi_new);
                    mi_new
                }
            };

            let mut np = prim.clone();
            np["attributes"] = Value::Object(attrs);
            np["indices"] = json!(new_idx_acc);
            np["material"] = json!(mat);
            if !targets.is_empty() {
                np["targets"] = Value::Array(targets);
            }
            new_prims.push(np);
        }
        if let Some(prims) = gltf["meshes"][mi]["primitives"].as_array_mut() {
            prims.extend(new_prims);
        }
    }
    if moved == 0 {
        return Err(format!("No triangle has its UVs inside the rect {:?}.", rect));
    }
    encode_glb(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{write_glb_bytes, MeshData};

    #[test]
    fn test_apply_edits_and_remove_triangles() {
        let mesh = MeshData {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            indices: vec![0, 1, 2, 1, 3, 2],
            texture_png: None,
            alpha_cutout: false,
        };
        let glb = write_glb_bytes(&mesh).unwrap();
        assert_eq!(count_glb_vertices(&glb).unwrap(), 4);

        let new_pos = vec![
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.5],
            [1.0, 1.0, 0.5],
        ];
        let wig = vec![[0.5, 0.25, 0.1]; 4];
        let edited = apply_glb_edits(&glb, None, Some(&new_pos), Some(&wig)).unwrap();
        let surf = read_surface(&edited).unwrap();
        assert_eq!(surf.positions[0][2], 0.5);
        assert!(surf.wiggle.is_some());
        assert_eq!(surf.wiggle.unwrap()[0][0], 0.5);

        let mask = [false, true, true, true];
        let (removed, n_drop) = remove_glb_triangles(&edited, Some(&mask), None, 1e-4).unwrap();
        assert_eq!(n_drop, 1);
        let surf2 = read_surface(&removed).unwrap();
        assert_eq!(surf2.faces.len(), 1);
    }

    #[test]
    fn test_glb_doc_shared_helpers() {
        let mesh = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            texture_png: None,
            alpha_cutout: false,
        };
        let glb = write_glb_bytes(&mesh).unwrap();
        let mut doc = GlbDoc::from_bytes(&glb).unwrap();
        assert_eq!(doc.scene_dfs_primitives(), vec![(0, 0)]);

        let a_f32 = doc.append_f32_accessor(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "VEC3", Some(34962), true);
        let a_j = doc.append_u16_vec4_accessor(&[[0, 1, 2, 3]], Some(34962));
        let a_i = doc.append_u32_accessor(&[0, 1, 2], Some(34963));
        assert_eq!(doc.read_accessor_f32(a_f32, 3).unwrap(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(doc.gltf["accessors"][a_j]["componentType"], 5123);
        assert_eq!(doc.read_accessor_u32(a_i).unwrap(), vec![0, 1, 2]);

        let dummy_png = [137u8, 80, 78, 71, 13, 10, 26, 10];
        doc.splice_image_png(&dummy_png);
        doc.sync_alpha_mode(true);
        doc.bake_node_transforms();
        let out = doc.to_bytes().unwrap();
        let doc2 = GlbDoc::from_bytes(&out).unwrap();
        assert_eq!(doc2.base_color_png().unwrap(), dummy_png);
        assert_eq!(doc2.gltf["materials"][0]["alphaMode"], "MASK");
    }

    #[test]
    fn test_glb_doc_preserves_skin_anim_wiggle_materials_and_sampler() {
        let mut doc = GlbDoc::new_empty("test");
        let pos = doc.append_f32_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3", Some(34962), true);
        let wig = doc.append_f32_accessor(&[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "VEC3", Some(34962), false);
        let j8 = doc.append_u8_vec4_accessor(&[[0, 0, 0, 0]; 3], Some(34962));
        let idx = doc.append_u32_accessor(&[0, 1, 2], Some(34963));
        let orig_png = [137u8, 80, 78, 71, 1, 2, 3, 4];
        let img_bv = doc.append_buffer_view(&orig_png, None);

        doc.gltf["images"] = json!([{"bufferView": img_bv, "mimeType": "image/png"}]);
        doc.gltf["textures"] = json!([{"source": 0}]);
        doc.gltf["materials"] = json!([
            {
                "name": "TexturedMat",
                "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "baseColorFactor": [0.5, 0.5, 0.5, 1.0]
                }
            },
            {
                "name": "ExtraSolidMat",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.1, 0.2, 1.0]
                }
            }
        ]);
        doc.gltf["meshes"] = json!([{
            "primitives": [
                {"attributes": {"POSITION": pos, "_WIGGLE": wig, "JOINTS_0": j8}, "indices": idx, "material": 0},
                {"attributes": {"POSITION": pos}, "indices": idx, "material": 1}
            ]
        }]);
        doc.gltf["nodes"] = json!([{"name": "Root"}, {"name": "Mesh", "mesh": 0, "skin": 0}]);
        doc.gltf["scenes"] = json!([{"nodes": [0, 1]}]);
        doc.gltf["skins"] = json!([{"name": "Rig", "joints": [0]}]);
        doc.gltf["animations"] = json!([{"name": "Idle", "samplers": [], "channels": []}]);

        let new_png = [137u8, 80, 78, 71, 9, 8, 7, 6, 5, 4, 3, 2, 1];
        doc.splice_image_png(&new_png);
        doc.set_sampler_nearest(true);
        doc.sync_alpha_mode(true);
        assert!(doc.is_sampler_nearest());
        assert_eq!(doc.gltf["materials"][0]["alphaMode"], "MASK");
        assert_eq!(doc.gltf["materials"][0]["doubleSided"], false);
        assert_eq!(doc.gltf["materials"][0]["extras"]["ps_double_sided"], true);
        // Untextured extra material keeps its original baseColorFactor
        assert_eq!(doc.gltf["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"], json!([0.9, 0.1, 0.2, 1.0]));

        doc.sync_alpha_mode(false);
        assert!(doc.gltf["materials"][0].get("alphaMode").is_none());
        assert_eq!(doc.gltf["materials"][0]["doubleSided"], true);

        let bytes = doc.into_bytes().unwrap();
        let json_only = GlbDoc::json_from_bytes(&bytes).unwrap();
        assert_eq!(json_only["skins"][0]["name"], "Rig");
        assert_eq!(json_only["animations"][0]["name"], "Idle");

        let roundtrip = GlbDoc::from_bytes(&bytes).unwrap();
        assert_eq!(roundtrip.base_color_png().unwrap(), new_png);
        assert!(roundtrip.is_sampler_nearest());
        assert_eq!(roundtrip.scene_dfs_primitives(), vec![(0, 0), (0, 1)]);
        assert!(roundtrip.gltf["meshes"][0]["primitives"][0]["attributes"]["_WIGGLE"].is_u64());
        assert_eq!(roundtrip.gltf["accessors"][j8]["componentType"], 5121);
    }

    fn tiny_png(rgb: [u8; 3]) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(2, 2, image::Rgb(rgb));
        let mut out = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn test_split_uv_rect_moves_triangles_with_skin() {
        // a 3x3 quad grid: vertex (i, j) at (i, j, 0) with UV (i/3, j/3)
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        for j in 0..4 {
            for i in 0..4 {
                positions.push([i as f32, j as f32, 0.0]);
                uvs.push([i as f32 / 3.0, j as f32 / 3.0]);
            }
        }
        let mut indices = Vec::new();
        for j in 0..3u32 {
            for i in 0..3u32 {
                let a = j * 4 + i;
                indices.extend_from_slice(&[a, a + 1, a + 5, a, a + 5, a + 4]);
            }
        }
        let mesh = MeshData {
            positions: positions.clone(),
            normals: vec![[0.0, 0.0, 1.0]; 16],
            uvs,
            indices: indices.clone(),
            texture_png: Some(tiny_png([10, 20, 30])),
            alpha_cutout: false,
        };
        let mut doc = GlbDoc::from_bytes(&write_glb_bytes(&mesh).unwrap()).unwrap();
        let joints: Vec<[u16; 4]> = (0..16).map(|v| [v as u16, 1, 0, 0]).collect();
        let weights: Vec<f32> = (0..16).flat_map(|v| [0.75, 0.25, 0.0, v as f32 / 100.0]).collect();
        let wig: Vec<f32> = (0..16).flat_map(|v| [v as f32, 0.5, 0.25]).collect();
        let ja = doc.append_u16_vec4_accessor(&joints, Some(34962));
        let wa = doc.append_f32_accessor(&weights, "VEC4", Some(34962), false);
        let ga = doc.append_f32_accessor(&wig, "VEC3", Some(34962), false);
        doc.gltf["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = json!(ja);
        doc.gltf["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"] = json!(wa);
        doc.gltf["meshes"][0]["primitives"][0]["attributes"]["_WIGGLE"] = json!(ga);
        let glb = doc.into_bytes().unwrap();
        let before = GlbDoc::from_bytes(&glb).unwrap();
        let count = |d: &GlbDoc, k: &str| d.gltf[k].as_array().map(|a| a.len()).unwrap_or(0);

        // the middle cell: UVs [1/3, 2/3] in both directions
        let rect = [1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let tile = tiny_png([200, 100, 50]);
        let out = split_uv_rect(&glb, rect, &tile, "tile").unwrap();
        let d = GlbDoc::from_bytes(&out).unwrap();
        let prims = d.gltf["meshes"][0]["primitives"].as_array().unwrap().clone();
        assert_eq!(prims.len(), 2);
        assert_eq!(count(&d, "materials"), count(&before, "materials") + 1);
        assert_eq!(count(&d, "textures"), count(&before, "textures") + 1);
        assert_eq!(count(&d, "images"), count(&before, "images") + 1);

        // every triangle exactly once across both primitives (by its corner positions)
        let tri_keys = |p: &Value| -> Vec<[i64; 9]> {
            let pos = d.read_accessor_f32(p["attributes"]["POSITION"].as_u64().unwrap() as usize, 3).unwrap();
            let idx = d.read_accessor_u32(p["indices"].as_u64().unwrap() as usize).unwrap();
            idx.chunks_exact(3)
                .filter(|t| !(t[0] == t[1] && t[1] == t[2]))
                .map(|t| {
                    let mut k = [0i64; 9];
                    for c in 0..3 {
                        for a in 0..3 {
                            k[c * 3 + a] = (pos[t[c] as usize * 3 + a] * 1000.0).round() as i64;
                        }
                    }
                    k
                })
                .collect()
        };
        let mut got: Vec<[i64; 9]> = tri_keys(&prims[0]).into_iter().chain(tri_keys(&prims[1])).collect();
        let mut want: Vec<[i64; 9]> = indices
            .chunks_exact(3)
            .map(|t| {
                let mut k = [0i64; 9];
                for c in 0..3 {
                    for a in 0..3 {
                        k[c * 3 + a] = (positions[t[c] as usize][a] * 1000.0).round() as i64;
                    }
                }
                k
            })
            .collect();
        got.sort();
        want.sort();
        assert_eq!(got, want);
        assert_eq!(tri_keys(&prims[1]).len(), 2);

        // the new primitive: own vertices, skin and custom attributes copied, UVs on the rect
        let np = &prims[1];
        let a = |k: &str| np["attributes"][k].as_u64().unwrap() as usize;
        let pos = d.read_accessor_f32(a("POSITION"), 3).unwrap();
        let nv = pos.len() / 3;
        assert_eq!(nv, 4);
        assert!(d.gltf["accessors"][a("POSITION")]["min"].is_array());
        let uv = d.read_accessor_f32(a("TEXCOORD_0"), 2).unwrap();
        let jn = d.read_accessor_f32(a("JOINTS_0"), 4).unwrap();
        let wt = d.read_accessor_f32(a("WEIGHTS_0"), 4).unwrap();
        let wg = d.read_accessor_f32(a("_WIGGLE"), 3).unwrap();
        assert!(np["attributes"]["NORMAL"].is_u64());
        assert_eq!(d.gltf["accessors"][a("JOINTS_0")]["componentType"], 5123);
        for v in 0..nv {
            let (x, y) = (pos[v * 3], pos[v * 3 + 1]);
            let orig = (y as usize) * 4 + x as usize;
            assert!((uv[v * 2] - (x - 1.0)).abs() < 1e-5 && (uv[v * 2 + 1] - (y - 1.0)).abs() < 1e-5);
            assert_eq!(jn[v * 4] as usize, orig);
            assert_eq!(jn[v * 4 + 1], 1.0);
            assert!((wt[v * 4 + 3] - orig as f32 / 100.0).abs() < 1e-6);
            assert_eq!(wg[v * 3], orig as f32);
        }
        // the new material samples the tile through the source sampler
        let mat = &d.gltf["materials"][np["material"].as_u64().unwrap() as usize];
        assert_eq!(mat["name"], "tile");
        assert_eq!(mat["pbrMetallicRoughness"]["baseColorFactor"], json!([1.0, 1.0, 1.0, 1.0]));
        let ti = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().unwrap() as usize;
        let old_ti = before.gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().unwrap() as usize;
        assert_ne!(ti, old_ti);
        assert_eq!(d.gltf["textures"][ti]["sampler"], before.gltf["textures"][old_ti]["sampler"]);
        let img = &d.gltf["images"][d.gltf["textures"][ti]["source"].as_u64().unwrap() as usize];
        assert_eq!(img["mimeType"], "image/png");
        let bv = &d.gltf["bufferViews"][img["bufferView"].as_u64().unwrap() as usize];
        let off = bv["byteOffset"].as_u64().unwrap() as usize;
        assert_eq!(&d.bin[off..off + bv["byteLength"].as_u64().unwrap() as usize], &tile[..]);
        // the old material and texture are unchanged
        assert_eq!(d.base_color_png().unwrap(), before.base_color_png().unwrap());

        assert!(split_uv_rect(&glb, [2.0, 2.0, 3.0, 3.0], &tile, "tile").is_err());
        assert!(split_uv_rect(&glb, [0.5, 0.5, 0.5, 0.6], &tile, "tile").is_err());
    }
}
