//! Inverted-hull 3D outline builder for binary glTF 2.0 (`.glb`) meshes.
//!
//! Spatially welds close vertices across UV seams, computes angle-weighted smooth normals,
//! extrudes `POSITION` along those normals, flips triangle index winding, and appends a
//! standard glTF 2.0 `KHR_materials_unlit` primitive (`doubleSided: false`) that reuses the
//! original primitive's `TEXCOORD_0`, `TEXCOORD_1`, `JOINTS_0`, `WEIGHTS_0`, `JOINTS_1`,
//! `WEIGHTS_1`, and `_WIGGLE` accessors by index.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::error::KernelError;
use crate::glb_patch::GlbDoc;

/// sRGB (0.26, 0.24, 0.32) converted to linear for glTF `baseColorFactor` — deep colored ink tint.
pub const DARKER_FACTOR_LINEAR: [f64; 4] = [0.055, 0.046, 0.082, 1.0];
pub const DEFAULT_FALLBACK_LINEAR: [f64; 4] = [0.040, 0.035, 0.055, 1.0];
pub const DEFAULT_WIDTH: f32 = 0.008;
pub const DEFAULT_COLOR: &str = "#141013";

#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn round5(v: f64) -> f64 {
    (v * 100_000.0).round() / 100_000.0
}

fn hex_to_linear(hex_str: &str) -> [f64; 4] {
    let s = hex_str.trim().trim_start_matches('#');
    if s.len() != 6 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (Ok(r), Ok(g), Ok(b)) = (
        u8::from_str_radix(&s[0..2], 16),
        u8::from_str_radix(&s[2..4], 16),
        u8::from_str_radix(&s[4..6], 16),
    ) else {
        return [0.0, 0.0, 0.0, 1.0];
    };
    [
        round5(srgb_to_linear(r as f64 / 255.0)),
        round5(srgb_to_linear(g as f64 / 255.0)),
        round5(srgb_to_linear(b as f64 / 255.0)),
        1.0,
    ]
}

fn is_outline_prim(prim: &Value) -> bool {
    prim.get("extras")
        .and_then(|e| e.get("polysprite_outline"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn mesh_height(doc: &GlbDoc) -> f64 {
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    if let Some(meshes) = doc.gltf.get("meshes").and_then(|v| v.as_array()) {
        for mesh in meshes {
            let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
                continue;
            };
            for prim in prims {
                if is_outline_prim(prim) {
                    continue;
                }
                let Some(pos_idx) = prim
                    .get("attributes")
                    .and_then(|a| a.get("POSITION"))
                    .and_then(|v| v.as_u64())
                else {
                    continue;
                };
                let Ok(pos_flat) = doc.read_accessor_f32(pos_idx as usize, 3) else {
                    continue;
                };
                for c in pos_flat.chunks_exact(3) {
                    let y = c[1] as f64;
                    if y.is_finite() {
                        ymin = ymin.min(y);
                        ymax = ymax.max(y);
                    }
                }
            }
        }
    }
    if !ymin.is_finite() || !ymax.is_finite() || ymax <= ymin {
        1.0
    } else {
        ymax - ymin
    }
}

/// Angle-weighted smooth vertex normals welded across coincident positions (UV seams / hard edges).
fn welded_smooth_normals(pos: &[[f32; 3]], tris: &[[usize; 3]], weld_eps: f64) -> Vec<[f32; 3]> {
    let n_verts = pos.len();
    if n_verts == 0 || tris.is_empty() {
        return vec![[0.0; 3]; n_verts];
    }

    let inv_eps = 1.0 / weld_eps.max(1e-6);
    let mut cluster_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(n_verts);
    let mut inv = Vec::with_capacity(n_verts);
    for p in pos {
        let key = (
            (p[0] as f64 * inv_eps).round_ties_even() as i64,
            (p[1] as f64 * inv_eps).round_ties_even() as i64,
            (p[2] as f64 * inv_eps).round_ties_even() as i64,
        );
        let next_id = cluster_map.len();
        let cid = *cluster_map.entry(key).or_insert(next_id);
        inv.push(cid);
    }
    let n_clusters = cluster_map.len();

    let mut cn = vec![[0.0f64; 3]; n_clusters];
    let angle = |u: [f64; 3], v: [f64; 3]| -> f64 {
        let nu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let nv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let denom = (nu * nv).max(1e-12);
        let cos_a = ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / denom).clamp(-1.0, 1.0);
        cos_a.acos().max(1e-3)
    };

    for &[i0, i1, i2] in tris {
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
            continue;
        }
        let p0 = [pos[i0][0] as f64, pos[i0][1] as f64, pos[i0][2] as f64];
        let p1 = [pos[i1][0] as f64, pos[i1][1] as f64, pos[i1][2] as f64];
        let p2 = [pos[i2][0] as f64, pos[i2][1] as f64, pos[i2][2] as f64];

        let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let e12 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];

        let cr = [
            e01[1] * e02[2] - e01[2] * e02[1],
            e01[2] * e02[0] - e01[0] * e02[2],
            e01[0] * e02[1] - e01[1] * e02[0],
        ];
        let fn_len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if fn_len <= 1e-12 {
            continue;
        }
        let f_n = [cr[0] / fn_len, cr[1] / fn_len, cr[2] / fn_len];

        let w0 = angle(e01, e02);
        let w1 = angle([-e01[0], -e01[1], -e01[2]], e12);
        let w2 = angle([-e02[0], -e02[1], -e02[2]], [-e12[0], -e12[1], -e12[2]]);

        let c0 = inv[i0];
        let c1 = inv[i1];
        let c2 = inv[i2];
        for k in 0..3 {
            cn[c0][k] += f_n[k] * w0;
            cn[c1][k] += f_n[k] * w1;
            cn[c2][k] += f_n[k] * w2;
        }
    }

    for n in &mut cn {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-12 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        }
    }

    inv.into_iter()
        .map(|cid| [cn[cid][0] as f32, cn[cid][1] as f32, cn[cid][2] as f32])
        .collect()
}

fn append_indices_compact(doc: &mut GlbDoc, flipped: &[u32], n_verts: usize) -> usize {
    if n_verts <= 65535 {
        let mut raw = Vec::with_capacity(flipped.len() * 2);
        for &idx in flipped {
            raw.extend_from_slice(&(idx as u16).to_le_bytes());
        }
        let bv_idx = doc.append_buffer_view(&raw, Some(34963));
        if doc.gltf.get("accessors").and_then(|v| v.as_array()).is_none() {
            doc.gltf["accessors"] = json!([]);
        }
        let acc_idx = doc.gltf["accessors"].as_array().unwrap().len();
        doc.gltf["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView": bv_idx,
            "componentType": 5123u64,
            "count": flipped.len(),
            "type": "SCALAR",
        }));
        acc_idx
    } else {
        doc.append_u32_accessor(flipped, Some(34963))
    }
}

fn outline_material(
    doc: &mut GlbDoc,
    mode: &str,
    color: &str,
    src_mat_idx: Option<usize>,
    cache: &mut HashMap<(String, String, Option<u64>), usize>,
) -> usize {
    let tex_info: Option<Value> = if mode == "darker" {
        src_mat_idx.and_then(|mi| {
            doc.gltf
                .get("materials")
                .and_then(|m| m.get(mi))
                .and_then(|m| m.get("pbrMetallicRoughness"))
                .and_then(|pbr| pbr.get("baseColorTexture"))
                .filter(|v| v.is_object())
                .cloned()
        })
    } else {
        None
    };

    let tex_idx = tex_info
        .as_ref()
        .and_then(|t| t.get("index"))
        .and_then(|v| v.as_u64());
    let key = (
        mode.to_string(),
        if mode == "color" { color.to_string() } else { String::new() },
        tex_idx,
    );
    if let Some(&existing) = cache.get(&key) {
        return existing;
    }

    let mut pbr = Map::new();
    pbr.insert("metallicFactor".into(), json!(0.0));
    pbr.insert("roughnessFactor".into(), json!(1.0));
    match mode {
        "black" => {
            pbr.insert("baseColorFactor".into(), json!([0.0, 0.0, 0.0, 1.0]));
        }
        "color" => {
            pbr.insert("baseColorFactor".into(), json!(hex_to_linear(color)));
        }
        "darker" => {
            if let Some(ti) = tex_info {
                pbr.insert("baseColorTexture".into(), ti);
                pbr.insert("baseColorFactor".into(), json!(DARKER_FACTOR_LINEAR));
            } else {
                pbr.insert("baseColorFactor".into(), json!(DEFAULT_FALLBACK_LINEAR));
            }
        }
        _ => {
            pbr.insert("baseColorFactor".into(), json!(DEFAULT_FALLBACK_LINEAR));
        }
    }

    let mat = json!({
        "name": format!("PolyspriteOutline_{}", mode),
        "pbrMetallicRoughness": Value::Object(pbr),
        "doubleSided": false,
        "extensions": { "KHR_materials_unlit": {} },
        "extras": { "polysprite_outline": true },
    });

    if doc.gltf.get("materials").and_then(|v| v.as_array()).is_none() {
        doc.gltf["materials"] = json!([]);
    }
    let mats = doc.gltf["materials"].as_array_mut().unwrap();
    let idx = mats.len();
    mats.push(mat);
    cache.insert(key, idx);
    idx
}

/// Append a standard glTF 2.0 inverted-hull outline primitive to every triangle mesh in `glb_bytes`.
///
/// - `mode`: `"none"` (returns `glb_bytes` unchanged), `"darker"`, `"black"`, or `"color"`.
/// - `width`: extrusion thickness as a fraction of total mesh height (e.g. `0.008`). `<= 0` returns unchanged.
/// - `color`: `#RRGGBB` sRGB hex string used when `mode == "color"`.
pub fn add_inverted_hull_outline(
    glb_bytes: &[u8],
    mode: &str,
    width: f32,
    color: &str,
) -> Result<Vec<u8>, KernelError> {
    let m = mode.trim().to_ascii_lowercase();
    if m.is_empty() || m == "none" {
        return Ok(glb_bytes.to_vec());
    }
    if !matches!(m.as_str(), "darker" | "black" | "color") {
        return Err(KernelError::invalid(format!(
            "outline mode must be none, darker, black, or color (got '{}')",
            mode
        )));
    }
    if !width.is_finite() {
        return Err(KernelError::invalid("outline width must be finite"));
    }
    if width <= 0.0 {
        return Ok(glb_bytes.to_vec());
    }

    let mut doc = GlbDoc::from_bytes(glb_bytes).map_err(KernelError::invalid)?;
    let n_meshes = doc
        .gltf
        .get("meshes")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if n_meshes == 0 {
        return Ok(glb_bytes.to_vec());
    }

    let height = mesh_height(&doc);
    let thickness = (height * width as f64) as f32;
    let weld_eps = (height * 0.002).max(1e-5);

    let mut mat_cache: HashMap<(String, String, Option<u64>), usize> = HashMap::new();
    let mut added_any = false;

    for mi in 0..n_meshes {
        let orig_prims: Vec<Value> = doc.gltf["meshes"][mi]
            .get("primitives")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut new_prims: Vec<Value> = Vec::new();
        for prim in &orig_prims {
            if is_outline_prim(prim) {
                continue;
            }
            if prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4) != 4 {
                continue;
            }
            let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) else {
                continue;
            };
            let Some(pos_acc_idx) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
                continue;
            };
            let pos_flat = doc
                .read_accessor_f32(pos_acc_idx as usize, 3)
                .map_err(KernelError::invalid)?;
            let n_verts = pos_flat.len() / 3;
            if n_verts < 3 {
                continue;
            }
            let pos: Vec<[f32; 3]> = pos_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

            let raw_idx: Vec<u32> = if let Some(i_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
                doc.read_accessor_u32(i_acc as usize)
                    .map_err(KernelError::invalid)?
            } else {
                (0..n_verts as u32).collect()
            };
            let n_tris = raw_idx.len() / 3;
            if n_tris == 0 {
                continue;
            }
            let tris: Vec<[usize; 3]> = (0..n_tris)
                .map(|t| [raw_idx[t * 3] as usize, raw_idx[t * 3 + 1] as usize, raw_idx[t * 3 + 2] as usize])
                .collect();

            let normals = welded_smooth_normals(&pos, &tris, weld_eps);
            let mut extruded_flat = Vec::with_capacity(n_verts * 3);
            for (p, n) in pos.iter().zip(normals.iter()) {
                extruded_flat.push(p[0] + n[0] * thickness);
                extruded_flat.push(p[1] + n[1] * thickness);
                extruded_flat.push(p[2] + n[2] * thickness);
            }

            let mut flipped = Vec::with_capacity(n_tris * 3);
            for &[a, b, c] in &tris {
                flipped.push(a as u32);
                flipped.push(c as u32);
                flipped.push(b as u32);
            }

            let pos_acc = doc.append_f32_accessor(&extruded_flat, "VEC3", Some(34962), true);
            let idx_acc = append_indices_compact(&mut doc, &flipped, n_verts);
            let src_mat_idx = prim.get("material").and_then(|v| v.as_u64()).map(|v| v as usize);
            let mat_idx = outline_material(&mut doc, &m, color, src_mat_idx, &mut mat_cache);

            let mut out_attrs = Map::new();
            out_attrs.insert("POSITION".into(), json!(pos_acc));
            let reuse_keys: &[&str] = if m == "darker" {
                &["TEXCOORD_0", "TEXCOORD_1", "JOINTS_0", "WEIGHTS_0", "JOINTS_1", "WEIGHTS_1", "_WIGGLE"]
            } else {
                &["JOINTS_0", "WEIGHTS_0", "JOINTS_1", "WEIGHTS_1", "_WIGGLE"]
            };
            for &k in reuse_keys {
                if let Some(v) = attrs.get(k) {
                    out_attrs.insert(k.to_string(), v.clone());
                }
            }

            new_prims.push(json!({
                "attributes": Value::Object(out_attrs),
                "indices": idx_acc,
                "material": mat_idx,
                "mode": 4,
                "extras": { "polysprite_outline": true },
            }));
            added_any = true;
        }

        if !new_prims.is_empty() {
            if let Some(prims) = doc.gltf["meshes"][mi]
                .get_mut("primitives")
                .and_then(|v| v.as_array_mut())
            {
                prims.extend(new_prims);
            }
        }
    }

    if !added_any {
        return Ok(glb_bytes.to_vec());
    }

    if doc.gltf.get("extensionsUsed").and_then(|v| v.as_array()).is_none() {
        doc.gltf["extensionsUsed"] = json!([]);
    }
    let exts = doc.gltf["extensionsUsed"].as_array_mut().unwrap();
    if !exts.iter().any(|v| v.as_str() == Some("KHR_materials_unlit")) {
        exts.push(json!("KHR_materials_unlit"));
    }

    doc.into_bytes().map_err(KernelError::internal)
}

/// Alias matching Section 2.1 of `KERNEL_CONTRACTS.md` (`outline_hull`).
pub fn outline_hull(
    glb_bytes: &[u8],
    mode: &str,
    width: f32,
    color: &str,
) -> Result<Vec<u8>, KernelError> {
    add_inverted_hull_outline(glb_bytes, mode, width, color)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{write_glb_bytes, MeshData};
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    fn make_seam_skinned_glb() -> Vec<u8> {
        let mut doc = GlbDoc::new_empty("outline_test");
        // Two faces sharing a seam edge at x=0.5, z=0.5 (verts 1,2 duplicated as 4,7)
        let pos: Vec<f32> = vec![
            -0.5, 0.0, 0.5,  0.5, 0.0, 0.5,  0.5, 1.0, 0.5,  -0.5, 1.0, 0.5,
             0.5, 0.0, 0.5,  0.5, 0.0, -0.5, 0.5, 1.0, -0.5,  0.5, 1.0, 0.5,
        ];
        let uv: Vec<f32> = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        ];
        let idx: Vec<u32> = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let joints = vec![[0u8, 0, 0, 0]; 8];
        let weights: Vec<f32> = (0..8).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();

        let pos_i = doc.append_f32_accessor(&pos, "VEC3", Some(34962), true);
        let uv_i = doc.append_f32_accessor(&uv, "VEC2", Some(34962), false);
        let j_i = doc.append_u8_vec4_accessor(&joints, Some(34962));
        let w_i = doc.append_f32_accessor(&weights, "VEC4", Some(34962), false);
        let idx_i = doc.append_u32_accessor(&idx, Some(34963));

        let img = RgbImage::from_pixel(4, 4, Rgb([40, 180, 60]));
        let mut png = Vec::new();
        DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let img_bv = doc.append_buffer_view(&png, None);

        doc.gltf["scenes"] = json!([{"nodes": [0]}]);
        doc.gltf["nodes"] = json!([{"mesh": 0}]);
        doc.gltf["meshes"] = json!([{
            "primitives": [{
                "attributes": {
                    "POSITION": pos_i,
                    "TEXCOORD_0": uv_i,
                    "JOINTS_0": j_i,
                    "WEIGHTS_0": w_i,
                },
                "indices": idx_i,
                "material": 0,
                "mode": 4
            }]
        }]);
        doc.gltf["materials"] = json!([{
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0
            }
        }]);
        doc.gltf["textures"] = json!([{"source": 0}]);
        doc.gltf["images"] = json!([{"bufferView": img_bv, "mimeType": "image/png"}]);
        doc.into_bytes().unwrap()
    }

    #[test]
    fn outline_hull_welds_seams_flips_winding_reuses_skin_and_uvs() {
        let raw = make_seam_skinned_glb();

        // none mode returns unchanged
        assert_eq!(outline_hull(&raw, "none", 0.01, DEFAULT_COLOR).unwrap(), raw);
        // zero width returns unchanged
        assert_eq!(outline_hull(&raw, "darker", 0.0, DEFAULT_COLOR).unwrap(), raw);
        // invalid mode returns InvalidInput
        assert!(outline_hull(&raw, "neon", 0.01, DEFAULT_COLOR).is_err());

        // darker mode
        let out_darker = outline_hull(&raw, "darker", 0.01, DEFAULT_COLOR).unwrap();
        let doc = GlbDoc::from_bytes(&out_darker).unwrap();
        let exts = doc.gltf["extensionsUsed"].as_array().unwrap();
        assert!(exts.iter().any(|v| v.as_str() == Some("KHR_materials_unlit")));
        let prims = doc.gltf["meshes"][0]["primitives"].as_array().unwrap();
        assert_eq!(prims.len(), 2);
        let orig_p = &prims[0];
        let hull_p = &prims[1];
        assert_eq!(hull_p["extras"]["polysprite_outline"], json!(true));
        assert_eq!(hull_p["attributes"]["TEXCOORD_0"], orig_p["attributes"]["TEXCOORD_0"]);
        assert_eq!(hull_p["attributes"]["JOINTS_0"], orig_p["attributes"]["JOINTS_0"]);
        assert_eq!(hull_p["attributes"]["WEIGHTS_0"], orig_p["attributes"]["WEIGHTS_0"]);

        let mat = &doc.gltf["materials"][hull_p["material"].as_u64().unwrap() as usize];
        assert_eq!(mat["doubleSided"], json!(false));
        assert_eq!(mat["pbrMetallicRoughness"]["baseColorTexture"], json!({"index": 0}));
        assert_eq!(mat["extensions"]["KHR_materials_unlit"], json!({}));

        // Flipped winding: (0, 1, 2) -> (0, 2, 1)
        let orig_idx = doc.read_accessor_u32(orig_p["indices"].as_u64().unwrap() as usize).unwrap();
        let hull_idx = doc.read_accessor_u32(hull_p["indices"].as_u64().unwrap() as usize).unwrap();
        assert_eq!(&hull_idx[0..3], &[orig_idx[0], orig_idx[2], orig_idx[1]]);

        // Welded seam vertices (1 & 4, 2 & 7) must extrude to identical positions outward along +X/+Z
        let hp = doc.read_accessor_f32(hull_p["attributes"]["POSITION"].as_u64().unwrap() as usize, 3).unwrap();
        for k in 0..3 {
            assert!((hp[1 * 3 + k] - hp[4 * 3 + k]).abs() < 1e-5);
            assert!((hp[2 * 3 + k] - hp[7 * 3 + k]).abs() < 1e-5);
        }
        assert!(hp[1 * 3] > 0.503 && hp[1 * 3 + 2] > 0.503);

        // Calling again skips already-marked outline primitives (idempotent primitive count? wait: adds only for non-outline prims, so still only orig prim gets outlined)
        let out_black = outline_hull(&raw, "black", 0.008, DEFAULT_COLOR).unwrap();
        let doc_b = GlbDoc::from_bytes(&out_black).unwrap();
        let hp_b = &doc_b.gltf["meshes"][0]["primitives"][1];
        assert!(hp_b["attributes"].get("TEXCOORD_0").is_none());
        let mat_b = &doc_b.gltf["materials"][hp_b["material"].as_u64().unwrap() as usize];
        assert_eq!(mat_b["pbrMetallicRoughness"]["baseColorFactor"], json!([0.0, 0.0, 0.0, 1.0]));

        let out_col = outline_hull(&raw, "color", 0.008, "#ffffff").unwrap();
        let doc_c = GlbDoc::from_bytes(&out_col).unwrap();
        let hp_c = &doc_c.gltf["meshes"][0]["primitives"][1];
        let mat_c = &doc_c.gltf["materials"][hp_c["material"].as_u64().unwrap() as usize];
        assert_eq!(mat_c["pbrMetallicRoughness"]["baseColorFactor"], json!([1.0, 1.0, 1.0, 1.0]));

        // Untextured mesh in darker mode falls back to DEFAULT_FALLBACK_LINEAR
        let plain = write_glb_bytes(&MeshData {
            positions: vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![],
            uvs: vec![],
            indices: vec![0, 1, 2],
            texture_png: None,
            alpha_cutout: false,
        })
        .unwrap();
        let plain_out = outline_hull(&plain, "darker", 0.01, DEFAULT_COLOR).unwrap();
        let doc_p = GlbDoc::from_bytes(&plain_out).unwrap();
        let mp = &doc_p.gltf["materials"][doc_p.gltf["meshes"][0]["primitives"][1]["material"].as_u64().unwrap() as usize];
        assert_eq!(mp["pbrMetallicRoughness"]["baseColorFactor"], json!(DEFAULT_FALLBACK_LINEAR));
    }
}
