//! Minimal zero-dependency binary glTF 2.0 (`.glb`) writer for triangle meshes.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::error::KernelError;

/// Encode a minimal position+index triangle mesh into binary glTF 2.0 `.glb` bytes.
pub fn write_glb_bytes_minimal(
    vertices: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<u8>, KernelError> {
    if vertices.is_empty() || indices.is_empty() {
        return Err(KernelError::invalid("Cannot write empty mesh to GLB"));
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for a in 0..3 {
            if v[a] < min_p[a] {
                min_p[a] = v[a];
            }
            if v[a] > max_p[a] {
                max_p[a] = v[a];
            }
        }
    }

    let pos_bytes = vertices.len() * 12;
    let idx_bytes = indices.len() * 4;
    let bin_len_raw = pos_bytes + idx_bytes;
    let bin_pad = (4 - (bin_len_raw % 4)) % 4;
    let bin_len = bin_len_raw + bin_pad;

    let json_str = serde_json::json!({
        "asset": { "version": "2.0", "generator": "Polysprite Rust" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "mode": 4
            }]
        }],
        "buffers": [{ "byteLength": bin_len }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_bytes, "byteLength": idx_bytes, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vertices.len(),
                "type": "VEC3",
                "min": [min_p[0], min_p[1], min_p[2]],
                "max": [max_p[0], max_p[1], max_p[2]]
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": indices.len(),
                "type": "SCALAR"
            }
        ]
    })
    .to_string();

    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_len;
    let mut out: Vec<u8> = Vec::with_capacity(total_len);

    // GLB header: magic ("glTF"), version (2), total length
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    // JSON chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    // BIN chunk
    out.extend_from_slice(&(bin_len as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    for v in vertices {
        out.extend_from_slice(&v[0].to_le_bytes());
        out.extend_from_slice(&v[1].to_le_bytes());
        out.extend_from_slice(&v[2].to_le_bytes());
    }
    for &idx in indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    out.resize(out.len() + bin_pad, 0u8);
    Ok(out)
}

pub fn write_glb(path: &Path, vertices: &[[f32; 3]], indices: &[u32]) -> Result<(), String> {
    let out = write_glb_bytes_minimal(vertices, indices).map_err(|e| e.message)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {}", e))?;
    }
    let mut f = File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    f.write_all(&out).map_err(|e| format!("write {}: {}", path.display(), e))?;
    Ok(())
}
