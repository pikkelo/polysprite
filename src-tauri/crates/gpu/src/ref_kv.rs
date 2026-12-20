//! Generic reader & stream extractor for multi-stream reference-KV adapters (`anima_ref_kv/1`,
//! supporting `F8_E4M3` + per-row `*_scale`, `BF16`, `F16`, and `F32` weights).
//!
//! Reads `mode_embed` vectors in-process and materializes requested LoRA streams (`ref`, `tgt`,
//! `branch.*`) as cached standard F16 `.safetensors` LoRAs so `sd.cpp` can apply them through
//! its existing DGL `apply_lora` pipeline with zero custom C++ LoRA format code.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use half::{bf16, f16};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

#[derive(Clone, Debug)]
pub struct RefKvAdapterInfo {
    pub ref_t: i32,
    pub modes: Vec<String>,
    pub mode_lora_ref: HashMap<String, Vec<String>>,
    pub mode_lora_tgt: HashMap<String, Vec<String>>,
    pub mode_embeds: Vec<[f32; 2048]>,
}

struct ParsedSafetensors {
    data_base: u64,
    meta_ref_kv: Option<Value>,
    tensors: BTreeMap<String, TensorEntry>,
}

/// Exact IEEE-754 FP8 E4M3FN (PyTorch `float8_e4m3fn`) -> `f32`.
/// Exponent bias = 7, 4 exponent bits, 3 mantissa bits, no infinities (only 0x7f / 0xff are NaN).
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let man = b & 0x07;
    if exp == 0 {
        if man == 0 {
            return if (b & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        // Subnormal: (man / 8) * 2^-6 = man * 2^-9
        return sign * (man as f32) * (1.0f32 / 512.0f32);
    }
    if exp == 15 && man == 7 {
        return 0.0; // NaN -> safe zero
    }
    let scale = 2.0f32.powi((exp as i32) - 7);
    sign * (1.0f32 + (man as f32) / 8.0f32) * scale
}

fn parse_safetensors_header(file: &mut File) -> Result<ParsedSafetensors, String> {
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat safetensors: {e}"))?
        .len();
    if file_len < 8 {
        return Err("safetensors file too small".into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek safetensors: {e}"))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("read safetensors header length: {e}"))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > (64 * 1024 * 1024) || hdr_len > file_len - 8 {
        return Err(format!("invalid safetensors header length: {hdr_len}"));
    }
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read safetensors header: {e}"))?;
    let hdr: Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| format!("parse safetensors JSON header: {e}"))?;
    let obj = hdr
        .as_object()
        .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;

    let mut meta_ref_kv = None;
    let mut tensors = BTreeMap::new();
    let data_base = 8 + hdr_len;
    let data_max = file_len - data_base;

    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(raw) = v
                .get("anima_ref_kv")
                .or_else(|| v.get("snapref"))
                .and_then(|s| s.as_str())
            {
                if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
                    meta_ref_kv = Some(parsed);
                }
            }
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|s| s.as_str())
            .ok_or_else(|| format!("missing dtype for {k}"))?
            .to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|a| a.as_array())
            .ok_or_else(|| format!("missing shape for {k}"))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("invalid shape for {k}"))?;
        let offs = v
            .get("data_offsets")
            .and_then(|a| a.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| format!("invalid data_offsets for {k}"))?;
        let start = offs[0]
            .as_u64()
            .ok_or_else(|| format!("invalid start offset for {k}"))?;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| format!("invalid end offset for {k}"))?;
        if start > end || end > data_max {
            return Err(format!("out-of-bounds tensor offsets for {k}"));
        }
        tensors.insert(
            k.clone(),
            TensorEntry {
                dtype,
                shape,
                start,
                end,
            },
        );
    }

    Ok(ParsedSafetensors {
        data_base,
        meta_ref_kv,
        tensors,
    })
}

fn read_tensor_bytes(file: &mut File, data_base: u64, entry: &TensorEntry) -> Result<Vec<u8>, String> {
    let n = (entry.end - entry.start) as usize;
    file.seek(SeekFrom::Start(data_base + entry.start))
        .map_err(|e| format!("seek tensor: {e}"))?;
    let mut buf = vec![0u8; n];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read tensor: {e}"))?;
    Ok(buf)
}

fn decode_to_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            if raw.len() % 4 != 0 {
                return Err("F32 byte length not divisible by 4".into());
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            if raw.len() % 2 != 0 {
                return Err("BF16 byte length not divisible by 2".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        "F16" => {
            if raw.len() % 2 != 0 {
                return Err("F16 byte length not divisible by 2".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        "F8_E4M3" => Ok(raw.iter().map(|&b| fp8_e4m3fn_to_f32(b)).collect()),
        other => Err(format!("unsupported safetensors dtype '{other}'")),
    }
}

/// Fast header probe: returns `true` iff `path` is an `anima_ref_kv/1` multi-stream adapter.
pub fn is_ref_kv_adapter(path: &str) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let Ok(parsed) = parse_safetensors_header(&mut f) else {
        return false;
    };
    parsed.tensors.contains_key("anima_ref_kv.mode_embed")
        || parsed
            .meta_ref_kv
            .as_ref()
            .and_then(|m| m.get("format"))
            .and_then(|s| s.as_str())
            .map(|s| s.starts_with("anima_ref_kv"))
            .unwrap_or(false)
}

/// Load metadata (`ref_t`, `modes`, `mode_lora`) and `mode_embed` rows `[N, 2048]` from an
/// `anima_ref_kv/1` adapter.
pub fn load_ref_kv_info(path: &str) -> Result<RefKvAdapterInfo, String> {
    let mut f = File::open(path).map_err(|e| format!("open ref_kv adapter '{path}': {e}"))?;
    let parsed = parse_safetensors_header(&mut f)?;
    let meta = parsed.meta_ref_kv.as_ref();

    let ref_t = meta
        .and_then(|m| m.get("ref_t"))
        .and_then(|v| v.as_i64())
        .unwrap_or(10) as i32;

    let modes: Vec<String> = meta
        .and_then(|m| m.get("modes"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| vec!["cs".to_string()]);

    let mut mode_lora_ref: HashMap<String, Vec<String>> = HashMap::new();
    let mut mode_lora_tgt: HashMap<String, Vec<String>> = HashMap::new();
    if let Some(ml) = meta.and_then(|m| m.get("mode_lora")).and_then(|v| v.as_object()) {
        for (mode_name, spec) in ml {
            let parse_list = |key: &str| -> Vec<String> {
                spec.get(key)
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            mode_lora_ref.insert(mode_name.clone(), parse_list("ref"));
            mode_lora_tgt.insert(mode_name.clone(), parse_list("tgt"));
        }
    } else {
        for m in &modes {
            let mut r = vec!["ref".to_string()];
            if m == "style" {
                r.push("branch.style".to_string());
            }
            mode_lora_ref.insert(m.clone(), r);
            mode_lora_tgt.insert(m.clone(), vec!["tgt".to_string()]);
        }
    }

    let mut mode_embeds = Vec::new();
    if let Some(entry) = parsed.tensors.get("anima_ref_kv.mode_embed") {
        let raw = read_tensor_bytes(&mut f, parsed.data_base, entry)?;
        let vals = decode_to_f32(&raw, &entry.dtype)?;
        if vals.len() % 2048 != 0 {
            return Err(format!(
                "anima_ref_kv.mode_embed length {} not divisible by 2048",
                vals.len()
            ));
        }
        for chunk in vals.chunks_exact(2048) {
            let mut row = [0.0f32; 2048];
            row.copy_from_slice(chunk);
            mode_embeds.push(row);
        }
    }

    Ok(RefKvAdapterInfo {
        ref_t,
        modes,
        mode_lora_ref,
        mode_lora_tgt,
        mode_embeds,
    })
}

impl RefKvAdapterInfo {
    /// Resolve a mode embedding `[2048]` (optionally linearly blended toward `blend_to` by `alpha`).
    pub fn resolve_mode_embed(
        &self,
        mode: &str,
        blend_to: Option<&str>,
        blend_alpha: f32,
    ) -> Result<Option<[f32; 2048]>, String> {
        if self.mode_embeds.is_empty() {
            return Ok(None);
        }
        let idx_a = self
            .modes
            .iter()
            .position(|m| m == mode)
            .ok_or_else(|| format!("unknown ref_kv mode '{mode}' (available: {:?})", self.modes))?;
        let Some(row_a) = self.mode_embeds.get(idx_a) else {
            return Ok(None);
        };
        let a = blend_alpha.clamp(0.0, 1.0);
        if let (Some(target_mode), true) = (blend_to, a > 1e-6) {
            let idx_b = self
                .modes
                .iter()
                .position(|m| m == target_mode)
                .ok_or_else(|| {
                    format!(
                        "unknown ref_kv blend target mode '{target_mode}' (available: {:?})",
                        self.modes
                    )
                })?;
            if let Some(row_b) = self.mode_embeds.get(idx_b) {
                let mut out = [0.0f32; 2048];
                for i in 0..2048 {
                    out[i] = (1.0 - a) * row_a[i] + a * row_b[i];
                }
                return Ok(Some(out));
            }
        }
        Ok(Some(*row_a))
    }

    pub fn ref_streams_for_mode(&self, mode: &str) -> Vec<String> {
        self.mode_lora_ref
            .get(mode)
            .cloned()
            .unwrap_or_else(|| vec!["ref".to_string()])
    }

    pub fn tgt_streams_for_mode(&self, mode: &str) -> Vec<String> {
        self.mode_lora_tgt
            .get(mode)
            .cloned()
            .unwrap_or_else(|| vec!["tgt".to_string()])
    }
}

fn stream_cache_path(adapter_path: &Path, stream: &str) -> Result<PathBuf, String> {
    let meta = fs::metadata(adapter_path)
        .map_err(|e| format!("stat '{}': {e}", adapter_path.display()))?;
    let len = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let canon = fs::canonicalize(adapter_path).unwrap_or_else(|_| adapter_path.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(b"refkv_v2|");
    hasher.update(canon.to_string_lossy().as_bytes());
    hasher.update(b"|");
    hasher.update(len.to_le_bytes());
    hasher.update(mtime_ns.to_le_bytes());
    hasher.update(b"|");
    hasher.update(stream.as_bytes());
    let digest = hasher.finalize();
    let hex: String = digest.iter().take(12).map(|b| format!("{b:02x}")).collect();
    let safe_stream: String = stream
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let dir = std::env::temp_dir().join("polysprite_refkv_cache");
    fs::create_dir_all(&dir).map_err(|e| format!("create refkv cache dir: {e}"))?;
    Ok(dir.join(format!("{safe_stream}_{hex}.safetensors")))
}

fn dequant_matrix_to_f16_bytes(
    file: &mut File,
    data_base: u64,
    w_entry: &TensorEntry,
    scale_entry: Option<&TensorEntry>,
) -> Result<Vec<u8>, String> {
    let raw_w = read_tensor_bytes(file, data_base, w_entry)?;
    if w_entry.dtype == "F16" && scale_entry.is_none() {
        return Ok(raw_w);
    }
    let mut vals = decode_to_f32(&raw_w, &w_entry.dtype)?;
    if let Some(se) = scale_entry {
        let raw_s = read_tensor_bytes(file, data_base, se)?;
        let scales = decode_to_f32(&raw_s, &se.dtype)?;
        if scales.len() == 1 {
            let s = scales[0];
            for v in &mut vals {
                *v *= s;
            }
        } else if w_entry.shape.len() == 2 && scales.len() == w_entry.shape[0] {
            let cols = w_entry.shape[1];
            for (row_idx, &s) in scales.iter().enumerate() {
                let row = &mut vals[row_idx * cols..(row_idx + 1) * cols];
                for v in row {
                    *v *= s;
                }
            }
        } else if scales.len() == vals.len() {
            for (v, &s) in vals.iter_mut().zip(scales.iter()) {
                *v *= s;
            }
        } else {
            return Err(format!(
                "incompatible scale shape {:?} for weight shape {:?}",
                se.shape, w_entry.shape
            ));
        }
    }
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    Ok(out)
}

/// Extract a single LoRA stream (`"ref"`, `"tgt"`, `"branch.style"`, etc.) from an `anima_ref_kv/1`
/// safetensors file into a cached standard F16 LoRA `.safetensors` file readable by `sd.cpp`.
pub fn materialize_stream_lora(adapter_path: &str, stream: &str) -> Result<PathBuf, String> {
    let src = Path::new(adapter_path);
    let dst = stream_cache_path(src, stream)?;
    if dst.is_file() {
        return Ok(dst);
    }

    let mut f = File::open(src).map_err(|e| format!("open ref_kv adapter '{adapter_path}': {e}"))?;
    let parsed = parse_safetensors_header(&mut f)?;
    let prefix = format!("anima_ref_kv.{stream}.");

    // Group tensors by module name (`blocks.0.self_attn.q_proj`)
    struct ModKeys {
        down: Option<String>,
        down_scale: Option<String>,
        up: Option<String>,
        up_scale: Option<String>,
        alpha: Option<String>,
    }
    let mut mods: BTreeMap<String, ModKeys> = BTreeMap::new();
    for key in parsed.tensors.keys() {
        let Some(rest) = key.strip_prefix(&prefix) else {
            continue;
        };
        let (mod_name, leaf) = match rest.rsplit_once('.') {
            Some(pair) => pair,
            None => continue,
        };
        let slot = mods.entry(mod_name.to_string()).or_insert_with(|| ModKeys {
            down: None,
            down_scale: None,
            up: None,
            up_scale: None,
            alpha: None,
        });
        match leaf {
            "lora_down" | "down" => slot.down = Some(key.clone()),
            "lora_down_scale" | "down_scale" => slot.down_scale = Some(key.clone()),
            "lora_up" | "up" => slot.up = Some(key.clone()),
            "lora_up_scale" | "up_scale" => slot.up_scale = Some(key.clone()),
            "alpha" => slot.alpha = Some(key.clone()),
            _ => {}
        }
    }

    if mods.is_empty() {
        return Err(format!(
            "no tensors found for stream '{stream}' in '{adapter_path}'"
        ));
    }

    let mut hdr_map = serde_json::Map::new();
    let mut data_buf: Vec<u8> = Vec::new();
    let mut push_tensor = |name: String, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data_buf.len() as u64;
        data_buf.extend_from_slice(bytes);
        let end = data_buf.len() as u64;
        hdr_map.insert(
            name,
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    };

    for (mod_name, mk) in mods {
        let (Some(kd), Some(ku)) = (mk.down, mk.up) else {
            continue;
        };
        let ed = &parsed.tensors[&kd];
        let eu = &parsed.tensors[&ku];
        let eds = mk.down_scale.as_ref().and_then(|k| parsed.tensors.get(k));
        let eus = mk.up_scale.as_ref().and_then(|k| parsed.tensors.get(k));

        let bd = dequant_matrix_to_f16_bytes(&mut f, parsed.data_base, ed, eds)?;
        let bu = dequant_matrix_to_f16_bytes(&mut f, parsed.data_base, eu, eus)?;
        let full_name = if mod_name.starts_with("diffusion_model.") {
            mod_name.clone()
        } else {
            format!("diffusion_model.{mod_name}")
        };
        push_tensor(format!("{full_name}.lora_down.weight"), "F16", &ed.shape, &bd);
        push_tensor(format!("{full_name}.lora_up.weight"), "F16", &eu.shape, &bu);

        if let Some(ka) = mk.alpha {
            let ea = &parsed.tensors[&ka];
            let raw_a = read_tensor_bytes(&mut f, parsed.data_base, ea)?;
            let va = decode_to_f32(&raw_a, &ea.dtype)?;
            let a_val = va.first().copied().unwrap_or(ed.shape[0] as f32);
            push_tensor(
                format!("{full_name}.alpha"),
                "F32",
                &[],
                &a_val.to_le_bytes(),
            );
        }
    }

    let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr_map))
        .map_err(|e| format!("serialize safetensors header: {e}"))?;
    // Pad header with spaces to 8-byte alignment
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }

    let tmp = dst.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut out = File::create(&tmp).map_err(|e| format!("create tmp lora: {e}"))?;
        out.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .map_err(|e| format!("write hdr len: {e}"))?;
        out.write_all(&hdr_bytes)
            .map_err(|e| format!("write hdr: {e}"))?;
        out.write_all(&data_buf)
            .map_err(|e| format!("write data: {e}"))?;
        out.flush().map_err(|e| format!("flush tmp lora: {e}"))?;
    }
    if let Err(e) = fs::rename(&tmp, &dst) {
        if dst.is_file() {
            let _ = fs::remove_file(&tmp);
        } else {
            let _ = fs::remove_file(&tmp);
            return Err(format!("rename tmp lora: {e}"));
        }
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3fn_reference_values() {
        assert_eq!(fp8_e4m3fn_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0); // exp=7, man=0 -> 1.0
        assert_eq!(fp8_e4m3fn_to_f32(0x40), 2.0); // exp=8, man=0 -> 2.0
        assert_eq!(fp8_e4m3fn_to_f32(0xb8), -1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x7e), 448.0); // max normal
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 1.0 / 512.0); // min subnormal
        assert_eq!(fp8_e4m3fn_to_f32(0x7f), 0.0); // NaN clamped safely
    }

    #[test]
    fn roundtrip_synthetic_fp8_ref_kv_adapter() {
        let dir = std::env::temp_dir().join(format!("polysprite_refkv_ut_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let src = dir.join("synthetic_snapref.safetensors");

        let meta_inner = serde_json::json!({
            "format": "anima_ref_kv/1",
            "ref_t": 10,
            "modes": ["cs", "char", "style"],
            "mode_lora": {
                "cs": {"ref": ["ref"], "tgt": ["tgt"]},
                "char": {"ref": ["ref"], "tgt": ["tgt"]},
                "style": {"ref": ["ref", "branch.style"], "tgt": ["tgt"]}
            }
        });
        let mut hdr = serde_json::Map::new();
        hdr.insert(
            "__metadata__".into(),
            serde_json::json!({ "anima_ref_kv": meta_inner.to_string() }),
        );
        let mut data = Vec::<u8>::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let s = data.len() as u64;
            data.extend_from_slice(bytes);
            let e = data.len() as u64;
            hdr.insert(
                name.into(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [s, e] }),
            );
        };

        // 3 mode_embed rows: cs=1.0, char=0.0, style=2.0
        let mut me = Vec::with_capacity(3 * 2048 * 4);
        for &v in &[1.0f32, 0.0f32, 2.0f32] {
            for _ in 0..2048 {
                me.extend_from_slice(&v.to_le_bytes());
            }
        }
        add("anima_ref_kv.mode_embed", "F32", &[3, 2048], &me);

        // ref stream (FP8 + per-row scale): row 0 = 1.0*2.0=2.0, row 1 = -1.0*0.5=-0.5
        add(
            "anima_ref_kv.ref.blocks.0.self_attn.q_proj.lora_down",
            "F8_E4M3",
            &[2, 2],
            &[0x38, 0x38, 0xb8, 0xb8],
        );
        let mut sc = Vec::new();
        sc.extend_from_slice(&2.0f32.to_le_bytes());
        sc.extend_from_slice(&0.5f32.to_le_bytes());
        add(
            "anima_ref_kv.ref.blocks.0.self_attn.q_proj.lora_down_scale",
            "F32",
            &[2, 1],
            &sc,
        );
        add(
            "anima_ref_kv.ref.blocks.0.self_attn.q_proj.lora_up",
            "F8_E4M3",
            &[2, 2],
            &[0x38, 0x00, 0x00, 0x38],
        );
        add(
            "anima_ref_kv.ref.blocks.0.self_attn.q_proj.alpha",
            "F32",
            &[],
            &2.0f32.to_le_bytes(),
        );

        // branch.style stream using .down/.up naming
        add(
            "anima_ref_kv.branch.style.blocks.0.self_attn.q_proj.down",
            "F8_E4M3",
            &[2, 2],
            &[0x40, 0x00, 0x00, 0x40],
        );
        add(
            "anima_ref_kv.branch.style.blocks.0.self_attn.q_proj.up",
            "F8_E4M3",
            &[2, 2],
            &[0x38, 0x00, 0x00, 0x38],
        );

        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(&src).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&data).unwrap();
        drop(f);

        let src_s = src.to_string_lossy().to_string();
        assert!(is_ref_kv_adapter(&src_s));
        let info = load_ref_kv_info(&src_s).unwrap();
        assert_eq!(info.ref_t, 10);
        assert_eq!(info.ref_streams_for_mode("style"), vec!["ref", "branch.style"]);

        // Test char -> cs 0.30 mode_embed blend (0.7*0 + 0.3*1 = 0.3)
        let emb = info
            .resolve_mode_embed("char", Some("cs"), 0.30)
            .unwrap()
            .unwrap();
        assert!((emb[0] - 0.30).abs() < 1e-5);
        assert!((emb[2047] - 0.30).abs() < 1e-5);

        // Materialize both streams and verify dequantized values
        let ref_lora = materialize_stream_lora(&src_s, "ref").unwrap();
        let mut rf = File::open(&ref_lora).unwrap();
        let rp = parse_safetensors_header(&mut rf).unwrap();
        let down_e = &rp.tensors["diffusion_model.blocks.0.self_attn.q_proj.lora_down.weight"];
        assert_eq!(down_e.dtype, "F16");
        let down_v = decode_to_f32(&read_tensor_bytes(&mut rf, rp.data_base, down_e).unwrap(), "F16").unwrap();
        assert_eq!(down_v, vec![2.0, 2.0, -0.5, -0.5]);

        let sty_lora = materialize_stream_lora(&src_s, "branch.style").unwrap();
        assert!(sty_lora.is_file());

        let _ = fs::remove_file(&ref_lora);
        let _ = fs::remove_file(&sty_lora);
        let _ = fs::remove_dir_all(&dir);
    }
}
