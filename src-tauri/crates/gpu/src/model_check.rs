//! Header checks for every model file the worker hands to sd.cpp/ggml, llama.cpp or SkinTokens. Crafted
//! files have corrupted memory in exactly these parsers, so a file is loaded only when its extension and
//! its content agree on one of two formats and its header is well formed (ONNX models go through
//! `onnx_plugin`'s own scan before ONNX Runtime opens them):
//!
//! - `.safetensors`: the safetensors crate's own rules (bounded UTF-8 JSON header, known dtypes, tensors
//!   that tile the data area exactly, sizes that match their shapes).
//! - `.gguf`: ggml's rules (version 2/3, counts and lengths bounded by the file, known value and tensor
//!   types, 1-4 dims, ggml row sizes, power-of-two alignment, aligned non-overlapping data in the file).
//!
//! Everything else (pickle `.ckpt` `.pt` `.pth` `.bin`, zips, numpy files) is refused. Only headers are
//! read, through bounded reads; tensor data is skipped. A file that passed is remembered by path, size
//! and modified time, so a generation doesn't parse it again.

use std::collections::HashSet;
use std::fs::{self, File, Metadata};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};

const ST_MAX_HEADER: u64 = 100_000_000;
const GGUF_MAX_METADATA: u64 = 256 << 20;
const GGUF_MAX_KEY: u64 = 65_536;
const GGUF_MAX_NAME: u64 = 4_096;
const GGML_MAX_DIMS: u32 = 4;

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "A model file".into())
}

/// The plain refusal a request fails with: it names the file, never the path.
pub fn refused(path: &Path) -> String {
    format!("{} is damaged or isn't a kind of model file the app can use, so it wasn't loaded.", file_name(path))
}

/// Check one model file before any C++ parser opens it. The detailed reason goes to the worker log. Every
/// load checks again (a header takes milliseconds): a file replaced in place can keep its size and time.
pub fn check(path: &Path) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|_| format!("{} is missing, so it wasn't loaded.", file_name(path)))?;
    inspect_with(path, &meta).map_err(|reason| {
        eprintln!("[model-check] refused {}: {}", file_name(path), reason);
        refused(path)
    })
}

/// The parts of a split GGUF (`name-00001-of-00003.gguf`): llama.cpp opens the others beside the first by
/// itself, so each is checked. A file that isn't split is its own only part.
pub fn gguf_parts(path: &Path) -> Vec<PathBuf> {
    let name = file_name(path);
    let split = name.len() > 20 && name.is_char_boundary(name.len() - 20) && {
        let tail = &name.as_bytes()[name.len() - 20..];
        tail[0] == b'-' && tail[1..6].iter().all(u8::is_ascii_digit) && &tail[6..10] == b"-of-"
            && tail[10..15].iter().all(u8::is_ascii_digit) && tail[15..].eq_ignore_ascii_case(b".gguf")
    };
    if !split {
        return vec![path.to_path_buf()];
    }
    let stem = &name[..name.len() - 20];
    // llama.cpp names the parts from the first one's prefix and its own `split.count` the same way.
    let count = name[name.len() - 10..name.len() - 5].parse::<u32>().unwrap_or(1).clamp(1, 999);
    (1..=count).map(|i| path.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"))).collect()
}

/// Check a file, returning the detailed reason it was refused.
pub fn inspect(path: &Path) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot read: {e}"))?;
    inspect_with(path, &meta)
}

fn inspect_with(path: &Path, meta: &Metadata) -> Result<(), String> {
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let file = File::open(path).map_err(|e| format!("cannot open: {e}"))?;
    let mut r = Reader { inner: BufReader::with_capacity(1 << 16, file), pos: 0, len: meta.len() };
    let mut magic = [0u8; 8];
    let n = (meta.len().min(8)) as usize;
    r.inner.read_exact(&mut magic[..n]).map_err(|e| format!("cannot read: {e}"))?;
    r.pos = n as u64;
    let result = match ext.as_str() {
        "safetensors" => safetensors(&mut r, &magic[..n]),
        "gguf" => gguf(&mut r, &magic[..n]),
        "" => Err("the file has no extension".into()),
        other => Err(format!(".{other} files are not loaded (only .safetensors and .gguf)")),
    };
    // Only the words of a refusal: a safetensors header length can start with the same bytes as a pickle.
    result.map_err(|e| match foreign_magic(&magic[..n]) {
        Some(kind) => format!("the content is a {kind}"),
        None => e,
    })
}

/// Formats the worker never loads, recognised by their first bytes.
fn foreign_magic(head: &[u8]) -> Option<&'static str> {
    match head {
        [b'P', b'K', 3, 4, ..] | [b'P', b'K', 5, 6, ..] | [b'P', b'K', 7, 8, ..] => Some("zip archive (PyTorch checkpoint)"),
        [0x80, 2..=5, ..] => Some("pickle"),
        [0x93, b'N', b'U', b'M', b'P', b'Y', ..] => Some("numpy array"),
        _ => None,
    }
}

// --- Bounded reader ---

struct Reader {
    inner: BufReader<File>,
    pos: u64,
    len: u64,
}

impl Reader {
    fn remaining(&self) -> u64 {
        self.len - self.pos
    }

    fn bytes(&mut self, n: u64, cap: u64) -> Result<Vec<u8>, String> {
        if n > cap {
            return Err(format!("a length of {n} bytes is over the {cap}-byte limit"));
        }
        if n > self.remaining() {
            return Err(format!("a length of {n} bytes runs past the end of the file"));
        }
        let mut out = vec![0u8; n as usize];
        self.inner.read_exact(&mut out).map_err(|e| format!("read: {e}"))?;
        self.pos += n;
        Ok(out)
    }

    fn skip(&mut self, n: u64) -> Result<(), String> {
        if n > self.remaining() {
            return Err(format!("a length of {n} bytes runs past the end of the file"));
        }
        let step = i64::try_from(n).map_err(|_| "length overflow")?;
        self.inner.seek_relative(step).map_err(|e| format!("seek: {e}"))?;
        self.pos += n;
        Ok(())
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        if (N as u64) > self.remaining() {
            return Err("the file ends inside a header".into());
        }
        let mut out = [0u8; N];
        self.inner.read_exact(&mut out).map_err(|e| format!("read: {e}"))?;
        self.pos += N as u64;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.array::<4>().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, String> {
        self.array::<8>().map(u64::from_le_bytes)
    }

}

// --- safetensors ---

/// Bits per element, as in the safetensors crate's `Dtype::bitsize`.
fn st_dtype_bits(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 8,
        "I16" | "U16" | "F16" | "BF16" => 16,
        "I32" | "U32" | "F32" => 32,
        "I64" | "U64" | "F64" | "C64" => 64,
        _ => return None,
    })
}

/// A JSON object kept in file order, refusing duplicate keys (serde_json would keep only the last).
struct Entries(Vec<(String, serde_json::Value)>);

impl<'de> Deserialize<'de> for Entries {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Entries;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entries, A::Error> {
                let mut out = Vec::new();
                let mut seen = HashSet::new();
                while let Some((k, v)) = map.next_entry::<String, serde_json::Value>()? {
                    if !seen.insert(k.clone()) {
                        return Err(serde::de::Error::custom(format!("duplicate key {k:?}")));
                    }
                    out.push((k, v));
                }
                Ok(Entries(out))
            }
        }
        d.deserialize_map(V)
    }
}

fn safetensors(r: &mut Reader, head: &[u8]) -> Result<(), String> {
    if head.len() < 8 {
        return Err("too short for a safetensors header".into());
    }
    let n = u64::from_le_bytes(head[..8].try_into().unwrap());
    if n > ST_MAX_HEADER {
        return Err(format!("header length {n} is over the {ST_MAX_HEADER}-byte limit"));
    }
    if n < 2 || n > r.remaining() {
        return Err(format!("header length {n} doesn't fit the file"));
    }
    let header = r.bytes(n, ST_MAX_HEADER)?;
    let text = std::str::from_utf8(&header).map_err(|_| "header is not UTF-8")?;
    if !text.starts_with('{') {
        return Err("header is not a JSON object".into());
    }
    let Entries(entries) = serde_json::from_str(text).map_err(|e| format!("header JSON: {e}"))?;
    let data_len = r.remaining();
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(entries.len());
    for (name, value) in &entries {
        if name == "__metadata__" {
            let meta = value.as_object().ok_or("__metadata__ is not an object")?;
            if meta.values().any(|v| !v.is_string()) {
                return Err("__metadata__ has a value that isn't a string".into());
            }
            continue;
        }
        let info = value.as_object().ok_or_else(|| format!("tensor {name:?} is not an object"))?;
        if info.len() != 3 {
            return Err(format!("tensor {name:?} needs exactly dtype, shape and data_offsets"));
        }
        let dtype = info.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| format!("tensor {name:?} has no dtype"))?;
        let bits = st_dtype_bits(dtype).ok_or_else(|| format!("tensor {name:?} has unknown dtype {dtype:?}"))?;
        let shape = info.get("shape").and_then(|v| v.as_array()).ok_or_else(|| format!("tensor {name:?} has no shape"))?;
        let mut elements: u64 = 1;
        for dim in shape {
            let d = dim.as_u64().ok_or_else(|| format!("tensor {name:?} has a bad dimension"))?;
            elements = elements.checked_mul(d).ok_or_else(|| format!("tensor {name:?} shape overflows"))?;
        }
        let total_bits = elements.checked_mul(bits).ok_or_else(|| format!("tensor {name:?} size overflows"))?;
        if total_bits % 8 != 0 {
            return Err(format!("tensor {name:?} doesn't fill whole bytes"));
        }
        let offsets = info.get("data_offsets").and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| format!("tensor {name:?} needs two data_offsets"))?;
        let (Some(begin), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64()) else {
            return Err(format!("tensor {name:?} has bad data_offsets"));
        };
        if begin > end || end > data_len {
            return Err(format!("tensor {name:?} data [{begin}, {end}) is outside the {data_len}-byte data area"));
        }
        if end - begin != total_bits / 8 {
            return Err(format!("tensor {name:?} holds {} bytes but its shape needs {}", end - begin, total_bits / 8));
        }
        spans.push((begin, end, name.as_str()));
    }
    // As in safetensors' own validation: sorted tensors tile the data area with no gap or overlap.
    spans.sort_unstable();
    let mut at = 0u64;
    for (begin, end, name) in spans {
        if begin != at {
            return Err(format!("tensor {name:?} starts at {begin}, expected {at} (gap or overlap)"));
        }
        at = end;
    }
    if at != data_len {
        return Err(format!("tensors cover {at} of the {data_len} data bytes"));
    }
    Ok(())
}

// --- GGUF ---

/// `(block size, bytes per block)` for each ggml type id, as in the pinned ggml's `type_traits`;
/// `(0, 0)` marks ids whose support was removed.
const GGML_TYPES: [(u64, u64); 45] = [
    (1, 4), (1, 2), (32, 18), (32, 20), (0, 0), (0, 0), (32, 22), (32, 24), (32, 34), (32, 36), // F32..Q8_1
    (256, 84), (256, 110), (256, 144), (256, 176), (256, 210), (256, 292), // Q2_K..Q8_K
    (256, 66), (256, 74), (256, 98), (256, 50), (32, 18), (256, 110), (256, 82), (256, 136), // IQ2_XXS..IQ4_XS
    (1, 1), (1, 2), (1, 4), (1, 8), (1, 8), (256, 56), (1, 2), // I8, I16, I32, I64, F64, IQ1_M, BF16
    (0, 0), (0, 0), (0, 0), (256, 54), (256, 66), (0, 0), (0, 0), (0, 0), // removed, TQ1_0, TQ2_0, removed
    (32, 17), (64, 36), (128, 18), (64, 18), (1, 1), (1, 1), // MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3, F8_E5M2
];

/// Byte size of a GGUF scalar value type, `None` for strings and arrays.
fn gguf_scalar_size(ty: u32) -> Result<Option<u64>, String> {
    Ok(match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        8 | 9 => None,
        _ => return Err(format!("unknown GGUF value type {ty}")),
    })
}

fn gguf_string(r: &mut Reader, cap: u64) -> Result<Vec<u8>, String> {
    let n = r.u64()?;
    r.bytes(n, cap)
}

fn gguf_skip_string(r: &mut Reader) -> Result<(), String> {
    let n = r.u64()?;
    r.skip(n)
}

fn gguf(r: &mut Reader, head: &[u8]) -> Result<(), String> {
    if head.len() < 8 || &head[..4] != b"GGUF" {
        return Err("no GGUF magic".into());
    }
    let version = u32::from_le_bytes(head[4..8].try_into().unwrap());
    if version != 2 && version != 3 {
        return Err(format!("GGUF version {version} (only 2 and 3)"));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    // Smallest possible entries: a key/name length, a type and a value or dims, type and offset.
    if n_kv > r.remaining() / 13 || n_tensors > r.remaining() / 32 {
        return Err(format!("{n_tensors} tensors and {n_kv} values can't fit the file"));
    }
    let mut alignment: u64 = 32;
    let mut keys = HashSet::new();
    for _ in 0..n_kv {
        let key = gguf_string(r, GGUF_MAX_KEY)?;
        let key = String::from_utf8(key).map_err(|_| "a GGUF key is not UTF-8")?;
        if key.is_empty() || !keys.insert(key.clone()) {
            return Err(format!("empty or duplicate GGUF key {key:?}"));
        }
        let ty = r.u32()?;
        if key == "general.alignment" {
            if ty != 4 {
                return Err("general.alignment is not a u32".into());
            }
            let a = u64::from(r.u32()?);
            if a == 0 || !a.is_power_of_two() {
                return Err(format!("alignment {a} is not a power of two"));
            }
            alignment = a;
        } else if ty == 9 {
            let elem = r.u32()?;
            if elem == 9 {
                return Err(format!("GGUF key {key:?} holds nested arrays"));
            }
            let count = r.u64()?;
            match gguf_scalar_size(elem)? {
                Some(size) => {
                    let total = count.checked_mul(size).ok_or_else(|| format!("GGUF array {key:?} overflows"))?;
                    r.skip(total)?;
                }
                None => {
                    if count > r.remaining() / 8 {
                        return Err(format!("GGUF string array {key:?} has {count} entries, more than fit the file"));
                    }
                    for _ in 0..count {
                        gguf_skip_string(r)?;
                    }
                }
            }
        } else {
            match gguf_scalar_size(ty)? {
                Some(size) => r.skip(size)?,
                None => gguf_skip_string(r)?,
            }
        }
        if r.pos > GGUF_MAX_METADATA {
            return Err(format!("metadata is over {GGUF_MAX_METADATA} bytes"));
        }
    }
    let mut names = HashSet::new();
    let mut tensors: Vec<(u64, u64, String)> = Vec::with_capacity(n_tensors.min(4096) as usize);
    for _ in 0..n_tensors {
        let name = String::from_utf8_lossy(&gguf_string(r, GGUF_MAX_NAME)?).into_owned();
        if !names.insert(name.clone()) {
            return Err(format!("duplicate tensor {name:?}"));
        }
        let n_dims = r.u32()?;
        if !(1..=GGML_MAX_DIMS).contains(&n_dims) {
            return Err(format!("tensor {name:?} has {n_dims} dims (1 to {GGML_MAX_DIMS})"));
        }
        let mut ne = [1u64; GGML_MAX_DIMS as usize];
        let mut elements: u64 = 1;
        for d in ne.iter_mut().take(n_dims as usize) {
            *d = r.u64()?;
            if *d == 0 || *d > i64::MAX as u64 {
                return Err(format!("tensor {name:?} has a dimension of {}", *d as i64));
            }
            elements = elements.checked_mul(*d).filter(|e| *e <= i64::MAX as u64)
                .ok_or_else(|| format!("tensor {name:?} shape overflows"))?;
        }
        let ty = r.u32()?;
        let (block, type_size) = GGML_TYPES.get(ty as usize).copied().unwrap_or((0, 0));
        if block == 0 {
            return Err(format!("tensor {name:?} has unknown ggml type {ty}"));
        }
        if ne[0] % block != 0 {
            return Err(format!("tensor {name:?} row of {} isn't a multiple of the {block}-element block", ne[0]));
        }
        // ggml_nbytes for a contiguous tensor: row size (ne0 / block * type size) times the other dims.
        let nbytes = (ne[0] / block).checked_mul(type_size)
            .and_then(|row| row.checked_mul(ne[1]))
            .and_then(|v| v.checked_mul(ne[2]))
            .and_then(|v| v.checked_mul(ne[3]))
            .filter(|v| *v <= i64::MAX as u64)
            .ok_or_else(|| format!("tensor {name:?} byte size overflows"))?;
        let offset = r.u64()?;
        if offset % alignment != 0 {
            return Err(format!("tensor {name:?} offset {offset} is not aligned to {alignment}"));
        }
        tensors.push((offset, nbytes, name));
        if r.pos > GGUF_MAX_METADATA {
            return Err(format!("metadata is over {GGUF_MAX_METADATA} bytes"));
        }
    }
    let data_start = r.pos.checked_next_multiple_of(alignment).ok_or("data offset overflows")?;
    tensors.sort_unstable();
    let mut at = 0u64;
    for (offset, nbytes, name) in tensors {
        if offset < at {
            return Err(format!("tensor {name:?} overlaps the one before it"));
        }
        let end = offset.checked_add(nbytes).ok_or_else(|| format!("tensor {name:?} end overflows"))?;
        let file_end = data_start.checked_add(end).ok_or_else(|| format!("tensor {name:?} end overflows"))?;
        if file_end > r.len {
            return Err(format!("tensor {name:?} data ends at {file_end}, past the {}-byte file", r.len));
        }
        at = end;
    }
    Ok(())
}

/// The Hunyuan3D-2 Paint weights the native painter opens in `model_dir`, in the order its loader picks
/// them (`locate_unet_file` / `locate_weight_file` in `sd_cpp_anima.patch`): the first file present wins.
pub fn hy3d_paint_weights(model_dir: &Path) -> Vec<PathBuf> {
    let first = |sub: &str, names: &[&str]| names.iter().map(|n| model_dir.join(sub).join(n)).find(|p| p.is_file());
    [
        first("unet", &["diffusion_pytorch_model.bin", "diffusion_pytorch_model-q8_0.gguf", "diffusion_pytorch_model.gguf"]),
        first("vae", &["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.bin"]),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The three GGUF components SkinTokens loads from its bundle folder (`model::load`).
pub const SKINTOKENS_FILES: [&str; 3] = ["mesh-encoder.gguf", "tokenrig.gguf", "skin-vae.gguf"];

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct Dir(PathBuf);
    impl Dir {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!("ps_model_check_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&d);
            fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let p = self.0.join(name);
            fs::write(&p, bytes).unwrap();
            p
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn st_file(header: &str, data_len: usize) -> Vec<u8> {
        let mut h = header.as_bytes().to_vec();
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend(std::iter::repeat_n(0u8, data_len));
        out
    }

    fn refused_for(dir: &Dir, name: &str, bytes: &[u8], needle: &str) {
        let p = dir.write(name, bytes);
        let err = inspect(&p).expect_err(name);
        assert!(err.contains(needle), "{name}: expected {needle:?} in {err:?}");
        assert!(check(&p).unwrap_err().starts_with(name));
    }

    #[test]
    fn safetensors_valid_and_crafted() {
        let d = Dir::new("st");
        let good = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F16","shape":[2,3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[],"data_offsets":[12,16]}}"#;
        let p = d.write("ok.safetensors", &st_file(good, 16));
        inspect(&p).unwrap();
        check(&p).unwrap();
        // A header 640 bytes long starts `80 02`, like a pickle; it is still a safetensors file.
        let pad = format!(r#"{{"__metadata__":{{"pad":"{}"}},"a":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#, "x".repeat(500));
        let mut padded = st_file(&pad, 4);
        let hlen = u64::from_le_bytes(padded[..8].try_into().unwrap()) as usize;
        padded.splice(8 + hlen - 1..8 + hlen - 1, std::iter::repeat_n(b' ', 640 - hlen));
        padded[..8].copy_from_slice(&640u64.to_le_bytes());
        assert_eq!(&padded[..2], &[0x80u8, 0x02]);
        inspect(&d.write("pad640.safetensors", &padded)).unwrap();

        let one = |t: &str| format!(r#"{{"a":{t}}}"#);
        refused_for(&d, "past.safetensors", &st_file(&one(r#"{"dtype":"U8","shape":[8],"data_offsets":[0,8]}"#), 4), "outside");
        refused_for(&d, "size.safetensors", &st_file(&one(r#"{"dtype":"F32","shape":[2],"data_offsets":[0,4]}"#), 4), "needs 8");
        refused_for(&d, "overflow.safetensors",
            &st_file(&one(r#"{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,4]}"#), 4), "overflows");
        refused_for(&d, "dtype.safetensors", &st_file(&one(r#"{"dtype":"Q9","shape":[1],"data_offsets":[0,1]}"#), 1), "unknown dtype");
        let overlap = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#;
        refused_for(&d, "overlap.safetensors", &st_file(overlap, 6), "gap or overlap");
        let gap = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}}"#;
        refused_for(&d, "gap.safetensors", &st_file(gap, 6), "gap or overlap");
        refused_for(&d, "tail.safetensors", &st_file(&one(r#"{"dtype":"U8","shape":[2],"data_offsets":[0,2]}"#), 9), "cover");
        let dup = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        refused_for(&d, "dup.safetensors", &st_file(dup, 1), "duplicate");
        refused_for(&d, "meta.safetensors", &st_file(r#"{"__metadata__":{"n":1}}"#, 0), "isn't a string");
        let mut long = 1_000_000u64.to_le_bytes().to_vec();
        long.extend_from_slice(b"{}");
        refused_for(&d, "hdrlen.safetensors", &long, "doesn't fit");
        refused_for(&d, "huge.safetensors", &u64::MAX.to_le_bytes(), "limit");
        let mut zip = b"PK\x03\x04".to_vec();
        zip.extend_from_slice(&[0u8; 60]);
        refused_for(&d, "zip.safetensors", &zip, "zip");
        refused_for(&d, "pickle.safetensors", b"\x80\x04\x95\x00\x00\x00\x00\x00", "pickle");
        refused_for(&d, "weights.ckpt", &st_file(good, 16), ".ckpt");
        refused_for(&d, "weights.bin", &st_file(good, 16), ".bin");
        refused_for(&d, "model.pt", b"\x80\x02}q\x00.", "pickle");
        refused_for(&d, "model.pth", &zip, "zip");
        assert!(check(&d.0.join("absent.safetensors")).unwrap_err().contains("missing"));
    }

    struct Gguf {
        kv: Vec<u8>,
        n_kv: u64,
        tensors: Vec<u8>,
        n_tensors: u64,
    }

    impl Gguf {
        fn new() -> Self {
            Gguf { kv: Vec::new(), n_kv: 0, tensors: Vec::new(), n_tensors: 0 }
        }
        fn str(out: &mut Vec<u8>, s: &[u8]) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s);
        }
        fn kv(mut self, key: &str, ty: u32, value: &[u8]) -> Self {
            Self::str(&mut self.kv, key.as_bytes());
            self.kv.extend_from_slice(&ty.to_le_bytes());
            self.kv.extend_from_slice(value);
            self.n_kv += 1;
            self
        }
        fn tensor(mut self, name: &str, dims: &[u64], ty: u32, offset: u64) -> Self {
            Self::str(&mut self.tensors, name.as_bytes());
            self.tensors.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                self.tensors.extend_from_slice(&d.to_le_bytes());
            }
            self.tensors.extend_from_slice(&ty.to_le_bytes());
            self.tensors.extend_from_slice(&offset.to_le_bytes());
            self.n_tensors += 1;
            self
        }
        fn build(&self, data_len: usize) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&self.n_tensors.to_le_bytes());
            out.extend_from_slice(&self.n_kv.to_le_bytes());
            out.extend_from_slice(&self.kv);
            out.extend_from_slice(&self.tensors);
            while out.len() % 32 != 0 {
                out.push(0);
            }
            out.extend(std::iter::repeat_n(0u8, data_len));
            out
        }
    }

    fn str_value(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    fn str_array(items: &[&str]) -> Vec<u8> {
        let mut v = 8u32.to_le_bytes().to_vec();
        v.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            v.extend_from_slice(&str_value(s));
        }
        v
    }

    #[test]
    fn gguf_valid_and_crafted() {
        let d = Dir::new("gguf");
        let base = || Gguf::new()
            .kv("general.architecture", 8, &str_value("test"))
            .kv("tokenizer.tokens", 9, &str_array(&["a", "bc"]))
            .kv("general.alignment", 4, &32u32.to_le_bytes());
        // F32 [4, 2] = 32 bytes at 0; Q8_0 [64] = 2 blocks * 34 = 68 bytes at 32.
        let good = base().tensor("w", &[4, 2], 0, 0).tensor("q", &[64], 8, 32);
        inspect(&d.write("ok.gguf", &good.build(100))).unwrap();

        refused_for(&d, "past.gguf", &good.build(99), "past the");
        refused_for(&d, "dims5.gguf", &base().tensor("w", &[1, 1, 1, 1, 1], 0, 0).build(4), "5 dims");
        refused_for(&d, "dims0.gguf", &base().tensor("w", &[], 0, 0).build(4), "0 dims");
        refused_for(&d, "zero.gguf", &base().tensor("w", &[0], 0, 0).build(4), "dimension of 0");
        refused_for(&d, "overflow.gguf", &base().tensor("w", &[1 << 40, 1 << 40], 0, 0).build(4), "overflows");
        refused_for(&d, "nbytes.gguf", &base().tensor("w", &[1 << 61], 0, 0).build(4), "overflows");
        refused_for(&d, "type.gguf", &base().tensor("w", &[4], 4, 0).build(16), "unknown ggml type");
        refused_for(&d, "type99.gguf", &base().tensor("w", &[4], 99, 0).build(16), "unknown ggml type");
        refused_for(&d, "block.gguf", &base().tensor("w", &[33], 8, 0).build(68), "block");
        refused_for(&d, "overlap.gguf", &base().tensor("a", &[16], 0, 0).tensor("b", &[16], 0, 32).build(128), "overlaps");
        refused_for(&d, "unaligned.gguf", &base().tensor("a", &[4], 0, 16).build(64), "not aligned");
        refused_for(&d, "dupname.gguf", &base().tensor("a", &[4], 0, 0).tensor("a", &[4], 0, 32).build(64), "duplicate tensor");
        let align3 = Gguf::new().kv("general.alignment", 4, &3u32.to_le_bytes());
        refused_for(&d, "align.gguf", &align3.build(0), "power of two");
        let mut huge_str = 0x7fff_ffff_ffffu64.to_le_bytes().to_vec();
        huge_str.extend_from_slice(b"x");
        refused_for(&d, "string.gguf", &Gguf::new().kv("k", 8, &huge_str).build(0), "past the end");
        let mut huge_arr = 6u32.to_le_bytes().to_vec();
        huge_arr.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
        refused_for(&d, "array.gguf", &Gguf::new().kv("k", 9, &huge_arr).build(0), "overflows");
        let mut many_strs = 8u32.to_le_bytes().to_vec();
        many_strs.extend_from_slice(&(1u64 << 40).to_le_bytes());
        refused_for(&d, "strarray.gguf", &Gguf::new().kv("k", 9, &many_strs).build(0), "more than fit");
        let mut nested = 9u32.to_le_bytes().to_vec();
        nested.extend_from_slice(&1u64.to_le_bytes());
        refused_for(&d, "nested.gguf", &Gguf::new().kv("k", 9, &nested).build(0), "nested");
        refused_for(&d, "kvtype.gguf", &Gguf::new().kv("k", 13, &[0]).build(0), "unknown GGUF value type");
        refused_for(&d, "dupkey.gguf", &Gguf::new().kv("k", 0, &[1]).kv("k", 0, &[1]).build(0), "duplicate GGUF key");
        let mut counts = b"GGUF".to_vec();
        counts.extend_from_slice(&3u32.to_le_bytes());
        counts.extend_from_slice(&u64::MAX.to_le_bytes());
        counts.extend_from_slice(&0u64.to_le_bytes());
        refused_for(&d, "counts.gguf", &counts, "can't fit");
        let mut v1 = good.build(100);
        v1[4] = 1;
        refused_for(&d, "v1.gguf", &v1, "version 1");
        refused_for(&d, "magic.gguf", &st_file("{}", 0), "no GGUF magic");
        refused_for(&d, "pickle.gguf", b"\x80\x05\x95\x00\x00\x00\x00\x00", "pickle");
    }

    #[test]
    fn every_part_of_a_split_gguf_is_checked() {
        let d = Dir::new("split");
        let one = d.0.join("lm-00001-of-00003.gguf");
        let parts: Vec<_> = gguf_parts(&one).iter().map(|p| file_name(p)).collect();
        assert_eq!(parts, ["lm-00001-of-00003.gguf", "lm-00002-of-00003.gguf", "lm-00003-of-00003.gguf"]);
        assert_eq!(gguf_parts(&d.0.join("lm.gguf")), [d.0.join("lm.gguf")]);
        assert_eq!(gguf_parts(&d.0.join("lm-1-of-3.gguf")), [d.0.join("lm-1-of-3.gguf")]);
        assert_eq!(gguf_parts(&d.0.join("lm-00001-of-00000.gguf")).len(), 1);
    }

    #[test]
    fn hy3d_paint_picks_pickle_unet_first_and_refuses_it() {
        let d = Dir::new("paint");
        fs::create_dir_all(d.0.join("unet")).unwrap();
        fs::create_dir_all(d.0.join("vae")).unwrap();
        d.write("unet/diffusion_pytorch_model-q8_0.gguf", b"GGUF");
        d.write("vae/diffusion_pytorch_model.fp16.safetensors", b"x");
        let names: Vec<_> = hy3d_paint_weights(&d.0).iter().map(|p| file_name(p)).collect();
        assert_eq!(names, ["diffusion_pytorch_model-q8_0.gguf", "diffusion_pytorch_model.fp16.safetensors"]);
        let bin = d.write("unet/diffusion_pytorch_model.bin", b"\x80\x02}q\x00.");
        assert_eq!(hy3d_paint_weights(&d.0)[0], bin);
        assert!(check(&bin).unwrap_err().starts_with("diffusion_pytorch_model.bin is damaged"));
    }

    /// Read-only pass over a real models folder: `POLYSPRITE_MODEL_CHECK_DIR=<models>`; timings go to
    /// `POLYSPRITE_MODEL_CHECK_REPORT` when set. Without the variable this test does nothing.
    #[test]
    fn model_check_real_files() {
        let Some(root) = std::env::var_os("POLYSPRITE_MODEL_CHECK_DIR") else { return };
        let mut files = Vec::new();
        let mut stack = vec![PathBuf::from(root)];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if matches!(p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(),
                    Some("safetensors" | "gguf" | "ckpt" | "pt" | "pth" | "bin")) {
                    files.push(p);
                }
            }
        }
        files.sort();
        let mut report = String::new();
        let mut failed = Vec::new();
        for p in &files {
            let t0 = Instant::now();
            let result = inspect(p);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mb = fs::metadata(p).unwrap().len() as f64 / 1_048_576.0;
            report.push_str(&format!("{:>9.1} MB {:>9.1} ms  {}  {}\n", mb, ms,
                if result.is_ok() { "ok" } else { "REFUSED" }, p.display()));
            if let Err(e) = result {
                report.push_str(&format!("        {e}\n"));
                failed.push(p.clone());
            }
        }
        if let Some(out) = std::env::var_os("POLYSPRITE_MODEL_CHECK_REPORT") {
            fs::write(out, &report).unwrap();
        }
        assert!(failed.is_empty(), "refused real model files:\n{report}");
    }
}
