//! Native accelerators for specific plugin ONNX models (`third_party/sd_accel`, built into sd.cpp's library).
//!
//! A plugin runs its model with `ctx.onnx.run` as usual. When the file is one listed here (by size and sha256)
//! and the request may use the GPU, the worker runs the native version built for that file instead of ONNX
//! Runtime: same inputs, same outputs, faster. The weights come from the same checked file, handed over once per
//! use as "<consumer node>:<input index>". A model this list doesn't know, or whose accelerator fails to load or
//! run, stays on ONNX Runtime while the worker lives. One accelerator = one line here and one in
//! `third_party/sd_accel/registry.cpp`. `POLYSPRITE_ACCEL=0` turns them all off.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use base64::Engine as _;
use sha2::{Digest, Sha256};

use super::onnx_plugin::{next_pb_field, read_varint, OnnxModel, PbField, TensorJson, MAX_TENSOR_BYTES};

struct Known {
    id: &'static str,
    size: u64,
    sha256: &'static str,
}

const KNOWN: &[Known] = &[
    // describe-motion: UniMate v3 velocity step, unimate/step_v3_fp16.onnx
    Known { id: "unimate_v3", size: 149_118_777, sha256: "51c6ebc5b3436ba22f9a9056139840375cb8d7b2f6fa2f747383229735326d6b" },
];

const F32: i32 = 0;
const F16: i32 = 1;
const I64: i32 = 2;
const ERR_CAP: usize = 512;

/// `polysprite_accel_tensor` (third_party/sd_accel/accel.h).
#[repr(C)]
struct CTensor {
    name: *const c_char,
    dtype: i32,
    ndim: i32,
    shape: [i64; 4],
    data: *const c_void,
}

type EmitFn = unsafe extern "C" fn(output: *const CTensor, user: *mut c_void);

extern "C" {
    fn polysprite_accel_load(id: *const c_char, weights: *const CTensor, n_weights: i32, err: *mut c_char, err_cap: usize) -> *mut c_void;
    fn polysprite_accel_run(
        accel: *mut c_void,
        inputs: *const CTensor,
        n_inputs: i32,
        emit: EmitFn,
        user: *mut c_void,
        err: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn polysprite_accel_free(accel: *mut c_void);
}

struct Loaded {
    path: PathBuf,
    handle: *mut c_void,
    runs: u32,
    native: Duration,
    total: Duration,
}

// SAFETY: the handle is only used while the LOADED lock is held.
unsafe impl Send for Loaded {}

/// One accelerator at a time: it holds GPU memory, like a cached ONNX session.
static LOADED: Mutex<Option<Loaded>> = Mutex::new(None);
/// Model files (path, size) that run on ONNX Runtime: no accelerator matches, or the one that does failed.
static PASS: Mutex<Vec<(PathBuf, u64)>> = Mutex::new(Vec::new());

fn enabled(device: &str) -> bool {
    let off = |key: &str, val: &str| std::env::var(key).map(|v| v.trim() == val).unwrap_or(false);
    !off("POLYSPRITE_ACCEL", "0")
        && !off("CUDA_VISIBLE_DEVICES", "-1")
        && matches!(device.trim().to_ascii_lowercase().as_str(), "" | "auto" | "gpu")
}

fn model_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn err_text(buf: &[c_char]) -> String {
    // SAFETY: the C side writes a NUL-terminated string into the buffer (it starts zeroed and has ERR_CAP bytes).
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

/// Run a plugin model natively if an accelerator is built for it. `None`: use ONNX Runtime.
pub fn run(canon_path: &Path, device: &str, inputs: &HashMap<String, TensorJson>) -> Option<serde_json::Value> {
    if !enabled(device) {
        return None;
    }
    let size = std::fs::metadata(canon_path).ok()?.len();
    let key = (canon_path.to_path_buf(), size);
    if PASS.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
        return None;
    }
    let pass = |why: Option<String>| {
        if let Some(why) = why {
            eprintln!("[ACCEL] {} stays on ONNX Runtime: {}", model_name(canon_path), why);
        }
        PASS.lock().unwrap_or_else(|e| e.into_inner()).push(key.clone());
    };

    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if loaded.as_ref().map_or(true, |l| l.path != canon_path) {
        if !KNOWN.iter().any(|k| k.size == size) {
            pass(None);
            return None;
        }
        match load(canon_path) {
            Ok(Some(handle)) => {
                if let Some(old) = loaded.take() {
                    // SAFETY: a handle from polysprite_accel_load, freed once.
                    unsafe { polysprite_accel_free(old.handle) };
                }
                *loaded = Some(Loaded {
                    path: canon_path.to_path_buf(),
                    handle,
                    runs: 0,
                    native: Duration::ZERO,
                    total: Duration::ZERO,
                });
            }
            Ok(None) => {
                pass(None);
                return None;
            }
            Err(e) => {
                pass(Some(e));
                return None;
            }
        }
    }
    let handle = loaded.as_ref()?.handle;
    let started = Instant::now();
    let mut native = Duration::ZERO;
    match run_loaded(handle, inputs, &mut native) {
        Ok(out) => {
            // Every 20 runs: the native graph's time, and the rest of the call (decoding inputs, encoding outputs).
            if let Some(l) = loaded.as_mut() {
                l.runs += 1;
                l.native += native;
                l.total += started.elapsed();
                if l.runs % 20 == 0 {
                    let each = |d: Duration| d.as_secs_f64() * 1000.0 / f64::from(l.runs);
                    eprintln!(
                        "[ACCEL] {}: {} runs, {:.0} ms native + {:.0} ms in and out each",
                        model_name(&l.path),
                        l.runs,
                        each(l.native),
                        each(l.total) - each(l.native)
                    );
                }
            }
            out
        }
        Err(e) => {
            if let Some(l) = loaded.take() {
                // SAFETY: as above.
                unsafe { polysprite_accel_free(l.handle) };
            }
            pass(Some(e));
            None
        }
    }
}

/// Free the loaded accelerator. Returns whether one was loaded.
pub fn unload() -> bool {
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    match loaded.take() {
        Some(l) => {
            // SAFETY: a handle from polysprite_accel_load, freed once.
            unsafe { polysprite_accel_free(l.handle) };
            true
        }
        None => false,
    }
}

pub fn loaded() -> bool {
    LOADED.try_lock().map(|g| g.is_some()).unwrap_or(true)
}

/// Load the accelerator for a model file, if its bytes are a known model. `Ok(None)`: not one we know.
fn load(path: &Path) -> Result<Option<*mut c_void>, String> {
    let t = std::time::Instant::now();
    let model = OnnxModel::read(path)?;
    if !model.sidecars.is_empty() {
        return Ok(None);
    }
    let digest: String = Sha256::digest(&*model.bytes).iter().map(|b| format!("{:02x}", b)).collect();
    let Some(known) = KNOWN.iter().find(|k| k.sha256 == digest) else {
        return Ok(None);
    };
    let weights = node_weights(&model.bytes)?;
    let tensors: Vec<CTensor> = weights.iter().map(Weight::as_c).collect();
    let id = CString::new(known.id).map_err(|e| e.to_string())?;
    let mut err = vec![0 as c_char; ERR_CAP];
    // SAFETY: every tensor points into `weights` (names and data), which outlives the call; err has ERR_CAP bytes.
    let handle = unsafe {
        polysprite_accel_load(id.as_ptr(), tensors.as_ptr(), tensors.len() as i32, err.as_mut_ptr(), ERR_CAP)
    };
    if handle.is_null() {
        return Err(err_text(&err));
    }
    eprintln!("[ACCEL] {} runs natively ({}), loaded in {:.0} ms", model_name(path), known.id, t.elapsed().as_secs_f64() * 1e3);
    Ok(Some(handle))
}

struct Weight<'a> {
    key: CString,
    dtype: i32,
    dims: Vec<i64>,
    data: Cow<'a, [u8]>,
}

impl Weight<'_> {
    fn as_c(&self) -> CTensor {
        let mut shape = [1i64; 4];
        shape[..self.dims.len()].copy_from_slice(&self.dims);
        CTensor {
            name: self.key.as_ptr(),
            dtype: self.dtype,
            ndim: self.dims.len() as i32,
            shape,
            data: self.data.as_ptr().cast(),
        }
    }
}

struct Init<'a> {
    dtype: i32,
    dims: Vec<i64>,
    data: Cow<'a, [u8]>,
}

fn packed_varints(buf: &[u8]) -> Result<Vec<u64>, String> {
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < buf.len() {
        out.push(read_varint(buf, &mut pos)?);
    }
    Ok(out)
}

/// An initializer the accelerators can use (float32, float16 or int64, up to 4 dims, data in the file), else None.
fn parse_initializer(buf: &[u8]) -> Result<Option<(&str, Init<'_>)>, String> {
    let mut pos = 0;
    let (mut name, mut data_type, mut dims) = ("", 0u64, Vec::new());
    let (mut raw, mut floats, mut ints) = (None, None, None);
    while let Some((field, value)) = next_pb_field(buf, &mut pos)? {
        match (field, value) {
            (1, PbField::Varint(v)) => dims.push(v as i64),
            (1, PbField::Bytes(b)) => dims.extend(packed_varints(b)?.into_iter().map(|v| v as i64)),
            (2, PbField::Varint(v)) => data_type = v,
            (8, PbField::Bytes(b)) => name = std::str::from_utf8(b).map_err(|_| "invalid initializer name")?,
            (9, PbField::Bytes(b)) => raw = Some(b),
            (4, PbField::Bytes(b)) => floats = Some(b),
            (5 | 7, PbField::Bytes(b)) => ints = Some(packed_varints(b)?),
            (14, PbField::Varint(1)) => return Ok(None),
            _ => {}
        }
    }
    let (dtype, esize) = match data_type {
        1 => (F32, 4),
        10 => (F16, 2),
        7 => (I64, 8),
        _ => return Ok(None),
    };
    let data: Cow<[u8]> = match (raw, floats, ints) {
        (Some(b), _, _) => Cow::Borrowed(b),
        (None, Some(b), _) if dtype == F32 => Cow::Borrowed(b),
        (None, None, Some(v)) if dtype == I64 => Cow::Owned(v.iter().flat_map(|x| (*x as i64).to_le_bytes()).collect()),
        (None, None, Some(v)) if dtype == F16 => Cow::Owned(v.iter().flat_map(|x| (*x as u16).to_le_bytes()).collect()),
        _ => return Ok(None),
    };
    let elems = dims.iter().try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|d| acc.checked_mul(d)));
    if name.is_empty() || dims.len() > 4 || elems.and_then(|n| n.checked_mul(esize)) != Some(data.len()) {
        return Ok(None);
    }
    Ok(Some((name, Init { dtype, dims, data })))
}

/// Every initializer, once per node input that reads it, keyed "<node name>:<input index>".
fn node_weights(model: &[u8]) -> Result<Vec<Weight<'_>>, String> {
    let mut pos = 0;
    let mut graph = None;
    while let Some((field, value)) = next_pb_field(model, &mut pos)? {
        if let (7, PbField::Bytes(g)) = (field, value) {
            graph = Some(g);
        }
    }
    let graph = graph.ok_or("ONNX model has no graph")?;
    let mut inits: HashMap<&str, Init> = HashMap::new();
    let mut nodes = Vec::new();
    pos = 0;
    while let Some((field, value)) = next_pb_field(graph, &mut pos)? {
        match (field, value) {
            (1, PbField::Bytes(n)) => nodes.push(n),
            (5, PbField::Bytes(t)) => {
                if let Some((name, init)) = parse_initializer(t)? {
                    inits.insert(name, init);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for node in nodes {
        let (mut name, mut inputs) = ("", Vec::new());
        let mut p = 0;
        while let Some((field, value)) = next_pb_field(node, &mut p)? {
            match (field, value) {
                (1, PbField::Bytes(b)) => inputs.push(std::str::from_utf8(b).map_err(|_| "invalid node input")?),
                (3, PbField::Bytes(b)) => name = std::str::from_utf8(b).map_err(|_| "invalid node name")?,
                _ => {}
            }
        }
        if name.is_empty() {
            continue;
        }
        for (i, input) in inputs.iter().enumerate() {
            if let Some(init) = inits.get(input) {
                out.push(Weight {
                    key: CString::new(format!("{}:{}", name, i)).map_err(|e| e.to_string())?,
                    dtype: init.dtype,
                    dims: init.dims.clone(),
                    data: match &init.data {
                        Cow::Borrowed(b) => Cow::Borrowed(*b),
                        Cow::Owned(v) => Cow::Owned(v.clone()),
                    },
                });
            }
        }
    }
    Ok(out)
}

struct Output {
    name: String,
    dtype: i32,
    shape: Vec<i64>,
    bytes: Vec<u8>,
}

unsafe extern "C" fn collect_output(t: *const CTensor, user: *mut c_void) {
    // SAFETY: called by polysprite_accel_run with a valid tensor and the Vec<Output> passed as `user`.
    let (t, outs) = unsafe { (&*t, &mut *user.cast::<Vec<Output>>()) };
    let ndim = t.ndim.clamp(0, 4) as usize;
    let shape = t.shape[..ndim].to_vec();
    let esize = match t.dtype {
        F16 => 2,
        I64 => 8,
        _ => 4,
    };
    let n = shape.iter().map(|&d| d.max(0) as usize).product::<usize>() * esize;
    // SAFETY: the tensor's data holds `n` bytes for the call.
    let bytes = unsafe { std::slice::from_raw_parts(t.data.cast::<u8>(), n) }.to_vec();
    let name = if t.name.is_null() { String::new() } else { unsafe { CStr::from_ptr(t.name) }.to_string_lossy().into_owned() };
    outs.push(Output { name, dtype: t.dtype, shape, bytes });
}

/// `Ok(None)`: inputs the accelerator can't take as they are (ONNX Runtime runs them and reports any error).
fn run_loaded(
    handle: *mut c_void,
    inputs: &HashMap<String, TensorJson>,
    native: &mut Duration,
) -> Result<Option<serde_json::Value>, String> {
    let mut names = Vec::with_capacity(inputs.len());
    let mut bufs = Vec::with_capacity(inputs.len());
    let mut total = 0usize;
    for (name, tj) in inputs {
        let (dtype, esize) = match tj.dtype.trim().to_ascii_lowercase().as_str() {
            "float32" => (F32, 4usize),
            "float16" => (F16, 2),
            "int64" => (I64, 8),
            _ => return Ok(None),
        };
        let Some(bytes) = (tj.shape.len() <= 4)
            .then(|| tj.shape.iter().try_fold(esize, |acc, &d| acc.checked_mul(d)))
            .flatten()
        else {
            return Ok(None);
        };
        total = total.saturating_add(bytes);
        let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(tj.data_b64.trim()) else {
            return Ok(None);
        };
        if total > MAX_TENSOR_BYTES || raw.len() != bytes {
            return Ok(None);
        }
        let Ok(cname) = CString::new(name.as_str()) else { return Ok(None) };
        names.push(cname);
        bufs.push((dtype, tj.shape.iter().map(|&d| d as i64).collect::<Vec<_>>(), raw));
    }
    let tensors: Vec<CTensor> = names
        .iter()
        .zip(&bufs)
        .map(|(n, (dtype, dims, raw))| {
            let mut shape = [1i64; 4];
            shape[..dims.len()].copy_from_slice(dims);
            CTensor { name: n.as_ptr(), dtype: *dtype, ndim: dims.len() as i32, shape, data: raw.as_ptr().cast() }
        })
        .collect();
    let mut outs: Vec<Output> = Vec::new();
    let mut err = vec![0 as c_char; ERR_CAP];
    let started = Instant::now();
    // SAFETY: the tensors point into `names` and `bufs`, alive for the call; `outs` is the Vec collect_output expects.
    let rc = unsafe {
        polysprite_accel_run(
            handle,
            tensors.as_ptr(),
            tensors.len() as i32,
            collect_output,
            (&mut outs as *mut Vec<Output>).cast(),
            err.as_mut_ptr(),
            ERR_CAP,
        )
    };
    *native = started.elapsed();
    if rc != 0 {
        return Err(err_text(&err));
    }
    let mut map = serde_json::Map::new();
    for o in outs {
        let dtype = match o.dtype {
            F16 => "float16",
            I64 => "int64",
            _ => "float32",
        };
        map.insert(
            o.name,
            serde_json::json!({
                "dtype": dtype,
                "shape": o.shape,
                "data_b64": base64::engine::general_purpose::STANDARD.encode(&o.bytes),
            }),
        );
    }
    Ok(Some(serde_json::json!({ "outputs": map })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(num: u32, wire: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![((num << 3) | wire as u32) as u8];
        if wire == 2 {
            out.push(payload.len() as u8);
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn weights_are_keyed_by_consumer_node_and_input() {
        // initializer "w": float32 [2] raw (1.0, 2.0); node "/m/lin/MatMul" reads (x, w); node "/m/Add" reads (w, w)
        let raw: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let init = [field(1, 0, &[2]), field(2, 0, &[1]), field(8, 2, b"w"), field(9, 2, &raw)].concat();
        let node_a = [field(1, 2, b"x"), field(1, 2, b"w"), field(3, 2, b"/m/lin/MatMul")].concat();
        let node_b = [field(1, 2, b"w"), field(1, 2, b"w"), field(3, 2, b"/m/Add")].concat();
        let graph = [field(1, 2, &node_a), field(1, 2, &node_b), field(5, 2, &init)].concat();
        let model = field(7, 2, &graph);
        let w = node_weights(&model).unwrap();
        let keys: Vec<_> = w.iter().map(|w| w.key.to_str().unwrap().to_string()).collect();
        assert_eq!(keys, ["/m/lin/MatMul:1", "/m/Add:0", "/m/Add:1"]);
        assert_eq!(w[0].dims, [2]);
        assert_eq!(&w[0].data[..], &raw[..]);
    }

    #[test]
    fn size_mismatch_and_external_data_are_skipped() {
        let short = [field(1, 0, &[3]), field(2, 0, &[1]), field(8, 2, b"w"), field(9, 2, &[0u8; 8])].concat();
        assert!(parse_initializer(&short).unwrap().is_none());
        let external = [field(1, 0, &[2]), field(2, 0, &[1]), field(8, 2, b"w"), field(14, 0, &[1])].concat();
        assert!(parse_initializer(&external).unwrap().is_none());
    }
}
