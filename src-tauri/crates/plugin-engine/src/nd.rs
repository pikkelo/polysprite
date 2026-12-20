//! Binary `$nd` typed-array descriptors crossing the plugin engine boundary.
//!
//! Wire format:
//! `{"$nd": {"dtype": "<dtype>", "shape": [d0, d1, ...]}, "data": {"$buf": <index>}}`
//!
//! Little-endian contiguous raw bytes in [`Buffers`]. Supports all 11 dtypes required by
//! CPU kernels, image/mesh ops, and ONNX runtime tensors:
//! `uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`, `int64`, `float16`, `float32`,
//! `float64`, and `bool`.

use serde_json::{json, Value};

use crate::Buffers;

pub(crate) mod arrays;

/// Maximum tensor rank accepted for `$nd` descriptors.
pub const MAX_ND_RANK: usize = 8;

/// All supported typed-array dtypes for binary `$nd` descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NdDtype {
    Uint8,
    Int8,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Int64,
    Float16,
    Float32,
    Float64,
    Bool,
}

/// Complete list of all 11 supported `$nd` dtypes.
pub const ALL_DTYPES: &[NdDtype] = &[
    NdDtype::Uint8,
    NdDtype::Int8,
    NdDtype::Uint16,
    NdDtype::Int16,
    NdDtype::Uint32,
    NdDtype::Int32,
    NdDtype::Int64,
    NdDtype::Float16,
    NdDtype::Float32,
    NdDtype::Float64,
    NdDtype::Bool,
];

impl NdDtype {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "uint8" => Some(Self::Uint8),
            "int8" => Some(Self::Int8),
            "uint16" => Some(Self::Uint16),
            "int16" => Some(Self::Int16),
            "uint32" => Some(Self::Uint32),
            "int32" => Some(Self::Int32),
            "int64" => Some(Self::Int64),
            "float16" => Some(Self::Float16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "bool" => Some(Self::Bool),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uint8 => "uint8",
            Self::Int8 => "int8",
            Self::Uint16 => "uint16",
            Self::Int16 => "int16",
            Self::Uint32 => "uint32",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Bool => "bool",
        }
    }

    pub const fn item_size(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 | Self::Float16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Int64 | Self::Float64 => 8,
        }
    }
}

/// Validated typed-array buffer (little-endian contiguous raw bytes + dtype + shape).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NdBuffer {
    pub dtype: NdDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Contiguous tensor data borrowed for a synchronous host call.
#[derive(Clone, Copy)]
pub struct NdView<'a> {
    pub dtype: NdDtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl NdBuffer {
    /// Expected byte length for `(dtype, shape)`, checking rank and integer overflow.
    pub fn expected_byte_len(dtype: NdDtype, shape: &[usize]) -> Result<usize, String> {
        if shape.len() > MAX_ND_RANK {
            return Err(format!("$nd shape rank {} exceeds limit ({})", shape.len(), MAX_ND_RANK));
        }
        let mut elems: usize = 1;
        for &d in shape {
            elems = elems
                .checked_mul(d)
                .ok_or_else(|| "$nd shape element count overflows".to_string())?;
        }
        elems
            .checked_mul(dtype.item_size())
            .ok_or_else(|| "$nd byte length overflows".to_string())
    }

    /// Construct a validated `NdBuffer`, ensuring `data.len() == prod(shape) * dtype.item_size()`.
    pub fn new(dtype: NdDtype, shape: Vec<usize>, data: Vec<u8>) -> Result<Self, String> {
        let expected = Self::expected_byte_len(dtype, &shape)?;
        if data.len() != expected {
            return Err(format!(
                "$nd {} {:?} expects {} bytes, got {}",
                dtype.as_str(),
                shape,
                expected,
                data.len()
            ));
        }
        Ok(Self { dtype, shape, data })
    }

    /// Append `self.data` to `buffers` and return the wire JSON descriptor
    /// `{"$nd": {"dtype": ..., "shape": [...]}, "data": {"$buf": idx}}`.
    pub fn to_wire_json(&self, buffers: &mut Buffers) -> Value {
        let idx = buffers.len();
        buffers.push(self.data.clone());
        json!({
            "$nd": {
                "dtype": self.dtype.as_str(),
                "shape": self.shape,
            },
            "data": { "$buf": idx },
        })
    }

    /// Like [`to_wire_json`](Self::to_wire_json), but moves the bytes into `buffers` instead of
    /// copying them.
    pub fn into_wire_json(self, buffers: &mut Buffers) -> Value {
        let idx = buffers.len();
        buffers.push(self.data);
        json!({
            "$nd": {
                "dtype": self.dtype.as_str(),
                "shape": self.shape,
            },
            "data": { "$buf": idx },
        })
    }

    /// Like [`from_wire_json`](Self::from_wire_json), but moves the referenced buffer out of
    /// `buffers` (leaving it empty) instead of copying it. A buffer can be taken once: a second
    /// descriptor naming the same index is refused.
    pub fn take_from_wire_json(val: &Value, buffers: &mut Buffers) -> Result<Self, String> {
        let (dtype, shape, idx) = parse_wire_header(val, buffers.len())?;
        let expected = Self::expected_byte_len(dtype, &shape)?;
        let slot = &mut buffers[idx];
        if slot.len() != expected {
            if slot.is_empty() && expected != 0 {
                return Err(format!("$nd buffer index {idx} was already used by another descriptor"));
            }
            return Err(format!(
                "$nd {} {:?} expects {} bytes, got {}",
                dtype.as_str(),
                shape,
                expected,
                slot.len()
            ));
        }
        Ok(Self { dtype, shape, data: std::mem::take(slot) })
    }

    /// Decode and validate a wire JSON descriptor `{"$nd": {"dtype", "shape"}, "data": {"$buf": idx}}`
    /// against `buffers`.
    pub fn from_wire_json(val: &Value, buffers: &[Vec<u8>]) -> Result<Self, String> {
        let (dtype, shape, idx) = parse_wire_header(val, buffers.len())?;
        Self::new(dtype, shape, buffers[idx].clone())
    }
}

/// The dtype, shape and buffer index (checked against `buffer_count`) of a wire descriptor.
fn parse_wire_header(val: &Value, buffer_count: usize) -> Result<(NdDtype, Vec<usize>, usize), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "$nd value must be an object".to_string())?;
    if obj.len() != 2 {
        return Err("$nd descriptor must contain only '$nd' and 'data'".into());
    }
    let nd = obj
        .get("$nd")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "$nd header must be an object".to_string())?;
    let dtype_str = nd
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "$nd missing string 'dtype'".to_string())?;
    let dtype = NdDtype::parse(dtype_str)
        .ok_or_else(|| format!("unsupported $nd dtype '{}'", dtype_str))?;
    let shape_arr = nd
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "$nd missing array 'shape'".to_string())?;
    if shape_arr.len() > MAX_ND_RANK {
        return Err(format!("$nd shape rank {} exceeds limit ({})", shape_arr.len(), MAX_ND_RANK));
    }
    let mut shape = Vec::with_capacity(shape_arr.len());
    for dim in shape_arr {
        let n = dim
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| "$nd shape dimensions must be non-negative integers".to_string())?;
        shape.push(n);
    }
    let data_obj = obj
        .get("data")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "$nd missing buffer reference 'data'".to_string())?;
    if data_obj.len() != 1 {
        return Err("$nd 'data' must be a {$buf: index} reference".into());
    }
    let buf_idx = data_obj
        .get("$buf")
        .and_then(|v| v.as_u64())
        .and_then(|u| usize::try_from(u).ok())
        .ok_or_else(|| "$nd 'data.$buf' must be a buffer index".to_string())?;
    if buf_idx >= buffer_count {
        return Err(format!("$nd buffer index {} out of range ({})", buf_idx, buffer_count));
    }
    Ok((dtype, shape, buf_idx))
}
