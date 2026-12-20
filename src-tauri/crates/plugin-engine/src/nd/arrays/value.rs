use std::cmp::Ordering;

use half::f16;
use serde_json::{json, Value};

use super::{NdDtype, Result};
use NdDtype::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl Scalar {
    pub fn parse(v: &Value) -> Result<Self> {
        if let Some(v) = v.as_bool() {
            return Ok(Self::Bool(v));
        }
        if let Some(v) = v.as_i64() {
            return Ok(Self::Int(v));
        }
        if let Some(v) = v.as_f64() {
            return Ok(Self::Float(v));
        }
        if let Some(tag) = v.get("$ndNumber").and_then(Value::as_str) {
            return match tag {
                "nan" => Ok(Self::Float(f64::NAN)),
                "inf" => Ok(Self::Float(f64::INFINITY)),
                "-inf" => Ok(Self::Float(f64::NEG_INFINITY)),
                "-0" => Ok(Self::Float(-0.0)),
                tag if tag.starts_with('f') => tag[1..]
                    .parse()
                    .map(Self::Float)
                    .map_err(|_| "Invalid float.".into()),
                _ => tag
                    .parse()
                    .map(Self::Int)
                    .map_err(|_| "Integer is outside int64 range.".into()),
            };
        }
        Err("Expected a number or boolean.".into())
    }

    pub fn dtype(self) -> NdDtype {
        match self {
            Self::Bool(_) => Bool,
            Self::Int(_) => Int64,
            Self::Float(_) => Float64,
        }
    }

    pub fn integer(self) -> Result<i64> {
        match self {
            Self::Int(v) => Ok(v),
            Self::Bool(v) => Ok(i64::from(v)),
            Self::Float(_) => Err("Expected an integer.".into()),
        }
    }

    #[inline]
    pub fn float(self) -> f64 {
        match self {
            Self::Float(v) => v,
            Self::Int(v) => v as f64,
            Self::Bool(v) => u8::from(v) as f64,
        }
    }

    #[inline]
    pub fn int(self) -> i64 {
        match self {
            Self::Int(v) => v,
            Self::Bool(v) => i64::from(v),
            Self::Float(v) => v as i64,
        }
    }

    #[inline]
    pub fn truth(self) -> bool {
        match self {
            Self::Bool(v) => v,
            Self::Int(v) => v != 0,
            Self::Float(v) => v != 0.0,
        }
    }

    #[inline]
    pub fn nan(self) -> bool {
        matches!(self, Self::Float(v) if v.is_nan())
    }

    pub fn json(self, number: bool) -> Value {
        match self {
            Self::Bool(v) => json!(v),
            Self::Int(v) if !number && v.unsigned_abs() > (1 << 53) - 1 => {
                json!({ "$ndNumber": v.to_string() })
            }
            Self::Int(v) => json!(v),
            Self::Float(v) if v.is_nan() => json!({ "$ndNumber": "nan" }),
            Self::Float(v) if v == f64::INFINITY => json!({ "$ndNumber": "inf" }),
            Self::Float(v) if v == f64::NEG_INFINITY => json!({ "$ndNumber": "-inf" }),
            Self::Float(v) if v == 0.0 && v.is_sign_negative() => json!({ "$ndNumber": "-0" }),
            Self::Float(v) => json!(v),
        }
    }

    #[inline]
    pub fn cast(self, dtype: NdDtype) -> Self {
        let int = || match self {
            Self::Float(x) => match dtype {
                Int64 => {
                    if (-9223372036854775808.0..9223372036854775808.0).contains(&x) {
                        x as i64
                    } else {
                        i64::MIN
                    }
                }
                Int32 => {
                    if (-2147483649.0..2147483648.0).contains(&x) {
                        x as i64
                    } else {
                        i32::MIN as i64
                    }
                }
                Uint32 => {
                    if (-9223372036854775808.0..9223372036854775808.0).contains(&x) {
                        x as i64
                    } else {
                        0
                    }
                }
                _ => {
                    if (-2147483649.0..2147483648.0).contains(&x) {
                        x as i64
                    } else {
                        0
                    }
                }
            },
            _ => self.int(),
        };
        match dtype {
            Bool => Self::Bool(self.truth()),
            Uint8 => Self::Int(int() as u8 as i64),
            Int8 => Self::Int(int() as i8 as i64),
            Uint16 => Self::Int(int() as u16 as i64),
            Int16 => Self::Int(int() as i16 as i64),
            Uint32 => Self::Int(int() as u32 as i64),
            Int32 => Self::Int(int() as i32 as i64),
            Int64 => Self::Int(int()),
            Float16 => Self::Float(f16::from_f64(self.float()).to_f64()),
            Float32 => Self::Float(match self {
                Self::Int(v) => v as f32,
                _ => self.float() as f32,
            } as f64),
            Float64 => Self::Float(self.float()),
        }
    }

    pub fn checked(self, dtype: NdDtype) -> Result<Self> {
        if let (Self::Int(v), Some((min, max))) = (self, bounds(dtype)) {
            if v < min || v > max {
                return Err(format!(
                    "Integer {v} is out of bounds for {}.",
                    dtype.as_str()
                ));
            }
        }
        Ok(self.cast(dtype))
    }

    #[inline]
    pub fn read(dtype: NdDtype, data: &[u8], pos: usize) -> Self {
        let bytes = &data[pos * dtype.item_size()..];
        macro_rules! read {
            ($t:ty) => {
                <$t>::from_le_bytes(bytes[..std::mem::size_of::<$t>()].try_into().unwrap())
            };
        }
        match dtype {
            Bool => Self::Bool(bytes[0] != 0),
            Uint8 => Self::Int(bytes[0] as i64),
            Int8 => Self::Int(bytes[0] as i8 as i64),
            Uint16 => Self::Int(read!(u16) as i64),
            Int16 => Self::Int(read!(i16) as i64),
            Uint32 => Self::Int(read!(u32) as i64),
            Int32 => Self::Int(read!(i32) as i64),
            Int64 => Self::Int(read!(i64)),
            Float16 => Self::Float(f16::from_bits(read!(u16)).to_f64()),
            Float32 => Self::Float(read!(f32) as f64),
            Float64 => Self::Float(read!(f64)),
        }
    }

    #[inline]
    pub fn bytes(self, dtype: NdDtype) -> [u8; 8] {
        let v = self.cast(dtype);
        match dtype {
            Bool => u64::from(v.truth()).to_le_bytes(),
            Float16 => u64::from(f16::from_f64(v.float()).to_bits()).to_le_bytes(),
            Float32 => u64::from((v.float() as f32).to_bits()).to_le_bytes(),
            Float64 => v.float().to_le_bytes(),
            _ => v.int().to_le_bytes(),
        }
    }

    #[inline]
    pub fn push(self, dtype: NdDtype, data: &mut Vec<u8>) {
        data.extend_from_slice(&self.bytes(dtype)[..dtype.item_size()]);
    }

    pub fn partial(self, other: Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Float(a), b) => {
                if let Self::Int(b) = b {
                    return float_int_cmp(a, b);
                }
                a.partial_cmp(&b.float())
            }
            (a, Self::Float(_)) => other.partial(a).map(Ordering::reverse),
            (a, b) => Some(a.int().cmp(&b.int())),
        }
    }

    pub fn order(self, other: Self) -> Ordering {
        self.partial(other)
            .unwrap_or_else(|| self.nan().cmp(&other.nan()))
    }
}

fn float_int_cmp(a: f64, b: i64) -> Option<Ordering> {
    if a.is_nan() {
        return None;
    }
    if a >= 9223372036854775808.0 {
        return Some(Ordering::Greater);
    }
    if a < -9223372036854775808.0 {
        return Some(Ordering::Less);
    }
    Some(
        (a as i64)
            .cmp(&b)
            .then_with(|| a.fract().partial_cmp(&0.0).unwrap()),
    )
}

pub(super) fn bounds(dtype: NdDtype) -> Option<(i64, i64)> {
    Some(match dtype {
        Uint8 => (0, u8::MAX as i64),
        Int8 => (i8::MIN as i64, i8::MAX as i64),
        Uint16 => (0, u16::MAX as i64),
        Int16 => (i16::MIN as i64, i16::MAX as i64),
        Uint32 => (0, u32::MAX as i64),
        Int32 => (i32::MIN as i64, i32::MAX as i64),
        Int64 => (i64::MIN, i64::MAX),
        _ => return None,
    })
}

pub(super) fn dtype(value: &Value, default: NdDtype) -> Result<NdDtype> {
    let value = if value.is_object() {
        value.get("dtype").unwrap_or(&Value::Null)
    } else {
        value
    };
    if value.is_null() {
        return Ok(default);
    }
    let name = value.as_str().ok_or("Expected a dtype string.")?;
    NdDtype::parse(name).ok_or_else(|| format!("Unsupported ctx.nd dtype '{name}'. Use bool, an integer dtype, or float16, float32 or float64."))
}

pub(super) fn is_float(dtype: NdDtype) -> bool {
    matches!(dtype, Float16 | Float32 | Float64)
}

fn kind(dtype: NdDtype) -> u8 {
    if is_float(dtype) {
        2
    } else if dtype == Bool {
        0
    } else {
        1
    }
}

pub(super) fn promote(a: NdDtype, b: NdDtype) -> NdDtype {
    if a == b || b == Bool {
        return a;
    }
    if a == Bool {
        return b;
    }
    if is_float(a) || is_float(b) {
        let (float, other) = if is_float(a) { (a, b) } else { (b, a) };
        let required = floating(other);
        return if float.item_size() >= required.item_size() {
            float
        } else {
            required
        };
    }
    let (amin, amax) = bounds(a).unwrap();
    let (bmin, bmax) = bounds(b).unwrap();
    [Uint8, Int8, Uint16, Int16, Uint32, Int32, Int64]
        .into_iter()
        .find(|&ty| {
            let (min, max) = bounds(ty).unwrap();
            min <= amin.min(bmin) && max >= amax.max(bmax)
        })
        .unwrap()
}

pub(super) fn promote_weak(a: NdDtype, aw: bool, b: NdDtype, bw: bool) -> NdDtype {
    if aw != bw {
        let (strong, weak) = if aw { (b, a) } else { (a, b) };
        if kind(strong) >= kind(weak) {
            return strong;
        }
        return weak;
    }
    promote(a, b)
}

pub(super) fn floating(ty: NdDtype) -> NdDtype {
    match ty {
        Bool | Uint8 | Int8 | Float16 => Float16,
        Uint16 | Int16 | Float32 => Float32,
        _ => Float64,
    }
}

pub(super) fn signed_axis(axis: &Value, rank: usize) -> Result<usize> {
    if axis.is_boolean() {
        return Err("Axis must be an integer.".into());
    }
    let i = Scalar::parse(axis)?.integer()?;
    if i >= rank as i64 || i < -(rank as i64) {
        return Err(format!(
            "Axis {i} is out of bounds for an array of rank {rank}."
        ));
    }
    Ok(i.rem_euclid(rank as i64) as usize)
}

pub(super) fn check_cast(from: NdDtype, to: NdDtype, options: &Value, default: &str) -> Result<()> {
    let rule = options
        .get("casting")
        .and_then(Value::as_str)
        .unwrap_or(default);
    let safe = from == to || promote(from, to) == to;
    let group = |ty| match ty {
        Bool => 0,
        Uint8 | Uint16 | Uint32 => 1,
        Int8 | Int16 | Int32 | Int64 => 2,
        _ => 3,
    };
    let ok = match rule {
        "no" | "equiv" => from == to,
        "safe" => safe,
        "same_kind" => safe || group(from) <= group(to),
        "unsafe" => true,
        _ => return Err(format!("Unknown casting rule '{rule}'.")),
    };
    if !ok {
        return Err(format!(
            "Cannot cast {} to {} with rule '{rule}'.",
            from.as_str(),
            to.as_str()
        ));
    }
    Ok(())
}
