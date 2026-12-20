//! Call-owned storage and strided views for ctx.nd.

mod elementwise;
mod index;
mod linear;
mod math;
mod order;
mod reduce;
mod shape;
mod typed;
mod value;

use std::borrow::Cow;
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

use ndarray::{ArrayViewD, Axis, IxDyn, ShapeBuilder};
use serde_json::{json, Value};

use super::{NdBuffer, NdDtype, NdView};
use crate::{Buffers, Host, HostError};
use value::{dtype, Scalar};

pub(crate) const DEFAULT_BYTES: usize = 1024 * 1024 * 1024;
const MAX_ELEMENTS: usize = 128 * 1024 * 1024;
const MAX_EXPORT_BYTES: usize = 16 * 1024 * 1024;
const MAX_LIST: usize = 65_536;
const MAX_HANDLES: usize = 65_536;
pub(crate) const EXPIRED: &str =
    "This ctx.nd array belongs to an ended or different call. Convert it with .toTyped() or store it as a blob.";

type Result<T> = std::result::Result<T, String>;
type Check<'a> = &'a dyn Fn() -> Result<()>;

#[derive(Clone, Debug)]
struct Layout {
    dims: Vec<usize>,
    strides: Vec<isize>,
    offset: isize,
}

#[derive(Clone, Debug)]
struct Array {
    dtype: NdDtype,
    layout: Layout,
    storage: u64,
    readonly: bool,
}

#[derive(Clone, Copy)]
struct Input<'a> {
    dtype: NdDtype,
    layout: &'a Layout,
    data: &'a [u8],
}

impl Input<'_> {
    #[inline]
    fn read(self, i: usize) -> Scalar {
        self.at(self.layout.position(i))
    }

    #[inline]
    fn at(self, pos: usize) -> Scalar {
        Scalar::read(self.dtype, self.data, pos)
    }
}

#[derive(Default)]
struct Scope {
    arrays: HashMap<u64, Array>,
    storage: HashMap<u64, Storage>,
    rng: HashMap<u64, Random>,
    bytes: usize,
    temporary: Vec<u64>,
}

enum Storage {
    Owned(Vec<u8>),
    // The blob store already shares immutable bytes. Array handles and views remain call-owned.
    Shared(Arc<Vec<u8>>),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Shared(bytes) => bytes,
        }
    }

    fn share(&mut self) -> Arc<Vec<u8>> {
        if let Self::Owned(bytes) = self {
            *self = Self::Shared(Arc::new(std::mem::take(bytes)));
        }
        match self {
            Self::Shared(bytes) => bytes.clone(),
            Self::Owned(_) => unreachable!(),
        }
    }
}

pub(crate) struct Runtime {
    limit: usize,
    used: usize,
    next: u64,
    scopes: HashMap<u64, Scope>,
}

impl Runtime {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            used: 0,
            next: 1,
            scopes: HashMap::new(),
        }
    }

    pub fn finish(&mut self, seq: u64) {
        if let Some(scope) = self.scopes.remove(&seq) {
            self.used -= scope.bytes;
        }
    }

    fn end_temporary(&mut self, seq: u64) -> Result<Value> {
        let scope = self.scopes.get_mut(&seq).ok_or("No temporary ctx.nd scope.")?;
        let start = scope.temporary.pop().ok_or("No temporary ctx.nd scope.")?;
        scope.arrays.retain(|&id, _| id < start);
        scope.rng.retain(|&id, _| id < start);
        let mut released = 0;
        scope.storage.retain(|&id, storage| {
            if id < start {
                return true;
            }
            released += storage.bytes().len();
            false
        });
        scope.bytes -= released;
        self.used -= released;
        Ok(Value::Null)
    }

    fn budget(&self, bytes: usize) -> Result<()> {
        if bytes > self.limit - self.used {
            return Err(format!(
                "ctx.nd array memory limit exceeded ({} bytes).",
                self.limit
            ));
        }
        Ok(())
    }

    fn id(&mut self, seq: u64) -> Result<u64> {
        let scope = self.scopes.entry(seq).or_default();
        if scope.arrays.len() + scope.rng.len() >= MAX_HANDLES {
            return Err("ctx.nd handle limit exceeded.".into());
        }
        let id = self.next;
        self.next += 1;
        Ok(id)
    }

    fn get(&self, seq: u64, id: u64) -> Result<&Array> {
        self.scopes
            .get(&seq)
            .and_then(|s| s.arrays.get(&id))
            .ok_or_else(|| EXPIRED.into())
    }

    fn input<'a>(&'a self, seq: u64, array: &'a Array) -> Input<'a> {
        Input {
            dtype: array.dtype,
            layout: &array.layout,
            data: self.scopes[&seq].storage[&array.storage].bytes(),
        }
    }

    fn array_bytes_mut(&mut self, seq: u64, array: &Array, check: Check<'_>) -> Result<&mut [u8]> {
        let slot = self
            .scopes
            .get_mut(&seq)
            .unwrap()
            .storage
            .get_mut(&array.storage)
            .unwrap();
        if let Storage::Shared(bytes) = slot {
            if Arc::get_mut(bytes).is_none() {
                let mut data = reserve(bytes.len())?;
                for chunk in bytes.chunks(64 * 1024) {
                    check()?;
                    data.extend_from_slice(chunk);
                }
                *slot = Storage::Owned(data);
            }
        }
        Ok(match slot {
            Storage::Owned(bytes) => bytes,
            Storage::Shared(bytes) => Arc::get_mut(bytes).unwrap(),
        })
    }

    fn store(&mut self, seq: u64, buffer: NdBuffer) -> Result<Value> {
        self.store_bytes(seq, buffer.dtype, buffer.shape, Storage::Owned(buffer.data))
    }

    fn store_bytes(
        &mut self,
        seq: u64,
        dtype: NdDtype,
        dims: Vec<usize>,
        data: Storage,
    ) -> Result<Value> {
        let layout = Layout::new(dims)?;
        let bytes = data.bytes().len();
        self.budget(bytes)?;
        let id = self.id(seq)?;
        let scope = self.scopes.get_mut(&seq).unwrap();
        scope.bytes += bytes;
        self.used += bytes;
        scope.storage.insert(id, data);
        let array = Array {
            dtype,
            layout,
            storage: id,
            readonly: false,
        };
        let value = descriptor(id, &array);
        scope.arrays.insert(id, array);
        Ok(value)
    }

    fn view(&mut self, seq: u64, array: Array) -> Result<Value> {
        let id = self.id(seq)?;
        let value = descriptor(id, &array);
        self.scopes.get_mut(&seq).unwrap().arrays.insert(id, array);
        Ok(value)
    }

    fn generate(
        &self,
        dtype: NdDtype,
        dims: Vec<usize>,
        check: Check<'_>,
        mut f: impl FnMut(usize) -> Result<Scalar>,
    ) -> Result<NdBuffer> {
        let n = shape::size(&dims)?;
        let bytes = n * dtype.item_size();
        self.budget(bytes)?;
        let mut data = reserve(bytes)?;
        for i in 0..n {
            tick(i, check)?;
            f(i)?.push(dtype, &mut data);
        }
        Ok(NdBuffer {
            dtype,
            shape: dims,
            data,
        })
    }

    fn contiguous<'a>(
        &'a self,
        seq: u64,
        array: &'a Array,
        check: Check<'_>,
    ) -> Result<Cow<'a, [u8]>> {
        let input = self.input(seq, array);
        let bytes = array.layout.len() * array.dtype.item_size();
        if array.layout.contiguous() || bytes == 0 {
            let start = if bytes == 0 {
                0
            } else {
                array.layout.offset as usize * array.dtype.item_size()
            };
            return Ok(Cow::Borrowed(&input.data[start..start + bytes]));
        }
        self.budget(bytes)?;
        let mut data = reserve(bytes)?;
        let item = array.dtype.item_size();
        let layout = input.layout;
        let leading = layout.strides.iter().take_while(|&&stride| stride == 0).count();
        if leading != 0 {
            let tail = Layout {
                dims: layout.dims[leading..].to_vec(),
                strides: layout.strides[leading..].to_vec(),
                offset: layout.offset,
            };
            let block = tail.len() * item;
            if tail.contiguous() && block <= typed::CHUNK {
                let start = tail.offset as usize * item;
                let segment = &input.data[start..start + block];
                typed::chunks(bytes / block, (typed::CHUNK / block).max(1), check, |_, count| {
                    for _ in 0..count {
                        data.extend_from_slice(segment);
                    }
                })?;
                return Ok(Cow::Owned(data));
            }
        }
        let mut dims = layout.dims.clone();
        let mut strides: Vec<_> = layout
            .strides
            .iter()
            .map(|s| s.unsigned_abs() * item)
            .collect();
        let mut start = layout.offset;
        for (&n, &stride) in layout.dims.iter().zip(&layout.strides) {
            if stride < 0 {
                start += (n - 1) as isize * stride;
            }
        }
        dims.push(item);
        strides.push(1);
        let mut view = ArrayViewD::from_shape(
            IxDyn(&dims).strides(IxDyn(&strides)),
            &input.data[start as usize * item..],
        )
        .map_err(|e| format!("Invalid ctx.nd layout: {e}"))?;
        for (axis, &stride) in layout.strides.iter().enumerate() {
            if stride < 0 {
                view.invert_axis(Axis(axis));
            }
        }
        for (i, lane) in view.lanes(Axis(layout.dims.len())).into_iter().enumerate() {
            tick(i, check)?;
            data.extend_from_slice(lane.as_slice().ok_or("Invalid ctx.nd element layout.")?);
        }
        Ok(Cow::Owned(data))
    }

    pub fn run(
        &mut self,
        seq: u64,
        op: &str,
        mut args: Vec<Value>,
        mut buffers: Buffers,
        check: Check<'_>,
    ) -> std::result::Result<(String, Buffers), HostError> {
        let result = (|| {
            check()?;
            let first = usize::from(matches!(op, "array" | "asarray" | "frombuffer" | "import"));
            for v in args.iter_mut().skip(first) {
                self.import_typed(seq, v, &mut buffers)?;
            }
            let mut out = Vec::new();
            let val = self.dispatch(seq, op, &args, &mut buffers, &mut out, check)?;
            check()?;
            Ok((val.to_string(), out))
        })();
        result.map_err(action_error)
    }

    fn import_typed(&mut self, seq: u64, value: &mut Value, buffers: &mut Buffers) -> Result<()> {
        if let Some(buffer) = shape::typed(value, buffers)? {
            *value = self.store(seq, buffer)?;
        } else if let Some(values) = value.as_array_mut() {
            for value in values {
                self.import_typed(seq, value, buffers)?;
            }
        } else if let Some(values) = value.as_object_mut() {
            for value in values.values_mut() {
                self.import_typed(seq, value, buffers)?;
            }
        }
        Ok(())
    }

    pub fn host_call(
        &mut self,
        seq: u64,
        call_id: u64,
        host: &dyn Host,
        name: &str,
        args_json: &str,
        buffers: Buffers,
        check: Check<'_>,
    ) -> std::result::Result<(String, Buffers), HostError> {
        let mut args: Value =
            serde_json::from_str(args_json).map_err(|e| action_error(e.to_string()))?;
        check().map_err(action_error)?;
        if name == "nd.fromImage" {
            args["maxBytes"] = json!((self.limit - self.used).min(MAX_ELEMENTS));
        }
        if name == "nd.fromBlob" {
            let bytes = host.nd_read_blob(call_id, &args["blob"])?;
            let ty = dtype(&args["dtype"], NdDtype::Uint8).map_err(action_error)?;
            let dims = if args["shape"].is_null() {
                vec![bytes.len() / ty.item_size()]
            } else {
                shape::dimensions(&args["shape"]).map_err(action_error)?
            };
            if NdBuffer::expected_byte_len(ty, &dims).map_err(action_error)? != bytes.len() {
                return Err(action_error(
                    "Blob byte length does not match the requested dtype and shape.".into(),
                ));
            }
            let value = self
                .store_bytes(seq, ty, dims, Storage::Shared(bytes))
                .map_err(action_error)?;
            return Ok((value.to_string(), vec![]));
        }
        if name == "nd.toBlob" {
            let a = self
                .get(seq, handle(&args["array"]).map_err(action_error)?)
                .map_err(action_error)?
                .clone();
            let slot = &self.scopes[&seq].storage[&a.storage];
            let bytes = if a.layout.contiguous()
                && a.layout.offset == 0
                && slot.bytes().len() == a.layout.len() * a.dtype.item_size()
            {
                self.scopes
                    .get_mut(&seq)
                    .unwrap()
                    .storage
                    .get_mut(&a.storage)
                    .unwrap()
                    .share()
            } else {
                Arc::new(
                    self.contiguous(seq, &a, check)
                        .map_err(action_error)?
                        .into_owned(),
                )
            };
            let blob = host.nd_write_blob(call_id, bytes)?;
            return Ok((blob.to_string(), vec![]));
        }
        let return_handles =
            name == "nd.fromImage" || args.get("nd").and_then(Value::as_bool) == Some(true);
        let (response, mut out) = {
            let mut arrays = HashMap::new();
            self.collect(seq, &args, &mut arrays)
                .map_err(action_error)?;
            let mut data = HashMap::new();
            let mut scratch = 0usize;
            for (&id, a) in &arrays {
                let bytes = a.layout.len() * a.dtype.item_size();
                if !a.layout.contiguous() {
                    scratch = scratch.saturating_add(bytes);
                }
                self.budget(scratch).map_err(action_error)?;
                data.insert(id, self.contiguous(seq, a, check).map_err(action_error)?);
            }
            let tensors = arrays
                .iter()
                .map(|(&id, a)| {
                    (
                        id,
                        NdView {
                            dtype: a.dtype,
                            shape: &a.layout.dims,
                            data: &data[&id],
                        },
                    )
                })
                .collect();
            host.call_with_nd(name, call_id, args, buffers, &tensors)?
        };
        check().map_err(action_error)?;
        if !return_handles {
            return Ok((response, out));
        }
        let mut v =
            serde_json::from_str::<Value>(&response).map_err(|e| action_error(e.to_string()))?;
        self.import_typed(seq, &mut v, &mut out)
            .map_err(action_error)?;
        Ok((v.to_string(), out))
    }

    fn collect<'a>(
        &'a self,
        seq: u64,
        value: &Value,
        arrays: &mut HashMap<u64, &'a Array>,
    ) -> Result<()> {
        if value.get("$ndHandle").is_some() {
            let id = handle(value)?;
            arrays.insert(id, self.get(seq, id)?);
        } else if let Some(values) = value.as_array() {
            for v in values {
                self.collect(seq, v, arrays)?;
            }
        } else if let Some(values) = value.as_object() {
            for v in values.values() {
                self.collect(seq, v, arrays)?;
            }
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        buffers: &mut Buffers,
        out: &mut Buffers,
        check: Check<'_>,
    ) -> Result<Value> {
        let a = arg(args, 0);
        let b = arg(args, 1);
        let c = arg(args, 2);
        match op {
            "beginTemporary" => {
                self.scopes.entry(seq).or_default().temporary.push(self.next);
                Ok(Value::Null)
            }
            "endTemporary" => self.end_temporary(seq),
            "array" | "asarray" | "frombuffer" | "import" => {
                self.convert(seq, op, a, b, c, buffers, check)
            }
            "zeros" | "ones" | "empty" | "full" | "zerosLike" | "onesLike" | "emptyLike"
            | "fullLike" | "arange" | "linspace" | "eye" => self.create(seq, op, args, check),
            "reshape" | "ravel" | "transpose" | "broadcastTo" | "astype" | "copy" => {
                self.reshape(seq, op, a, b, check)
            }
            "get" | "set" | "addAt" | "take" | "nonzero" | "where" => {
                self.index(seq, op, args, check)
            }
            "argminAt" => self.argmin_at(seq, args, check),
            "add" | "sub" | "mul" | "div" | "floorDiv" | "mod" | "fmod" | "pow" | "neg" | "abs"
            | "sqrt" | "cbrt" | "exp" | "sin" | "cos" | "tanh" | "arccos" | "floor" | "ceil"
            | "round" | "rint" | "trunc" | "clip" | "maximum" | "minimum" | "hypot"
            | "copysign" | "isfinite" | "isnan" | "sign" | "eq" | "ne" | "lt" | "le" | "gt"
            | "ge" | "and" | "or" | "xor" | "not" | "allclose" | "arrayEqual" => {
                self.math(seq, op, args, check)
            }
            "sum" | "prod" | "mean" | "max" | "min" | "any" | "all" | "countNonzero" | "argmax"
            | "argmin" | "median" | "percentile" | "cumsum" | "maximumAccumulate" | "norm" => {
                self.reduce(seq, op, args, check)
            }
            "concatenate" | "stack" | "vstack" | "dstack" | "repeat" | "sort" | "sortInPlace"
            | "argsort" | "lexsort" | "unique" | "searchsorted" => self.order(seq, op, args, check),
            "dot" | "matmul" | "cross" => self.linear(seq, op, args, check),
            "rng" | "random" | "uniform" | "normal" | "integers" => {
                self.random(seq, op, args, check)
            }
            "meta" | "item" | "toList" | "toTyped" | "export" => {
                let id = handle(a)?;
                let array = self.get(seq, id)?;
                let input = self.input(seq, array);
                match op {
                    "meta" => Ok(descriptor(id, array)),
                    "item" if array.layout.len() == 1 => Ok(input.read(0).json(true)),
                    "item" => Err("item() requires an array with exactly one element.".into()),
                    "toList"
                        if array.layout.len() > MAX_LIST
                            || array.layout.list_nodes() > MAX_LIST =>
                    {
                        Err("toList() is limited to 65536 values and nested arrays.".into())
                    }
                    "toList" => Ok(list(input, &array.layout.dims, &mut 0)),
                    _ => {
                        if op == "toTyped"
                            && array.layout.len() * array.dtype.item_size() > MAX_EXPORT_BYTES
                        {
                            return Err(
                                "toTyped() is limited to 16 MiB. Store large arrays as blobs."
                                    .into(),
                            );
                        }
                        let data = self.contiguous(seq, array, check)?.into_owned();
                        Ok(NdBuffer {
                            dtype: array.dtype,
                            shape: array.layout.dims.clone(),
                            data,
                        }
                        .into_wire_json(out))
                    }
                }
            }
            _ => Err(format!("Unknown ctx.nd operation '{op}'.")),
        }
    }
}

pub(crate) fn action_error(message: String) -> HostError {
    let code = if message.contains("limit exceeded") {
        "nd_limit"
    } else {
        "nd_error"
    };
    HostError {
        message,
        json: Some(json!({ "code": code, "status": 400 }).to_string()),
    }
}

fn descriptor(id: u64, array: &Array) -> Value {
    json!({ "$ndHandle": id, "dtype": array.dtype.as_str(), "shape": array.layout.dims, "size": array.layout.len() })
}

fn handle(value: &Value) -> Result<u64> {
    value
        .get("$ndHandle")
        .and_then(Value::as_u64)
        .ok_or_else(|| "Expected a ctx.nd array.".into())
}

fn arg(args: &[Value], index: usize) -> &Value {
    args.get(index).unwrap_or(&Value::Null)
}

fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(count)
        .map_err(|_| "Unable to allocate ctx.nd array memory.".to_string())?;
    Ok(vec)
}

#[inline]
fn tick(i: usize, check: Check<'_>) -> Result<()> {
    if i & 4095 == 0 {
        check()?;
    }
    Ok(())
}

fn list(input: Input<'_>, dims: &[usize], next: &mut usize) -> Value {
    match dims.split_first() {
        None => {
            let v = input.read(*next).json(true);
            *next += 1;
            v
        }
        Some((&n, rest)) => Value::Array((0..n).map(|_| list(input, rest, next)).collect()),
    }
}

#[derive(Clone, Copy)]
struct Random {
    state: u64,
    spare: Option<f64>,
}

impl Random {
    fn bits(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * self.unit()).sin_cos();
        self.spare = Some(radius * sin);
        radius * cos
    }

    fn below(&mut self, span: u64) -> u64 {
        if span == 0 {
            return self.bits();
        }
        let threshold = span.wrapping_neg() % span;
        loop {
            let bits = self.bits();
            if bits >= threshold {
                return bits % span;
            }
        }
    }
}

impl Runtime {
    fn random(&mut self, seq: u64, op: &str, args: &[Value], check: Check<'_>) -> Result<Value> {
        use NdDtype::*;
        let a = arg(args, 0);
        if op == "rng" {
            let seed = if a.is_null() {
                0
            } else {
                Scalar::parse(a)?.integer()?
            };
            if seed < 0 {
                return Err("rng seed must be nonnegative.".into());
            }
            let id = self.id(seq)?;
            self.scopes.get_mut(&seq).unwrap().rng.insert(
                id,
                Random {
                    state: seed as u64,
                    spare: None,
                },
            );
            return Ok(json!(id));
        }
        let id = a.as_u64().ok_or("Expected a ctx.nd generator.")?;
        let mut rng = *self
            .scopes
            .get(&seq)
            .and_then(|s| s.rng.get(&id))
            .ok_or(EXPIRED)?;
        let b = arg(args, 1);
        let c = arg(args, 2);
        let options = arg(args, 4);
        let sizes = if op == "random" { b } else { arg(args, 3) };
        let dims = if sizes.is_null() {
            vec![]
        } else {
            shape::dimensions(sizes)?
        };
        let (ty, low, high) = match op {
            "integers" => {
                let ty = dtype(options.get("dtype").unwrap_or(options), Int64)?;
                let (lo, hi) = if c.is_null() {
                    (0, Scalar::parse(b)?.integer()? as i128)
                } else {
                    (
                        Scalar::parse(b)?.integer()? as i128,
                        Scalar::parse(c)?.integer()? as i128,
                    )
                };
                let end = hi
                    + i128::from(
                        options
                            .get("endpoint")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    );
                let (min, max) = value::bounds(ty).ok_or("integers requires an integer dtype.")?;
                if lo < min as i128 || end > max as i128 + 1 || lo >= end {
                    return Err("Invalid integers bounds for the requested dtype.".into());
                }
                let result = self.generate(ty, dims, check, |_| {
                    Ok(Scalar::Int(
                        (lo + rng.below((end - lo) as u64) as i128) as i64,
                    ))
                })?;
                self.scopes.get_mut(&seq).unwrap().rng.insert(id, rng);
                return if sizes.is_null() {
                    Ok(Scalar::read(ty, &result.data, 0).json(true))
                } else {
                    self.store(seq, result)
                };
            }
            "random" => {
                let ty = dtype(c, Float64)?;
                if !matches!(ty, Float32 | Float64) {
                    return Err("random dtype must be float32 or float64.".into());
                }
                (ty, 0.0, 1.0)
            }
            _ => {
                let low = if b.is_null() {
                    0.0
                } else {
                    Scalar::parse(b)?.float()
                };
                let high = if c.is_null() {
                    1.0
                } else {
                    Scalar::parse(c)?.float()
                };
                if !low.is_finite()
                    || !high.is_finite()
                    || (op == "normal" && high < 0.0)
                    || (op == "uniform" && (high < low || !(high - low).is_finite()))
                {
                    return Err("Invalid distribution bounds.".into());
                }
                (Float64, low, high)
            }
        };
        let result = self.generate(ty, dims, check, |_| {
            Ok(Scalar::Float(match op {
                "normal" => low + high * rng.normal(),
                "random" if ty == Float32 => (rng.bits() >> 40) as f64 / (1u32 << 24) as f64,
                _ => low + (high - low) * rng.unit(),
            }))
        })?;
        self.scopes.get_mut(&seq).unwrap().rng.insert(id, rng);
        if sizes.is_null() {
            Ok(Scalar::read(ty, &result.data, 0).json(true))
        } else {
            self.store(seq, result)
        }
    }
}
