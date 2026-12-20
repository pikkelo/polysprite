use super::*;
use value::{promote, promote_weak, signed_axis};
use NdDtype::*;

pub(super) fn size(dims: &[usize]) -> Result<usize> {
    if dims.len() > super::super::MAX_ND_RANK {
        return Err("ctx.nd rank limit exceeded (8 axes).".into());
    }
    let mut span = 1usize;
    for &dim in dims {
        span = span
            .checked_mul(dim.max(1))
            .filter(|&n| n <= MAX_ELEMENTS)
            .ok_or("ctx.nd operation element limit exceeded (134217728 elements).")?;
    }
    Ok(if dims.contains(&0) { 0 } else { span })
}

pub(super) fn dimensions(v: &Value) -> Result<Vec<usize>> {
    shape_spec(v)?
        .into_iter()
        .map(|x| usize::try_from(x).map_err(|_| "Negative dimensions are not allowed.".into()))
        .collect()
}

fn shape_spec(v: &Value) -> Result<Vec<i64>> {
    let dimension = |v: &Value| {
        if v.is_boolean() {
            return Err("Shape dimensions must be integers.".into());
        }
        Scalar::parse(v)?.integer()
    };
    match v.as_array() {
        Some(a) => a.iter().map(dimension).collect(),
        None => Ok(vec![dimension(v)?]),
    }
}

impl Layout {
    pub fn new(dims: Vec<usize>) -> Result<Self> {
        size(&dims)?;
        let mut strides = vec![0; dims.len()];
        let mut stride = 1;
        for (s, &d) in strides.iter_mut().zip(&dims).rev() {
            *s = stride;
            stride *= d.max(1) as isize;
        }
        Ok(Self {
            dims,
            strides,
            offset: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn list_nodes(&self) -> usize {
        self.dims
            .iter()
            .fold((1usize, 1usize), |(total, prev), &d| {
                (
                    total.saturating_add(prev.saturating_mul(d)),
                    prev.saturating_mul(d),
                )
            })
            .0
    }

    pub fn contiguous(&self) -> bool {
        let mut stride = 1;
        for (&d, &s) in self.dims.iter().zip(&self.strides).rev() {
            if d > 1 && s != stride {
                return false;
            }
            stride *= d.max(1) as isize;
        }
        true
    }

    #[inline]
    pub fn position(&self, mut index: usize) -> usize {
        let mut pos = self.offset;
        let Some((&first, strides)) = self.strides.split_first() else {
            return pos as usize;
        };
        for (&d, &s) in self.dims[1..].iter().zip(strides).rev() {
            pos += (index % d) as isize * s;
            index /= d;
        }
        (pos + index as isize * first) as usize
    }

    pub fn broadcast(&self, dims: &[usize]) -> Result<Self> {
        if self.dims.len() > dims.len() {
            return Err("Input has more axes than the requested broadcast shape.".into());
        }
        // ndarray validates the broadcast and produces zero strides for expanded axes.
        // A zero-sized view computes the layout without touching or allocating array data.
        let count = self.len();
        let layout_data = vec![(); count];
        let standard = ndarray::ArrayViewD::from_shape(ndarray::IxDyn(&self.dims), &layout_data)
            .map_err(|e| e.to_string())?;
        let view = standard
            .broadcast(ndarray::IxDyn(dims))
            .ok_or("Shapes cannot be broadcast together.")?;
        let prefix = dims.len() - self.dims.len();
        let mut strides = view.strides().to_vec();
        for (axis, (&source, &stride)) in self.dims.iter().zip(&self.strides).enumerate() {
            if source == dims[prefix + axis] {
                strides[prefix + axis] = stride;
            }
        }
        Ok(Self {
            dims: dims.to_vec(),
            strides,
            offset: self.offset,
        })
    }
}

pub(super) fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut dims = vec![1; n];
    for (axis, out) in dims.iter_mut().enumerate().rev() {
        let x = a.get(a.len().wrapping_sub(n - axis)).copied().unwrap_or(1);
        let y = b.get(b.len().wrapping_sub(n - axis)).copied().unwrap_or(1);
        *out = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(format!(
                "Shapes {a:?} and {b:?} cannot be broadcast together."
            ));
        };
    }
    size(&dims)?;
    Ok(dims)
}

pub(super) enum Operand<'a> {
    Ref(Input<'a>),
    Owned(Layout, NdBuffer),
    Scalar(Scalar),
}

impl Operand<'_> {
    pub fn input(&self) -> Option<Input<'_>> {
        match self {
            Self::Ref(v) => Some(*v),
            Self::Owned(layout, v) => Some(Input {
                dtype: v.dtype,
                layout,
                data: &v.data,
            }),
            Self::Scalar(_) => None,
        }
    }

    pub fn dtype(&self) -> NdDtype {
        match self {
            Self::Ref(v) => v.dtype,
            Self::Owned(_, v) => v.dtype,
            Self::Scalar(v) => v.dtype(),
        }
    }

    pub fn weak(&self) -> bool {
        matches!(self, Self::Scalar(_))
    }

    pub fn dims(&self) -> &[usize] {
        match self {
            Self::Ref(v) => &v.layout.dims,
            Self::Owned(layout, _) => &layout.dims,
            _ => &[],
        }
    }

    pub fn broadcast(&self, shape: &[usize]) -> Result<Layout> {
        match self {
            Self::Ref(v) => v.layout.broadcast(shape),
            Self::Owned(layout, _) => layout.broadcast(shape),
            _ => Ok(Layout {
                dims: shape.to_vec(),
                strides: vec![0; shape.len()],
                offset: 0,
            }),
        }
    }

    #[inline]
    pub fn at(&self, i: usize) -> Scalar {
        match self {
            Self::Ref(v) => v.at(i),
            Self::Owned(_, v) => Scalar::read(v.dtype, &v.data, i),
            Self::Scalar(v) => *v,
        }
    }
}

fn infer(v: &Value, level: usize) -> Result<(Vec<usize>, Option<NdDtype>)> {
    if level > super::super::MAX_ND_RANK {
        return Err("ctx.nd rank limit exceeded (8 axes).".into());
    }
    let Some(values) = v.as_array() else {
        return Ok((vec![], Some(Scalar::parse(v)?.dtype())));
    };
    let mut shape = vec![values.len()];
    let mut dtype = None;
    for (i, value) in values.iter().enumerate() {
        let (dims, ty) = infer(value, level + 1)?;
        if i == 0 {
            shape.extend(dims);
        } else if shape[1..] != dims {
            return Err("Ragged nested arrays do not have a numeric dtype.".into());
        }
        dtype = match (dtype, ty) {
            (Some(a), Some(b)) => Some(promote(a, b)),
            (a, b) => a.or(b),
        };
    }
    Ok((shape, dtype))
}

fn flatten(v: &Value, ty: NdDtype, out: &mut Vec<u8>, check: Check<'_>) -> Result<()> {
    if let Some(values) = v.as_array() {
        for v in values {
            flatten(v, ty, out, check)?;
        }
    } else {
        tick(out.len() / ty.item_size(), check)?;
        Scalar::parse(v)?.checked(ty)?.push(ty, out);
    }
    Ok(())
}

pub(super) fn typed(value: &Value, buffers: &mut Buffers) -> Result<Option<NdBuffer>> {
    let Some(ty) = value.get("$nd") else {
        return Ok(None);
    };
    if ty.get("shape").is_some() {
        return NdBuffer::take_from_wire_json(value, buffers).map(Some);
    }
    let ty = dtype(ty, Uint8)?;
    let index = value
        .pointer("/data/$buf")
        .and_then(Value::as_u64)
        .ok_or("Missing typed array buffer.")?;
    let data = std::mem::take(
        buffers
            .get_mut(index as usize)
            .ok_or("Invalid typed array buffer.")?,
    );
    NdBuffer::new(ty, vec![data.len() / ty.item_size()], data).map(Some)
}

impl Runtime {
    fn nested(&self, v: &Value, ty: &Value, check: Check<'_>) -> Result<NdBuffer> {
        let (dims, inferred) = infer(v, 0)?;
        let ty = dtype(ty, inferred.unwrap_or(Float64))?;
        let bytes = size(&dims)? * ty.item_size();
        self.budget(bytes)?;
        let mut data = reserve(bytes)?;
        flatten(v, ty, &mut data, check)?;
        Ok(NdBuffer {
            dtype: ty,
            shape: dims,
            data,
        })
    }

    pub(super) fn operand<'a>(
        &'a self,
        seq: u64,
        v: &Value,
        check: Check<'_>,
    ) -> Result<Operand<'a>> {
        if v.get("$ndHandle").is_some() {
            return Ok(Operand::Ref(self.input(seq, self.get(seq, handle(v)?)?)));
        }
        if v.is_array() {
            let data = self.nested(v, &Value::Null, check)?;
            return Ok(Operand::Owned(Layout::new(data.shape.clone())?, data));
        }
        Ok(Operand::Scalar(Scalar::parse(v)?))
    }

    pub(super) fn convert(
        &mut self,
        seq: u64,
        op: &str,
        a: &Value,
        b: &Value,
        c: &Value,
        buffers: &mut Buffers,
        check: Check<'_>,
    ) -> Result<Value> {
        if a.get("$ndHandle").is_some() {
            let id = handle(a)?;
            let array = self.get(seq, id)?;
            let ty = dtype(b, array.dtype)?;
            if op == "asarray" && ty == array.dtype {
                return Ok(descriptor(id, array));
            }
            let input = self.input(seq, array);
            let out = super::typed::copy_as(self, input, ty, check)?;
            return self.store(seq, out);
        }
        let Some(mut raw) = typed(a, buffers)? else {
            if op == "frombuffer" || op == "import" {
                return Err("Expected a typed array or ArrayBuffer.".into());
            }
            let data = self.nested(a, b, check)?;
            return self.store(seq, data);
        };
        let ty = dtype(b, raw.dtype)?;
        if op == "frombuffer" {
            let dims = if c.is_null() {
                vec![raw.data.len() / ty.item_size()]
            } else {
                dimensions(c)?
            };
            raw = NdBuffer::new(ty, dims, raw.data)?;
        } else if ty != raw.dtype {
            let layout = Layout::new(raw.shape.clone())?;
            raw = super::typed::copy_as(
                self,
                Input {
                    dtype: raw.dtype,
                    layout: &layout,
                    data: &raw.data,
                },
                ty,
                check,
            )?;
        }
        self.store(seq, raw)
    }

    pub(super) fn reshape(
        &mut self,
        seq: u64,
        op: &str,
        a: &Value,
        b: &Value,
        check: Check<'_>,
    ) -> Result<Value> {
        let mut array = if a.get("$ndHandle").is_some() {
            self.get(seq, handle(a)?)?.clone()
        } else {
            let buffer = self.nested(a, &Value::Null, check)?;
            let desc = self.store(seq, buffer)?;
            self.get(seq, handle(&desc)?)?.clone()
        };
        let layout = &array.layout;
        match op {
            "broadcastTo" => {
                let dims = dimensions(b)?;
                size(&dims)?;
                array.layout = layout.broadcast(&dims)?;
                array.readonly = true;
            }
            "transpose" => {
                let rank = layout.dims.len();
                let axes = if b.is_null() {
                    (0..rank).rev().collect::<Vec<_>>()
                } else {
                    b.as_array()
                        .ok_or("transpose axes must be an array.")?
                        .iter()
                        .map(|a| signed_axis(a, rank))
                        .collect::<Result<Vec<_>>>()?
                };
                if axes.len() != rank || (0..rank).any(|axis| !axes.contains(&axis)) {
                    return Err("transpose axes must be a permutation of all axes.".into());
                }
                array.layout = Layout {
                    dims: axes.iter().map(|&i| layout.dims[i]).collect(),
                    strides: axes.iter().map(|&i| layout.strides[i]).collect(),
                    offset: layout.offset,
                };
            }
            "reshape" | "ravel" => {
                let dims = if op == "ravel" {
                    vec![layout.len()]
                } else {
                    reshaped(b, layout.len())?
                };
                let mut next = Layout::new(dims.clone())?;
                if layout.contiguous() || layout.len() == 0 {
                    next.offset = layout.offset;
                } else if op == "reshape" {
                    if let Some(strides) = reshape_strides(layout, &dims) {
                        next.strides = strides;
                        next.offset = layout.offset;
                    } else {
                        let data = self.contiguous(seq, &array, check)?.into_owned();
                        return self.store(
                            seq,
                            NdBuffer {
                                dtype: array.dtype,
                                shape: dims,
                                data,
                            },
                        );
                    }
                } else {
                    let data = self.contiguous(seq, &array, check)?.into_owned();
                    return self.store(
                        seq,
                        NdBuffer {
                            dtype: array.dtype,
                            shape: dims,
                            data,
                        },
                    );
                }
                array.layout = next;
            }
            _ => {
                if op == "astype" && (b.is_null() || (b.is_object() && b.get("dtype").is_none())) {
                    return Err("astype requires a dtype.".into());
                }
                let ty = dtype(b, array.dtype)?;
                value::check_cast(array.dtype, ty, b, "unsafe")?;
                let input = self.input(seq, &array);
                let data = if ty == array.dtype {
                    self.budget(layout.len() * ty.item_size())?;
                    NdBuffer {
                        dtype: ty,
                        shape: layout.dims.clone(),
                        data: self.contiguous(seq, &array, check)?.into_owned(),
                    }
                } else {
                    super::typed::copy_as(self, input, ty, check)?
                };
                return self.store(seq, data);
            }
        }
        self.view(seq, array)
    }

    pub(super) fn create(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let a = arg(args, 0);
        let b = arg(args, 1);
        let c = arg(args, 2);
        let d = arg(args, 3);
        let result = match op {
            "arange" => {
                let (start, stop) = if b.is_null() {
                    (Scalar::Int(0), Scalar::parse(a)?)
                } else {
                    (Scalar::parse(a)?, Scalar::parse(b)?)
                };
                let step = if c.is_null() {
                    Scalar::Int(1)
                } else {
                    Scalar::parse(c)?
                };
                let default = promote(promote(start.dtype(), stop.dtype()), step.dtype());
                let ty = dtype(d, if default == Bool { Int64 } else { default })?;
                let n = if default == Int64 {
                    let delta = stop.int() as i128 - start.int() as i128;
                    let stride = step.int() as i128;
                    if stride == 0 {
                        return Err("arange step must be nonzero.".into());
                    }
                    let len = if delta.signum() == stride.signum() {
                        (delta.abs() + stride.abs() - 1) / stride.abs()
                    } else {
                        0
                    };
                    usize::try_from(len).map_err(|_| "ctx.nd operation element limit exceeded.")?
                } else {
                    let len = ((stop.float() - start.float()) / step.float()).ceil();
                    if !len.is_finite() || step.float() == 0.0 {
                        return Err("Invalid arange length or step.".into());
                    }
                    len.max(0.0) as usize
                };
                if ty == Bool && n > 2 {
                    return Err("Boolean arange has at most two elements.".into());
                }
                let first = start.cast(ty);
                let next = if default == Int64 {
                    Scalar::Int(start.int().wrapping_add(step.int()))
                } else {
                    Scalar::Float(start.float() + step.float())
                }
                .cast(ty);
                self.generate(ty, vec![n], check, |i| {
                    Ok(match ty {
                        Float32 => Scalar::Float(
                            (first.float() as f32
                                + i as f32 * (next.float() as f32 - first.float() as f32))
                                as f64,
                        ),
                        Float16 | Float64 => {
                            Scalar::Float(first.float() + i as f64 * (next.float() - first.float()))
                        }
                        _ => Scalar::Int(first.int().wrapping_add(
                            (i as i64).wrapping_mul(next.int().wrapping_sub(first.int())),
                        )),
                    })
                })?
            }
            "linspace" => {
                let start = self.operand(seq, a, check)?;
                let stop = self.operand(seq, b, check)?;
                let options = if c.is_object() { c } else { d };
                let num = if c.is_object() {
                    options.get("num").unwrap_or(&Value::Null)
                } else {
                    c
                };
                let n = if num.is_null() {
                    50
                } else {
                    usize::try_from(Scalar::parse(num)?.integer()?)
                        .map_err(|_| "linspace num must be nonnegative.")?
                };
                let endpoint = options
                    .get("endpoint")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let div = n.saturating_sub(usize::from(endpoint));
                let base = broadcast(start.dims(), stop.dims())?;
                let left = start.broadcast(&base)?;
                let right = stop.broadcast(&base)?;
                let endpoints =
                    promote_weak(start.dtype(), start.weak(), stop.dtype(), stop.weak());
                let work_ty = if value::is_float(endpoints) {
                    endpoints
                } else {
                    Float64
                };
                let ty = dtype(options, work_ty)?;
                let axis = if let Some(v) = options.get("axis") {
                    signed_axis(v, base.len() + 1)?
                } else {
                    0
                };
                let mut dims = base;
                dims.insert(axis, n);
                let suffix: usize = dims[axis + 1..].iter().product();
                let step_at = |i| {
                    let a = start.at(left.position(i)).cast(work_ty).float();
                    let b = stop.at(right.position(i)).cast(work_ty).float();
                    let delta = Scalar::Float(b - a).cast(work_ty).float();
                    let step = Scalar::Float(delta / div as f64).cast(work_ty).float();
                    (a, b, delta, step)
                };
                let data = self.generate(ty, dims, check, |i| {
                    let k = i / suffix % n;
                    let cell = i / (suffix * n) * suffix + i % suffix;
                    let (a, b, delta, step) = step_at(cell);
                    let x = if endpoint && n > 1 && k + 1 == n {
                        b
                    } else {
                        let from_start = if div == 0 {
                            0.0 * delta
                        } else if step == 0.0 {
                            (k as f64 / div as f64) * delta
                        } else {
                            k as f64 * step
                        };
                        let from_start = Scalar::Float(from_start).cast(work_ty).float();
                        Scalar::Float(a + from_start).cast(work_ty).float()
                    };
                    Ok(Scalar::Float(if value::bounds(ty).is_some() {
                        x.floor()
                    } else {
                        x
                    }))
                })?;
                if options.get("retstep").and_then(Value::as_bool) == Some(true) {
                    let steps = if left.dims.is_empty() || div == 0 {
                        Scalar::Float(if div == 0 { f64::NAN } else { step_at(0).3 }).json(true)
                    } else {
                        let steps = self.generate(work_ty, left.dims.clone(), check, |i| {
                            Ok(Scalar::Float(step_at(i).3))
                        })?;
                        self.store(seq, steps)?
                    };
                    return Ok(json!([self.store(seq, data)?, steps]));
                }
                data
            }
            "eye" => {
                let dim = |v| {
                    usize::try_from(Scalar::parse(v)?.integer()?)
                        .map_err(|_| "eye dimensions must be nonnegative.".to_string())
                };
                let n = dim(a)?;
                let options = if b.is_object() { b } else { d };
                let m = if !b.is_null() && !b.is_object() {
                    dim(b)?
                } else if let Some(v) = options.get("M").or_else(|| options.get("m")) {
                    dim(v)?
                } else {
                    n
                };
                let k = options.get("k").unwrap_or(c);
                let k = if k.is_null() {
                    0
                } else {
                    Scalar::parse(k)?.integer()?
                };
                self.generate(dtype(options, Float64)?, vec![n, m], check, |i| {
                    Ok(Scalar::Bool((i % m) as i64 - (i / m) as i64 == k))
                })?
            }
            _ => {
                let full = op.starts_with("full");
                let fill = if full {
                    self.operand(seq, b, check)?
                } else {
                    Operand::Scalar(Scalar::Int(i64::from(op.starts_with("ones"))))
                };
                let options = if full { c } else { b };
                let (mut dims, default) = if op.ends_with("Like") {
                    let original = self.operand(seq, a, check)?;
                    (original.dims().to_vec(), original.dtype())
                } else {
                    (dimensions(a)?, if full { fill.dtype() } else { Float64 })
                };
                if let Some(shape) = options.get("shape") {
                    dims = dimensions(shape)?;
                }
                let ty = dtype(options, default)?;
                if let Operand::Scalar(value) = fill {
                    let mut out = self.output(ty, dims, 0)?;
                    if value.truth() || value.float().is_sign_negative() {
                        use super::typed::{chunks, with_dtype, words_mut, Element, CHUNK};
                        with_dtype!(ty, |T| {
                            let out = words_mut::<T>(&mut out.data);
                            let fill = T::from_scalar(value);
                            chunks(out.len(), CHUNK, check, |i, n| {
                                for v in &mut out[i..i + n] {
                                    v.set(fill);
                                }
                            })
                        })?;
                    }
                    out
                } else {
                    let input = fill.input().unwrap();
                    let layout = input.layout.broadcast(&dims)?;
                    super::typed::copy_as(
                        self,
                        Input {
                            layout: &layout,
                            ..input
                        },
                        ty,
                        check,
                    )?
                }
            }
        };
        self.store(seq, result)
    }
}

fn reshaped(shape: &Value, len: usize) -> Result<Vec<usize>> {
    let mut spec = shape_spec(shape)?;
    if let Some(i) = spec.iter().position(|&d| d == -1) {
        spec[i] = 1;
        let known = to_dims(&spec)?;
        let product = size(&known)?;
        if product == 0 || len % product != 0 {
            return Err("Cannot infer a reshape dimension.".into());
        }
        spec[i] = (len / product) as i64;
    }
    let dims = to_dims(&spec)?;
    if size(&dims)? != len {
        return Err(format!("Cannot reshape {len} elements to {dims:?}."));
    }
    Ok(dims)
}

fn to_dims(spec: &[i64]) -> Result<Vec<usize>> {
    spec.iter()
        .map(|&v| usize::try_from(v).map_err(|_| "Invalid reshape dimension.".into()))
        .collect()
}

// Merge contiguous runs of old axes, then split the same runs into the new axes.
fn reshape_strides(layout: &Layout, dims: &[usize]) -> Option<Vec<isize>> {
    let old: Vec<_> = layout
        .dims
        .iter()
        .copied()
        .zip(layout.strides.iter().copied())
        .filter(|&(d, _)| d != 1)
        .collect();
    let mut out = vec![0; dims.len()];
    let mut a = 0;
    let mut b = 0;
    while a < old.len() && b < dims.len() {
        let (mut x, mut y) = (old[a].0, dims[b]);
        let (mut i, mut j) = (a, b);
        while x != y {
            if x < y {
                i += 1;
                let (d, stride) = *old.get(i)?;
                if old[i - 1].1 != d as isize * stride {
                    return None;
                }
                x *= d;
            } else {
                j += 1;
                y *= *dims.get(j)?;
            }
        }
        out[j] = old[i].1;
        for axis in (b..j).rev() {
            out[axis] = out[axis + 1] * dims[axis + 1] as isize;
        }
        a = i + 1;
        b = j + 1;
    }
    let last = old.last().map_or(1, |v| v.1);
    out[b..].fill(last);
    Some(out)
}
