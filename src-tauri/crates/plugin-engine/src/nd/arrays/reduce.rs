use super::*;
use math::extreme;
use shape::Operand;
use std::cmp::Ordering::{Greater, Less};
use typed::Arithmetic::{Add, Mul, Sub};
use typed::{chunks, with_dtype, words, words_mut, Element, Typed, CHUNK};
use value::{is_float, promote, signed_axis};
use NdDtype::*;
use Scalar::{Float as F, Int as I};

pub(super) fn axis(v: &Value, rank: usize) -> Result<usize> {
    let v = v.get("axis").unwrap_or(v);
    signed_axis(v, rank)
}

struct Axes {
    dims: Vec<usize>,
    retained: Layout,
    reduced: Layout,
    indices: Vec<usize>,
}

impl Axes {
    fn new(layout: &Layout, options: &Value, keep: bool, single: bool) -> Result<Self> {
        let rank = layout.dims.len();
        let v = if options.is_object() {
            options.get("axis").unwrap_or(&Value::Null)
        } else {
            options
        };
        let mut indices = if v.is_null() {
            (0..rank).collect()
        } else if let Some(axes) = v.as_array() {
            if single {
                return Err("This reduction accepts one axis.".into());
            }
            axes.iter()
                .map(|v| signed_axis(v, rank))
                .collect::<Result<Vec<_>>>()?
        } else if rank == 0 && matches!(v.as_i64(), Some(0 | -1)) && single {
            vec![]
        } else {
            vec![axis(v, rank)?]
        };
        indices.sort_unstable();
        if indices.windows(2).any(|i| i[0] == i[1]) {
            return Err("Duplicate reduction axis.".into());
        }
        let mut retained = Layout {
            dims: vec![],
            strides: vec![],
            offset: layout.offset,
        };
        let mut reduced = Layout {
            dims: vec![],
            strides: vec![],
            offset: 0,
        };
        let mut dims = Vec::new();
        for (i, (&d, &s)) in layout.dims.iter().zip(&layout.strides).enumerate() {
            if indices.contains(&i) {
                reduced.dims.push(d);
                reduced.strides.push(s);
                if keep {
                    dims.push(1);
                }
            } else {
                retained.dims.push(d);
                retained.strides.push(s);
                dims.push(d);
            }
        }
        Ok(Self {
            dims,
            retained,
            reduced,
            indices,
        })
    }
}

fn widened(ty: NdDtype) -> NdDtype {
    // The public dtype set has no uint64. Accumulation uses the same 64 bits in int64.
    if is_float(ty) {
        ty
    } else {
        Int64
    }
}

impl Runtime {
    pub(super) fn reduce(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let a = self.operand(seq, arg(args, 0), check)?;
        if matches!(op, "cumsum" | "maximumAccumulate") {
            let data = self.scan(&a, op, arg(args, 1), check)?;
            return self.store(seq, data);
        }
        let options = arg(args, if op == "percentile" { 2 } else { 1 });
        let keep = options
            .get("keepdims")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let keep_axis = matches!(
            op,
            "argmin" | "argmax" | "sum" | "prod" | "max" | "min" | "any" | "all"
        );
        let layout = a.broadcast(a.dims())?;
        let groups = Axes::new(
            &layout,
            options,
            keep,
            matches!(op, "argmin" | "argmax")
                || (layout.dims.is_empty()
                    && keep_axis
                    && !options.get("axis").unwrap_or(options).is_array()),
        )?;
        let n = groups.reduced.len();
        let out_dims = groups.dims.clone();
        let dtype_options = if options.is_object() {
            options
        } else {
            &Value::Null
        };
        let method = options
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("linear");
        let mut ty = match op {
            "sum" | "prod" => dtype(dtype_options, widened(a.dtype()))?,
            "mean" => dtype(
                dtype_options,
                if is_float(a.dtype()) {
                    a.dtype()
                } else {
                    Float64
                },
            )?,
            "median" | "percentile" | "norm" => {
                if is_float(a.dtype()) {
                    a.dtype()
                } else {
                    Float64
                }
            }
            "any" | "all" => Bool,
            "argmax" | "argmin" | "countNonzero" => Int64,
            _ => a.dtype(),
        };
        let initial = options
            .get("initial")
            .filter(|v| !v.is_null())
            .map(Scalar::parse)
            .transpose()?
            .map(|s| s.checked(ty))
            .transpose()?;
        if n == 0
            && (matches!(op, "argmax" | "argmin")
                || (initial.is_none()
                    && matches!(op, "max" | "min")
                    && shape::size(&out_dims)? != 0))
        {
            return Err(format!("{op} cannot reduce an empty axis."));
        }
        let percentile = if op == "percentile" {
            let q = self.operand(seq, arg(args, 1), check)?;
            if q.dims().len() > 1 {
                return Err("percentile q must be a scalar or one-dimensional array.".into());
            }
            let discrete = matches!(
                method,
                "lower" | "higher" | "nearest" | "inverted_cdf" | "closest_observation"
            );
            if a.dtype() == Bool && !discrete {
                return Err("percentile interpolation requires numeric input. Use astype.".into());
            }
            let qty = if q.weak() {
                ty
            } else if is_float(q.dtype()) {
                q.dtype()
            } else {
                Float64
            };
            ty = if discrete {
                a.dtype()
            } else if is_float(a.dtype()) {
                promote(a.dtype(), qty)
            } else {
                qty
            };
            let qlayout = q.broadcast(q.dims())?;
            let mut quantiles = reserve(qlayout.len())?;
            for i in 0..qlayout.len() {
                tick(i, check)?;
                let v = F(q.at(qlayout.position(i)).float() / 100.0)
                    .cast(qty)
                    .float();
                if !(0.0..=1.0).contains(&v) {
                    return Err("Percentiles must be in [0, 100].".into());
                }
                quantiles.push(v);
            }
            Some((qlayout.dims, quantiles))
        } else {
            None
        };
        let mut dims = percentile
            .as_ref()
            .map_or_else(Vec::new, |(d, _)| d.clone());
        dims.extend_from_slice(&out_dims);
        let cells = shape::size(&out_dims)?;
        if op == "percentile" && n == 0 && cells != 0 {
            return Err("percentile cannot reduce an empty axis.".into());
        }
        let mut sorted = Vec::<Scalar>::new();
        let mut sorted_group = None;
        let norm = (op == "norm")
            .then(|| Norm::new(options, &layout, &groups))
            .transpose()?;
        if matches!(op, "max" | "min" | "any" | "all" | "countNonzero") {
            let mut out = self.output(ty, dims, 0)?;
            with_dtype!(a.dtype(), |T| simple_reduce::<T>(
                op, &a, &groups, initial, &mut out, check
            ))?;
            return self.reduced_result(seq, out);
        }
        if matches!(op, "sum" | "prod" | "mean") {
            let fast_lane =
                groups.reduced.strides.last().copied() == Some(1) || groups.retained.len() == 1;
            let acc = if ty == Float16 && (op == "mean" || fast_lane) {
                Float32
            } else {
                ty
            };
            let mut out = self.output(ty, dims, 0)?;
            let paired = fast_lane && is_float(ty) && op != "prod";
            with_dtype!(a.dtype(), |A| with_dtype!(acc, |T| {
                numeric_reduce::<A, T>(op, &a, &groups, initial, &mut out, paired, check)
            }))?;
            return self.reduced_result(seq, out);
        }
        if matches!(norm, Some(Norm::Vector(2.0)))
            && layout.contiguous()
            && groups
                .indices
                .iter()
                .copied()
                .eq(layout.dims.len() - groups.indices.len()..layout.dims.len())
            && matches!(ty, Float32 | Float64)
        {
            if let Some(input) = a.input().filter(|a| a.dtype == ty) {
                let mut out = self.output(ty, dims, 0)?;
                if ty == Float32 {
                    norm_contiguous::<f32>(input, n, &mut out, check)?;
                } else {
                    norm_contiguous::<f64>(input, n, &mut out, check)?;
                }
                return self.reduced_result(seq, out);
            }
        }
        let scratch = if matches!(op, "median" | "percentile") && cells != 0 {
            n * size_of::<Scalar>() * 2
        } else if matches!(norm, Some(Norm::Singular(_))) && cells != 0 {
            n * size_of::<f64>()
        } else {
            0
        };
        self.budget(shape::size(&dims)? * ty.item_size() + scratch)?;
        let result = self.generate(ty, dims, check, |i| {
            let group = i % cells;
            let offset = groups.retained.position(group) as isize;
            let at = |j| a.at((offset + groups.reduced.position(j) as isize) as usize);
            Ok(match op {
                "median" | "percentile" => {
                    if n == 0 {
                        return Ok(F(f64::NAN));
                    }
                    if sorted_group != Some(group) {
                        sorted.clear();
                        sorted
                            .try_reserve_exact(n)
                            .map_err(|_| "Unable to allocate percentile workspace.")?;
                        for j in 0..n {
                            tick(j, check)?;
                            sorted.push(at(j));
                        }
                        order::sort_checked(&mut sorted, |x, y| x.order(y), check)?;
                        sorted_group = Some(group);
                    }
                    if sorted[n - 1].nan() {
                        return Ok(sorted[n - 1]);
                    }
                    if op == "median" {
                        if !n.is_multiple_of(2) {
                            sorted[n / 2]
                        } else {
                            let sum_ty = if ty == Float16 { Float32 } else { ty };
                            F(
                                float_add(sorted[n / 2 - 1].float(), sorted[n / 2].float(), sum_ty)
                                    / 2.0,
                            )
                        }
                    } else {
                        let q = percentile.as_ref().unwrap().1[i / cells];
                        quantile(&sorted, q, a.dtype(), ty, method)?
                    }
                }
                "norm" => F(norm
                    .as_ref()
                    .unwrap()
                    .eval(&groups.reduced, ty, &at, check)?),
                "argmax" | "argmin" => {
                    let mut value = at(0);
                    let mut index = 0;
                    if !value.nan() {
                        for j in 1..n {
                            tick(j, check)?;
                            let next = at(j);
                            if next.nan()
                                || next.partial(value)
                                    == Some(if op == "argmax" { Greater } else { Less })
                            {
                                value = next;
                                index = j;
                                if next.nan() {
                                    break;
                                }
                            }
                        }
                    }
                    I(index as i64)
                }
                _ => unreachable!("reduction was validated"),
            })
        })?;
        self.reduced_result(seq, result)
    }

    fn reduced_result(&mut self, seq: u64, result: NdBuffer) -> Result<Value> {
        if result.shape.is_empty() {
            Ok(Scalar::read(result.dtype, &result.data, 0).json(true))
        } else {
            self.store(seq, result)
        }
    }

    fn scan(&self, a: &Operand<'_>, op: &str, opts: &Value, check: Check<'_>) -> Result<NdBuffer> {
        let layout = a.broadcast(a.dims())?;
        let default = if op == "maximumAccumulate" {
            json!(0)
        } else {
            Value::Null
        };
        let v = if opts.is_null() {
            &default
        } else if opts.is_object() {
            opts.get("axis").unwrap_or(&default)
        } else {
            opts
        };
        let dims = if v.is_null() {
            vec![layout.len()]
        } else {
            layout.dims.clone()
        };
        let axis = if v.is_null() {
            0
        } else {
            signed_axis(v, dims.len())?
        };
        let ty = dtype(
            opts,
            if op == "cumsum" {
                widened(a.dtype())
            } else {
                a.dtype()
            },
        )
        .or_else(|e| {
            if !opts.is_object() {
                Ok(if op == "cumsum" {
                    widened(a.dtype())
                } else {
                    a.dtype()
                })
            } else {
                Err(e)
            }
        })?;
        let mut out = self.output(ty, dims, 0)?;
        with_dtype!(a.dtype(), |A| with_dtype!(ty, |T| {
            let dst = Layout::new(out.shape.clone())?;
            let output = words_mut::<T>(&mut out.data);
            if op == "cumsum" {
                scan::<A, T>(
                    a,
                    layout,
                    dst,
                    (!v.is_null()).then_some(axis),
                    output,
                    T::add,
                    check,
                )
            } else {
                scan::<A, T>(
                    a,
                    layout,
                    dst,
                    (!v.is_null()).then_some(axis),
                    output,
                    elementwise::max,
                    check,
                )
            }
        }))?;
        Ok(out)
    }
}

fn simple_reduce<T: Element>(
    op: &str,
    a: &Operand<'_>,
    groups: &Axes,
    initial: Option<Scalar>,
    out: &mut NdBuffer,
    check: Check<'_>,
) -> Result<()> {
    let data = Typed::<T>::operand(a);
    let n = groups.reduced.len();
    let mut inner = groups.reduced.clone();
    let visit_check: Check<'_> = if n >= CHUNK { check } else { &|| Ok(()) };
    let lanes = typed::Lanes::new(&groups.retained.dims, [&groups.retained]);
    let (width, [step]) = (lanes.width, lanes.stride);
    let init = initial.map(T::from_scalar);
    let mut dest = 0;
    macro_rules! work {
        ($ty:ty, $fold:expr) => {{
            let output = words_mut::<$ty>(&mut out.data);
            for [start] in lanes {
                for i in 0..width {
                    if dest % (CHUNK / n.max(1)).max(1) == 0 {
                        check()?;
                    }
                    inner.offset = start + step * i as isize;
                    output[dest].set(($fold)(&inner)?);
                    dest += 1;
                }
            }
            Ok(())
        }};
    }
    macro_rules! extrema {
        ($fn:path) => {
            work!(T, |layout: &Layout| {
                let mut value = init.unwrap_or_else(|| data.get(layout.offset));
                typed::visit(data, layout, visit_check, |_, v| value = $fn(value, v))?;
                Ok::<_, String>(value)
            })
        };
    }
    match op {
        "max" => extrema!(elementwise::max),
        "min" => extrema!(elementwise::min),
        "any" | "all" => {
            let any = op == "any";
            work!(typed::Boolean, |layout: &Layout| {
                let mut value = !any;
                typed::visit(data, layout, visit_check, |_, v| {
                    if any {
                        value |= v.truth();
                    } else {
                        value &= v.truth();
                    }
                })?;
                Ok::<_, String>(typed::Boolean(u8::from(value)))
            })
        }
        _ => work!(i64, |layout: &Layout| {
            let mut count = 0;
            typed::visit(data, layout, visit_check, |_, v| {
                count += i64::from(v.truth())
            })?;
            Ok::<_, String>(count)
        }),
    }
}

fn norm_contiguous<T: Element>(
    input: Input<'_>,
    width: usize,
    out: &mut NdBuffer,
    check: Check<'_>,
) -> Result<()> {
    if width == 0 || out.data.is_empty() {
        return Ok(());
    }
    let out = words_mut::<T>(&mut out.data);
    let src = &words::<T>(input.data)[input.layout.offset as usize..][..out.len() * width];
    chunks(out.len(), (CHUNK / width).max(1), check, |start, count| {
        for (out, row) in out[start..start + count]
            .iter_mut()
            .zip(src[start * width..(start + count) * width].chunks_exact(width))
        {
            let sum = row.iter().fold(T::default(), |acc, w| {
                let x = w.get();
                acc.add(x.mul(x))
            });
            out.set(T::from_float(sum.float().sqrt()));
        }
    })
}

fn numeric_reduce<A: Element, T: Element>(
    op: &str,
    input: &Operand<'_>,
    groups: &Axes,
    initial: Option<Scalar>,
    out: &mut NdBuffer,
    paired: bool,
    check: Check<'_>,
) -> Result<()> {
    let data = Typed::<A>::operand(input);
    let n = groups.reduced.len();
    let mut inner = groups.reduced.clone();
    let lanes = typed::Lanes::new(&groups.retained.dims, [&groups.retained]);
    let (width, [step]) = (lanes.width, lanes.stride);
    let interval = (CHUNK / n.max(1)).max(1);
    let start = initial
        .map(T::from_scalar)
        .unwrap_or_else(|| T::from_int(i64::from(op == "prod")));
    let fold = if op == "prod" { T::mul } else { T::add };
    let mean = op == "mean";
    let wide = value::bounds(out.dtype).is_some();
    let item = out.dtype.item_size();
    let mut dest = 0;
    for [base] in lanes {
        for index in 0..width {
            if dest % interval == 0 {
                check()?;
            }
            inner.offset = base + index as isize * step;
            let mut values = typed::values(data, &inner).map(typed::convert::<A, T>);
            let scalar = if paired {
                let mut processed = 0;
                let mut acc = pairwise(&mut values, n, &mut processed, check)?;
                if initial.is_some() {
                    acc = acc.add(start);
                }
                if mean {
                    F(acc.float() / n as f64)
                } else {
                    F(acc.float() + 0.0)
                }
            } else {
                let mut acc = start;
                for position in (0..n).step_by(CHUNK) {
                    if position != 0 {
                        check()?;
                    }
                    let end = (position + CHUNK).min(n);
                    acc = values.by_ref().take(end - position).fold(acc, fold);
                }
                if mean {
                    let value = acc.float() / n as f64;
                    if wide {
                        I(value as i64)
                    } else {
                        F(value)
                    }
                } else {
                    acc.scalar()
                }
            };
            out.data[dest * item..(dest + 1) * item]
                .copy_from_slice(&scalar.bytes(out.dtype)[..item]);
            dest += 1;
        }
    }
    Ok(())
}

// Follow NumPy's small-block summation order while consuming the strided input once.
fn pairwise<T: Element>(
    values: &mut impl Iterator<Item = T>,
    len: usize,
    processed: &mut usize,
    check: Check<'_>,
) -> Result<T> {
    if len > 128 {
        let split = len / 16 * 8;
        let left = pairwise(values, split, processed, check)?;
        let right = pairwise(values, len - split, processed, check)?;
        return Ok(left.add(right));
    }
    *processed += len;
    if *processed >= CHUNK {
        check()?;
        *processed -= CHUNK;
    }
    if len < 8 {
        return Ok(values.take(len).fold(T::from_float(-0.0), T::add));
    }
    let mut lanes = std::array::from_fn::<_, 8, _>(|_| values.next().unwrap());
    let blocks = len / 8;
    for _ in 1..blocks {
        for a in &mut lanes {
            *a = a.add(values.next().unwrap());
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let acc = a.add(b).add(c.add(d)).add(e.add(f).add(g.add(h)));
    Ok(values.take(len % 8).fold(acc, T::add))
}

fn scan<A: Element, T: Element>(
    input: &Operand<'_>,
    mut src: Layout,
    mut dst: Layout,
    axis: Option<usize>,
    output: &mut [typed::Word<T>],
    f: impl Fn(T, T) -> T,
    check: Check<'_>,
) -> Result<()> {
    let data = Typed::<A>::operand(input);
    if output.is_empty() {
        return Ok(());
    }
    let Some(axis) = axis else {
        let mut acc = T::default();
        return typed::visit(data, &src, check, |i, x| {
            let value = typed::convert(x);
            acc = if i == 0 { value } else { f(acc, value) };
            output[i].set(acc);
        });
    };
    let n = src.dims.remove(axis);
    dst.dims.remove(axis);
    let ds = src.strides.remove(axis);
    let dd = dst.strides.remove(axis);
    let rows = typed::Lanes::new(&src.dims, [&src, &dst]);
    let (width, [stride_a, stride_b]) = (rows.width, rows.stride);
    let interval = (CHUNK / n.max(1)).max(1);
    let mut lane = 0;
    for [a, b] in rows {
        for i in 0..width {
            if lane % interval == 0 {
                check()?;
            }
            let (mut pa, mut pb) = (a + i as isize * stride_a, b + i as isize * stride_b);
            let mut acc = typed::convert(data.get(pa));
            output[pb as usize].set(acc);
            for start in (1..n).step_by(CHUNK) {
                if start != 1 {
                    check()?;
                }
                for _ in start..n.min(start + CHUNK) {
                    pa += ds;
                    pb += dd;
                    acc = f(acc, typed::convert(data.get(pa)));
                    output[pb as usize].set(acc);
                }
            }
            lane += 1;
        }
    }
    Ok(())
}

fn float_add(a: f64, b: f64, ty: NdDtype) -> f64 {
    if ty == Float64 {
        a + b
    } else if ty == Float32 {
        (a as f32 + b as f32) as f64
    } else {
        F(a + b).cast(ty).float()
    }
}

fn quantile(
    sorted: &[Scalar],
    q: f64,
    source: NdDtype,
    ty: NdDtype,
    method: &str,
) -> Result<Scalar> {
    let n = sorted.len();
    let last = (n - 1) as f64;
    let index = match method {
        "linear" | "lower" | "higher" | "midpoint" | "nearest" => {
            if is_float(ty) {
                F(q * last).cast(ty).float()
            } else {
                q * last
            }
        }
        "interpolated_inverted_cdf" => q * n as f64 - 1.0,
        "hazen" => q * n as f64 - 0.5,
        "weibull" => q * (n as f64 + 1.0) - 1.0,
        "median_unbiased" => q * (n as f64 + 1.0 / 3.0) - 2.0 / 3.0,
        "normal_unbiased" => q * (n as f64 + 0.25) - 0.625,
        "inverted_cdf" => return Ok(sorted[(q * n as f64 - 1.0).ceil().clamp(0.0, last) as usize]),
        "closest_observation" => {
            let v = q * n as f64 - 1.5;
            let floor = v.floor();
            return Ok(sorted[(if v == floor && floor as i64 % 2 == 0 {
                floor
            } else {
                floor + 1.0
            })
            .clamp(0.0, last) as usize]);
        }
        "averaged_inverted_cdf" => {
            let v = q * n as f64;
            if v.fract() != 0.0 {
                return Ok(sorted[v.floor().clamp(0.0, last) as usize]);
            }
            return Ok(F((sorted[(v - 1.0).clamp(0.0, last) as usize].float()
                + sorted[v.clamp(0.0, last) as usize].float())
                / 2.0));
        }
        _ => return Err(format!("Unknown percentile method '{method}'.")),
    }
    .clamp(0.0, last);
    let low = index.floor() as usize;
    let high = (low + 1).min(n - 1);
    Ok(match method {
        "lower" => sorted[low],
        "higher" => sorted[index.ceil() as usize],
        "nearest" => sorted[index.round_ties_even() as usize],
        _ => {
            let a = sorted[low];
            let b = sorted[if method == "midpoint" {
                index.ceil() as usize
            } else {
                high
            }];
            let f = if method == "midpoint" {
                0.5
            } else {
                index.fract()
            };
            let diff = Sub.scalar(source, b, a);
            let scaled = Mul.scalar(ty, diff, F(if f < 0.5 { f } else { 1.0 - f }));
            if f < 0.5 {
                Add.scalar(ty, a, scaled)
            } else {
                Sub.scalar(ty, b, scaled)
            }
        }
    })
}

enum Norm {
    Vector(f64),
    Matrix { order: f64, swap: bool },
    Singular(Singular),
}

#[derive(Clone, Copy)]
enum Singular {
    Max,
    Min,
    Sum,
}

impl Norm {
    fn new(opts: &Value, layout: &Layout, groups: &Axes) -> Result<Self> {
        let ord = opts.get("ord").unwrap_or(&Value::Null);
        let axes = if opts.is_object() {
            opts.get("axis").unwrap_or(&Value::Null)
        } else {
            opts
        };
        if !axes.is_null() && !matches!(groups.indices.len(), 1 | 2) {
            return Err("norm expects one vector axis or two matrix axes.".into());
        }
        if ord.is_null() || matches!(ord.as_str(), Some("fro" | "f")) {
            if !ord.is_null() && groups.indices.len() != 2 {
                return Err("Frobenius norm needs two axes.".into());
            }
            return Ok(Self::Vector(2.0));
        }
        if ord.as_str() == Some("nuc") {
            if groups.indices.len() != 2 {
                return Err("Nuclear norm needs two axes.".into());
            }
            return Ok(Self::Singular(Singular::Sum));
        }
        let p = Scalar::parse(ord)?.float();
        match groups.indices.len() {
            1 => Ok(Self::Vector(p)),
            2 if p == 2.0 => Ok(Self::Singular(Singular::Max)),
            2 if p == -2.0 => Ok(Self::Singular(Singular::Min)),
            2 if matches!(p, 1.0 | -1.0 | f64::INFINITY | f64::NEG_INFINITY) => {
                let swap = opts.get("axis").and_then(Value::as_array).is_some_and(|a| {
                    signed_axis(&a[0], layout.dims.len()) == Ok(groups.indices[1])
                });
                Ok(Self::Matrix { order: p, swap })
            }
            _ => Err("Invalid norm order for the selected axes.".into()),
        }
    }

    fn eval(
        &self,
        layout: &Layout,
        ty: NdDtype,
        at: &impl Fn(usize) -> Scalar,
        check: Check<'_>,
    ) -> Result<f64> {
        match *self {
            Self::Singular(mode) => {
                if ty == Float16 {
                    return Err(
                        "Matrix singular-value norms require float32 or float64. Use astype first."
                            .into(),
                    );
                }
                let [m, n] = layout.dims[..] else {
                    unreachable!()
                };
                singular_norm(m, n, mode, at, check)
            }
            Self::Vector(p) => {
                let n = layout.len();
                if n == 0 && p.is_infinite() {
                    return Err("Cannot reduce an empty norm axis.".into());
                }
                let mut result = if p == f64::NEG_INFINITY {
                    f64::INFINITY
                } else {
                    0.0
                };
                for i in 0..n {
                    tick(i, check)?;
                    let x = at(i).float().abs();
                    result = if p.is_infinite() {
                        extreme(F(result), F(x), p.is_sign_positive()).float()
                    } else if p == 0.0 {
                        result + f64::from(x != 0.0)
                    } else {
                        float_add(
                            result,
                            F(if p == 2.0 { x * x } else { x.powf(p) }).cast(ty).float(),
                            ty,
                        )
                    };
                }
                Ok(if p.is_infinite() || p == 0.0 {
                    result
                } else if p == 2.0 {
                    result.sqrt()
                } else {
                    result.powf(1.0 / p)
                })
            }
            Self::Matrix { order, swap } => {
                let rows = order.is_infinite() != swap;
                let [m, n] = layout.dims[..] else {
                    unreachable!()
                };
                let (outer, inner) = if rows { (m, n) } else { (n, m) };
                if outer == 0 {
                    return Err("Cannot reduce an empty norm axis.".into());
                }
                let mut result = if order > 0.0 { 0.0 } else { f64::INFINITY };
                for i in 0..outer {
                    let mut sum = 0.0;
                    for j in 0..inner {
                        tick(i * inner + j, check)?;
                        sum = float_add(
                            sum,
                            at(if rows { i * n + j } else { j * n + i }).float().abs(),
                            ty,
                        );
                    }
                    result = extreme(F(result), F(sum), order > 0.0).float();
                }
                Ok(result)
            }
        }
    }
}

/// One-sided Jacobi rotations orthogonalize the columns. Their lengths are the singular values.
fn singular_norm(
    m: usize,
    n: usize,
    mode: Singular,
    at: &impl Fn(usize) -> Scalar,
    check: Check<'_>,
) -> Result<f64> {
    let (rows, cols) = (m.max(n), m.min(n));
    if cols == 0 {
        return if matches!(mode, Singular::Sum) {
            Ok(0.0)
        } else {
            Err("Cannot reduce an empty norm axis.".into())
        };
    }
    if rows.saturating_mul(cols).saturating_mul(cols) > MAX_ELEMENTS {
        return Err("ctx.nd matrix norm work limit exceeded.".into());
    }
    let mut data = reserve(rows * cols)?;
    let mut scale = 0.0f64;
    for col in 0..cols {
        for row in 0..rows {
            tick(col * rows + row, check)?;
            let v = at(if m >= n { row * n + col } else { col * n + row }).float();
            if !v.is_finite() {
                return Err("Matrix singular-value norm requires finite values.".into());
            }
            scale = scale.max(v.abs());
            data.push(v);
        }
    }
    if scale == 0.0 {
        return Ok(0.0);
    }
    for (i, v) in data.iter_mut().enumerate() {
        tick(i, check)?;
        *v /= scale;
    }
    for sweep in 0..60 {
        check()?;
        let mut changed = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (head, tail) = data.split_at_mut(q * rows);
                let a = &mut head[p * rows..(p + 1) * rows];
                let b = &mut tail[..rows];
                let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
                for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                    if i != 0 || rows >= 4096 {
                        tick(i, check)?;
                    }
                    aa = x.mul_add(x, aa);
                    bb = y.mul_add(y, bb);
                    ab = x.mul_add(y, ab);
                }
                if ab.abs() <= f64::EPSILON * 4.0 * aa.sqrt() * bb.sqrt() {
                    continue;
                }
                let z = (bb - aa) / (2.0 * ab);
                let t = z.signum() / (z.abs() + z.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                for (i, (x, y)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
                    if i != 0 || rows >= 4096 {
                        tick(i, check)?;
                    }
                    (*x, *y) = (c.mul_add(*x, -s * *y), s.mul_add(*x, c * *y));
                }
                changed = true;
            }
            tick(p, check)?;
        }
        if !changed {
            break;
        }
        if sweep == 59 {
            return Err("Matrix singular-value norm did not converge.".into());
        }
    }
    let mut value = if matches!(mode, Singular::Min) {
        f64::INFINITY
    } else {
        0.0
    };
    for col in data.chunks_exact(rows) {
        let mut sum = 0.0;
        for (i, &x) in col.iter().enumerate() {
            tick(i, check)?;
            sum = x.mul_add(x, sum);
        }
        let singular = sum.sqrt();
        value = match mode {
            Singular::Max => value.max(singular),
            Singular::Min => value.min(singular),
            Singular::Sum => value + singular,
        };
    }
    Ok(value * scale)
}
