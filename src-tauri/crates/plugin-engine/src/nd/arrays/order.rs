use super::*;
use shape::Operand;
use std::cmp::Ordering;
use typed::{chunks, with_dtype, words, words_mut, Element, Typed, CHUNK};
use value::{promote, signed_axis};
use NdDtype::*;
use Scalar::Int as I;

pub(super) fn sort_checked<T: Copy>(
    values: &mut [T],
    mut cmp: impl FnMut(T, T) -> Ordering,
    check: Check<'_>,
) -> Result<()> {
    const CHUNK: usize = 4096;
    for chunk in values.chunks_mut(CHUNK) {
        check()?;
        chunk.sort_unstable_by(|a, b| cmp(*a, *b));
    }
    merge_runs(values, CHUNK, |a, b| Ok(cmp(a, b)), check)
}

fn merge_runs<T: Copy>(
    values: &mut [T],
    mut run: usize,
    mut cmp: impl FnMut(T, T) -> Result<Ordering>,
    check: Check<'_>,
) -> Result<()> {
    if values.len() <= run {
        return Ok(());
    }
    let mut temp = reserve(values.len())?;
    while run < values.len() {
        temp.clear();
        for chunk in values.chunks(2 * run) {
            let (left, right) = chunk.split_at(chunk.len().min(run));
            let (mut a, mut b) = (0, 0);
            while a < left.len() || b < right.len() {
                tick(temp.len(), check)?;
                if b == right.len() || (a < left.len() && cmp(left[a], right[b])?.is_le()) {
                    temp.push(left[a]);
                    a += 1;
                } else {
                    temp.push(right[b]);
                    b += 1;
                }
            }
        }
        for (dest, src) in values.chunks_mut(4096).zip(temp.chunks(4096)) {
            check()?;
            dest.copy_from_slice(src);
        }
        run *= 2;
    }
    Ok(())
}

fn axis_option(opts: &Value, default: Value, rank: usize) -> Result<Option<usize>> {
    let axis = if opts.is_object() {
        opts.get("axis").unwrap_or(&default)
    } else {
        opts
    };
    if axis.is_null() {
        return Ok(None);
    }
    signed_axis(axis, rank).map(Some)
}

impl Runtime {
    pub(super) fn order(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let av = arg(args, 0);
        let bv = arg(args, 1);
        if matches!(op, "concatenate" | "stack" | "vstack" | "dstack") {
            let out = self.join(seq, op, av, bv, check)?;
            return self.store(seq, out);
        }
        if op == "lexsort" {
            return self.lexsort(seq, av, bv, check);
        }
        let a = self.operand(seq, av, check)?;
        let layout = a.broadcast(a.dims())?;
        if op == "unique" {
            let (first, extra) = self.unique(&a, &layout, bv, check)?;
            let first = self.store(seq, first)?;
            if extra.is_empty() {
                return Ok(first);
            }
            let mut values = vec![first];
            for item in extra {
                values.push(self.store(seq, item)?);
            }
            return Ok(Value::Array(values));
        }
        let result = match op {
            "repeat" => self.repeat(seq, &a, &layout, bv, arg(args, 2), check)?,
            "searchsorted" => self.searchsorted(seq, &a, &layout, bv, arg(args, 2), check)?,
            _ => {
                let default = json!(-1);
                let opts = if bv.is_null() && args.len() == 1 {
                    &default
                } else {
                    bv
                };
                let mut stable = opts.get("stable").and_then(Value::as_bool).unwrap_or(false);
                if let Some(kind) = opts.get("kind").and_then(Value::as_str) {
                    if !matches!(kind, "stable" | "mergesort" | "quicksort" | "heapsort") {
                        return Err(format!("Unknown sort kind '{kind}'."));
                    }
                    if opts.get("stable").is_some_and(|v| !v.is_null()) {
                        return Err("Pass either sort kind or stable.".into());
                    }
                    stable = matches!(kind, "stable" | "mergesort");
                }
                let axis = if layout.dims.is_empty() && op == "argsort" {
                    None
                } else {
                    axis_option(opts, default.clone(), layout.dims.len())?
                };
                if op == "sortInPlace" && axis.is_none() {
                    return Err("In-place sort needs an axis.".into());
                }
                let dims = if axis.is_none() {
                    vec![layout.len()]
                } else {
                    layout.dims.clone()
                };
                let axis = axis.unwrap_or(0);
                if op == "argsort"
                    && axis + 1 == dims.len()
                    && a.dtype() == Float32
                    && layout.contiguous()
                {
                    if let Some(input) = a.input() {
                        let result = self.radix_argsort_f32(input, dims, axis, check)?;
                        return self.store(seq, result);
                    }
                }
                let keys = self.order_keys(&a, &layout, 0, check)?;
                let raw = if let Operand::Scalar(v) = a {
                    v.bytes(a.dtype())
                } else {
                    [0; 8]
                };
                let values = if op == "argsort" {
                    None
                } else {
                    Some(a.input().unwrap_or(Input {
                        dtype: a.dtype(),
                        layout: &layout,
                        data: &raw,
                    }))
                };
                self.sorted(dims, axis, stable, &[keys], values, check)?
            }
        };
        if op == "sortInPlace" {
            let array = self.get(seq, handle(av)?)?.clone();
            if array.readonly {
                return Err("Sort destination is read-only. Call copy() before sorting.".into());
            }
            let item = array.dtype.item_size();
            let dest = self.array_bytes_mut(seq, &array, check)?;
            for (i, bytes) in result.data.chunks_exact(item).enumerate() {
                tick(i, check)?;
                let at = array.layout.position(i) * item;
                dest[at..at + item].copy_from_slice(bytes);
            }
            return Ok(Value::Null);
        }
        self.store(seq, result)
    }

    fn radix_argsort_f32(
        &self,
        input: Input<'_>,
        dims: Vec<usize>,
        axis: usize,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let width = dims[axis];
        let total = input.layout.len();
        let mut out = self.output(Int64, dims, if total == 0 { 0 } else { width * 16 })?;
        if total == 0 {
            return Ok(out);
        }
        let start = input.layout.offset as usize;
        let src = &words::<f32>(input.data)[start..start + total];
        let out_words = words_mut::<i64>(&mut out.data);
        let mut a = reserve(width)?;
        a.resize(width, (0u32, 0u32));
        let mut b = reserve(width)?;
        b.resize(width, (0u32, 0u32));
        for (row, indices) in src
            .chunks_exact(width)
            .zip(out_words.chunks_exact_mut(width))
        {
            let mut hist = [[0usize; 256]; 4];
            chunks(width, CHUNK, check, |start, len| {
                for (i, (word, pair)) in row[start..start + len]
                    .iter()
                    .zip(&mut a[start..start + len])
                    .enumerate()
                {
                    let x = word.get();
                    let bits = if x == 0.0 { 0 } else { x.to_bits() };
                    let key = if x.is_nan() {
                        u32::MAX
                    } else if bits >> 31 != 0 {
                        !bits
                    } else {
                        bits ^ (1 << 31)
                    };
                    *pair = (key, (start + i) as u32);
                    for (counts, digit) in hist.iter_mut().zip(key.to_le_bytes()) {
                        counts[digit as usize] += 1;
                    }
                }
            })?;
            for (pass, mut counts) in hist.into_iter().enumerate() {
                if counts.contains(&width) {
                    continue;
                }
                let mut pos = 0;
                for count in &mut counts {
                    let next = pos + *count;
                    *count = pos;
                    pos = next;
                }
                chunks(width, CHUNK, check, |start, len| {
                    for &(key, index) in &a[start..start + len] {
                        let slot = &mut counts[((key >> (8 * pass)) & 0xff) as usize];
                        b[*slot] = (key, index);
                        *slot += 1;
                    }
                })?;
                std::mem::swap(&mut a, &mut b);
            }
            chunks(width, CHUNK, check, |start, len| {
                for (dest, &(_, i)) in indices[start..start + len]
                    .iter_mut()
                    .zip(&a[start..start + len])
                {
                    dest.set(i64::from(i));
                }
            })?;
        }
        Ok(out)
    }

    fn sorted(
        &self,
        dims: Vec<usize>,
        axis: usize,
        stable: bool,
        keys: &[Vec<u64>],
        values: Option<Input<'_>>,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let len = shape::size(&dims)?;
        let n = dims[axis];
        let block: usize = dims[axis + 1..].iter().product();
        let ty = values.map_or(Int64, |a| a.dtype);
        let item = ty.item_size();
        let scratch = keys
            .iter()
            .map(|k| k.len() * size_of::<u64>())
            .sum::<usize>()
            + if len == 0 {
                0
            } else {
                n * size_of::<usize>() * 2
            };
        let mut out = self.output(ty, dims, scratch)?;
        if len == 0 {
            return Ok(out);
        }
        let contiguous = values.is_some_and(|a| a.layout.contiguous());
        let mut indices = reserve(n)?;
        indices.resize(n, 0);
        for lane in 0..len / n {
            let first = lane / block * n * block + lane % block;
            let index = |i| first + i * block;
            chunks(n, CHUNK, check, |start, count| {
                for (i, v) in indices[start..start + count].iter_mut().enumerate() {
                    *v = start + i;
                }
            })?;
            sort_checked(
                &mut indices,
                |i, j| {
                    let (a, b) = (index(i), index(j));
                    let order = keys
                        .iter()
                        .rev()
                        .map(|k| k[a].cmp(&k[b]))
                        .find(|o| !o.is_eq())
                        .unwrap_or(Ordering::Equal);
                    if stable {
                        order.then(i.cmp(&j))
                    } else {
                        order
                    }
                },
                check,
            )?;
            chunks(n, CHUNK, check, |start, count| match values {
                Some(v) => {
                    for (j, &from) in indices[start..start + count].iter().enumerate() {
                        let src = index(from);
                        let src = if contiguous {
                            v.layout.offset as usize + src
                        } else {
                            v.layout.position(src)
                        } * item;
                        let dest = index(start + j) * item;
                        out.data[dest..dest + item].copy_from_slice(&v.data[src..src + item]);
                    }
                }
                None => {
                    let out = words_mut::<i64>(&mut out.data);
                    for (j, &from) in indices[start..start + count].iter().enumerate() {
                        out[index(start + j)].set(from as i64);
                    }
                }
            })?;
        }
        Ok(out)
    }

    fn order_keys(
        &self,
        input: &Operand<'_>,
        layout: &Layout,
        occupied: usize,
        check: Check<'_>,
    ) -> Result<Vec<u64>> {
        let n = layout.len();
        self.budget(n * size_of::<u64>() + occupied)?;
        let mut keys = reserve(n)?;
        with_dtype!(input.dtype(), |T| typed::visit(
            Typed::<T>::operand(input),
            layout,
            check,
            |_, v| {
                keys.push(v.order_key());
            }
        ))?;
        Ok(keys)
    }

    pub(super) fn argmin_at(
        &mut self,
        seq: u64,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let indices = self.operand(seq, arg(args, 0), check)?;
        let values = self.operand(seq, arg(args, 1), check)?;
        let size = arg(args, 2).as_u64().and_then(|n| usize::try_from(n).ok())
            .ok_or("argminAt requires a nonnegative group count.")?;
        let dims = values.dims();
        if dims.len() != 1 || indices.dims() != dims
            || matches!(indices.dtype(), Bool) || value::is_float(indices.dtype())
        {
            return Err("argminAt requires matching one-dimensional values and integer group indices.".into());
        }
        let tie_arg = arg(args, 3);
        let ties = if tie_arg.is_null() { None } else { Some(self.operand(seq, tie_arg, check)?) };
        if ties.as_ref().is_some_and(|input| input.dims() != dims) {
            return Err("argminAt tie-break keys must match the values shape.".into());
        }
        let mut out = self.output(Int32, vec![size], 0)?;
        for part in out.data.chunks_mut(CHUNK) {
            check()?;
            part.fill(0xff);
        }
        let keys = self.order_keys(&values, &values.broadcast(dims)?, out.data.len(), check)?;
        let ties = ties.map(|key| {
            self.order_keys(&key, &key.broadcast(dims)?, out.data.len() + keys.len() * size_of::<u64>(), check)
        }).transpose()?;
        let priority = |i: usize| (keys[i], ties.as_ref().map_or(0, |keys| keys[i]));
        let winners = words_mut::<i32>(&mut out.data);
        let layout = indices.broadcast(dims)?;
        let mut invalid = false;
        with_dtype!(indices.dtype(), |T| typed::visit(
            Typed::<T>::operand(&indices),
            &layout,
            check,
            |i, group| {
                let slot = usize::try_from(group.int()).ok().and_then(|group| winners.get_mut(group));
                if let Some(slot) = slot {
                    let previous = slot.get();
                    if previous < 0 || priority(i) < priority(previous as usize) {
                        slot.set(i as i32);
                    }
                } else {
                    invalid = true;
                }
            }
        ))?;
        if invalid {
            return Err("argminAt group index is out of range.".into());
        }
        self.store(seq, out)
    }

    fn lexsort(
        &mut self,
        seq: u64,
        values: &Value,
        opts: &Value,
        check: Check<'_>,
    ) -> Result<Value> {
        let keys = values.as_array().ok_or("lexsort expects a list of keys.")?;
        let inputs = keys
            .iter()
            .map(|v| self.operand(seq, v, check))
            .collect::<Result<Vec<_>>>()?;
        let dims = inputs
            .first()
            .ok_or("lexsort needs at least one key.")?
            .dims();
        if inputs.iter().any(|v| v.dims() != dims) {
            return Err("lexsort keys must all have the same shape.".into());
        }
        if dims.is_empty() {
            return Ok(json!(0));
        }
        let default = json!(-1);
        let axis = axis_option(
            if opts.is_null() { &default } else { opts },
            default.clone(),
            dims.len(),
        )?
        .ok_or("lexsort needs an axis.")?;
        let mut keys = Vec::with_capacity(inputs.len());
        let bytes_per_key = shape::size(dims)? * size_of::<u64>();
        for (i, input) in inputs.iter().enumerate() {
            keys.push(self.order_keys(input, &input.broadcast(dims)?, i * bytes_per_key, check)?);
        }
        let result = self.sorted(dims.to_vec(), axis, true, &keys, None, check)?;
        self.store(seq, result)
    }

    fn join(
        &self,
        seq: u64,
        op: &str,
        av: &Value,
        opts: &Value,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let values = av.as_array().ok_or("Expected a list of arrays to join.")?;
        let operands = values
            .iter()
            .map(|v| self.operand(seq, v, check))
            .collect::<Result<Vec<_>>>()?;
        let mut ty = operands
            .iter()
            .map(Operand::dtype)
            .reduce(promote)
            .ok_or("Cannot join an empty list.")?;
        ty = dtype(if opts.is_object() { opts } else { &Value::Null }, ty)?;
        for input in &operands {
            value::check_cast(input.dtype(), ty, opts, "same_kind")?;
        }
        let mut layouts = operands
            .iter()
            .map(|v| v.broadcast(v.dims()))
            .collect::<Result<Vec<_>>>()?;
        if matches!(op, "vstack" | "dstack") {
            for l in &mut layouts {
                if l.dims.len() < 2 {
                    l.dims = vec![1, l.len()];
                    l.strides = vec![0, l.strides.first().copied().unwrap_or(0)];
                }
                if op == "dstack" && l.dims.len() == 2 {
                    l.dims.push(1);
                    l.strides.push(0);
                }
            }
        }
        let rank = layouts[0].dims.len() + usize::from(op == "stack");
        let default_axis = json!(0);
        let axis = match op {
            "vstack" => Some(0),
            "dstack" => Some(2),
            _ => axis_option(
                if opts.is_i64() || opts.is_object() {
                    opts
                } else {
                    &default_axis
                },
                default_axis.clone(),
                rank,
            )?,
        };
        let mut dims = layouts[0].dims.clone();
        if op == "stack" {
            let axis = axis.ok_or("stack requires an axis.")?;
            if layouts.iter().any(|l| l.dims != dims) {
                return Err("stack inputs must have the same shape.".into());
            }
            dims.insert(axis, operands.len());
            let block: usize = dims[axis + 1..].iter().product();
            if let Some(inputs) = operands.iter().map(Operand::input).collect::<Option<Vec<_>>>() {
                let item = ty.item_size();
                let span = block * item;
                if span <= CHUNK / inputs.len()
                    && inputs.iter().all(|input| input.dtype == ty && input.layout.contiguous())
                {
                    let mut out = self.output(ty, dims, 0)?;
                    if out.data.is_empty() {
                        return Ok(out);
                    }
                    let stride = span * inputs.len();
                    chunks(out.data.len() / stride, (CHUNK / stride).max(1), check, |offset, len| {
                        for row in offset..offset + len {
                            for (part, input) in inputs.iter().enumerate() {
                                let src = input.layout.offset as usize * item + row * span;
                                let dst = row * stride + part * span;
                                out.data[dst..dst + span].copy_from_slice(&input.data[src..src + span]);
                            }
                        }
                    })?;
                    return Ok(out);
                }
            }
            return self.generate(ty, dims, check, |i| {
                let part = i / block % operands.len();
                let cell = i / (block * operands.len()) * block + i % block;
                Ok(operands[part].at(layouts[part].position(cell)))
            });
        }
        let axis = if let Some(axis) = axis {
            if layouts.iter().any(|l| {
                l.dims.len() != dims.len()
                    || l.dims
                        .iter()
                        .zip(&dims)
                        .enumerate()
                        .any(|(i, (a, b))| i != axis && a != b)
            }) {
                return Err("Join input shapes differ outside the join axis.".into());
            }
            axis
        } else {
            dims = vec![0];
            0
        };
        let flat =
            opts.is_object() && opts.get("axis").is_some_and(Value::is_null) && op == "concatenate";
        let mut ends = Vec::new();
        let mut total = 0usize;
        for l in &layouts {
            total = total
                .checked_add(if flat { l.len() } else { l.dims[axis] })
                .ok_or("Join size overflows.")?;
            ends.push(total);
        }
        dims[axis] = total;
        let block: usize = dims[axis + 1..].iter().product();
        self.generate(ty, dims, check, |i| {
            let along = i / block % total;
            let part = ends.partition_point(|&end| end <= along);
            let start = if part == 0 { 0 } else { ends[part - 1] };
            let cell =
                (i / (block * total) * (ends[part] - start) + along - start) * block + i % block;
            Ok(operands[part].at(layouts[part].position(cell)))
        })
    }

    fn repeat(
        &self,
        seq: u64,
        a: &Operand<'_>,
        layout: &Layout,
        bv: &Value,
        opts: &Value,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let repeats = self.operand(seq, bv, check)?;
        let rl = repeats.broadcast(repeats.dims())?;
        if rl.dims.len() > 1 {
            return Err("repeat counts must be a scalar or a one-dimensional array.".into());
        }
        let axis = axis_option(opts, Value::Null, layout.dims.len())?;
        let mut dims = if axis.is_none() {
            vec![layout.len()]
        } else {
            layout.dims.clone()
        };
        let axis = axis.unwrap_or(0);
        let n = dims[axis];
        if rl.len() != n && rl.len() != 1 {
            return Err("repeat counts cannot broadcast to the selected axis.".into());
        }
        let mut ends = Vec::new();
        let count = |i| {
            usize::try_from(repeats.at(rl.position(i)).integer()?)
                .map_err(|_| "Repeat counts must be nonnegative.".to_string())
        };
        let width = if rl.len() == 1 { count(0)? } else { 0 };
        let total = if rl.len() == 1 {
            n.checked_mul(width).ok_or("Repeat size overflows.")?
        } else {
            self.budget(n * size_of::<usize>())?;
            ends = reserve(n)?;
            let mut total = 0usize;
            for i in 0..n {
                tick(i, check)?;
                total = total
                    .checked_add(count(i)?)
                    .ok_or("Repeat size overflows.")?;
                ends.push(total);
            }
            total
        };
        dims[axis] = total;
        let block: usize = dims[axis + 1..].iter().product();
        self.budget(shape::size(&dims)? * a.dtype().item_size() + ends.len() * size_of::<usize>())?;
        self.generate(a.dtype(), dims, check, |i| {
            let along = i / block % total;
            let from = if rl.len() == 1 {
                along / width
            } else {
                ends.partition_point(|&end| end <= along)
            };
            Ok(a.at(layout.position((i / (block * total) * n + from) * block + i % block)))
        })
    }

    fn searchsorted(
        &self,
        seq: u64,
        a: &Operand<'_>,
        layout: &Layout,
        bv: &Value,
        opts: &Value,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        if layout.dims.len() != 1 {
            return Err("searchsorted needs a one-dimensional input.".into());
        }
        let b = self.operand(seq, bv, check)?;
        let bl = b.broadcast(b.dims())?;
        let right = match opts.get("side").unwrap_or(opts).as_str().unwrap_or("left") {
            "left" => false,
            "right" => true,
            _ => return Err("searchsorted side must be left or right.".into()),
        };
        let n = layout.len();
        let mut sorter = Vec::new();
        if let Some(v) = opts.get("sorter").filter(|v| !v.is_null()) {
            let s = self.operand(seq, v, check)?;
            if s.dims() != layout.dims {
                return Err("searchsorted sorter must have the input shape.".into());
            }
            let l = s.broadcast(s.dims())?;
            self.budget(n * size_of::<usize>())?;
            sorter = reserve(n)?;
            for i in 0..n {
                tick(i, check)?;
                let j = s.at(l.position(i)).integer()?;
                if j < 0 || j >= n as i64 {
                    return Err("searchsorted sorter index is out of range.".into());
                }
                sorter.push(j as usize);
            }
        }
        self.generate(Int64, bl.dims.clone(), check, |i| {
            let key = b.at(bl.position(i));
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let v = a.at(layout.position(sorter.get(mid).copied().unwrap_or(mid)));
                let cmp = v.order(key);
                if cmp.is_lt() || (right && cmp.is_eq()) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            Ok(I(lo as i64))
        })
    }

    fn unique(
        &self,
        a: &Operand<'_>,
        layout: &Layout,
        opts: &Value,
        check: Check<'_>,
    ) -> Result<(NdBuffer, Vec<NdBuffer>)> {
        let axis = axis_option(opts, Value::Null, layout.dims.len())?;
        let (n, width, suffix) = if let Some(i) = axis {
            (
                layout.dims[i],
                layout
                    .dims
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| i != j)
                    .map(|(_, d)| d)
                    .product(),
                layout.dims[i + 1..].iter().product(),
            )
        } else {
            (layout.len(), 1, 1)
        };
        let at = |i, j| a.at(layout.position(j / suffix * n * suffix + i * suffix + j % suffix));
        let equal_nan = axis.is_none()
            && opts
                .get("equalNan")
                .and_then(Value::as_bool)
                .unwrap_or(true);
        let mut groups = Vec::new();
        let ret_index = opts
            .get("returnIndex")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ret_inv = opts
            .get("returnInverse")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ret_counts = opts
            .get("returnCounts")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        self.budget(n * (size_of::<usize>() * 5 + 8) + layout.len() * a.dtype().item_size())?;
        let mut indices = reserve(n)?;
        for i in 0..n {
            tick(i, check)?;
            indices.push(i);
        }
        let cmp = |i, j| {
            (0..width)
                .map(|k| at(i, k).order(at(j, k)))
                .find(|o| !o.is_eq())
                .unwrap_or(Ordering::Equal)
        };
        if width <= 64 {
            sort_checked(&mut indices, |i, j| cmp(i, j).then(i.cmp(&j)), check)?;
        } else {
            // Comparisons of wide equal rows can dominate the work of sorting.
            merge_runs(
                &mut indices,
                1,
                |i, j| {
                    for k in 0..width {
                        tick(k, check)?;
                        let order = at(i, k).order(at(j, k));
                        if !order.is_eq() {
                            return Ok(order);
                        }
                    }
                    Ok(i.cmp(&j))
                },
                check,
            )?;
        }
        let mut counts = reserve(n)?;
        let mut inverse = if ret_inv { reserve(n)? } else { Vec::new() };
        if ret_inv {
            inverse.resize(n, 0usize);
        }
        for (i, &index) in indices.iter().enumerate() {
            tick(i, check)?;
            let same = if let Some(&prev) = groups.last() {
                let mut same = true;
                for k in 0..width {
                    tick(k, check)?;
                    let a = at(index, k);
                    let b = at(prev, k);
                    if a.partial(b) != Some(Ordering::Equal) && !(equal_nan && a.nan() && b.nan()) {
                        same = false;
                        break;
                    }
                }
                same
            } else {
                false
            };
            if !same {
                groups.push(index);
                counts.push(0usize);
            }
            let group = groups.len() - 1;
            counts[group] += 1;
            if ret_inv {
                inverse[index] = group;
            }
        }
        let mut dims = layout.dims.clone();
        let count = groups.len();
        if let Some(i) = axis {
            dims[i] = count;
        } else {
            dims = vec![count];
        }
        let out = self.generate(a.dtype(), dims, check, |i| {
            Ok(at(
                groups[i / suffix % count],
                i / (suffix * count) * suffix + i % suffix,
            ))
        })?;
        let inverse_shape = if axis.is_none() {
            layout.dims.clone()
        } else {
            vec![n]
        };
        let mut extra = Vec::new();
        for (flag, xs, shape) in [
            (ret_index, &groups, vec![count]),
            (ret_inv, &inverse, inverse_shape),
            (ret_counts, &counts, vec![count]),
        ] {
            if flag {
                extra.push(self.generate(Int64, shape, check, |i| Ok(I(xs[i] as i64)))?);
            }
        }
        Ok((out, extra))
    }
}
