use super::*;
use shape::{broadcast, Operand};
use typed::{chunks, with_dtype, words_mut, Element, Typed, CHUNK};
use value::{promote_weak, signed_axis};
use NdDtype::*;

enum Selection {
    Basic(Layout),
    Advanced {
        dims: Vec<usize>,
        offsets: Vec<usize>,
    },
}

impl Selection {
    fn dims(&self) -> &[usize] {
        match self {
            Self::Basic(layout) => &layout.dims,
            Self::Advanced { dims, .. } => dims,
        }
    }

    fn position(&self, i: usize) -> usize {
        match self {
            Self::Basic(layout) => layout.position(i),
            Self::Advanced { offsets, .. } => offsets[i],
        }
    }
}

impl Runtime {
    pub(super) fn index(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let av = arg(args, 0);
        let bv = arg(args, 1);
        let cv = arg(args, 2);
        if op == "nonzero" || (op == "where" && args.len() == 1) {
            return self.nonzero(seq, av, check);
        }
        if op == "where" {
            let condition = self.operand(seq, av, check)?;
            let x = self.operand(seq, bv, check)?;
            let y = self.operand(seq, cv, check)?;
            let dims = broadcast(condition.dims(), &broadcast(x.dims(), y.dims())?)?;
            let ty = promote_weak(x.dtype(), x.weak(), y.dtype(), y.weak());
            let bytes = shape::size(&dims)? * ty.item_size();
            let lc = typed::Coerced::new(&condition, Bool, &dims, self, bytes, check)?;
            let lx = typed::Coerced::new(&x, ty, &dims, self, bytes + lc.len_bytes(), check)?;
            let ly = typed::Coerced::new(
                &y,
                ty,
                &dims,
                self,
                bytes + lc.len_bytes() + lx.len_bytes(),
                check,
            )?;
            let mut out =
                self.output(ty, dims, lc.len_bytes() + lx.len_bytes() + ly.len_bytes())?;
            with_dtype!(ty, |T| typed::zip3(
                lc.typed::<typed::Boolean>(),
                lx.typed::<T>(),
                ly.typed::<T>(),
                [lc.layout(), lx.layout(), ly.layout()],
                words_mut::<T>(&mut out.data),
                check,
                |condition, x, y| if condition.truth() { x } else { y }
            ))?;
            return self.store(seq, out);
        }
        if op == "take" {
            return self.take(seq, av, bv, cv, check);
        }
        let array = self.get(seq, handle(av)?)?.clone();
        if array.layout.contiguous()
            && matches!(op, "get" | "set")
            && !bv.is_string()
            && !bv.is_i64()
        {
            if let Some(result) = self.index_contiguous(seq, op, &array, bv, cv, check)? {
                return Ok(result);
            }
        }
        let selection = self.selection(seq, &array, bv, check)?;
        if op == "get" {
            if let Selection::Basic(layout) = selection {
                return self.view(seq, Array { layout, ..array });
            }
            let input = self.input(seq, &array);
            let mut output = self.output(array.dtype, selection.dims().to_vec(), 0)?;
            let item = array.dtype.item_size();
            chunks(output.data.len() / item, CHUNK, check, |start, n| {
                for (i, dest) in output.data[start * item..(start + n) * item]
                    .chunks_exact_mut(item)
                    .enumerate()
                {
                    let src = selection.position(start + i) * item;
                    dest.copy_from_slice(&input.data[src..src + item]);
                }
            })?;
            return self.store(seq, output);
        }
        if array.readonly {
            return Err("Assignment destination is read-only. Call copy() before writing.".into());
        }
        let rhs = self.operand(seq, cv, check)?;
        if op == "set" {
            if let Operand::Scalar(s) = rhs {
                s.checked(array.dtype)?;
            }
        }
        let mut shape = rhs.dims();
        while shape.len() > selection.dims().len() && shape.first() == Some(&1) {
            shape = &shape[1..];
        }
        let mut layout = rhs.broadcast(rhs.dims())?;
        layout.strides.drain(..layout.dims.len() - shape.len());
        layout.dims = shape.to_vec();
        let layout = layout.broadcast(selection.dims())?;
        let item = array.dtype.item_size();
        let len = layout.len();
        let calc = if op == "addAt" {
            value::promote_weak(array.dtype, false, rhs.dtype(), rhs.weak())
        } else {
            array.dtype
        };
        let calc_item = calc.item_size();
        let bytes = len * calc_item;
        self.budget(
            bytes
                + match &selection {
                    Selection::Basic(_) => 0,
                    Selection::Advanced { offsets, .. } => offsets.len() * size_of::<usize>(),
                },
        )?;
        let mut data = self.output(calc, layout.dims.clone(), 0)?;
        if let Some(input) = rhs.input() {
            typed::cast(
                Input {
                    layout: &layout,
                    ..input
                },
                &mut data,
                check,
            )?;
        } else if let Operand::Scalar(value) = rhs {
            with_dtype!(calc, |T| typed::map(
                Typed::<T>::scalar(T::from_scalar(value)),
                &layout,
                words_mut::<T>(&mut data.data),
                check,
                |x| x
            ))?;
        }
        let data = data.data;
        let dest = self.array_bytes_mut(seq, &array, check)?;
        for i in 0..len {
            tick(i, check)?;
            let offset = selection.position(i) * item;
            if op == "addAt" {
                let a = Scalar::read(array.dtype, dest, offset / item);
                let b = Scalar::read(calc, &data, i);
                let sum = typed::Arithmetic::Add.scalar(calc, a, b);
                dest[offset..offset + item].copy_from_slice(&sum.bytes(array.dtype)[..item]);
            } else {
                dest[offset..offset + item].copy_from_slice(&data[i * item..(i + 1) * item]);
            }
        }
        Ok(Value::Null)
    }

    fn index_contiguous(
        &mut self,
        seq: u64,
        op: &str,
        array: &Array,
        bv: &Value,
        cv: &Value,
        check: Check<'_>,
    ) -> Result<Option<Value>> {
        if op == "set" && cv.get("$ndHandle").is_some() {
            return self.assign_contiguous_rows(seq, array, bv, cv, check);
        }
        let indices = self.operand(seq, bv, check)?;
        let Some(index) = indices.input() else {
            return Ok(None);
        };
        if !index.layout.contiguous() {
            return Ok(None);
        }
        let dims = &array.layout.dims;
        let il = index.layout;
        let item = array.dtype.item_size();
        let start = array.layout.offset as usize * item;
        if index.dtype == Bool && op == "get"
            && il.dims.len() <= dims.len()
            && il.dims.iter().zip(dims).all(|(&a, &b)| a == b)
        {
            let mask_start = il.offset as usize;
            let flags = &index.data[mask_start..mask_start + il.len()];
            let suffix = &dims[il.dims.len()..];
            let block = suffix.iter().product::<usize>() * item;
            if block <= CHUNK {
                let mut selected = 0;
                chunks(flags.len(), CHUNK, check, |offset, len| {
                    selected += flags[offset..offset + len].iter().filter(|&&flag| flag != 0).count();
                })?;
                let mut shape = vec![selected];
                shape.extend_from_slice(suffix);
                let mut output = self.output(array.dtype, shape, 0)?;
                if block != 0 {
                    let data = self.input(seq, array).data;
                    let mut dest = 0;
                    chunks(flags.len(), (CHUNK / block).max(1), check, |offset, len| {
                        for (i, &flag) in flags[offset..offset + len].iter().enumerate() {
                            if flag != 0 {
                                let src = start + (offset + i) * block;
                                output.data[dest..dest + block].copy_from_slice(&data[src..src + block]);
                                dest += block;
                            }
                        }
                    })?;
                }
                return self.store(seq, output).map(Some);
            }
        }
        if index.dtype == Bool && op == "set" {
            let Ok(fill) = Scalar::parse(cv) else {
                return Ok(None);
            };
            if il.dims.len() > dims.len() || il.dims.iter().zip(dims).any(|(&a, &b)| a != b) {
                return Ok(None);
            }
            if array.readonly {
                return Err(
                    "Assignment destination is read-only. Call copy() before writing.".into(),
                );
            }
            let fill = fill.checked(array.dtype)?.bytes(array.dtype);
            let mask_start = il.offset as usize;
            let mask_len = il.len();
            let block = dims[il.dims.len()..].iter().product::<usize>() * item;
            if mask_len == 0 || block == 0 {
                return Ok(Some(Value::Null));
            }
            if block > CHUNK {
                return Ok(None);
            }
            // Snapshot the mask before mutation, including when it aliases the destination.
            self.budget(mask_len)?;
            let mut mask = reserve(mask_len)?;
            mask.extend_from_slice(&index.data[mask_start..mask_start + mask_len]);
            let data = self.array_bytes_mut(seq, array, check)?;
            let data = &mut data[start..start + block * mask_len];
            chunks(mask_len, (CHUNK / block).max(1), check, |i, n| {
                let flags = &mask[i..i + n];
                let target = &mut data[i * block..(i + n) * block];
                if block == 3 && item == 1 {
                    for (&flag, row) in flags.iter().zip(target.as_chunks_mut::<3>().0) {
                        if flag != 0 {
                            *row = [fill[0]; 3];
                        }
                    }
                } else {
                    for (&flag, row) in flags.iter().zip(target.chunks_exact_mut(block)) {
                        if flag != 0 {
                            if item == 1 {
                                row.fill(fill[0]);
                            } else {
                                for cell in row.chunks_exact_mut(item) {
                                    cell.copy_from_slice(&fill[..item]);
                                }
                            }
                        }
                    }
                }
            })?;
            return Ok(Some(Value::Null));
        }
        if op != "get" || index.dtype == Bool || value::is_float(index.dtype) || dims.is_empty() {
            return Ok(None);
        }
        let mut shape = il.dims.clone();
        shape.extend_from_slice(&dims[1..]);
        let block = dims[1..].iter().product::<usize>() * item;
        if block > CHUNK {
            return Ok(None);
        }
        let mut out = self.output(array.dtype, shape, 0)?;
        let data = self.input(seq, array).data;
        let mut invalid = None;
        if il.len() != 0 {
            with_dtype!(index.dtype, |T| {
                let indices = &typed::words::<T>(index.data)[il.offset as usize..][..il.len()];
                chunks(
                    indices.len(),
                    (CHUNK / block.max(1)).max(1),
                    check,
                    |offset, n| {
                        for (i, idx) in indices[offset..offset + n].iter().enumerate() {
                            let raw = idx.get().int();
                            let row = if raw < 0 { raw + dims[0] as i64 } else { raw };
                            if !(0..dims[0] as i64).contains(&row) {
                                invalid.get_or_insert(raw);
                                continue;
                            }
                            if block != 0 {
                                let src = start + row as usize * block;
                                let dest = (offset + i) * block;
                                out.data[dest..dest + block]
                                    .copy_from_slice(&data[src..src + block]);
                            }
                        }
                    },
                )
            })?;
        }
        if let Some(idx) = invalid {
            normalize_index(idx, dims[0], "raise")?;
        }
        self.store(seq, out).map(Some)
    }

    fn assign_contiguous_rows(
        &mut self,
        seq: u64,
        array: &Array,
        indices: &Value,
        value: &Value,
        check: Check<'_>,
    ) -> Result<Option<Value>> {
        let rhs = self.get(seq, handle(value)?)?;
        if array.readonly || rhs.dtype != array.dtype || !rhs.layout.contiguous() {
            return Ok(None);
        }
        let operand = self.operand(seq, indices, check)?;
        let Some(index) = operand.input().filter(|index| index.layout.contiguous()) else {
            return Ok(None);
        };
        let dims = &array.layout.dims;
        let mask = index.dtype == Bool;
        let shape = &index.layout.dims;
        if mask && !dims.starts_with(shape)
            || !mask && (dims.is_empty() || value::is_float(index.dtype))
        {
            return Ok(None);
        }
        let suffix = &dims[if mask { shape.len() } else { 1 }..];
        let block = suffix.iter().product::<usize>() * array.dtype.item_size();
        if block > CHUNK {
            return Ok(None);
        }
        let size = index.layout.len();
        let index_start = index.layout.offset as usize;
        let bytes = rhs.layout.len() * array.dtype.item_size();
        let rows = if mask {
            let flags = &index.data[index_start..index_start + size];
            let mut count = 0;
            chunks(size, CHUNK, check, |offset, len| {
                count += flags[offset..offset + len].iter().filter(|&&flag| flag != 0).count();
            })?;
            if !rhs.layout.dims.starts_with(&[count]) || rhs.layout.dims[1..] != *suffix {
                return Ok(None);
            }
            self.budget(count * size_of::<u32>() + bytes)?;
            let mut rows = reserve::<u32>(count)?;
            chunks(size, CHUNK, check, |offset, len| {
                for (i, &flag) in flags[offset..offset + len].iter().enumerate() {
                    if flag != 0 {
                        rows.push((offset + i) as u32);
                    }
                }
            })?;
            rows
        } else {
            if !rhs.layout.dims.starts_with(shape) || rhs.layout.dims[shape.len()..] != *suffix {
                return Ok(None);
            }
            self.budget(size * size_of::<u32>() + bytes)?;
            let mut rows = reserve::<u32>(size)?;
            let mut invalid = None;
            with_dtype!(index.dtype, |T| {
                let indices = &typed::words::<T>(index.data)[index_start..index_start + size];
                chunks(size, CHUNK, check, |offset, len| {
                    for idx in &indices[offset..offset + len] {
                        let raw = idx.get().int();
                        let row = if raw < 0 { raw + dims[0] as i64 } else { raw };
                        if (0..dims[0] as i64).contains(&row) {
                            rows.push(row as u32);
                        } else {
                            invalid.get_or_insert(raw);
                        }
                    }
                })
            })?;
            if let Some(raw) = invalid {
                normalize_index(raw, dims[0], "raise")?;
            }
            rows
        };
        if block == 0 || rows.is_empty() {
            return Ok(Some(Value::Null));
        }
        // Snapshot the values and indices before writing so overlapping views retain assignment semantics.
        let mut source = reserve::<u8>(bytes)?;
        for part in self.contiguous(seq, rhs, check)?.chunks(CHUNK) {
            check()?;
            source.extend_from_slice(part);
        }
        let start = array.layout.offset as usize * array.dtype.item_size();
        let data = self.array_bytes_mut(seq, array, check)?;
        chunks(rows.len(), (CHUNK / block).max(1), check, |offset, len| {
            for (i, &row) in rows[offset..offset + len].iter().enumerate() {
                let dst = start + row as usize * block;
                let src = (offset + i) * block;
                data[dst..dst + block].copy_from_slice(&source[src..src + block]);
            }
        })?;
        Ok(Some(Value::Null))
    }

    fn selection(&self, seq: u64, a: &Array, v: &Value, check: Check<'_>) -> Result<Selection> {
        if let Some(slice) = v.as_str() {
            return Ok(Selection::Basic(slices(&a.layout, slice)?));
        }
        if v.is_i64() {
            return Ok(Selection::Basic(slices(&a.layout, &v.to_string())?));
        }
        let indices = self.operand(seq, v, check)?;
        let il = indices.broadcast(indices.dims())?;
        let dims = &a.layout.dims;
        if indices.dtype() == Bool {
            if il.dims.len() > dims.len() {
                return Err("Boolean index has too many dimensions.".into());
            }
            for (&i, &d) in il.dims.iter().zip(dims) {
                if i != 0 && i != d {
                    return Err("Boolean index shape does not match the indexed axes.".into());
                }
            }
            let suffix = &dims[il.dims.len()..];
            let block = suffix.iter().product::<usize>();
            let mut count = 0;
            for i in 0..il.len() {
                tick(i, check)?;
                count += usize::from(indices.at(il.position(i)).truth());
            }
            let mut out = vec![count];
            out.extend_from_slice(suffix);
            let n = shape::size(&out)?;
            self.budget(n * size_of::<usize>())?;
            let mut offsets = reserve(n)?;
            for i in 0..il.len() {
                tick(i, check)?;
                if indices.at(il.position(i)).truth() {
                    for j in 0..block {
                        tick(j, check)?;
                        offsets.push(a.layout.position(i * block + j));
                    }
                }
            }
            return Ok(Selection::Advanced { dims: out, offsets });
        }
        if (value::is_float(indices.dtype()) && !(v.is_array() && il.len() == 0)) || dims.is_empty()
        {
            return Err("Index arrays must contain integers or booleans, and an integer index needs an axis.".into());
        }
        let mut out = il.dims.clone();
        out.extend_from_slice(&dims[1..]);
        let n = shape::size(&out)?;
        let block = dims[1..].iter().product::<usize>();
        self.budget(n * size_of::<usize>())?;
        let mut offsets = reserve(n)?;
        for i in 0..il.len() {
            tick(i, check)?;
            let row = normalize_index(indices.at(il.position(i)).integer()?, dims[0], "raise")?;
            for j in 0..block {
                tick(j, check)?;
                offsets.push(a.layout.position(row * block + j));
            }
        }
        Ok(Selection::Advanced { dims: out, offsets })
    }

    fn take(
        &mut self,
        seq: u64,
        av: &Value,
        bv: &Value,
        opts: &Value,
        check: Check<'_>,
    ) -> Result<Value> {
        let a = self.operand(seq, av, check)?;
        let indices = self.operand(seq, bv, check)?;
        let il = indices.broadcast(indices.dims())?;
        let original = a.broadcast(a.dims())?;
        let flat = [original.len()];
        let selected = if opts.is_object() {
            opts.get("axis").unwrap_or(&Value::Null)
        } else {
            opts
        };
        let flattened = selected.is_null()
            || (original.dims.is_empty() && matches!(selected.as_i64(), Some(0 | -1)));
        let dims = if flattened { &flat[..] } else { a.dims() };
        let axis = if flattened {
            0
        } else {
            signed_axis(selected, dims.len())?
        };
        let mode = opts.get("mode").and_then(Value::as_str).unwrap_or("raise");
        if !matches!(mode, "raise" | "clip" | "wrap") {
            return Err("Invalid take mode. Use raise, clip or wrap.".into());
        }
        let mut out = dims[..axis].to_vec();
        out.extend_from_slice(&il.dims);
        out.extend_from_slice(&dims[axis + 1..]);
        let block: usize = dims[axis + 1..].iter().product();
        if value::is_float(indices.dtype()) && !(bv.is_array() && il.len() == 0) {
            return Err("take indices must be integers.".into());
        }
        let data = self.generate(a.dtype(), out, check, |i| {
            let outer = i / (block * il.len());
            let index = indices.at(il.position(i / block % il.len())).integer()?;
            let index = normalize_index(index, dims[axis], mode)?;
            Ok(a.at(original.position((outer * dims[axis] + index) * block + i % block)))
        })?;
        self.store(seq, data)
    }

    fn nonzero(&mut self, seq: u64, a: &Value, check: Check<'_>) -> Result<Value> {
        let a = self.operand(seq, a, check)?;
        let layout = a.broadcast(a.dims())?;
        if layout.dims.is_empty() {
            return Err("nonzero requires at least one axis. Reshape the scalar to [1].".into());
        }
        let mut count = 0usize;
        with_dtype!(a.dtype(), |T| typed::visit(
            Typed::<T>::operand(&a),
            &layout,
            check,
            |_, v| {
                count += usize::from(v.truth());
            }
        ))?;
        self.budget(count * 8 * layout.dims.len())?;
        let mut outputs = layout
            .dims
            .iter()
            .map(|_| self.output(Int64, vec![count], 0).map(|b| b.data))
            .collect::<Result<Vec<Vec<u8>>>>()?;
        let mut words: Vec<_> = outputs.iter_mut().map(|b| words_mut::<i64>(b)).collect();
        if let ([_, width], [ys, xs]) = (&layout.dims[..], &mut words[..]) {
            with_dtype!(a.dtype(), |T| {
                let data = Typed::<T>::operand(&a);
                let mut dest = 0;
                let mut x = 0i64;
                let mut y = 0i64;
                typed::visit(data, &layout, check, |_, v| {
                    if v.truth() {
                        ys[dest].set(y);
                        xs[dest].set(x);
                        dest += 1;
                    }
                    x += 1;
                    if x == *width as i64 {
                        x = 0;
                        y += 1;
                    }
                })
            })?;
        } else {
            let mut coords = [0i64; super::super::MAX_ND_RANK];
            let mut dest = 0;
            with_dtype!(a.dtype(), |T| typed::visit(
                Typed::<T>::operand(&a),
                &layout,
                check,
                |_, v| {
                    if v.truth() {
                        for (out, coord) in words.iter_mut().zip(coords) {
                            out[dest].set(coord);
                        }
                        dest += 1;
                    }
                    for (i, &dim) in layout.dims.iter().enumerate().rev() {
                        coords[i] += 1;
                        if coords[i] < dim as i64 {
                            break;
                        }
                        coords[i] = 0;
                    }
                }
            ))?;
        }
        let mut arrays = Vec::new();
        for data in outputs {
            arrays.push(self.store(
                seq,
                NdBuffer {
                    dtype: Int64,
                    shape: vec![count],
                    data,
                },
            )?);
        }
        Ok(Value::Array(arrays))
    }
}

fn normalize_index(index: i64, len: usize, mode: &str) -> Result<usize> {
    let n = len as i64;
    match (mode, len) {
        ("wrap", 1..) => return Ok(index.rem_euclid(n) as usize),
        ("clip", 1..) => return Ok(index.clamp(0, n - 1) as usize),
        _ => {}
    }
    let i = if index < 0 { index + n } else { index };
    if !(0..n).contains(&i) {
        return Err(format!(
            "Index {index} is out of bounds for axis size {len}."
        ));
    }
    Ok(i as usize)
}

fn slices(input: &Layout, text: &str) -> Result<Layout> {
    let text = text.trim().trim_start_matches('[').trim_end_matches(']');
    let parts = text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    let newaxis = |s: &str| matches!(s, "None" | "newaxis");
    let consuming = parts.iter().filter(|&&s| s != "..." && !newaxis(s)).count();
    let ellipses = parts.iter().filter(|&&s| s == "...").count();
    if ellipses > 1 || consuming > input.dims.len() {
        return Err("Too many indices or ellipses for the array rank.".into());
    }
    let missing = input.dims.len() - consuming;
    let mut layout = Layout {
        dims: vec![],
        strides: vec![],
        offset: input.offset,
    };
    let mut axis = 0;
    for part in parts.into_iter().chain((ellipses == 0).then_some("...")) {
        if newaxis(part) {
            layout.dims.push(1);
            layout.strides.push(0);
        } else if part == "..." {
            layout
                .dims
                .extend_from_slice(&input.dims[axis..axis + missing]);
            layout
                .strides
                .extend_from_slice(&input.strides[axis..axis + missing]);
            axis += missing;
        } else {
            let n = input.dims[axis];
            let stride = input.strides[axis];
            if part.contains(':') {
                let (start, step, len) = slice_bounds(part, n)?;
                if len != 0 {
                    layout.offset += start * stride;
                }
                layout.dims.push(len);
                layout
                    .strides
                    .push(if len <= 1 { stride } else { stride * step });
            } else {
                let at = part
                    .parse()
                    .map_err(|_| format!("Invalid slice index '{part}'."))?;
                layout.offset += normalize_index(at, n, "raise")? as isize * stride;
            }
            axis += 1;
        }
    }
    shape::size(&layout.dims)?;
    Ok(layout)
}

fn slice_bounds(text: &str, n: usize) -> Result<(isize, isize, usize)> {
    let parts = text
        .split(':')
        .map(str::trim)
        .map(|text| {
            if text.is_empty() || text == "None" {
                Ok(None)
            } else {
                text.parse::<i64>()
                    .map(Some)
                    .map_err(|_| format!("Invalid slice bound '{text}'."))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    if parts.len() > 3 {
        return Err("A slice has at most start, stop and step.".into());
    }
    let n = n as i64;
    let step = parts
        .get(2)
        .copied()
        .flatten()
        .unwrap_or(1)
        .clamp(-isize::MAX as i64, isize::MAX as i64);
    if step == 0 {
        return Err("Slice step cannot be zero.".into());
    }
    let bound = |v: Option<i64>, default| match v {
        None => default,
        Some(v) => {
            let v = if v < 0 { v + n } else { v };
            if step < 0 {
                v.clamp(-1, n - 1)
            } else {
                v.clamp(0, n)
            }
        }
    };
    let start = bound(parts[0], if step < 0 { n - 1 } else { 0 });
    let stop = bound(parts[1], if step < 0 { -1 } else { n });
    let distance = if step < 0 { start - stop } else { stop - start };
    let len = if distance <= 0 {
        0
    } else {
        (1 + (distance - 1) / step.abs()) as usize
    };
    Ok((start as isize, step as isize, len))
}
