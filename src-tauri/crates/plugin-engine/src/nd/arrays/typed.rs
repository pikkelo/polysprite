//! Typed array loops. Only the call boundary resolves dtypes and converts scalar arguments.

use super::*;
use half::f16;

pub(super) const CHUNK: usize = 64 * 1024;

#[derive(Clone, Copy, Default, PartialEq, PartialOrd)]
#[repr(transparent)]
pub(super) struct Boolean(pub u8);

// Only transparent wrappers of integer and IEEE floating types implement this private trait.
// All bit patterns of these types are valid, including noncanonical wire booleans.
/// # Safety
/// Implementors have no padding and every bit pattern is a valid value.
pub(super) unsafe trait Element: Copy + Default + PartialOrd {
    const FLOAT: bool = false;
    fn little_endian(self) -> Self {
        self
    }
    fn int(self) -> i64;
    fn float(self) -> f64 {
        self.int() as f64
    }
    fn truth(self) -> bool {
        self.int() != 0
    }
    fn nan(self) -> bool {
        false
    }
    fn finite(self) -> bool {
        true
    }
    fn from_int(x: i64) -> Self;
    fn from_float(x: f64) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    #[inline]
    fn order_key(self) -> u64 {
        if !Self::FLOAT {
            return self.int() as u64 ^ (1 << 63);
        }
        let x = self.float();
        if x.is_nan() {
            return u64::MAX;
        }
        let bits = if x == 0.0 { 0 } else { x.to_bits() };
        if bits >> 63 != 0 {
            !bits
        } else {
            bits ^ (1 << 63)
        }
    }
    #[inline]
    fn negated(self) -> Self {
        if Self::FLOAT {
            Self::from_float(-self.float())
        } else {
            Self::from_int(self.int().wrapping_neg())
        }
    }
    fn scalar(self) -> Scalar {
        if Self::FLOAT {
            Scalar::Float(self.float())
        } else {
            Scalar::Int(self.int())
        }
    }
    fn from_scalar(value: Scalar) -> Self {
        match value {
            Scalar::Int(x) => Self::from_int(x),
            Scalar::Bool(x) => Self::from_int(i64::from(x)),
            Scalar::Float(x) => Self::from_float(x),
        }
    }
}

unsafe impl Element for Boolean {
    #[inline]
    fn little_endian(self) -> Self {
        Self(u8::from(self.truth()))
    }
    #[inline]
    fn int(self) -> i64 {
        i64::from(self.truth())
    }
    #[inline]
    fn truth(self) -> bool {
        self.0 != 0
    }
    fn scalar(self) -> Scalar {
        Scalar::Bool(self.truth())
    }
    #[inline]
    fn from_int(x: i64) -> Self {
        Self(u8::from(x != 0))
    }
    #[inline]
    fn from_float(x: f64) -> Self {
        Self(u8::from(x != 0.0))
    }
    #[inline]
    fn add(self, b: Self) -> Self {
        Self(u8::from(self.truth() || b.truth()))
    }
    #[inline]
    fn sub(self, _: Self) -> Self {
        unreachable!("boolean subtraction was validated")
    }
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self(u8::from(self.truth() && b.truth()))
    }
}

macro_rules! int_element {
    ($t:ty, $upper:expr, $lower:expr, $invalid:expr) => {
        unsafe impl Element for $t {
            #[inline]
            fn little_endian(self) -> Self {
                self.to_le()
            }
            #[inline]
            fn int(self) -> i64 {
                self as i64
            }
            #[inline]
            fn from_int(x: i64) -> Self {
                x as Self
            }
            #[inline]
            fn from_float(x: f64) -> Self {
                if ($lower..$upper).contains(&x) {
                    x as i64 as Self
                } else {
                    $invalid
                }
            }
            #[inline]
            fn add(self, b: Self) -> Self {
                self.wrapping_add(b)
            }
            #[inline]
            fn sub(self, b: Self) -> Self {
                self.wrapping_sub(b)
            }
            #[inline]
            fn mul(self, b: Self) -> Self {
                self.wrapping_mul(b)
            }
        }
    };
}
int_element!(u8, 2147483648.0, -2147483649.0, 0);
int_element!(i8, 2147483648.0, -2147483649.0, 0);
int_element!(u16, 2147483648.0, -2147483649.0, 0);
int_element!(i16, 2147483648.0, -2147483649.0, 0);
int_element!(u32, 9223372036854775808.0, -9223372036854775808.0, 0);
int_element!(i32, 2147483648.0, -2147483649.0, i32::MIN);
int_element!(i64, 9223372036854775808.0, -9223372036854775808.0, i64::MIN);

macro_rules! float_element {
    ($t:ty, $to_f64:expr, $from_f64:expr, $from_int:expr) => {
        unsafe impl Element for $t {
            const FLOAT: bool = true;
            #[inline]
            fn little_endian(self) -> Self {
                Self::from_bits(self.to_bits().to_le())
            }
            #[inline]
            fn int(self) -> i64 {
                self.float() as i64
            }
            #[inline]
            fn float(self) -> f64 {
                ($to_f64)(self)
            }
            #[inline]
            fn truth(self) -> bool {
                self != Self::default()
            }
            #[inline]
            fn nan(self) -> bool {
                self.is_nan()
            }
            #[inline]
            fn finite(self) -> bool {
                self.is_finite()
            }
            #[inline]
            fn from_int(x: i64) -> Self {
                ($from_int)(x)
            }
            #[inline]
            fn from_float(x: f64) -> Self {
                ($from_f64)(x)
            }
            #[inline]
            fn add(self, b: Self) -> Self {
                self + b
            }
            #[inline]
            fn sub(self, b: Self) -> Self {
                self - b
            }
            #[inline]
            fn mul(self, b: Self) -> Self {
                self * b
            }
        }
    };
}
float_element!(f16, f16::to_f64, f16::from_f64, |v| f16::from_f64(v as f64));
float_element!(f32, |v| v as f64, |v| v as f32, |v| v as f32);
float_element!(f64, |v| v, |v| v, |v| v as f64);

macro_rules! with_dtype {
    ($dtype:expr, |$t:ident| $body:expr) => {{
        use super::NdDtype::*;
        match $dtype {
            Bool => {
                type $t = super::typed::Boolean;
                $body
            }
            Uint8 => {
                type $t = u8;
                $body
            }
            Int8 => {
                type $t = i8;
                $body
            }
            Uint16 => {
                type $t = u16;
                $body
            }
            Int16 => {
                type $t = i16;
                $body
            }
            Uint32 => {
                type $t = u32;
                $body
            }
            Int32 => {
                type $t = i32;
                $body
            }
            Int64 => {
                type $t = i64;
                $body
            }
            Float16 => {
                type $t = half::f16;
                $body
            }
            Float32 => {
                type $t = f32;
                $body
            }
            Float64 => {
                type $t = f64;
                $body
            }
        }
    }};
}
pub(super) use with_dtype;

#[derive(Clone, Copy)]
pub(super) enum Arithmetic {
    Add,
    Sub,
    Mul,
}

impl Arithmetic {
    pub fn scalar(self, ty: NdDtype, a: Scalar, b: Scalar) -> Scalar {
        with_dtype!(ty, |T| {
            let (a, b) = (T::from_scalar(a), T::from_scalar(b));
            match self {
                Self::Add => a.add(b),
                Self::Sub => a.sub(b),
                Self::Mul => a.mul(b),
            }
            .scalar()
        })
    }
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
pub(super) struct Word<T: Element>(T);

impl<T: Element> Word<T> {
    #[inline]
    pub fn get(self) -> T {
        self.0.little_endian()
    }
    #[inline]
    pub fn set(&mut self, x: T) {
        self.0 = x.little_endian();
    }
}

pub(super) fn words<T: Element>(bytes: &[u8]) -> &[Word<T>] {
    // SAFETY: Word has byte alignment and no padding, and every bit pattern is valid.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size_of::<T>()) }
}

pub(super) fn words_mut<T: Element>(bytes: &mut [u8]) -> &mut [Word<T>] {
    // SAFETY: As in words(), with the original exclusive borrow preserved.
    unsafe {
        std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len() / size_of::<T>())
    }
}

impl Runtime {
    pub(super) fn output(
        &self,
        dtype: NdDtype,
        shape: Vec<usize>,
        scratch: usize,
    ) -> Result<NdBuffer> {
        let bytes = shape::size(&shape)? * dtype.item_size();
        self.budget(bytes + scratch)?;
        let mut data = reserve(bytes)?;
        data.resize(bytes, 0);
        Ok(NdBuffer { dtype, shape, data })
    }
}

/// Walk all inputs together in C order. Adjacent axes with the same stride relationship
/// collapse into one lane. Only lane boundaries advance the outer odometer.
pub(super) struct Lanes<const N: usize> {
    outer: Vec<(usize, [isize; N])>,
    coordinates: [usize; super::super::MAX_ND_RANK],
    offset: [isize; N],
    pub width: usize,
    pub stride: [isize; N],
    left: usize,
}

impl<const N: usize> Lanes<N> {
    pub fn new(dims: &[usize], layouts: [&Layout; N]) -> Self {
        let mut outer = Vec::new();
        let mut width = 1;
        let mut stride = [0; N];
        for (axis, &dim) in dims.iter().enumerate().rev() {
            if dim <= 1 {
                continue;
            }
            let axis_strides = layouts.map(|layout| layout.strides[axis]);
            if width == 1 {
                width = dim;
                stride = axis_strides;
            } else if outer.is_empty()
                && (0..N).all(|i| axis_strides[i] == stride[i] * width as isize)
            {
                width *= dim;
            } else {
                outer.push((dim, axis_strides));
            }
        }
        Self {
            outer,
            coordinates: [0; super::super::MAX_ND_RANK],
            offset: layouts.map(|l| l.offset),
            width,
            stride,
            left: dims.iter().product::<usize>() / width,
        }
    }
}

impl<const N: usize> Iterator for Lanes<N> {
    type Item = [isize; N];
    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let at = self.offset;
        for ((dim, strides), coord) in self.outer.iter().zip(&mut self.coordinates) {
            *coord += 1;
            if *coord != *dim {
                for (offset, stride) in self.offset.iter_mut().zip(strides) {
                    *offset += stride;
                }
                break;
            }
            *coord = 0;
            for (offset, stride) in self.offset.iter_mut().zip(strides) {
                *offset -= stride * (*dim as isize - 1);
            }
        }
        Some(at)
    }
}

/// A short lane can be part of a large operation. Poll by total elements, not by lane.
pub(super) fn chunks(
    mut len: usize,
    width: usize,
    check: Check<'_>,
    mut f: impl FnMut(usize, usize),
) -> Result<()> {
    let mut start = 0;
    while len != 0 {
        check()?;
        let n = len.min(width);
        f(start, n);
        start += n;
        len -= n;
    }
    Ok(())
}

pub(super) fn visit<T: Element>(
    data: Typed<'_, T>,
    layout: &Layout,
    check: Check<'_>,
    mut f: impl FnMut(usize, T),
) -> Result<()> {
    let lanes = Lanes::new(&layout.dims, [layout]);
    let (width, [step]) = (lanes.width, lanes.stride);
    let mut index = 0usize;
    for [base] in lanes {
        let mut start = 0;
        while start < width {
            if index % CHUNK == 0 {
                check()?;
            }
            let n = (width - start).min(CHUNK - index % CHUNK);
            let offset = base + start as isize * step;
            if step == 1 {
                for (i, v) in data.data[offset as usize..][..n].iter().enumerate() {
                    f(index + i, v.get());
                }
            } else {
                for i in 0..n {
                    f(index + i, data.get(offset + i as isize * step));
                }
            }
            index += n;
            start += n;
        }
    }
    Ok(())
}

impl<'a, T: Element> Typed<'a, T> {
    pub fn operand(a: &'a shape::Operand<'_>) -> Self {
        if let Some(v) = a.input() {
            Self::array(v.data)
        } else if let shape::Operand::Scalar(v) = a {
            Self::scalar(T::from_scalar(*v))
        } else {
            unreachable!()
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Typed<'a, T: Element> {
    data: &'a [Word<T>],
    scalar: T,
}

impl<'a, T: Element> Typed<'a, T> {
    pub fn array(bytes: &'a [u8]) -> Self {
        Self {
            data: words(bytes),
            scalar: T::default(),
        }
    }
    pub fn scalar(value: T) -> Self {
        Self {
            data: &[],
            scalar: value,
        }
    }

    #[inline]
    pub fn get(&self, pos: isize) -> T {
        if self.data.is_empty() {
            self.scalar
        } else {
            self.data[pos as usize].get()
        }
    }
}

// Layout validation guarantees every visited offset is in bounds. Use direct slices for
// unit strides and load a broadcast value once per lane.
pub(super) fn map<A: Element, O: Element>(
    a: Typed<'_, A>,
    layout: &Layout,
    out: &mut [Word<O>],
    check: Check<'_>,
    f: impl Fn(A) -> O,
) -> Result<()> {
    let mut lanes = Lanes::new(&layout.dims, [layout]);
    let (width, [step]) = (lanes.width, lanes.stride);
    let mut dest = 0;
    for [base] in &mut lanes {
        let mut i = 0;
        while i < width {
            if dest % CHUNK == 0 {
                check()?;
            }
            let n = (width - i).min(CHUNK - dest % CHUNK);
            let offset = base + step * i as isize;
            let output = &mut out[dest..dest + n];
            match step {
                0 => {
                    let c = f(a.get(offset));
                    for o in output {
                        o.set(c);
                    }
                }
                1 => {
                    let src = &a.data[offset as usize..][..n];
                    for (o, v) in output.iter_mut().zip(src) {
                        o.set(f(v.get()));
                    }
                }
                _ => {
                    for (i, o) in output.iter_mut().enumerate() {
                        o.set(f(a.get(offset + i as isize * step)));
                    }
                }
            }
            i += n;
            dest += n;
        }
    }
    Ok(())
}

pub(super) fn zip<A: Element, B: Element, O: Element>(
    a: Typed<'_, A>,
    b: Typed<'_, B>,
    layouts: [&Layout; 2],
    out: &mut [Word<O>],
    check: Check<'_>,
    f: impl Fn(A, B) -> O,
) -> Result<()> {
    let mut lanes = Lanes::new(&layouts[0].dims, layouts);
    let (width, [da, db]) = (lanes.width, lanes.stride);
    let mut dest = 0;
    for [pa, pb] in &mut lanes {
        let mut i = 0;
        while i < width {
            if dest % CHUNK == 0 {
                check()?;
            }
            let n = (width - i).min(CHUNK - dest % CHUNK);
            let (pa, pb) = (pa + da * i as isize, pb + db * i as isize);
            let output = &mut out[dest..dest + n];
            match (da, db) {
                (1, 1) => {
                    let aa = &a.data[pa as usize..][..n];
                    let bb = &b.data[pb as usize..][..n];
                    for ((o, x), y) in output.iter_mut().zip(aa).zip(bb) {
                        o.set(f(x.get(), y.get()));
                    }
                }
                (1, 0) => {
                    let y = b.get(pb);
                    for (o, x) in output.iter_mut().zip(&a.data[pa as usize..][..n]) {
                        o.set(f(x.get(), y));
                    }
                }
                (0, 1) => {
                    let x = a.get(pa);
                    for (o, y) in output.iter_mut().zip(&b.data[pb as usize..][..n]) {
                        o.set(f(x, y.get()));
                    }
                }
                (0, 0) => {
                    let v = f(a.get(pa), b.get(pb));
                    for o in output {
                        o.set(v);
                    }
                }
                _ => {
                    for (j, o) in output.iter_mut().enumerate() {
                        o.set(f(a.get(pa + j as isize * da), b.get(pb + j as isize * db)));
                    }
                }
            }
            i += n;
            dest += n;
        }
    }
    Ok(())
}

pub(super) fn cast(input: Input<'_>, out: &mut NdBuffer, check: Check<'_>) -> Result<()> {
    with_dtype!(input.dtype, |A| with_dtype!(out.dtype, |B| {
        map(
            Typed::<A>::array(input.data),
            input.layout,
            words_mut::<B>(&mut out.data),
            check,
            convert::<A, B>,
        )
    }))
}

#[inline]
pub(super) fn convert<A: Element, B: Element>(x: A) -> B {
    if A::FLOAT {
        B::from_float(x.float())
    } else {
        B::from_int(x.int())
    }
}

pub(super) fn values<'a, T: Element>(
    data: Typed<'a, T>,
    layout: &Layout,
) -> impl Iterator<Item = T> + 'a {
    let lanes = Lanes::new(&layout.dims, [layout]);
    let (width, [step]) = (lanes.width, lanes.stride);
    lanes.flat_map(move |[base]| (0..width).map(move |i| data.get(base + step * i as isize)))
}

pub(super) fn copy_as(
    runtime: &Runtime,
    input: Input<'_>,
    dtype: NdDtype,
    check: Check<'_>,
) -> Result<NdBuffer> {
    let mut out = runtime.output(dtype, input.layout.dims.clone(), 0)?;
    cast(input, &mut out, check)?;
    Ok(out)
}

pub(super) fn zip3<A: Element, B: Element, C: Element, O: Element>(
    a: Typed<'_, A>,
    b: Typed<'_, B>,
    c: Typed<'_, C>,
    layouts: [&Layout; 3],
    out: &mut [Word<O>],
    check: Check<'_>,
    f: impl Fn(A, B, C) -> O,
) -> Result<()> {
    let lanes = Lanes::new(&layouts[0].dims, layouts);
    let (width, [da, db, dc]) = (lanes.width, lanes.stride);
    let mut dest = 0;
    for [a0, b0, c0] in lanes {
        let mut i = 0;
        while i < width {
            if dest % CHUNK == 0 {
                check()?;
            }
            let n = (width - i).min(CHUNK - dest % CHUNK);
            let (pa, pb, pc) = (
                a0 + i as isize * da,
                b0 + i as isize * db,
                c0 + i as isize * dc,
            );
            let output = &mut out[dest..dest + n];
            match (da, db, dc) {
                (1, 1, 1) => {
                    let aa = &a.data[pa as usize..][..n];
                    let bb = &b.data[pb as usize..][..n];
                    let cc = &c.data[pc as usize..][..n];
                    for (((o, x), y), z) in output.iter_mut().zip(aa).zip(bb).zip(cc) {
                        o.set(f(x.get(), y.get(), z.get()));
                    }
                }
                (1, 0, 0) => {
                    let (y, z) = (b.get(pb), c.get(pc));
                    for (o, x) in output.iter_mut().zip(&a.data[pa as usize..][..n]) {
                        o.set(f(x.get(), y, z));
                    }
                }
                _ => {
                    for (j, o) in output.iter_mut().enumerate() {
                        let j = j as isize;
                        o.set(f(
                            a.get(pa + j * da),
                            b.get(pb + j * db),
                            c.get(pc + j * dc),
                        ));
                    }
                }
            }
            i += n;
            dest += n;
        }
    }
    Ok(())
}

pub(super) enum Coerced<'a> {
    Array(&'a [u8], Layout),
    Buffer(NdBuffer, Layout),
    Scalar(Scalar, Layout),
}

impl<'a> Coerced<'a> {
    pub fn new(
        input: &'a shape::Operand<'_>,
        dtype: NdDtype,
        shape: &[usize],
        runtime: &Runtime,
        occupied: usize,
        check: Check<'_>,
    ) -> Result<Self> {
        if let Some(v) = input.input() {
            if v.dtype == dtype {
                return Ok(Self::Array(v.data, v.layout.broadcast(shape)?));
            }
            let mut buffer = runtime.output(dtype, v.layout.dims.clone(), occupied)?;
            cast(v, &mut buffer, check)?;
            let layout = Layout::new(buffer.shape.clone())?.broadcast(shape)?;
            Ok(Self::Buffer(buffer, layout))
        } else if let shape::Operand::Scalar(value) = input {
            Ok(Self::Scalar(*value, input.broadcast(shape)?))
        } else {
            unreachable!()
        }
    }

    pub fn len_bytes(&self) -> usize {
        if let Self::Buffer(b, _) = self {
            b.data.len()
        } else {
            0
        }
    }

    pub fn layout(&self) -> &Layout {
        match self {
            Self::Array(_, l) | Self::Buffer(_, l) | Self::Scalar(_, l) => l,
        }
    }

    pub fn typed<T: Element>(&self) -> Typed<'_, T> {
        match self {
            Self::Array(data, _) => Typed::array(data),
            Self::Buffer(b, _) => Typed::array(&b.data),
            Self::Scalar(v, _) => Typed::scalar(T::from_scalar(*v)),
        }
    }
}
