use super::*;
use shape::Operand;
use std::cell::Cell;
use typed::{map, with_dtype, words_mut, zip, zip3, Boolean, Coerced, Element};

impl Runtime {
    pub(super) fn elementwise(
        &self,
        op: &str,
        [a, b, c]: [&Operand<'_>; 3],
        has_b: bool,
        has_c: bool,
        dtype: NdDtype,
        output: NdDtype,
        dims: Vec<usize>,
        decimals: i32,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let bytes = shape::size(&dims)? * output.item_size();
        let a = Coerced::new(a, dtype, &dims, self, bytes, check)?;
        let b = has_b
            .then(|| Coerced::new(b, dtype, &dims, self, bytes + a.len_bytes(), check))
            .transpose()?;
        let occupied = a.len_bytes() + b.as_ref().map_or(0, Coerced::len_bytes);
        let c = has_c
            .then(|| Coerced::new(c, dtype, &dims, self, bytes + occupied, check))
            .transpose()?;
        let mut result = self.output(
            output,
            dims,
            occupied + c.as_ref().map_or(0, Coerced::len_bytes),
        )?;
        with_dtype!(dtype, |T| run::<T>(
            op,
            &a,
            b.as_ref(),
            c.as_ref(),
            &mut result,
            decimals,
            check
        ))?;
        Ok(result)
    }
}

fn run<T: Math>(
    op: &str,
    a: &Coerced<'_>,
    b: Option<&Coerced<'_>>,
    c: Option<&Coerced<'_>>,
    out: &mut NdBuffer,
    decimals: i32,
    check: Check<'_>,
) -> Result<()> {
    let x = a.typed::<T>();
    let al = a.layout();
    macro_rules! unary {
        ($ty:ty, $f:expr) => {
            map(x, al, words_mut::<$ty>(&mut out.data), check, $f)
        };
    }
    macro_rules! binary {
        ($ty:ty, $f:expr) => {{
            let b = b.expect("binary operand was validated");
            zip(
                x,
                b.typed::<T>(),
                [al, b.layout()],
                words_mut::<$ty>(&mut out.data),
                check,
                $f,
            )
        }};
    }
    macro_rules! compare {
        ($operator:tt) => { binary!(Boolean, |x,y| Boolean(u8::from(x $operator y))) };
    }
    match op {
        "add" => binary!(T, T::add),
        "sub" => binary!(T, T::sub),
        "mul" => binary!(T, T::mul),
        "div" => binary!(T, T::div),
        "floorDiv" => binary!(T, |x, y| x.divmod(y).0),
        "mod" => binary!(T, |x, y| x.divmod(y).1),
        "fmod" => binary!(T, T::fmod),
        "pow" if T::FLOAT => binary!(T, T::pow),
        "pow" => {
            let negative = Cell::new(false);
            binary!(T, |x: T, y: T| {
                if y.int() < 0 {
                    negative.set(true);
                    T::default()
                } else {
                    x.pow(y)
                }
            })?;
            if negative.get() {
                return Err("Integers to negative integer powers are not allowed.".into());
            }
            Ok(())
        }
        "neg" => unary!(T, T::neg),
        "abs" => unary!(T, T::abs),
        "sqrt" => unary!(T, T::sqrt),
        "cbrt" => unary!(T, T::cbrt),
        "exp" => unary!(T, T::exp),
        "sin" => unary!(T, T::sin),
        "cos" => unary!(T, T::cos),
        "tanh" => unary!(T, T::tanh),
        "arccos" => unary!(T, T::acos),
        "floor" => unary!(T, T::floor),
        "ceil" => unary!(T, T::ceil),
        "trunc" => unary!(T, T::trunc),
        "round" | "rint" if decimals == 0 => unary!(T, T::rint),
        "round" if T::FLOAT => {
            let factor = T::round_factor(decimals.saturating_abs());
            unary!(T, |x| T::round_decimals(x, factor, decimals < 0))
        }
        "round" if decimals > 0 => unary!(T, |x| x),
        "round" => {
            let factor = 10i128
                .checked_pow(decimals.unsigned_abs())
                .filter(|&f| f <= i64::MAX as i128 * 10);
            match factor {
                Some(factor) => unary!(T, |x| integer_round(x, factor)),
                None => unary!(T, |_| T::default()),
            }
        }
        "hypot" => binary!(T, T::hypot),
        "copysign" => binary!(T, T::copysign),
        "sign" => unary!(T, T::sign),
        "isfinite" => unary!(Boolean, |x: T| Boolean(u8::from(x.finite()))),
        "isnan" => unary!(Boolean, |x: T| Boolean(u8::from(x.nan()))),
        "eq" => compare!(==),
        "ne" => compare!(!=),
        "lt" => compare!(<),
        "le" => compare!(<=),
        "gt" => compare!(>),
        "ge" => compare!(>=),
        "and" => binary!(Boolean, |x: T, y: T| Boolean(u8::from(
            x.truth() & y.truth()
        ))),
        "or" => binary!(Boolean, |x: T, y: T| Boolean(u8::from(
            x.truth() | y.truth()
        ))),
        "xor" => binary!(Boolean, |x: T, y: T| Boolean(u8::from(
            x.truth() ^ y.truth()
        ))),
        "not" => unary!(Boolean, |x: T| Boolean(u8::from(!x.truth()))),
        "maximum" => binary!(T, max),
        "minimum" => binary!(T, min),
        "clip" => match (b, c) {
            (Some(lo), Some(hi)) => zip3(
                x,
                lo.typed::<T>(),
                hi.typed::<T>(),
                [al, lo.layout(), hi.layout()],
                words_mut::<T>(&mut out.data),
                check,
                |a, b, c| min(c, max(b, a)),
            ),
            (Some(_), None) => binary!(T, |x, y| max(y, x)),
            (None, Some(hi)) => zip(
                x,
                hi.typed::<T>(),
                [al, hi.layout()],
                words_mut::<T>(&mut out.data),
                check,
                |x, y| min(y, x),
            ),
            _ => unreachable!(),
        },
        _ => unreachable!("elementwise op was validated"),
    }
}

#[inline]
pub(super) fn max<T: Element>(a: T, b: T) -> T {
    if a > b || a.nan() {
        a
    } else {
        b
    }
}

#[inline]
pub(super) fn min<T: Element>(a: T, b: T) -> T {
    if a < b || a.nan() {
        a
    } else {
        b
    }
}

fn integer_round<T: Element>(a: T, factor: i128) -> T {
    let a = a.int() as i128;
    let q = a / factor;
    let twice = (a % factor).abs() * 2;
    let adjust = twice > factor || (twice == factor && q & 1 != 0);
    T::from_int(((q + if adjust { a.signum() } else { 0 }) * factor) as i64)
}

trait Math: Element {
    fn div(self, _: Self) -> Self {
        unreachable!()
    }
    fn divmod(self, _: Self) -> (Self, Self) {
        unreachable!()
    }
    fn fmod(self, _: Self) -> Self {
        unreachable!()
    }
    fn neg(self) -> Self {
        unreachable!()
    }
    fn abs(self) -> Self;
    fn sign(self) -> Self {
        unreachable!()
    }
    fn pow(self, _: Self) -> Self {
        unreachable!()
    }
    fn sqrt(self) -> Self {
        unreachable!()
    }
    fn cbrt(self) -> Self {
        unreachable!()
    }
    fn exp(self) -> Self {
        unreachable!()
    }
    fn sin(self) -> Self {
        unreachable!()
    }
    fn cos(self) -> Self {
        unreachable!()
    }
    fn tanh(self) -> Self {
        unreachable!()
    }
    fn acos(self) -> Self {
        unreachable!()
    }
    fn floor(self) -> Self {
        self
    }
    fn ceil(self) -> Self {
        self
    }
    fn trunc(self) -> Self {
        self
    }
    fn rint(self) -> Self {
        self
    }
    fn round_factor(_: i32) -> f64 {
        unreachable!()
    }
    fn round_decimals(self, _: f64, _: bool) -> Self {
        unreachable!()
    }
    fn hypot(self, _: Self) -> Self {
        unreachable!()
    }
    fn copysign(self, _: Self) -> Self {
        unreachable!()
    }
}
impl Math for Boolean {
    fn abs(self) -> Self {
        self
    }
}

macro_rules! integer_math {
    ($($t:ty),+) => {$(
        impl Math for $t {
            #[inline] fn divmod(self, rhs: Self) -> (Self,Self) {
                let (a,b) = (self as i64, rhs as i64);
                if b == 0 { return (0,0); }
                let r = a.wrapping_rem(b);
                let adjust = r != 0 && (r < 0) != (b < 0);
                (a.wrapping_div(b).wrapping_sub(i64::from(adjust)) as Self,
                    if adjust { r.wrapping_add(b) as Self } else { r as Self })
            }
            #[inline] fn fmod(self, rhs: Self) -> Self {
                if rhs == 0 { 0 } else { self.wrapping_rem(rhs) }
            }
            #[inline] fn neg(self) -> Self { self.wrapping_neg() }
            #[inline] fn abs(self) -> Self { (self as i64).wrapping_abs() as Self }
            #[inline] fn sign(self) -> Self { (self as i64).signum() as Self }
            #[inline] fn pow(self, rhs: Self) -> Self {
                let mut exp = rhs as u64;
                let mut base = self;
                let mut output: Self = 1;
                while exp != 0 {
                    if exp & 1 != 0 { output = output.wrapping_mul(base); }
                    exp >>= 1;
                    base = base.wrapping_mul(base);
                }
                output
            }
        }
    )+};
}
integer_math!(u8, i8, u16, i16, u32, i32, i64);

macro_rules! real_math {
    ($t:ty, $real:ty, $to:expr, $from:expr) => {
        impl Math for $t {
            #[inline]
            fn div(self, y: Self) -> Self {
                ($from)(($to)(self) / ($to)(y))
            }
            #[inline]
            fn divmod(self, y: Self) -> (Self, Self) {
                let (a, b): ($real, $real) = (($to)(self), ($to)(y));
                let mut rem = a % b;
                if b == 0.0 {
                    return (($from)(a / b), ($from)(rem));
                }
                let mut div = (a - rem) / b;
                if rem != 0.0 {
                    if rem.is_sign_negative() != b.is_sign_negative() {
                        rem += b;
                        div -= 1.0;
                    }
                } else {
                    rem = (0.0 as $real).copysign(b);
                }
                div = if div == 0.0 {
                    (0.0 as $real).copysign(a / b)
                } else {
                    let floor = div.floor();
                    if div - floor > 0.5 {
                        floor + 1.0
                    } else {
                        floor
                    }
                };
                (($from)(div), ($from)(rem))
            }
            #[inline]
            fn fmod(self, y: Self) -> Self {
                ($from)(($to)(self) % ($to)(y))
            }
            #[inline]
            fn neg(self) -> Self {
                -self
            }
            #[inline]
            fn abs(self) -> Self {
                ($from)(($to)(self).abs())
            }
            #[inline]
            fn sign(self) -> Self {
                let x = ($to)(self);
                ($from)(if x.is_nan() {
                    x
                } else if x == 0.0 {
                    0.0
                } else {
                    x.signum()
                })
            }
            #[inline]
            fn pow(self, y: Self) -> Self {
                ($from)(($to)(self).powf(($to)(y)))
            }
            #[inline]
            fn sqrt(self) -> Self {
                ($from)(($to)(self).sqrt())
            }
            #[inline]
            fn cbrt(self) -> Self {
                ($from)(($to)(self).cbrt())
            }
            #[inline]
            fn exp(self) -> Self {
                ($from)(($to)(self).exp())
            }
            #[inline]
            fn sin(self) -> Self {
                ($from)(($to)(self).sin())
            }
            #[inline]
            fn cos(self) -> Self {
                ($from)(($to)(self).cos())
            }
            #[inline]
            fn tanh(self) -> Self {
                ($from)(($to)(self).tanh())
            }
            #[inline]
            fn acos(self) -> Self {
                ($from)(($to)(self).acos())
            }
            #[inline]
            fn floor(self) -> Self {
                ($from)(($to)(self).floor())
            }
            #[inline]
            fn ceil(self) -> Self {
                ($from)(($to)(self).ceil())
            }
            #[inline]
            fn trunc(self) -> Self {
                ($from)(($to)(self).trunc())
            }
            #[inline]
            fn rint(self) -> Self {
                ($from)(($to)(self).round_ties_even())
            }
            fn round_factor(n: i32) -> f64 {
                (10.0 as $real).powi(n) as f64
            }
            #[inline]
            fn round_decimals(self, factor: f64, divide_first: bool) -> Self {
                let (x, factor) = (($to)(self), factor as $real);
                ($from)(if divide_first {
                    (x / factor).round_ties_even() * factor
                } else {
                    (x * factor).round_ties_even() / factor
                })
            }
            #[inline]
            fn hypot(self, y: Self) -> Self {
                ($from)(($to)(self).hypot(($to)(y)))
            }
            #[inline]
            fn copysign(self, y: Self) -> Self {
                ($from)(($to)(self).copysign(($to)(y)))
            }
        }
    };
}
real_math!(f32, f32, |v: f32| v, |v| v);
real_math!(f64, f64, |v: f64| v, |v| v);
real_math!(half::f16, f32, half::f16::to_f32, half::f16::from_f32);
