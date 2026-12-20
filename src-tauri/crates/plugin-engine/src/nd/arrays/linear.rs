use super::*;
use shape::{broadcast, Operand};
use typed::{with_dtype, words_mut, Coerced, Element, Lanes, Typed, Word, CHUNK};
use NdDtype::*;

struct Contract {
    outer_a: Layout,
    outer_b: Layout,
    columns: usize,
    inner: usize,
    step_a: isize,
    step_b: isize,
    step_column: isize,
}

impl Runtime {
    pub(super) fn contract(
        &self,
        op: &str,
        a: &Operand<'_>,
        b: &Operand<'_>,
        ty: NdDtype,
        dims: Vec<usize>,
        [m, n, k]: [usize; 3],
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let bytes = shape::size(&dims)? * ty.item_size();
        let half = ty == Float16;
        let calc = if half { Float32 } else { ty };
        let a = Coerced::new(a, calc, a.dims(), self, bytes, check)?;
        let b = Coerced::new(b, calc, b.dims(), self, bytes + a.len_bytes(), check)?;
        let mut la = a.layout().clone();
        let mut lb = b.layout().clone();
        let av = la.dims.len() == 1;
        let bv = lb.dims.len() == 1;
        let step_a = la.strides.pop().unwrap();
        la.dims.pop();
        let step_row = if av {
            0
        } else {
            la.dims.pop();
            la.strides.pop().unwrap()
        };
        let step_column = if bv {
            0
        } else {
            lb.dims.pop();
            lb.strides.pop().unwrap()
        };
        let step_b = lb.strides.pop().unwrap();
        lb.dims.pop();
        if op == "matmul" {
            let batch = broadcast(&la.dims, &lb.dims)?;
            la = la.broadcast(&batch)?;
            lb = lb.broadcast(&batch)?;
            la.dims.push(m);
            la.strides.push(step_row);
            lb.dims.push(m);
            lb.strides.push(0);
        } else {
            let prefix = la.dims.len() + 1;
            la.dims.push(m);
            la.strides.push(step_row);
            la.dims.extend(&lb.dims);
            la.strides.resize(la.dims.len(), 0);
            lb.dims.splice(..0, la.dims[..prefix].iter().copied());
            lb.strides.splice(..0, std::iter::repeat_n(0, prefix));
        }
        let c = Contract {
            outer_a: la,
            outer_b: lb,
            columns: n,
            inner: k,
            step_a,
            step_b,
            step_column,
        };
        let mut out = self.output(ty, dims, a.len_bytes() + b.len_bytes())?;
        let fused = op == "matmul" && !av && !bv;
        if half {
            run(
                &c,
                a.typed::<f32>(),
                b.typed::<f32>(),
                words_mut::<half::f16>(&mut out.data),
                check,
                dot_step,
            )?;
        } else if fused && ty == Float32 {
            contract_f32(&c, a.typed(), b.typed(), words_mut(&mut out.data), check)?;
        } else if fused && ty == Float64 {
            contract_f64(&c, a.typed(), b.typed(), words_mut(&mut out.data), check)?;
        } else {
            with_dtype!(ty, |T| run(
                &c,
                a.typed::<T>(),
                b.typed::<T>(),
                words_mut::<T>(&mut out.data),
                check,
                dot_step
            ))?;
        }
        Ok(out)
    }

    pub(super) fn cross_typed(
        &self,
        a: &Operand<'_>,
        b: &Operand<'_>,
        mut la: Layout,
        mut lb: Layout,
        ty: NdDtype,
        dims: Vec<usize>,
        output_step: usize,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        // Pack each input in its original axis order only when promotion requires a cast.
        // The permuted layouts below retain the requested component axis independently of storage.
        let bytes = shape::size(&dims)? * ty.item_size();
        let a = cross_operand(self, a, ty, bytes, &mut la, check)?;
        let b = cross_operand(self, b, ty, bytes + a.len_bytes(), &mut lb, check)?;
        let na = la.dims.pop().unwrap();
        let nb = lb.dims.pop().unwrap();
        let sa = la.strides.pop().unwrap();
        let sb = lb.strides.pop().unwrap();
        let mut out = self.output(ty, dims, a.len_bytes() + b.len_bytes())?;
        with_dtype!(ty, |T| {
            let (a, b) = (a.typed::<T>(), b.typed::<T>());
            let out = words_mut::<T>(&mut out.data);
            let scalar = na == 2 && nb == 2;
            let lanes = Lanes::new(&la.dims, [&la, &lb]);
            let [da, db] = lanes.stride;
            let width = lanes.width;
            let mut cell = 0;
            for [pa, pb] in lanes {
                for i in 0..width {
                    if cell % (CHUNK / 3) == 0 {
                        check()?;
                    }
                    let (pa, pb) = (pa + da * i as isize, pb + db * i as isize);
                    let (x, y) = ([a.get(pa), a.get(pa + sa)], [b.get(pb), b.get(pb + sb)]);
                    let z = x[0].mul(y[1]).sub(x[1].mul(y[0]));
                    if scalar {
                        out[cell].set(z);
                    } else {
                        let dest = cell / output_step * output_step * 3 + cell % output_step;
                        let (xx, yy) = match (na, nb) {
                            (3, 3) => {
                                let (a2, b2) = (a.get(pa + 2 * sa), b.get(pb + 2 * sb));
                                (
                                    x[1].mul(b2).sub(a2.mul(y[1])),
                                    a2.mul(y[0]).sub(x[0].mul(b2)),
                                )
                            }
                            (2, 3) => {
                                let b2 = b.get(pb + 2 * sb);
                                (x[1].mul(b2), x[0].mul(b2).negated())
                            }
                            _ => {
                                let a2 = a.get(pa + 2 * sa);
                                (a2.mul(y[1]).negated(), a2.mul(y[0]))
                            }
                        };
                        out[dest].set(xx);
                        out[dest + output_step].set(yy);
                        out[dest + 2 * output_step].set(z);
                    }
                    cell += 1;
                }
            }
        });
        Ok(out)
    }
}

fn cross_operand<'a>(
    runtime: &Runtime,
    value: &'a Operand<'_>,
    ty: NdDtype,
    occupied: usize,
    layout: &mut Layout,
    check: Check<'_>,
) -> Result<Coerced<'a>> {
    let input = value.input().ok_or("cross requires array vectors.")?;
    if input.dtype == ty {
        return Coerced::new(value, ty, value.dims(), runtime, occupied, check);
    }
    // Coercing the already-permuted view keeps its axis mapping even when source axes share a stride.
    let mut buffer = runtime.output(ty, layout.dims.clone(), occupied)?;
    typed::cast(Input { layout, ..input }, &mut buffer, check)?;
    *layout = Layout::new(buffer.shape.clone())?;
    Ok(Coerced::Buffer(buffer, layout.clone()))
}

#[inline]
fn dot_step<T: Element>(a: T, b: T, acc: T) -> T {
    acc.add(a.mul(b))
}

#[inline(always)]
fn run<T: Element, O: Element>(
    c: &Contract,
    a: Typed<'_, T>,
    b: Typed<'_, T>,
    out: &mut [Word<O>],
    check: Check<'_>,
    step: impl Fn(T, T, T) -> T,
) -> Result<()> {
    if out.is_empty() || c.inner == 0 {
        return Ok(());
    }
    let n = c.columns;
    let k = c.inner;
    let lanes = Lanes::new(&c.outer_a.dims, [&c.outer_a, &c.outer_b]);
    let [da, db] = lanes.stride;
    let width = lanes.width;
    let mut rows = 0;
    let per_check = (CHUNK / (k * n)).max(1);
    for [pa, pb] in lanes {
        for row in 0..width {
            if rows % per_check == 0 {
                check()?;
            }
            let (pa, pb) = (pa + da * row as isize, pb + db * row as isize);
            for (col, out) in out[rows * n..(rows + 1) * n].iter_mut().enumerate() {
                let pb = pb + col as isize * c.step_column;
                let eval = |i, acc| step(a.get(pa + i * c.step_a), b.get(pb + i * c.step_b), acc);
                let zero = T::default();
                let acc = if k == 3 {
                    eval(2, eval(1, eval(0, zero)))
                } else if k * n <= CHUNK {
                    (0..k as isize).fold(zero, |acc, j| eval(j, acc))
                } else {
                    let mut acc = zero;
                    for start in (0..k).step_by(CHUNK) {
                        check()?;
                        for j in start..(start + CHUNK).min(k) {
                            acc = eval(j as isize, acc);
                        }
                    }
                    acc
                };
                out.set(if T::FLOAT {
                    O::from_float(acc.float())
                } else {
                    O::from_int(acc.int())
                });
            }
            rows += 1;
        }
    }
    Ok(())
}

macro_rules! fused_contract {
    ($name:ident,$native:ident,$t:ty) => {
        fn $name(
            c: &Contract,
            a: Typed<'_, $t>,
            b: Typed<'_, $t>,
            out: &mut [Word<$t>],
            check: Check<'_>,
        ) -> Result<()> {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("fma") {
                // SAFETY: FMA is enabled on this processor and by the OS.
                return unsafe { $native(c, a, b, out, check) };
            }
            run(c, a, b, out, check, <$t>::mul_add)
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "fma")]
        fn $native(
            c: &Contract,
            a: Typed<'_, $t>,
            b: Typed<'_, $t>,
            out: &mut [Word<$t>],
            check: Check<'_>,
        ) -> Result<()> {
            run(c, a, b, out, check, <$t>::mul_add)
        }
    };
}
fused_contract!(contract_f32, contract_f32_fma, f32);
fused_contract!(contract_f64, contract_f64_fma, f64);
