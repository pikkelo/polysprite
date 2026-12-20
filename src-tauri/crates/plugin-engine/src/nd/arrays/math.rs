use super::*;
use shape::{broadcast, Operand};
use std::cmp::Ordering::{Equal, Greater, Less};
use value::{floating, is_float, promote, promote_weak, signed_axis};
use NdDtype::*;

fn weak_cast(operand: &Operand<'_>, dtype: NdDtype) -> Result<()> {
    if let Operand::Scalar(v) = operand {
        v.checked(dtype)?;
    }
    Ok(())
}

impl Runtime {
    pub(super) fn math(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let a = self.operand(seq, arg(args, 0), check)?;
        let bv = arg(args, 1);
        let cv = arg(args, 2);
        let unary = matches!(
            op,
            "neg"
                | "abs"
                | "sqrt"
                | "cbrt"
                | "exp"
                | "sin"
                | "cos"
                | "tanh"
                | "arccos"
                | "floor"
                | "ceil"
                | "round"
                | "rint"
                | "trunc"
                | "isfinite"
                | "isnan"
                | "sign"
                | "not"
        );
        let comparison = matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge");
        let logical = matches!(op, "and" | "or" | "xor" | "not");
        let b = (!unary && !bv.is_null())
            .then(|| self.operand(seq, bv, check))
            .transpose()?;
        let c = (op == "clip" && !cv.is_null())
            .then(|| self.operand(seq, cv, check))
            .transpose()?;
        if !unary && b.is_none() && c.is_none() {
            return Err(format!("{op} requires another operand."));
        }
        if matches!(op, "arrayEqual" | "allclose") {
            let b = b.as_ref().unwrap();
            let equal_nan = cv.get("equalNan").and_then(Value::as_bool).unwrap_or(false);
            let (rtol, atol) = if op == "allclose" {
                (
                    option_float(cv, "rtol", 1e-5)?,
                    option_float(cv, "atol", 1e-8)?,
                )
            } else {
                (0.0, 0.0)
            };
            if op == "arrayEqual" && a.dims() != b.dims() {
                return Ok(json!(false));
            }
            let dims = broadcast(a.dims(), b.dims())?;
            let left = a.broadcast(&dims)?;
            let right = b.broadcast(&dims)?;
            let compute_ty = promote_weak(a.dtype(), a.weak(), b.dtype(), b.weak());
            for i in 0..left.len() {
                tick(i, check)?;
                let x = a.at(left.position(i));
                let y = b.at(right.position(i));
                let close = if op == "allclose" {
                    let y = if is_float(compute_ty) {
                        y.cast(compute_ty).float()
                    } else {
                        y.float()
                    };
                    let x = if is_float(compute_ty) {
                        x.cast(compute_ty).float()
                    } else {
                        x.float()
                    };
                    x == y
                        || (y.is_finite() && (x - y).abs() <= atol + rtol * y.abs())
                        || (equal_nan && x.is_nan() && y.is_nan())
                } else {
                    x.partial(y) == Some(Equal) || (equal_nan && x.nan() && y.nan())
                };
                if !close {
                    return Ok(json!(false));
                }
            }
            return Ok(json!(true));
        }
        let mut dims = a.dims().to_vec();
        let mut compute_ty = a.dtype();
        let mut weak = a.weak();
        for operand in b.iter().chain(&c) {
            dims = broadcast(&dims, operand.dims())?;
            compute_ty = promote_weak(compute_ty, weak, operand.dtype(), operand.weak());
            weak &= operand.weak();
        }
        if matches!(op, "sub" | "neg" | "sign") && compute_ty == Bool {
            return Err(format!("{op} is not defined for bool arrays."));
        }
        let decimals = if op == "round" && !bv.is_null() {
            let v = if bv.is_object() {
                bv.get("decimals").unwrap_or(&Value::Null)
            } else {
                bv
            };
            if v.is_null() {
                0
            } else {
                Scalar::parse(v)?
                    .integer()?
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32
            }
        } else {
            0
        };
        compute_ty = match op {
            "div" if !is_float(compute_ty) => Float64,
            "floorDiv" | "mod" | "fmod" | "pow" if compute_ty == Bool => Int8,
            "round" if compute_ty == Bool => Float16,
            "hypot" | "copysign" if !a.weak() && b.as_ref().is_some_and(|v| !v.weak()) => {
                promote(floating(a.dtype()), floating(b.as_ref().unwrap().dtype()))
            }
            "sqrt" | "cbrt" | "exp" | "sin" | "cos" | "tanh" | "arccos" | "rint" | "hypot"
            | "copysign" => floating(compute_ty),
            _ => compute_ty,
        };
        let compare_exact = comparison
            && (weak_cast(&a, compute_ty).is_err()
                || b.as_ref()
                    .is_some_and(|v| weak_cast(v, compute_ty).is_err()));
        if !comparison && !logical && !matches!(op, "isfinite" | "isnan") {
            weak_cast(&a, compute_ty)?;
            for operand in b.iter().chain(&c) {
                weak_cast(operand, compute_ty)?;
            }
        }
        let result_ty = if comparison || logical || matches!(op, "isfinite" | "isnan") {
            Bool
        } else {
            compute_ty
        };
        if logical {
            compute_ty = Bool;
        }
        if compare_exact {
            compute_ty = Int64;
        }
        let result = self.elementwise(
            op,
            [&a, b.as_ref().unwrap_or(&a), c.as_ref().unwrap_or(&a)],
            b.is_some(),
            c.is_some(),
            compute_ty,
            result_ty,
            dims,
            decimals,
            check,
        )?;
        self.store(seq, result)
    }
}

pub(super) fn option_float(v: &Value, key: &str, default: f64) -> Result<f64> {
    v.get(key)
        .map(|v| Scalar::parse(v).map(Scalar::float))
        .transpose()
        .map(|v| v.unwrap_or(default))
}

pub(super) fn extreme(a: Scalar, b: Scalar, maximum: bool) -> Scalar {
    if a.nan() {
        return a;
    }
    if b.nan() {
        return b;
    }
    if a.partial(b) == Some(if maximum { Greater } else { Less }) {
        a
    } else {
        b
    }
}

impl Runtime {
    pub(super) fn linear(
        &mut self,
        seq: u64,
        op: &str,
        args: &[Value],
        check: Check<'_>,
    ) -> Result<Value> {
        let a = self.operand(seq, arg(args, 0), check)?;
        let b = self.operand(seq, arg(args, 1), check)?;
        let ty = promote(a.dtype(), b.dtype());
        let ad = a.dims();
        let bd = b.dims();
        if op == "cross" {
            let result = self.cross(&a, &b, arg(args, 2), ty, check)?;
            return self.store(seq, result);
        }
        if ad.is_empty() || bd.is_empty() {
            if op == "matmul" {
                return Err(
                    "matmul requires operands with at least one dimension. Use mul for scalars."
                        .into(),
                );
            }
            let opts = [arg(args, 0).clone(), arg(args, 1).clone()];
            return self.math(seq, "mul", &opts, check);
        }
        let a_vec = ad.len() == 1;
        let b_vec = bd.len() == 1;
        let k = ad[ad.len() - 1];
        let bi = bd.len() - if b_vec { 1 } else { 2 };
        if k != bd[bi] {
            return Err("matmul/dot contraction axes have different lengths.".into());
        }
        let m = if a_vec { 1 } else { ad[ad.len() - 2] };
        let n = if b_vec { 1 } else { bd[bd.len() - 1] };
        let abatch = &ad[..ad.len().saturating_sub(2)];
        let bbatch = &bd[..bi];
        let mut dims = if op == "matmul" {
            broadcast(abatch, bbatch)?
        } else {
            let mut dims = ad[..ad.len() - 1].to_vec();
            dims.extend_from_slice(bbatch);
            dims
        };
        if op == "matmul" && !a_vec {
            dims.push(m);
        }
        if !b_vec {
            dims.push(n);
        }
        let cells = shape::size(&dims)?;
        if cells.saturating_mul(k) > MAX_ELEMENTS * 8 {
            return Err("ctx.nd contraction work limit exceeded.".into());
        }
        let result = self.contract(op, &a, &b, ty, dims, [m, n, k], check)?;
        if result.shape.is_empty() {
            return Ok(Scalar::read(ty, &result.data, 0).json(true));
        }
        self.store(seq, result)
    }

    fn cross(
        &self,
        a: &Operand<'_>,
        b: &Operand<'_>,
        opts: &Value,
        ty: NdDtype,
        check: Check<'_>,
    ) -> Result<NdBuffer> {
        let axis = |key, rank| {
            let v = opts.get("axis").or_else(|| opts.get(key));
            match v {
                Some(v) => signed_axis(v, rank),
                None if rank != 0 => Ok(rank - 1),
                _ => Err("cross requires vectors.".into()),
            }
        };
        let la = move_last(a.broadcast(a.dims())?, axis("axisa", a.dims().len())?);
        let lb = move_last(b.broadcast(b.dims())?, axis("axisb", b.dims().len())?);
        let na = *la.dims.last().unwrap();
        let nb = *lb.dims.last().unwrap();
        if !matches!(na, 2 | 3) || !matches!(nb, 2 | 3) {
            return Err("cross vectors must have 2 or 3 components.".into());
        }
        if ty == Bool {
            return Err("cross is not defined for bool arrays.".into());
        }
        let a_dim = &la.dims[..la.dims.len() - 1];
        let b_dim = &lb.dims[..lb.dims.len() - 1];
        let mut dims = broadcast(a_dim, b_dim)?;
        let mut a_shape = dims.clone();
        a_shape.push(na);
        let mut b_shape = dims.clone();
        b_shape.push(nb);
        let la = la.broadcast(&a_shape)?;
        let lb = lb.broadcast(&b_shape)?;
        let scalar = na == 2 && nb == 2;
        let mut stride = 1;
        if !scalar {
            let ax = axis("axisc", dims.len() + 1)?;
            stride = dims[ax..].iter().product();
            dims.insert(ax, 3);
        }
        self.cross_typed(a, b, la, lb, ty, dims, stride, check)
    }
}

fn move_last(mut l: Layout, axis: usize) -> Layout {
    let dim = l.dims.remove(axis);
    let stride = l.strides.remove(axis);
    l.dims.push(dim);
    l.strides.push(stride);
    l
}
