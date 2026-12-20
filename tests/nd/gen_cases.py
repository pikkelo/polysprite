"""Regenerate the little-endian QuickJS acceptance cases using the test venv."""
import json
from pathlib import Path
import warnings

import numpy as np


DTYPES = "bool uint8 int8 uint16 int16 uint32 int32 int64 float16 float32 float64".split()
RNG = np.random.default_rng(17319)
CASES = []


def encode(x):
    if isinstance(x, np.ndarray):
        x = x.astype(x.dtype.newbyteorder("<"), copy=False)
        return {"dtype": x.dtype.name, "shape": list(x.shape), "hex": x.tobytes(order="C").hex()}
    if isinstance(x, (list, tuple)):
        return [encode(a) for a in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        if np.isnan(x):
            return {"special": "NaN"}
        if np.isinf(x):
            return {"special": "-Infinity" if x < 0 else "Infinity"}
        if x == 0 and np.signbit(x):
            return {"special": "-0"}
    return x


def case(js, fn, *args, ulp=0, scalar=False):
    data = {"js": js, "inputs": [encode(x) for x in args]}
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            result = fn(*args)
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        data["error"] = True
    else:
        if isinstance(result, np.generic) and not scalar:
            result = np.asarray(result)
        data["want"] = encode(result)
        if ulp:
            data["ulp"] = ulp
    CASES.append(data)


def samples(dtype, shape):
    if dtype == "bool":
        return RNG.integers(0, 2, size=shape).astype(dtype)
    if dtype.startswith("float"):
        return RNG.uniform(-3, 3, size=shape).astype(dtype)
    return RNG.integers(0 if dtype.startswith("u") else -7, 8, size=shape).astype(dtype)


def create_and_index():
    matrix = np.arange(24, dtype="int16").reshape(2, 3, 4)
    case("nd.array([[1,2],[3,4]])", lambda: np.array([[1, 2], [3, 4]]))
    case("nd.array([true, 5, 2.5])", lambda: np.array([True, 5, 2.5]))
    case("nd.array([[],[1]])", lambda: np.array([[], [1]]))
    case("nd.asarray(a)", np.asarray, matrix)
    case("nd.asarray(new Int16Array([-1, 2]))", lambda: np.array([-1, 2], dtype="int16"))
    case("nd.array(new Uint8Array([1, 2]), 'float32')", lambda: np.array([1, 2], dtype="float32"))
    case("nd.frombuffer(new Uint8Array([2,1,4,3,6,5,8,7]).subarray(2,6), 'uint16', [1,2])",
         lambda: np.frombuffer(bytes([4, 3, 6, 5]), dtype="<u2").reshape(1, 2))
    case("nd.frombuffer(new Uint8Array([1]), 'int64')", lambda: np.frombuffer(b"a", dtype="int64"))
    case("nd.zeros([2,0,3])", lambda: np.zeros((2, 0, 3)))
    case("nd.zeros([])", lambda: np.zeros(()))
    case("nd.ones(3, 'uint16')", lambda: np.ones(3, dtype="uint16"))
    case("nd.full([2,3],[1,2,3])", lambda: np.full((2, 3), [1, 2, 3]))
    case("nd.fullLike(a, -1)", lambda a: np.full_like(a, -1), matrix)
    for op in ("zeros", "ones", "empty"):
        case(f"nd.{op}Like(a, {{dtype:'int8',shape:[0,3]}})",
             lambda a, op=op: getattr(np, op + "_like")(a, dtype="int8", shape=(0, 3)), matrix)
    case("nd.empty([0,3])", lambda: np.empty((0, 3)))
    case("nd.eye(2,4,1,'bool')", lambda: np.eye(2, 4, 1, dtype="bool"))
    case("nd.arange(9,-8,-3)", lambda: np.arange(9, -8, -3))
    case("nd.arange(0,1,0.1,'float32')", lambda: np.arange(0, 1, 0.1, dtype="float32"))
    case("nd.arange(1,2,0)", lambda: np.arange(1, 2, 0))
    case("nd.linspace(-3,3,{num:5,endpoint:false,dtype:'int32'})",
         lambda: np.linspace(-3, 3, num=5, endpoint=False, dtype="int32"))
    case("nd.linspace([1,2],[3,4],{num:4,axis:-1,retstep:true})",
         lambda: np.linspace([1, 2], [3, 4], num=4, axis=-1, retstep=True))
    case("nd.linspace(a,b,7)", lambda a,b: np.linspace(a,b,7),
         np.array([1,2], dtype="float32"), np.array([2,5], dtype="float32"))
    case("a.get('1,...,::-2').copy()", lambda a: a[1, ..., ::-2].copy(), matrix)
    case("a.get('newaxis,-1, -50:50:2, 3:0:-2')", lambda a: a[None, -1, -50:50:2, 3:0:-2], matrix)
    case("a.get('::0')", lambda a: a[::0], matrix)
    case("a.get('...,2,...')", lambda a: a[..., 2, ...], matrix)
    case("a.get('...,4')", lambda a: a[..., 4], matrix)
    case("a.get('...,1').transpose([1,0]).ravel()", lambda a: a[..., 1].transpose(1, 0).ravel(), matrix)
    case("a.get('::-1').reshape([2,-1])", lambda a: a[::-1].reshape(2, -1), matrix)
    case("a.reshape(4,6).transpose(1,0)", lambda a: a.reshape(4, 6).transpose(1, 0), matrix)
    case("a.reshape([5, -1])", lambda a: a.reshape(5, -1), matrix)
    case("a.T", lambda a: a.T, matrix)
    case("a.broadcastTo([1,2,3,4])", lambda a: np.broadcast_to(a, (1, 2, 3, 4)), matrix)
    case("a.get('0,::-1').broadcastTo([3,3,4])", lambda a: np.broadcast_to(a[0, ::-1], (3, 3, 4)), matrix)
    case("a.broadcastTo([2,3])", lambda a: np.broadcast_to(a, (2, 3)), matrix)
    mask = (matrix[..., 0] % 3) != 0
    case("a.get(b)", lambda a, b: a[b], matrix, mask)
    case("a.get(b)", lambda a, b: a[b], matrix, np.array([[1, 0], [0, -1]]))
    case("a.get(b)", lambda a, b: a[b], matrix, np.array([False] * 3))
    case("a.take([2,-1,0],{axis:-2})", lambda a: np.take(a, [2, -1, 0], axis=-2), matrix)
    case("a.take([9,-5],{axis:0,mode:'clip'})", lambda a: np.take(a, [9, -5], axis=0, mode="clip"), matrix)
    case("a.take([200])", lambda a: np.take(a, [200]), matrix)
    case("nd.nonzero(a)", np.nonzero, mask)
    case("nd.where(a)", np.where, mask)
    case("nd.where(a, [1,2,3], -1)", lambda a: np.where(a, [1, 2, 3], -1), mask)
    case("nd.where(a, nd.array(1,'int8'), 128)", lambda a: np.where(a, np.array(1, dtype="int8"), 128), mask)

    def put(a, b):
        a = a.copy()
        a[b] = -1
        return a

    def add_at(a, b):
        a = a.copy()
        np.add.at(a, b, 2)
        return a

    case("(() => {a.set(b,-1); return a;})()", put, matrix, mask)
    case("(() => {a.addAt(b,2); return a;})()", add_at, matrix, np.array([0, 0, -1]))
    case("(() => {a.addAt([0,1,1],-1); return a;})()", add_negative, np.zeros(3, dtype="uint8"))
    case("(() => {a.set('::-1',a); return a;})()", put_reversed, matrix)
    case("(() => {a.get('::-1,...,2').set('...',7); return a;})()", put_view, matrix)
    case("a.item()", lambda a: a.item(), np.array(8), scalar=True)
    case("a.toList()", lambda a: a.tolist(), matrix, scalar=True)
    case("a.item()", lambda a: a.item(), matrix, scalar=True)


def put_reversed(a):
    a = a.copy()
    a[::-1] = a
    return a


def add_negative(a):
    a = a.copy()
    np.add.at(a, [0, 1, 1], -1)
    return a


def put_view(a):
    a = a.copy()
    a[::-1, ..., 2][...] = 7
    return a


def math():
    binary = dict(add="add", sub="subtract", mul="multiply", div="divide", floorDiv="floor_divide",
                  mod="remainder", fmod="fmod", pow="power", maximum="maximum", minimum="minimum",
                  hypot="hypot", copysign="copysign", eq="equal", ne="not_equal", lt="less",
                  le="less_equal", gt="greater", ge="greater_equal", **{"and": "logical_and",
                  "or": "logical_or", "xor": "logical_xor"})
    unary = dict(neg="negative", abs="absolute", sqrt="sqrt", cbrt="cbrt", exp="exp", sin="sin", cos="cos",
                 tanh="tanh", arccos="arccos", floor="floor", ceil="ceil", round="round", rint="rint",
                 trunc="trunc", isfinite="isfinite", isnan="isnan", sign="sign", **{"not": "logical_not"})
    for i, a_type in enumerate(DTYPES):
        for j, b_type in enumerate(DTYPES):
            a = samples(a_type, (2, 1, 4))
            b = samples(b_type, (1, 3, 1))
            for op in ("add", "div", "lt"):
                case(f"a.{op}(b)", getattr(np, binary[op]), a, b)
            if (i + j) % 3 == 0:
                for op in (op for op in binary if op not in {"add", "div", "lt"}):
                    case(f"a.{op}(b)", getattr(np, binary[op]), a, b, ulp=4 if op in {"pow", "hypot"} else 0)
        a = samples(a_type, (2, 5))
        for op, np_op in unary.items():
            case(f"a.{op}()", getattr(np, np_op), a, ulp=4 if op in {"cbrt", "exp", "sin", "cos", "tanh", "arccos"} else 0)
        for target in DTYPES:
            case(f"a.astype('{target}')", lambda a, t=target: a.astype(t), a)
    for ty in ("float16", "float32", "float64"):
        a = np.array([np.nan, -np.inf, np.inf, -0.0, 0.0, 1.5, 2.5, -1.5, -4], dtype=ty)
        b = np.roll(a, 2)
        for op in binary:
            case(f"a.{op}(b)", getattr(np, binary[op]), a, b, ulp=4 if op in {"pow", "hypot"} else 0)
        for op, np_op in unary.items():
            case(f"a.{op}()", getattr(np, np_op), a, ulp=4 if op in {"cbrt", "exp", "sin", "cos", "tanh", "arccos"} else 0)
        case("a.clip(-0,0.75)", lambda a: np.clip(a, -0.0, 0.75), a)
        for target in DTYPES[:8]:
            case(f"a.astype('{target}')", lambda a, t=target: a.astype(t), a)
    for ty in ("uint8", "int8", "uint16", "int32", "uint32", "int64"):
        d = np.iinfo(ty)
        a = np.array([d.max, d.min, 2], dtype=ty)
        case("a.add(1)", lambda a: a + 1, a)
        case("a.add(255)", lambda a: a + 255, a)
        case("a.mul(-3)", lambda a: a * -3, a)
        case("a.lt(500)", lambda a: a < 500, a)
        case("a.div(3)", lambda a: a / 3, a)
        case("a.pow(-1)", lambda a: a ** -1, a)
    case("a.add(b)", np.add, np.empty((0, 3)), np.ones((2, 1, 1)))
    case("a.add(b)", np.add, np.ones((2,)), np.ones((3,)))
    case("a.add(b)", np.add, np.array(3), np.array(4), scalar=False)
    for _ in range(24):
        shape = tuple(int(n) for n in RNG.integers(0, 5, size=RNG.integers(0, 5)))
        rhs_shape = tuple(n if RNG.integers(2) else 1 for n in shape)
        rhs_shape = rhs_shape[int(RNG.integers(len(rhs_shape) + 1)):]
        case("a.add(b)", np.add, samples("float32", shape), samples("int16", rhs_shape))
    case("a.round(1)", lambda a: a.round(1), np.array([1.25, 1.35, -0.05, -0.0], dtype="float32"))
    case("a.round(-1)", lambda a: a.round(-1), np.array([-15, -25, 25, 128], dtype="int16"))
    case("nd.allclose(a,b,{equalNan:true})", lambda a,b: np.allclose(a,b,equal_nan=True),
         np.array([np.nan, -np.inf, 3]), np.array([np.nan, -np.inf, 3.00001]), scalar=True)
    case("nd.arrayEqual(a,b)", np.array_equal, np.ones(2), np.ones((2, 1)), scalar=True)


def reductions():
    ops = dict(sum="sum", prod="prod", mean="mean", max="max", min="min", any="any", all="all",
               countNonzero="count_nonzero", argmax="argmax", argmin="argmin", median="median")
    for ty in DTYPES:
        for shape in [(4, 3, 5), (), (2, 0, 3)]:
            a = samples(ty, shape)
            for op, np_op in ops.items():
                fn = getattr(np, np_op)
                # NumPy also defines uint64 accumulation, which has no public ctx.nd dtype.
                if ty.startswith("u") and op in ("sum", "prod"):
                    fn = lambda a, fn=fn, **kw: fn(a, dtype="int64", **kw)
                    options = "dtype:'int64',"
                else:
                    options = ""
                case(f"a.{op}({{{options}}})", fn, a, scalar=True, ulp=2 if op == "mean" else 0)
                if shape:
                    case(f"a.{op}({{{options}axis:-2,keepdims:true}})",
                         lambda a, fn=fn: fn(a, axis=-2, keepdims=True), a, ulp=2 if op == "mean" else 0)
    a = np.array([[np.nan, 1, -np.inf], [-0., 0., np.inf], [3, 2, 2]], dtype="float32")
    for op in ("max", "min", "argmax", "argmin"):
        case(f"a.{op}({{axis:-1}})", lambda a, op=op: getattr(np, op)(a, axis=-1), a)
    case("a.sum({axis:[0,-1]})", lambda a: a.sum(axis=(0, -1)), samples("int16", (2, 3, 4)))
    case("a.sum({axis:[0,0]})", lambda a: a.sum(axis=(0, 0)), a)
    case("a.percentile(50,{axis:0})", lambda a: np.percentile(a, 50, axis=0), np.empty((0, 2)))
    for ty in ("int32", "float16", "float32", "float64"):
        a = samples(ty, (2, 4, 3))
        case("a.percentile([0,25,90,100],{axis:1,keepdims:true})",
             lambda a: np.percentile(a, [0,25,90,100], axis=1, keepdims=True), a, ulp=3)
        case("nd.percentile(a,50,{method:'nearest'})", lambda a: np.percentile(a, 50, method="nearest"),
             a, scalar=True)
        case("a.cumsum({axis:-2})", lambda a: a.cumsum(axis=-2), a)
        case("a.maximumAccumulate({axis:-1})", lambda a: np.maximum.accumulate(a, axis=-1), a)


def ordering_and_linear():
    a = np.array([[1, 1, 9], [4, -3, 2], [1, 1, 9]], dtype="int32")
    b = np.arange(9, dtype="int16").reshape(3, 3)
    for op, options, kw in [("concatenate", "{axis:-1}", {"axis": -1}),
                             ("stack", "{axis:-2}", {"axis": -2}), ("vstack", "{}", {}), ("dstack", "{}", {})]:
        case(f"nd.{op}([a,b],{options})", lambda a,b,op=op,kw=kw: getattr(np,op)([a,b], **kw), a, b)
    case("nd.concatenate([a,b],{axis:null})", lambda a,b: np.concatenate([a,b], axis=None), a, b)
    case("a.repeat([1,0,2],{axis:-1})", lambda a: a.repeat([1, 0, 2], axis=-1), a)
    case("a.repeat(2)", lambda a: a.repeat(2), a)
    af = np.array([[3, np.nan, 1, 4, 1], [2, np.inf, -3, -0., 0.]], dtype="float64")
    case("nd.sort(a,{kind:'stable'})", lambda a: np.sort(a, kind="stable"), af)
    case("nd.sort(a)", np.sort, np.array([[2, 1, 0], [7, -5, 6]]))
    case("(() => {a.get('::-1').sort({axis:0}); return a;})()", sort_view, a)
    case("a.argsort({axis:null,kind:'stable'})", lambda a: np.argsort(a, axis=None, kind="stable"), af)
    case("a.argsort({axis:0,kind:'stable'})", lambda a: np.argsort(a, axis=0, kind="stable"), af)
    case("nd.lexsort([a,b],{axis:0})", lambda a,b: np.lexsort([a,b], axis=0), a, b)
    opts = "{returnIndex:true,returnInverse:true,returnCounts:true}"
    case(f"a.unique({opts})", lambda a: np.unique(a, return_index=True, return_inverse=True, return_counts=True), af)
    case(f"a.unique({{axis:0,...{opts}}})",
         lambda a: np.unique(a, axis=0, return_index=True, return_inverse=True, return_counts=True), a)
    case("a.searchsorted(b,{side:'right'})", lambda a,b: np.searchsorted(a,b,side="right"),
         np.array([-np.inf, -1, 2, 2, np.nan]), np.array([[0, np.nan], [2, -np.inf]]))
    for ty in DTYPES:
        a, b = samples(ty, (2, 1, 2, 3)), samples(ty, (1, 3, 3, 4))
        case("a.matmul(b)", np.matmul, a, b, ulp=4 if ty.startswith("float") else 0)
        case("a.dot(b)", np.dot, a, b, ulp=4 if ty.startswith("float") else 0)
        a, b = samples(ty, (3, 3)), samples(ty, (3,))
        case("a.cross(b)", np.cross, a, b, ulp=3 if ty.startswith("float") else 0)
    a, b = samples("float64", (1, 3, 2)), samples("float64", (4, 3, 2))
    case("a.cross(b,{axis:-2})", lambda a,b: np.cross(a,b,axis=-2), a, b, ulp=4)
    case("nd.linalg.norm(a,{axis:-1,keepdims:true})", lambda a: np.linalg.norm(a,axis=-1,keepdims=True), a, ulp=4)
    case("nd.linalg.norm(b,{axis:[-2,-1],ord:-1})", lambda _a,b: np.linalg.norm(b,axis=(-2,-1),ord=-1), a,b, ulp=4)
    a = np.array([[[3., 0.], [0., -4.]], [[-1., -1.], [1., -1.]]])
    for p in [2, -2, "nuc"]:
        case(f"nd.linalg.norm(a,{{axis:[-2,-1],ord:{json.dumps(p)}}})",
             lambda a,p=p: np.linalg.norm(a, axis=(-2,-1), ord=p), a, ulp=4)


def sort_view(a):
    a = a.copy()
    a[::-1].sort(axis=0)
    return a


def write_npz_fixtures():
    arrays = {
        dtype: np.array([True, False] if dtype == "bool" else
                        [2**60 + 3, -(2**60 + 5)] if dtype == "int64" else
                        [1.25, -0.0] if dtype.startswith("float") else [1, 2],
                        dtype=dtype)
        for dtype in DTYPES
    }
    arrays["scalar"] = np.array(17, dtype="int32")
    arrays["empty"] = np.empty((2, 0, 3), dtype="float32")
    np.savez(Path(__file__).with_name("numpy_roundtrip.npz"), **arrays)
    np.savez(Path(__file__).with_name("numpy_unsupported.npz"),
             unknown=np.array([2**63], dtype="uint64"))


def main():
    create_and_index()
    math()
    reductions()
    ordering_and_linear()
    # Pin deterministic key order and avoid platform-dependent newlines.
    # The binary array payloads are inline hex, so no JSON number can round a tensor value.
    path = Path(__file__).with_name("numpy_cases.json")
    payload = json.dumps({"numpy": np.__version__, "cases": CASES}, separators=(",", ":"),
                         sort_keys=True, allow_nan=False) + "\n"
    assert len(payload.encode()) < 2_000_000
    path.write_bytes(payload.encode())
    print(f"{len(CASES)} cases, {len(payload):,} bytes")
    write_npz_fixtures()


if __name__ == "__main__":
    main()
