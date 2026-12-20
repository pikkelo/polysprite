const FLOAT_DTYPES = ["float16", "float32", "float64"];
const BYTE_DTYPES = ["uint8", "bool"];

function loadArrays(nd, blob, error) {
  try {
    return nd.load(blob);
  } catch (cause) {
    if (cause.code === "cancelled" || cause.code === "nd_limit") throw cause;
    throw new ActionError(error);
  }
}

function vectors(array, error, finite = false) {
  if (!array || !FLOAT_DTYPES.includes(array.dtype) || array.size % 3) throw new ActionError(error);
  const result = array.astype("float32").reshape([-1, 3]);
  if (finite && !result.isfinite().all()) throw new ActionError(error);
  return result;
}

function rows(nd, matrix) {
  const columns = [0, 1, 2].map(col => nd.array(matrix.map(row => row[col]), "float64"));
  return source => {
    const shaped = source.astype("float64");
    return shaped.get(":,0:1").mul(columns[0])
      .add(shaped.get(":,1:2").mul(columns[1])).add(shaped.get(":,2:3").mul(columns[2]));
  };
}

export function transformPositionRows(nd, source, matrix) {
  const linear = rows(nd, matrix.slice(0, 3));
  const offset = nd.array(matrix.slice(0, 3).map(row => row[3]), "float64");
  return linear(source).add(offset).astype("float32");
}

function normalTransform(nd, matrix) {
  const [a, b, c, , d, e, f, , g, h, i] = matrix;
  const cofactors = [
    [e * i - f * h, -(d * i - f * g), d * h - e * g],
    [-(b * i - c * h), a * i - c * g, -(a * h - b * g)],
    [b * f - c * e, -(a * f - c * d), a * e - b * d],
  ];
  const [x, y, z] = cofactors[0];
  const determinant = a * x + b * y + c * z;
  const invertible = Math.abs(determinant) > 1e-18;
  const inv = invertible ? 1 / determinant : 1;
  const rotate = rows(nd, cofactors.map(row => row.map(value => value * inv)));
  return {
    scale: invertible ? Math.fround(Math.cbrt(Math.abs(determinant))) : 1,
    transform(source, sculpt) {
      const rotated = rotate(source);
      const length = rotated.mul(rotated).sum({ axis: 1, keepdims: true }).sqrt();
      const valid = length.gt(1e-20);
      const normal = sculpt
        ? nd.where(valid, rotated.div(length), 0)
        : rotated.div(nd.where(valid, length, 1e-20));
      return normal.astype("float32");
    },
  };
}

function sculptArrays(input, error) {
  const pos = vectors(input.pos, error, true);
  const nrm = vectors(input.nrm, error, true);
  const disp = vectors(input.disp, error, true);
  const base = vectors(input.cur_base, error, true);
  const current = vectors(input.cur_disp, error, true);
  if (nrm.size !== pos.size || disp.size !== pos.size || current.size !== base.size) {
    throw new ActionError(error);
  }
  return { pos, nrm, disp, base, current };
}

const INVALID_SCULPT = "sculpt_layer: invalid sculpt NPZ bytes";

export function currentSculptBase({ nd }, blob) {
  return nd.withTemporaryArrays(() => {
    try {
      const { base } = sculptArrays(loadArrays(nd, blob, INVALID_SCULPT), INVALID_SCULPT);
      return base.size ? base.toBlob() : null;
    } catch (error) {
      if (error.message !== INVALID_SCULPT) throw error;
      return null;
    }
  });
}

export function transformLayer({ nd }, blob, matrix, kind) {
  return nd.withTemporaryArrays(() => {
    const sculpt = kind === "sculpt";
    const error = sculpt ? INVALID_SCULPT : "Invalid paint layer.";
    const input = loadArrays(nd, blob, error);
    const apply = rows(nd, [matrix.slice(0, 3), matrix.slice(4, 7), matrix.slice(8, 11)]);
    const offset = nd.array([matrix[3], matrix[7], matrix[11]], "float64");
    const point = array => apply(array).add(offset).astype("float32");
    const normal = normalTransform(nd, matrix);
    if (sculpt) {
      const { pos, nrm, disp, base, current } = sculptArrays(input, error);
      return nd.savezCompressed({
        version: nd.array(1, "int32"), pos: point(pos), disp: apply(disp).astype("float32"),
        nrm: normal.transform(nrm, true), cur_base: point(base), cur_disp: apply(current).astype("float32"),
      });
    }
    const pos = vectors(input.pos, error);
    const nrm = vectors(input.nrm, error);
    const n = pos.shape[0];
    if (nrm.shape[0] !== n) throw new ActionError(error);
    const { rgb, size, paint, alpha } = input;
    if (!rgb || !BYTE_DTYPES.includes(rgb.dtype) || rgb.size !== n * 3
      || !size || !FLOAT_DTYPES.includes(size.dtype) || size.size !== n) throw new ActionError(error);
    return nd.savez({
      pos: point(pos),
      nrm: normal.transform(nrm, false),
      rgb: rgb.astype("uint8").reshape([n, 3]),
      size: size.astype("float32").reshape([n]).mul(normal.scale),
      paint: paint && BYTE_DTYPES.includes(paint.dtype) && paint.size === n
        ? paint.ne(0).reshape([n]) : nd.ones(n, "bool"),
      alpha: alpha && BYTE_DTYPES.includes(alpha.dtype) && alpha.size === n
        ? nd.where(alpha.astype("uint8").ge(128), 255, 0).astype("uint8").reshape([n]) : nd.full(n, 255, "uint8"),
    });
  });
}
