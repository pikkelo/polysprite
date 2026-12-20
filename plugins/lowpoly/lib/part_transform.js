function rounded(vector, factor) {
  return vector.map(value => {
    const scaled = Math.abs(value) * factor;
    const whole = Math.floor(scaled);
    const nearest = whole + Number(scaled - whole >= 0.5);
    return Math.sign(value) * nearest / factor;
  });
}

function unit([x, y, z]) {
  const length = Math.sqrt(x * x + y * y + z * z);
  return Number.isFinite(length) && length >= 1e-12 ? [x / length, y / length, z / length] : [0, 1, 0];
}

export function transformParts(doc, matrix) {
  const rows = matrix.slice(0, 3);
  const linear = ([x, y, z]) => rows.map(row => row[0] * x + row[1] * y + row[2] * z);
  const point = v => linear(v).map((value, i) => value + rows[i][3]);
  const parts = doc.parts.map(part => {
    const { auto, stats } = part;
    const [lo, hi] = stats.bbox;
    const lower = [Infinity, Infinity, Infinity], upper = [-Infinity, -Infinity, -Infinity];
    for (const x of [lo[0], hi[0]]) {
      for (const y of [lo[1], hi[1]]) {
        for (const z of [lo[2], hi[2]]) {
          const corner = point([x, y, z]);
          for (let i = 0; i < 3; i++) {
            lower[i] = Math.min(lower[i], corner[i]);
            upper[i] = Math.max(upper[i], corner[i]);
          }
        }
      }
    }
    return {
      ...part,
      pivot: rounded(point(part.pivot), 100000),
      axis: rounded(unit(linear(part.axis)), 100000),
      anchors: part.anchors.map(anchor => rounded(point(anchor), 100000)),
      auto: { ...auto, pivot: rounded(point(auto.pivot), 100000),
        axis: rounded(unit(linear(auto.axis)), 100000) },
      stats: {
        ...stats,
        center: rounded(point(stats.center), 10000),
        long_axis: rounded(unit(linear(stats.long_axis)), 10000),
        thin_axis: rounded(unit(linear(stats.thin_axis)), 10000),
        bbox: [rounded(lower, 10000), rounded(upper, 10000)],
        size: rounded(upper.map((value, i) => value - lower[i]), 10000),
      },
    };
  });
  return { ...doc, parts };
}
