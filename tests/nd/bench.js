const nd = globalThis.__nd;

function fixture(name) {
  if (name === "argsort") {
    const depth = nd.arange(200000).mul(1103515245).mod(2147483648).astype("float32").div(2147483648);
    return () => depth.argsort({kind: "stable"}).get(0).item();
  }
  if (name === "alpha") {
    const x = nd.arange(1024);
    const alpha = x.reshape([1024, 1]).mul(3).add(x.mul(5)).astype("uint8");
    alpha.get("3:90,5:300").set("...", 0);
    const rgba = nd.stack([alpha, alpha, alpha, alpha], {axis: -1});
    return () => {
      const [y, x] = rgba.get("...,3").gt(127).nonzero();
      return y.min() + x.min() + y.max() + x.max();
    };
  }
  if (name === "palette") {
    const pixels = nd.arange(512*512).mod(64).astype("uint8").reshape([512, 512]);
    const table = nd.arange(192, {dtype: "uint8"}).reshape([64, 3]);
    return () => {
      const rgb = table.get(pixels);
      rgb.set(pixels.eq(0), 0);
      return rgb.get("1,1,1").item();
    };
  }
  if (name === "mesh") {
    const points = nd.arange(150000, {dtype: "float32"}).mod(83).reshape([50000, 3]).div(10);
    const rot = nd.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]], "float32");
    const offset = nd.array([3, 2, 1], "float32");
    return () => {
      const xyz = points.matmul(rot).add(offset);
      const normals = xyz.cross(points);
      return normals.div(nd.linalg.norm(normals, {axis: -1, keepdims: true}).maximum(1e-6)).get("0,0").item();
    };
  }
  if (name === "raster") {
    const side = 384;
    const i = nd.arange(288);
    const column = a => a.reshape([-1, 1, 1]);
    const xmin = column(i.mul(37).mod(side - 47));
    const ymin = column(i.mul(53).mod(side - 39));
    const xmax = xmin.add(column(i.mod(31))).add(15);
    const ymax = ymin.add(column(i.mod(27))).add(11);
    const x0 = xmin.astype("float64").add(0.25);
    const y0 = ymin.astype("float64").add(0.25);
    const x1 = xmax.astype("float64").sub(0.25);
    const y1 = y0.add(2);
    const x2 = x0.add(3);
    const y2 = ymax.astype("float64").sub(0.25);
    const inv = nd.div(1, x1.sub(x0).mul(y2.sub(y0)).sub(x2.sub(x0).mul(y1.sub(y0))));
    const j = nd.arange(46).reshape([1, 1, 46]);
    const k = nd.arange(38).reshape([1, 38, 1]);
    return () => {
      const gx = xmin.add(j);
      const gy = ymin.add(k);
      const cx = gx.astype("float64").add(0.5);
      const cy = gy.astype("float64").add(0.5);
      const l0 = x1.sub(cx).mul(y2.sub(cy)).sub(x2.sub(cx).mul(y1.sub(cy))).mul(inv);
      const l1 = x2.sub(cx).mul(y0.sub(cy)).sub(x0.sub(cx).mul(y2.sub(cy))).mul(inv);
      const l2 = nd.sub(1, l0).sub(l1);
      return gx.le(xmax).and(gy.le(ymax)).and(l0.ge(-1e-6)).and(l1.ge(-1e-6)).and(l2.ge(-1e-6)).countNonzero();
    };
  }
  throw new Error("Unknown benchmark workload " + name);
}

definePlugin({
  run(name, repeat) {
    const run = fixture(name);
    const sample = run();
    const times = [];
    for (let i = 0; i < repeat; ++i) {
      const start = Date.now();
      run();
      times.push(Date.now() - start);
    }
    return { times, sample };
  },
});
