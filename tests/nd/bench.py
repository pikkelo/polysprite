"""Compare native ctx.nd in QuickJS with NumPy. Run outside the test gate."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

import numpy as np


def fixtures():
    depth = (np.arange(200_000) * 1_103_515_245 % 2**31).astype("float32") / np.float32(2**31)
    coord = np.arange(1024)
    img = (coord[:, None] * 3 + coord * 5).astype("uint8")
    img[3:90, 5:300] = 0
    img = np.broadcast_to(img[..., None], (1024, 1024, 4)).copy()
    pixels = (np.arange(512*512) % 64).astype("uint8").reshape(512, 512)
    table = np.arange(192, dtype="uint8").reshape(64, 3)
    points = (np.arange(150_000, dtype="float32") % 83).reshape(50_000, 3) / np.float32(10)
    rot = np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]], dtype="float32")
    offset = np.array([3, 2, 1], dtype="float32")

    def alpha():
        y, x = np.nonzero(img[..., 3] > 127)
        return y.min(), x.min(), y.max(), x.max()

    def palette():
        rgb = table[pixels]
        rgb[pixels == 0] = 0
        return rgb

    def mesh():
        xyz = points @ rot + offset
        normals = np.cross(xyz, points)
        return xyz, normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), np.float32(1e-6))

    # Match aiming's padded per-triangle tiles on a 384 × 384 screen. This times
    # barycentric coverage, before depth, texture tests and winner selection.
    i = np.arange(288)[:, None, None]
    xmin, ymin = i * 37 % (384 - 47), i * 53 % (384 - 39)
    xmax, ymax = xmin + i % 31 + 15, ymin + i % 27 + 11
    x0, y0 = xmin + 0.25, ymin + 0.25
    x1, y1 = xmax - 0.25, y0 + 2
    x2, y2 = x0 + 3, ymax - 0.25
    inv_area = 1 / ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    j = np.arange(46)[None, None, :]
    k = np.arange(38)[None, :, None]

    def raster():
        gx, gy = xmin + j, ymin + k
        cx, cy = gx + 0.5, gy + 0.5
        l0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv_area
        l1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv_area
        l2 = 1.0 - l0 - l1
        mask = (gx <= xmax) & (gy <= ymax) & (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        return np.count_nonzero(mask)

    return {"alpha": alpha, "palette": palette, "mesh": mesh, "argsort": lambda: np.argsort(depth, kind="stable"),
            "raster": raster}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="Path to the nd_runner executable")
    parser.add_argument("--baseline", type=Path, help="Compare with an earlier nd_runner on the same workloads")
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--only", choices=("alpha", "palette", "mesh", "argsort", "raster"))
    args = parser.parse_args()
    workload = Path(__file__).with_name("bench.js").read_text(encoding="utf-8")
    for name, numpy_run in fixtures().items():
        if args.only and name != args.only:
            continue
        spec = {"files": {"test.js": workload}, "args": [name, args.repeat]}
        reference = numpy_run()

        def run(executable):
            response = subprocess.run([str(executable.resolve())], input=json.dumps(spec), text=True,
                                      capture_output=True, check=True)
            result = json.loads(response.stdout)["result"]
            if name == "raster" and result["sample"] != reference:
                raise ValueError(f"Barycentric coverage differs: ctx.nd={result['sample']}, NumPy={reference}")
            return median(result["times"])

        before = f"  before {run(args.baseline):8.2f} ms" if args.baseline else ""
        after = run(args.runner)
        del reference
        elapsed = []
        for _ in range(args.repeat):
            start = perf_counter()
            result = numpy_run()
            elapsed.append(1000 * (perf_counter() - start))
            del result
        print(f"{name:8}{before}    ctx.nd {after:8.2f} ms    numpy {median(elapsed):8.2f} ms", flush=True)


if __name__ == "__main__":
    main()
