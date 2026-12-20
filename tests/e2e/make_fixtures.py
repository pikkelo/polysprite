"""Generate the e2e smoke-suite fixtures (CPU only, a few hundred KB, nothing committed).

    <engine python> tests/e2e/make_fixtures.py <out_dir>

Runs under the engine's Python (it has numpy, PIL and trimesh; the Playwright venv does not).
Writes into <out_dir>:
  concept.png    256x256 RGBA character silhouette on a transparent background (no rembg needed)
  humanoid.glb   textured T-pose box character, 1.7 m, Y-up (auto-rigs on the CPU)
  prop.glb       a small cart: a body and four separate wheels (props: parts / Front & Size)
"""

import io
import os
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw


def concept_png(path: str) -> None:
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    skin, shirt, pants, hair = (236, 196, 160, 255), (60, 110, 200, 255), (50, 50, 70, 255), (120, 70, 40, 255)
    d.ellipse([104, 24, 152, 72], fill=skin)            # head
    d.rectangle([100, 20, 156, 40], fill=hair)          # hair
    d.rectangle([96, 74, 160, 150], fill=shirt)         # torso
    d.rectangle([40, 80, 96, 96], fill=shirt)           # arms (T-pose)
    d.rectangle([160, 80, 216, 96], fill=shirt)
    d.rectangle([100, 150, 126, 236], fill=pants)       # legs
    d.rectangle([130, 150, 156, 236], fill=pants)
    img.save(path)


def _box(c, e, sub=1):
    m = trimesh.creation.box(extents=e)
    m.apply_translation(c)
    for _ in range(sub):
        m = m.subdivide()
    return m


def _texture(size=64) -> Image.Image:
    """A coarse 4x4 colour checker so paint strokes and palettes have something to work on."""
    cols = [(200, 60, 60), (60, 160, 80), (60, 90, 200), (220, 190, 80)]
    img = Image.new("RGB", (size, size))
    px = img.load()
    cell = size // 4
    for y in range(size):
        for x in range(size):
            px[x, y] = cols[((x // cell) + (y // cell)) % 4]
    return img


def _textured(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Planar front UVs (x, y over the bounds) and the checker texture."""
    v = mesh.vertices
    lo, hi = v.min(0), v.max(0)
    span = np.maximum(hi - lo, 1e-6)
    uv = np.stack([(v[:, 0] - lo[0]) / span[0], (v[:, 1] - lo[1]) / span[1]], 1)
    mat = trimesh.visual.material.SimpleMaterial(image=_texture())
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=_texture(), material=mat)
    return mesh


def humanoid_glb(path: str) -> None:
    """Same proportions as tests/test_weight_paint.humanoid_glb (which the CPU rigger handles)."""
    parts = [
        _box([0, 1.15, 0], [0.34, 0.55, 0.2]), _box([0, 1.56, 0], [0.22, 0.24, 0.22]),
        _box([0, 1.42, 0], [0.1, 0.1, 0.1]),
        _box([0.47, 1.36, 0], [0.62, 0.1, 0.1]), _box([-0.47, 1.36, 0], [0.62, 0.1, 0.1]),
        _box([0.1, 0.44, 0], [0.13, 0.88, 0.14]), _box([-0.1, 0.44, 0], [0.13, 0.88, 0.14]),
    ]
    body = _textured(trimesh.util.concatenate(parts))
    with open(path, "wb") as f:
        f.write(body.export(file_type="glb"))


def prop_glb(path: str) -> None:
    """A cart 1.2 m long (Z): a body box and four separate wheel cylinders (separate pieces)."""
    parts = [_box([0, 0.45, 0], [0.6, 0.3, 1.2], 1)]
    for x in (-0.36, 0.36):
        for z in (-0.4, 0.4):
            w = trimesh.creation.cylinder(radius=0.18, height=0.1, sections=12)
            w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            w.apply_translation([x, 0.18, z])
            parts.append(w)
    cart = _textured(trimesh.util.concatenate(parts))
    with open(path, "wb") as f:
        f.write(cart.export(file_type="glb"))


def main(out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    concept_png(os.path.join(out_dir, "concept.png"))
    humanoid_glb(os.path.join(out_dir, "humanoid.glb"))
    prop_glb(os.path.join(out_dir, "prop.glb"))
    total = sum(os.path.getsize(os.path.join(out_dir, n)) for n in os.listdir(out_dir))
    print(f"[fixtures] {out_dir}: {total // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.getcwd(), "e2e_fixtures")))
