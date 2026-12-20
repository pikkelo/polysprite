"""Texture rendering fingerprints on the native CPU plugin bridge."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from test_kernels_image import kernels, png  # noqa: F401 - pytest fixture
from test_kernels_mesh import KERNEL, glb
from test_projects_manage import api

FIX = Path(__file__).resolve().parents[1] / "fixtures/kernels_texture"
WANT = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
SIX = [[0, 0], [0, 90], [0, 180], [0, 270], [90, 0], [-90, 180]]
SIX_WEIGHTS = [1.0, 0.20, 0.70, 0.20, 0.08, 0.08]


def pixels(encoded):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))))


def same(key, image):
    assert {"shape": list(image.shape), "sha256": hashlib.sha256(image.tobytes()).hexdigest()} == WANT[key], key


def test_cameras(mesh_kernel_host):
    angles = [[0, 0], [0, 90], [20, 45], [-20, 300], [90, 0], [-90, 180]]
    result = api(mesh_kernel_host, "POST", KERNEL + "/cameras", {"cameras": angles})
    assert {"views": result["cameras"], "weights": result["weights"]} == WANT["active_views"]
    assert result["camera_info"] == WANT["camera_info"]
    assert len(result["cameras"]) == len(result["weights"]) == 6


def test_render_layouts(mesh_kernels):
    mesh = (FIX / "lp.glb").read_bytes()
    result = mesh_kernels("layouts", mesh, cameras=SIX, res=64)
    for name in ("normals", "positions", "depths"):
        assert len(result[name]) == 6
        for index, image in enumerate(result[name]):
            same(f"layouts.{name}.{index}", pixels(image))
    frame = WANT["layouts.frame"]
    assert np.asarray(result["frame"]["center"], np.float32).tolist() == np.asarray(frame["center"], np.float32).tolist()
    assert np.float32(result["frame"]["scale"]) == np.float32(frame["scale"])
    assert result["camera_info"] == WANT["layouts.camera_info"]
    direct = mesh_kernels("layouts", mesh, cameras=SIX, res=64, direct=True)
    assert np.array_equal(pixels(direct["depths"][2]), pixels(result["depths"][2]))


def test_view_passes(mesh_kernels):
    painted = [base64.b64encode((FIX / f"painted_{index}.png").read_bytes()).decode() for index in range(6)]
    result = mesh_kernels("layouts", (FIX / "lp.glb").read_bytes(), cameras=SIX, res=64, painted=painted)
    assert len(result["guarded"]) == 6
    for index, image in enumerate(result["guarded"]):
        same(f"guard_side_views.{index}", pixels(image))


def test_references(kernels):
    cut = (FIX / "ref.png").read_bytes()
    white = (FIX / "ref_white.png").read_bytes()
    assert np.asarray(Image.open(io.BytesIO(cut))).shape == (56, 40, 4)
    prepared = kernels("/prepare-3d", cut, min_side=1024, border_ratio=0.15)
    same("prepare_for_3d", prepared)
    same("prepare_for_3d.small", kernels("/prepare-3d", white, min_side=96, border_ratio=0.25))
    same("prep_paint_ref", kernels("/prepare-paint-ref", prepared))
    same("prep_paint_ref.cutout", kernels("/prepare-paint-ref", cut))


def test_bake_refuses_what_rust_would(mesh_kernel_host):
    path = KERNEL + "/bake-views"
    lp = base64.b64encode((FIX / "lp.glb").read_bytes()).decode()
    empty = {"views": [], "cameras": [], "weights": [], "cfg": {}}
    out = api(mesh_kernel_host, "POST", path, {**empty, "mesh": lp, "cfg": {"tex_rez": 64}}, status=400)
    assert "unknown cfg key 'tex_rez'" in out["detail"]
    out = api(mesh_kernel_host, "POST", path, {**empty, "mesh": "", "tex_res": 64}, status=400)
    assert "tex_res" in out["detail"]
    no_uv = glb(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]], np.uint32))
    view = base64.b64encode(png(np.zeros((8, 8, 3), np.uint8))).decode()
    out = api(mesh_kernel_host, "POST", path, {"mesh": base64.b64encode(no_uv).decode(),
              "views": [view], "cameras": [[0, 0]], "weights": [1.0], "cfg": {}}, status=400)
    assert "no UVs" in out["detail"]


def test_bake_seen_files(mesh_kernel_host):
    # The Rust texture_fixtures test also encodes the mirrored mask and
    # checks the exact save_mask.estimate PNG fingerprint in this fixture.
    path = KERNEL + "/read-bake-seen"
    mask = base64.b64encode((FIX / "bake_seen.png").read_bytes()).decode()
    loaded = api(mesh_kernel_host, "POST", path, {"image": mask})
    same("load_mask", pixels(loaded["mask"]))
    assert loaded["source"] == WANT["load_mask.source"] == "bake"
    invalid = base64.b64encode(b"not a png").decode()
    assert api(mesh_kernel_host, "POST", path, {"image": invalid})["mask"] is None
