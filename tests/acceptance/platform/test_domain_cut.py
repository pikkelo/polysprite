"""The pinned CSG request shapes through the real checked kernel adapter."""
import pytest

from bundled_plugins import textured_box_glb
from test_plugin_kernels import binary, kernel_probe, run, unpack


def carve(studio, cuts, status=200):
    return run(studio, "mesh_sdf_carve", {"mesh": binary(textured_box_glb(extents=(1.0,1.0,0.8))),
        "res": 64, "pad": 0, "space": "aligned", "cuts": cuts}, status=status)


def test_sanitize_and_roundtrip_box_and_cylinder(kernel_probe):
    plane = {"eye": [0,0,3], "r0": [-1,0,-3], "r1": [1,0,-3], "dmin": 1.0, "dmax": 5.0, "gap": 0.015}
    box = {"kind": "box", "mode": "carve", "center": [0.1,0.5,0.0], "half": [0.2,0.3,0.25], "mirror_x": True}
    cylinder = {"kind": "cylinder", "mode": "separate", "center": [0.35,0.25,0.0], "axis": [2.0,0.0,0.0],
                "radius": 0.18, "half_height": 0.12, "gap": 0.02, "mirror_x": True}
    defaults = carve(kernel_probe, [plane, box, cylinder])
    canonical = carve(kernel_probe, [{**plane, "enabled": True},
        {**box, "axis_u": [1.0,0.0,0.0], "axis_v": [0.0,1.0,0.0], "axis_w": [0.0,0.0,1.0], "enabled": True},
        {**cylinder, "axis": [1.0,0.0,0.0], "enabled": True}])
    assert defaults["carved"] == canonical["carved"] > 0
    assert unpack(defaults["body"]) == unpack(canonical["body"])


@pytest.mark.parametrize("cut", [
    {"kind": "sphere", "center": [0,0,0]},
    {"kind": "box", "mode": "explode", "center": [0,0,0], "half": [0.1,0.1,0.1]},
    {"kind": "box", "center": [0,0,0], "half": [0.1,-0.1,0.1]},
    {"kind": "cylinder", "center": [0,0,0], "axis": [0,0,0], "radius": 0.1, "half_height": 0.1},
    {"kind": "cylinder", "center": [0,0,0], "axis": [1,0,0], "radius": 0.0, "half_height": 0.1},
])
def test_sanitize_cut_rejects_invalid_csg(kernel_probe, cut):
    rejected = carve(kernel_probe, [cut], status=400)
    assert rejected["code"] == "bad_request" and rejected["state_changed"] is False
