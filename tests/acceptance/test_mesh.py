"""Native mesh downloads, knife state and rebuild refusals."""
import base64
import io
import json
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
import trimesh

from js_reference import call_pure_character_helper
from regressions import ExpectedRegression
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, project, stage_project

ASSET = LOWPOLY + "/asset/variant/"
KNIFE_STATE = LOWPOLY + "/mesh/knife-state"
REBUILD = LOWPOLY + "/mesh/redecimate"
CUT = {"eye": [0, 1, 2], "r0": [0.1, 0, -1], "r1": [-0.1, 0, -1], "dmin": 0.5, "dmax": 3}


def knife_file(directory, cuts, *, whole=True):
    arrays = {"cuts": np.array(json.dumps(cuts))}
    if whole:
        arrays.update(latents=np.zeros((1, 2, 64), np.float16), octree=np.array(256, np.int32), to_aligned=np.eye(4))
    np.savez(directory / "hp_knife.npz", **arrays)


def test_sanitize_cut():
    values = [{**CUT, "gap": 1.0}, {**CUT, "gap": 0}, CUT, CUT, {**CUT, "eye": [1, 2, 3, 4]}]
    bad = [({**CUT, "eye": [1, 2]}, "vectors"), ({**CUT, "r0": None}, "missing r0"),
           ({**CUT, "r1": [1, "a", 2]}, "vector value"), ({**CUT, "eye": [True, 1, 2]}, "vector value"),
           ({key: value for key, value in CUT.items() if key != "dmax"}, "missing dmax"), ("x", "missing dmin")]
    args = [[value, gap] for value, gap in zip(values, [0.012, 0.012, 0.02, 0.012, 0.012], strict=True)]
    results = call_pure_character_helper("mesh.js", "knifeCut", [*args, *[[value, 0.012] for value, _ in bad]])
    assert [row["value"]["gap"] for row in results[:4]] == [0.06, 0.003, 0.02, 0.012]
    assert results[4]["value"]["eye"] == [1.0, 2.0, 3.0]
    for row, (_, expected) in zip(results[5:], bad, strict=True):
        assert row["code"] == "bad_request" and expected in row["message"]


def test_rig_carry_spec_is_application_state(studio):
    # A saved tetrahedron keeps UV repack independent of previously baked views.
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(file_type="glb")
    pending = {"preset": "mixamo_22", "animations": False}
    for title, saved in (("No pending rig", None), ("Pending rig", pending)):
        stage_project(studio.projects_dir, title, files={MESH: mesh}, data={
            "variants": {"default": {"id": "default", "rerig_pending": saved, "selected_clips": []}},
        })
        studio.open_project(title)
        api(studio, "POST", LOWPOLY + "/uv/repack", {})
        assert not (open_path(studio) / MESH.with_name("rigged_mesh.glb")).exists()
        variant = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
        if saved is None:
            assert variant.get("rerig_pending") is None
        else:
            rerig = variant["rerig_pending"]
            assert (rerig["preset"], rerig["animations"], variant.get("joint_overrides"), variant["selected_clips"]) == (
                "mixamo_22", False, None, [],
            )
