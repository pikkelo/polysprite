"""Fit to Height assertions on native meshes and edit-layer files."""
import base64
import hashlib
import io
import json
import math

import numpy as np
import pytest
import trimesh

from regressions import ExpectedRegression
from test_kernels_mesh import BOX_FACES, CUT, box, glb
from test_kernels_rig import humanoid, rig_binding
from test_mesh_project import sphere
from test_outline_export import parse, read_accessor
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, stage_project
from test_props import PROPS

ALIGN = LOWPOLY + "/mesh/align"
HP = MESH.with_name("hp_mesh.glb")


def positions(mesh_kernels, mesh):
    return np.asarray(mesh_kernels("positions", mesh)["positions"]).reshape(-1, 3)


def stamp_signature(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()[:16]


def test_redecimate_with_stamps_deleted_parts_and_wiggle(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    piece = box([2.9, -0.1, -0.1], [3.1, 0.1, 0.1])
    [body] = trimesh.load_scene(io.BytesIO(sphere(24)), file_type="glb", process=False).geometry.values()
    high_poly = trimesh.util.concatenate([body, trimesh.Trimesh(vertices=piece, faces=BOX_FACES,
                                                                process=False)]).export(file_type="glb")
    old_mesh = sphere(12)
    old_positions = positions(mesh_kernels, old_mesh)
    wiggle = np.where(old_positions[:, 1:2] > 0, 1.0, 0.0).repeat(3, 1).astype("<f4")
    textured = mesh_kernels("seed-wiggle", old_mesh, wiggle=base64.b64encode(wiggle.tobytes()).decode())
    detail = [[0.0, 1.0, 0.0, 0.5, 1.0, 0]]
    texel = [[0.0, -1.0, 0.0, 0.5, 1.0, 1]]
    stage_project(studio.projects_dir, "Rebuild", files={
        HP: high_poly,
        MESH.with_name("textured_mesh.glb"): base64.b64decode(textured["mesh"], validate=True),
        MESH.with_name("detail_stamps.json"): json.dumps({"version": 1, "stamps": detail}).encode(),
        MESH.with_name("texel_stamps.json"): json.dumps({"version": 1, "stamps": texel, "applied": ""}).encode(),
        MESH.with_name("baked_raw_src.glb"): b"old",
    })
    studio.open_project("Rebuild")
    workspace = open_path(studio)
    directory = workspace / MESH.parent
    np.savez(directory / "removed_parts.npz", points=piece)
    api(studio, "POST", LOWPOLY + "/mesh/redecimate", {"max_faces": 400})

    doc, data = parse((workspace / MESH).read_bytes())
    [primitive] = doc["meshes"][0]["primitives"]
    attrs = primitive["attributes"]
    points = read_accessor(doc, data, attrs["POSITION"])
    faces = read_accessor(doc, data, primitive["indices"]).ravel()
    carried = read_accessor(doc, data, attrs["_WIGGLE"])
    assert len(faces) // 3 <= 400 and points[faces, 0].max() < 2
    assert carried[points[:, 1] > 0.2].min() == 1.0 and carried[points[:, 1] < -0.2].max() == 0
    assert json.loads((directory / "detail_applied.json").read_text(encoding="utf-8")) == {"applied": stamp_signature(detail)}
    saved_texel = json.loads((directory / "texel_stamps.json").read_text(encoding="utf-8"))
    assert saved_texel["applied"] == stamp_signature(texel) != ""
    assert not (directory / "baked_raw_src.glb").exists() and not (directory / "textured_mesh.glb").exists()
    assert studio.raw("GET", LOWPOLY + "/asset/variant/textured_mesh.glb?variant=default")[0] == 404
    state = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    assert state["sculpted"] is False
    assert state["mesh_metrics"]["vertices"] == len(points) and state["mesh_metrics"]["triangles"] == len(faces) // 3


def test_redecimate_with_a_rig_rebuilds_it_in_python(mesh_kernel_host, mesh_kernels, rig_binding):
    studio = mesh_kernel_host
    source = sphere(12)
    prepared, skin = rig_binding(source)
    assembled = mesh_kernels("rig-assemble", prepared, skin=base64.b64encode(skin).decode())
    applied = base64.b64decode(assembled["mesh"], validate=True)
    stage_project(studio.projects_dir, "Rigged mesh", files={
        HP: source, MESH: source, MESH.with_name("rigged_mesh.glb"): applied,
        MESH.with_name("rig_base.glb"): skin, MESH.with_name("rig_skin.glb"): skin,
    }, data={"variants": {"default": {"id": "default", "rig_info": assembled["info"]}}})
    studio.open_project("Rigged mesh")
    result = api(studio, "POST", LOWPOLY + "/mesh/redecimate", {})
    rerig = result["rerig"]
    assert rerig["rerigged"] is True and rerig["rig_info"]["preset"] == "mixamo_22"
    assert "/rigged_mesh.glb?" in rerig["mesh_url"]
    new_rig = (open_path(studio) / MESH.with_name("rigged_mesh.glb")).read_bytes()
    assert studio.raw("GET", rerig["mesh_url"])[2] == new_rig
    assert new_rig != applied
    assert mesh_kernels("read-rig", new_rig)["bones"] == mesh_kernels("read-rig", applied)["bones"]


def test_fit_an_outfit_onto_the_base(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    base = sphere(16, radius=0.5, center=(0.0, 0.5, 0.0))
    offset = sphere(16, radius=0.5, center=(2.0, 2.5, 2.0))
    armour = "variants/armour/lowpoly/uv_mesh.glb"
    stage_project(studio.projects_dir, "Fit", files={HP: base, armour: offset})
    studio.open_project("Fit")

    api(studio, "POST", ALIGN, {"variant": "armour", "target_height": 3.0})
    alignment = mesh_kernels("align", offset, base=base64.b64encode(base).decode())
    expected = np.column_stack([positions(mesh_kernels, offset), np.ones(512)]) @ np.asarray(alignment["matrix"]).T
    actual = positions(mesh_kernels, (open_path(studio) / armour).read_bytes())
    np.testing.assert_allclose(actual, expected[:, :3], atol=1e-5)


def test_layer_orchestration_rotates_and_translates_weight_fixes_and_parts(mesh_kernel_host, mesh_kernels, rig_binding):
    studio = mesh_kernel_host
    base, skin = rig_binding(humanoid())
    assembled = mesh_kernels("rig-assemble", base, skin=base64.b64encode(skin).decode(),
                             include_test_anims=False, selected_clips=[])
    rigged = base64.b64decode(assembled["mesh"], validate=True)
    rows = mesh_kernels("weight-probe", rigged, info=assembled["info"])
    fixes = base64.b64decode(rows["fixed"], validate=True)
    assert rows["changed"] > 0
    stage_project(studio.projects_dir, "Part layers", "prop", files={
        MESH: glb(box([0, 1, 0], [2, 2, 4])), MESH.with_name("weight_fixes.npz"): fixes,
    })
    studio.open_project("Part layers")
    api(studio, "POST", PROPS + "/parts/detect", {"guess_roles": False})
    folder = open_path(studio) / MESH.parent
    parts = folder / "parts.json"
    before_parts = json.loads(parts.read_text(encoding="utf-8"))

    # This framing and yaw generate the original test's exact layer delta.
    (folder / "uv_mesh.glb").write_bytes(glb(box([3, 2, -4], [5, 3, -2])))
    matrix = np.array([[0, 0, 1, 3], [0, 1, 0, -2], [-1, 0, 0, 4], [0, 0, 0, 1]], dtype=np.float64)
    result = api(studio, "POST", PROPS + "/align", {"rotate_quarter": 1})
    assert np.asarray(result["align_metrics"]["last_delta"]) == pytest.approx(matrix, abs=1e-8)
    with np.load(io.BytesIO(fixes), allow_pickle=False) as before, np.load(folder / "weight_fixes.npz", allow_pickle=False) as after:
        expected = np.c_[before["pos"], np.ones(len(before["pos"]))] @ matrix.T
        assert after["pos"] == pytest.approx(expected[:, :3], abs=1e-6)
        np.testing.assert_array_equal(after["j"], before["j"])
        np.testing.assert_array_equal(after["w"], before["w"])
    after_parts = json.loads(parts.read_text(encoding="utf-8"))
    for before, after in zip(before_parts["parts"], after_parts["parts"], strict=True):
        assert after["pivot"] == pytest.approx((matrix @ [*before["pivot"], 1])[:3], abs=1e-5)
        assert after["axis"] == pytest.approx(matrix[:3, :3] @ before["axis"], abs=1e-5)
