"""Front & Size and parts checks using its synthetic mesh and native actions."""
import json

import pytest
import trimesh

from regressions import ExpectedRegression
from test_projects_manage import LOWPOLY, LITE, api, open_path, stage_project

PROPS = LOWPOLY + "/props"
PARTS = PROPS + "/parts"


def chest():
    vertices = []
    faces = []
    triangles = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                 (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    for y0, y1 in ((0.0, 0.4), (0.405, 0.65)):
        start = len(vertices)
        for z in (-0.25, 0.25):
            vertices.extend([(-0.4, y0, z), (0.4, y0, z), (0.4, y1, z), (-0.4, y1, z)])
        faces.extend(tuple(start + index for index in face) for face in triangles)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(file_type="glb")


def open_prop(studio, variants=("default",), *, mesh_file="uv_mesh.glb", mesh_variant="default"):
    files = {f"variants/{variant}/lowpoly/fixture.txt": b"" for variant in variants}
    if mesh_file is not None:
        files[f"variants/{mesh_variant}/lowpoly/{mesh_file}"] = chest()
    stage_project(studio.projects_dir, "Prop", "prop", files)
    studio.open_project("Prop")


def data(studio):
    return api(studio, "GET", LITE + "/state")["project"]["data"]


@pytest.mark.parametrize("path", ["/parts/detect", "/icons", "/parts/bake"])
def test_outfit_ids_are_checked(studio, path):
    open_prop(studio)
    before = data(studio)
    invalid = api(studio, "POST", PROPS + path, {"variant": "../x"}, status=400)
    mixed_status, _, mixed = studio.json("POST", PROPS + path, {"variant": "Armour"})
    missing = api(studio, "POST", PROPS + path, {"variant": "nope"}, status=404)
    assert data(studio) == before
    if (invalid["detail"] == "Invalid variant id '../x': use lowercase letters, digits, '-' or '_'."
            and mixed_status == 404 and mixed["detail"] == "Outfit or variant 'armour' not found."
            and missing["detail"] == "Outfit or variant 'nope' not found."):
        raise ExpectedRegression("Prop variant resolution lowercases Armour and returns 404 rather than rejecting the ID")
    assert invalid["detail"] == "Invalid variant id."
    assert mixed_status == 400 and mixed["detail"] == "Invalid variant id.", mixed
    assert missing["detail"] == "Variant 'nope' not found."


def test_detect_changes_only_the_named_outfit(studio):
    open_prop(studio, variants=("default", "armour"), mesh_variant="armour")
    # An outfit without detected parts answers an empty list, also through the agent tool.
    _, _, tool = studio.json("POST", LITE + "/tools/get_parts?wait=15", {})
    assert tool["result"]["parts"] == [] and tool["result"]["has_parts"] is False, tool
    api(studio, "POST", PARTS + "/detect", {"variant": "armour"})
    variants = data(studio)["variants"]
    assert variants["armour"]["rig_info"]["preset"] == "prop_parts"
    assert not (open_path(studio) / "variants/default/lowpoly/rigged_mesh.glb").is_file()


def test_align_any_mesh_counts(studio):
    open_prop(studio, mesh_file="hp_mesh.glb")
    api(studio, "POST", PROPS + "/align", {"rotate_quarter": -1, "flip": True})
    metrics = data(studio)["variants"]["default"]["align_metrics"]
    assert metrics["quarter_turns"] == 3 and metrics["flip"] is True


@pytest.mark.parametrize(("body", "field"), [
    ({"size_dim": "depth"}, "size_dim"), ({"size_m": 0}, "size_m"), ({"size_m": 5000}, "size_m"),
    ({"preset": "boat"}, "preset"), ({"color": "red"}, None),
])
def test_align_refuses_bad_sizes(studio, body, field):
    open_prop(studio)
    failure = api(studio, "POST", PROPS + "/align", body, status=400)
    if field:
        assert failure["field"] == field


@pytest.mark.parametrize("body", [{"band_frac": 0}, {"band_frac": 0.9}, {"tiny_frac": -1}])
def test_detect_refuses_bad_fractions(studio, body):
    open_prop(studio)
    api(studio, "POST", PARTS + "/detect", body, status=400)


@pytest.mark.parametrize(("body", "needle"), [
    ({"parts": [{"id": "p0", "role": "spaceship"}]}, "Unknown role"),
    ({"parts": [{"id": "p0", "axis_preset": "sideways"}]}, "Unknown axis preset"),
    ({"parts": [{"id": "p0", "pivott": [0, 0, 0]}]}, "pivott"),
    ({"parts": [{"id": "p0", "pivot": [0, 0]}]}, "pivot"),
    ({"parts": [{"id": ""}]}, "part's id"),
    ({"clips": ["idle", "dance"]}, "Unknown clip 'dance'"),
    ({"export_mode": "fbx"}, "Unknown export mode"),
])
def test_update_refuses_what_rust_ignored(studio, body, needle):
    open_prop(studio)
    reply = api(studio, "POST", PARTS, body, status=400)
    if reply["detail"] == "Detect parts first.":
        raise ExpectedRegression(f"Parts detection masks the original validation for {body}")
    assert needle in reply["detail"]


def test_update_keeps_unedited_parts_and_deduplicates_clips(studio):
    open_prop(studio)
    found = api(studio, "POST", PARTS + "/detect", {})
    ids = [part["id"] for part in found["parts_state"]["parts"]]
    update = {"parts": [{"id": ids[1], "pivot": [1, 2, 3]}],
              "clips": ["drive", "idle", "drive"], "export_mode": "nodes", "bake": False}
    parts = api(studio, "POST", PARTS, update)["parts_state"]
    assert parts["export_mode"] == "nodes" and set(parts["clips"]) == {"drive", "idle"} and len(parts["clips"]) == 2
    assert len(parts["parts"]) == 2
    assert next(part for part in parts["parts"] if part["id"] == ids[1])["pivot"] == [1.0, 2.0, 3.0]


def test_kernel_errors_become_action_errors(studio):
    open_prop(studio)
    detected = api(studio, "POST", PARTS + "/detect", {})["parts_state"]
    variant = open_path(studio) / "variants/default/lowpoly"
    parts = (variant / "parts.json").read_bytes()
    rig = (variant / "rigged_mesh.glb").read_bytes()
    failure = api(studio, "POST", PARTS + "/split", {"id": detected["parts"][0]["id"]}, status=400)
    assert "one connected piece" in failure["detail"]
    assert (variant / "parts.json").read_bytes() == parts and (variant / "rigged_mesh.glb").read_bytes() == rig
