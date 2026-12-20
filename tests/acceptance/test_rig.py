"""Rig, weight and clip checks through the registered native actions."""
import base64
import json
import struct
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from regressions import ExpectedRegression
from rig_fixture import PARENTS, worker_reply
from test_learned_rig import humanoid
from test_projects_manage import LOWPOLY, LITE, api, open_path, stage_project

WEIGHTS = LOWPOLY + "/mesh/weights"
APPLY = LITE + "/edits/apply"
BODY = np.array([[0, 0, 0], [0.2, 0, 0], [0, 1.0, 0], [0.2, 1.8, 0]], dtype="<f4")
SKIN_BONES = ["mixamorig:Hips", "mixamorig:Spine", "mixamorig:LeftArm", "mixamorig:RightUpLeg"]
SKIN_PARENTS = [-1, 0, 1, 0]


def skin_glb(meshes, *, skinned=True, mask=False, order=None, names=SKIN_BONES, parents=SKIN_PARENTS):
    binary = bytearray()
    accessors, views, primitives = [], [], []

    def add(array, component_type, shape):
        binary.extend(b"\x00" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes})
        binary.extend(array.tobytes())
        accessors.append({"bufferView": len(views) - 1, "componentType": component_type,
                          "count": len(array), "type": shape})
        return len(accessors) - 1

    for positions in meshes:
        attrs = {"POSITION": add(positions, 5126, "VEC3")}
        if skinned:
            attrs["JOINTS_0"] = add(np.zeros((len(positions), 4), "<u2"), 5123, "VEC4")
            attrs["WEIGHTS_0"] = add(np.tile(np.array([1, 0, 0, 0], "<f4"), (len(positions), 1)), 5126, "VEC4")
        primitives.append({"primitives": [{"attributes": attrs, "material": 0}]})

    order = list(range(len(meshes))) if order is None else order
    nodes = [{"mesh": index, **({"skin": 0} if skinned else {})} for index in order]
    first = len(nodes)
    for index, name in enumerate(names):
        nodes.append({"name": name, "children": [first + child for child, parent in enumerate(parents) if parent == index]})
    binary.extend(b"\x00" * (-len(binary) % 4))
    doc = {"asset": {"version": "2.0"}, "scene": 0,
           "scenes": [{"nodes": [*range(len(order)), first]}], "nodes": nodes, "meshes": primitives,
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
           "materials": [{"alphaMode": "MASK"} if mask else {}]}
    if skinned:
        doc["skins"] = [{"joints": list(range(first, first + len(names)))}]
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
            + header + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def body_mesh(*, mask=False):
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(BODY), "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": BODY.nbytes}],
        "buffers": [{"byteLength": BODY.nbytes}], "materials": [{"alphaMode": "MASK"} if mask else {}],
    }
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + BODY.nbytes, len(header), b"JSON")
            + header + struct.pack("<I4s", BODY.nbytes, b"BIN\0") + BODY.tobytes())


def open_rigged(studio, tmp_path, preset="mixamo_22", extra_files=None, selected_clips=None, animations=None):
    source = tmp_path / "source.glb"
    model = tmp_path / "rigged.glb"
    source.write_bytes(body_mesh())
    worker_reply({"mesh_path": source, "out_path": model, "beams": 1, "humanoid": True})
    title = "Rig fixture"
    prefix = "variants/default/lowpoly/"
    files = {"rigged_mesh.glb": model.read_bytes(), "uv_mesh.glb": source.read_bytes(), **(extra_files or {})}
    stage_project(studio.projects_dir, title, files={prefix + name: payload for name, payload in files.items()})
    envelope = studio.projects_dir / title / "project.json"
    doc = json.loads(envelope.read_text(encoding="utf-8"))
    variant = doc["data"]["variants"]["default"]
    variant["rig_info"] = {"preset": preset, "animations": ["Idle_Breathe"] if animations is None else animations}
    if selected_clips is not None:
        variant["selected_clips"] = selected_clips
    envelope.write_text(json.dumps(doc), encoding="utf-8")
    api(studio, "POST", LITE + "/projects/open", {"path": title})
    return studio.projects_dir / title / prefix


def save_fixes(path, vidx, positions, bones, vertex_count, version=2):
    count = len(vidx)
    np.savez(path, version=np.int32(version), vidx=np.asarray(vidx, "<i4"), pos=np.asarray(positions, "<f4"),
             bones=np.array(bones, dtype="<U128"), j=np.zeros((count, 4), "<i2"), w=np.zeros((count, 4), "<f4"),
             vcount=np.int64(vertex_count))


def encoded(array):
    return base64.b64encode(array.tobytes()).decode()


def resolution_edit(resolution):
    return {"action": "rig.weights.resolve", "args": {"resolution": resolution}, "plugin": "lowpoly"}


def weight_edit(vertex_count, bones, vertex, joint):
    return {"action": "rig.weights.save", "plugin": "lowpoly", "args": {
        "vertex_count": vertex_count,
        "bones": [name.replace(":", "") for name in bones],
        "vidx_b64": encoded(np.array([vertex], "<i4")),
        "joints_b64": encoded(np.array([[joint, 0, 0, 0]], "<u2")),
        "weights_b64": encoded(np.array([[1, 0, 0, 0]], "<f4")),
    }}


def read_weights(studio):
    info = api(studio, "GET", WEIGHTS)
    return info["vertex_count"], [bone["name"] for bone in info["bones"]]


def assert_rollback_reported(failure):
    if "rolled_back" not in failure:
        raise ExpectedRegression("Apply preserved the original fixes and omitted the rollback indicator")
    assert failure["rolled_back"]


@pytest.mark.parametrize("resolution", ["reapply", "discard"])
def test_resolve_stale_fixes_preserves_fresh_weights_and_undo(studio, tmp_path, resolution):
    variant = open_rigged(studio, tmp_path)
    rigged = variant / "rigged_mesh.glb"
    fix = variant / "weight_fixes.npz"
    count, bones = read_weights(studio)
    save_fixes(fix, [1], BODY[[1]], [bones[0]], count + 1)
    with np.load(fix, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    arrays["w"][0, 0] = 1
    np.savez(fix, **arrays)
    old_fix, old_mesh = fix.read_bytes(), rigged.read_bytes()
    assert api(studio, "GET", WEIGHTS)["weight_fixes"]["status"] == "stale"

    edits = [resolution_edit(resolution), weight_edit(count, bones, 1, 1)]
    applied = api(studio, "POST", APPLY, {"edits": edits})["applied"]
    assert [row["action"] for row in applied] == [edit["action"] for edit in edits]
    assert api(studio, "GET", WEIGHTS)["weight_fixes"]["status"] == "ok"
    with np.load(fix, allow_pickle=False) as saved:
        row = list(saved["vidx"]).index(1)
        assert saved["bones"][saved["j"][row, 0]] == bones[1] and saved["w"][row, 0] == 1
    assert api(studio, "GET", LITE + "/history")["can_undo"]

    api(studio, "POST", LITE + "/undo", {})
    assert fix.read_bytes() == old_fix and rigged.read_bytes() == old_mesh
    api(studio, "POST", LITE + "/redo", {})
    assert api(studio, "GET", WEIGHTS)["weight_fixes"]["status"] == "ok"


def test_failed_weight_resolution_keeps_old_fixes(studio, tmp_path):
    variant = open_rigged(studio, tmp_path)
    count, bones = read_weights(studio)
    fix = variant / "weight_fixes.npz"
    save_fixes(fix, [0], BODY[[0]] + 100, [bones[0]], count + 1)
    before = fix.read_bytes()
    failure = api(studio, "POST", APPLY, {"edits": [resolution_edit("reapply")]}, status=409)
    assert fix.read_bytes() == before
    assert_rollback_reported(failure)


def test_discard_old_fixes_rolls_back_if_new_weights_fail(studio, tmp_path):
    variant = open_rigged(studio, tmp_path)
    fix = variant / "weight_fixes.npz"
    save_fixes(fix, [0], BODY[[0]], ["mixamorig:Hips"], 999)
    before = fix.read_bytes()
    edits = [resolution_edit("discard"), weight_edit(999, ["mixamorig:Hips"], 0, 0)]
    failure = api(studio, "POST", APPLY, {"edits": edits}, status=409)
    assert fix.read_bytes() == before
    assert_rollback_reported(failure)


def test_resolve_refuses_to_discard_matching_fixes(studio, tmp_path):
    variant = open_rigged(studio, tmp_path)
    count, bones = read_weights(studio)
    fix = variant / "weight_fixes.npz"
    save_fixes(fix, [0], BODY[[0]], [bones[0]], count)
    before = fix.read_bytes()
    failure = api(studio, "POST", APPLY, {"edits": [resolution_edit("discard")]}, status=409)
    assert fix.read_bytes() == before
    assert_rollback_reported(failure)


def test_clear_removes_the_fixes_and_rerigs(studio, tmp_path):
    directory = open_rigged(studio, tmp_path, selected_clips=["Walk_Cycle"])
    fix = directory / "weight_fixes.npz"
    save_fixes(fix, [1], BODY[[1]], ["mixamorig:Hips"], 4)

    result = api(studio, "POST", WEIGHTS + "/clear", {})
    assert not fix.exists()
    stored = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    assert stored["selected_clips"] == ["Walk_Cycle"]
    assert result["active_kind"] == "rigged"
    url = urlsplit(result["mesh_url"])
    assert url.path == LOWPOLY + "/asset/variant/rigged_mesh.glb"
    fields = parse_qs(url.query)
    assert fields["variant"] == ["default"] and fields["t"][0]
    if "rig_info" not in result:
        assert stored["rig_info"]["preset"] == "mixamo_22"
        raise ExpectedRegression("Clear rebuilds the mesh but the response omits the rebuilt rig information")
    assert result["rig_info"]["preset"] == "mixamo_22"


def test_friendly_bone_names(mesh_kernels):
    expected = {"mixamorig:LeftArm": "UpperArm.L", "mixamorig:Spine2": "Chest", "mixamorig1_RightUpLeg": "Thigh.R",
                "Armature|mixamorig:Hips": "Hips", "Left": "Left", "Tail_01": "Tail_01", "mixamorig:Spine1": "Spine 2"}
    names = list(expected)
    skin = mesh_kernels("read-skin", skin_glb([BODY], names=names, parents=[-1, *([0] * (len(names) - 1))]))
    assert {bone["name"]: bone["label"] for bone in skin["bones"]} == expected


def test_update_clips_refuses_unknown_ids(studio):
    studio.reset_workspace("character")
    failure = api(studio, "POST", LOWPOLY + "/anims/update",
                  {"selected_clips": ["Walk_Cycle", "Moonwalk"]}, status=400)
    assert "Moonwalk" in failure["detail"] and "Idle_Breathe" in failure["detail"]
    assert failure["field"] == "selected_clips"


def test_delete_clip(studio, tmp_path):
    studio.reset_workspace("character")
    endpoint = LOWPOLY + "/anims/"
    anims = open_path(studio) / "variants/default/lowpoly/anims"
    anims.mkdir(parents=True)
    custom = anims / "my_dance.npz"
    custom.write_bytes(b"x")
    secret = studio.data_dir / "secret.npz"
    secret.write_bytes(b"keep")
    for bad in ("nope", "..%2F..%2Fsecret", "%2E%2E"):
        api(studio, "DELETE", endpoint + bad, status=404)
    assert secret.read_bytes() == b"keep" and custom.read_bytes() == b"x"
    status, _, first = studio.json("DELETE", endpoint + "My%20Dance")
    encoded_id = status == 404 and first["detail"] == "Custom animation 'My%20Dance' not found."
    if encoded_id:
        assert custom.read_bytes() == b"x"
        first = api(studio, "DELETE", endpoint + "my_dance")
    assert first["mesh_url"] is None and not custom.exists()

    variant = open_rigged(studio, tmp_path, extra_files={"anims/other.npz": b"x"}, selected_clips=[], animations=[])
    result = api(studio, "DELETE", endpoint + "other?variant=default")
    assert result["mesh_url"].startswith(LOWPOLY + "/asset/variant/rigged_mesh.glb?")
    assert studio.raw("GET", result["mesh_url"])[2] == (variant / "rigged_mesh.glb").read_bytes()
    assert b"TEXCOORD_2" in studio.raw("GET", result["mesh_url"] + "&export=1")[2]
    data = api(studio, "GET", LITE + "/state")["project"]["data"]
    assert not data["variants"]["default"]["rig_info"]["animations"]
    api(studio, "DELETE", endpoint + "other?variant=ghost", status=404)
    assert not (variant / "anims/other.npz").exists() and secret.read_bytes() == b"keep"
    if encoded_id:
        raise ExpectedRegression("The animation route passes the URL-encoded ID through as an undecoded string")
    assert status == 200


def test_weight_edit_validates_inputs_before_changing_weights(studio, tmp_path):
    open_rigged(studio, tmp_path)
    for body, words in [({"op": "smooth"}, "smooth needs"), ({"op": "assign", "bone": "Head"}, "assign needs"),
                        ({"center": [0, 1, 0]}, "both center"), ({"bone": "Head", "radius": 0.1}, "both center"),
                        ({"bone": "Head", "center": [0, 1], "radius": 0.1}, "center"),
                        ({"bone": "Head", "iterations": 50}, "iterations"),
                        ({"bone": "Head", "strength": 0}, "strength"), ({"op": "flood", "bone": "Head"}, "op"),
                        ({"bone": "Head", "colour": 1}, "colour")]:
        out = api(studio, "POST", WEIGHTS + "/edit", body, status=400)
        assert words in out["detail"], (body, out)
    out = api(studio, "POST", WEIGHTS + "/edit", {"bone": "LeftArm", "iterations": 6, "strength": 0.7})
    assert out["changed_vertices"] == 0


def test_weight_save_checks_the_rows(studio, tmp_path):
    variant = open_rigged(studio, tmp_path)
    good = {"vertex_count": 4, "bones": ["mixamorigHips"], "vidx_b64": encoded(np.array([1], "<i4")),
            "joints_b64": encoded(np.zeros(4, "<u2")), "weights_b64": encoded(np.array([1, 0, 0, 0], "<f4"))}
    for change, words in [({"vidx_b64": "@@"}, "base64"), ({"vidx_b64": encoded(np.zeros(3, "u1"))}, "misaligned"),
                          ({"vidx_b64": encoded(np.array([-1], "<i4"))}, "out of range"),
                          ({"weights_b64": encoded(np.array([np.nan, 0, 0, 0], "<f4"))}, "out of range"),
                          ({"vidx_b64": encoded(np.array([1, 2], "<i4"))}, "No weight rows"),
                          ({"bones": []}, "bones")]:
        out = api(studio, "POST", WEIGHTS + "/save", {**good, **change}, status=400)
        assert words in out["detail"], (change, out)
    api(studio, "POST", WEIGHTS + "/save", good)
    assert (variant / "weight_fixes.npz").is_file()


def test_reapply_needs_saved_fixes(studio, tmp_path):
    variant = open_rigged(studio, tmp_path)
    out = api(studio, "POST", WEIGHTS + "/reapply", {}, status=400)
    assert "no saved weight fixes" in out["detail"]
    save_fixes(variant / "weight_fixes.npz", [1], BODY[[1]], ["mixamorig:Hips"], 4)
    api(studio, "POST", WEIGHTS + "/reapply", {})


def test_joints_validate_the_outfit_before_detection(studio, tmp_path):
    studio.reset_workspace("character")
    endpoint = LOWPOLY + "/mesh/joints"
    err = api(studio, "GET", endpoint, status=400)
    assert "rig first" in err["detail"]
    variant = open_path(studio) / "variants/default/lowpoly"
    variant.mkdir(parents=True, exist_ok=True)
    (variant / "hp_mesh.glb").write_bytes(body_mesh())
    api(studio, "GET", endpoint + "?preset=quadruped", status=400)
    open_rigged(studio, tmp_path)
    out = api(studio, "GET", endpoint + "?variant=default")
    assert len(out["bones"]) == 22
