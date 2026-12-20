"""Parts and rig probes through the CPU kernel bridge and public actions."""
import base64
import io
import json
import struct

import numpy as np
from PIL import Image
import pytest

from rig_fixture import glb_chunks, worker_reply
from test_kernels_mesh import BOX_FACES, KERNEL, box, glb
from test_learned_rig import RIG, accept, humanoid, learned  # noqa: F401 - pytest fixture
from test_projects_manage import LOWPOLY, MESH, api, open_path
from test_outline_export import parse
from test_props import PARTS, PROPS, chest, data, open_prop
from test_rig_http import BVH


@pytest.fixture
def rig_binding(mesh_kernels, tmp_path):
    def prepare(source):
        base = base64.b64decode(mesh_kernels("rig-prepare", source)["mesh"], validate=True)
        input_path, output_path = tmp_path / "prepared.glb", tmp_path / "fixture-skin.glb"
        input_path.write_bytes(base)
        assert worker_reply({"mesh_path": input_path, "out_path": output_path, "beams": 1, "humanoid": True})["ok"]
        return base, output_path.read_bytes()

    return prepare


def test_joints_and_rig_without_a_node_leak(mesh_kernels, rig_binding):
    base, skin = rig_binding(humanoid())
    det = mesh_kernels("read-rig", skin)
    assert len(det["bones"]) == len(det["joint_positions"]) == 22
    assert det["joint_positions"][5][1] > det["joint_positions"][0][1]
    encoded = base64.b64encode(skin).decode()
    first = mesh_kernels("rig-assemble", base, skin=encoded, selected_clips=[])
    assert first["info"]["bone_count"] == 22 and first["info"]["animations"] == []
    rigged = base64.b64decode(first["mesh"], validate=True)
    second_base, second_skin = rig_binding(rigged)
    second = mesh_kernels("rig-assemble", second_base, skin=base64.b64encode(second_skin).decode())
    assert len(glb_chunks(rigged)[0]["nodes"]) == len(glb_chunks(base64.b64decode(second["mesh"], validate=True))[0]["nodes"])
    assert len(second["info"]["animations"]) == 7
    assert mesh_kernels("rig-assemble", base, skin=encoded, selected_clips=[])["mesh"] == first["mesh"]


def test_joint_edits_as_a_list_and_by_bone(mesh_kernel_host, mesh_kernels, rig_binding):
    base, skin = rig_binding(humanoid())
    encoded = base64.b64encode(skin).decode()
    joints = mesh_kernels("read-rig", skin)["joint_positions"]
    joints[5][1] += 0.05
    changed = mesh_kernels("rig-assemble", base, skin=encoded, joint_overrides=joints,
                           include_test_anims=False, selected_clips=[])
    assert changed["info"]["has_custom_joints"]
    assert changed["info"]["joint_positions"][5][1] == pytest.approx(joints[5][1], abs=1e-4)
    named = {"Head": [0.0, 1.70, 0.0]}
    edited = mesh_kernels("rig-assemble", base, skin=encoded, joint_overrides=named,
                          include_test_anims=False, selected_clips=[])
    assert edited["info"]["has_custom_joints"] and edited["info"]["joint_positions"][5][1] == pytest.approx(1.70, abs=1e-4)
    scaffold = mesh_kernels("rig-scaffold", base, skin=encoded, joint_overrides=named)
    assert scaffold["changed"] and np.asarray(scaffold["joint_positions"]).shape == (22, 3)
    assert scaffold["joint_positions"][5][1] == pytest.approx(1.70, abs=1e-6)
    refusal = api(mesh_kernel_host, "POST", KERNEL + "/rig-scaffold", {
        "mesh": base64.b64encode(base).decode(), "skin": encoded, "joint_overrides": [[0, 0, 0]] * 3,
    }, status=400)
    assert "22, 3" in refusal["detail"]
    assert edited["wiggle"]["vertex_count"] == 48


def test_refusals(mesh_kernel_host, rig_binding):
    base, skin = rig_binding(humanoid())
    data = {"mesh": base64.b64encode(base).decode(), "skin": base64.b64encode(skin).decode()}
    error = api(mesh_kernel_host, "POST", KERNEL + "/rig-assemble", {**data, "nope": 1}, status=400)
    assert "nope" in error["detail"]
    malformed = {"mesh": base64.b64encode(b"not a glb").decode()}
    assert api(mesh_kernel_host, "POST", KERNEL + "/rig-prepare", malformed, status=400)["code"] == "bad_request"
    assert api(mesh_kernel_host, "POST", KERNEL + "/rig-assemble", {**data, "preset": "quadruped"}, status=400)["code"] == "bad_request"


def test_clip_import(mesh_kernel_host, mesh_kernels, rig_binding):
    result = mesh_kernels("rig-retarget", BVH, filename="Hop Test.bvh")
    clip, = result["clips"]
    assert clip["frames"] == 2 and base64.b64decode(clip["npz"], validate=True).startswith(b"PK")
    meta, = result["meta"]
    assert meta["id"] == clip["id"] and meta["frames"] == 2
    base, skin = rig_binding(humanoid())
    rigged = mesh_kernels("rig-assemble", base, skin=base64.b64encode(skin).decode(), selected_clips=[],
                          imported=[{"id": "hop_test", "data": clip["npz"]}])
    assert len(rigged["info"]["animations"]) == 1
    refusal = api(mesh_kernel_host, "POST", KERNEL + "/rig-retarget", {
        "mesh": base64.b64encode(b"nonsense").decode(), "filename": "x.bvh",
    }, status=400)
    assert refusal["code"] == "bad_request"


def test_weight_edits_fixes_and_reapply(mesh_kernels, mesh_kernel_host, rig_binding):
    base, skin = rig_binding(humanoid())
    unedited = mesh_kernels("rig-assemble", base, skin=base64.b64encode(skin).decode(),
                            include_test_anims=False, selected_clips=[])
    model = base64.b64decode(unedited["mesh"], validate=True)
    edit = mesh_kernels("weight-probe", model, info=unedited["info"])
    assert edit["changed"] == 16 and edit["report"]["status"] == "ok" and edit["report"]["count"] == 16
    fixed = base64.b64decode(edit["fixed"], validate=True)
    moved = base64.b64decode(edit["moved"], validate=True)
    with np.load(io.BytesIO(fixed)) as original, np.load(io.BytesIO(moved)) as translated:
        assert {"vidx", "j", "w", "bones", "vcount"} <= set(original.files)
        edited_indices = set(original["vidx"].tolist())
        assert len(edited_indices) == edit["report"]["count"] and original["vcount"].item() == 48
        np.testing.assert_allclose(translated["pos"], original["pos"] + [0, 0.5, 0], atol=1e-6)
    head = np.flatnonzero(np.asarray(edit["positions"]).reshape(-1, 3)[:, 1] >= 1.5)
    binding = edit["binding"]
    assert len(binding["joints"]) == 48 and len(head) == 8
    assert (np.asarray(binding["joints"])[head, 0] == 0).all()
    np.testing.assert_allclose(np.asarray(binding["weights"])[head, 0], 1.0)
    assert edit["none"]["changed"] == 0 and edit["none"]["blob"] is None and edit["none"].get("fixes") is None
    assert edit["reapplied"]["before"] == 16 and edit["reapplied"]["report"]["status"] == "ok"
    assert edit["again"]["info"]["weight_fixes"]["applied"] == 16 and edit["again"]["mesh"] != unedited["mesh"]
    assert edit["unedited"] == unedited["mesh"]

    rows = {"mesh": edit["mesh"], "fixes": edit["fixed"], "vertex_count": 48,
            "bones": [bone.replace(":", "") for bone in binding["bones"]]}
    for field, vector in {
        "vidx": np.array([0, 3], dtype="<i4"),
        "joints": np.array([[0, 1, 0, 0], [2, 0, 0, 0]], dtype="<u2"),
        "weights": np.array([[0.5, 0.5, 0, 0], [1, 0, 0, 0]], dtype="<f4"),
    }.items():
        rows[field] = base64.b64encode(vector.tobytes()).decode()
    route = KERNEL + "/weight-commit"
    committed = api(mesh_kernel_host, "POST", route, rows)
    assert committed["report"]["count"] == 16 + 2 - len({0, 3} & edited_indices)
    api(mesh_kernel_host, "POST", route, {**rows, "vertex_count": 3}, status=409)
    failure = api(mesh_kernel_host, "POST", route, {
        **rows, "fixes": base64.b64encode(b"not an npz").decode(),
    }, status=409)
    assert "weight_fixes.npz" in failure["detail"]


def test_parts_detect_bake_and_txt(mesh_kernels):
    result = mesh_kernels("parts-probe", chest(), name="Chest", guess_roles=True)
    doc = result["doc"]
    assert result["vertex_count"] == 16 and len(doc["parts"]) == 2
    assert sum(part["stats"]["components"] for part in doc["parts"]) == 2
    assert any(part["role"] == "lid" for part in doc["parts"])
    assert base64.b64decode(result["skinned"]["mesh"], validate=True).startswith(b"glTF")
    assert result["skinned"]["info"]["bone_count"] >= 3
    assert base64.b64decode(result["nodes"]["mesh"], validate=True).startswith(b"glTF")
    assert result["nodes"]["info"]["node_count"] >= 3
    assert all(fragment in result["text"] for fragment in ("PARTS - Chest", "Godot 4", "Unity"))
    assert base64.b64decode(result["saved"], validate=True).startswith(b"{\n  ")
    assert result["loaded"] == doc and result["invalid_docs"] == [None, None]


def test_parts_come_out_in_detection_order(mesh_kernels):
    spans = [((-1.0, 0.0, -0.5), (1.0, 0.5, 0.5))]
    spans += [((-0.875 + 0.25 * index, 0.50390625, -0.125), (-0.75 + 0.25 * index, 0.75, 0.125))
              for index in range(6)]
    points = np.concatenate([box(*span) for span in spans])
    faces = np.concatenate([BOX_FACES + 8 * index for index in range(len(spans))])
    rack = glb(points, faces)
    runs = [mesh_kernels("parts-probe", rack, name="Rack", guess_roles=False) for _ in range(4)]
    first = runs[0]
    assert all((run["saved"], run["skinned"]) == (first["saved"], first["skinned"]) for run in runs)
    parts = first["loaded"]["parts"]
    assert [part["id"] for part in parts] == [f"p{index}" for index in range(7)]
    centers = [part["stats"]["center"][0] for part in parts[1:]]
    assert centers == sorted(centers)
    assert [part["name"] for part in parts[1:]] == [f"Part_{index}" for index in range(1, 7)]


def test_parts_edits(mesh_kernels, mesh_kernel_host):
    model = chest()
    pivot = [0.1, 0.4, 0.2]
    result = mesh_kernels("parts-edits", model, pivot=pivot)
    doc, root, lid = (result[field] for field in ("doc", "root", "lid"))
    assert {part["role"] for part in doc["parts"]} == {"root", "none"}
    assert result["update"]["touched"] == [lid]
    edited = next(part for part in result["recomputed"]["doc"]["parts"] if part["id"] == lid)
    assert edited["pivot"] == pivot and edited["role"] == "lid"
    refusal = api(mesh_kernel_host, "POST", KERNEL + "/parts-edits", {
        "mesh": base64.b64encode(model).decode(), "pivot": pivot, "update_id": "zz9",
    }, status=400)
    assert refusal["code"] == "bad_request" and "zz9" in refusal["detail"]
    assert result["flipped"]["doc"]["root"] == lid
    assert result["merged"]["kept"] == root and len(result["merged"]["doc"]["parts"]) == 1
    split = result["split"]
    assert len(split["doc"]["parts"]) == len(split["ids"]) == 2
    vertices = result["vertices"]
    assert vertices["vertex_count"] == len(vertices["parts"]) == 16
    assert all(type(index) is int for index in vertices["parts"]) and set(vertices["parts"]) == {0, 1}
    assert sorted(part["stats"]["components"] for part in split["doc"]["parts"]) == [1, 1]
    assert result["reconciled"] == {"changed": False, "doc": doc}
    assert result["transformed"]["doc"]["parts"][0]["pivot"][1] == pytest.approx(doc["parts"][0]["pivot"][1] + 1, abs=1e-6)
    assert "anchors" not in result["payload"]["parts"][0] and result["payload"]["model"]["height"] == pytest.approx(0.65)
    assert set(result["choices"]) == {"roles", "axis_presets", "role_defaults", "clip_library", "export_modes"}


def test_icons_and_part_pixels(mesh_kernels):
    cube = glb(box((-0.5, 0.0, -0.5), (0.5, 1.0, 0.5)))
    result = mesh_kernels("icon-probe", cube, sizes=[16, 32, 64])
    assert [row["size"] for row in result["icons"]] == [16, 32, 64]

    def rgba(row):
        assert row["shape"] == [row["size"], row["size"], 4]
        pixels = np.frombuffer(base64.b64decode(row["rgba"], validate=True), np.uint8).reshape(row["shape"])
        with Image.open(io.BytesIO(base64.b64decode(row["png"], validate=True))) as encoded:
            np.testing.assert_array_equal(np.asarray(encoded.convert("RGBA")), pixels)
        return pixels

    small, medium, big = [rgba(row) for row in result["icons"]]
    assert small.shape == (16, 16, 4) and medium.shape == (32, 32, 4)
    assert np.any(big[..., 3] == 255) and np.any(big[..., 3] == 0)
    assert len(result["pixels"]) == 1 and result["pixels"][0] > 50.0
    palette = [[200, 40, 40], [20, 20, 20]]
    for shading in ("toon", "soft"):
        icon, = mesh_kernels("icon-probe", cube, sizes=[32], palette=palette, shading=shading)["icons"]
        pixels = rgba(icon)
        opaque = pixels[pixels[..., 3] == 255][:, :3]
        used = {tuple(color) for color in np.unique(opaque, axis=0)}
        assert used <= {(200, 40, 40), (20, 20, 20)} and (20, 20, 20) in used


def test_auto_rig_writes_rigged_glb_and_the_session(learned, mesh_kernels, rig_binding):
    studio, _, source = learned
    preview = api(studio, "POST", RIG, {"selected_clips": ["Walk_Cycle"]})
    assert preview["rig_info"]["animations"] == ["Walk_Cycle"] and preview["variant"] == "default"
    assert preview["mesh_url"].startswith(LOWPOLY + "/asset/variant/rig_preview.glb?variant=default")
    applied = source.with_name("rigged_mesh.glb")
    assert not applied.exists()
    accept(studio, preview)

    base, skin = rig_binding(humanoid())
    expected = mesh_kernels("rig-assemble", base, skin=base64.b64encode(skin).decode(), selected_clips=["Walk_Cycle"])
    expected_mesh = base64.b64decode(expected["mesh"], validate=True)
    assert mesh_kernels("read-rig", applied.read_bytes()) == mesh_kernels("read-rig", expected_mesh)
    variant = data(studio)["variants"]["default"]
    assert variant["selected_clips"] == ["Walk_Cycle"] and variant["joint_overrides"] is None and variant["rerig_pending"] is None
    assert variant["mesh_stats"] == {"vertices": 48, "faces": 72}

    edited = api(studio, "POST", LOWPOLY + "/mesh/weights/edit", {
        "op": "assign", "bone": "Hips", "center": [0, 1.65, 0], "radius": 0.3,
    })
    assert edited["changed_vertices"] > 0 and source.with_name("weight_fixes.npz").is_file()
    assert data(studio)["variants"]["default"]["rig_info"]["weight_fixes"]["status"] == "ok"
    assert "preset" in api(studio, "POST", RIG, {"preset": "quadruped"}, status=400)["detail"]
    api(studio, "POST", RIG, {"joint_positions": [[0, 0, 0]] * 3}, status=400)


def relayout_weights(rigged, *, count=None):
    """The rig's WEIGHTS_0 re-stored as a strided, normalised unsigned 16-bit accessor."""
    document, binary = parse(rigged)
    primitive = document["meshes"][0]["primitives"][0]
    accessor = document["accessors"][primitive["attributes"]["WEIGHTS_0"]]
    view = document["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    weights = np.frombuffer(binary, "<f4", accessor["count"] * 4, start).reshape(-1, 4)
    packed = np.round(weights * 65535).astype("<u2")
    rows = b"".join(row.tobytes() + b"\0" * 4 for row in packed)
    binary += b"\0" * (-len(binary) % 4)
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(rows), "byteStride": 12})
    binary += rows
    document["buffers"][0]["byteLength"] = len(binary)
    accessor.update(bufferView=len(document["bufferViews"]) - 1, byteOffset=0, componentType=5123, normalized=True,
                    count=accessor["count"] if count is None else count)
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    return (b"glTF" + struct.pack("<II", 2, 12 + 8 + len(body) + 8 + len(binary)) + struct.pack("<I", len(body))
            + b"JSON" + body + struct.pack("<I", len(binary)) + b"BIN\0" + binary)


def test_strided_and_normalised_accessors(mesh_kernel_host, mesh_kernels, rig_binding):
    base, skin = rig_binding(humanoid())
    rigged = base64.b64decode(mesh_kernels("rig-assemble", base, skin=base64.b64encode(skin).decode())["mesh"],
                              validate=True)
    original = np.asarray(mesh_kernels("read-rig", rigged)["weights"], np.float32)
    read = np.asarray(mesh_kernels("read-rig", relayout_weights(rigged))["weights"], np.float32)
    assert read.dtype == np.float32 and read.shape == original.shape
    assert np.allclose(read, original, atol=1 / 65535)
    code, _, error = mesh_kernel_host.json("POST", KERNEL + "/read-rig", {
        "mesh": base64.b64encode(relayout_weights(rigged, count=len(original) + 1)).decode()})
    assert code >= 400 and "out of bounds" in error["detail"], error
