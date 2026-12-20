"""Mesh-kernel known answers through the native CPU host."""
import base64
import io
import json

import numpy as np
import pytest
import trimesh

from test_backend_contracts import glb_mesh_stats
from test_mesh_project import sphere
from test_mesh_save_edits import SAVE_EDITS, b64
from test_outline_export import parse, read_accessor
from test_projects_manage import MESH, api, open_path, stage_project

KERNEL = "/api/plugins/probe-mesh-kernels"
BOX_FACES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]], np.uint32)
CUT = {"eye": [0.5, 1.0, 1.5], "r0": [-0.2, 0.0, -1.0], "r1": [0.2, 0.0, -1.0], "dmin": 1.0,
       "dmax": 3.0, "gap": 0.02, "enabled": True}


def box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                     [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], np.float32)


def glb(positions, faces=BOX_FACES):
    return trimesh.Trimesh(vertices=positions, faces=faces, process=False).export(file_type="glb")


def npz(**arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def test_prop_matrix_known_answers(mesh_kernel_host, mesh_kernels):
    mesh = glb(box([-1, 0.5, -2], [1, 2.5, 2]))
    result = mesh_kernels("align-prop", mesh, size_dim="length", target_size=4.0, long_axis="z")
    assert np.asarray(result["matrix"]).shape == (4, 4)
    assert result["info"]["prop"] is True and result["info"]["dims_m"]["length"] == pytest.approx(4.0, abs=1e-4)

    cart = glb(box([-0.41, 0.0, -0.60], [0.41, 0.60, 0.60]))
    for axis, yaw, width, length in (("x", -90.0, 2.0, 0.82 / 0.60), ("z", 0.0, 0.82 / 0.60, 2.0)):
        info = mesh_kernels("align-prop", cart, size_dim="height", target_size=1.0, long_axis=axis)["info"]
        assert info["auto_yaw_deg"] == pytest.approx(yaw, abs=1e-4)
        assert info["dims_m"]["width"] == pytest.approx(width, abs=1e-3)
        assert info["dims_m"]["length"] == pytest.approx(length, abs=1e-3)

    request = {"mesh": base64.b64encode(cart).decode(), "size_dim": "height"}
    out = api(mesh_kernel_host, "POST", KERNEL + "/align-prop", {**request, "size_dim": "depth"}, status=400)
    assert "size_dim" in out["detail"]
    out = api(mesh_kernel_host, "POST", KERNEL + "/align-prop", {**request, "size": "2"}, status=400)
    assert "size" in out["detail"]


def test_character_and_outfit_matrices_stand_the_mesh_up(mesh_kernels):
    source = sphere(24, radius=0.5, center=(3.0, 2.0, -1.0))
    doc, data = parse(source)
    [prim] = doc["meshes"][0]["primitives"]
    positions = read_accessor(doc, data, prim["attributes"]["POSITION"])
    triangles = read_accessor(doc, data, prim["indices"]).reshape(-1, 3)
    result = mesh_kernels("align", source, target_height=1.8)
    aligned = (np.c_[positions, np.ones(len(positions))] @ np.asarray(result["matrix"]).T)[:, :3]
    assert aligned[:, 1].min() == pytest.approx(0.0, abs=1e-3)
    assert abs(aligned[:, 0].mean()) < 0.05 and abs(aligned[:, 2].mean()) < 0.05
    assert "scale_factor" in result["info"]
    mesh = glb(aligned.astype(np.float32), triangles)
    aligned_to_itself = mesh_kernels("align", mesh, base=base64.b64encode(mesh).decode())
    assert np.asarray(aligned_to_itself["matrix"]) == pytest.approx(np.eye(4), abs=1e-3)


def test_knife_count_compose_and_cuts_to_raw(mesh_kernel_host, mesh_kernels):
    assert mesh_kernels("knife", b"")["knife_applied"] == -1
    source = npz(latents=np.zeros((1, 2, 64), np.float16), octree=np.array(256, np.int32),
                 to_aligned=np.eye(4), cuts=np.array(json.dumps([CUT])))
    assert mesh_kernels("knife", source)["knife_applied"] == 1
    matrix = np.array([[2, 0, 0, 0.5], [0, 2, 0, 1], [0, 0, 2, -0.5], [0, 0, 0, 1]], np.float64)
    result = mesh_kernels("knife", source, matrix=matrix.ravel().tolist(), cuts=[CUT])
    assert np.asarray(result["matrix"]).reshape(4, 4).tolist() == matrix.tolist()
    [moved] = result["cuts"]
    assert moved["eye"] == pytest.approx([1.5, 3.0, 2.5]) and moved["gap"] == pytest.approx(0.04)
    [raw] = result["cuts_raw"]
    assert raw["eye"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9) and raw["gap"] == pytest.approx(0.01)
    assert raw["dmin"] == pytest.approx(0.5) and "enabled" not in raw
    assert np.linalg.norm(raw["r0"]) == pytest.approx(1.0, rel=1e-9)
    request = {"mesh": base64.b64encode(source).decode(), "matrix": matrix.ravel().tolist(), "cuts": [CUT]}
    api(mesh_kernel_host, "POST", KERNEL + "/knife", {**request, "matrix": [0] * 16}, status=400)
    out = api(mesh_kernel_host, "POST", KERNEL + "/knife", {**request, "cuts": [{"eye": [0, 0, 0]}]}, status=400)
    assert "Invalid knife cut" in out["detail"]


def test_removed_carry_drops_the_deleted_piece(mesh_kernels):
    original = trimesh.load_scene(io.BytesIO(sphere(12)), file_type="glb", process=False)
    [body] = original.geometry.values()
    points = box([2.9, -0.1, -0.1], [3.1, 0.1, 0.1])
    deleted = trimesh.Trimesh(vertices=points, faces=BOX_FACES, process=False)
    together = trimesh.util.concatenate([body, deleted]).export(file_type="glb")
    original_result = mesh_kernels("carry-removed", together, layer="")
    assert original_result["dropped"] == 0 and base64.b64decode(original_result["mesh"]) == together
    layer = base64.b64encode(npz(points=points)).decode()
    result = mesh_kernels("carry-removed", together, layer=layer)
    assert result["dropped"] == 12
    doc, data = parse(base64.b64decode(result["mesh"], validate=True))
    [primitive] = doc["meshes"][0]["primitives"]
    vertices = read_accessor(doc, data, primitive["attributes"]["POSITION"])
    indices = read_accessor(doc, data, primitive["indices"]).ravel()
    assert len(indices) // 3 == len(body.faces) and vertices[indices, 0].max() < 2


def test_surface_wiggle_round_trip_and_transfer(mesh_kernels):
    positions = box([0, 0, 0], [1, 1, 1])
    source = glb(positions)
    doc, binary = parse(source)
    [primitive] = doc["meshes"][0]["primitives"]
    attrs = primitive["attributes"]
    np.testing.assert_array_equal(read_accessor(doc, binary, attrs["POSITION"]), positions)
    np.testing.assert_array_equal(read_accessor(doc, binary, primitive["indices"]).reshape(-1, 3), BOX_FACES)
    assert "_WIGGLE" not in attrs

    wiggle = np.linspace(0, 1, 24, dtype=np.float32).reshape(8, 3)
    saved = mesh_kernels("seed-wiggle", source, wiggle=base64.b64encode(wiggle.tobytes()).decode())["mesh"]
    doc, binary = parse(base64.b64decode(saved, validate=True))
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    np.testing.assert_array_equal(read_accessor(doc, binary, attrs["_WIGGLE"]), wiggle)

    nearest = [7, 0, 3]
    target = glb(positions[nearest] + np.float32(0.01), np.array([[0, 1, 2]], np.uint32))
    moved = mesh_kernels("carry-wiggle", target, source=saved)["mesh"]
    doc, binary = parse(base64.b64decode(moved, validate=True))
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    np.testing.assert_array_equal(read_accessor(doc, binary, attrs["_WIGGLE"]), wiggle[nearest])


def test_cut_is_separated(mesh_kernels):
    cut = {"eye": [0.0, 0.05, 1.0], "r0": [0.0, -0.2, -1.0], "r1": [0.0, 0.2, -1.0],
           "dmin": 0.5, "dmax": 1.5, "gap": 0.01}

    def strip(x0, x1):
        xs = np.arange(x0, x1 + 1e-9, 0.01)
        positions = np.array([[x, y, 0.0] for x in xs for y in (0.0, 0.1)], np.float32)
        faces = [[2 * i, 2 * i + 2, 2 * i + 1] for i in range(len(xs) - 1)]
        faces.extend([2 * i + 1, 2 * i + 2, 2 * i + 3] for i in range(len(xs) - 1))
        return positions, np.array(faces, np.uint32)

    latents = npz(latents=np.zeros((1, 2, 64), np.float16), octree=np.array(256, np.int32),
                  to_aligned=np.eye(4), cuts=np.array(json.dumps([cut])))
    source = base64.b64encode(latents).decode()
    continuous = glb(*strip(-0.5, 0.5))
    assert mesh_kernels("knife-finish", continuous, source=source)["separated"] == [False]
    left, left_faces = strip(-0.5, -0.03)
    right, right_faces = strip(0.03, 0.5)
    split = glb(np.concatenate([left, right]), np.concatenate([left_faces, right_faces + len(left)]))
    assert mesh_kernels("knife-finish", split, source=source)["separated"] == [True]


def test_sculpt_carry_moves_the_new_mesh(mesh_kernels):
    mesh = sphere(12)
    doc, data = parse(mesh)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    positions = read_accessor(doc, data, attrs["POSITION"])
    original = mesh_kernels("carry-sculpt", mesh, layer="")
    assert original["applied"] is False and original["positions"] == positions.ravel().tolist()
    displacement = (positions * 0.1).astype(np.float32)
    normals = (positions / np.linalg.norm(positions, axis=1, keepdims=True)).astype(np.float32)
    layer = npz(version=np.array(1, np.int32), pos=positions, disp=displacement,
                nrm=normals, cur_base=positions, cur_disp=displacement)
    result = mesh_kernels("carry-sculpt", mesh, layer=base64.b64encode(layer).decode())
    assert result["applied"] is True
    assert np.asarray(result["positions"]).reshape(-1, 3) == pytest.approx(positions * 1.1, abs=1e-4)


def test_transform_glb_bytes_moves_and_keeps_wiggle(mesh_kernel_host, mesh_kernels):
    positions = box([0, 0, 0], [1, 2, 1])
    wiggle = np.full((8, 3), 0.25, np.float32)
    stage_project(mesh_kernel_host.projects_dir, "Transform", files={MESH: glb(positions)})
    mesh_kernel_host.open_project("Transform")
    api(mesh_kernel_host, "POST", SAVE_EDITS, {"wiggle_b64": b64(wiggle)})
    mesh = (open_path(mesh_kernel_host) / MESH).read_bytes()
    matrix = np.array([[0, 0, 1, 1], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], np.float64)

    # The native kernel wire format is a flat row-major array.
    result = mesh_kernels("transform", mesh, matrix=matrix.ravel().tolist())
    doc, data = parse(base64.b64decode(result["mesh"], validate=True))
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    expected = (np.c_[positions, np.ones(8)] @ matrix.T)[:, :3]
    assert read_accessor(doc, data, attrs["POSITION"]) == pytest.approx(expected, abs=1e-6)
    assert read_accessor(doc, data, attrs["_WIGGLE"]).tolist() == wiggle.tolist()

    flags = {"mesh": base64.b64encode(mesh).decode(), "matrix": np.eye(3).ravel().tolist()}
    out = api(mesh_kernel_host, "POST", KERNEL + "/transform", flags, status=400)
    assert "Matrix must have 16 elements" in out["detail"]
    api(mesh_kernel_host, "POST", KERNEL + "/transform", {
        "mesh": base64.b64encode(b"not a glb").decode(), "matrix": matrix.ravel().tolist(),
    }, status=400)


def test_clean_highpoly_drops_specks(mesh_kernels):
    original = trimesh.load_scene(io.BytesIO(sphere(16)), file_type="glb", process=False)
    [body] = original.geometry.values()
    speck = trimesh.Trimesh(vertices=box([5, 5, 5], [5.01, 5.01, 5.01]), faces=BOX_FACES, process=False)
    combined = trimesh.util.concatenate([body, speck]).export(file_type="glb")
    _, triangles = glb_mesh_stats(combined)
    result = mesh_kernels("clean", combined)
    assert np.asarray(result["positions"]).reshape(-1, 3)[:, 0].max() < 2
    assert result["triangles"] > 0.9 * (triangles - 12)


def test_suggest_cuts_known_answers(mesh_kernel_host, mesh_kernels):
    chest = mesh_kernels("suggest-cuts", glb(box([-0.4, 0.0, -0.25], [0.4, 0.6, 0.25])), category="furniture")
    assert chest["cuts"][0]["kind"] == "lid_seam" and len(chest["cuts"][0]["pieces"]) >= 2
    assert chest["pieces_now"] == 1
    positions = np.vstack([box([-1.2, 0.0, -2.0], [1.2, 0.9, 2.0]), box([-0.55, 0.85, -0.55], [0.55, 1.6, 0.55])])
    faces = np.vstack([BOX_FACES, BOX_FACES + 8])
    tank = mesh_kernels("suggest-cuts", glb(positions, faces), category="vehicle")
    assert any(cut["kind"] == "turret_ring" for cut in tank["cuts"]) and tank["pieces_now"] == 2
    payload = {"mesh": base64.b64encode(b"nope").decode()}
    api(mesh_kernel_host, "POST", KERNEL + "/suggest-cuts", payload, status=400)
    out = api(mesh_kernel_host, "POST", KERNEL + "/suggest-cuts", {**payload, "kind": "vehicle"}, status=400)
    assert "kind" in out["detail"]


def test_a_bug_is_an_exception_not_a_crash(mesh_kernel_host, mesh_kernels):
    broken = base64.b64encode(b"glTF\x02\x00\x00\x00").decode()
    api(mesh_kernel_host, "POST", KERNEL + "/positions", {"mesh": broken}, status=400)
    assert len(mesh_kernels("positions", glb(box([0, 0, 0], [1, 1, 1])))["positions"]) == 24
