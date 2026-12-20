"""Save Edits validation and persisted mesh data through Character HTTP."""
import base64
import io
import json

import numpy as np
from PIL import Image
import pytest
import trimesh

from regressions import ExpectedRegression
from test_learned_rig import RIG, WORKER_RIG, accept, learned
from test_outline_export import parse, read_accessor
from test_props import PARTS, data, open_prop
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, request, stage_project

SAVE_EDITS = LOWPOLY + "/mesh/save-edits"
POSITIONS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f4")


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def open_mesh(studio, *, textured=False, existing_rig=False):
    image = Image.new("RGB", (16, 16), (100, 100, 100)) if textured else None
    visual = trimesh.visual.texture.TextureVisuals(uv=POSITIONS[:, :2].copy(), image=image)
    glb = trimesh.Trimesh(vertices=POSITIONS.copy(), faces=[[0, 1, 2], [0, 2, 3]], visual=visual,
                          process=False).export(file_type="glb")
    files = {MESH: glb}
    if image is not None:
        png = io.BytesIO()
        image.save(png, format="PNG")
        files.update({MESH.with_name(name): glb for name in ("baked_raw.glb", "textured_mesh.glb")})
        files[MESH.with_name("paint_base.png")] = png.getvalue()
    data = None
    if existing_rig:
        files[MESH.with_name("rigged_mesh.glb")] = glb
        data = {"variants": {"default": {"id": "default", "name": "Default Outfit",
                                        "rig_info": {"preset": "mixamo_22", "animations": []}}}}
    stage_project(studio.projects_dir, "Save Edits", files=files, data=data)
    studio.open_project("Save Edits")
    return open_path(studio) / MESH.parent, glb


def test_save_edits_carries_geometry_and_wiggle_with_kernels(studio):
    saved, _ = open_mesh(studio, textured=True)
    positions = POSITIONS.copy()
    positions[:, 2] = 0.15
    wiggle = np.full_like(positions, 0.4)
    result = api(studio, "POST", SAVE_EDITS, {"positions_b64": b64(positions), "wiggle_b64": b64(wiggle)})
    for name in ("uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
        doc, binary = parse((saved / name).read_bytes())
        attributes = doc["meshes"][0]["primitives"][0]["attributes"]
        np.testing.assert_allclose(read_accessor(doc, binary, attributes["POSITION"]), positions)
        np.testing.assert_allclose(read_accessor(doc, binary, attributes["_WIGGLE"]), wiggle)
    assert (saved / "sculpt_layer.npz").is_file()
    assert result["active_kind"] == "textured" and result["file"] == "textured_mesh.glb"

    open_prop(studio)
    api(studio, "POST", PARTS + "/detect", {})
    source = open_path(studio) / MESH
    doc, binary = parse(source.read_bytes())
    attributes = doc["meshes"][0]["primitives"][0]["attributes"]
    positions = read_accessor(doc, binary, attributes["POSITION"])
    wiggle = np.zeros_like(positions)
    wiggle[positions[:, 1] > positions[:, 1].mean(), 0] = 1
    rigged = source.with_name("rigged_mesh.glb")
    for edits in ({"wiggle_b64": b64(wiggle)}, {"positions_b64": b64(positions)}):
        result = api(studio, "POST", SAVE_EDITS, edits)
        assert result["re_rigged"]
        doc, binary = parse(rigged.read_bytes())
        attributes = doc["meshes"][0]["primitives"][0]["attributes"]
        np.testing.assert_array_equal(read_accessor(doc, binary, attributes["_WIGGLE"]), wiggle)
        info = data(studio)["variants"]["default"]["rig_info"]
        assert info["has_wiggle"] and info["wiggle_active_verts"] == np.count_nonzero(wiggle[:, 0])

    before = rigged.read_bytes()
    api(studio, "POST", SAVE_EDITS, {"wiggle_b64": b64(np.zeros_like(wiggle))})
    cleared = data(studio)["variants"]["default"]["rig_info"]
    assert not cleared["has_wiggle"] and cleared["wiggle_active_verts"] == 0
    api(studio, "POST", LITE + "/undo", {})
    assert rigged.read_bytes() == before and data(studio)["variants"]["default"]["rig_info"] == info


def test_save_edits_records_paint_and_binary_cutout(mesh_kernel_host, mesh_kernels):
    saved, _ = open_mesh(mesh_kernel_host, textured=True)
    pixels = np.full((16, 16, 4), 255, np.uint8)
    pixels[..., :3] = 100
    pixels[4:8, 4:8] = [220, 15, 25, 255]
    pixels[10:12, 10:12] = [0, 0, 0, 30]
    upload = io.BytesIO()
    Image.fromarray(pixels).save(upload, format="PNG")
    api(mesh_kernel_host, "POST", SAVE_EDITS, {"texture_png_b64": base64.b64encode(upload.getvalue()).decode()})
    with np.load(saved / "paint_layer.npz", allow_pickle=False) as layer:
        assert len(layer["pos"]) > 0
        assert np.any(layer["alpha"] == 0)
    mesh = mesh_kernels("read-glb", (saved / "textured_mesh.glb").read_bytes())
    atlas = np.asarray(Image.open(io.BytesIO(base64.b64decode(mesh["atlas"], validate=True))).convert("RGBA"))
    assert set(np.unique(atlas[..., 3])) == {0, 255}
    assert np.all(atlas[10:12, 10:12, :3] == 100)


def test_moving_mesh_refreshes_views_so_rebake_never_stamps_old_positions(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    positions = np.array([
        [-1.5, -0.5, 0], [-0.5, -0.5, 0], [-0.5, 0.5, 0], [-1.5, 0.5, 0],
        [0.5, -0.5, 0], [1.5, -0.5, 0], [1.5, 0.5, 0], [0.5, 0.5, 0],
    ], dtype="<f4")
    uv = np.array([[0.05, 0.05], [0.45, 0.05], [0.45, 0.95], [0.05, 0.95],
                   [0.55, 0.05], [0.95, 0.05], [0.95, 0.95], [0.55, 0.95]], dtype=np.float32)
    blue, red = (20, 40, 230), (230, 30, 30)
    atlas = np.full((64, 64, 3), 255, np.uint8)
    atlas[:, :32], atlas[:, 32:] = blue, red
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=Image.fromarray(atlas))
    raw = trimesh.Trimesh(vertices=positions, faces=[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
                          visual=visual, process=False).export(file_type="glb")
    stale = np.full((256, 256, 3), 255, np.uint8)
    stale[:, :128], stale[:, 128:] = blue, red
    buffer = io.BytesIO()
    Image.fromarray(stale).save(buffer, format="PNG")
    view = buffer.getvalue()
    entries = [{"file": f"views/painted/view_{i}.png", "normal": f"views/layouts/normals/view_{i}.png"} for i in range(6)]
    prefix = MESH.parent
    files = {prefix / name: raw for name in ("uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb")}
    for entry in entries:
        files[prefix / entry["file"]] = files[prefix / entry["normal"]] = view
    files[prefix / "mv_views.json"] = json.dumps(entries).encode()
    stage_project(studio.projects_dir, "Swapped", files=files,
                  data={"variants": {"default": {"id": "default", "tex_cfg": {"tex_size": 64}}}})
    studio.open_project("Swapped")
    directory = open_path(studio) / prefix

    moved = positions.copy()
    moved[:4, 0] += 2.0
    moved[4:, 0] -= 2.0
    api(studio, "POST", SAVE_EDITS, {"positions_b64": b64(moved)})
    path = directory / "views/painted/view_0.png"
    assert (directory / "views/layouts/depth/view_0.png").is_file()
    with Image.open(path) as rendered:
        assert not np.array_equal(np.asarray(rendered.convert("RGB")), stale)

    files = (path, directory / "baked_raw.glb", directory / "textured_mesh.glb")
    before = [file.read_bytes() for file in files]
    status, _, result = request(studio, "POST", LOWPOLY + "/texture/bake", {"bake_cfg": {"symfill": False}})
    if status == 408 and result["code"] == "too_long" and "more than 20 s" in result["detail"]:
        assert [file.read_bytes() for file in files] == before and not result["state_changed"]
        raise ExpectedRegression("Re-Bake exceeds the short-action budget after Save Edits refreshes the six views")
    assert status == 200 and not result.get("interrupted"), result
    encoded = mesh_kernels("read-glb", (directory / "textured_mesh.glb").read_bytes())["atlas"]
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as baked:
        pixels = np.asarray(baked.convert("RGB"))
    left = pixels[16:48, 8:24].mean(axis=(0, 1))
    right = pixels[16:48, 40:56].mean(axis=(0, 1))
    assert left[2] > 180 and left[0] < 80, left
    assert right[0] > 180 and right[2] < 80, right


def test_sculpt_base_route_returns_pre_sculpt_positions_and_clears_on_reset(studio):
    saved, _ = open_mesh(studio, textured=True)
    path = LOWPOLY + "/mesh/sculpt-base?variant=default"
    status, _, body = studio.raw("GET", path)
    assert status == 204 and body == b""

    moved = POSITIONS.copy()
    moved[:, 0] += 0.25
    api(studio, "POST", SAVE_EDITS, {"positions_b64": b64(moved)})
    status, _, body = studio.raw("GET", path)
    assert status == 200
    np.testing.assert_allclose(np.frombuffer(body, dtype="<f4").reshape(-1, 3), POSITIONS, atol=1e-5)

    api(studio, "POST", SAVE_EDITS, {"positions_b64": b64(POSITIONS)})
    status, _, body = studio.raw("GET", path)
    if status == 200:
        np.testing.assert_allclose(np.frombuffer(body, dtype="<f4").reshape(-1, 3), POSITIONS, atol=1e-5)
        document, binary = parse((saved / "textured_mesh.glb").read_bytes())
        accessor = document["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        np.testing.assert_allclose(read_accessor(document, binary, accessor), POSITIONS, atol=1e-5)
        with np.load(saved / "sculpt_layer.npz", allow_pickle=False) as layer:
            np.testing.assert_allclose(layer["cur_disp"], moved - POSITIONS, atol=1e-5)
        raise ExpectedRegression("Reset restores the mesh but leaves the previous sculpt displacement active")
    assert status == 204 and body == b""


def test_save_edits_rebuilds_an_existing_rig_and_keeps_its_settings(learned):
    studio, worker, source = learned
    candidate = api(studio, "POST", RIG, {"include_test_anims": False, "selected_clips": ["Walk_Cycle"]})
    accept(studio, candidate)
    worker_calls = worker.requests(WORKER_RIG)
    rigged = source.with_name("rigged_mesh.glb")
    before = rigged.read_bytes()
    for binding in ("rig_base.glb", "rig_skin.glb"):
        source.with_name(binding).unlink()
    mesh = trimesh.load(source, force="mesh", process=False)
    edits = np.asarray(mesh.vertices, dtype="<f4").copy()
    edits[:, 2] += 0.03

    result = api(studio, "POST", SAVE_EDITS, {"positions_b64": b64(edits)})
    assert result["re_rigged"] and result["active_kind"] == "rigged" and rigged.read_bytes() != before
    assert worker.requests(WORKER_RIG) == worker_calls
    outfit = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    assert outfit["selected_clips"] == ["Walk_Cycle"]
    assert outfit["rerig_pending"] is None


def test_save_edits_keeps_rebuild_settings_when_rerig_fails(studio):
    saved, _ = open_mesh(studio, existing_rig=True)
    assert (saved / "rigged_mesh.glb").is_file() and not (saved / "rig_skin.glb").exists()
    expected = POSITIONS + np.float32(0.03)

    result = api(studio, "POST", SAVE_EDITS, {"positions_b64": b64(expected)})
    assert not result["re_rigged"] and not (saved / "rigged_mesh.glb").exists()
    mesh = trimesh.load(saved / "uv_mesh.glb", force="mesh", process=False)
    np.testing.assert_allclose(mesh.vertices, expected)
    outfit = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    if outfit["rerig_pending"] is True:
        assert outfit["rig_info"] == {"preset": "mixamo_22", "animations": []}
        assert outfit["rerig_error"] == "Generate a rig first."
        raise ExpectedRegression("The failed rebuild records a pending flag without its original rig settings")
    assert outfit["rerig_pending"] == {"preset": "mixamo_22", "animations": False}


def rotation_xyz(degrees):
    x, y, z = np.deg2rad(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


@pytest.mark.parametrize("edit", ["move", "rotate", "rotate_xyz", "sculpt"])
@pytest.mark.parametrize("paint_together", [False, True])
def test_paint_follows_part_edit_then_rebake_and_rebuild(mesh_kernel_host, mesh_kernels, edit, paint_together):
    """Paint and erase a piece, move/deform it without repainting, then rebake and rebuild."""
    studio = mesh_kernel_host
    quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    positions = np.concatenate([quad, quad + [-2, 0, 0]]).astype("<f4")
    uv = np.concatenate([quad[:, :2] * [.5, 1], quad[:, :2] * [.5, 1] + [.5, 0]]).astype(np.float32)
    base = np.full((64, 64, 3), 100, np.uint8)
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=Image.fromarray(base))
    raw = trimesh.Trimesh(vertices=positions, faces=[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], visual=visual,
                          process=False).export(file_type="glb")
    png = io.BytesIO()
    Image.fromarray(base).save(png, format="PNG")
    files = {MESH: raw, MESH.with_name("hp_mesh.glb"): raw, MESH.with_name("baked_raw.glb"): raw,
             MESH.with_name("textured_mesh.glb"): raw, MESH.with_name("paint_base.png"): png.getvalue()}
    entries = []
    for index in range(6):
        entries.append({"file": f"views/painted/view_{index}.png"})
        files[MESH.parent / entries[-1]["file"]] = png.getvalue()
    files[MESH.with_name("mv_views.json")] = json.dumps(entries).encode()
    stage_project(studio.projects_dir, "Paint follows", files=files,
                  data={"variants": {"default": {"id": "default", "tex_cfg": {"tex_size": 64}}}})
    studio.open_project("Paint follows")
    directory = open_path(studio) / MESH.parent

    def upload(image):
        out = io.BytesIO()
        Image.fromarray(image).save(out, format="PNG")
        return base64.b64encode(out.getvalue()).decode()

    image = np.dstack([base, np.full((64, 64), 255, np.uint8)])
    red, green = [220, 15, 25], [10, 210, 35]
    image[12:20, 8:12, :3] = red
    image[30:34, 8:12, 3] = 0
    image[12:20, 42:46, :3] = green
    api(studio, "POST", SAVE_EDITS, {"texture_png_b64": upload(image)})
    old_layer = (directory / "paint_layer.npz").read_bytes()
    changed = positions.copy()
    changed[:4, 0] += 4
    rotation = None
    if edit == "rotate":
        changed[:4, 0] = 4
        changed[:4, 2] = -positions[:4, 0]
    elif edit == "rotate_xyz":
        rotation = rotation_xyz([30, 40, 25])
        changed[:4] = positions[:4] @ rotation.T + [5, 0, 0]
    elif edit == "sculpt":
        changed[2, 2] += .6
        changed[1, 0] += .4
    body = {"positions_b64": b64(changed)}
    if paint_together:
        image[42:46, 8:12, :3] = [15, 25, 230]
        body["texture_png_b64"] = upload(image)
    api(studio, "POST", SAVE_EDITS, body)
    moved_layer = (directory / "paint_layer.npz").read_bytes()
    with np.load(io.BytesIO(moved_layer), allow_pickle=False) as layer:
        red_rows = np.all(layer["rgb"] == red, axis=1) & layer["paint"]
        green_rows = np.all(layer["rgb"] == green, axis=1) & layer["paint"]
        assert red_rows.any() and np.all(layer["pos"][red_rows, 0] >= 4 - 1e-6)
        assert green_rows.any() and np.all(layer["pos"][green_rows, 0] <= -1)
        if edit == "rotate":
            assert np.allclose(layer["nrm"][red_rows], [1, 0, 0], atol=1e-6)
        elif edit == "rotate_xyz":
            assert np.allclose(layer["nrm"][red_rows], rotation @ [0, 0, 1], atol=1e-6)
    # Undo restores the pre-move mesh and paint together; Redo restores their attachment.
    api(studio, "POST", LITE + "/undo", {})
    assert (directory / "paint_layer.npz").read_bytes() == old_layer
    api(studio, "POST", LITE + "/redo", {})
    assert (directory / "paint_layer.npz").read_bytes() == moved_layer
    for operation, payload in [("/texture/bake", {"bake_cfg": {"symfill": False}}),
                               ("/mesh/redecimate", {"max_faces": 100})]:
        result = api(studio, "POST", LOWPOLY + operation, payload)
        assert not result.get("partial") and not result.get("interrupted"), result
        final = mesh_kernels("read-glb", (directory / "textured_mesh.glb").read_bytes())["atlas"]
        with Image.open(io.BytesIO(base64.b64decode(final, validate=True))) as atlas:
            rendered = np.asarray(atlas.convert("RGBA"))
        assert np.count_nonzero(np.all(rendered[..., :3] == red, axis=-1)) >= 4
        assert np.count_nonzero(np.all(rendered[..., :3] == green, axis=-1)) >= 4
        assert np.any(rendered[..., 3] == 0), "cutout paint must follow the moved part too"
        if paint_together:
            assert np.any(np.all(rendered[..., :3] == [15, 25, 230], axis=-1))
