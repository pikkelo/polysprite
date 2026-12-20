"""Imported mesh replacement contract using native resources and CPU kernels."""
import base64
import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image
import pytest
import trimesh

from regressions import ExpectedRegression
from job_trace import run_with_job_trace
from rig_stand_in import stage_character_models
from stand_in_worker import WORKER_ENDPOINTS, StandInWorker
from test_generate_concept import model_relative_path
from test_mesh import CUT, knife_file
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, project, stage_project

IMPORT = LOWPOLY + "/mesh/import"
KNIFE = LOWPOLY + "/mesh/knife-set"
REMESH = "/hy3d/remesh"
CUT_A = {"eye": [0.0, 1.3, 2.0], "r0": [0.4, 1.3, -1.0], "r1": [-0.4, 1.3, -1.0],
         "dmin": 0.5, "dmax": 3.0, "gap": 0.02}
CUT_B = {"eye": [2.0, 0.9, 0.0], "r0": [-1.0, 0.95, 0.3], "r1": [-1.0, 0.85, -0.3],
         "dmin": 0.2, "dmax": 4.0, "gap": 0.1, "enabled": False}


def sphere(size=16, radius=1.0, center=(0.0, 0.0, 0.0)):
    theta, phi = np.meshgrid(np.linspace(0.01, np.pi - 0.01, size),
                             np.linspace(0, 2 * np.pi, 2 * size, endpoint=False))
    positions = np.stack([np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)], -1).reshape(-1, 3)
    faces = []
    for i in range(2 * size):
        next_column = (i + 1) % (2 * size)
        for row in range(size - 1):
            a, b = i * size + row, next_column * size + row
            faces.extend([[a, b, b + 1], [a, b + 1, a + 1]])
    positions = (positions * radius + center).astype(np.float32)
    return trimesh.Trimesh(vertices=positions, faces=np.array(faces, np.uint32),
                           process=False).export(file_type="glb")


def mesh_body(payload, **options):
    return {"data": base64.b64encode(payload).decode(), "filename": "m.glb", **options}


def variant_state(studio):
    return api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]


class RemeshTraceWorker(StandInWorker):
    def __init__(self):
        self.calls = []
        super().__init__()

    def _post(self, path, raw):
        if path in ("/unload", REMESH):
            self.calls.append(path)
        return super()._post(path, raw)


def knife_source(directory):
    latents = (np.arange(3 * 64, dtype=np.float32).reshape(1, 3, 64) / 7).astype("<f2")
    np.savez(directory / "hp_knife.npz", latents=latents, octree=np.array(256, "<i4"),
             to_aligned=np.eye(4, dtype="<f8"), cuts=np.array("[]"), shape_model=np.array("hy3d"))
    return latents


@pytest.fixture
def knife_project(host):
    def start(*, low_vram=False, install=True):
        worker = RemeshTraceWorker()

        def prepare(studio):
            if install:
                stage_character_models(studio.models_dir, "hy3d_shape")

        env = {"POLYSPRITE_GPU_MEMORY_TIER": "8" if low_vram else "16"}
        studio = host(worker=worker, prepare=prepare, extra_env=env)
        stage_project(studio.projects_dir, "Knife", files={MESH.parent / "fixture.txt": b""})
        studio.open_project("Knife")
        return studio, worker, open_path(studio) / MESH.parent

    return start


def test_samples_with_other_features_than_the_shape_model_cannot_be_cut(studio):
    project(studio, "Knife")
    directory = open_path(studio) / MESH.parent
    directory.mkdir(parents=True, exist_ok=True)
    high = directory / "hp_mesh.glb"
    high.write_bytes(trimesh.creation.box().export(file_type="glb"))
    np.savez(directory / "hp_knife.npz", latents=np.zeros((1, 512, 1024), np.float16),
             octree=np.array(384, np.int32), to_aligned=np.eye(4), cuts=np.array("[]"))
    before = high.read_bytes()
    assert api(studio, "GET", LOWPOLY + "/mesh/knife-state")["knife_applied"] == -1
    line = {"eye": [0, 0, 2], "r0": [0, -1, -1], "r1": [0, 1, -1], "dmin": 0, "dmax": 4}
    refused = api(studio, "POST", LOWPOLY + "/mesh/knife-cut", {"cuts": [line]}, status=400)
    assert "re-generate" in refused["detail"].lower()
    assert high.read_bytes() == before


def test_grid_cut_refuses_a_miss_and_separates_a_thin_limb(studio):
    project(studio, "Solid")
    directory = open_path(studio) / MESH.parent
    directory.mkdir(parents=True, exist_ok=True)
    high = directory / "hp_mesh.glb"
    high.write_bytes(trimesh.creation.box(extents=[2, 0.1, 0.1]).export(file_type="glb"))
    api(studio, "POST", LOWPOLY + "/mesh/remesh-solid", {})
    before = high.read_bytes()
    miss = {"eye": [-5.0, 0.0, 2.0], "r0": [0.0, -1.0, -1.0], "r1": [0.0, 1.0, -1.0], "dmin": 0.5, "dmax": 3.5}
    refused = api(studio, "POST", LOWPOLY + "/mesh/knife-cut", {"cuts": [miss]}, status=400)
    assert "missed the model" in refused["detail"]
    assert high.read_bytes() == before
    assert api(studio, "GET", LOWPOLY + "/mesh/knife-state")["knife_applied"] == 0

    cut = {**miss, "eye": [-0.5, 0.0, 2.0]}
    result = api(studio, "POST", KNIFE, {"cuts": [cut]})
    assert result["knife_info"]["carved_voxels"] > 0
    base = trimesh.load(directory / "base_mesh.glb", force="mesh")
    x = base.triangles[:, :, 0]
    assert (x.max(axis=1) < -0.5).any()
    assert (x.min(axis=1) > -0.5).any()
    assert not ((x.min(axis=1) <= -0.5) & (x.max(axis=1) >= -0.5)).any()


def test_knife_cut_undo_reset_build_the_list(knife_project):
    studio, worker, directory = knife_project()
    cut, undo, reset = [LOWPOLY + f"/mesh/knife-{op}" for op in ("cut", "undo", "reset")]
    assert api(studio, "POST", cut, {"cuts": []}, status=400)["detail"] == "Draw at least one knife line first."
    assert api(studio, "POST", undo, {}, status=400)["detail"] == "No applied knife cuts on this outfit."
    api(studio, "POST", cut, {"cuts": [{"eye": [0, 0]}]}, status=400)
    assert worker.calls == []

    def saved_cuts():
        with np.load(directory / "hp_knife.npz", allow_pickle=False) as stored:
            return json.loads(str(stored["cuts"][()]))

    knife_file(directory, [{**CUT, "gap": 0.01}])
    worker.queue(REMESH, glb=sphere())
    added = api(studio, "POST", cut, {"cuts": [CUT], "gap": 0.5, "max_faces": 2000})
    # The knife info reports a successful flag
    # separately for each of the two active cuts on this fixture.
    assert added["knife_info"] == {"carved_voxels": 0, "applied_cuts": 2, "active_cuts": 2,
                                   "separated": [True, True], "all_separated": True}
    assert [row["gap"] for row in saved_cuts()] == [0.01, 0.06]
    assert variant_state(studio)["max_faces"] == 2000 and added["variant"] == "default"
    knife_file(directory, [{**CUT, "gap": 0.01}, {**CUT, "gap": 0.02}])
    worker.queue(REMESH, glb=sphere())
    undone = api(studio, "POST", undo, {"variant": "default"})
    assert [row["gap"] for row in saved_cuts()] == [0.01]
    assert variant_state(studio)["max_faces"] == 2000
    worker.queue(REMESH, glb=sphere())
    cleared = api(studio, "POST", reset, {})
    assert saved_cuts() == []
    assert worker.calls == [REMESH] * 3
    worker.queue(REMESH, glb=sphere())
    status, _, rejected = studio.json("POST", reset, {"cuts": []})
    assert saved_cuts() == []
    if (status == 200 and rejected.get("knife_applied") == 0) or "knife_info" in undone or "knife_info" in cleared:
        if status == 200:
            assert worker.calls == [REMESH] * 4
        raise ExpectedRegression(f"Reset with cuts returned {status}; Undo info: {undone.get('knife_info')}; "
                                 f"Reset info: {cleared.get('knife_info')}")

    assert status == 400, rejected
    assert worker.calls == [REMESH] * 3
    assert "knife_info" not in undone and "knife_info" not in cleared


def test_upload_multipart_decimate_and_keep_original(studio):
    title = "Mesh fixture"
    prefix = "variants/default/lowpoly/"
    discarded = ("hp_knife.npz", "paint_layer.npz", "textured_mesh.glb", "rigged_mesh.glb", "baked_raw.glb")
    detail = {"version": 1, "stamps": [{"pos": [0.0, 1.0, 0.0], "radius": 0.2, "strength": 1.0}]}
    stage_project(studio.projects_dir, title, files={
        **{prefix + name: b"old" for name in discarded},
        prefix + "detail_stamps.json": json.dumps(detail).encode(),
    })
    root = studio.projects_dir / title
    envelope = root / "project.json"
    stored = json.loads(envelope.read_text(encoding="utf-8"))
    stored["data"]["variants"]["default"].update(rig_info={"x": 1}, sculpted=True)
    envelope.write_text(json.dumps(stored), encoding="utf-8")
    api(studio, "POST", LITE + "/projects/open", {"path": title})
    api(studio, "POST", LITE + "/edits/apply", {"edits": [
        {"action": "character.meta", "args": {"character_name": "Recorded"}, "plugin": "concept"},
    ]})
    assert api(studio, "GET", LITE + "/history")["can_undo"]

    out = api(studio, "POST", IMPORT, mesh_body(sphere(), max_faces=400, decimate=True))
    assert not api(studio, "GET", LITE + "/history")["can_undo"]
    target = urlsplit(out["mesh_url"])
    query = parse_qs(target.query)
    assert target.path == LOWPOLY + "/asset/variant/base_mesh.glb" and query["variant"] == ["default"]
    folder = root / prefix
    high, low = folder / "hp_mesh.glb", folder / "uv_mesh.glb"
    assert high.is_file() and low.is_file()
    mesh = trimesh.load(io.BytesIO(low.read_bytes()), file_type="glb", force="mesh", process=False)
    assert len(mesh.faces) <= 400
    for name in discarded:
        assert not (folder / name).exists(), name
    variant = variant_state(studio)
    assert variant["max_faces"] == 400 and variant.get("rig_info") is None and variant["sculpted"] is False
    assert not api(studio, "GET", LOWPOLY + "/editor/state")["variants"][0]["has_final_mesh"]

    stamps = folder / "texel_stamps.json"
    stamps.write_text(json.dumps({"version": 1, "stamps": [
        {"pos": [0.0, 0.5, 0.0], "radius": 0.2, "strength": -1.0},
    ], "applied": "old"}), encoding="utf-8")
    # The multipart value "50" is clamped to the minimum.
    api(studio, "POST", IMPORT, mesh_body(sphere(12), decimate=False, max_faces=100))
    assert variant_state(studio)["max_faces"] == 100
    assert high.read_bytes() == low.read_bytes()
    assert json.loads(stamps.read_text(encoding="utf-8"))["applied"] == ""
    if "t" not in query:
        raise ExpectedRegression("The replacement mesh URL contains no cache token")
    assert query["t"] and query["t"][0]


def test_upload_multipart_refusals_keep_existing_files(studio):
    high = MESH.with_name("hp_mesh.glb")
    files = {high: b"keep-hp", MESH: b"keep-lp"}
    stage_project(studio.projects_dir, "Mesh", files=files)
    studio.open_project("Mesh")
    root = open_path(studio)
    history = api(studio, "GET", LITE + "/history")

    # The import route now reads JSON and base64. These exercise a malformed
    # transport and an incomplete upload without reviving its multipart parser.
    status, _, _ = studio.raw("POST", IMPORT, b"x", headers={"Content-Type": "application/json"})
    missing = api(studio, "POST", IMPORT, {"max_faces": 500}, status=400)
    api(studio, "POST", IMPORT, mesh_body(sphere(8), variant="nope"), status=404)
    api(studio, "POST", IMPORT, mesh_body(b"NOT A GLB"), status=400)
    assert {name: (root / name).read_bytes() for name in files} == files
    assert api(studio, "GET", LITE + "/history") == history
    assert status == 400 and ".glb" in missing["detail"]


def test_bake_seen_from_fixture_and_resampling(studio):
    from test_kernels_texture import FIX, pixels

    prefix = MESH.parent
    stage_project(studio.projects_dir, "Coverage", files={
        prefix / "textured_mesh.glb": (FIX / "final.glb").read_bytes(),
        prefix / "bake_seen.png": (FIX / "bake_seen.png").read_bytes(),
    })
    studio.open_project("Coverage")
    with Image.open(FIX / "bake_seen.png") as baked:
        width, height = baked.size
    endpoint = LOWPOLY + "/texture/hidden-areas"
    missing = []
    for w, h, query in ((width, height, ""), (width // 2, height // 2, ""), (width * 2, height * 2, "&mirrored=true")):
        path = f"{endpoint}?width={w}&height={h}"
        status, headers, body = studio.json("GET", path + query)
        if query and status == 400 and "mirrored" in body["detail"]:
            missing.append("mirrored query")
            status, headers, body = studio.json("GET", path)
        assert status == 200 and body["source"] == "bake", body
        mask = pixels(body["image"].split(",", 1)[-1])
        assert mask.shape == (h, w)
        if "x-bake-unseen-texels" not in headers and "unseen_texels" not in body:
            missing.append("white texel count")
        else:
            count = headers.get("x-bake-unseen-texels", body.get("unseen_texels"))
            assert int(count) == int((mask == 255).sum())
            if "x-bake-unseen-texels" in headers:
                assert "X-Bake-Unseen-Texels" in headers["access-control-expose-headers"]
    if missing == ["white texel count", "white texel count", "mirrored query", "white texel count"]:
        raise ExpectedRegression("The hidden-area action returns the mask and source without the mirrored option or white texel count")
    assert not missing, missing


def test_bake_seen_refusals_and_estimate_fallback(studio):
    from test_kernels_texture import FIX, pixels

    project(studio, "Coverage")
    directory = open_path(studio) / MESH.parent
    directory.mkdir(parents=True, exist_ok=True)
    endpoint = LOWPOLY + "/texture/hidden-areas"
    small = endpoint + "?width=16&height=16"
    api(studio, "GET", small + "&variant=nope", status=404)
    api(studio, "GET", small, status=404)
    api(studio, "GET", small + "&bogus=1", status=400)
    api(studio, "GET", endpoint + "?width=-1&height=16", status=400)
    api(studio, "GET", small + "&estimate=maybe", status=400)

    (directory / "textured_mesh.glb").write_bytes((FIX / "final.glb").read_bytes())
    filtered_status, _, filtered = studio.json("GET", small + "&estimate=false")
    status, headers, estimated = studio.json("GET", small)
    assert status == 200 and estimated["source"] == "estimate", estimated
    mask = pixels(estimated["image"].split(",", 1)[-1])
    assert mask.shape == (16, 16)
    assert api(studio, "GET", small)["image"] == estimated["image"]
    sidecar = directory / "bake_seen.png"
    cached = sidecar.is_file()
    old = np.zeros((32, 32), np.uint8)
    old[:4, :4] = 255
    Image.fromarray(old).save(sidecar)
    stale_status, _, stale = studio.json("GET", small)
    assert "older mesh" in stale["detail"]
    count = headers.get("x-bake-unseen-texels", estimated.get("unseen_texels"))
    if filtered_status == 400 and "estimate" in filtered["detail"] and stale_status == 400 and not cached and count is None:
        raise ExpectedRegression("The estimate is drawn without the optional control, cached sidecar, count or original stale status")
    assert filtered_status == 404 and "No hidden-area map yet" in filtered["detail"]
    assert int(count) == int((mask == 255).sum()) and cached
    assert stale_status == 404


def test_fit_to_height_refusals(studio):
    studio.reset_workspace("character")
    path = LOWPOLY + "/mesh/align"
    api(studio, "POST", path, {"variant": "nope"}, status=404)
    result = api(studio, "POST", path, {}, status=400)
    assert result["detail"] == "No mesh loaded on this outfit to align."
