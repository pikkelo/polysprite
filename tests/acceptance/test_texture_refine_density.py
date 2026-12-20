"""Texture-density mesh preservation and geometry contracts."""
import base64
import io
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from time import monotonic, sleep

import numpy as np
from PIL import Image
import pytest
import trimesh

from job_trace import run_with_job_trace
from regressions import ExpectedRegression
from stand_in_worker import StandInWorker
from test_concept_generate import _place_models
from test_generate_concept import model_relative_path
from test_kernels_image import png
from test_kernels_mesh import KERNEL, glb
from test_mesh_project import sphere
from test_outline_export import parse
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, stage_project

DENSITY = LOWPOLY + "/texture/apply-density"
REFINE = LOWPOLY + "/texture/refine"
UV_URL = LOWPOLY + "/asset/variant/uv_mesh.glb?variant=default"
FINAL_URL = LOWPOLY + "/asset/variant/textured_mesh.glb?variant=default"


@pytest.fixture
def refine_project(start_mesh_kernel_host):
    def start(*, views=3, depth=True, mesh=True, hold_apply=False):
        worker = StandInWorker()

        def prepare(studio):
            _place_models(studio)
            for name in ("guide.safetensors", "loras/style.safetensors"):
                path = studio.models_dir / "anima" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"CPU stand-in")
            if hold_apply:
                plugin = Path(__file__).parent / "fixtures/f2-history"
                shutil.copytree(plugin, studio.data_dir / "plugins-dev" / plugin.name)

        studio = start_mesh_kernel_host(worker=worker, prepare=prepare)
        if hold_apply:
            assert api(studio, "POST", LITE + "/plugins/enable", {"name": "f2-history"})["state"] == "on"
        files = {MESH.with_name("fixture.txt"): b""}
        if mesh:
            source = api(studio, "POST", KERNEL + "/density-mesh", {"mesh": base64.b64encode(sphere(12)).decode()})
            files = {MESH: base64.b64decode(source["mesh"], validate=True)}
        entries = []
        y, x = np.mgrid[:64, :64]
        guide = np.zeros((64, 64), np.uint8)
        guide[16:48, 20:44] = 200
        for index in range(views):
            name = f"views/painted/view_{index}.png"
            view = np.stack([x * 3 % 256, y * 3 % 256, np.full_like(x, 40 * index)], -1).astype(np.uint8)
            files[MESH.parent / name] = png(view)
            row = {"file": name}
            if depth:
                row["depth"] = f"views/layouts/depth/view_{index}.png"
                files[MESH.parent / row["depth"]] = png(guide)
            entries.append(row)
        if entries:
            files[MESH.with_name("mv_views.json")] = json.dumps(entries).encode()
        stage_project(studio.projects_dir, "Refine", files=files, data={"refine_cfg": {"steps": 8}})
        studio.open_project("Refine")
        return studio, worker, open_path(studio) / MESH.parent

    return start


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="Refine runs without history during another Apply")
def test_refine_runs_unrecorded_while_an_apply_is_open(refine_project):
    studio, worker, directory = refine_project(views=1, hold_apply=True)
    signals = studio.data_dir / "plugin-data/f2-history"
    signals.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(api, studio, "POST", LITE + "/edits/apply", {
            "edits": [{"action": "f2_history.hold_apply", "args": {}, "plugin": "f2-history"}],
        })
        try:
            deadline = monotonic() + 5
            while not (signals / "apply-entered.txt").exists() and monotonic() < deadline:
                if pending.done():
                    pytest.fail(f"Apply stopped before it entered its held action: {pending.result()}")
                sleep(0.02)
            assert (signals / "apply-entered.txt").is_file()
            job = api(studio, "POST", LITE + "/jobs", {"action": "texture.refine", "args": {"bake": False}})
            path = LITE + f"/jobs/{job['id']}"
            while_held = api(studio, "GET", path + "?wait=1")
            if while_held["status"] in {"queued", "running"}:
                assert not worker.requests("/anima/generate")
        finally:
            (signals / "apply-release.txt").write_text("release", encoding="utf-8")
        assert pending.result(timeout=10)["applied"][0]["action"] == "f2_history.hold_apply"
    finished = api(studio, "GET", path + "?wait=10")
    assert finished["status"] == "succeeded" and finished["result"]["interrupted"] is False
    assert finished["result"]["baked"] is False and len(worker.requests("/anima/generate")) == 1
    assert (directory / "views/refined/view_0.png").is_file() and not (directory / "baked_raw.glb").exists()
    undo_count = api(studio, "GET", LITE + "/history")["undo_count"]
    if while_held["status"] in {"queued", "running"} and undo_count == 1:
        raise ExpectedRegression("Refine waits for Apply and then creates its own Undo entry")
    assert undo_count == 0


@pytest.fixture
def density_project(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    gray = png(np.full((64, 64, 3), 120, np.uint8))
    built = mesh_kernels("density-mesh", sphere(12), atlas=base64.b64encode(gray).decode())
    base = base64.b64decode(built["mesh"], validate=True)
    texture = base64.b64decode(built["textured"], validate=True)
    stamps = {"version": 1, "stamps": [[0, 1, 0, 0.3, 1, 1]]}

    def start(*, raw=False, final=None):
        files = {MESH: base, MESH.with_name("texel_stamps.json"): json.dumps(stamps).encode()}
        if raw:
            files[MESH.with_name("baked_raw.glb")] = texture
        if final is not None:
            files[MESH.with_name("textured_mesh.glb")] = final if isinstance(final, bytes) else texture
        stage_project(studio.projects_dir, "Density", files=files,
                      data={"variants": {"default": {"id": "default", "tex_cfg": {"tex_size": 64}}}})
        studio.open_project("Density")
        return studio, open_path(studio) / MESH.parent, texture

    return start


def test_surf_matches_counts_triangles_by_centroid(mesh_kernels):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    source = glb(positions, np.array([[0, 1, 2], [1, 3, 2]], np.uint32))
    faces = np.array([[1, 2, 0], [2, 3, 0]], np.uint32)

    def matches(target, fraction):
        return mesh_kernels("surface-matches", source, target=base64.b64encode(target).decode(), fraction=fraction)["matches"]

    assert matches(glb(positions[[2, 0, 1, 3]], faces), 0.98)
    assert not matches(glb(positions + np.float32(0.01), faces), 0.5)
    assert not matches(glb(positions, np.empty((0, 3), np.uint32)), 0.5)


def test_plain_glb_reads_back(mesh_kernels):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    visual = trimesh.visual.texture.TextureVisuals(uv=np.array([[0, 0], [1, 0], [0, 1]], np.float32))
    mesh = trimesh.Trimesh(vertices=positions, faces=np.array([[0, 1, 2]], np.uint32), visual=visual, process=False)
    result = mesh_kernels("density-mesh", mesh.export(file_type="glb"), plain=True)
    plain = base64.b64decode(result["mesh"], validate=True)
    assert plain[:4] == b"glTF" and len(plain) % 4 == 0
    doc, _ = parse(plain)
    assert list(doc["meshes"][0]["primitives"][0]["attributes"]) == ["POSITION", "TEXCOORD_0"]
    assert doc["accessors"][0]["max"] == [1.0, 1.0, 0.0]


def stage_views(directory, count=6):
    y, x = np.mgrid[0:64, 0:64]
    entries = []
    for index in range(count):
        name = f"views/painted/view_{index}.png"
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(png(np.stack([x * 3 % 256, y * 3 % 256, np.full_like(x, 40 * index)], -1)
                                           .astype(np.uint8)))
        entries.append({"file": name})
    (directory / "mv_views.json").write_text(json.dumps(entries), encoding="utf-8")


KNIFE_CUT = {"eye": [-3.0, 0.5, 0.0], "r0": [1.0, 0.0, -0.25], "r1": [1.0, 0.0, 0.25], "dmin": 2.0, "dmax": 4.0,
             "gap": 0.012, "enabled": True}


def test_fill_knife_caps_shades_unseen_cut_cap_and_preserves_seen_texels(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    # Face 0,1: horizontal knife-cut cap at y=0.5 (normal +Y), UV in the top-left quadrant.
    # Face 2,3: vertical exterior wall at z=0.5 (normal +Z), UV in the bottom-right quadrant.
    positions = np.array([
        [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
        [-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ], dtype=np.float32)
    uvs = np.array([
        [0.05, 0.05], [0.45, 0.05], [0.45, 0.45], [0.05, 0.45],
        [0.55, 0.55], [0.95, 0.55], [0.95, 0.95], [0.55, 0.95],
    ], dtype=np.float32)
    atlas = np.zeros((64, 64, 3), dtype=np.uint8)
    atlas[0:32, 0:32] = [120, 125, 130]
    atlas[32:64, 32:64] = [180, 100, 50]
    visual = trimesh.visual.texture.TextureVisuals(uv=uvs, image=Image.fromarray(atlas))
    mesh = trimesh.Trimesh(vertices=positions, faces=[[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]], visual=visual,
                           process=False).export(file_type="glb")
    oak = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), (180, 100, 50), np.uint8)).save(oak, format="PNG")
    knife = io.BytesIO()
    np.savez(knife, latents=np.zeros((1, 2, 64), np.float16), octree=np.array(256, np.int32), to_aligned=np.eye(4),
             cuts=np.array(json.dumps([KNIFE_CUT])))
    files = {MESH: mesh, MESH.with_name("baked_raw.glb"): mesh, MESH.with_name("hp_knife.npz"): knife.getvalue(),
             MESH.parent / "views/painted/view_0.png": oak.getvalue(),
             MESH.with_name("mv_views.json"): json.dumps([{"file": "views/painted/view_0.png"}]).encode()}
    stage_project(studio.projects_dir, "Knife caps", files=files,
                  data={"variants": {"default": {"id": "default", "tex_cfg": {"tex_size": 64}}}})
    studio.open_project("Knife caps")
    folder = open_path(studio) / MESH.parent
    api(studio, "POST", LOWPOLY + "/texture/bake", {"bake_cfg": {"symfill": False}})
    encoded = mesh_kernels("read-glb", (folder / "baked_raw.glb").read_bytes())["atlas"]
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as baked:
        out_atlas = np.asarray(baked.convert("RGBA"))
    # The bake writes its own atlas size, and the GLB export flips v: the texels below are the 64 px layout's
    # (top-left cap, bottom-right wall) mirrored vertically and scaled to the atlas.
    scale = out_atlas.shape[0] // 64
    # Exterior seen wall texels stay the painted colour (the bake itself rounds by up to two levels).
    wall = out_atlas[16 * scale, 48 * scale]
    assert np.all(np.abs(wall[:3].astype(int) - (180, 100, 50)) <= 3), wall
    # The unseen cap is cleanly darkened warm oak (about 0.34x of 180,100,50), not grey and not smeared.
    center_rgb = out_atlas[48 * scale, 16 * scale, :3]
    assert int(center_rgb[0]) < 100, center_rgb.tolist()
    assert int(center_rgb[0]) > int(center_rgb[2]) + 20
    # The rim of the unseen cap is warmer and brighter than the centre.
    rim_rgb = out_atlas[60 * scale, 16 * scale, :3]
    assert int(rim_rgb[0]) > int(center_rgb[0])
