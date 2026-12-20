"""3D preparation and request validation through the native product."""
import base64
import io
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
from PIL import Image
import pytest
import trimesh

from regressions import ExpectedRegression
from job_trace import run_with_job_trace
from rig_stand_in import ROOT, stage_character_models
from stand_in_worker import StandInWorker
from test_generate_concept import model_relative_path
from test_kernels_image import kernels, png
from test_outline_export import parse, read_accessor
from test_projects_manage import LOWPOLY, LITE, api, open_path, stage_project

GENERATE = LOWPOLY + "/mesh/generate"
TPOSE = "variants/default/lowpoly/tpose.png"


def figure(size, *, alpha=True):
    pixels = np.zeros((size, size, 4), np.uint8) if alpha else np.full((size, size, 4), 255, np.uint8)
    q = size // 4
    pixels[q:3 * q, q + 10:3 * q - 10] = (200, 30, 30, 255)
    if alpha:
        pixels[q - 2:q, q + 10:3 * q - 10] = (150, 150, 150, 120)
    return pixels


def test_prepare_for_3d_crops_pads_and_scales_up(kernels):
    prepared = kernels("/prepare-3d", figure(200), min_side=1024, border_ratio=0.15)
    assert prepared.shape == (146 * 8, 146 * 8, 3) and prepared.dtype == np.uint8
    assert tuple(prepared[0, 0]) == (255, 255, 255)
    assert tuple(prepared[prepared.shape[0] // 2, prepared.shape[1] // 2]) == (200, 30, 30)
    small = prepared[::8, ::8]
    assert np.array_equal(np.repeat(np.repeat(small, 8, 0), 8, 1), prepared)


def test_prepare_for_3d_keeps_an_opaque_picture_and_a_large_one(kernels):
    source = figure(1100, alpha=False)
    prepared = kernels("/prepare-3d", source, min_side=1024, border_ratio=0.15)
    assert prepared.shape == (1100, 1100, 3) and np.array_equal(prepared, source[..., :3])
    small = kernels("/prepare-3d", figure(300, alpha=False), min_side=1024, border_ratio=0.15)
    assert small.shape == (1200, 1200, 3)


@pytest.fixture
def meshing(host):
    worker = StandInWorker()
    studio = host(worker=worker, prepare=lambda server: stage_character_models(server.models_dir, "hy3d_shape"))
    image = io.BytesIO()
    Image.fromarray(figure(200)).save(image, format="PNG")
    stage_project(studio.projects_dir, "Shape", files={TPOSE: image.getvalue()})
    studio.open_project("Shape")
    return studio, worker, (open_path(studio) / TPOSE).parent


def test_mesh_sends_a_white_background_around_an_opaque_subject(meshing):
    studio, worker, folder = meshing
    source = figure(200, alpha=False)
    source[source[..., 0] == 255] = (30, 120, 200, 255)
    (folder / "tpose.png").write_bytes(png(source))
    worker.queue("/hy3d/generate", glb=sphere_glb(16))
    api(studio, "POST", GENERATE, {})
    [inputs] = worker.inputs("/hy3d/generate")
    with Image.open(io.BytesIO(inputs["image_path"])) as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((image.width // 2, image.height // 2)) == (200, 30, 30)


def sphere_glb(n):
    theta, phi = np.meshgrid(np.linspace(0.01, np.pi - 0.01, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False))
    vertices = np.stack([np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)], -1).reshape(-1, 3)
    triangles = []
    for longitude in range(2 * n):
        neighbor = (longitude + 1) % (2 * n)
        for latitude in range(n - 1):
            start = longitude * n + latitude
            across = neighbor * n + latitude
            triangles.extend(((start, across, across + 1), (start, across + 1, start + 1)))
    return trimesh.Trimesh(vertices=vertices.astype(np.float32), faces=triangles, process=False).export(file_type="glb")


def test_the_cleaned_shape_is_saved_without_uvs_as_rust_does(mesh_kernels):
    result = mesh_kernels("clean", sphere_glb(10))
    clean = base64.b64decode(result["mesh"], validate=True)
    doc, _ = parse(clean)
    [primitive] = doc["meshes"][0]["primitives"]
    assert primitive["attributes"] == {"NORMAL": 1, "POSITION": 0} and primitive["indices"] == 2
    assert len(doc["accessors"]) == len(doc["bufferViews"]) == 3
    serialized = mesh_kernels("density-mesh", clean, plain=True)["mesh"]
    assert base64.b64decode(serialized, validate=True) == clean


class ShapeTraceWorker(StandInWorker):
    def __init__(self):
        self.calls = []
        super().__init__()

    def _post(self, path, raw):
        if path in ("/unload", "/hy3d/generate"):
            self.calls.append(path)
        return super()._post(path, raw)


def test_bad_latents_keep_the_mesh_without_the_knife(meshing):
    studio, worker, folder = meshing
    worker.queue("/hy3d/generate", glb=sphere_glb(16), latents=b"\x00" * 10)
    api(studio, "POST", GENERATE, {})
    assert (folder / "uv_mesh.glb").is_file()
    assert not (folder / "hp_knife.npz").exists() and not (folder / "hp_latents.bin").exists()
    log = (studio.logs_dir / "engine.log").read_text(encoding="utf-8")
    if "knife source not kept" not in log:
        raise ExpectedRegression("The generated mesh is saved, but Engine Log omits the knife source diagnostic")


def test_a_worker_failure_is_a_500_and_leaves_no_files(meshing):
    studio, worker, folder = meshing
    error_message = "worker POST /hy3d/generate: out of memory"
    worker.queue("/hy3d/generate", error=error_message)
    before = api(studio, "GET", LITE + "/state")
    reference = (folder / "tpose.png").read_bytes()
    code, _, error = studio.json("POST", GENERATE, {})
    assert "out of memory" in error["detail"]
    assert {file.name: file.read_bytes() for file in folder.iterdir() if file.is_file()} == {"tpose.png": reference}
    assert len(worker.requests("/hy3d/generate")) == 1
    after = api(studio, "GET", LITE + "/state")
    mismatches = []
    if after["version"] == before["version"] and after["project"]["data"] == before["project"]["data"]:
        mismatches.append("the default source was never saved")
    else:
        assert after["version"] == before["version"] + 1
        assert {**before["project"]["data"], "mesh_source": "auto"} == after["project"]["data"]
    if code == 507 and error["code"] == "out_of_memory":
        mismatches.append("the worker's HTTP 500 was exposed as 507")
    else:
        assert code == 500, error
    if mismatches:
        raise ExpectedRegression(", ".join(mismatches))
