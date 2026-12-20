"""Paint-and-bake model inputs and persistence against a CPU worker stand-in."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import shutil
from threading import Event
from time import monotonic, sleep

import numpy as np
from PIL import Image, PngImagePlugin
import pytest
import trimesh

from regressions import ExpectedRegression
from rig_stand_in import stage_character_models
from stand_in_worker import PAINT_ENDPOINTS, StandInWorker
from test_concept_generate import MODELS
from test_generate_concept import model_relative_path
from test_kernels_image import png
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, stage_project

PAINT = LOWPOLY + "/texture/paint-and-bake"
REBAKE = LOWPOLY + "/texture/bake"
MVPAINT = "/anima/mvpaint"


class ExactPaintWorker(StandInWorker):
    def __init__(self):
        self.painted_bytes = []
        super().__init__()

    def reset(self):
        super().reset()
        self.painted_bytes.clear()

    def _answer_inner(self, endpoint, body):
        status, result = super()._answer_inner(endpoint, body)
        if endpoint in PAINT_ENDPOINTS and status == 200 and not result.get("interrupted"):
            size = int(body.get("out_res") or body["res"])
            for index, value in enumerate(body["out_paths"]):
                rgb = worker_pixels(size, index)
                metadata = PngImagePlugin.PngInfo()
                metadata.add_text("worker_stamp", f"exact-png-{index}")
                stream = io.BytesIO()
                Image.fromarray(rgb).save(stream, format="PNG", pnginfo=metadata)
                payload = stream.getvalue()
                Path(value).write_bytes(payload)
                self.painted_bytes.append(payload)
        return status, result


class UnloadGateWorker(StandInWorker):
    def __init__(self):
        self.unloading = Event()
        self.release_unload = Event()
        super().__init__()

    def _post(self, path, raw):
        if path == "/unload":
            self.unloading.set()
            if not self.release_unload.wait(30):
                return 500, {"ok": False, "error": "Test did not release the turn"}
        return super()._post(path, raw)


def worker_pixels(size, index):
    y, x = np.mgrid[0:size, 0:size]
    return np.stack([(x * 5 + 20 * index) % 256, (y * 5 + 35 * index) % 256,
                     np.full_like(x, 60 + 25 * index)], -1).astype(np.uint8)


def figure(color=(70, 50, 120)):
    pixels = np.zeros((128, 128, 4), np.uint8)
    pixels[32:96, 32:96] = (*color, 255)
    return png(pixels)


def cube_glb():
    x0, y0, z0 = -0.25, 0.0, -0.2
    x1, y1, z1 = 0.25, 1.6, 0.2
    quads = [
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)],
        [(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)],
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
        [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
    ]
    uv, faces = [], []
    for index in range(6):
        u0, v0 = (index % 2) * 0.5, (index // 2) / 3.0
        uv.extend((u0 + 0.04 + u * 0.42, v0 + 0.04 + (1 - v) * (1 / 3 - 0.08))
                  for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)))
        k = 4 * index
        faces.extend(((k, k + 1, k + 2), (k, k + 2, k + 3)))
    vertices = np.asarray(quads, np.float32).reshape(-1, 3)
    visual = trimesh.visual.texture.TextureVisuals(uv=np.asarray(uv, np.float32))
    return trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False).export(file_type="glb")


@pytest.fixture
def painter(host, _server_registry):
    def start(kind="character", *, mesh=True, extra_data=None, exact_paint=False, hunyuan=False, worker=None,
              history_plugin=False):
        def stage_paint_models(studio):
            models = [*MODELS, "anima/adapters/anima_ref_adapter_v2_r64.safetensors", "anima/adapters/snapref_v3_fp8.safetensors", "anima/adapters/mvpaint.safetensors",
                      "anima/loras/gamecg.safetensors"]
            for relative in models:
                path = studio.models_dir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"CPU stand-in")
            if hunyuan:
                stage_character_models(studio.models_dir, "hy3d_paint")

        if worker is None and not history_plugin:
            key = "exact_paint" if exact_paint else "paint"
            factory = ExactPaintWorker if exact_paint else StandInWorker
            studio, worker = _server_registry.acquire(
                key,
                kind="character",
                worker_factory=factory,
                extra_env={"POLYSPRITE_GPU_MEMORY_TIER": "8"},
            )
            stage_paint_models(studio)
        else:
            if worker is None:
                worker = ExactPaintWorker() if exact_paint else StandInWorker()

            def prepare(studio):
                stage_paint_models(studio)
                if history_plugin:
                    plugin = Path(__file__).parent / "fixtures/f2-history"
                    shutil.copytree(plugin, studio.data_dir / "plugins-dev" / plugin.name)

            env = {"POLYSPRITE_GPU_MEMORY_TIER": "8"}
            if history_plugin:
                env["POLYSPRITE_DEV"] = "1"
            studio = host(worker=worker, prepare=prepare, extra_env=env)
            if history_plugin:
                assert api(studio, "POST", LITE + "/plugins/enable", {"name": "f2-history"})["state"] == "on"
        files = {MESH: cube_glb()} if mesh else {MESH.with_name("fixture.txt"): b""}
        identity = {"character_name": "Hero", "gender_tag": "1girl", "appearance_tags": "blue cape",
                    "notes": "", "category": "other", "view": "auto"}
        if kind == "prop":
            files["data/concept/concept.png"] = figure((140, 90, 40))
            identity = {"character_name": "", "gender_tag": "", "appearance_tags": "A rusty lantern, old. Shine!",
                        "notes": "", "category": "prop", "view": "front"}
        elif mesh:
            files[MESH.with_name("tpose.png")] = figure()
        data = {"character": identity, "variants": {"default": {"id": "default", "tex_cfg": {"tex_size": 64}}},
                **(extra_data or {})}
        stage_project(studio.projects_dir, "Paint", kind, files, data=data)
        studio.open_project("Paint")
        return studio, worker

    return start


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="Rebake runs without history during another Apply")
def test_rebake_happy_path_and_unrecorded_when_apply_busy(painter):
    studio, worker = painter(exact_paint=True, history_plugin=True)
    api(studio, "POST", PAINT, {"paint_resolution": 512, "bake_cfg": {}})
    api(studio, "POST", LITE + "/history/clear", {})

    def assert_baked(out):
        assert out["ok"] and out["view_count"] == 6 and not out.get("interrupted", False)
        editor = api(studio, "GET", LOWPOLY + "/editor/state")
        variant, = editor["variants"]
        assert variant["mesh_assets"]["final"].startswith(LOWPOLY + "/asset/variant/textured_mesh.glb?variant=default")
        variant_meta = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
        assert variant_meta["atlas_info"]["width"] == 64

    assert_baked(api(studio, "POST", REBAKE, {"bake_cfg": {}}))
    after_rebake = api(studio, "GET", LITE + "/history")
    assert after_rebake["undo_count"] == 1
    fixture_data = studio.data_dir / "plugin-data/f2-history"
    release = fixture_data / "apply-release.txt"
    fixture_data.mkdir(parents=True, exist_ok=True)
    started = fixture_data / "apply-entered.txt"
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(api, studio, "POST", LITE + "/edits/apply", {
            "edits": [{"action": "f2_history.hold_apply", "args": {}, "plugin": "f2-history"}],
        })
        try:
            deadline = monotonic() + 5
            while not started.exists() and monotonic() < deadline:
                if pending.done():
                    pytest.fail(f"Apply finished before entering its test action: {pending.result()}")
                sleep(0.02)
            assert started.read_text(encoding="utf-8") == "entered"
            job = api(studio, "POST", LITE + "/jobs?wait=0", {"tool": "texture.bake", "args": {"bake_cfg": {}}})
            job_path = LITE + f"/jobs/{job['id']}"
            during = api(studio, "GET", job_path + "?wait=2")
        finally:
            release.touch()
        assert pending.result(timeout=10)["applied"] == [{"action": "f2_history.hold_apply", "result": {"ok": True}}]
    after = wait_job_done(studio, job["id"])
    assert after["status"] == "succeeded", after
    assert_baked(after["result"])
    assert len(worker.requests(MVPAINT)) == 1
    history = api(studio, "GET", LITE + "/history")
    assert after_rebake["undo_label"] in {"Re-Bake", "Re-bake", "Baking texture…"}
    assert (during["status"], history["undo_count"]) in {("queued", 2), ("running", 2), ("succeeded", 1)}
    if during["status"] != "succeeded" or after_rebake["undo_label"] == "Baking texture…":
        raise ExpectedRegression(f"Rebake while Apply was held: {during['status']}; "
                                 f"Undo count {history['undo_count']}; label {after_rebake['undo_label']}")
    assert after_rebake["undo_label"] in {"Re-Bake", "Re-bake"}


def test_mvpaint_character_1024_paint_disables_cfg(painter):
    studio, worker = painter()
    api(studio, "POST", PAINT, {"paint_backend": "anima_mvpaint", "paint_resolution": 1024, "bake_cfg": {}})
    body, = worker.requests(MVPAINT)
    assert (body["res"], body["out_res"], body["cfg"], body["cfg_steps"]) == (1024, 1024, 1.0, 0)


def test_mvpaint_and_refine_with_palette_send_papify(painter):
    studio, worker = painter(exact_paint=True)
    sweetie = {"kind": "classic", "id": "sweetie-16-1x"}
    pico = {"kind": "classic", "id": "pico-8-1x"}
    api(studio, "POST", PAINT, {"refine": False, "bake_cfg": {},
                               "palette": {"source": "saved", "origin": sweetie}})
    body, = worker.requests(MVPAINT)
    assert body["cfg"] == pytest.approx(1.0) and body["cfg_steps"] == 0
    papify = body["papify"]
    assert papify["block_size"] == 1 and papify["use_potts"] is True
    assert papify["blend_gamma"] == pytest.approx(0.85) and len(papify["palette_rgb"]) == 16

    def variant():
        return api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]

    assert variant()["paint_palette"]["origin"] == sweetie
    rgba = trimesh.load(open_path(studio) / MESH.with_name("textured_mesh.glb"), force="mesh").visual.material.baseColorTexture
    assert len(np.unique(np.asarray(rgba.convert("RGB")).reshape(-1, 3), axis=0)) <= 16
    worker.queue("/anima/generate", image=Image.fromarray(worker_pixels(256, 0)))
    api(studio, "POST", LOWPOLY + "/texture/refine", {"front_only": True, "denoise": 0.25,
        "palette": {"source": "saved", "origin": pico}, "bake": True, "bake_cfg": {},
    })
    refine, = worker.requests("/anima/generate")
    # Refine quantizes in 2x2 blocks without the pixel LoRA (4x4 with it); painting stays per texel.
    assert refine["papify"]["block_size"] == 2 and refine["papify"]["use_potts"] is True
    assert len(refine["papify"]["palette_rgb"]) == 16
    assert variant()["tex_cfg"]["palette_swap"]["origin"] == pico


def wait_for_paint_turn(studio, job_path):
    deadline = monotonic() + 25
    while monotonic() < deadline:
        current = api(studio, "GET", job_path)
        assert current["status"] in {"queued", "running"}, current
        if current["progress"]["stage"] == "Paint" and any((studio.data_dir / "tmp").glob("gpu-call-*")):
            return
        sleep(0.02)
    pytest.fail("Paint never reached the held worker turn")


def wait_job_done(studio, job_id, timeout_s=180):
    deadline = monotonic() + timeout_s
    while True:
        remaining = max(1, min(25, int(deadline - monotonic())))
        state = api(studio, "GET", LITE + f"/jobs/{job_id}?wait={remaining}")
        if state["status"] not in {"queued", "running"} or monotonic() >= deadline:
            return state


def stop_while_turn_held(studio, worker, args):
    with closing(HTTPConnection("127.0.0.1", studio.port, timeout=15)) as connection:
        connection.request("GET", LITE + "/events", headers={"Accept": "text/event-stream"})
        with connection.getresponse() as stream, ThreadPoolExecutor(max_workers=1) as executor:
            assert stream.status == 200
            blocking = executor.submit(api, studio, "POST", LITE + "/unload", {})
            try:
                assert worker.unloading.wait(10), "The native unload never took the worker turn"
                job = api(studio, "POST", LITE + "/jobs?wait=0", {"tool": "texture.paint", "args": args})
                job_path = LITE + f"/jobs/{job['id']}"
                wait_for_paint_turn(studio, job_path)
                assert len(worker.requests(MVPAINT)) == 1
                assert api(studio, "POST", LITE + "/jobs/stop", {})["stopping"]
                stopped_while_held = api(studio, "GET", job_path + "?wait=2")
            finally:
                worker.release_unload.set()
            assert blocking.result(timeout=10)["ok"]
            terminal = api(studio, "GET", job_path + "?wait=15")
            assert terminal["status"] == "cancelled" and terminal["error"]["code"] == "cancelled", terminal

            marker = api(studio, "POST", LITE + "/jobs?wait=0", {"action": "character.state", "args": {}})
            aborts = []
            for line in stream:
                if line.startswith(b"data:"):
                    event = json.loads(line.removeprefix(b"data:"))
                    if event["kind"] == "job":
                        data = event["data"]
                        if data["id"] == marker["id"] and data["status"] == "succeeded":
                            break
                        if data["id"] == job["id"] and data["status"] in {"succeeded", "failed", "cancelled"}:
                            aborts.append(data["status"])
            else:
                pytest.fail("The event stream closed before the following read finished")
            assert aborts == ["cancelled"]
    return stopped_while_held["status"]


def test_fast_quality_defaults_paint_res_and_steps(painter):
    studio, worker = painter()
    api(studio, "POST", LITE + "/plugins/settings", {"name": "studio", "key": "default_quality", "value": "fast"})
    api(studio, "POST", PAINT, {"bake_cfg": {}})
    body, = worker.requests(MVPAINT)
    assert body["res"] == 512 and body["steps"] == 4


def test_mvpaint_pixel_art_lora_toggle(painter):
    studio, worker = painter(extra_data={"refine_cfg": {
        "enabled": False, "lora_file": "loras/pixel_art.safetensors", "lora_strength": 1.0,
    }})
    for use_lora in (True, False):
        api(studio, "POST", PAINT, {"refine": False, "bake_cfg": {"paint_pixel_lora": use_lora}})
    enabled, disabled = worker.requests(MVPAINT)
    assert len(enabled["loras"]) == 1 and disabled["loras"] == []
    assert "pixel art" not in disabled["prompt"].lower()


def test_refine_false_skips_refine_and_preserves_saved_refine_cfg(painter):
    saved = {"enabled": True, "prompt": "keep my saved refine prompt", "steps": 12}
    studio, worker = painter(extra_data={"refine_cfg": saved})
    args = {"paint_resolution": 512, "bake_cfg": {}}

    def assert_refine_unchanged():
        assert not worker.requests("/anima/generate")
        assert api(studio, "GET", LITE + "/state")["project"]["data"]["refine_cfg"] == saved

    api(studio, "POST", PAINT, {**args, "refine": False})
    assert_refine_unchanged()
    api(studio, "POST", PAINT, {**args, "refine_cfg": {"enabled": False}, "persist_refine_cfg": False})
    assert_refine_unchanged()
    job = api(studio, "POST", LITE + "/jobs?wait=0", {"tool": "texture.paint", "args": {
        **args, "refine": False, "prompt": "one-off paint prompt",
    }})
    finished = wait_job_done(studio, job["id"])
    assert finished["status"] == "succeeded" and finished["result"].get("interrupted") is not True, finished
    assert_refine_unchanged()
    assert len(worker.requests(MVPAINT)) == 3


@pytest.mark.parametrize("kind", ["character", "prop"])
def test_paint_source_overrides_mesh_source_for_characters_and_props(painter, kind):
    studio, worker = painter(kind, extra_data={"mesh_source": "tpose"})
    workspace = open_path(studio)
    concept_color = (220, 40, 40) if kind == "character" else (200, 120, 20)
    concept = workspace / "data/concept/concept.png"
    concept.parent.mkdir(parents=True, exist_ok=True)
    concept.write_bytes(figure(concept_color))
    if kind == "prop":
        (workspace / "data/concept/cutout_rgba.png").write_bytes(figure(concept_color))
        (workspace / MESH.with_name("tpose.png")).write_bytes(figure((30, 180, 90)))
    sources = [("concept", concept_color)] if kind == "character" else [("tpose", (30, 180, 90)), ("concept", concept_color)]
    for source, expected in sources:
        api(studio, "POST", PAINT, {"paint_resolution": 512, "paint_source": source, "bake_cfg": {}})
        captured = worker.inputs(MVPAINT)[-1]["ref_image_path"]
        image = np.asarray(Image.open(io.BytesIO(captured)).convert("RGB"))
        assert image.shape == (512, 512, 3) and tuple(image[256, 256]) == expected
    if kind == "character":
        assert api(studio, "GET", LITE + "/state")["project"]["data"]["bake_cfg"]["paint_source"] == "concept"
    else:
        runs = len(worker.requests(MVPAINT))
        status, _, refusal = studio.json("POST", PAINT, {"paint_source": "photo"})
        assert status == 400, refusal
        assert "paint_source" in str(refusal)
        assert len(worker.requests(MVPAINT)) == runs
