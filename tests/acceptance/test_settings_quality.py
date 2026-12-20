"""Quality choice, exact preset rows, and platform overrides."""
import json

import numpy as np
import pytest

from js_reference import call_pure_character_helper
from regressions import ExpectedRegression
from rig_stand_in import stage_character_models
from stand_in_worker import StandInWorker
from test_concept_generate import MODELS as CONCEPT_MODELS
from test_generate_concept import GENERATE as CONCEPT, figure_rgba, generation, model_relative_path
from test_generate_tpose import TPOSE, sheet
from test_kernels_image import png
from test_paint_bake import MVPAINT, PAINT, cube_glb
from test_projects_manage import CONCEPT as CONCEPT_API, LOWPOLY, LITE, MESH, api, open_path, stage_project
from test_tpose_generate import MODELS as TPOSE_MODELS

QUALITY = "/api/plugins/studio/quality"
MESH_GENERATE = LOWPOLY + "/mesh/generate"
PRESETS = {
    "standard": {
        "concept": {"steps": 8, "remove_bg": True},
        "tpose": {"megapixels": 0.5, "steps": 8, "rgba_alpha": True},
        "mesh": {"octree": 256, "octree_fine": 384, "steps": 5},
        "texture": {
            "paint_steps": 8, "mv_steps": 5, "mv_scheduler": "beta",
            "mv_bg_ring": 1, "mv_cfg": 1.0, "mv_cfg_steps": 0, "mv_tone_match": False,
        },
    },
    "fast": {
        "concept": {"steps": 4, "remove_bg": False},
        "tpose": {"megapixels": 0.5, "steps": 4, "rgba_alpha": False},
        "mesh": {"octree": 192, "octree_fine": 256, "steps": 3},
        "texture": {
            "paint_steps": 4, "mv_steps": 4, "mv_scheduler": "flow",
            "mv_bg_ring": 1, "mv_cfg": 1.0, "mv_cfg_steps": 0, "mv_tone_match": False,
        },
    },
}


def test_lora_merge_mode_matrix_and_oom_retry(generation, monkeypatch):
    gguf, safe = "anima-preview2-Q8_0.gguf", "anima-preview2.safetensors"
    calls = []
    expected = []
    for tier in ("8", "12", "16", "24"):
        for quality in ("fast", "standard"):
            policy = {"tier": tier, "low_vram": tier == "8", "stepped_down": False}
            calls.append([policy, quality, gguf])
            expected.append("fp16" if tier in ("16", "24") else "q8" if quality == "fast" else "runtime")
            calls.append([{**policy, "low_vram": True, "stepped_down": True}, quality, gguf])
            expected.append("runtime")
    calls.append([{"tier": "24", "low_vram": False, "stepped_down": False}, "standard", safe])
    expected.append("runtime")
    observed = call_pure_character_helper("generate2d.js", "resolveLoraMergeMode", calls)
    assert [row["value"] for row in observed] == expected

    monkeypatch.setenv("POLYSPRITE_GPU_MEMORY_TIER", "16")
    monkeypatch.setenv("POLYSPRITE_STEAM_DECK", "0")
    studio, worker = generation(extra=(f"anima/{gguf}",))
    assert api(studio, "POST", QUALITY, {"quality": "standard"})["quality"] == "standard"
    before = api(studio, "GET", CONCEPT_API + "/state")
    endpoint = "/anima/generate"
    worker.queue(endpoint, error="VK_ERROR_OUT_OF_DEVICE_MEMORY")
    worker.queue(endpoint, image=figure_rgba())
    status, _, result = studio.json("POST", CONCEPT, {"unet_name": gguf})
    requests = worker.requests(endpoint)
    first = requests[0]["models"]
    assert model_relative_path(studio, first["dit_path"]) == f"anima/{gguf}"
    assert first["lora_merge"] == "fp16"
    unloads = worker.requests("/unload")
    if (status == 503 and result.get("code") == "unavailable" and
            result["detail"] == "VK_ERROR_OUT_OF_DEVICE_MEMORY" and len(requests) == 1):
        after = api(studio, "GET", CONCEPT_API + "/state")
        assert after.get("concept_url") == before.get("concept_url")
        assert not api(studio, "GET", LITE + "/history")["can_undo"]
        raise ExpectedRegression(f"The OOM exits without an Anima retry, with {len(unloads)} unload request(s)")
    assert status == 200 and result["interrupted"] is False, result
    assert len(requests) == 2 and len(unloads) == 1
    assert requests[1]["models"]["lora_merge"] == "runtime"
    first_timing, retry_timing = worker.timings(endpoint)
    unload_timing, = worker.timings("/unload")
    assert first_timing[1] <= unload_timing[0] and unload_timing[1] <= retry_timing[0]


@pytest.mark.parametrize("deck", [
    pytest.param(False, id="desktop"),
    pytest.param(True, id="deck"),
])
def test_quality_get_set_and_platform_defaults(host, monkeypatch, deck):
    monkeypatch.setenv("POLYSPRITE_STEAM_DECK", "1" if deck else "0")
    studio = host()
    default, override = ("fast", "standard") if deck else ("standard", "fast")
    initial = api(studio, "GET", QUALITY)
    assert initial["quality"] == default and initial["default"] == default
    changed = api(studio, "POST", QUALITY, {"quality": override})
    assert changed["quality"] == override and changed["default"] == default
    assert api(studio, "GET", QUALITY)["quality"] == override
    saved = json.loads((studio.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert saved["studio.default_quality"] == override
    if not deck:
        failure = api(studio, "POST", QUALITY, {"quality": "ultra"}, status=400)
        assert failure["field"] == "quality"
        if initial["presets"] == {}:
            raise ExpectedRegression("Quality status reports no presets")
        for name, preset in PRESETS.items():
            assert initial["presets"].get(name) == preset


@pytest.fixture
def quality_worker(host):
    worker = StandInWorker()

    def prepare(studio):
        models = {*CONCEPT_MODELS, *TPOSE_MODELS, "anima/adapters/mvpaint.safetensors"}
        for relative in sorted(models):
            path = studio.models_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"CPU stand-in")
        stage_character_models(studio.models_dir, "hy3d_shape")

    studio = host(worker=worker, prepare=prepare, extra_env={"POLYSPRITE_STEAM_DECK": "0", "POLYSPRITE_GPU_MEMORY_TIER": "16"})

    def select(quality):
        assert api(studio, "POST", QUALITY, {"quality": quality})["quality"] == quality

    def project(title):
        stage_project(studio.projects_dir, title, files={MESH: cube_glb(),
            MESH.with_name("tpose.png"): png(np.full((64, 64, 4), 255, np.uint8)),
            "data/concept/concept.png": png(np.full((64, 64, 3), 180, np.uint8)),
        })
        studio.open_project(title)

    return studio, worker, select, project


def test_tpose_and_mesh_honor_default_quality_and_explicit_overrides(quality_worker):
    studio, worker, select, project = quality_worker

    def generate(path, image, args):
        worker.queue("/anima/generate", image=image)
        result = api(studio, "POST", path, args)
        assert result["interrupted"] is False
        return result, worker.requests("/anima/generate")[-1]

    cutouts = []
    for name, concept_steps, tpose_steps, octrees, mesh_steps, paint_res in (
        ("standard", 8, 8, (256, 384), 5, 768), ("fast", 4, 4, (192, 256), 3, 512),
    ):
        select(name)
        project(name)
        _, concept = generate(CONCEPT, figure_rgba(), {})
        assert concept["steps"] == concept_steps
        cutouts.append(concept["alpha_adapter_path"] is not None)
        if name == "fast":
            _, explicit_cutout = generate(CONCEPT, figure_rgba(), {"post_cfg": {"remove_bg": True}})
            assert explicit_cutout["alpha_adapter_path"] is not None
        pose, tpose = generate(TPOSE, sheet(), {})
        assert tpose["steps"] == tpose_steps
        assert pose["ref_meta"]["megapixels"] == 0.5 and pose["ref_meta"]["remove_bg"] is True
        assert not any("pixel" in lora["path"].lower() for lora in tpose["loras"])
        if name == "fast":
            assert tpose["alpha_adapter_path"] is None
            explicit_pose, explicit = generate(TPOSE, sheet(), {"megapixels": 1.0, "steps": 10})
            assert explicit["steps"] == 10 and explicit_pose["ref_meta"]["megapixels"] == 1.0

        (open_path(studio) / MESH.with_name("tpose.png")).write_bytes(png(np.full((64, 64, 4), 255, np.uint8)))
        for faces, octree in zip((3000, 20000), octrees):
            worker.queue("/hy3d/generate", interrupted=True)
            assert api(studio, "POST", MESH_GENERATE, {"max_faces": faces})["interrupted"] is True
            payload = worker.requests("/hy3d/generate")[-1]
            assert (payload["octree"], payload["steps"]) == (octree, mesh_steps)

        worker.queue(MVPAINT, interrupted=True)
        assert api(studio, "POST", PAINT, {})["interrupted"] is True
        assert worker.requests(MVPAINT)[-1]["res"] == paint_res
    if cutouts == [True, True]:
        raise ExpectedRegression("Fast Concept still requests the alpha adapter with a fresh project's default post settings")
    assert cutouts == [True, False]


def test_paint_quality_override_and_validation(quality_worker):
    studio, worker, select, project = quality_worker
    project("Paint quality")
    for current, explicit, steps in (("standard", "fast", 4), ("fast", "standard", 5), ("fast", None, 4)):
        select(current)
        args = {"paint_quality": explicit} if explicit else {}
        worker.queue(MVPAINT, interrupted=True)
        assert api(studio, "POST", PAINT, args)["interrupted"] is True
        body = worker.requests(MVPAINT)[-1]
        assert (body["steps"], body["cfg"], body["cfg_steps"]) == (steps, 1.0, 0)
    calls = worker.requests(MVPAINT)
    error = api(studio, "POST", PAINT, {"paint_quality": "turbo"}, status=400)
    assert error["code"] == "bad_request" and "paint_quality" in error["detail"]
    assert worker.requests(MVPAINT) == calls
