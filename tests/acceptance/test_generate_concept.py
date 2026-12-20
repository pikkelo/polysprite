"""Concept generation checks, with a loopback inference stand-in."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from stand_in_worker import WORKER_ENDPOINTS
from test_concept_generate import DiagnosticWorker, MODELS
from test_kernels_image import kernels
from test_projects_manage import CONCEPT, LITE, api, open_path, stage_project

GENERATE = CONCEPT + "/concept/generate"
PIXEL_LORA = "loras/pixel_art.safetensors"
SOFT_ANIME = "loras/soft_anime.safetensors"


def model_relative_path(studio, worker_path):
    # Rust sends canonical Windows paths with an extended-length prefix.
    path = Path(worker_path.removeprefix("\\\\?\\"))
    return path.relative_to(studio.models_dir).as_posix()


def figure_rgba(size=64):
    image = np.zeros((size, size, 4), np.uint8)
    image[16:48, 16:48] = (200, 30, 30, 255)
    image[14:50, 14:16] = image[14:50, 48:50] = (180, 180, 180, 120)
    image[14:16, 16:48] = image[48:50, 16:48] = (180, 180, 180, 120)
    return Image.fromarray(image)


@pytest.fixture
def generation(_server_registry):
    def start(*, missing=(), extra=(), kind="character", use_main_fixture=False):
        studio, worker = _server_registry.acquire(
            "generation",
            kind=None,
            worker_factory=DiagnosticWorker,
        )
        for rel in [*MODELS, *extra]:
            if rel not in missing:
                model = studio.models_dir / rel
                model.parent.mkdir(parents=True, exist_ok=True)
                model.write_bytes(b"stand-in")
        if use_main_fixture:
            title = "Concept fixture"
            stage_project(studio.projects_dir, title, kind, {"variants/default/lowpoly/marker.txt": b""})
            envelope = studio.projects_dir / title / "project.json"
            saved = json.loads(envelope.read_text(encoding="utf-8"))
            # Start with an empty gender tag and no selected UNet.
            saved["data"]["character"] = {"gender_tag": "", "character_name": "", "appearance_tags": "", "notes": ""}
            saved["data"]["meta"] = {"prompt": "", "negative": "", "steps": 8, "cfg": 1.0,
                                     "width": 704, "height": 704}
            envelope.write_text(json.dumps(saved), encoding="utf-8")
            api(studio, "POST", LITE + "/projects/open", {"path": title})
        else:
            studio.reset_workspace(kind)
        return studio, worker

    return start


def decode(data):
    stream = io.BytesIO(base64.b64decode(data.split(",")[-1]))
    return np.asarray(Image.open(stream).convert("RGBA"))


def test_a_worker_failure_is_a_500_and_changes_nothing(generation):
    studio, worker = generation()
    worker.queue("/anima/generate", error="worker POST /anima/generate: the GPU worker stopped (exit code 3 abort)")
    version = api(studio, "GET", LITE + "/state")["version"]
    code, _, out = studio.json("POST", GENERATE, {"seed": 3})
    assert "worker stopped" in out["detail"]
    assert api(studio, "GET", LITE + "/state")["version"] == version
    assert code == 500, out


def test_missing_pixel_alpha_tae_is_refused_for_rgba_pixel_tae(generation):
    studio, worker = generation(missing=["anima/vae/pixel_alpha_tae.safetensors"])
    out = api(studio, "POST", GENERATE, {"prompt": "knight", "seed": 4}, status=400)
    assert "pixel_alpha_tae.safetensors" in out["detail"]
    assert worker.requests("/anima/generate") == []
    worker.queue("/anima/generate", image=figure_rgba())
    api(studio, "POST", GENERATE, {"prompt": "knight", "seed": 4, "post_cfg": {"grid_mode": "none"}})
    body, = worker.requests("/anima/generate")
    assert body["pixel_tae_path"] is None and body["pixel_alpha_tae_path"] is None and body["alpha_tae_path"]


def test_decontaminate_rgba(kernels):
    image = np.asarray(figure_rgba()).copy()
    image[0, 0] = (90, 90, 90, 10)
    out = kernels("/decontaminate", image, alpha_cutoff=24)
    assert tuple(out[0, 0]) == (0, 0, 0, 0)
    np.testing.assert_array_equal(out[16:48, 16:48], image[16:48, 16:48])
    assert tuple(out[15, 30][:3]) == tuple(out[14, 30][:3]) == tuple(out[14, 14][:3]) == (200, 30, 30)
    assert out[15, 30, 3] == round(((120 - 24) / (235 - 24)) ** 1.15 * 235)
    far = np.zeros((20, 20, 4), np.uint8)
    far[0, 0] = (255, 0, 0, 255)
    far[10, 10] = (5, 6, 7, 100)
    assert tuple(kernels("/decontaminate", far, alpha_cutoff=24)[10, 10, :3]) == (5, 6, 7)
    assert kernels("/has-transparency", image)["transparent"] is True
    assert kernels("/has-transparency", np.full((2, 2, 4), 255, np.uint8))["transparent"] is False


def test_alpha_steps_uses_2_for_pixel_tae_and_soft_alpha(generation):
    studio, worker = generation()
    worker.queue("/anima/generate", image=figure_rgba())
    api(studio, "POST", GENERATE, {"seed": 31, "prompt": "red panda ranger"})
    body_px, = worker.requests("/anima/generate")
    assert body_px["pixel_tae_path"] and body_px["pixel_alpha_tae_path"] and body_px["alpha_steps"] == 2
    worker.queue("/anima/generate", image=figure_rgba())
    api(studio, "POST", GENERATE, {"seed": 32, "prompt": "luna moth oracle", "lora_file": ""})
    body_soft = worker.requests("/anima/generate")[-1]
    assert body_soft["pixel_tae_path"] is None and body_soft["alpha_tae_path"] and body_soft["alpha_steps"] == 2


def test_pixel_style_axes_and_extra_lora(generation):
    studio, worker = generation()
    worker.queue("/anima/generate", image=figure_rgba())
    out = api(studio, "POST", GENERATE, {"seed": 21, "style_x": 0.0, "style_y": 0.0})
    neutral, = worker.requests("/anima/generate")
    assert [model_relative_path(studio, lora["path"]) for lora in neutral["loras"]] == [f"anima/{PIXEL_LORA}"]
    assert neutral["loras"][0]["strength"] == pytest.approx(1.0)
    meta = out["concepts"][-1]["meta"]
    assert (meta["style_x"], meta["style_y"]) == pytest.approx((0.0, 0.0))
    assert "game asset look" not in neutral["prompt"] and "illustration look" not in neutral["prompt"]
    assert out["used_pixel_tae"] is True and "pixel art" in neutral["prompt"]

    worker.queue("/anima/generate", image=figure_rgba())
    out = api(studio, "POST", GENERATE, {
        "seed": 23, "style_x": -2.0, "style_y": 1.5, "extra_lora_file": SOFT_ANIME, "extra_lora_strength": 0.6,
    })
    styled = worker.requests("/anima/generate")[-1]
    assert [model_relative_path(studio, lora["path"]) for lora in styled["loras"]] == [
        f"anima/{PIXEL_LORA}", f"anima/{SOFT_ANIME}",
    ]
    assert [lora["strength"] for lora in styled["loras"]] == pytest.approx([1.0, 0.6])
    assert "(game asset look:2.00)" in styled["prompt"] and "(layered rendering:1.50)" in styled["prompt"]
    meta = out["concepts"][-1]["meta"]
    for x, y in (("style_x", "style_y"), ("gen_style_x", "gen_style_y")):
        assert (meta[x], meta[y]) == pytest.approx((-2.0, 1.5))
    api(studio, "POST", GENERATE, {"seed": 24, "style_x": 3.5}, status=400)

    gone = "loras/gone_style.safetensors"
    sent = len(worker.requests("/anima/generate"))
    out = api(studio, "POST", GENERATE, {"seed": 27, "extra_lora_file": gone, "extra_lora_strength": 0.6}, status=400)
    assert "Gone Style" in out["detail"] and len(worker.requests("/anima/generate")) == sent
    worker.queue("/anima/generate", image=figure_rgba())
    api(studio, "POST", GENERATE, {"seed": 27, "extra_lora_file": gone, "extra_lora_strength": 0})


def test_gamecg_style_lora_adds_trigger_tags_without_duplicating(generation):
    gamecg = "loras/gamecg.safetensors"
    studio, worker = generation(extra=[f"anima/{gamecg}"])
    worker.queue("/anima/generate", image=figure_rgba())
    api(studio, "POST", GENERATE, {"seed": 25, "lora_file": "", "extra_lora_file": gamecg, "extra_lora_strength": 0.8})
    body, = worker.requests("/anima/generate")
    lora, = body["loras"]
    assert model_relative_path(studio, lora["path"]) == f"anima/{gamecg}"
    assert lora["strength"] == pytest.approx(0.8)
    assert "gamecg_style" in body["prompt"] and "game cg" in body["prompt"]
    worker.queue("/anima/generate", image=figure_rgba())
    api(studio, "POST", GENERATE, {"seed": 26, "prompt": "1girl, gamecg_style, knight", "lora_file": "", "extra_lora_file": gamecg})
    prompt = worker.requests("/anima/generate")[-1]["prompt"].lower()
    assert prompt.count("gamecg_style") == 1 and prompt.count("game cg") == 1
