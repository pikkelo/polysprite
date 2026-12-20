"""Public prompt preview and heuristic checks."""
import io
import json
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from test_generate_tpose import TPOSE, sheet, tpose_factory
from test_palette_library import png
from test_projects_manage import CONCEPT, LOWPOLY, LITE, api, stage_project

PIXEL_ART = "loras/pixel_art.safetensors"


def preview(studio, **args):
    return prompt_preview(studio, **{"lora_file": PIXEL_ART, **args})


def prompt_preview(studio, *, status=200, **args):
    return api(studio, "GET", CONCEPT + "/prompt/preview?" + urlencode(args), status=status)


def open_prompt_fixture(studio, title, *, variants=(), **data):
    files = {f"variants/{variant}/lowpoly/marker.txt": b"" for variant in ("default", *variants)}
    stage_project(studio.projects_dir, title, files=files)
    envelope = studio.projects_dir / title / "project.json"
    doc = json.loads(envelope.read_text(encoding="utf-8"))
    doc["data"].update(data)
    envelope.write_text(json.dumps(doc), encoding="utf-8")
    api(studio, "POST", LITE + "/projects/open", {"path": title})


def test_resize_ref_for_megapixels_nearest_preserves_crisp_1x_pixels(tpose_factory):
    studio, worker = tpose_factory()
    primary, alternate = (20, 200, 80), (40, 20, 90)
    pixels = np.empty((176, 176, 3), np.uint8)
    pixels[::2, ::2] = pixels[1::2, 1::2] = primary
    pixels[::2, 1::2] = pixels[1::2, ::2] = alternate
    status, _, out = studio.multipart(LOWPOLY + "/tpose/upload-ref", "file", "pixels.png", png(pixels))
    assert status == 200, out
    for requested, side in ((0.25, 528), (0.5, 704)):
        worker.queue("/anima/generate", image=sheet())
        api(studio, "POST", TPOSE, {"ref_megapixels": requested, "ref_source": "custom"})
        reference = worker.inputs("/anima/generate")[-1]["ref_slots.0.image_path"]
        with Image.open(io.BytesIO(reference)) as image:
            received = np.asarray(image.convert("RGB"))
        assert received.shape == (side, side, 3)
        assert {tuple(rgb) for rgb in np.unique(received.reshape(-1, 3), axis=0)} == {primary, alternate}


def test_tpose_ref_image_uses_concept_image(tpose_factory):
    studio, worker = tpose_factory()
    files = {"variants/default/lowpoly/marker.txt": b"",
             "data/concept/concept.png": png(np.full((64, 64, 3), 50, np.uint8))}
    stage_project(studio.projects_dir, "Concept ref", files=files)
    api(studio, "POST", LITE + "/projects/open", {"path": "Concept ref"})
    worker.queue("/anima/generate", image=sheet())
    api(studio, "POST", TPOSE, {"ref_source": "concept"})
    reference = worker.inputs("/anima/generate")[-1]["ref_slots.0.image_path"]
    with Image.open(io.BytesIO(reference)) as image:
        assert np.all(np.asarray(image.convert("RGB")) == 50)


def test_color_feel_palette_tag_auto_and_overrides(studio):
    studio.reset_workspace("character")
    for kind in ("concept", "portrait", "scene"):
        for enabled, absent in (("limited palette", "rich palette"), ("rich palette", "limited palette")):
            out = preview(studio, kind=kind, palette_tag=enabled)
            assert enabled in out["auto_tags"] and absent not in out["auto_tags"]


def test_concept_prompt_preview_includes_extra_style(studio):
    open_prompt_fixture(studio, "Robot", meta={
        "prompt": "robot", "lora_file": "", "extra_lora_file": PIXEL_ART, "extra_lora_strength": 1.0,
    })
    out = prompt_preview(studio, use_identity="false", remove_bg="false")
    assert "pixel art" in out["prompt"]
    out = prompt_preview(studio, use_identity="false", remove_bg="false", extra_lora_strength=0)
    assert "pixel art" not in out["prompt"]
