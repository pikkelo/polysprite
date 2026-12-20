"""Concept downloads and cutout operations on the native host."""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_concept_generate import DiagnosticWorker, _place_models
from test_kernels_image import png
from test_projects_manage import CONCEPT, LITE, MESH, api, open_path, project, stage_project

LAYERS = CONCEPT + "/cutout/layers"
SAVE = CONCEPT + "/cutout/save"
DOWNLOAD = CONCEPT + "/download/concept"
DATA = Path("data/concept")
POST = {
    "enabled": True, "remove_bg": True, "alpha_threshold": 0.6, "grid_mode": "div4", "target_px": 256,
    "outline": "none", "outline_color": "darker", "outline_darken": 0.5, "outline_hex": "#141013",
    "dither": "none", "dither_amount": 0.1, "dither_band": 1, "palette_swap": {"source": "none"},
}


def rgba(height, width, pixel=(200, 30, 30, 255)):
    return np.tile(np.array(pixel, dtype=np.uint8), (height, width, 1))


def b64(pixels):
    return base64.b64encode(png(pixels)).decode()


def pixels(image):
    data = base64.b64decode(image, validate=True) if isinstance(image, str) else image
    with Image.open(io.BytesIO(data)) as opened:
        return np.asarray(opened.convert("RGBA"))


def data(studio):
    return api(studio, "GET", LITE + "/state")["project"]["data"]


def gallery(raw, cutout, *, seed=None):
    height, width, _ = raw.shape
    row = {"id": "concept", "seed": seed, "width": width, "height": height, "post_cfg": POST,
           "meta": {}, "raw_is_1x": True, "cutout_manual": False}
    files = {
        DATA / "concept.png": png(cutout), DATA / "concepts/concept/image.png": png(cutout),
    }
    return files, {"main_concept_id": "concept", "concepts": [row], "post_cfg": row["post_cfg"],
                   "raw_concept_is_1x": True, "concept_seed": seed, "cutout_manual": False}


def stage(studio, name, files, *, metadata=None):
    stage_project(studio.projects_dir, name, files=files, data=metadata)
    studio.open_project(name)
    return open_path(studio)


def multipart(fields):
    boundary = "----test1234"
    chunks = []
    for name, (filename, body) in fields.items():
        label = f'form-data; name="{name}"'
        if filename:
            label += f'; filename="{filename}"'
        chunks.extend((f"--{boundary}\r\nContent-Disposition: {label}\r\n\r\n".encode(), body, b"\r\n"))
    return b"".join([*chunks, f"--{boundary}--\r\n".encode()]), f"multipart/form-data; boundary={boundary}"


def test_cutout_keeps_erased_pixels_and_hidden_colors(host):
    worker = DiagnosticWorker()
    studio = host(prepare=_place_models, worker=worker)
    studio.reset_workspace("character")
    source = rgba(128, 128)
    source[64, 64, 3] = 0
    mask = Image.new("RGBA", (128, 128))
    mask.paste((200, 30, 30, 255), (32, 32, 96, 96))
    worker.queue("/anima/alpha", image=mask)
    out = api(studio, "POST", CONCEPT + "/remove-background", {"image_b64": b64(source)})
    result = pixels(out["cutout_b64"])
    request, = worker.requests("/anima/alpha")
    assert request["pixel_alpha_tae_path"] and request["alpha_tae_path"] is None
    assert result.shape == source.shape
    np.testing.assert_array_equal(result[:, :, :3], source[:, :, :3])
    assert result[64, 64, 3] == result[0, 0, 3] == 0
    assert result[63, 63, 3] == 255

    source = rgba(768, 768)
    source[384, 384, 3] = 0
    source[192, 384, :3] = 255
    mask = Image.new("RGBA", (768, 768))
    mask.paste((200, 30, 30, 255), (192, 192, 576, 576))
    mask.putpixel((384, 192), (20, 40, 60, 128))
    worker.queue("/anima/alpha", image=mask)
    out = api(studio, "POST", CONCEPT + "/remove-background", {"image_b64": b64(source)})
    result = pixels(out["cutout_b64"])
    request = worker.requests("/anima/alpha")[-1]
    assert request["alpha_tae_path"] and request["pixel_alpha_tae_path"] is None
    np.testing.assert_array_equal(result[192, 384], [20, 40, 60, 128])
    np.testing.assert_array_equal(result[384, 384], source[384, 384])
    np.testing.assert_array_equal(result[0, 0], [*source[0, 0, :3], 0])


def test_save_outfit(studio):
    project(studio, "Empty")
    args = {"target": "outfit", "cutout_b64": b64(rgba(2, 2))}
    assert "no T-pose" in api(studio, "POST", SAVE, args, status=404)["detail"]
    original = rgba(10, 12, (9, 9, 9, 255))
    tpose = MESH.with_name("tpose.png")
    variant = {"id": "default", "tpose_warning": "two figures"}
    workspace = stage(studio, "Outfit", {tpose: png(original)}, metadata={"variants": {"default": variant}})
    out = api(studio, "POST", SAVE, {"target": "outfit", "cutout_b64": b64(rgba(5, 6))})
    assert pixels((workspace / tpose).read_bytes()).shape == (10, 12, 4)
    assert out["layer"]["target"] == "outfit" and not (workspace / DATA / "concept.png").exists()
    assert sorted(p.name for p in (workspace / tpose).parent.iterdir()) == ["tpose.png"]
    warning = data(studio)["variants"]["default"]["tpose_warning"]
    if warning == "two figures":
        raise ExpectedRegression(f"Warning after Apply: {warning!r}.")
    assert warning is None


def test_save_concept_writes_files_in_the_workspace(studio):
    raw = rgba(16, 16, (200, 30, 30, 255))
    files, metadata = gallery(raw, raw, seed=7)
    workspace = stage(studio, "ConceptCutout", files, metadata=metadata)
    args = {"target": "concept", "id": "concept"}
    out = api(studio, "POST", SAVE, {**args, "cutout_b64": b64(rgba(4, 4))})
    entry = data(studio)["concepts"][0]
    assert entry["cutout_manual"] is True
    assert out["layer"]["target"] == "concept"
    assert pixels((workspace / DATA / "concept.png").read_bytes()).shape == (16, 16, 4)
    api(studio, "POST", SAVE, {**args, "id": "missing", "cutout_b64": b64(rgba(4, 4))}, status=404)


def test_default_finish_preserves_generated_outline_and_allows_explicit_outline(studio):
    raw = np.zeros((12, 12, 4), dtype=np.uint8)
    raw[2:10, 2:10] = (240, 235, 225, 255)
    raw[3:9, 3:9] = (35, 25, 50, 255)
    files, metadata = gallery(raw, raw, seed=7)
    workspace = stage(studio, "Finish", files, metadata=metadata)
    rendered = workspace / DATA / "concept.png"
    api(studio, "POST", CONCEPT + "/concept/postprocess", {})
    preserved = pixels(rendered.read_bytes())
    np.testing.assert_array_equal(preserved[raw[..., 3] > 0], raw[raw[..., 3] > 0])
    np.testing.assert_array_equal(preserved[..., 3], raw[..., 3])
    api(studio, "POST", CONCEPT + "/concept/postprocess", {"post_cfg": {"outline": "inner"}})
    outlined = pixels(rendered.read_bytes())
    assert not np.array_equal(outlined[2, 2, :3], raw[2, 2, :3])
    np.testing.assert_array_equal(outlined[..., 3], raw[..., 3])
