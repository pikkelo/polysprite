"""Classic Palette and concept palette derivation."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from test_kernels_image import kernels  # noqa: F401 - pytest fixture
from test_palette_apply import sprite
from test_palette_library import png
from test_projects_manage import CONCEPT, LITE, api, open_path, stage_project

PALETTES = CONCEPT + "/palette"
STRIPS = Path(__file__).resolve().parents[2] / "app/assets/palettes"
PICO = {"source": "saved", "origin": {"kind": "classic", "id": "pico-8-1x"}, "name": "Pico 8", "edited": False,
        "ramps": [{"name": name, "colors": colors, "anchors": None} for name, colors in (
            ("Neutrals", ["#fff1e8", "#c2c3c7", "#5f574f", "#000000"]), ("Rose (light)", ["#ff004d"]),
            ("Orange", ["#ffccaa", "#ab5236"]), ("Yellow", ["#ffec27", "#ffa300"]),
            ("Green", ["#00e436", "#008751"]), ("Blue", ["#29adff"]),
            ("Violet", ["#83769c", "#1d2b53"]), ("Rose (dark)", ["#ff77a8", "#7e2553"]),
        )]}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def upload(studio, payload):
    code, _, out = studio.multipart(CONCEPT + "/concept/upload", "file", "concept.png", payload,
                                    {"post_cfg": json.dumps({"grid_mode": "div4"})})
    assert code == 200, out
    return out["concept_result_id"]


def concept_image():
    y, x = np.mgrid[0:64, 0:64]
    image = np.zeros((64, 64, 4), np.uint8)
    disc = (y - 24) ** 2 + (x - 24) ** 2 < 18 ** 2
    image[disc] = np.stack([np.full(disc.sum(), 230), (x[disc] * 3) % 256, (y[disc] * 2) % 80,
                            np.full(disc.sum(), 255)], -1)
    block = (y > 36) & (y < 60) & (x > 30) & (x < 60)
    image[block] = np.stack([(x[block] * 2) % 60, (y[block] * 3) % 200, np.full(block.sum(), 200),
                             np.full(block.sum(), 255)], -1)
    return image


@pytest.mark.parametrize(("remove_bg", "count"), [(True, 12), (False, 8), (True, 30)])
def test_from_the_concept_takes_the_old_auto_colors(studio, kernels, remove_bg, count):
    raw = concept_image()
    cfg = {"enabled": True, "remove_bg": remove_bg, "alpha_threshold": 0.6, "grid_mode": "div4", "target_px": 256,
           "outline": "inner", "outline_color": "darker", "outline_darken": 0.5, "outline_hex": "#141013",
           "dither": "none", "dither_amount": 0.1, "dither_band": 1, "palette_swap": {"source": "none"},
           "palette_mode": "auto", "auto_colors": count}
    raw_png = png(raw)
    cutout = {"cutout": base64.b64encode(raw_png).decode()} if remove_bg else {}
    files = {"data/concept/concept.png": raw_png}
    stage_project(studio.projects_dir, "Automatic colours", files=files, data={"post_cfg": cfg, "raw_concept_is_1x": False})
    studio.open_project("Automatic colours")

    old = kernels("/process-concept", raw_png, cfg=cfg, **cutout)
    foreground = old[..., 3] > 127 if old.shape[2] == 4 else np.ones(old.shape[:2], bool)
    old_colors = {"#%02x%02x%02x" % tuple(pixel) for pixel in old[foreground, :3]}
    resolved = api(studio, "POST", PALETTES + "/resolve", {"source": "concept", "colors": count})
    assert (resolved["source"], resolved["colors"], resolved["name"]) == ("concept", count, "From the concept")
    colors = [color for ramp in resolved["ramps"] for color in ramp["colors"]]
    assert len(colors) == len(set(colors)) and set(colors) == old_colors
    explicit = [list(bytes.fromhex(color[1:])) for color in colors]
    redrawn = kernels("/process-concept", raw_png, cfg={**cfg, "palette_mode": "preset"}, palette=explicit, **cutout)
    np.testing.assert_array_equal(redrawn, old)


def test_papify_payload_and_effective_palette(studio, kernels):
    api(studio, "GET", LITE + "/palette", status=404)
    result = kernels("/papify", concept_image())
    assert result["limited"] is True and result["none"] is False and result["noPayload"] is None
    pay = result["pay"]
    assert pay["block_size"] == 4 and pay["project_steps"] == [3, 5, 6]
    assert len(pay["palette_rgb"]) == len(result["palette_colors"])
    assert result["kept"] == result["preset"] and result["overridden"] == result["override"]


def test_concept_sig_follows_what_changes_the_colors(studio):
    studio.reset_workspace("character")
    raw = sprite(0)
    result = upload(studio, raw)
    resolve = PALETTES + "/resolve"
    postprocess = CONCEPT + "/concept/postprocess"
    palette = api(studio, "POST", resolve, {"source": "concept", "colors": 16})
    first = palette["concept_sig"]
    assert len(first) == 16
    api(studio, "POST", postprocess, {"result_id": result,
                                      "post_cfg": {"grid_mode": "none", "palette_swap": {"source": "none"}}})
    assert api(studio, "POST", resolve, {"source": "concept"})["concept_sig"] != first
    api(studio, "POST", postprocess, {"result_id": result, "post_cfg": {"grid_mode": "div4"}})
    before_edit = api(studio, "POST", resolve, {"source": "concept"})["concept_sig"]

    with Image.open(io.BytesIO(raw)) as image:
        changed = np.array(image)
    changed[30, 30] = (1, 2, 3, 255)
    (open_path(studio) / "data/concept/concept.png").write_bytes(png(changed))
    assert api(studio, "POST", resolve, {"source": "concept"})["concept_sig"] != before_edit
