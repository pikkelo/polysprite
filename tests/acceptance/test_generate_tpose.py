"""T-pose resolution, argument and worker payload contracts through the real action."""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_kernels_image import kernels
from test_tpose_generate import MODELS
from test_generate_concept import SOFT_ANIME, model_relative_path
from test_projects_manage import CONCEPT, LOWPOLY, LITE, api, open_path

TPOSE = LOWPOLY + "/tpose/generate"
PIXEL_TAE = "anima/vae/pixel_tae.safetensors"
PIXEL_ALPHA_TAE = "anima/vae/pixel_alpha_tae.safetensors"


def sheet(figures=1, *, size=256):
    pixels = np.zeros((size, size, 4), np.uint8)
    for i in range(figures):
        left = (i * 2 + 1) * size // (2 * figures) - size // 10
        pixels[size // 6:size - size // 8, left:left + size // 5] = (60, 40, 90, 255)
    return Image.fromarray(pixels)


def pixel_sprite(rgba=True):
    bg = (0, 0, 0, 0) if rgba else (255, 255, 255)
    pixels = np.full((256, 256, len(bg)), bg, np.uint8)
    pixels[40:100, 96:160] = (60, 40, 90, 255)[:len(bg)]
    pixels[100:210, 88:168] = (200, 180, 50, 255)[:len(bg)]
    return Image.fromarray(pixels)


def stored_image(studio, filename):
    with Image.open(open_path(studio) / "variants/default/lowpoly" / filename) as image:
        # RGB inputs are also expanded to opaque RGBA.
        return np.asarray(image.convert("RGBA"))


def colors(pixels):
    return {tuple(rgb) for rgb in np.unique(pixels[..., :3].reshape(-1, 3), axis=0)}


def worker_loras(studio, body):
    return [
        {**lora, "path": f"models/{model_relative_path(studio, lora['path'])}"}
        for lora in body["loras"]
    ]


@pytest.fixture
def tpose_factory(host):
    from stand_in_worker import StandInWorker

    def start(*, extra=(), kind="character"):
        def prepare(studio):
            for rel in [*MODELS, *extra]:
                path = studio.models_dir / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"stand-in")

        worker = StandInWorker()
        studio = host(prepare=prepare, worker=worker)
        studio.reset_workspace(kind)
        concept = np.full((128, 128, 3), 250, np.uint8)
        concept[20:110, 50:80] = (200, 60, 60)
        png = io.BytesIO()
        Image.fromarray(concept).save(png, format="PNG")
        status, _, out = studio.multipart(CONCEPT + "/concept/upload", "file", "concept.png", png.getvalue())
        assert status == 200, out
        return studio, worker

    return start


@pytest.fixture
def tpose(tpose_factory):
    return tpose_factory()


@pytest.mark.parametrize("kind", ["character", "prop"])
def test_tpose_regeneration_undo_preserves_concept_history(tpose_factory, kind):
    studio, worker = tpose_factory(kind=kind)
    project = open_path(studio)
    picture = project / "variants/default/lowpoly/tpose.png"
    concept = project / "data/concept/concept.png"
    worker.queue("/anima/generate", image=sheet())
    api(studio, "POST", TPOSE, {})
    body = worker.requests("/anima/generate")[-1]
    assert (body["width"], body["height"]) == ((704, 704) if kind == "prop" else (768, 576))
    first = picture.read_bytes()
    worker.queue("/anima/generate", image=pixel_sprite())
    api(studio, "POST", TPOSE, {})
    assert picture.read_bytes() != first

    api(studio, "POST", LITE + "/undo", {})
    assert picture.read_bytes() == first
    api(studio, "POST", LITE + "/undo", {})
    assert not picture.exists() and concept.exists()
    api(studio, "POST", LITE + "/undo", {})
    assert not concept.exists()


def test_resize_ref_sides_are_multiples_of_16(kernels):
    out = kernels("/resize-ref", np.zeros((256, 128, 4), np.uint8), megapixels=0.25)
    assert out.shape == (720, 368, 3) and np.all(out == 255)
    same = kernels("/resize-ref", np.zeros((10, 10, 3), np.uint8), megapixels=0)
    assert same.shape == (10, 10, 3)


@pytest.mark.parametrize("body", [{"aspect": "8:7"}, {"megapixels": 0.1}, {"aspect": "1:1", "width": 768}],
                         ids=["aspect", "megapixels", "explicit-width"])
def test_invalid_tpose_resolution_never_runs_the_worker(tpose, body):
    studio, worker = tpose
    api(studio, "POST", TPOSE, body, status=400)
    assert worker.requests("/anima/generate") == []


def test_tpose_stacks_tpose_pixel_and_extra_loras_and_strips_pixel_negatives(tpose):
    studio, worker = tpose
    (studio.models_dir / "anima" / SOFT_ANIME).write_bytes(b"stand-in")
    worker.queue("/anima/generate", image=sheet())
    out = api(studio, "POST", TPOSE, {
        "seed": 11, "use_tpose_lora": True, "lora_strength": 0.85, "use_pixel_lora": True,
        "extra_lora_file": SOFT_ANIME, "extra_lora_strength": 0.5,
        "ref_strength": 0.6, "ref_guidance": 0.7, "ref_end": 0.8, "ref_megapixels": 0.3, "lock_base_seed": False,
        "negative": "lines, 2d, pixel art, cel shading, angled",
    })
    body, = worker.requests("/anima/generate")
    assert worker_loras(studio, body) == [
        {"path": "models/anima/adapters/front_tpose.safetensors", "strength": pytest.approx(0.85)},
        {"path": "models/anima/loras/pixel_art.safetensors", "strength": pytest.approx(1.0)},
        {"path": "models/anima/loras/soft_anime.safetensors", "strength": pytest.approx(0.5)},
    ]
    assert "pixel art" in body["prompt"]
    assert "3d render" in body["prompt"]
    for dropped in ("pixel art", "2d", "lines", "cel shading"):
        assert dropped not in body["negative"].lower()
    assert "angled" in body["negative"] and "white outline" in body["negative"]
    meta = out["ref_meta"]
    assert meta["use_tpose_lora"] is True and meta["use_pixel_lora"] is True
    assert meta["extra_lora_file"] == SOFT_ANIME
    assert meta["extra_lora_strength"] == pytest.approx(0.5)
    assert meta["lora_strength"] == 0.85
    assert meta["ref_strength"] == 0.6 and body["ref_strength"] == float(np.float32(0.6))
    assert meta["ref_guidance"] == 0.7 and meta["ref_end"] == 0.8
    assert meta["ref_megapixels"] == 0.3 and meta["lock_base_seed"] is False


def test_tpose_pixel_only_drops_3d_clay_tags(tpose):
    studio, worker = tpose
    worker.queue("/anima/generate", image=sheet())
    out = api(studio, "POST", TPOSE, {"seed": 12, "use_tpose_lora": False, "use_pixel_lora": True})
    body, = worker.requests("/anima/generate")
    assert worker_loras(studio, body) == [
        {"path": "models/anima/loras/pixel_art.safetensors", "strength": pytest.approx(1.0)},
    ]
    assert "pixel art" in body["prompt"]
    assert "3d render" not in body["prompt"] and "clay render" not in body["prompt"]
    for dropped in ("pixel art", "2d", "lines", "cel shading"):
        assert dropped not in body["negative"].lower()
    meta = out["ref_meta"]
    assert meta["use_tpose_lora"] is False and meta["use_pixel_lora"] is True


def test_tpose_cloth_swap_stacks_pixel_and_extra_loras(tpose):
    studio, worker = tpose
    (studio.models_dir / "anima" / SOFT_ANIME).write_bytes(b"stand-in")
    base = sheet(size=576)
    worker.queue("/anima/generate", image=base)
    api(studio, "POST", TPOSE, {"seed": 20, "aspect": "1:1", "use_pixel_lora": True})
    api(studio, "POST", LOWPOLY + "/variants/create", {"name": "knight"})
    wide = Image.new("RGBA", (768, 576))
    wide.paste(base, ((wide.width - base.width) // 2, 0))
    worker.queue("/anima/generate", image=wide)
    api(studio, "POST", TPOSE, {
        "variant": "knight", "mode": "cloth_swap", "aspect": "4:3", "outfit_prompt": "plate armor",
        "use_tpose_lora": True, "swap_lora_3d_strength": 0.9, "use_pixel_lora": True,
        "extra_lora_file": SOFT_ANIME, "extra_lora_strength": 0.4,
    })
    body = worker.requests("/anima/generate")[-1]
    assert worker_loras(studio, body) == [
        {"path": "models/anima/adapters/front_tpose.safetensors", "strength": pytest.approx(0.9)},
        {"path": "models/anima/loras/pixel_art.safetensors", "strength": pytest.approx(1.0)},
        {"path": "models/anima/loras/soft_anime.safetensors", "strength": pytest.approx(0.4)},
    ]
    assert "pixel art" in body["prompt"] and "plate armor" in body["prompt"]
    assert (body["width"], body["height"]) == wide.size
    with Image.open(open_path(studio) / "variants/knight/lowpoly/tpose.png") as outfit:
        np.testing.assert_array_equal(np.asarray(outfit.getchannel("A")), stored_image(studio, "tpose.png")[..., 3])


def test_tpose_pixel_style_axes(tpose):
    studio, worker = tpose
    worker.queue("/anima/generate", image=sheet())
    out = api(studio, "POST", TPOSE, {
        "seed": 15, "use_tpose_lora": True, "use_pixel_lora": True, "style_x": -1.5, "style_y": 1.0,
    })
    body, = worker.requests("/anima/generate")
    assert worker_loras(studio, body) == [
        {"path": "models/anima/adapters/front_tpose.safetensors", "strength": pytest.approx(1.0)},
        {"path": "models/anima/loras/pixel_art.safetensors", "strength": pytest.approx(1.0)},
    ]
    meta = out["ref_meta"]
    assert meta["style_x"] == pytest.approx(-1.5) and meta["style_y"] == pytest.approx(1.0)
    assert "(game asset look:1.50)" in body["prompt"]
    assert "(layered rendering:1.00)" in body["prompt"]


@pytest.mark.parametrize("size", [(768, 1024), (1024, 1024), (1216, 832)])
def test_front_tpose_keeps_the_requested_canvas(tpose, size):
    studio, worker = tpose
    worker.queue("/anima/generate", image=sheet())
    api(studio, "POST", TPOSE, {"seed": 3, "width": size[0], "height": size[1]})
    body = worker.requests("/anima/generate")[-1]
    assert (body["width"], body["height"]) == size
    lora, = body["loras"]
    assert lora["path"].endswith("front_tpose.safetensors")
    assert "front view" in body["prompt"] and "multiple views" not in body["prompt"]


def test_cutout_restore_brings_back_an_erased_part_of_the_tpose(tpose):
    studio, worker = tpose
    figure = np.zeros((1024, 1024, 4), np.uint8)
    figure[200:800, 400:620] = (70, 90, 140, 255)
    worker.queue("/anima/generate", image=Image.fromarray(figure))
    api(studio, "POST", TPOSE, {"seed": 5, "width": 1024, "height": 1024})

    def layers():
        out = api(studio, "GET", CONCEPT + "/cutout/layers?target=outfit")
        return [np.asarray(Image.open(io.BytesIO(base64.b64decode(out[key]))).convert("RGBA"))
                for key in ("cutout_b64", "raw_b64")]

    cut, _ = layers()
    ys, xs = np.nonzero(cut[..., 3] == 255)
    y, x = ys[len(ys) // 2], xs[len(xs) // 2]
    colour = cut[y, x, :3].copy()
    erased = cut.copy()
    erased[y - 4:y + 4, x - 4:x + 4] = 0
    buf = io.BytesIO()
    Image.fromarray(erased).save(buf, "PNG")
    api(studio, "POST", CONCEPT + "/cutout/save", {"target": "outfit", "cutout_b64": base64.b64encode(buf.getvalue()).decode()})
    cut, raw = layers()
    assert cut[y, x, 3] == 0
    assert np.abs(raw[y, x, :3].astype(int) - colour).max() <= 2
    assert sorted(p.name for p in (open_path(studio) / "variants/default/lowpoly").iterdir()) == ["tpose.png"]

def test_tpose_pixel_requires_pixel_alpha_tae_when_removing_bg(tpose_factory):
    studio, worker = tpose_factory(extra=[PIXEL_TAE])
    out = api(studio, "POST", TPOSE, {"seed": 32, "use_tpose_lora": True, "use_pixel_lora": True}, status=400)
    assert "pixel_alpha_tae.safetensors" in out["detail"]
    assert worker.requests("/anima/generate") == []


def test_tpose_without_pixel_lora_ignores_installed_pixel_tae(tpose_factory):
    studio, worker = tpose_factory(extra=[PIXEL_TAE, PIXEL_ALPHA_TAE])
    worker.queue("/anima/generate", image=sheet())
    out = api(studio, "POST", TPOSE, {"seed": 35, "use_tpose_lora": True, "use_pixel_lora": False})
    assert out["used_pixel_tae"] is False
    body, = worker.requests("/anima/generate")
    assert "pixel_tae_path" not in body and "pixel_alpha_tae_path" not in body
    assert model_relative_path(studio, body["alpha_tae_path"]) == "anima/vae/alpha_tae.safetensors"


def test_tpose_pixel_opaque_upscales_crisply_without_alpha_decoders(tpose_factory):
    studio, worker = tpose_factory(extra=[PIXEL_TAE, PIXEL_ALPHA_TAE])
    worker.queue("/anima/generate", image=pixel_sprite(rgba=False))
    out = api(studio, "POST", TPOSE, {"seed": 33, "use_tpose_lora": True, "use_pixel_lora": True, "remove_bg": False})
    assert out["used_pixel_tae"] is True and out["size"] == [1024, 1024]
    body, = worker.requests("/anima/generate")
    assert model_relative_path(studio, body["pixel_tae_path"]) == PIXEL_TAE
    assert body["pixel_alpha_tae_path"] is None
    assert body["alpha_tae_path"] is None and body["alpha_adapter_path"] is None
    image = stored_image(studio, "tpose.png")
    assert image.shape == (1024, 1024, 4) and (image[..., 3] == 255).all()
    assert colors(image) == {(60, 40, 90), (200, 180, 50), (255, 255, 255)}


def test_tpose_wide_and_tall_aspects_frame_cleanly(tpose):
    studio, worker = tpose
    wide = np.zeros((832, 1216, 4), np.uint8)
    wide[200:650, 108:1108] = (70, 90, 140, 255)
    worker.queue("/anima/generate", image=Image.fromarray(wide))
    api(studio, "POST", TPOSE, {"seed": 36, "width": 1216, "height": 832})
    assert [(body["width"], body["height"]) for body in worker.requests("/anima/generate")] == [(1216, 832)]
    image = stored_image(studio, "tpose.png")
    xs = np.nonzero(image[..., 3] > 24)[1]
    assert image.shape == (1024, 1024, 4) and xs.min() >= 10 and xs.max() <= 1014
    # the colours kept under the cutout's transparent pixels are framed the same way (white around the figure)
    nxs = np.nonzero((image[..., :3] < 240).any(axis=2))[1]
    assert nxs.min() >= 10 and nxs.max() <= 1014

    tall = np.zeros((1216, 832, 4), np.uint8)
    tall[150:1050, 250:580] = (90, 70, 140, 255)
    worker.queue("/anima/generate", image=Image.fromarray(tall))
    api(studio, "POST", TPOSE, {"seed": 37, "width": 832, "height": 1216})
    last = worker.requests("/anima/generate")[-1]
    assert (last["width"], last["height"]) == (832, 1216)
    image = stored_image(studio, "tpose.png")
    ys = np.nonzero(image[..., 3] > 24)[0]
    assert abs((ys.max() - ys.min() + 1) - round(1024 * 0.86)) <= 4


def test_tpose_worker_failure_cleans_up(tpose):
    studio, worker = tpose
    worker.queue("/anima/generate", error="the GPU worker stopped")
    status, _, out = studio.json("POST", TPOSE, {"seed": 1})
    assert "worker stopped" in out["detail"]
    assert not any((open_path(studio) / "variants/default/lowpoly").glob("*.png"))
    body, = worker.requests("/anima/generate")
    for path in (body["ref_slots"][0]["image_path"], body["out_path"]):
        assert not Path(path.removeprefix("\\\\?\\")).exists()
    if status == 503 and out["code"] == "unavailable":
        raise ExpectedRegression("The T-pose worker error returned 503 unavailable")
    assert status == 500, out
