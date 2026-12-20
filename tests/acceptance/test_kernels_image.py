"""Exact CPU image kernel outputs through the native plugin bridge."""
import base64
import io
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_projects_manage import LITE, api, open_path, stage_project

ENDPOINT = "/api/plugins/f2-image-kernels"


@pytest.fixture
def kernels(host):
    tests = Path(__file__).resolve().parents[1]
    fixture = tests / "acceptance/fixtures/f2-image-kernels"
    built_in = tests.parent / "plugins/lowpoly/lib"

    def prepare(studio):
        plugin = studio.data_dir / "plugins-dev" / fixture.name
        shutil.copytree(fixture, plugin)
        shutil.copytree(built_in, plugin / "lib")

    studio = host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})
    enabled = api(studio, "POST", LITE + "/plugins/enable", {"name": fixture.name})
    assert enabled["state"] == "on"

    def run(operation, image, *, status=200, return_png=False, **fields):
        data = image if isinstance(image, bytes) else png(image)
        body = {"image": base64.b64encode(data).decode(), **fields}
        if status is None:
            code, _, result = studio.json("POST", ENDPOINT + operation, body)
            return code, result
        result = api(studio, "POST", ENDPOINT + operation, body, status=status)
        if status != 200:
            return result
        if "image" in result:
            data = base64.b64decode(result["image"], validate=True)
            if return_png:
                return data
            with Image.open(io.BytesIO(data)) as output:
                return np.asarray(output)
        return np.asarray(result["colors"], dtype=np.uint8) if "colors" in result else result

    return run


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def test_stitch_ref_images_does_not_crush_high_res_extra_when_primary_is_1x(kernels):
    primary = np.full((176, 176, 3), (220, 40, 40), dtype=np.uint8)
    extra = np.zeros((704, 704, 3), dtype=np.uint8)
    extra[:, ::2] = (10, 120, 240)
    extra[:, 1::2] = (240, 220, 10)

    stitched = kernels("/stitch-ref", primary, extra=base64.b64encode(png(extra)).decode(), primary_nearest=True)
    assert stitched.shape == (704, 1408, 3)
    assert np.all(stitched[:, :704] == (220, 40, 40))
    np.testing.assert_array_equal(stitched[:, 704:], extra)


def noise(height, width, channels, seed=1):
    shape = (height, width, channels) if channels > 1 else (height, width)
    data = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
    if channels == 4:
        data[..., 3][data[..., 3] < 60] = 0
        data[: height // 3, :, 3] = 255
    return data


def rim():
    source = np.zeros((64, 64, 4), np.uint8)
    source[16:48, 20:44] = (60, 40, 90, 255)
    source[13:16, 20:44] = (190, 190, 190, 140)
    source[48:51, 20:44] = (200, 200, 200, 60)
    return source


def figure():
    image = np.full((64, 64, 3), (245, 245, 245), np.uint8)
    image[16:48, 16:48] = (40, 80, 200)
    return image


def test_remove_bg_if_opaque(kernels):
    cut = kernels("/remove-bg", figure())
    assert cut.shape == (64, 64, 4) and cut.dtype == np.uint8
    assert cut[0, 0, 3] == 0 and tuple(cut[32, 32]) == (40, 80, 200, 255)
    already_cut = rim()
    assert np.array_equal(kernels("/remove-bg", already_cut), already_cut)


def test_kmeans(kernels):
    image = np.zeros((32, 32, 3), np.uint8)
    image[:16, :16], image[:16, 16:], image[16:, :16], image[16:, 16:] = (
        (20, 30, 40), (200, 40, 40), (40, 180, 60), (240, 230, 210),
    )
    palette = kernels("/palette-extract", image, colors=4, opaque_only=False)
    assert palette.shape == (4, 3) and palette.dtype == np.uint8
    assert tuple(palette[0]) == (20, 30, 40) and tuple(palette[3]) == (240, 230, 210)
    noisy = np.random.default_rng(3).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    first = kernels("/palette-extract", noisy, colors=8)
    second = kernels("/palette-extract", noisy, colors=8)
    assert first.shape == (8, 3) and np.array_equal(first, second)
    assert (np.diff(first @ np.array([0.299, 0.587, 0.114])) >= 0).all()
    assert kernels("/palette-extract", image, colors=1).shape[0] == 2


def test_resize_refuses_bad_input(kernels):
    image = noise(4, 4, 3)
    for width in (0, 20000):
        failure = kernels("/resize", image, width=width, height=2, status=400)
        assert failure["code"] == "bad_request" and f"{width}x2" in failure["detail"]
    filter_code, filter_result = kernels("/resize", image, width=2, height=2, filter="lanczos3", status=None)
    option_code, option_result = kernels("/resize", image, width=2, height=2, mode="box", status=None)
    if filter_code == 200:
        default = kernels("/resize", image, width=2, height=2, return_png=True)
        assert base64.b64decode(filter_result["image"], validate=True) == default
        if option_code == 200:
            assert base64.b64decode(option_result["image"], validate=True) == default
        else:
            assert option_code == 400 and "mode" in option_result["detail"], option_result
        raise ExpectedRegression(f"Unsupported filter used the default resize; unknown mode returned {option_code}")
    assert filter_code == 400 and "filter" in filter_result["detail"]
    assert option_code == 400 and "unknown" in option_result["detail"].lower() and "mode" in option_result["detail"].lower()


def test_optimize_png_keeps_every_pixel_and_never_grows(kernels):
    flat = np.zeros((64, 64, 4), np.uint8)
    flat[..., :3] = (200, 40, 40)
    flat[16:48, 16:48] = (10, 220, 10, 255)
    flat[:8, :8, 3] = 0
    for image in (flat, noise(48, 48, 4), noise(32, 32, 3), noise(32, 32, 1)):
        encoded = png(image)
        with Image.open(io.BytesIO(encoded)) as reference:
            expected = np.asarray(reference.convert("RGBA"))
        for level in (0, 2, 6):
            output = kernels("/optimize", encoded, level=level, return_png=True)
            assert isinstance(output, bytes) and len(output) <= len(encoded)
            with Image.open(io.BytesIO(output)) as optimized:
                assert np.array_equal(np.asarray(optimized.convert("RGBA")), expected)

    encoded = png(flat)
    assert len(kernels("/optimize", encoded, level=2, return_png=True)) < len(encoded)
    failure = kernels("/optimize", encoded, level=7, status=400)
    assert "level" in failure["detail"]
    assert kernels("/optimize", b"not a png", level=2, status=400)["code"] == "bad_request"


def test_oklab_tone_match_identity_and_foreground_recovery(kernels):
    def match(views, depths, reference, strength=0.8):
        reply = kernels("/tone-match", reference, views=[base64.b64encode(png(view)).decode() for view in views],
                        depths=[base64.b64encode(png(depth)).decode() for depth in depths], strength=strength,
                        status=None)
        assert reply[0] == 200, reply
        return [np.asarray(Image.open(io.BytesIO(base64.b64decode(view, validate=True))).convert("RGB"))
                for view in reply[1]["views"]]

    # A view that already matches its reference comes back unchanged (the identity LUT: R fastest, B slowest).
    rng = np.random.default_rng(7)
    sample = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    depth = np.full((64, 64), 200, np.uint8)
    reference = np.dstack([sample, np.full((64, 64), 255, np.uint8)])
    unchanged, = match([sample], [depth], reference)
    assert int(np.max(np.abs(unchanged.astype(int) - sample.astype(int)))) <= 2

    # A washed-out foreground recovers contrast and chroma while the background (depth == 0) is untouched.
    h, w = 128, 128
    ref = np.zeros((h, w, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    fg = (yy >= 24) & (yy < 104) & (xx >= 24) & (xx < 104)
    ref[fg, 0] = np.clip((xx[fg] - 24) * 3, 15, 240)
    ref[fg, 1] = np.clip((yy[fg] - 24) * 2, 10, 180)
    ref[fg, 2] = np.clip(220 - (xx[fg] - 24) * 2, 20, 220)
    ref[fg, 3] = 255
    bg_color = np.array([128, 128, 128], dtype=np.uint8)
    washed = np.broadcast_to(bg_color, (h, w, 3)).copy()
    washed[fg] = np.round(0.45 * ref[fg, :3].astype(np.float32) + 0.55 * 128.0).astype(np.uint8)
    depth = np.where(fg, 200, 0).astype(np.uint8)

    graded = match([washed, washed.copy()], [depth, depth], ref)
    assert len(graded) == 2
    assert np.array_equal(graded[0][~fg], washed[~fg])
    assert np.array_equal(graded[1][~fg], washed[~fg])
    orig_span = float(np.percentile(washed[fg], 95) - np.percentile(washed[fg], 5))
    new_span = float(np.percentile(graded[0][fg], 95) - np.percentile(graded[0][fg], 5))
    assert new_span > orig_span * 1.35
