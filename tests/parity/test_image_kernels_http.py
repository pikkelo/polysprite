"""CPU image HTTP contracts for upload preservation, cutouts, raster sizes and per-image palettes."""

from __future__ import annotations

import base64
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/plugins/concept"
_SERVER: StudioServer | None = None


def setUpModule() -> None:
    global _SERVER
    _SERVER = StudioServer()


def tearDownModule() -> None:
    global _SERVER
    if _SERVER is not None:
        _SERVER.close()
        _SERVER = None


def png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB").save(buf, "PNG")
    return buf.getvalue()


def on_white(size=96) -> np.ndarray:
    """An opaque sheet: a two-tone figure on a plain light background (the background remover's case)."""
    a = np.full((size, size, 3), 246, np.uint8)
    for y in range(size // 6, size - size // 6):
        for x in range(size // 4, size - size // 4):
            a[y, x] = (40, 40, 60) if (y // 8) % 3 == 0 else (200, min(255, 60 + x), 50 + y // 2)
    return a


def rim(size=96) -> np.ndarray:
    """A cut-out figure with a half-transparent rim."""
    a = np.zeros((size, size, 4), np.uint8)
    q = size // 4
    a[q:3 * q, q + 6:3 * q - 6] = (60, 40, 90, 255)
    a[q - 3:q, q + 6:3 * q - 6] = (190, 190, 190, 140)
    a[q + 10:q + 20, q + 10:q + 30] = (220, 120, 40, 255)
    return a


def decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))


CFGS = [
    {},
    {"enabled": True, "grid_mode": "div4", "outline": "outer"},
    {"grid_mode": "fixed", "target_px": 40, "dither": "bayer-4", "outline": "none"},
    {"enabled": False},
]


class ImageKernelsHttpTest(unittest.TestCase):
    def setUp(self):
        assert _SERVER is not None
        self.srv = _SERVER

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, L + path, body, timeout=120.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def raw(self, path) -> bytes:
        code, _, data = self.srv.raw("GET", L + path)
        self.assertEqual(code, 200, data[:200])
        return data

    # -- concept --------------------------------------------------------------------------------

    def concept_images(self):
        cut = self.call("GET", "/cutout/layers?target=concept")
        return (decode(self.raw("/download/concept?which=concept")),
                decode(base64.b64decode(cut["cutout_b64"])) if cut.get("cutout_b64") else None)

    def test_concept_upload_and_pixel_pass(self):
        for name, image in (("opaque",on_white()),("cut out",rim())):
            for index, cfg in enumerate(CFGS):
                with self.subTest(image=name,cfg=index):
                    self.srv.clean_projects()
                    self.srv.reset_workspace("character")
                    code, _, out = self.srv.multipart(f"{L}/concept/upload", "file", "c.png", png(image))
                    self.assertEqual(code, 200, out)
                    out = self.call("POST", "/concept/postprocess", {"post_cfg":cfg})
                    rendered, cutout = self.concept_images()
                    self.assertEqual(out["size"], [rendered.shape[1],rendered.shape[0]])
                    self.assertTrue((rendered[...,3] > 0).any())
                    current = self.call("GET", "/state")["post_cfg"]
                    for key, value in cfg.items():
                        self.assertEqual(current[key],value)
                    if cfg.get("grid_mode") == "fixed":
                        self.assertEqual(max(rendered.shape[:2]),cfg["target_px"])
                    if cutout is not None:
                        self.assertTrue((cutout[...,3] == 0).any() and (cutout[...,3] > 0).any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
