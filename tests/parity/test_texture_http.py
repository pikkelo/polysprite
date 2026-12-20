"""Texture stamps, density relayout and touch-up paint through the lowpoly plugin."""

from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/lite"
C = "/api/plugins/lowpoly"
# Numbers that serde_json and json.dumps write differently (1e-05 / 0.00001, 1e+16 / 1e16): the
# signature must still match Rust's.
TRICKY = [[0.00001, -0.00003, 0.1234567, 0.05, 0.5, 1], [0.2, 0.30000000000000004, -0.0001, 0.1, -0.75, 2],
          {"pos": [0.0, 0.5, 0.0], "radius": 0.3, "strength": 1.0}]


class TextureHttpTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()
        cls.srv.reset_workspace("character")
        code, _, body = cls.srv.json("POST", f"{C}/mesh/detail-stamps", {"stampz": []})
        if not (code == 400 and isinstance(body, dict) and body.get("unknown") == ["stampz"]):
            cls.srv.close()
            raise AssertionError(f"unexpected stamp validation response ({code} {body})")

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def call(self, method, path, body=None, want=200):
        code, hdrs, data = self.srv.json(method, (L if path == "/state" else C) + path, body)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def upload_mesh(self):
        glb = (self.srv.fixtures_dir / "humanoid.glb").read_bytes()
        self.call("POST", "/mesh/import", {
            "data": base64.b64encode(glb).decode("ascii"), "filename": "humanoid.glb", "decimate": True,
        })

    def outfit_dir(self) -> Path:
        state = self.call("GET", "/state")
        return self.srv.projects_dir / state["project"]["path"] / "variants/default/lowpoly"

    def test_1_stamps_round_trip_through_a_rebuild(self):
        self.upload_mesh()
        out = self.call("POST", "/mesh/detail-stamps", {"variant": "default", "stamps": TRICKY})
        self.assertEqual((out["count"], out["more"], out["less"], out["applied"]), (3, 2, 1, False))
        self.assertEqual(out["stamps"][0][:3], [0.00001, -0.00003, 0.12346])
        self.assertEqual(self.call("GET", "/state")["project"]["active_variant"], "default")
        self.assertTrue((self.outfit_dir() / "detail_stamps.json").is_file())
        # The mesh rebuild records the signature of the stamps it applies.
        self.call("POST", "/mesh/redecimate", {"variant": "default", "max_faces": 800})
        out = self.call("GET", "/mesh/detail-stamps?variant=default")
        self.assertTrue(out["applied"], "the saved and applied signatures match")
        self.assertEqual(out["count"], 3)

        out = self.call("POST", "/mesh/texel-stamps", {"variant": "default", "stamps": TRICKY})
        self.assertEqual((out["applied"], out["density_on"]), (False, False))
        dens = self.call("POST", "/texture/apply-density", {"variant": "default"})
        self.assertEqual(dens["density"]["mode"], "layout")
        out = self.call("GET", "/mesh/texel-stamps?variant=default")
        self.assertEqual((out["applied"], out["density_on"], out["count"]), (True, True, 3))
        # cleared: the file stays while the atlas was laid out with stamps
        out = self.call("POST", "/mesh/texel-stamps", {"variant": "default", "stamps": []})
        self.assertEqual((out["count"], out["applied"], out["density_on"]), (0, False, True))
        self.call("GET", "/mesh/detail-stamps?variant=nope", want=404)

    def test_3_touch_up_paint(self):
        code, _, data = self.srv.json("GET", f"{C}/mesh/paint-base?variant=default")
        self.assertEqual(code, 404, data)
        self.assertIn("Re-bake", data["detail"])
        self.upload_mesh()
        d = self.outfit_dir()
        png = (self.srv.fixtures_dir / "concept.png").read_bytes()
        (d / "paint_base.png").write_bytes(png)
        code, hdrs, body = self.srv.raw("GET", f"{C}/mesh/paint-base?variant=default")
        self.assertEqual((code, hdrs.get("content-type"), body), (200, "image/png", png))
        self.assertIn("no-store", hdrs.get("cache-control", ""))
        (d / "paint_layer.npz").write_bytes(b"stale")
        out = self.call("POST", "/texture/patch", {"variant": "default", "reset": True})
        self.assertEqual(out["variant"], "default")
        self.assertTrue(out["mesh_url"].startswith(f"{C}/asset/variant/uv_mesh.glb?variant=default"))
        self.assertEqual(self.srv.raw("GET", out["mesh_url"])[2][:4], b"glTF")
        self.assertIn("default", self.call("GET", "/state")["project"]["variants"])
        self.assertFalse((d / "paint_layer.npz").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
