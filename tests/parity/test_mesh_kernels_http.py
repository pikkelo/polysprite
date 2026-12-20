"""Mesh operations over HTTP: stamps and layer carry, fitting, prop alignment and cut suggestions on CPU kernels.

Runs offline against the sandbox Studio Kernel and Character plugin.
"""

from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/plugins/lowpoly"
STAMPS = [{"pos": [0.0, 1.2, 0.0], "radius": 0.25, "strength": 1.0}]
TEXEL = [{"pos": [0.0, 0.6, 0.0], "radius": 0.3, "strength": -1.0}]

_SERVER: StudioServer | None = None


def setUpModule() -> None:
    global _SERVER
    _SERVER = StudioServer()
    unittest.addModuleCleanup(_SERVER.close)


class MeshKernelsParity(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = _SERVER

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, L + path, body, timeout=180.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data


    def odir(self) -> Path:
        project = self.srv.project()
        return self.srv.projects_dir / project["path"] / "variants" / "default" / "lowpoly"

    def variant(self) -> dict:
        return self.srv.project()["data"]["variants"]["default"]

    def upload(self, name):
        glb = (self.srv.fixtures_dir / name).read_bytes()
        self.call("POST", "/mesh/import", {
            "filename": name, "data": base64.b64encode(glb).decode("ascii"),
            "decimate": False, "max_faces": 3000,
        })

    def layers(self, d: Path):
        """Stamps (through their routes), a sculpt layer and a deleted-parts layer (as files)."""
        self.call("POST", "/mesh/detail-stamps", {"stamps": STAMPS, "variant": "default"})
        self.call("POST", "/mesh/texel-stamps", {"stamps": TEXEL, "variant": "default"})
        rng = np.random.default_rng(7)
        pts = (rng.random((64, 3)) * [0.6, 1.8, 0.4] - [0.3, 0.0, 0.2]).astype(np.float32)
        disp = np.zeros_like(pts)
        disp[:, 2] = 0.02
        nrm = np.zeros_like(pts)
        nrm[:, 2] = 1.0
        np.savez(d / "sculpt_layer.npz", version=np.array(1, np.int32), pos=pts, disp=disp, nrm=nrm,
                 cur_base=pts, cur_disp=disp)
        np.savez(d / "removed_parts.npz", points=np.array([[5.0, 5.0, 5.0]], np.float32))

    def test_rebuild_with_stamps_and_layers(self):
        self.srv.reset_workspace("character")
        self.upload("humanoid.glb")
        directory = self.odir()
        self.layers(directory)
        self.call("POST", "/mesh/redecimate", {"max_faces": 900, "variant": "default"})
        self.assertTrue(json.loads((directory / "detail_applied.json").read_text(encoding="utf-8"))["applied"])
        self.assertTrue(self.variant()["sculpted"], "the sculpt layer was carried onto the new mesh")
        self.assertTrue(self.call("GET", "/mesh/detail-stamps")["applied"])

    def test_fit_to_height(self):
        self.srv.reset_workspace("character")
        self.upload("humanoid.glb")
        self.layers(self.odir())
        result = self.call("POST", "/mesh/align", {"variant": "default", "target_height": 1.5})
        self.assertTrue(result["align_metrics"])
        self.assertEqual(self.variant()["align_metrics"], result["align_metrics"])

    def test_front_and_size(self):
        self.srv.reset_workspace("prop")
        self.upload("prop.glb")
        directory = self.odir()
        self.layers(directory)
        icon = directory / "icons" / "icon_64.png"
        icon.parent.mkdir(exist_ok=True)
        icon.write_bytes(b"stale")
        self.call("POST", "/props/align", {"variant": "default", "rotate_quarter": 1, "size_dim": "height", "size_m": 2.0})
        result = self.call("POST", "/props/align", {"variant": "default", "rotate_quarter": 3, "flip": True})
        self.assertFalse(icon.exists(), "stale icons dropped")
        metrics = self.variant()["align_metrics"]
        self.assertEqual((metrics["quarter_turns"], metrics["flip"]), (0, True))
        self.assertEqual(metrics, result["align_metrics"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
