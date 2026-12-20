"""Texture-density HTTP contracts for reprojection, remapping and source restoration."""

from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stand_in_worker import painted_view  # noqa: E402
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/lite"
C = "/api/plugins/lowpoly"
DENSITY = "/texture/apply-density"
VIEW_RES = 256
STAMPS = [[0.0, 1.42, 0.05, 0.25, 1.0, 1.0], [0.1, 0.4, 0.0, 0.2, -1.0, 2.0]]
PROP_STAMPS = [[0.36, 0.18, 0.4, 0.2, 1.0, 1.0]]


class TextureDensityPort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()
        cls.addClassCleanup(cls.srv.close)

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, path, body, timeout=300.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def density(self, *, want=200):
        return self.call("POST", C + DENSITY, {"variant": "default"}, want=want)

    def snapshot(self, directory):
        return {file.relative_to(directory): file.read_bytes() for file in directory.rglob("*") if file.is_file()}

    def stage(self, *, kind="character", fixture="humanoid.glb", views=False, raw=True,
              final=True, hp=True, seen=True, stamps=STAMPS):
        self.srv.reset_workspace(kind)
        glb = (self.srv.fixtures_dir / fixture).read_bytes()
        self.call("POST", C + "/mesh/import", {
            "data": base64.b64encode(glb).decode("ascii"), "filename": fixture, "decimate": False,
            "keep_size": True,
        })
        project = self.call("GET", L + "/state")["project"]
        directory = self.srv.projects_dir / project["path"] / "variants/default/lowpoly"
        glb = (directory / "hp_mesh.glb").read_bytes()
        if not hp:
            (directory / "hp_mesh.glb").unlink()
        if raw:
            (directory / "baked_raw.glb").write_bytes(glb)
        if final:
            (directory / "textured_mesh.glb").write_bytes(glb)
        if seen:
            mask = Image.new("L", (64, 64), 255)
            mask.paste(128, (0, 0, 64, 21))
            mask.paste(192, (0, 21, 32, 32))
            mask.paste(0, (0, 62, 64, 64))
            mask.save(directory / "bake_seen.png")
        if views:
            # Saved painted views supply the offline inputs.
            manifest = []
            (directory / "views/painted").mkdir(parents=True)
            for index in range(6):
                file = f"views/painted/view_{index}.png"
                painted_view(VIEW_RES, index).save(directory / file)
                manifest.append({"file": file})
            (directory / "mv_views.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.call("POST", C + "/mesh/texel-stamps", {"variant": "default", "stamps": stamps})
        return directory

    def test_a_character_reprojected_from_its_views(self):
        directory = self.stage(views=True)
        before = (directory / "base_mesh.glb").read_bytes()
        self.assertEqual(self.density()["density"]["mode"], "reproject")
        self.assertNotEqual((directory / "uv_mesh.glb").read_bytes(), before, "a new layout")

    def test_a_prop_remapped_twice_then_restored(self):
        directory = self.stage(kind="prop", fixture="prop.glb", hp=False, stamps=PROP_STAMPS)
        self.call("POST", C + "/texture/cfg", {"variant": "default", "tex_cfg": {"tex_size": 128}})
        first_raw = (directory / "baked_raw.glb").read_bytes()
        first_seen = (directory / "bake_seen.png").read_bytes()
        self.assertEqual([self.density()["density"]["mode"] for _ in range(2)], ["remap", "remap"])
        self.assertEqual((directory / "baked_raw_src.glb").read_bytes(), first_raw, "the first bake is kept")
        self.assertEqual((directory / "bake_seen_src.png").read_bytes(), first_seen)

        self.density()
        self.call("POST", C + "/mesh/texel-stamps", {"variant": "default", "stamps": []})
        self.assertEqual(self.density()["density"]["mode"], "restore")
        self.assertFalse((directory / "baked_raw_src.glb").exists())
        self.assertEqual((directory / "baked_raw.glb").read_bytes(), first_raw)
        self.assertEqual((directory / "bake_seen.png").read_bytes(), first_seen)

    def test_an_untextured_character_gets_the_new_layout_and_keeps_its_rig_request(self):
        directory = self.stage(raw=False, final=False, seen=False)
        # A prior rig without a binding stays pending when a CPU rebuild cannot finish.
        rig_meta = {"preset": "mixamo", "animations": False}
        (directory / "rig.json").write_text(json.dumps(rig_meta), encoding="utf-8")
        result = self.density()
        self.assertEqual(result["density"]["mode"], "layout")
        self.assertTrue(result["mesh_url"].startswith(f"{C}/asset/variant/uv_mesh.glb?"))
        data = json.loads((directory.parents[2] / "project.json").read_text(encoding="utf-8"))["data"]
        self.assertTrue(data["variants"]["default"]["rerig_pending"])
        self.assertEqual(json.loads((directory / "rig.json").read_text(encoding="utf-8")), rig_meta)

    def test_a_failed_reprojection_rolls_back_the_new_layout(self):
        directory = self.stage(views=True)
        (directory / "views/painted/view_0.png").write_bytes(b"malformed painted view")
        before = self.snapshot(directory)
        data = self.density(want=400)
        self.assertIn("image", str(data).lower())
        self.assertEqual(self.snapshot(directory), before)

    def test_one_undo_restores_the_finished_texture_after_an_unwrap(self):
        directory = self.stage()
        finished = (directory / "textured_mesh.glb").read_bytes()
        self.call("POST", C + "/uv/unwrap", {"variant": "default"})
        self.assertFalse((directory / "textured_mesh.glb").exists())
        self.call("POST", L + "/undo", {})
        self.assertEqual((directory / "textured_mesh.glb").read_bytes(), finished)

    def test_refusals(self):
        directory = self.stage(raw=False, seen=False)
        before = self.snapshot(directory)
        self.assertIn("would lose it", self.density(want=409)["detail"])
        self.assertEqual(self.snapshot(directory), before)
        self.srv.reset_workspace()
        data = self.call("POST", C + DENSITY, {}, want=400)
        self.assertEqual(data["detail"], "Build the low-poly mesh first (2 Mesh).")
        data = self.call("POST", C + DENSITY, {"variant": "nope"}, want=404)
        self.assertEqual(data["detail"], "Outfit not found.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
