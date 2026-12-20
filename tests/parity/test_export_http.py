"""CPU HTTP contracts for export ZIP contents, filenames, writes and native-kernel results."""

from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/plugins/lowpoly"


from test_rig_http import write_project  # noqa: E402


class ExportHttpTest(unittest.TestCase):
    server: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.server = StudioServer()
    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    # -- helpers ---------------------------------------------------------------------------------------

    def call(self, srv, method, path, body=None, want=200):
        code, _, data = srv.json(method, L + path, body)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def stage(self, srv, name, kind, fixture, outfits=("default",)):
        """A project with every mesh of each outfit set to the fixture, loaded."""
        glb = (self.server.fixtures_dir / fixture).read_bytes()
        pdir = srv.projects_dir / name
        data = {"variants": {}, "character": {"character_name": "Kat Hero", "category": "vehicle"}}
        for oid in outfits:
            odir = pdir / "variants" / oid / "lowpoly"
            odir.mkdir(parents=True, exist_ok=True)
            for fname in ("hp_mesh.glb", "base_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
                (odir / fname).write_bytes(glb)
            data["variants"][oid] = {"id": oid, "name": "Default Outfit" if oid == "default" else oid.title()}
        write_project(pdir, kind, data)
        srv.open_project(name)

    def bundle(self, srv, query) -> dict:
        code, hdrs, data = srv.raw("GET", f"{L}/export/bundle?{query}")
        self.assertEqual(code, 200, data[:300])
        self.assertEqual(hdrs.get("content-type"), "application/zip")
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            return {"name": hdrs.get("content-disposition"), "files": {n: zf.read(n) for n in zf.namelist()}}

    def export_bundle(self, setup, query):
        setup(self.server)
        return self.bundle(self.server, query)["files"]

    # -- the Export card --------------------------------------------------------------------------------

    def test_export_card_call_writes_into_the_exports_folder(self):
        srv = self.server
        srv.reset_workspace("character")
        self.stage(srv, "card_exp", "character", "humanoid.glb")
        meta_before = (srv.projects_dir / srv.project()["path"] / "project.json").read_bytes()
        d1 = self.call(srv, "POST", "/export/save?variants=default&engine=godot&atlas=1&height=1.70")
        d2 = self.call(srv, "POST", "/export/save?variants=default&engine=godot&atlas=1&height=1.70")
        self.assertNotEqual(d1["file"], d2["file"], "never over an earlier export")
        for d in (d1, d2):
            self.assertTrue(d["file"].startswith("kat_hero_export_") and d["file"].endswith(".zip"), d)
            zp = srv.exports_dir / d["file"]
            with self.subTest(file=d["file"], field="path"):
                self.assertEqual(d.get("path"), str(zp).replace("\\", "/"))
            with self.subTest(file=d["file"], field="folder"):
                self.assertEqual(d.get("folder"), str(srv.exports_dir).replace("\\", "/"))
            with zipfile.ZipFile(zp) as zf:
                self.assertEqual(zf.namelist(), d["files"])
            self.assertEqual(d["bytes"], zp.stat().st_size)
        self.assertEqual(d1["files"], ["kat_hero_default_outfit.glb", "kat_hero_default_outfit_atlas.png",
                                       "shaders/polysprite_wiggle.gdshader", "CONTENTS.txt"])
        self.assertEqual(meta_before, (srv.projects_dir / srv.project()["path"] / "project.json").read_bytes(), "exporting changes nothing")
        err = self.call(srv, "POST", "/export/save?variants=nope", want=404)
        self.assertEqual(err["code"], "not_found")
        self.assertEqual(self.call(srv, "GET", "/export/formats"), {"formats": []})

    # -- bundle content contracts -------------------------------------------------------------------------------

    def test_character_zips_have_expected_files(self):
        def untextured(srv):
            glb = (self.server.fixtures_dir / "humanoid.glb").read_bytes()
            pdir = srv.projects_dir / "untex_c"
            odir = pdir / "variants" / "default" / "lowpoly"
            odir.mkdir(parents=True, exist_ok=True)
            for fname in ("hp_mesh.glb", "base_mesh.glb"):
                (odir / fname).write_bytes(glb)
            write_project(pdir, "character", {"variants": {"default": {"id": "default", "name": "Default Outfit"}},
                                             "character": {}})
            srv.open_project("untex_c")

        files = self.export_bundle(untextured, "engine=gltf")
        self.assertEqual(list(files), ["character_default_outfit.glb", "CONTENTS.txt"])

        self.export_bundle(lambda srv: self.stage(srv, "baked_c", "character", "humanoid.glb",
                                                    outfits=("default", "armour")),
                             "variants=default,armour&engine=unity&height=1.8")
        files = self.export_bundle(lambda srv: None, "variants=armour&engine=three&atlas=0")
        self.assertEqual(list(files), ["kat_hero_armour.glb", "shaders/polysprite_wiggle_three.js", "CONTENTS.txt"])

    def test_prop_zips_have_expected_files(self):
        def static(srv):
            self.stage(srv, "baked_p", "prop", "prop.glb")

        files = self.export_bundle(static, "rig=static&icons=1&engine=godot")
        self.assertIn("kat_hero.glb", files)
        self.assertTrue([n for n in files if n.startswith("icons/kat_hero_")], list(files))
        self.assertIn(b"Category: Vehicle", files["CONTENTS.txt"])

        files = self.export_bundle(lambda srv: None, "rig=skinned&icons=0&engine=gltf")
        self.assertEqual(list(files), ["kat_hero.glb", "PARTS.txt", "kat_hero_atlas.png", "CONTENTS.txt"])
        self.assertIn(b"- kat_hero.glb: textured \xc2\xb7 skinned", files["CONTENTS.txt"])

        err = self.call(self.server, "POST", "/export/save?rig=bones", want=400)
        self.assertEqual(err.get("field"), "rig")


if __name__ == "__main__":
    unittest.main(verbosity=2)
