"""Mesh downloads, knife validation and rebuilds through the lowpoly plugin."""

from __future__ import annotations

import base64
import struct
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/lite"
C = "/api/plugins/lowpoly"
ASSET = f"{C}/asset/variant"


def glb_counts(data: bytes) -> tuple[int, int]:
    """(vertices, triangles) from a GLB's accessor counts."""
    _, _, _, clen, _ = struct.unpack("<4sIIII", data[:20])
    doc = json.loads(data[20:20 + clen])
    acc = doc["accessors"]
    v = t = 0
    for m in doc["meshes"]:
        for p in m["primitives"]:
            v += acc[p["attributes"]["POSITION"]]["count"]
            t += acc[p["indices"]]["count"] // 3
    return v, t


class MeshHttpTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def setUp(self):
        self.srv.reset_workspace("character")

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, (L if path == "/state" else C) + path, body)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def upload(self, decimate=False, **options):
        glb = (self.srv.fixtures_dir / "humanoid.glb").read_bytes()
        return self.call("POST", "/mesh/import", {
            "data": base64.b64encode(glb).decode("ascii"), "filename": "humanoid.glb",
            "decimate": decimate, "max_faces": 3000, **options,
        })

    def variant(self):
        state = self.call("GET", "/state")
        return state["project"]["data"]["variants"]["default"], state

    # -- downloads: the viewer and the download buttons (outfits_viewport.js, mesh_knife.js) ----------

    def test_mesh_files(self):
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[0], 404, "no mesh yet")
        self.upload()
        code, hdrs, data = self.srv.raw("GET", f"{ASSET}/base_mesh.glb?variant=default")
        self.assertEqual(code, 200)
        self.assertEqual(data[:4], b"glTF")
        self.assertEqual(hdrs["content-type"], "model/gltf-binary")
        self.assertIn('filename="default_base_mesh.glb"', hdrs["content-disposition"])
        self.assertIn("no-store", hdrs["cache-control"])
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/hp_mesh.glb")[0], 200)
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/textured_mesh.glb")[0], 404)
        code, _, body = self.srv.json("GET", f"{ASSET}/base_mesh.glb?variant=nope")
        self.assertEqual((code, body.get("code")), (404, "not_found"))
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/nonexistent.glb")[0], 404)
        self.assertEqual(self.srv.raw("GET", f"{C}/mesh/detail-stamps")[0], 200)

    # -- knife: the Cut tool (mesh_knife.js, parts_cuts.js) and the agent tools ------------------------

    def test_knife_on_an_imported_mesh(self):
        self.upload()
        self.assertEqual(self.call("GET", "/mesh/knife-state?variant=default"), {"knife_applied": -1, "cuts": []})
        self.assertEqual(self.call("POST", "/mesh/knife-cut", {"cuts": []}, 400)["detail"],
                         "Draw at least one knife line first.")
        self.assertEqual(self.call("POST", "/mesh/knife-undo", {}, 400)["detail"], "No applied knife cuts on this outfit.")
        bad = self.call("POST", "/mesh/knife-cut", {"cuts": [{"eye": [0, 0]}]}, 400)
        self.assertIn("knife cut", bad["detail"])
        # An imported mesh needs a saved shape source before it can be re-carved.
        err = self.call("POST", "/mesh/knife-reset", {"max_faces": 2000}, 400)
        self.assertIn("Make Solid", err["detail"])
        cut = {"eye": [0, 1, 2], "r0": [0.1, 0, -1], "r1": [-0.1, 0, -1], "dmin": 0.5, "dmax": 3}
        err = self.call("POST", "/mesh/knife-cut", {"cuts": [cut]}, 400)
        self.assertIn("Make Solid", err["detail"])

    def test_mesh_touchups_keep_paint_and_use_one_undo_unit(self):
        from test_outfits_http import png_rgba

        self.upload()
        self.call("POST", "/mesh/save-edits", {"positions_b64": "AA=="}, 400)
        out = self.call("POST", "/mesh/save-edits", {
            "texture_png_b64": base64.b64encode(png_rgba(32, 32, (70, 80, 90, 255))).decode(),
        })
        self.assertEqual(out["file"], "textured_mesh.glb")
        self.assertEqual(self.srv.raw("GET", out["mesh_url"])[0], 200)
        self.assertEqual(self.srv.json("POST", "/api/lite/undo", {})[0], 200)
        self.assertEqual(self.srv.raw("GET", out["mesh_url"])[0], 404)

        detail = self.call("POST", "/mesh/detail-regions", {"named": {"head": 0.8, "hands": 0.5}})["detail"]
        self.assertEqual((detail["stamps"], detail["strokes"]), (4, 2), detail)
        explicit = {"pos": [0, 0.5, 0], "radius": 0.2, "strength": -0.6, "stroke": 0}
        detail = self.call("POST", "/mesh/detail-regions", {"mode": "append", "regions": [explicit]})["detail"]
        self.assertEqual((detail["strokes"], detail["less"]), (3, 1), detail)
        self.assertEqual(self.call("POST", "/mesh/detail-regions", {"mode": "clear"})["detail"]["stamps"], 0)

    # -- Rebuild at Tri Count (mesh_knife.js redecimateMesh, touchup_dock.js) --------------------------

    def outfit_dir(self) -> Path:
        return next(self.srv.projects_dir.rglob("variants/default/lowpoly/hp_mesh.glb")).parent

    def test_redecimate(self):
        self.assertTrue(self.call("POST", "/mesh/redecimate", {"max_faces": 1000}, 400)["detail"]
                        .startswith("No base mesh"))
        self.upload(decimate=False)
        hp = self.srv.raw("GET", f"{ASSET}/hp_mesh.glb")[2]
        _, hp_tris = glb_counts(hp)
        target = max(100, hp_tris // 3)
        out = self.call("POST", "/mesh/redecimate", {"max_faces": target, "variant": "default"})
        self.assertEqual(out["max_faces"], target)
        self.assertTrue(out["mesh_url"].startswith(f"{ASSET}/base_mesh.glb?variant=default"))
        self.assertEqual(out["variant"], "default")
        game_mesh = self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[2]
        v, t = glb_counts(game_mesh)
        self.assertLessEqual(t, target)
        self.assertLess(t, hp_tris)
        o, st = self.variant()
        self.assertEqual(st["project"]["active_variant"], "default")
        self.assertEqual((o["mesh_metrics"]["vertices"], o["mesh_metrics"]["triangles"]), (v, t))
        self.assertEqual(o["mesh_stats"]["faces"], t)
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/hp_mesh.glb")[2], hp, "the base mesh is kept")

        # An unreadable sculpt layer leaves the rebuilt mesh byte-identical.
        (self.outfit_dir() / "sculpt_layer.npz").write_bytes(b"not a layer")
        self.call("POST", "/mesh/redecimate", {"max_faces": target})
        again = self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[2]
        self.assertEqual(again, game_mesh, "byte for byte")

    def test_redecimate_with_detail_stamps(self):
        self.upload(decimate=False)
        stamp = {"pos": [0, 1.0, 0], "radius": 0.3, "strength": 1.0}
        code, _, d = self.srv.json("POST", f"{C}/mesh/detail-stamps", {"stamps": [stamp], "variant": "default"})
        self.assertEqual(code, 200, d)
        self.assertEqual(self.call("GET", "/mesh/detail-stamps")["count"], 1)
        out = self.call("POST", "/mesh/redecimate", {"max_faces": 600})
        self.assertEqual(out["max_faces"], 600)
        _, _, lp = self.srv.raw("GET", f"{ASSET}/base_mesh.glb")
        self.assertLessEqual(glb_counts(lp)[1], 600)
        self.assertTrue(self.call("GET", "/mesh/detail-stamps")["applied"])

    def test_fit_to_height_preserves_keep_size_and_mesh_bytes(self):
        self.upload(keep_size=True)
        original = self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[2]
        self.assertEqual(original[:4], b"glTF")
        out = self.call("POST", "/mesh/align", {"target_height": 0.1})
        self.assertEqual(out["align_metrics"], {"kept_size": True})
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[2], original)

    def test_malformed_import_leaves_the_previous_shape(self):
        self.upload()
        hp = self.srv.raw("GET", f"{ASSET}/hp_mesh.glb")[2]
        lp = self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[2]
        err = self.call("POST", "/mesh/import", {"data": base64.b64encode(b"bad-model").decode("ascii")}, 400)
        self.assertIn("Use a .glb file", err["detail"])
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/hp_mesh.glb")[2], hp)
        self.assertEqual(self.srv.raw("GET", f"{ASSET}/base_mesh.glb")[2], lp)

if __name__ == "__main__":
    unittest.main(verbosity=2)
