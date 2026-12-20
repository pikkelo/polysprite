"""CPU HTTP contracts for props actions, persisted parts, icons and files."""

from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402
from test_rig_http import exported_clips, import_fixture, outfit_files, stage  # noqa: E402
from bundled_plugins import textured_box_glb  # noqa: E402


ROLES = ["root", "none", "wheel", "track", "turret", "barrel", "lid", "door", "rotor", "antenna", "generic"]
AXIS_PRESETS = ["yaw", "pitch", "roll", "spin_auto", "hinge_auto", "fixed", "custom"]
CLIP_IDS = ["idle", "drive", "turret_sweep", "fire", "open_close", "spin", "wave"]
EXPORT_MODES = ["skinned", "nodes", "static"]
L = "/api/plugins/lowpoly"


class PropsHttpTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()
        code, _, body = cls.srv.json("GET", f"{L}/props/parts/txt?mode=fbx")
        if not (code == 400 and isinstance(body, dict) and body.get("code") == "bad_request"):
            cls.srv.close()
            raise AssertionError(f"props aren't served by the app layer in this exe ({code} {body})")

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def setUp(self):
        self.srv.reset_workspace("prop")

    def call(self, method, path, body=None, want=200, timeout=90.0):
        code, _, data = self.srv.json(method, L + path, body, timeout=timeout)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def upload_mesh(self, name="prop.glb"):
        import_fixture(self.srv, name)

    def test_without_a_mesh(self):
        d = self.call("POST", "/props/parts/detect", {}, want=400)
        self.assertEqual(d["detail"], "Make the 3D mesh first, then find parts.")
        self.assertEqual(d["code"], "bad_request")
        self.call("POST", "/props/align", {"rotate_quarter": 1}, want=400)
        self.call("POST", "/props/icons", {}, want=400)
        st = self.call("GET", "/props/parts")
        self.assertFalse(st["has_mesh"])
        self.assertFalse(st["has_parts"])

    def test_parts_as_the_ui_uses_them(self):
        self.upload_mesh()
        # the Python lists match the Rust ones the UI picks from
        st = self.call("GET", "/props/parts?variant=default")
        self.assertEqual([r["id"] for r in st["roles"]], list(ROLES))
        self.assertEqual(st["axis_presets"], list(AXIS_PRESETS))
        self.assertEqual([c["id"] for c in st["clip_library"]], list(CLIP_IDS))
        self.assertEqual(st["export_modes"], list(EXPORT_MODES))

        # Find Parts with no options (as an agent calls it): a cart and four wheels, all Still
        d = self.call("POST", "/props/parts/detect", {})
        parts = d["parts_state"]["parts"]
        self.assertEqual(len(parts), 5, parts)
        root = d["parts_state"]["root"]
        self.assertEqual({p["role"] for p in parts if p["id"] != root}, {"none"})
        self.assertIn("mesh_url", d["parts_state"])

        # refused instead of dropped
        self.assertIn("Unknown clip", self.call("POST", "/props/parts", {"clips": ["dance"]}, want=400)["detail"])
        self.call("POST", "/props/parts", {"parts": [{"id": parts[1]["id"], "pivott": [0, 0, 0]}]}, want=400)
        self.call("POST", "/props/parts/detect", {"band_frac": 2}, want=400)

        # a pending pivot (Apply), then a role, as touchup_dock.js / parts_cuts.js send them
        wheel = parts[1]["id"]
        d = self.call("POST", "/props/parts", {"variant": "default", "parts": [{"id": wheel, "pivot": [0.1, 0.2, 0.3]}]})
        p = next(x for x in d["parts_state"]["parts"] if x["id"] == wheel)
        self.assertEqual(p["pivot"], [0.1, 0.2, 0.3])
        d = self.call("POST", "/props/parts", {"parts": [{"id": wheel, "role": "wheel"}]})
        self.assertEqual(next(x for x in d["parts_state"]["parts"] if x["id"] == wheel)["role"], "wheel")
        # unknown parts are refused
        self.call("POST", "/props/parts", {"parts": [{"id": "zz9"}]}, want=400)

        # merge, split back, bake with clips
        a, b = parts[1]["id"], parts[2]["id"]
        d = self.call("POST", "/props/parts/merge", {"ids": [a, b], "into": a})
        self.assertEqual(len(d["parts_state"]["parts"]), 4)
        self.assertEqual(d["parts_state"]["selected"], a)
        d = self.call("POST", "/props/parts/split", {"id": a})
        self.assertEqual(len(d["parts_state"]["parts"]), 5)
        d = self.call("POST", "/props/parts/bake", {"clips": ["idle", "drive"], "toon": False})
        self.assertEqual(d["parts_state"]["clips"], ["idle", "drive"])
        self.assertEqual(self.srv.project()["data"]["variants"]["default"]["rig_info"]["preset"], "prop_parts")

        code, hdrs, txt = self.srv.raw("GET", f"{L}/props/parts/txt?mode=nodes")
        self.assertEqual(code, 200)
        self.assertIn("text/plain", hdrs.get("content-type", hdrs.get("Content-Type", "")))
        self.assertGreater(len(txt), 10)
        code, _, txt = self.srv.raw("GET", f"{L}/props/parts/txt?mode=static")
        self.assertEqual((code, txt), (200, b"Static export: no parts.\n"))

        sug = self.call("GET", "/props/parts/suggest-cuts?variant=default")
        self.assertEqual(sug["pieces_now"], 5)
        self.call("GET", "/props/parts/suggest-cuts?variant=nope", want=404)

    def test_cut_suggestions_count_a_mesh_with_uv_seams_as_one_piece(self):
        # The box has four separate vertices per side so every shared edge has a UV seam.
        mesh = textured_box_glb()
        self.call("POST", "/mesh/import", {"data": base64.b64encode(mesh).decode(),
                                           "filename": "seams.glb", "decimate": False})
        suggestions = self.call("GET", "/props/parts/suggest-cuts")
        self.assertEqual(suggestions["pieces_now"], 1, suggestions)
        self.assertFalse(suggestions["can_carve"])
        refusal = self.call("POST", "/props/parts/apply-suggested-cuts", {}, want=400)
        self.assertEqual(refusal["detail"], suggestions["carve_note"])

    def test_front_and_size(self):
        self.upload_mesh()
        st = self.call("POST", "/props/align", {"variant": "default", "preset": "car"})
        dims = st["align_metrics"]
        self.assertAlmostEqual(dims["dims_m"]["length"], 4.2, delta=0.01)
        self.call("POST", "/props/align", {"size_dim": "depth", "size_m": 2}, want=400)
        self.call("POST", "/props/align", {"preset": "boat"}, want=400)
        self.call("POST", "/props/align", {"rotate_quarter": -7}, want=200)
        turned = self.call("POST", "/props/align", {})["align_metrics"]
        again = self.call("POST", "/props/align", {})["align_metrics"]
        self.assertEqual(turned["quarter_turns"], again["quarter_turns"])
        for axis in ("width", "length", "height"):
            self.assertAlmostEqual(turned["dims_m"][axis], again["dims_m"][axis], delta=1e-5)

    def test_icons(self):
        self.upload_mesh()
        self.call("POST", "/props/icons", {"sizes": [24]}, want=400)
        self.call("POST", "/props/icons", {"outline": "thick"}, want=400)
        st = self.call("POST", "/props/icons", {"variant": "default", "outline": "outer", "shading": "soft", "yaw": 45})
        self.assertEqual(sorted(i["size"] for i in st["icons"]), [16, 32, 64, 128])
        url = st["prop_icons"][0]["url"]
        code, hdrs, png = self.srv.raw("GET", url)
        self.assertEqual(code, 200)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertIn("no-store", h.get("cache-control", ""))
        code, hdrs, _ = self.srv.raw("GET", url + "&download=1")
        h = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(code, 200)
        self.assertIn("_icon_", h.get("content-disposition", ""))
        self.assertEqual(self.srv.json("GET", f"{L}/props/icons/33.png")[0], 400)
        self.assertEqual(self.srv.json("GET", f"{L}/props/icons/32.png?variant=..%2Fx")[0], 400)


class PropsPersistenceHttpTest(unittest.TestCase):
    """Explicit CPU HTTP contracts for saved parts, baked clips and palette-snapped icons."""

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def call(self, method, path, body=None):
        code, _, out = self.srv.json(method, L + path, body, timeout=120.0)
        self.assertEqual(code, 200, out)
        return out

    def test_saved_parts_keep_pivots_roles_clips_and_baked_mesh(self):
        stage(self.srv, "props_flow", self.srv.fixtures_dir / "prop.glb", kind="prop")
        detected = self.call("POST", "/props/parts/detect", {"guess_roles": False})["parts_state"]
        root = detected["root"]
        movable = next(p["id"] for p in detected["parts"] if p["id"] != root)
        self.call("POST", "/props/parts", {"parts": [{"id": movable, "pivot": [0.1, 0.2, 0.3], "role": "wheel"}],
                                            "bake": False})
        baked = self.call("POST", "/props/parts/bake", {"clips": ["idle", "drive"], "toon": False})
        self.assertEqual(baked["parts_state"]["clips"], ["idle", "drive"])
        before = self.call("GET", "/props/parts")
        before_files = outfit_files(self.srv)
        self.assertTrue(before_files["rigged_mesh.glb"].startswith(b"glTF"))
        self.assertIn("parts.json", before_files)
        self.srv.reopen()
        restored = self.call("GET", "/props/parts")
        self.assertEqual(restored["parts"], before["parts"])
        self.assertEqual(restored["clips"], before["clips"])
        restored_files = outfit_files(self.srv)
        self.assertEqual(restored_files["parts.json"], before_files["parts.json"])
        self.assertEqual(restored_files["rigged_mesh.glb"], before_files["rigged_mesh.glb"])
        status, _, summary = self.srv.json("GET", "/api/lite/library/info?project=props_flow")
        self.assertEqual(status, 200, summary)
        mesh = next(asset for asset in summary["assets"] if asset["id"] == "variant:default/mesh")
        self.assertEqual(mesh["rel_path"], "variants/default/lowpoly/rigged_mesh.glb")
        self.assertEqual(mesh["meta"]["category"], "other")
        picked = next(p for p in restored["parts"] if p["id"] == movable)
        self.assertEqual(picked["pivot"], [0.1, 0.2, 0.3])
        self.assertEqual(picked["role"], "wheel")

    def test_a_role_adds_the_clips_that_fit_once(self):
        stage(self.srv, "props_roles", self.srv.fixtures_dir / "prop.glb", kind="prop")
        detected = self.call("POST", "/props/parts/detect", {"guess_roles": False})["parts_state"]
        self.assertEqual(detected["clips"], ["idle", "spin"])
        lid, other = [p["id"] for p in detected["parts"] if p["id"] != detected["root"]][:2]
        names = lambda: sorted(c["name"] for c in self.call("GET", "/clips")["clips"])
        give = lambda part, role, **args: self.call(
            "POST", "/props/parts", {"parts": [{"id": part, "role": role}], **args})["parts_state"]["clips"]
        self.assertEqual(give(lid, "lid"), ["idle", "open_close", "spin"])
        self.assertEqual(names(), ["Close", "Idle", "Open", "Spin"])
        opened = self.call("POST", "/clips/preset", {"preset_id": "open_close"})["clip"]
        self.assertEqual(opened["id"], "open")
        self.assertEqual(names(), ["Close", "Idle", "Open", "Spin"])
        # clips the user chose stay theirs
        self.call("POST", "/props/parts", {"clips": ["idle"]})
        self.assertEqual(give(other, "door"), ["idle"])
        self.assertEqual(give(other, "wheel"), ["idle", "drive"])
        self.assertEqual(give(other, "antenna", clips=["spin"]), ["spin"])

    def test_both_rigs_export_the_ticked_clips_by_name(self):
        stage(self.srv, "props_ticks", self.srv.fixtures_dir / "prop.glb", kind="prop")
        detected = self.call("POST", "/props/parts/detect", {"guess_roles": False})["parts_state"]
        lid = next(p for p in detected["parts"] if p["id"] != detected["root"])
        self.call("POST", "/props/parts", {"parts": [{"id": lid["id"], "role": "lid"}]})
        turn = {"joints": {lid["name"]: {"r": [[0, 0, 0, 1], [0, 0.1, 0, 0.995]]}}}
        self.assertEqual(self.call("POST", "/clips", {"clip": {"name": "Open", **turn}})["clip"]["name"], "Open 2")
        self.call("POST", "/clips/spin/settings", {"export": False})
        self.assertEqual(self.call("POST", "/clips/close/rename", {"name": "Open"})["clip"]["name"], "Open 3")
        for rig in ("skinned", "nodes"):
            with self.subTest(rig=rig):
                names, texts = exported_clips(self.srv, rig=rig)
                self.assertEqual(names, ["Idle", "Open", "Open 2", "Open 3"])
                line = next(line for line in texts["PARTS.txt"].splitlines() if line.startswith("Clips: "))
                self.assertEqual(sorted(line[7:].split(", ")), names)
                self.assertEqual(exported_clips(self.srv, rig=rig, animations=False)[0], [])

    def test_icons_use_the_outfit_palette_and_preserve_requested_sizes(self):
        four = {"source": "saved", "origin": {"kind": "mine", "id": "abcd1234"}, "name": "Four",
                "ramps": [{"name": "A", "colors": ["#f0e6d2", "#b4bec8", "#5a6e82", "#1e2832"]}]}
        stage(self.srv, "props_palette", self.srv.fixtures_dir / "prop.glb", kind="prop", paint_palette=four,
              post_cfg={"outline_color": "custom", "outline_hex": "#3050a0", "outline_darken": 0.3})
        out = self.call("POST", "/props/icons", {"shading": "toon"})
        self.assertEqual(sorted(i["size"] for i in out["icons"]), [16, 32, 64, 128])
        files = outfit_files(self.srv)
        meta = json.loads(files["icons/icons.json"])
        self.assertEqual(meta["palette_colors"], 4)
        for size in (16, 32, 64, 128):
            self.assertTrue(files[f"icons/icon_{size}.png"].startswith(b"\x89PNG\r\n\x1a\n"))
        out = self.call("POST", "/props/icons", {"sizes": [32], "palette": False})
        self.assertEqual(out["icons_requested"], [32])
        self.assertEqual(sorted(i["size"] for i in out["icons"]), [16, 32, 64, 128])


if __name__ == "__main__":
    unittest.main(verbosity=2)
