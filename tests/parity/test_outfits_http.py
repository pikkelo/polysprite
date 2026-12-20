"""2D plugin HTTP contracts in an isolated studio server."""

from __future__ import annotations

import base64
import struct
import sys
import unittest
import zlib
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

L = "/api/plugins/lowpoly"
C = "/api/plugins/concept"

def install_handoff_fixture(server):
    root = server.data_dir / "plugins-dev" / "wardrobe-fixture"
    root.mkdir(parents=True)
    (root / "plugin.toml").write_text(
        'api = "1"\nname = "wardrobe-fixture"\nversion = "0.1.0"\ndefault = "on"\n'
        'main = "plugin.js"\npermissions = ["projects"]\n',
        encoding="utf-8",
    )
    (root / "plugin.js").write_text("""
definePlugin({ actions: { "wardrobe_fixture.handoff": {
  http: "POST /handoff", title: "Attach a fixture", effect: "project", undo: "snapshot",
  async run(ctx, args) {
    const decode = value => ctx.blobs.create(Uint8Array.from(atob(value), c => c.charCodeAt(0)));
    return ctx.call("handoff.outfit", {
      name: args.name, select: false, tpose_image: decode(args.image), mesh_glb: decode(args.mesh),
    });
  },
} } });
""", encoding="utf-8")


def png_rgba(w: int, h: int, px=(10, 20, 30, 40), *, damaged=False) -> bytes:
    raw = b"".join(b"\x00" + bytes(px) * w for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", b"damaged" if damaged else zlib.compress(raw)) + chunk(b"IEND", b""))


class OutfitsHttpTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer(extra_env={"POLYSPRITE_DEV": "1"}, prepare=install_handoff_fixture)
        cls.srv.json("POST", "/api/lite/plugins/enable", {"name": "wardrobe-fixture"})
        cls.srv.reset_workspace("character")
        code, _, body = cls.srv.json("POST", f"{L}/variants/update", {})
        if not (code == 400 and isinstance(body, dict) and body.get("code") == "bad_request"):
            cls.srv.close()
            raise RuntimeError(f"The lowpoly plugin actions did not load ({code} {body})")

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def setUp(self):
        self.srv.reset_workspace("character")

    def call(self, method, path, body=None, want=200):
        code, hdrs, data = self.srv.json(method, L + path, body)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def call_concept(self, method, path, body=None, want=200):
        code, hdrs, data = self.srv.json(method, C + path, body)
        self.assertEqual(code, want, f"{method} {C}{path}: {data}")
        return data

    def state(self):
        return self.call("GET", "/editor/state")

    # -- outfits (app/ui/js/app/outfits_viewport.js) ------------------------------------------------

    def test_outfit_flow_as_the_ui_does_it(self):
        st = self.call("POST", "/variants/create", {"name": "Outfit 2", "outfit_prompt": "", "outfit_negative": ""})
        oid = st["active_variant"]
        self.assertEqual(oid, "outfit_2")
        self.assertTrue(self.srv.projects_dir.is_dir())
        st = self.call("POST", "/variants/update", {"variant": oid, "name": "Red Cape",
                                                   "outfit_prompt": " red cape ", "outfit_negative": ""})
        o = {x["id"]: x for x in st["variants"]}[oid]
        self.assertEqual((o["name"], o["outfit_prompt"]), ("Red Cape", "red cape"))
        self.assertTrue(st["project"]["exists"])

        code, _, st = self.srv.json("POST", f"{L}/variants/select", {"variant": "default"})
        self.assertEqual(code, 200, st)
        self.assertEqual(st["active_variant"], "default")
        self.assertEqual(self.call("POST", "/variants/select", {"variant": "nope"}, 404)["code"], "not_found")

        self.call("POST", "/variants/select", {"variant": oid})
        odirs = list(self.srv.projects_dir.rglob(f"variants/{oid}"))
        self.assertTrue(odirs, "the outfit folder was persisted")
        st = self.call("DELETE", f"/variants/{oid}")
        self.assertEqual(st["active_variant"], "default")
        self.assertNotIn(oid, [x["id"] for x in st["variants"]])
        self.assertFalse(any(p.exists() for p in odirs), "its folder went with it")
        self.assertEqual(self.call("DELETE", f"/variants/{oid}", want=404)["code"], "not_found")
        self.assertIn("can't be deleted", self.call("DELETE", "/variants/default", want=400)["detail"])
        self.call("POST", "/variants/create", {"name": "   "}, 400)

    def test_named_handoff_keeps_current_outfit_and_restores_both_assets_on_undo(self):
        st = self.call("POST", "/variants/create", {"name": "Winter Coat"})
        vid = st["active_variant"]
        self.call("POST", "/variants/select", {"variant": "default"})
        mesh = (self.srv.fixtures_dir / "humanoid.glb").read_bytes()
        picture = png_rgba(32, 48, (80, 120, 160, 255))
        asset = "/api/lite/library/asset?" + urlencode({
            "project": self.srv.project()["path"], "id": f"variant:{vid}/mesh",
        })

        def steps(variant):
            code, _, out = self.srv.json("GET", f"/api/lite/steps/status?variant={variant}")
            self.assertEqual(code, 200, out)
            return {row["id"]: row["done"] for row in out["steps"]}

        before = steps(vid)
        code, _, result = self.srv.json("POST", "/api/plugins/wardrobe-fixture/handoff", {
            "name": "Winter Coat", "image": base64.b64encode(picture).decode(),
            "mesh": base64.b64encode(mesh).decode(),
        })
        self.assertEqual(code, 200, result)
        self.assertEqual(result["active_variant"], "default")
        self.assertTrue(steps(vid)["tpose"])
        self.assertTrue(steps(vid)["mesh"])
        self.assertFalse(steps("default")["mesh"])
        self.assertEqual(self.srv.raw("GET", asset)[2], mesh)
        self.assertEqual(self.srv.raw("GET", f"{L}/variants/{vid}/tpose")[0], 200)
        self.assertEqual(self.srv.json("POST", "/api/lite/undo", {})[0], 200)
        self.assertEqual(steps(vid), before)
        self.assertEqual(self.state()["active_variant"], "default")
        self.assertEqual(self.srv.raw("GET", asset)[0], 404)
        self.assertEqual(self.srv.raw("GET", f"{L}/variants/{vid}/tpose")[0], 404)

    def test_clear_tpose_from_named_outfit_and_undo(self):
        mesh = (self.srv.fixtures_dir / "humanoid.glb").read_bytes()
        picture = png_rgba(32, 48, (80, 120, 160, 255))
        code, _, result = self.srv.json("POST", "/api/plugins/wardrobe-fixture/handoff", {
            "name": "Winter Coat",
            "image": base64.b64encode(picture).decode(),
            "mesh": base64.b64encode(mesh).decode(),
        })
        self.assertEqual(code, 200, result)
        vid = next(row["id"] for row in self.state()["variants"] if row["name"] == "Winter Coat")
        self.call("POST", "/variants/select", {"variant": vid})
        path = f"{L}/variants/{vid}/tpose"
        self.assertEqual(self.srv.raw("GET", path)[0], 200)

        state = self.call("POST", "/tpose/clear", {"variant": vid})
        self.assertFalse(state["has_tpose"])
        self.assertIsNone(state["tpose_size"])
        self.assertEqual(self.srv.raw("GET", path)[0], 404)
        self.assertEqual(self.srv.raw("GET", f"{L}/asset/variant/uv_mesh.glb?variant={vid}")[2], mesh)
        self.assertEqual(self.srv.json("POST", "/api/lite/undo", {})[0], 200)
        self.assertEqual(self.srv.raw("GET", path)[0], 200)

        self.assertEqual(self.call("POST", "/tpose/clear", {"variant": "nope"}, want=404)["code"], "not_found")
        self.assertFalse(self.call("POST", "/tpose/clear", {})["has_tpose"])
        self.assertEqual(self.srv.json("POST", "/api/studio/tpose/clear", {})[0], 404)

    def test_outfit_warnings_follow_the_selected_change_and_variant(self):
        self.assertEqual(self.call("GET", "/variants/warnings"), {
            "variant": "default", "change": "mesh", "lost": [], "stale": [],
        })
        self.assertEqual(self.call("GET", "/variants/warnings?change=export")["change"], "export")
        self.assertEqual(self.call("GET", "/variants/warnings?variant=nope", want=404)["code"], "not_found")

    def test_real_image_upload_limits_and_validation_order(self):
        image = png_rgba(24, 32, (12, 20, 60, 255))
        for base_api, route, mb, side, empty, invalid, damaged in [
            (C, "/concept/upload", 64, 8192, "is empty", "isn't an image", "is damaged"),
            ("/api/plugins/palette", "/my-palettes/import", 32, 4096, "isn't an image", "isn't an image", "isn't an image"),
        ]:
            maximum = mb * 1024 * 1024
            rejected = [
                (b"", empty),
                (b"not an image", invalid),
                (png_rgba(side + 1, 1, damaged=True), str(side)),
                (png_rgba(16, 16, damaged=True), damaged),
                (image.ljust(maximum + 1, b"\0"), f"over {mb} MB"),
            ]
            for data, message in rejected:
                with self.subTest(route=route, message=message):
                    code, _, result = self.srv.multipart(base_api + route, "file", "sample.png", data)
                    self.assertEqual(code, 400, result)
                    self.assertIn(message, result["detail"])
            code, _, result = self.srv.multipart(base_api + route, "file", "sample.png", image.ljust(maximum, b"\0"))
            self.assertEqual(code, 200, result)
            self.assertTrue(result.get("concept_result_id") if mb == 64 else result.get("id"), result)

    # -- identity and kind (app/ui/js/app/concept.js, app/ui/js/props.js) -------------------------------

    def test_new_project_kind_sets_defaults(self):
        """The kind is fixed when a project starts: a prop gets the prop prompts and tables."""
        self.srv.reset_workspace("prop")
        st = self.state()
        self.assertEqual(st["kind"], "prop")
        self.assertEqual(st["character"]["gender_tag"], "none")
        prop_prompt = "no humans, single object, solo, centered, full view, simple background, flat background, no shadow"
        self.assertEqual(st["meta"]["prompt"], prop_prompt)
        self.assertEqual(st["ref_meta"]["prompt"], prop_prompt + ", 3d render, clay render, flat even lighting, matte finish")
        self.assertIn("categories", st["prop"], "the summary describes a prop")

        st = self.call_concept("POST", "/character/meta", {"category": "vehicle", "view": "auto"})
        self.assertEqual((st["prop"]["category"], st["prop"]["size_m"]), ("vehicle", 4.2))
        self.assertEqual(self.call_concept("POST", "/character/meta", {"category": "boat"}, 400)["field"], "category")

        self.srv.reset_workspace("character")
        st = self.state()
        self.assertEqual(st["kind"], "character")
        self.assertEqual(st["character"]["gender_tag"], "1other", "the default gender tag")
        self.assertEqual(st["meta"]["prompt"], "simple background, full body")
        path = self.srv.project()["path"]
        code, _, result = self.srv.json("POST", "/api/lite/projects/create", {"kind": " "})
        self.assertEqual((code, result["code"]), (400, "bad_request"), result)
        self.assertEqual(result["field"], "kind")
        self.assertEqual(self.srv.project()["path"], path)

    # -- pixel and workspace settings (app/ui/js/app/post_configs.js) -------------------------------

    def test_pixel_config_as_the_ui_sends_it(self):
        st = self.call_concept("POST", "/pixel-config", {"portrait_post_cfg": {"target_px": 128, "dither": "bayer-4",
                                                                               "remove_bg": True, "outline": "none"},
                                                         "scene_post_cfg": {"extra_colors": 8, "sync_with_concept": True},
                                                         "bake_cfg": {"paint_lowpoly": True}})
        data = self.srv.project()["data"]
        # the tabs keep only an item's own settings: portraits drop remove_bg/sync; scenes drop cutout/outline/sync
        self.assertEqual((data["portrait_post_cfg"]["target_px"], data["portrait_post_cfg"]["dither"],
                          data["portrait_post_cfg"]["outline"]), (128, "bayer-4", "none"))
        self.assertFalse({"remove_bg", "sync_with_concept"} & set(data["portrait_post_cfg"]))
        self.assertEqual(data["scene_post_cfg"]["extra_colors"], 8)
        self.assertNotIn("sync_with_concept", data["scene_post_cfg"])
        self.assertIs(st["bake_cfg"]["paint_lowpoly"], True)
        st = self.call_concept("POST", "/pixel-config", {"refine_cfg": {"steps": 4}, "mesh_source": "concept",
                                                         "max_faces": 1234, "bake_cfg": st["bake_cfg"]})
        self.assertEqual((st["refine_cfg"]["steps"], st["mesh_source"], st["max_faces"]), (4, "concept", 1234))
        self.assertEqual(self.call_concept("POST", "/pixel-config", {"mesh_source": "photo"}, 400)["field"], "mesh_source")

    # -- T-pose reference (app/ui/js/app/mesh_knife.js) ---------------------------------------------

    def test_upload_ref(self):
        code, _, out = self.srv.multipart(f"{L}/tpose/upload-ref", "file", "ref.png", png_rgba(5, 3))
        self.assertEqual(code, 200, out)
        self.assertEqual(out["size"], [5, 3])
        self.assertTrue(out.get("custom_ref_url"))
        self.assertNotIn("custom_ref_b64", out)
        code, _, back = self.srv.raw("GET", out["custom_ref_url"])
        self.assertEqual(code, 200)
        self.assertEqual(back[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(out["ref_meta"]["ref_source"], "custom")
        self.assertTrue(out["project"]["exists"])
        self.assertTrue(list(self.srv.projects_dir.rglob("custom_ref.png")), "the workspace copy")
        code, _, out = self.srv.multipart(f"{L}/tpose/upload-ref", "file", "bad.png", b"NOT A PNG")
        self.assertEqual((code, out.get("code")), (400, "bad_request"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
