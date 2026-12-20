"""2D plugin HTTP contracts in an isolated studio server."""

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


def png_b64(w, h, px=(200, 30, 30, 255)) -> str:
    buf = io.BytesIO()
    Image.new("RGBA", (w, h), px).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def unb64(s: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(s)))


class ConceptHttpTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()
        cls.srv.reset_workspace("character")
        code, _, body = cls.srv.json("GET", f"{L}/download/concept?which=sideways")
        if not (code == 400 and isinstance(body, dict) and body.get("code") == "bad_request"):
            cls.srv.close()
            raise AssertionError(f"the concept area isn't served by the concept plugin in this exe ({code} {body})")

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, L + path, body, timeout=120.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def fixture_size(self):
        with Image.open(self.srv.fixtures_dir / "concept.png") as im:
            return im.size

    def upload(self, name="concept.png", fields=None, want=200):
        data = (self.srv.fixtures_dir / name).read_bytes() if isinstance(name, str) else name
        code, _, out = self.srv.multipart(f"{L}/concept/upload", "file", "concept.png", data, extra_fields=fields)
        self.assertEqual(code, want, out)
        return out

    def test_upload_postprocess_download_as_the_ui_does(self):
        out = self.upload()
        w, h = self.fixture_size()
        self.assertTrue(out.get("size"), out.keys())
        self.assertTrue(out.get("concept_url"), "the state carries the new concept URL")
        self.assertNotIn("concept_b64", out)
        self.assertNotIn("raw_url", out)
        self.assertNotIn("raw_b64", out)
        self.assertIsNotNone(out.get("concept_size"))

        pal = self.call("POST", "/palette/resolve", {"source": "concept", "colors": 8})
        self.assertEqual((pal["source"], pal["colors"]), ("concept", 8))
        st = self.call("POST", "/concept/postprocess", {"post_cfg": {"enabled": True, "grid_mode": "div4", "palette_swap": pal}})
        self.assertEqual(st["post_cfg"]["grid_mode"], "div4")
        self.assertTrue(st["project"]["exists"])
        code, _, png_bytes = self.srv.raw("GET", st["concept_url"])
        self.assertEqual(code, 200)
        concept = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        px = np.asarray(concept)
        colours = np.unique(px[px[..., 3] > 0][:, :3], axis=0)
        self.assertLessEqual(len(colours), 8, "the render must respect the saved palette size")

        err = self.call("POST", "/concept/postprocess", {"post_cfg": {"grid_mode": "div5"}}, want=400)
        self.assertEqual(err["code"], "bad_request")

        code, hdrs, data = self.srv.raw("GET", f"{L}/download/concept?which=concept")
        self.assertEqual(code, 200)
        self.assertEqual(hdrs["content-type"], "image/png")
        self.assertIn('filename="concept.png"', hdrs.get("content-disposition", ""))

    def test_corrupt_and_missing_uploads(self):
        err = self.upload(b"NOT A PNG FILE", want=400)
        self.assertEqual(err["code"], "bad_request")
        err = self.upload(fields={"post_cfg": '{"dither": "lots"}'}, want=400)
        self.assertIn("post_cfg.dither", err["detail"])

    def test_cutout_editor_on_the_concept(self):
        self.upload()
        w, h = self.fixture_size()
        lay = self.call("GET", "/cutout/layers?target=concept")
        self.assertEqual((lay["target"], lay["width"], lay["height"]), ("concept", w, h))
        with Image.open(self.srv.fixtures_dir / "concept.png") as uploaded:
            self.assertEqual(unb64(lay["raw_b64"]).getchannel("A").tobytes(),
                             uploaded.convert("RGBA").getchannel("A").tobytes(), "Restore keeps the picture's empty space")

        d = self.call("POST", "/cutout/save", {"target": "concept", "id": "", "cutout_b64": png_b64(37, 23)})
        self.assertEqual((d["layer"]["width"], d["layer"]["height"]), (w, h))

        err = self.call("POST", "/cutout/save", {"target": "concept", "cutout_b64": png_b64(4, 4), "rgba_b64": "x"},
                        want=400)
        self.assertIn("rgba_b64", err["detail"])

    def test_cutout_on_an_outfit_without_a_tpose(self):
        err = self.call("POST", "/cutout/save", {"target": "outfit", "cutout_b64": png_b64(4, 4)}, want=404)
        self.assertIn("no T-pose", err["detail"])
        self.call("GET", "/cutout/layers?target=outfit", want=400)
        self.call("GET", "/cutout/layers?target=outfit&id=ghost", want=404)

    def test_prompt_preview_uses_unsaved_identity_and_keeps_project_state(self):
        self.srv.reset_workspace("character")
        before = self.call("GET", "/state")
        preview = self.call("GET", "/prompt/preview?prompt=1boy%2C%20knight&gender_tag=1girl"
                            "&appearance_tags=red%20hair&lora_file=&remove_bg=false")
        self.assertEqual(preview["kind"], "concept")
        self.assertEqual(preview["gender_tag"], "1girl")
        self.assertEqual(preview["conflict"], "1boy")
        self.assertIn("red hair", preview["added"])
        self.assertEqual(preview["prompt"], "1boy, red hair, knight")
        self.assertEqual(self.call("GET", "/state"), before)
        self.call("GET", "/prompt/preview?no_such=1", want=400)

    def test_prompt_preview_for_each_image_screen(self):
        self.srv.reset_workspace("character")
        code, _, outfit = self.srv.json("POST", "/api/plugins/lowpoly/variants/create",
                                        {"name": "Armour", "outfit_prompt": "plate armour"})
        self.assertEqual(code, 200, outfit)
        tpose = self.call("GET", "/prompt/preview?kind=%20TPose%20&variant=" + outfit["active_variant"]
                          + "&mode=cloth_swap&outfit_prompt=plate%20armour"
                          + "&prompt=3d%20render%2C%20sheet&use_tpose_lora=false&remove_bg=false")
        self.assertEqual(tpose["kind"], "tpose")
        self.assertIn("plate armour", tpose["prompt"])
        self.assertNotIn("3d render", tpose["prompt"])
        portrait = self.call("GET", "/prompt/preview?kind=portrait&framing=headshot&transparent_mode=solid_white")
        self.assertIn("close-up portrait", portrait["prompt"])
        self.assertIn("solid white background", portrait["auto_tags"])
        scene = self.call("GET", "/prompt/preview?kind=scene&prompt=moonlit%20forest&auto_tags=")
        self.assertIn("moonlit forest", scene["prompt"])
        self.assertNotIn("solid white background", scene["prompt"])

    def test_page_previews_the_selected_concept_without_applying(self):
        self.srv.reset_workspace("character")
        first = self.upload()["concept_result_id"]
        self.upload()
        before = self.call("GET", "/state")
        self.assertNotEqual(first, before["main_concept_id"])
        args = {"post_cfg": {"enabled": True, "grid_mode": "div4"}}
        code, _, expected = self.srv.raw("POST", f"{L}/concepts/{first}/pixel-preview",
                                         json.dumps(args).encode(), headers={"content-type": "application/json"})
        self.assertEqual(code, 200, expected[:100])
        code, _, preview = self.srv.json("POST", "/api/lite/jobs?wait=30", {
            "tool": "call_action", "args": {"name": "concept.preview", "args": {"result_id": first, **args}},
        }, headers={"X-Polysprite-Actor": "plugin:concept"})
        self.assertEqual(code, 200, preview)
        self.assertEqual(base64.b64decode(preview["result"]["preview_b64"]), expected)
        self.assertEqual(self.call("GET", "/state"), before)

    def test_pinned_main_and_delete_restore_keep_concept_iterations(self):
        self.srv.reset_workspace("character")
        first = self.upload()["concept_result_id"]
        self.call("POST", "/concepts/main", {"result_id": first, "pinned": True})
        second = self.upload()["concept_result_id"]
        state = self.call("GET", "/state")
        self.assertEqual([row["id"] for row in state["concepts"]], [first, second])
        self.assertEqual(state["main_concept_id"], first)
        removed = self.call("DELETE", f"/concepts/{first}")
        self.assertEqual(removed["main_concept_id"], second)
        restored = self.call("POST", "/concepts/restore", {"token": removed["undo"]})
        self.assertEqual(restored["main_concept_id"], first)
        self.assertTrue(restored["main_concept_pinned"])
        code, _, image = self.srv.raw("GET", restored["concepts"][0]["url"])
        self.assertEqual(code, 200)
        self.assertEqual(Image.open(io.BytesIO(image)).size, tuple(restored["concept_size"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
