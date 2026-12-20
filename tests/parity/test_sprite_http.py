"""HTTP contracts for `plugins/sprite`: state, groups, sources, generate (all 4 modes incl. 1x diff layers), inpaint, add, and ZIP export."""

from __future__ import annotations

import base64
import io
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import StandInWorker, one_figure  # noqa: E402
from test_backend_contracts import ContractTestBase, StudioServer  # noqa: E402
from test_generate_stand_in import PLACEHOLDER_MODELS  # noqa: E402

MODELS = PLACEHOLDER_MODELS + [
    "anima/loras/pixel_art.safetensors",
    "anima/adapters/alpha.safetensors",
    "anima/adapters/anima_ref_adapter_v2_r64.safetensors",
    "anima/vae/pixel_tae.safetensors",
    "anima/vae/pixel_alpha_tae.safetensors",
    "anima/vae/alpha_tae.safetensors",
]
S = "/api/plugins/sprite"
CONCEPT = "/api/plugins/concept"

_WORKER: StandInWorker | None = None
_SERVER: StudioServer | None = None


def _place_models(srv: StudioServer) -> None:
    for rel in MODELS:
        p = srv.models_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stand-in")


def setUpModule() -> None:
    global _WORKER, _SERVER
    _WORKER = StandInWorker()
    _SERVER = StudioServer(extra_env={"POLYSPRITE_INFER_URL": _WORKER.url}, prepare=_place_models)


def tearDownModule() -> None:
    global _WORKER, _SERVER
    if _SERVER is not None:
        _SERVER.close()
        _SERVER = None
    if _WORKER is not None:
        _WORKER.close()
        _WORKER = None


def png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def base_character_1x(size=64) -> Image.Image:
    """A 64x64 transparent character sprite in the lower/middle region."""
    arr = np.zeros((size, size, 4), np.uint8)
    arr[24:56, 20:44] = (60, 120, 190, 255)
    return Image.fromarray(arr, "RGBA")


def hat_overlay_gen(size=512) -> Image.Image:
    """Worker output keeping the character body and adding a bright red hat at the top."""
    arr = np.zeros((size, size, 4), np.uint8)
    s = size // 64
    arr[24 * s:56 * s, 20 * s:44 * s] = (60, 120, 190, 255)
    arr[6 * s:20 * s, 18 * s:46 * s] = (220, 40, 40, 255)
    return Image.fromarray(arr, "RGBA")


def cape_overlay_gen(size=512) -> Image.Image:
    """Worker output adding a green cape/wing on the left."""
    arr = np.zeros((size, size, 4), np.uint8)
    s = size // 64
    arr[24 * s:56 * s, 20 * s:44 * s] = (60, 120, 190, 255)
    arr[6 * s:20 * s, 18 * s:46 * s] = (220, 40, 40, 255)
    arr[26 * s:50 * s, 6 * s:18 * s] = (40, 200, 90, 255)
    return Image.fromarray(arr, "RGBA")


def top_hat_mask(size=64) -> Image.Image:
    arr = np.zeros((size, size, 4), np.uint8)
    arr[4:22, 16:48] = (255, 255, 255, 255)
    return Image.fromarray(arr, "RGBA")


class SpritePluginHttpTest(ContractTestBase):
    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.worker.reset()
        super().setUp()

    def call(self, method: str, path: str, body=None, want: int = 200) -> dict:
        code, _, data = self.srv.json(method, S + path, body, timeout=120.0)
        self.assertEqual(code, want, f"{method} {S}{path}: {data}")
        return data

    def fetch_rgba(self, url: str) -> np.ndarray:
        code, _, raw = self.srv.raw("GET", url)
        self.assertEqual(code, 200, url)
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))

    def test_state_groups_sources_and_crud(self):
        st = self.call("GET", "/state")
        self.assertEqual([g["mode"] for g in st["groups"]], ["sprites", "portraits", "layers", "scenes"])
        self.assertIn("presets", st)

        # Create, rename, and delete a custom sprites group
        created = self.call("POST", "/groups", {"name": "Skill Icons", "mode": "sprites"})
        gid = created["group"]["id"]
        self.assertEqual(created["group"]["mode"], "sprites")

        updated = self.call("POST", f"/groups/{gid}", {
            "name": "Ability Icons",
            "custom_expressions": [{"label": "Fierce", "tags": "fierce glare, sharp eyes"}],
        })
        self.assertEqual(updated["group"]["name"], "Ability Icons")
        self.assertEqual(updated["group"]["custom_expressions"][0]["label"], "Fierce")

        # Upload a source PNG directly to Sprite Studio (works without Concept)
        src_img = base_character_1x(64)
        up = self.call("POST", "/sources/upload", {
            "image_b64": png_b64(src_img), "label": "Knight Base", "group_id": "outfits",
        })
        sid = up["source"]["id"]
        self.assertEqual(self.fetch_rgba(up["source"]["url"]).shape, (64, 64, 4))
        self.assertEqual(self.fetch_rgba(f"{S}/group/outfits/base").shape, (64, 64, 4))

        # Refusals and cleanup
        self.call("POST", "/groups", {"name": "  ", "mode": "sprites"}, want=400)
        self.call("DELETE", f"/groups/{gid}")
        for rem in [g["id"] for g in self.call("GET", "/state")["groups"][:-1]]:
            self.call("DELETE", f"/groups/{rem}")
        self.call("DELETE", f"/groups/{self.call('GET', '/state')['groups'][0]['id']}", want=400)

    def test_generate_sprites_portraits_scenes_and_stop(self):
        # Upload a concept so reference conditioning is exercised
        png = (self.srv.fixtures_dir / "concept.png").read_bytes()
        code, _, _ = self.srv.multipart(f"{CONCEPT}/concept/upload", "file", "concept.png", png)
        self.assertEqual(code, 200)

        # 1. Free sprites mode
        grp = self.call("POST", "/groups", {"name": "Props", "mode": "sprites"})["group"]
        self.worker.queue("/anima/generate", image=one_figure((512, 512)))
        spr_res = self.call("POST", "/generate", {
            "group_id": grp["id"], "prompt": "a glowing potion bottle", "seed": 11, "remove_bg": True,
        })
        self.assertFalse(spr_res["interrupted"])
        spr_item = spr_res["generated"][0]
        self.assertEqual(self.fetch_rgba(spr_item["url"]).shape[2], 4)
        self.assertEqual(self.fetch_rgba(spr_item["restore_url"]).shape[2], 4)
        self.assertNotIn("raw_url", spr_item)
        self.call("POST", "/generate", {"group_id": grp["id"], "prompt": "  "}, want=400)

        # 2. Portraits mode (batch + partial stop)
        self.worker.reset()
        self.worker.queue("/anima/generate", image=one_figure((512, 512)))
        self.worker.queue("/anima/generate", image=one_figure((512, 512)))
        prt_res = self.call("POST", "/generate", {
            "group_id": "portraits", "expressions": ["happy", "angry"],
            "framing": "headshot", "seed": 21,
        })
        self.assertEqual([it["expr"] for it in prt_res["generated"]], ["happy", "angry"])
        reqs = self.worker.requests("/anima/generate")
        self.assertEqual(len(reqs), 2)
        self.assertIn("close-up portrait", reqs[0]["prompt"])

        # Stop mid-batch keeps the first generated portrait
        self.worker.reset()
        self.worker.queue("/anima/generate", image=one_figure((512, 512)))
        self.worker.queue("/anima/generate", interrupted=True)
        stop_res = self.call("POST", "/generate", {
            "group_id": "portraits", "expressions": ["happy", "sad"], "seed": 25,
        })
        self.assertTrue(stop_res["interrupted"])
        self.assertEqual(len(stop_res["generated"]), 1)
        new_happy_id = stop_res["generated"][0]["id"]
        crowned = self.call("POST", f"/items/{new_happy_id}", {"crown": True, "label": "Big Smile"})
        self.assertTrue(crowned["item"]["crowned"])
        self.assertEqual(crowned["item"]["label"], "Big Smile")

        # 3. Scenes mode (solid bg, stitched extra_ref_b64)
        self.worker.reset()
        self.worker.queue("/anima/generate", image=one_figure((640, 384)))
        extra_ref = Image.new("RGB", (128, 128), (30, 140, 90))
        scn_res = self.call("POST", "/generate", {
            "group_id": "scenes", "prompt": "campfire in a forest", "title": "Campfire",
            "aspect": "16:9", "extra_ref_b64": png_b64(extra_ref), "extra_colors": 4, "seed": 31,
        })
        scn_item = scn_res["generated"][0]
        self.assertEqual(scn_item["label"], "Campfire")
        scn_px = self.fetch_rgba(scn_item["url"])
        self.assertTrue((scn_px[..., 3] == 255).all(), "scenes stay opaque")

    def test_layers_1x_diff_inpaint_add_and_export_zip(self):
        # Empty export-zip returns 400 before anything exists
        self.call("GET", "/export-zip", want=400)

        # Upload 64x64 base into the default "outfits" (layers) group
        base = base_character_1x(64)
        self.call("POST", "/sources/upload", {
            "image_b64": png_b64(base), "label": "Base Body", "group_id": "outfits",
        })

        # Generate a 1x diff layer (red wizard hat)
        self.worker.queue("/anima/generate", image=hat_overlay_gen(512))
        lay_res = self.call("POST", "/generate", {
            "group_id": "outfits", "prompt": "red wizard hat", "label": "Wizard Hat", "seed": 41,
        })
        lay1 = lay_res["generated"][0]
        self.assertTrue(lay1["raw_is_1x"])
        self.assertEqual((lay1["width"], lay1["height"]), (64, 64))
        self.assertGreater(lay1["changed_pixels"], 0)
        lay1_px = self.fetch_rgba(lay1["url"])
        self.assertEqual(lay1_px.shape, (64, 64, 4))
        # Untouched torso pixel at (40, 32) is transparent on the diff layer; hat pixel at (12, 32) is opaque red
        self.assertEqual(int(lay1_px[40, 32, 3]), 0)
        self.assertGreater(int(lay1_px[12, 32, 3]), 200)
        self.assertGreater(int(lay1_px[12, 32, 0]), 150)

        # Inpaint over the layers stack to create a second layer (cape), then update visibility & delete test
        self.worker.queue("/anima/generate", image=cape_overlay_gen(512))
        inp_new = self.call("POST", "/inpaint", {
            "group_id": "outfits", "mask_b64": png_b64(top_hat_mask(64)),
            "prompt": "green cape", "label": "Forest Cape", "seed": 42,
        })
        lay2 = inp_new["item"]
        self.assertEqual((lay2["width"], lay2["height"]), (64, 64))
        req = self.worker.requests("/anima/generate")[-1]
        self.assertTrue(req["init_image_path"] and req["noise_mask_path"])

        # Inpaint onto a generated sprite item in a sprites group + apply_edits
        grp = self.call("POST", "/groups", {"name": "Badges", "mode": "sprites"})["group"]
        self.worker.queue("/anima/generate", image=one_figure((256, 256)))
        gen_badge = self.call("POST", "/generate", {
            "group_id": grp["id"], "prompt": "guild shield", "label": "Guild Shield", "seed": 43,
        })
        badge_id = gen_badge["generated"][0]["id"]
        self.worker.queue("/anima/generate", image=one_figure((256, 256)))
        self.call("POST", "/inpaint", {
            "group_id": grp["id"], "item_id": badge_id,
            "mask_b64": png_b64(top_hat_mask(64)), "prompt": "gold trim", "seed": 44,
        })
        self.call("POST", "/apply-edits", {
            "item_id": badge_id, "post_cfg": {"grid_mode": "fixed", "target_px": 32},
        })
        self.assertEqual(self.fetch_rgba(f"{S}/item/{badge_id}/image").shape[:2], (32, 32))

        # External handoff via /add
        added = self.call("POST", "/add", {
            "group_id": grp["id"], "image_b64": png_b64(base_character_1x(64)), "label": "Guild Crest",
        })
        self.assertEqual(self.fetch_rgba(added["item"]["url"]).shape[:2], (64, 64))

        # Toggle lay2 off so composite uses lay1 only, then test export-zip and export
        self.call("POST", f"/items/{lay2['id']}", {"visible": False})
        code, hdrs, zip_bytes = self.srv.raw("GET", f"{S}/export-zip")
        self.assertEqual(code, 200, zip_bytes[:200])
        self.assertIn("application/zip", hdrs.get("content-type", ""))
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = set(zf.namelist())
        self.assertIn("sprites/outfit_1/00_base.png", names)
        self.assertIn("sprites/outfit_1/01_wizard_hat.png", names)
        self.assertIn("sprites/outfit_1/02_forest_cape.png", names)
        self.assertIn("sprites/outfit_1/composite.png", names)
        self.assertIn("sprites/badges/guild_shield.png", names)
        self.assertIn("sprites/badges/guild_crest.png", names)
        code, _, zip_bytes = self.srv.raw("GET", f"{S}/export-zip?group_id={grp['id']}")
        self.assertEqual(code, 200, zip_bytes[:200])
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
        self.assertTrue(names and all(n.startswith("sprites/badges/") for n in names), names)

        saved = self.call("POST", "/export", {})
        self.assertTrue((self.srv.exports_dir / saved["file"]).is_file())

        # Delete item removes it from group and returns 404 on image fetch
        self.call("DELETE", f"/items/{lay2['id']}")
        self.assertEqual(self.srv.raw("GET", f"{S}/item/{lay2['id']}/image")[0], 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
