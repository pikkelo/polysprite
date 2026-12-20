"""Paint, bake, layer carry and Undo over HTTP with the CPU stand-in worker."""

from __future__ import annotations

import base64
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import PAINT_ENDPOINTS, StandInWorker  # noqa: E402
from test_backend_contracts import ContractTestBase, StudioServer  # noqa: E402
from rig_stand_in import stage_character_models, stage_models  # noqa: E402
from rig_fixture import glb_chunks  # noqa: E402
from golden_stand_in import SYNTHETIC_MODELS  # noqa: E402
from test_mesh_generate import CHARACTER, CONCEPT, figure, png_bytes  # noqa: E402
from test_rig_http import apply_preview, import_fixture  # noqa: E402

L = "/api/lite"
PAINT, REBAKE = f"{CHARACTER}/texture/paint-and-bake", f"{CHARACTER}/texture/bake"
TRACKED_ENDPOINTS = (*PAINT_ENDPOINTS, "/anima/generate")


_WORKER: StandInWorker | None = None
_SERVER: StudioServer | None = None


def _place_models(srv: StudioServer) -> None:
    for rel in SYNTHETIC_MODELS:
        path = srv.models_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stand-in")
    stage_character_models(srv.models_dir, "hy3d_paint")
    stage_models(srv.models_dir, srv.data_dir)


def setUpModule() -> None:
    global _WORKER, _SERVER
    _WORKER = StandInWorker()
    unittest.addModuleCleanup(_WORKER.close)
    env = {"POLYSPRITE_INFER_URL": _WORKER.url, "POLYSPRITE_GPU_MEMORY_TIER": "8"}
    _SERVER = StudioServer(rigging=True, extra_env=env, prepare=_place_models)
    unittest.addModuleCleanup(_SERVER.close)


class PaintBakePort(ContractTestBase):
    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.worker.reset()
        super().setUp()
        for k, v in (("paint_backend", "anima_mvpaint"), ("paint_resolution", 768),
                     ("paint_resolution_hunyuan", 1024)):
            self.call("POST", f"{L}/plugins/settings", {"name": "lowpoly", "key": k, "value": v})

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, path, body, timeout=600.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def odir(self, oid="default") -> Path:
        return self.srv.projects_dir / self.srv.project()["path"] / "variants" / oid / "lowpoly"

    def run_route(self, setup, route: str, body: dict, *, kind="character", answers=(), want=200):
        self.srv.reset_workspace(kind)
        setup(self)
        self.worker.reset()
        for endpoint, answer in answers:
            self.worker.queue(endpoint, **answer)
        out = self.call("POST", route, body, want=want)
        return {"out": out, "sent": {e: self.worker.requests(e) for e in TRACKED_ENDPOINTS},
                "outfit_dir": self.odir(), "fields": self.srv.project()["data"]["variants"]["default"]}

    @staticmethod
    def character(t):
        import_fixture(t.srv, "humanoid.glb")
        (t.odir() / "tpose.png").write_bytes(png_bytes(figure()))

    @staticmethod
    def rigged_character(t):
        PaintBakePort.character(t)
        apply_preview(t.srv, t.call("POST", f"{CHARACTER}/mesh/rig", {}))

    @staticmethod
    def prop(t):
        code, _, data = t.srv.multipart(f"{CONCEPT}/concept/upload", "file", "prop.png",
                                        png_bytes(figure(300, colour=(150, 90, 40))))
        t.assertEqual(code, 200, data)
        import_fixture(t.srv, "prop.glb")

    # -- paint-and-bake -----------------------------------------------------------------------------------

    def test_a_rigged_character(self):
        body = {"paint_steps": 6,
                "seed": 7, "paint_resolution": 512, "paint_backend": "anima_mvpaint"}
        result = self.run_route(self.rigged_character, PAINT, body)
        self.assertEqual(len(result["sent"]["/anima/mvpaint"]), 1)
        paint = result["sent"]["/anima/mvpaint"][0]
        self.assertEqual((paint["steps"], paint["scheduler"], paint["bg_ring"]), (6, "beta", 1))
        self.assertTrue((result["outfit_dir"] / "textured_mesh.glb").is_file())
        self.assertTrue((result["outfit_dir"] / "rigged_mesh.glb").is_file())
        self.assertTrue(result["fields"]["rig_info"])
        self.assertTrue(result["out"]["ok"])
        self.call("POST", f"{L}/undo", {})
        self.assertFalse((result["outfit_dir"] / "baked_raw.glb").exists())
        self.assertTrue((result["outfit_dir"] / "rigged_mesh.glb").is_file())

    def test_a_prop_on_mvpaint(self):
        body = {"bake_cfg": {"symfill": False}}
        result = self.run_route(self.prop, PAINT, body, kind="prop")
        sent = result["sent"]["/anima/mvpaint"][0]
        self.assertEqual((sent["res"], sent["cfg"], sent["cfg_steps"]), (768, 1.0, 0))
        self.assertTrue(sent["ref_adapter_path"].endswith("anima_ref_adapter_v2_r64.safetensors"))
        self.assertTrue((result["outfit_dir"] / "textured_mesh.glb").is_file())

    def test_stop_puts_the_old_texture_back(self):
        before = None

        def setup(t):
            nonlocal before
            t.character(t)
            t.call("POST", PAINT, {})  # a texture to keep
            before = (t.odir() / "textured_mesh.glb").read_bytes()

        result = self.run_route(setup, PAINT, {"seed": 3}, answers=(("/anima/mvpaint", {"interrupted": True}),))
        self.assertTrue(result["out"]["interrupted"])
        self.assertEqual((result["outfit_dir"] / "textured_mesh.glb").read_bytes(), before)

    def test_refusals_and_a_worker_error(self):
        self.allow_engine_error(r"paint-and-bake|rebake|out of memory|not found|low-poly|\[HTTP\]")
        result = self.run_route(self.character, PAINT, {}, answers=(("/anima/mvpaint", {"error": "out of memory"}),),
                                want=500)
        self.assertIn("out of memory", result["out"]["detail"])
        result = self.run_route(lambda t: None, PAINT, {}, want=400)
        self.assertIn("mesh", result["out"]["detail"])
        for path in (PAINT, REBAKE):
            data = self.call("POST", path, {"variant": "nope"}, want=404)
            self.assertEqual(data["code"], "not_found")

    # -- rebake -------------------------------------------------------------------------------------------

    def test_rebake_a_character_with_new_settings(self):
        def setup(t):
            t.rigged_character(t)
            t.call("POST", PAINT, {})

        body = {"bake_cfg": {"symfill": False}}
        result = self.run_route(setup, REBAKE, body)
        self.assertTrue((result["outfit_dir"] / "textured_mesh.glb").is_file())
        self.assertTrue((result["outfit_dir"] / "rigged_mesh.glb").is_file())
        self.assertTrue(result["out"]["ok"])
        self.assertTrue(all(not requests for requests in result["sent"].values()))

    def test_rebake_a_prop_and_a_refusal(self):
        self.allow_engine_error(r"rebake|painted views|\[HTTP\]")

        def setup(t):
            t.prop(t)
            t.call("POST", PAINT, {})

        result = self.run_route(setup, REBAKE, {}, kind="prop")
        self.assertTrue((result["outfit_dir"] / "textured_mesh.glb").is_file())
        result = self.run_route(self.character, REBAKE, {}, want=400)
        self.assertEqual(result["out"]["detail"], "No painted views yet — run 3 Texture › Generate first.")

    # -- paint layer, painters and auto-refine -----------------------------------------

    @staticmethod
    def _add_paint_layer(t) -> None:
        with Image.open(t.odir() / "paint_base.png") as image:
            atlas = np.array(image.convert("RGBA"))
        middle = atlas.shape[1] // 2
        atlas[:, :middle] = (235, 45, 70, 255)
        atlas[:, middle:, 3] = 0
        t.call("POST", f"{CHARACTER}/mesh/save-edits", {
            "texture_png_b64": base64.b64encode(png_bytes(atlas)).decode(),
        })
        t.assertTrue((t.odir() / "paint_layer.npz").exists())

    def test_paint_layer(self):
        def setup(t):
            t.rigged_character(t)
            t.call("POST", PAINT, {"paint_resolution": 512, "refine_cfg": {"enabled": False}})
            self._add_paint_layer(t)

        body = {"paint_resolution": 512, "seed": 9, "refine_cfg": {"enabled": False}}
        result = self.run_route(setup, PAINT, body)
        self.assertIsNone(result["fields"].get("texture_warning"))
        doc, binary = glb_chunks((result["outfit_dir"] / "textured_mesh.glb").read_bytes())
        ref = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = doc["images"][doc["textures"][ref]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        offset = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(binary[offset:offset + view["byteLength"]])) as atlas:
            self.assertGreater(atlas.convert("RGBA").getchannel("A").histogram()[0], 0)

    def test_hunyuan_paint_backend(self):
        body = {"paint_backend": "hunyuan", "paint_resolution": 512, "paint_steps": 6, "seed": 11,
                "refine": False}
        result = self.run_route(self.character, PAINT, body)
        self.assertEqual(len(result["sent"]["/paint/hunyuan"]), 1)
        self.assertEqual(len(result["sent"]["/paint/hunyuan"][0]["out_paths"]), 6)
        self.assertTrue(result["sent"]["/paint/hunyuan"][0]["preview_tae_path"])
        saved = self.call("GET", f"{L}/plugins/settings?name=lowpoly")
        settings = {row["key"]: row["value"] for row in saved["settings"]}
        self.assertEqual(settings["paint_resolution_hunyuan"], 512)

    def test_paint_with_auto_refine(self):
        body = {"paint_resolution": 512,
                "refine_cfg": {"enabled": True, "steps": 4, "seed": 9, "cn_type": "none"}}
        result = self.run_route(self.character, PAINT, body)
        self.assertEqual(len(result["sent"]["/anima/generate"]), 6)
        self.assertEqual(len(list((result["outfit_dir"] / "views" / "refined").glob("*.png"))), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
