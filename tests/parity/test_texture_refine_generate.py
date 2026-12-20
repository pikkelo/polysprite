"""Texture-refine HTTP contracts with a stand-in worker: guides, crops, saved views and undo.

Runs offline against the sandbox studio with the required Python runtime and CPU kernels.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from stand_in_worker import StandInWorker  # noqa: E402
from test_backend_contracts import ContractTestBase, StudioServer  # noqa: E402
from golden_stand_in import SYNTHETIC_MODELS  # noqa: E402
from test_mesh_generate import CHARACTER, CONCEPT, figure, png_bytes  # noqa: E402
from test_rig_http import import_fixture  # noqa: E402

L = "/api/lite"
REFINE = f"{CHARACTER}/texture/refine"
CN = "adapters/anima-vace-depth.safetensors"
LORA = "loras/test_style.safetensors"
MODELS = SYNTHETIC_MODELS + [f"anima/{CN}", f"anima/{LORA}"]
PATH_KEYS = ("init_image_path", "out_path", "noise_mask_path", "control_image_path")

_WORKER: StandInWorker | None = None
_SERVER: StudioServer | None = None


def _place_models(srv: StudioServer) -> None:
    for rel in MODELS:
        path = srv.models_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stand-in")


def setUpModule() -> None:
    global _WORKER, _SERVER
    _WORKER = StandInWorker()
    unittest.addModuleCleanup(_WORKER.close)
    _SERVER = StudioServer(extra_env={"POLYSPRITE_INFER_URL": _WORKER.url}, prepare=_place_models)
    unittest.addModuleCleanup(_SERVER.close)


def refined_look(size) -> Image.Image:
    """What the stand-in image model answers: rings and stripes, so a refined view differs everywhere."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt((x - w / 2) ** 2 + (y - h / 2) ** 2)
    rgb = np.stack([128 + 100 * np.sin(r / 11.0), 90 + 80 * np.cos(x / 17.0), 160 + 70 * np.sin(y / 5.0)], -1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


class TextureRefinePort(ContractTestBase):
    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.worker.reset()
        self.worker.default_image = refined_look
        super().setUp()

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, path, body, timeout=300.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def odir(self) -> Path:
        return self.srv.projects_dir / self.srv.project()["path"] / "variants" / "default" / "lowpoly"

    def stage(self, *, kind="character", omit_depth=False) -> None:
        """Paint a mesh in the native runtime, then use its real views as the refine input."""
        self.srv.reset_workspace(kind)
        import_fixture(self.srv, "prop.glb" if kind == "prop" else "humanoid.glb")
        if kind == "prop":
            code, _, data = self.srv.multipart(f"{CONCEPT}/concept/upload", "file", "prop.png",
                                              png_bytes(figure()))
            self.assertEqual(code, 200, data)
        else:
            (self.odir() / "tpose.png").write_bytes(png_bytes(figure()))
        self.call("POST", f"{CHARACTER}/texture/paint-and-bake",
                  {"paint_resolution": 512, "paint_steps": 4, "refine": False})
        if omit_depth:
            directory = self.odir()
            manifest = directory / "mv_views.json"
            views = json.loads(manifest.read_text(encoding="utf-8"))
            for view in views:
                view.pop("depth", None)
            manifest.write_text(json.dumps(views), encoding="utf-8")
            (directory / "views/cameras.json").unlink()
            (directory / "textured_mesh.glb").unlink()

    def snapshot(self) -> dict:
        directory = self.odir()
        return {file.relative_to(directory).as_posix(): file.read_bytes()
                for file in directory.rglob("*") if file.is_file()}

    def run_refine(self, body: dict, *, answers=(), want=200) -> dict:
        before = self.snapshot()
        self.worker.reset()
        for answer in answers:
            self.worker.queue("/anima/generate", **answer)
        out = self.call("POST", REFINE, {"resolution": 512, **body}, want=want)
        sent = self.worker.requests("/anima/generate")
        for request in sent:
            for key in PATH_KEYS:
                if key in request:
                    self.assertFalse(Path(request[key]).exists(), key)
        return {"out": out, "sent": sent, "before": before, "files": self.snapshot()}

    def test_a_character_refined_and_baked_with_edge_guides(self):
        self.stage()
        body = {"negative": "", "lora_file": LORA, "lora_strength": 0.8, "denoise": 0.33,
                "control_strength": 0.22, "cn_type": "lineart", "steps": 6, "cfg": 1.0,
                "seed": 4321, "front_only": False, "edge_hold": True, "bake": True,
                "variant": "default"}
        result = self.run_refine(body)
        self.assertEqual(len(result["sent"]), 6)
        self.assertIn("noise_mask_path", result["sent"][0])
        self.assertIn("control_image_path", result["sent"][0])
        self.assertIsNotNone(result["sent"][0]["preview_meta"]["frame"], "refined in a crop")
        self.assertTrue(result["sent"][0]["loras"], "the style LoRA")
        self.assertIn("textured_mesh.glb", result["files"])
        self.assertNotEqual(result["files"]["textured_mesh.glb"], result["before"]["textured_mesh.glb"])
        # one Undo step: the outfit goes back as it was loaded
        self.call("POST", f"{L}/undo", {})
        self.assertEqual(self.snapshot(), result["before"])

    def test_a_prop_front_only_preview_with_a_depth_guide_from_positions(self):
        self.stage(kind="prop", omit_depth=True)
        body = {"control_strength": 0.5, "cn_type": "depth", "seed": 77, "front_only": True,
                "bake": False, "edge_hold": True, "negative": "  blurry  ", "prompt": "  wooden chest  "}
        result = self.run_refine(body)
        self.assertEqual(len(result["sent"]), 1)
        self.assertIsNone(result["sent"][0]["preview_meta"]["frame"], "no depth: the whole view")
        self.assertNotIn("noise_mask_path", result["sent"][0])
        self.assertIn("control_image_path", result["sent"][0])
        self.assertNotIn("textured_mesh.glb", result["files"])
        self.assertEqual(len([name for name in result["files"] if name.startswith("views/refined/")]), 1)

    def test_stop_part_way_puts_the_outfit_back(self):
        self.stage()
        body = {"cn_type": "depth", "seed": 5, "variant": "default"}
        result = self.run_refine(body, answers=({}, {}, {"interrupted": True}))
        self.assertTrue(result["out"]["interrupted"])
        self.assertEqual(len(result["sent"]), 3)
        self.assertEqual(result["files"], result["before"], "the outfit as before")

    def test_a_worker_error_and_refusals(self):
        self.stage()
        self.allow_engine_error("out of memory")
        result = self.run_refine({"seed": 9}, answers=({}, {"error": "out of memory"}), want=500)
        self.assertEqual(len(result["sent"]), 2)
        self.assertEqual(result["files"], result["before"])
        self.assertIn("out of memory", result["out"]["detail"])
        self.srv.reset_workspace("character")
        self.worker.reset()
        code, _, data = self.srv.json("POST", REFINE, {})
        self.assertEqual(code, 400, data)
        self.assertIn("low-poly mesh", data["detail"])
        import_fixture(self.srv, "humanoid.glb")
        code, _, data = self.srv.json("POST", REFINE, {})
        self.assertEqual(code, 400, data)
        self.assertIn("painted views", data["detail"])
        code, _, data = self.srv.json("POST", REFINE, {"variant": "nope"})
        self.assertEqual((code, data["code"]), (404, "not_found"))
        self.assertEqual(self.worker.requests("/anima/generate"), [], "refused before the worker")


if __name__ == "__main__":
    unittest.main(verbosity=2)
