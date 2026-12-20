"""CPU tests of the Generate routes, with a stand-in GPU worker (`stand_in_worker.py`).

The studio server runs in its own sandbox with placeholder model files (empty files where the engine only
checks that a model is installed) and `POLYSPRITE_INFER_URL` pointing at the stand-in, so Generate reaches
the engine's own logic (the figure warning, Stop, what is stored) in a second, without a GPU.

Run, from the repo root (after `cargo xtask build`):
    .work\\venv\\tests\\Scripts\\python.exe -u tests/parity/test_generate_stand_in.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import StandInWorker, one_figure, two_figures  # noqa: E402
from test_backend_contracts import ContractTestBase, StudioServer  # noqa: E402
from rig_stand_in import stage_character_models  # noqa: E402

# What the engine checks for before it calls the worker (names from src-tauri/src/studio/config.rs and
# model_pack.rs). They only have to exist, and the hy3d ones be non-empty.
PLACEHOLDER_MODELS = [
    "anima/anima-turbo-v1.1.safetensors",
    "anima/qwen_3_06b_base.safetensors",
    "anima/vae/qwen_image_vae.safetensors",
    "anima/adapters/front_tpose.safetensors",
    "anima/adapters/snapref_v3_fp8.safetensors",
    "hy3d_shape/dinov2_giant_1022_q8_0.gguf",
    "hy3d_shape/dit_turbo_q8_0.gguf",
    "hy3d_shape/shape_vae_q8_0.gguf",
]

_WORKER: StandInWorker | None = None
_SERVER: StudioServer | None = None
LOWPOLY = "/api/plugins/lowpoly"


def _place_models(srv: StudioServer) -> None:
    for rel in PLACEHOLDER_MODELS:
        p = srv.models_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stand-in")
    stage_character_models(srv.models_dir, "hy3d_shape")


def setUpModule() -> None:
    global _WORKER, _SERVER
    _WORKER = StandInWorker()
    _SERVER = StudioServer(extra_env={"POLYSPRITE_INFER_URL": _WORKER.url}, prepare=_place_models)
    _WORKER.default_glb = (_SERVER.fixtures_dir / "humanoid.glb").read_bytes()


def tearDownModule() -> None:
    global _WORKER, _SERVER
    if _SERVER is not None:
        _SERVER.close()
        _SERVER = None
    if _WORKER is not None:
        _WORKER.close()
        _WORKER = None


def tiny_figure(size=(1024, 1024)) -> Image.Image:
    """A speck the figure guard can't count (too few pixels): its count comes back 0."""
    img = Image.new("RGB", size, (255, 255, 255))
    ImageDraw.Draw(img).rectangle([500, 500, 505, 505], fill=(60, 40, 90))
    return img




class StandInTestBase(ContractTestBase):
    worker: StandInWorker

    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.worker.reset()
        super().setUp()
        self.addCleanup(self._check_worker_calls)

    def _check_worker_calls(self) -> None:
        self.assertEqual(self.worker.unknown, [], "the engine called worker endpoints the stand-in doesn't have")

    def outfit_dir(self, oid: str = "default") -> Path:
        return self.srv.projects_dir / self.srv.project()["path"] / "variants" / oid / "lowpoly"

    def tpose(self, **body) -> dict:
        code, _, data = self.srv.json("POST", LOWPOLY + "/tpose/generate", body)
        self.assertEqual(code, 200, data)
        return data


class TposeGenerateTests(StandInTestBase):
    def test_a_t_pose_whose_figures_cant_be_counted_has_no_warning(self):
        self.upload_concept()
        self.worker.queue("/anima/generate", image=tiny_figure())
        data = self.tpose()
        self.assertEqual(len(self.worker.requests("/anima/generate")), 1)
        self.assertIsNone(data["tpose_warning"])


class MeshGenerateTests(StandInTestBase):
    def generate_mesh(self, **body) -> dict:
        code, _, data = self.srv.json("POST", LOWPOLY + "/mesh/generate", body)
        self.assertEqual(code, 200, data)
        return data

    def test_a_new_mesh_drops_the_old_meshs_knife_source(self):
        """RB-18: when the worker keeps no latents, the previous mesh's knife source must not stay behind."""
        self.upload_concept()
        self.generate_mesh()
        knife = self.outfit_dir() / "hp_knife.npz"
        knife.write_bytes(b"the previous mesh's knife source")
        self.generate_mesh()
        self.assertFalse(knife.exists(), "the old mesh's knife source survived a new Generate")
        sent = self.worker.requests("/hy3d/generate")
        self.assertEqual(len(sent), 2)

    def test_a_prop_variant_without_a_clean_view_meshes_the_concept(self):
        """RB-35: a prop's Clean View is optional, so a variant without one builds from the concept."""
        self.srv.reset_workspace("prop")
        self.upload_concept()
        c, _, d = self.srv.json("POST", LOWPOLY + "/variants/create", {"name": "Rusty"})
        self.assertEqual(c, 200, d)
        oid = d["active_variant"]
        self.assertNotEqual(oid, "default")
        data = self.generate_mesh(variant=oid)
        self.assertEqual(len(self.worker.requests("/hy3d/generate")), 1)
        self.assertEqual(data["variant"], oid)
        self.assertTrue((self.outfit_dir(oid) / "base_mesh.glb").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
