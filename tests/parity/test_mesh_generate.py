"""Mesh generation over HTTP with a stand-in worker: request bodies, pictures, saved meshes, Stop and refusals.

Runs offline against the sandbox studio with the native host and CPU kernels.
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import StandInWorker  # noqa: E402
from test_backend_contracts import ContractTestBase, StudioServer  # noqa: E402
from test_generate_stand_in import PLACEHOLDER_MODELS  # noqa: E402
from rig_stand_in import stage_character_models  # noqa: E402

L = "/api/lite"
CONCEPT = "/api/plugins/concept"
CHARACTER = "/api/plugins/lowpoly"
MESH_GENERATE = CHARACTER + "/mesh/generate"
STAMPS = [{"pos": [0.0, 1.2, 0.0], "radius": 0.25, "strength": 1.0}]
TEXEL = [{"pos": [0.0, 0.6, 0.0], "radius": 0.3, "strength": -1.0}]


class RecordingWorker(StandInWorker):
    """The stand-in keeps the pictures from worker temporary files."""

    def __init__(self):
        self.pictures: list = []
        super().__init__()

    def _answer_inner(self, endpoint, body):
        if endpoint == "/hy3d/generate":
            p = Path(body.get("image_path", ""))
            self.pictures.append(np.asarray(Image.open(p)).copy() if p.is_file() else None)
        return super()._answer_inner(endpoint, body)


_WORKER: RecordingWorker | None = None
_SERVER: StudioServer | None = None


def _place_models(srv: StudioServer) -> None:
    for rel in PLACEHOLDER_MODELS:
        p = srv.models_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stand-in")
    stage_character_models(srv.models_dir, "hy3d_shape")


def setUpModule() -> None:
    unittest.addModuleCleanup(tearDownModule)
    global _WORKER, _SERVER
    _WORKER = RecordingWorker()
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


def png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return buf.getvalue()


def figure(size=256, alpha=True, colour=(60, 40, 90)) -> np.ndarray:
    """A figure: on a transparent sheet with a half-transparent rim (alpha), or on white."""
    a = np.zeros((size, size, 4), np.uint8) if alpha else np.full((size, size, 4), 255, np.uint8)
    q = size // 4
    a[q:3 * q, q + 8:3 * q - 8] = (*colour, 255)
    if alpha:
        a[q - 3:q, q + 8:3 * q - 8] = (190, 190, 190, 140)
        a[3 * q:3 * q + 2, q + 8:3 * q - 8] = (200, 200, 200, 60)
    return a


def latents(tokens=5) -> bytes:
    return (np.sin(np.arange(tokens * 64, dtype=np.float32)) * 3.3).astype("<f4").tobytes()


class MeshGeneratePort(ContractTestBase):
    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.worker.reset()
        self.worker.pictures.clear()
        super().setUp()

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, path, body, timeout=180.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def odir(self, oid="default") -> Path:
        return self.srv.projects_dir / self.srv.project()["path"] / "variants" / oid / "lowpoly"

    def seed_tpose(self, pixels, variant="default"):
        folder = self.odir(variant)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tpose.png").write_bytes(png_bytes(pixels))

    def snapshot(self, oid="default") -> dict:
        out = {}
        d = self.odir(oid)
        for p in sorted(d.rglob("*")) if d.is_dir() else []:
            if p.is_file():
                rel = p.relative_to(d).as_posix()
                out[rel] = p.read_bytes()
        return out

    def run_generate(self, setup, body: dict, *, kind="character", answers=({},), want=200):
        self.srv.reset_workspace(kind)
        outfit_id = setup(self)
        oid = outfit_id or "default"
        if outfit_id:
            body = {**body, "variant": outfit_id}
        self.worker.reset()
        self.worker.pictures.clear()
        for answer in answers:
            self.worker.queue("/hy3d/generate", **answer)
        out = self.call("POST", MESH_GENERATE, body, want=want)
        project = self.srv.project()["data"]
        return {"out": out, "sent": self.worker.requests("/hy3d/generate"),
                "pictures": list(self.worker.pictures),
                "files": self.snapshot(oid), "fields": project.get("variants", {}).get(oid, {}), "session": project}

    def assert_result(self, result: dict) -> None:
        for body in result["sent"]:
            image = Path(body["image_path"])
            self.assertEqual(image.suffix, ".png")
            self.assertFalse(image.exists(), "the temporary reference image is removed")
        if not result["out"].get("interrupted"):
            self.assertIn("hp_mesh.glb", result["files"])
            self.assertIn("base_mesh.glb", result["files"])
            self.assertIn("uv_mesh.glb", result["files"])
            self.assertEqual(result["out"]["max_faces"], result["fields"]["max_faces"])

    # -- setups -------------------------------------------------------------------------------------------

    @staticmethod
    def character_with_layers(t):
        t.seed_tpose(figure())
        d = t.odir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "detail_stamps.json").write_text(json.dumps({"version": 1, "stamps": STAMPS}))
        (d / "texel_stamps.json").write_text(json.dumps({"version": 1, "stamps": TEXEL}))
        for name in ("paint_layer.npz", "paint_base.png", "sculpt_layer.npz", "removed_parts.npz",
                     "baked_raw_src.glb", "bake_seen_src.png", "hp_knife.npz", "textured_mesh.glb", "rigged_mesh.glb"):
            (d / name).write_bytes(b"old")

    # -- the same request and result ----------------------------------------------------------------------

    def test_a_character_with_stamps_and_old_layers(self):
        result = self.run_generate(self.character_with_layers, {"max_faces": 1500, "target_height": 1.6},
                             answers=({"latents": latents()},))
        self.assertEqual(result["sent"][0]["octree"], 256)
        self.assertEqual(result["sent"][0]["steps"], 5)
        self.assertTrue(Path(result["sent"][0]["model_dir"]).samefile(self.srv.models_dir / "hy3d_shape"))
        self.assertIn("hp_knife.npz", result["files"])
        self.assertNotIn("paint_layer.npz", result["files"])
        self.assert_result(result)

    def test_a_prop_on_the_fine_grid_without_latents(self):
        def setup(t):
            code, _, state = t.srv.multipart(CONCEPT + "/concept/upload", "file", "prop.png",
                                               png_bytes(figure(300, alpha=False)))
            t.assertEqual(code, 200, state)
            t.call("POST", CHARACTER + "/props/settings", {"category": "weapon", "view": "auto"})

        result = self.run_generate(setup, {"max_faces": 20000, "mesh_source": "concept", "shape_model": "hy3d"},
                             kind="prop")
        self.assertEqual(result["sent"][0]["octree"], 384)
        self.assertEqual(result["session"]["mesh_source"], "concept")
        self.assert_result(result)

    def test_an_outfit_fits_onto_the_base_and_a_small_picture_is_scaled_up(self):
        def setup(t):
            t.seed_tpose(figure())
            t.call("POST", MESH_GENERATE, {"max_faces": 800})
            c, _, d = t.srv.json("POST", CHARACTER + "/variants/create", {"name": "Armour"})
            t.assertEqual(c, 200, d)
            oid = d["active_variant"]
            t.seed_tpose(figure(96, colour=(150, 120, 30)), oid)
            return oid

        result = self.run_generate(setup, {"max_faces": 900, "target_height": 1.2},
                                   answers=({"latents": latents(3)},))
        self.assertGreater(result["pictures"][0].shape[0], 1024, "scaled up by a whole factor")
        self.assert_result(result)

    def test_low_vram_shape_request_disables_residency(self):
        worker = StandInWorker()
        self.addCleanup(worker.close)
        server = StudioServer(extra_env={"POLYSPRITE_INFER_URL": worker.url, "POLYSPRITE_GPU_MEMORY_TIER": "8"},
                              prepare=_place_models)
        self.addCleanup(server.close)
        worker.default_glb = (server.fixtures_dir / "humanoid.glb").read_bytes()
        project = server.reset_workspace("character")
        folder = server.projects_dir / project["path"] / "variants" / "default" / "lowpoly"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tpose.png").write_bytes(png_bytes(figure()))
        code, _, result = server.json("POST", MESH_GENERATE, {})
        self.assertEqual(code, 200, result)
        self.assertFalse(worker.requests("/hy3d/generate")[0]["keep_loaded"])

    def test_stop_and_refusals(self):
        def setup(t):
            t.seed_tpose(figure())

        result = self.run_generate(setup, {}, answers=({"interrupted": True},))
        self.assertTrue(result["out"]["interrupted"])
        self.assert_result(result)
        self.srv.reset_workspace("character")
        c, _, d = self.srv.json("POST", CHARACTER + "/variants/create", {"name": "Armour"})
        oid = d["active_variant"]
        self.worker.reset()
        for path in (MESH_GENERATE,):
            code, _, data = self.srv.json("POST", path, {"variant": oid})
            self.assertEqual((code, data.get("detail")), (400, "Generate the T-pose of 'Armour' first."))
            code, _, data = self.srv.json("POST", path, {"variant": "nope"})
            self.assertEqual((code, data.get("detail")), (404, "Outfit or variant 'nope' not found."))
            code, _, data = self.srv.json("POST", path, {"mesh_source": "concept"})
            self.assertEqual((code, data.get("detail")),
                             (400, "Upload a reference image on the T-Pose card, or enable the Concept plugin."))
        self.assertEqual(self.worker.requests("/hy3d/generate"), [], "refused before the worker")

    def test_an_agent_job_runs_the_registered_action(self):
        self.srv.reset_workspace("character")
        self.seed_tpose(figure())
        job = self.call("POST", f"{L}/jobs", {"tool": "generate_mesh", "args": {"max_faces": 700}})
        done = self.call("GET", f"{L}/jobs/{job['job_id']}?wait=60")
        self.assertEqual(done["status"], "succeeded", done)
        self.assertEqual(len(self.worker.requests("/hy3d/generate")), 1)
        self.assertEqual(self.srv.project()["data"]["variants"]["default"]["max_faces"], 700)


if __name__ == "__main__":
    unittest.main(verbosity=2)
