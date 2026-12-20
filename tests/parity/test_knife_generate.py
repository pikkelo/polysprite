"""Knife-cut HTTP contracts with a stand-in worker: cut lists, rig carry, Stop and refusals.

Runs offline against the sandbox Studio Kernel and CPU kernels.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import StandInWorker  # noqa: E402
from test_backend_contracts import ContractTestBase, StudioServer  # noqa: E402
from test_mesh_generate import CHARACTER, CONCEPT, _place_models, figure, latents, png_bytes  # noqa: E402
from rig_stand_in import stage_models  # noqa: E402


def apply_preview(server, result):
    code, _, applied = server.json("POST", f"{CHARACTER}/mesh/rig/accept", {"candidate_id": result["candidate_id"]})
    assert code == 200, applied
    return applied

KNIFE_SET = f"{CHARACTER}/mesh/knife-set"
REMESH = "/hy3d/remesh"
CUT_A = {"eye": [0.0, 1.3, 2.0], "r0": [0.4, 1.3, -1.0], "r1": [-0.4, 1.3, -1.0], "dmin": 0.5, "dmax": 3.0,
         "gap": 0.02}
CUT_B = {"eye": [2.0, 0.9, 0.0], "r0": [-1.0, 0.95, 0.3], "r1": [-1.0, 0.85, -0.3], "dmin": 0.2, "dmax": 4.0,
         "gap": 0.1, "enabled": False}  # the gap clamps to 0.06; kept but not carved
CUT_C = {"eye": [0.0, 0.2, 2.0], "r0": [0.2, 0.25, -1.0], "r1": [-0.2, 0.15, -1.0], "dmin": 0.3, "dmax": 3.5}


class KnifeWorker(StandInWorker):
    """The stand-in, also answering /hy3d/remesh from a queue (with `carved` when given), and keeping the
    latents file each re-carve was given (the route removes it after)."""

    def __init__(self):
        self.latent_files: list = []
        super().__init__()

    def queue_remesh(self, **answer) -> None:
        with self._lock:
            self._answers[REMESH].append(answer)

    def _answer_inner(self, endpoint, body):
        if endpoint != REMESH:
            return super()._answer_inner(endpoint, body)
        p = Path(body.get("latent_bin", ""))
        self.latent_files.append(p.read_bytes() if p.is_file() else None)
        with self._lock:
            peek = self._answers[REMESH][0] if self._answers[REMESH] else {}
        carved = peek.get("carved")
        code, out = super()._answer_inner(endpoint, body)
        if code == 200 and carved is not None and not out.get("interrupted"):
            out["carved"] = carved
        return code, out


_WORKER: KnifeWorker | None = None
_SERVER: StudioServer | None = None


def prepare_models(server):
    _place_models(server)
    stage_models(server.models_dir, server.data_dir)


def setUpModule() -> None:
    global _WORKER, _SERVER
    _WORKER = KnifeWorker()
    unittest.addModuleCleanup(_WORKER.close)
    env = {"POLYSPRITE_INFER_URL": _WORKER.url, "POLYSPRITE_GPU_MEMORY_TIER": "8"}
    _SERVER = StudioServer(rigging=True, extra_env=env, prepare=prepare_models)
    unittest.addModuleCleanup(_SERVER.close)
    _WORKER.default_glb = (_SERVER.fixtures_dir / "humanoid.glb").read_bytes()


class KnifeSetPort(ContractTestBase):
    maxDiff = None

    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.reset_worker()
        super().setUp()

    def reset_worker(self) -> None:
        self.worker.reset()
        self.worker.latent_files.clear()

    def call(self, method, path, body=None, want=200):
        code, _, data = self.srv.json(method, path, body, timeout=180.0)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        return data

    def odir(self, oid="default") -> Path:
        project = self.srv.project()
        return self.srv.projects_dir / project["path"] / "variants" / oid / "lowpoly"

    def snapshot(self, oid="default") -> dict:
        out = {}
        d = self.odir(oid)
        for p in sorted(d.rglob("*")) if d.is_dir() else []:
            if p.is_file():
                rel = p.relative_to(d).as_posix()
                out[rel] = p.read_bytes()
        return out

    # -- setups -------------------------------------------------------------------------------------------

    def generated(self, kind="character", oid="default", tokens=5, max_faces=900):
        body = {"max_faces": max_faces, "variant": oid}
        if kind == "prop":
            code, _, data = self.srv.multipart(f"{CONCEPT}/concept/upload", "file", "prop.png",
                                              png_bytes(figure(300, alpha=False)))
            self.assertEqual(code, 200, data)
            self.call("POST", f"{CHARACTER}/props/settings", {"category": "weapon", "view": "auto"})
            body["mesh_source"] = "concept"
        else:
            directory = self.odir(oid)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "tpose.png").write_bytes(png_bytes(figure()))
        self.worker.queue("/hy3d/generate", latents=latents(tokens))
        self.call("POST", f"{CHARACTER}/mesh/generate", body)

    def run_knife(self, setup, body: dict, *, kind="character", answers=(), want=200):
        self.srv.reset_workspace(kind)
        self.reset_worker()
        outfit_id = setup(self)
        oid = outfit_id or "default"
        if outfit_id:
            body = {**body, "variant": outfit_id}
        before = self.snapshot(oid)
        self.reset_worker()
        for a in answers:
            self.worker.queue_remesh(**a)
        out = self.call("POST", KNIFE_SET, body, want=want)
        sent = self.worker.requests(REMESH)
        for req in sent:
            lat, out_glb = Path(req["latent_bin"]), Path(req["out_glb"])
            self.assertEqual((lat.suffix, out_glb.suffix), (".bin", ".glb"))
            self.assertFalse(lat.exists() or out_glb.exists(), "the temporary files are removed")
        fields = self.srv.project()["data"]["variants"][oid]
        return {"out": out, "sent": sent, "latents": list(self.worker.latent_files),
                "before": before, "files": self.snapshot(oid), "fields": fields}

    def test_a_character_with_a_kept_disabled_cut(self):
        result = self.run_knife(lambda t: t.generated(), {"cuts": [CUT_A, CUT_B, CUT_C], "max_faces": 700},
                            answers=({"carved": 4321},))
        info = result["out"]["knife_info"]
        self.assertEqual((info["carved_voxels"], info["applied_cuts"], info["active_cuts"]), (4321, 3, 2))
        self.assertEqual(result["out"]["knife_applied"], 3)
        self.assertEqual(len(result["sent"][0]["cuts_raw"]), 2)
        self.assertTrue(Path(result["sent"][0]["model_dir"]).samefile(self.srv.models_dir / "hy3d_shape"))
        saved = np.frombuffer(latents(), dtype="<f4").astype("<f2").astype("<f4")
        self.assertEqual(result["latents"], [saved.tobytes()])
        self.assertNotEqual(result["files"]["hp_knife.npz"], result["before"]["hp_knife.npz"], "the new list saved")
        self.assertEqual(result["fields"]["max_faces"], 700)

    def test_a_prop_then_every_cut_removed(self):
        def setup(t):
            t.generated("prop")
            t.worker.queue_remesh()
            t.call("POST", KNIFE_SET, {"cuts": [CUT_A]})

        result = self.run_knife(setup, {"cuts": []}, kind="prop")
        self.assertEqual(result["out"]["knife_info"]["separated"], [])
        self.assertFalse(result["out"]["knife_info"]["all_separated"])
        self.assertEqual(result["sent"][0]["cuts_raw"], [])

    def test_an_outfit_keeps_its_own_budget(self):
        def setup(t):
            t.generated(max_faces=800)
            c, _, d = t.srv.json("POST", f"{CHARACTER}/variants/create", {"name": "Armour"})
            t.assertEqual(c, 200, d)
            oid = d["active_variant"]
            t.generated(oid=oid, tokens=3, max_faces=650)
            return oid

        result = self.run_knife(setup, {"cuts": [CUT_C]})
        self.assertEqual(result["fields"]["max_faces"], 650)

    def test_low_vram_does_not_keep_shape_model_loaded(self):
        result = self.run_knife(lambda t: t.generated(), {"cuts": [CUT_A]})
        self.assertFalse(result["sent"][0]["keep_loaded"])

    def test_a_rigged_outfit_is_rebuilt_and_re_rigged(self):
        def setup(t):
            t.generated()
            apply_preview(t.srv, t.call("POST", f"{CHARACTER}/mesh/rig", {}))

        result = self.run_knife(setup, {"cuts": [CUT_A]})
        self.assertIn("rigged_mesh.glb", result["files"])

    # -- Stop and refusals --------------------------------------------------------------------------------

    def test_stop_leaves_the_outfit_as_it_was(self):
        result = self.run_knife(lambda t: t.generated(), {"cuts": [CUT_A]}, answers=({"interrupted": True},))
        self.assertEqual(result["out"], {"interrupted": True})
        self.assertEqual(result["files"], result["before"])

    def test_a_worker_failure(self):
        self.allow_engine_error(r"\[HTTP\] POST .+ 500 .*: out of memory")
        result = self.run_knife(lambda t: t.generated(), {"cuts": [CUT_A]}, answers=({"error": "out of memory"},), want=500)
        self.assertEqual(result["out"]["code"], "out_of_memory")
        self.assertIn("out of memory", result["out"]["detail"])
        self.assertEqual(result["files"], result["before"])

    def test_refusals_before_the_worker(self):
        self.srv.reset_workspace("character")
        self.reset_worker()
        for body, want, detail in (
                ({"cuts": [CUT_A]}, 400,
                 "Knife cuts require a mesh this app can cut. Re-generate the mesh, or use Make Solid."),
                ({"cuts": [CUT_A], "variant": "nope"}, 404, "Outfit not found."),
                ({"cuts": [{"eye": [0, 0]}]}, 400, None)):
            with self.subTest(body=body):
                code, _, data = self.srv.json("POST", KNIFE_SET, body)
                self.assertEqual(code, want, data)
                if detail:
                    self.assertEqual(data["detail"], detail)
        self.assertEqual(self.worker.requests(REMESH), [], "refused before the worker")


if __name__ == "__main__":
    unittest.main(verbosity=2)
