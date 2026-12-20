"""Concept generation HTTP contracts: worker payloads, preserved images, cancellation and GPU serialization."""

from __future__ import annotations

import io
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import StandInWorker  # noqa: E402
from test_backend_contracts import ROOT, ContractTestBase, StudioServer  # noqa: E402
from test_generate_stand_in import PLACEHOLDER_MODELS  # noqa: E402

# The adapters and decoders the concept route looks for (src-tauri/src/studio/config.rs), so every branch
# of the request (RGBA, pixel decoder, alpha decoder) is reachable.
MODELS = PLACEHOLDER_MODELS + [
    "anima/loras/pixel_art.safetensors",
    "anima/loras/soft_anime.safetensors",
    "anima/adapters/alpha.safetensors",
    "anima/vae/pixel_tae.safetensors",
    "anima/vae/pixel_alpha_tae.safetensors",
    "anima/vae/alpha_tae.safetensors",
]
PY = "/api/plugins/concept/concept/generate"

_WORKER: StandInWorker | None = None
_SERVER: StudioServer | None = None


class DiagnosticWorker(StandInWorker):
    def _answer_inner(self, endpoint, body):
        status, result = super()._answer_inner(endpoint, body)
        if endpoint == "/anima/generate":
            result = {**result, "seed": body["seed"], "out_path": body["out_path"],
                      "diagnostic": {"sampler": body.get("sampler"), "_worker_marker": "private"}}
        return status, result


def _place_models(srv: StudioServer) -> None:
    for rel in MODELS:
        p = srv.models_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stand-in")


def setUpModule() -> None:
    global _WORKER, _SERVER
    env = {}
    _WORKER = DiagnosticWorker()
    _SERVER = StudioServer(extra_env={"POLYSPRITE_INFER_URL": _WORKER.url, **env}, prepare=_place_models)


def tearDownModule() -> None:
    global _WORKER, _SERVER
    if _SERVER is not None:
        _SERVER.close()
        _SERVER = None
    if _WORKER is not None:
        _WORKER.close()
        _WORKER = None


def rim_figure(size=256) -> Image.Image:
    """A transparent sheet: a solid figure with a half-transparent grey rim (what the alpha decoders give)."""
    a = np.zeros((size, size, 4), np.uint8)
    q = size // 4
    a[q:3 * q, q + 8:3 * q - 8] = (60, 40, 90, 255)
    a[q - 3:q, q + 8:3 * q - 8] = (190, 190, 190, 140)
    a[3 * q:3 * q + 3, q + 8:3 * q - 8] = (200, 200, 200, 60)
    a[q + 20:q + 40, q - 2:q + 8] = (170, 170, 170, 200)
    return Image.fromarray(a, "RGBA")


def on_white(size=256) -> Image.Image:
    """An opaque sheet: a figure on white (no alpha adapter output)."""
    img = Image.new("RGB", (size, size), (250, 250, 250))
    img.paste((60, 40, 90), (size // 3, size // 5, 2 * size // 3, 4 * size // 5))
    return img


class ConceptPortTest(ContractTestBase):
    def server(self) -> StudioServer:
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        assert _WORKER is not None
        self.worker = _WORKER
        self.worker.reset()
        super().setUp()

    def state(self):
        code, _, state = self.srv.json("GET", "/api/plugins/concept/state")
        self.assertEqual(code, 200, state)
        return state

    def generate(self, path: str, body: dict) -> dict:
        code, _, data = self.srv.json("POST", path, body)
        self.assertEqual(code, 200, f"{path}: {data}")
        return data

    def image(self, which: str) -> np.ndarray:
        code, _, data = self.srv.raw("GET", f"/api/plugins/concept/download/concept?which={which}")
        self.assertEqual(code, 200)
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))

    def cutout(self):
        """The cutout editor's layer as an RGBA array (None when not made)."""
        import base64

        code, _, d = self.srv.json("GET", "/api/plugins/concept/cutout/layers?target=concept")
        self.assertEqual(code, 200, d)

        def dec(b):
            if not b:
                return None
            return np.asarray(Image.open(io.BytesIO(base64.b64decode(b.split(",")[-1]))).convert("RGBA"))

        return dec(d.get("cutout_b64"))

    def run_case(self, body: dict, image: Image.Image, *, kind="character", identity=None):
        self.srv.reset_workspace(kind)
        if identity:
            code, _, out = self.srv.json("POST", "/api/plugins/concept/character/meta", identity)
            self.assertEqual(code, 200, out)
        self.worker.queue("/anima/generate", image=image)
        out = self.generate(PY, body)
        run = {"out":out, "sent":self.worker.requests("/anima/generate")[-1],
               "concept":self.image("concept"), "cutout":self.cutout(),
               "meta":self.state().get("meta"), "post_cfg":self.state().get("post_cfg")}
        self.assertEqual(run["sent"]["seed"], body["seed"])
        self.assertEqual(run["out"]["seed"], body["seed"])
        for key, default in (("width",704),("height",704),("steps",8),("sampler","euler")):
            self.assertEqual(run["sent"][key], body.get(key, default))
        self.assertEqual(out["size"], [run["concept"].shape[1], run["concept"].shape[0]])
        for key in ("dit_path","text_path","vae_path"):
            self.assertTrue(Path(run["sent"]["models"][key]).is_file())
        path = Path(run["sent"]["out_path"])
        self.assertTrue(path.suffix == ".png")
        self.assertFalse(path.exists(), "the worker output is cleaned up")
        cut = run["cutout"]
        if cut is not None:
            if (body.get("post_cfg") or {}).get("remove_bg") is False:
                self.assertTrue((run["concept"][...,3] == 255).all(), "background removal stays off in the rendered image")
                self.assertTrue((cut[...,3] == 0).any(), "the automatic cutout remains available for editing")
            else:
                self.assertTrue((cut[...,3] == 0).any() and (cut[...,3] > 0).any())
        return run

    # -- the same request and result ------------------------------------------------------------------

    def test_defaults_with_identity_and_the_pixel_decoder(self):
        """RGBA through the pixel decoders: the semi-transparent rim is cleaned the same way."""
        run = self.run_case({"prompt": "1girl, red dress, Stylish catgirl wearing streetwear", "seed": 41},
                             rim_figure(), identity={"gender_tag": "1boy", "appearance_tags": "silver hair, red cape"})
        self.assertTrue(run["out"]["used_pixel_tae"])
        self.assertIn("silver hair", run["sent"]["prompt"])
        self.assertIsNotNone(run["sent"]["pixel_alpha_tae_path"])

    def test_the_alpha_decoder_when_the_grid_is_off(self):
        run = self.run_case({"seed": 42, "post_cfg": {"grid_mode": "none"}, "lora_strength": 0.7, "cfg": 1.3,
                              "steps": 6, "width": 512, "height": 768, "sampler": "heun"}, rim_figure())
        self.assertIsNotNone(run["sent"]["alpha_tae_path"])
        self.assertIsNone(run["sent"]["pixel_tae_path"])

    def test_pixel_art_and_extra_style_stack_in_the_worker_request(self):
        style = "loras/soft_anime.safetensors"
        run = self.run_case({"seed": 46, "extra_lora_file": style, "extra_lora_strength": 0.6}, rim_figure())
        self.assertEqual(len(run["sent"]["loras"]), 2)
        self.assertTrue(run["sent"]["loras"][1]["path"].replace("\\", "/").endswith(style))
        self.assertAlmostEqual(run["sent"]["loras"][1]["strength"], 0.6, places=6)
        self.assertEqual(run["meta"]["extra_lora_file"], style)
        run = self.run_case({"seed": 47, "lora_file": "", "extra_lora_file": style}, rim_figure())
        self.assertEqual(len(run["sent"]["loras"]), 1)
        self.assertTrue(run["sent"]["loras"][0]["path"].replace("\\", "/").endswith(style))
        run = self.run_case({"seed": 48, "style_x": -1.5, "style_y": 1.0}, rim_figure())
        self.assertEqual(len(run["sent"]["loras"]), 1)
        self.assertTrue(run["sent"]["loras"][0]["path"].replace("\\", "/").endswith("pixel_art.safetensors"))
        self.assertAlmostEqual(run["sent"]["loras"][0]["strength"], 1.0, places=6)
        self.assertIn("(game asset look:1.50)", run["sent"]["prompt"])
        self.assertIn("(layered rendering:1.00)", run["sent"]["prompt"])
        self.assertAlmostEqual(run["meta"]["style_x"], -1.5, places=6)
        self.assertAlmostEqual(run["meta"]["style_y"], 1.0, places=6)

    def test_no_cutout_no_lora_and_a_named_model(self):
        run = self.run_case({"seed": 43, "lora_file": "", "post_cfg": {"remove_bg": False},
                              "unet_name": " anima-turbo-v1.1.safetensors ", "use_identity": False,
                              "negative": "blurry"}, on_white())
        self.assertEqual(run["sent"]["loras"], [])
        self.assertIsNone(run["sent"]["alpha_adapter_path"])

    def test_an_opaque_image_is_cut_out_the_same_way(self):
        """No alpha in the answer (the request wanted it): the background removal makes the cutout."""
        run = self.run_case({"seed": 44}, on_white())

    def test_a_prop(self):
        run = self.run_case({"seed": 45, "post_cfg": {"remove_bg": True}}, on_white(), kind="prop",
                             identity={"category": "weapon", "appearance_tags": "rusty sword", "view": "auto"})
        self.assertIn("weapon focus", run["sent"]["prompt"])

    def test_stop_and_a_missing_model(self):
        self.srv.reset_workspace("character")
        self.worker.queue("/anima/generate", interrupted=True)
        out = self.generate(PY, {"seed": 46})
        self.assertTrue(out["interrupted"])
        self.allow_engine_error(r"concept/generate 400 .*Diffusion model not found")
        code, _, data = self.srv.json("POST", PY, {"unet_name": "not-there.safetensors"})
        self.assertEqual((code, data["code"]), (400, "unavailable"), data)
        self.assertIn("not found", data["detail"])
        self.assertEqual(len(self.worker.requests("/anima/generate")), 1, "refused before the worker")

    # -- the GPU turn ------------------------------------------------------------------------------------

    def _overlap(self, first: tuple[str, dict], second: tuple[str, dict]) -> None:
        """Start the second action while the first is waiting for its worker response."""
        self.srv.reset_workspace("character")
        self.generate(PY, {"seed": 50})  # a concept for the T-pose
        self.worker.reset()
        self.worker.queue("/anima/generate", delay=1.0)
        results = {}

        def run(name, path, body):
            results[name] = self.srv.json("POST", path, body, timeout=60)

        t1 = threading.Thread(target=run, args=("first", *first))
        t1.start()
        deadline = time.monotonic() + 10
        while not self.worker.timings("/anima/generate") and not self.worker.requests("/anima/generate"):
            self.assertLess(time.monotonic(), deadline, "the first step never reached the worker")
            time.sleep(0.02)
        t2 = threading.Thread(target=run, args=("second", *second))
        t2.start()
        t1.join(60)
        t2.join(60)
        self.assertEqual(results["first"][0], 200, results["first"])
        self.assertEqual(results["second"][0], 200, results["second"])
        times = sorted(self.worker.timings("/anima/generate"))
        requests = self.worker.requests("/anima/generate")
        self.assertEqual(len(times), len(requests))
        by_seed = {request["seed"]: time for request, time in zip(requests, times)}
        second_start = by_seed[second[1]["seed"]][0]
        previous_end = max(end for start, end in times if start < second_start)
        self.assertGreaterEqual(second_start, previous_end)
        for key, bounds in [("first", lambda start: start < second_start),
                            ("second", lambda start: start >= second_start)]:
            meta = results[key][2]["last_run"]
            self.assertEqual(meta["endpoint"], "/anima/generate")
            self.assertGreater(meta["elapsed_s"], 0)
            diag = meta["result"]
            self.assertTrue(bounds(by_seed[diag["seed"]][0]), (key, diag))
            self.assertNotIn("out_path", diag)
            self.assertNotIn("_worker_marker", diag["diagnostic"])

    def test_tpose_waits_while_concept_holds_the_gpu(self):
        self._overlap((PY, {"seed": 51}), ("/api/plugins/lowpoly/tpose/generate", {"seed": 61}))

    def test_concept_waits_while_tpose_holds_the_gpu(self):
        self._overlap(("/api/plugins/lowpoly/tpose/generate", {"seed": 62}), (PY, {"seed": 52}))

    def test_an_agent_job_runs_the_plugin_action_under_its_turn(self):
        """The agent job invokes the same concept action under its held GPU turn."""
        self.srv.reset_workspace("character")
        code, _, job = self.srv.json("POST", "/api/lite/jobs", {"action": "concept.generate", "args": {"seed": 53}})
        self.assertEqual(code, 200, job)
        code, _, done = self.srv.json("GET", f"/api/lite/jobs/{job['job_id']}?wait=30", timeout=60)
        self.assertEqual(code, 200, done)
        self.assertEqual(done["status"], "succeeded", done)
        self.assertEqual(len(self.worker.requests("/anima/generate")), 1)
        self.assertEqual(self.worker.requests("/anima/generate")[0]["seed"], 53)


if __name__ == "__main__":
    unittest.main(verbosity=2)
