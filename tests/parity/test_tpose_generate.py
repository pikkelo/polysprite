"""T-pose generation HTTP contracts: worker requests, retries, temporary files and saved images."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stand_in_worker import StandInWorker, one_figure, two_figures  # noqa: E402
from test_backend_contracts import ROOT, ContractTestBase, StudioServer  # noqa: E402
from test_generate_stand_in import PLACEHOLDER_MODELS  # noqa: E402

MODELS = PLACEHOLDER_MODELS + [
    "anima/loras/pixel_art.safetensors",
    "anima/adapters/front_tpose.safetensors",
    "anima/adapters/alpha.safetensors",
    "anima/adapters/anima_ref_adapter_v2_r64.safetensors",
    "anima/adapters/snapref_v3_fp8.safetensors",
    "anima/vae/alpha_tae.safetensors",
]
class RefWorker(StandInWorker):
    """The stand-in, keeping the reference image each request pointed at (it's deleted after the call)."""

    def __init__(self):
        self.refs: list = []
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self.refs = []

    def _answer_inner(self, endpoint, body):
        slots = body.get("ref_slots") or []
        p = body.get("ref_image_path") or (slots[0].get("image_path") if slots else None)
        if p:
            with Image.open(p) as im:
                self.refs.append(np.asarray(im.convert("RGB")).copy())
        return super()._answer_inner(endpoint, body)


class Shared:
    worker: RefWorker | None = None
    server: StudioServer | None = None


def _place_models(srv: StudioServer) -> None:
    for rel in MODELS:
        p = srv.models_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stand-in")


def start() -> None:
    env = {}
    Shared.worker = RefWorker()
    Shared.server = StudioServer(extra_env={"POLYSPRITE_INFER_URL": Shared.worker.url, **env}, prepare=_place_models)


def stop() -> None:
    if Shared.server is not None:
        Shared.server.close()
        Shared.server = None
    if Shared.worker is not None:
        Shared.worker.close()
        Shared.worker = None


setUpModule, tearDownModule = start, stop


def rim_sheet(size=(1024, 1024)) -> Image.Image:
    """A see-through sheet with one figure and a half-transparent grey rim (what the alpha decoders give)."""
    w, h = size
    a = np.zeros((h, w, 4), np.uint8)
    fig = np.asarray(one_figure(size).convert("RGB"))
    mask = (fig < 200).any(axis=2)
    a[mask] = (60, 40, 90, 255)
    rim = np.zeros_like(mask)
    rim[:, 1:] |= mask[:, :-1]
    rim[:, :-1] |= mask[:, 1:]
    rim &= ~mask
    a[rim] = (190, 190, 190, 120)
    return Image.fromarray(a, "RGBA")


def dark_concept() -> bytes:
    """A concept on a dark backdrop (so the reference is its cutout on white)."""
    img = Image.new("RGB", (512, 512), (20, 22, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([200, 100, 310, 450], fill=(200, 60, 60))
    d.ellipse([215, 40, 295, 110], fill=(230, 190, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def prop_sheet() -> Image.Image:
    img = Image.new("RGB", (1024, 1024), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([300, 420, 760, 640], fill=(120, 80, 40))
    return img


class GenTestBase(ContractTestBase):
    def server(self) -> StudioServer:
        assert Shared.server is not None
        return Shared.server

    def setUp(self) -> None:
        assert Shared.worker is not None
        self.worker = Shared.worker
        self.worker.reset()
        super().setUp()

    def post(self, path: str, body: dict) -> dict:
        code, _, data = self.srv.json("POST", path, body, timeout=120)
        self.assertEqual(code, 200, f"{path}: {data}")
        return data

    def state(self):
        code, _, state = self.srv.json("GET", "/api/plugins/lowpoly/editor/state")
        self.assertEqual(code, 200, state)
        return state

    def workspace(self) -> Path:
        return self.srv.projects_dir / self.srv.project()["path"]

    @staticmethod
    def pixels(p: Path):
        if not p.is_file():
            return None
        with Image.open(p) as im:
            return np.asarray(im.convert("RGBA")).copy()

    def assert_worker_requests(self, run: dict) -> None:
        self.assertEqual(
            len(run["refs"]),
            sum(bool(r.get("ref_image_path") or (r.get("ref_slots") or [])) for r in run["sent"]),
        )
        for sent in run["sent"]:
            self.assertGreater(sent["steps"], 0)
            self.assertTrue(isinstance(sent["prompt"], str) and sent["prompt"])
            paths = [sent[k] for k in ("out_path", "ref_image_path") if sent.get(k)]
            paths += [slot["image_path"] for slot in (sent.get("ref_slots") or []) if slot.get("image_path")]
            for raw in paths:
                path = Path(raw)
                self.assertTrue(path.suffix == ".png", path)
                self.assertFalse(path.exists(), "temporary worker files are removed")
            self.assertTrue(Path(sent["models"]["dit_path"]).is_file())
        for reference in run["refs"]:
            self.assertEqual(reference.shape[2], 3)
            self.assertTrue(reference.shape[0] > 0 and reference.shape[1] > 0)


TPOSE_FILES = ("tpose.png",)
PY = "/api/plugins/lowpoly/tpose/generate"


class TposePortTest(GenTestBase):
    def run_case(self, body: dict, images: list, *, kind="character", prepare=None, oid="default"):
        self.srv.reset_workspace(kind)
        self.upload_concept()
        if prepare:
            prepare()
        self.worker.reset()
        for image in images:
            self.worker.queue("/anima/generate", **({"interrupted":True} if image == "stop" else {"image":image}))
        out = self.post(PY, body)
        directory = self.workspace() / "variants" / oid / "lowpoly"
        run = {"out":out, "sent":self.worker.requests("/anima/generate"), "refs":list(self.worker.refs),
               "files":{f:self.pixels(directory/f) for f in TPOSE_FILES}, "ref_meta":self.state().get("ref_meta"),
               "left":sorted(p.name for p in directory.glob("*") if p.name.startswith(("gen_","tpose_ref")))}
        self.assertEqual(run["sent"][0]["seed"], body["seed"])
        return run

    def assert_generation(self, run: dict) -> None:
        self.assert_worker_requests(run)
        self.assertEqual(run["left"], [])
        if run["out"].get("interrupted"):
            self.assertTrue(all(image is None for image in run["files"].values()))
            return
        image = run["files"]["tpose.png"]
        self.assertIsNotNone(image)
        self.assertEqual(image.shape[2], 4)
        self.assertTrue((image[...,3] > 0).any())

    def test_front_view_with_identity(self):
        def ident():
            code, _, d = self.srv.json("POST", "/api/plugins/concept/character/meta",
                                       {"gender_tag": "1boy", "appearance_tags": "silver hair, red cape"})
            self.assertEqual(code, 200, d)

        run = self.run_case({"seed": 11, "prompt": "red cape, dark blue eyes"}, [one_figure((768, 1024))], prepare=ident)
        self.assert_generation(run)


    def test_single_view_cut_out_by_the_alpha_decoder(self):
        run = self.run_case({"seed": 13, "lora_strength": 0.7, "cfg": 1.3, "steps": 6,
                              "ref_megapixels": 0.6, "ref_strength": 0.8, "sampler": "heun"}, [rim_sheet()])
        self.assertIsNotNone(run["sent"][0]["alpha_tae_path"])
        self.assert_generation(run)

    def test_two_figures_keep_the_one_run_and_warn(self):
        run = self.run_case({"seed": 14}, [two_figures(), one_figure()])
        self.assertEqual(len(run["sent"]), 1)
        self.assertIn("2 figures", run["out"]["tpose_warning"])
        self.assert_generation(run)

    def test_stop_before_a_sheet_changes_nothing(self):
        run = self.run_case({"seed": 16, }, ["stop"])
        self.assertTrue(run["out"]["interrupted"])
        self.assert_generation(run)

    def test_without_background_removal(self):
        run = self.run_case({"seed": 17, "remove_bg": False, "width": 768, "height": 896,
                              "lora_file": ""}, [one_figure((768, 896))])
        self.assert_generation(run)


    def test_megapixels_preserve_the_selected_ratio(self):
        run = self.run_case({"seed": 29, "aspect": "3:4", "megapixels": 0.6}, [one_figure((672, 896))])
        self.assertEqual((run["sent"][0]["width"], run["sent"][0]["height"]), (672, 896))
        self.assertEqual(run["out"]["ref_meta"]["megapixels"], 0.6)
        self.assert_generation(run)

    def test_a_prop_clean_view(self):
        run = self.run_case({"seed": 18}, [prop_sheet()], kind="prop")
        self.assertEqual(len(run["sent"]), 1)
        self.assert_generation(run)

    def test_a_concept_on_a_dark_backdrop(self):
        def dark():
            code, _, d = self.srv.multipart("/api/plugins/concept/concept/upload", "file", "dark.png", dark_concept())
            self.assertEqual(code, 200, d)

        run = self.run_case({"seed": 19, "ref_source": "concept"}, [one_figure()], prepare=dark)
        self.assert_generation(run)

    def test_a_cloth_swap_with_its_outfit_prompt(self):
        def outfit():
            self.worker.queue("/anima/generate", image=one_figure())
            self.post(PY, {"seed":20, })
            code, _, out = self.srv.json("POST", "/api/plugins/lowpoly/variants/create", {"name":"Knight"})
            self.assertEqual(code, 200, out)
            self.oid = out["active_variant"]
        self.srv.reset_workspace("character")
        self.upload_concept()
        outfit()
        self.worker.reset()
        self.worker.queue("/anima/generate", image=one_figure())
        out = self.post(PY, {"variant":self.oid, "mode":"cloth_swap", "outfit_prompt":" silver armor ", "outfit_negative":"red",
                             "swap_lora_3d_strength":0.6})
        directory = self.workspace() / "variants" / self.oid / "lowpoly"
        run = {"out":out, "sent":self.worker.requests("/anima/generate"), "refs":list(self.worker.refs),
               "files":{f:self.pixels(directory/f) for f in TPOSE_FILES}, "ref_meta":self.state().get("ref_meta"), "left":[]}
        self.assertEqual(out["mode_used"], "cloth_swap")
        self.assertIn("silver armor", run["sent"][0]["prompt"])
        self.assert_generation(run)

    def test_refusals(self):
        self.srv.reset_workspace("character")
        code, _, data = self.srv.json("POST", PY, {})
        self.assertEqual(code, 400, data)
        code, _, data = self.srv.json("POST", PY, {"variant": "nope"})
        self.assertEqual(code, 404, data)
        self.upload_concept()
        self.allow_engine_error("Diffusion model not found")
        code, _, data = self.srv.json("POST", PY, {"unet_name": "not-there.safetensors"})
        self.assertEqual((code, data["code"]), (400, "unavailable"), data)
        self.assertIn("not found", data["detail"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
