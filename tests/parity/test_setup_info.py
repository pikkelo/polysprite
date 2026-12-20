"""CPU HTTP contracts for model inspection, model-folder changes and OS action guards."""

from __future__ import annotations

import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_fixture import install_language, APP_MODEL, fake_gguf
from rig_stand_in import stage_binary
from test_backend_contracts import ROOT, StudioServer  # noqa: E402

FILES = [
    "anima/anima-turbo-v1.1-q8_0.gguf",
    "anima/extra/anima-q4.gguf",
    "anima/qwen_3_06b_base.safetensors", "anima/vae/alpha_tae.safetensors",
    "anima/loras/pixel_art.safetensors",
    "anima/adapters/anima_ref_adapter_v2_r64.safetensors", "anima/adapters/snapref_v3_fp8.safetensors", "anima/adapters/mvpaint.safetensors",
    "anima/adapters/anima-vace-depth.safetensors", "anima/other-controlnet.safetensors",
    "hy3d_shape/dit_turbo_q8_0.gguf",
]


def _prepare(srv) -> None:
    for rel in FILES:
        p = srv.models_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    fake_gguf(srv.models_dir.joinpath(*APP_MODEL))
    stage_binary(srv.models_dir.joinpath(*APP_MODEL), 3106738272, srv.models_dir.joinpath(*APP_MODEL).read_bytes())
    stage_binary(srv.models_dir.joinpath(*APP_MODEL[:-1], "mmproj-F16.gguf"), 985654080)
    for name in ("broken", "leftover", "alpha.bak"):
        (srv.projects_dir / name).mkdir(parents=True, exist_ok=True)
    (srv.projects_dir / "broken" / "project.json").write_text("{nope", encoding="utf-8")


class SetupInfoTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer(extra_env={"POLYSPRITE_MODELS_ROOT": ""}, build_fixtures=False, prepare=_prepare)
        install_language(cls.srv)

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def models(self):
        code, _, result = self.srv.json("GET", "/api/lite/models")
        self.assertEqual(code, 200, result)
        self.has_builtin = result["has_builtin"]
        return {item["id"]: item for item in result["models"]}

    def test_setup_models_and_projects_describe_disk_contents(self):
        models = self.models()
        anima = models["anima"]
        self.assertFalse(anima["installed"])
        unet = next(file for file in anima["files"] if file["rel_path"] == "anima-turbo-v1.1-q8_0.gguf")
        self.assertTrue(unet["damaged"])
        self.assertFalse(unet["present"])
        self.assertEqual(unet["size_bytes"], 1)
        self.assertFalse(models["hy3d_shape"]["installed"])

        code, _, plugins = self.srv.json("GET", "/api/lite/plugins")
        self.assertEqual(code, 200, plugins)
        self.assertTrue(next(p for p in plugins["plugins"] if p["name"] == "language")["loaded"])
        if self.has_builtin:
            llm = models["llm"]
            self.assertEqual(llm["owner"], "plugin:language")
            self.assertEqual(Path(llm["dir"]), self.srv.models_dir.joinpath(*APP_MODEL[:-1]))
            self.assertEqual({f["rel_path"] for f in llm["files"]}, {APP_MODEL[-1], "mmproj-F16.gguf"})
            self.assertTrue(llm["installed"])
        else:
            self.assertNotIn("llm", models)
        self.assertEqual(self.srv.json("GET", "/api/studio/models")[0], 404)

        code, _, created = self.srv.json("POST", "/api/lite/projects/create", {"kind": "prop", "title": "alpha"})
        self.assertEqual(code, 200, created)
        code, _, result = self.srv.json("GET", "/api/lite/projects")
        self.assertEqual(code, 200, result)
        projects = {entry["path"]: entry.get("project_kind") for entry in result["entries"] if entry["kind"] == "project"}
        self.assertEqual(projects, {"alpha": "prop", "broken": None})
        self.assertNotEqual(self.srv.json("POST", "/api/lite/projects/open", {"path": "broken"})[0], 200)

    def test_models_folder_change_applies_to_status_and_model_list(self):
        other = self.srv.sandbox / "other-models"
        other.mkdir()
        try:
            code, _, result = self.srv.json("POST", "/api/setup/models-root", {"models_root": str(other)})
            self.assertEqual(code, 200, result)
            self.assertEqual(Path(result["models_root"]), other / "models")
            models = self.models()
            self.assertEqual(Path(models["anima"]["dir"]), other / "models" / "anima")
            self.assertFalse(any(file["present"] for file in models["anima"]["files"]))
            code, _, err = self.srv.json("POST", "/api/setup/models-root", {"models_root": str(other / "x" / "y")})
            self.assertEqual(code, 400, err)
        finally:
            self.srv.json("POST", "/api/setup/models-root", {"models_root": str(self.srv.sandbox)})

    def test_shape_lookup_uses_a_complete_override_before_the_cache_root(self):
        manifest = tomllib.loads((ROOT / "plugins/hunyuan3d/plugin.toml").read_text(encoding="utf-8"))
        files = manifest["models"]["hy3d_shape"]["files"]
        with tempfile.TemporaryDirectory(dir=self.srv.sandbox) as tmp:
            override = Path(tmp) / "shape-override"
            override.mkdir()
            cache = None

            def prepare(srv):
                nonlocal cache
                cache = srv.sandbox / "hy3d_shape"
                cache.mkdir()
                for file in files:
                    stage_binary(cache / file["path"], file["size_bytes"])
                for file in files[:-1]:
                    stage_binary(override / file["path"], file["size_bytes"])

            srv = StudioServer(extra_env={"POLYSPRITE_HY3D_SHAPE_DIR": str(override)},
                               build_fixtures=False, prepare=prepare)
            self.addCleanup(srv.close)

            def shape():
                code, _, result = srv.json("GET", "/api/lite/models")
                self.assertEqual(code, 200, result)
                return next(item for item in result["models"] if item["id"] == "hy3d_shape")

            self.assertTrue(shape()["installed"])
            self.assertTrue(Path(shape()["dir"]).samefile(cache))
            stage_binary(override / files[-1]["path"], files[-1]["size_bytes"])
            self.assertTrue(Path(shape()["dir"]).samefile(override))

    def test_link_and_folder_guards(self):
        for bad in ("javascript:alert(1)", "file:///C:/Windows/win.ini", "https://example.com/a b",
                    'https://example.com/"&calc|x', "https://example.com/" + "a" * 500, ""):
            code, _, err = self.srv.json("POST", "/api/open-url", {"url": bad})
            self.assertEqual(code, 400, (bad, err))
        code, _, body = self.srv.json("POST", "/api/open-url", {"url": "https://example.com"})
        self.assertEqual((code, body), (200, {"ok": True, "url": "https://example.com"}))
        for bad in ("../etc", "system", "projects", ""):
            self.assertEqual(self.srv.json("POST", "/api/open-folder", {"which": bad})[0], 400, bad)
        code, _, body = self.srv.json("POST", "/api/open-folder", {"which": "logs"})
        self.assertEqual((code, Path(body["folder"])), (200, self.srv.logs_dir))
        code, _, body = self.srv.json("POST", "/api/open-folder", {"which": "logs", "file": "../settings.json"})
        self.assertEqual((code, body["ok"], body["file"]), (200, True, None))
        code, _, _ = self.srv.raw("POST", "/api/open-url", b'{"url": "https://example.com"}',
                                  headers={"Host": "evil.example", "Content-Type": "application/json"})
        self.assertEqual(code, 403)
        code, _, _ = self.srv.raw("POST", "/api/open-folder", b'{"which": "logs"}',
                                  headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
        self.assertEqual(code, 403)

    def test_reveal_project_and_folder_stays_inside_projects(self):
        folder = self.srv.projects_dir / "reveal"
        folder.mkdir()
        self.addCleanup(self.srv.json, "POST", "/api/lite/folders/delete", {"path": "reveal"})
        code, _, project = self.srv.json("POST", "/api/lite/projects/create", {
            "kind": "prop", "title": "Box", "folder": "reveal",
        })
        self.assertEqual(code, 200, project)

        def reveal(which, path):
            return self.srv.json("POST", "/api/open-folder", {"which": which, "path": path})

        for which, path, target in (("project", project["path"], folder / "Box"),
                                    ("project-folder", "reveal", folder)):
            code, _, body = reveal(which, path)
            self.assertEqual(code, 200, body)
            self.assertEqual(Path(body["file"]), target)
            self.assertEqual(Path(body["folder"]), target.parent)
            self.assertEqual(reveal(which, "../")[0], 400)
            self.assertEqual(reveal(which, str(self.srv.projects_dir))[0], 400)
        self.assertEqual(reveal("project", "reveal")[0], 404)
        self.assertEqual(reveal("project-folder", project["path"])[0], 400)

    def test_pending_report_guards_current_project_switches(self):
        create = "/api/lite/projects/create"
        open_project = "/api/lite/projects/open"
        pending = "/api/lite/projects/pending"
        agent = {"X-Polysprite-Actor": "agent"}

        def create_project(title):
            code, _, body = self.srv.json("POST", create, {"kind": "prop", "title": title})
            self.assertEqual(code, 200, body)
            path = body["path"]
            self.addCleanup(self.srv.json, "POST", "/api/lite/projects/delete", {"path": path})
            return path

        first = create_project("Pending test")
        active = create_project("Active edits")
        self.assertEqual(self.srv.json("POST", pending, {"path": active, "count": 2}, headers=agent)[0], 403)
        self.assertEqual(self.srv.json("POST", pending, {"path": active, "count": -1})[0], 400)
        self.assertEqual(self.srv.json("POST", pending, {"path": active, "count": 2})[0], 200)
        self.assertEqual(self.srv.json("POST", pending, {"path": first, "count": 0})[0], 200)
        code, _, body = self.srv.json("POST", open_project, {"path": first}, headers=agent)
        self.assertEqual(code, 409, body)
        self.assertEqual(body["code"], "pending_edits")
        self.assertEqual(self.srv.json("POST", create, {"kind": "prop"}, headers=agent)[0], 409)
        self.assertEqual(self.srv.json("POST", "/api/lite/projects/rename", {"path": active, "name": "Renamed"}, headers=agent)[0], 409)
        self.assertEqual(self.srv.json("POST", "/api/lite/projects/delete", {"path": active}, headers=agent)[0], 409)
        self.assertEqual(self.srv.json("POST", pending, {"path": active, "count": 0})[0], 200)
        self.assertEqual(self.srv.json("POST", open_project, {"path": first}, headers=agent)[0], 200)
        self.assertEqual(self.srv.json("POST", pending, {"path": first, "count": 1})[0], 200)
        self.assertEqual(self.srv.json("POST", open_project, {"path": active})[0], 200)
        self.assertEqual(self.srv.json("POST", open_project, {"path": first}, headers=agent)[0], 200)

    def test_squeezed_pack_checks_pinned_files(self):
        sq_root = self.srv.sandbox / "squeezed-store"
        sq_models = sq_root / "models"
        for rel in (
            "anima/anima-turbo-v1.1-q8_0.gguf",
            "anima/qwen_3_06b_base.safetensors",
            "anima/vae/qwen_image_vae.safetensors",
            "anima/adapters/anima_ref_adapter_v2_r64.safetensors",
            "anima/adapters/anima-vace-depth-q8_0.gguf",
            "anima/adapters/alpha.safetensors",
            "anima/loras/pixel_art.safetensors",
            "anima/adapters/front_tpose.safetensors",
            "anima/vae/pixel_alpha_tae.safetensors",
            "anima/adapters/mvpaint.safetensors",
            "hy3d_shape/dinov2_giant_1022_q8_0.gguf",
            "hy3d_shape/dit_turbo_q8_0.gguf",
            "hy3d_shape/shape_vae_q8_0.gguf",
            "hy3d_paint/unet/diffusion_pytorch_model-q8_0.gguf",
            "hy3d_paint/vae/diffusion_pytorch_model.fp16.safetensors",
        ):
            p = sq_models / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        try:
            code, _, st = self.srv.json("POST", "/api/setup/models-root", {"models_root": str(sq_root)})
            self.assertEqual(code, 200, st)
            models = self.models()
            self.assertFalse(models["anima"]["installed"])
            self.assertFalse(models["anima_adapters"]["installed"])
            if self.has_builtin:
                self.assertFalse(models["llm"]["installed"])
            self.assertFalse(models["hy3d_shape"]["installed"], "all three GGUFs must match their pinned sizes")
            files = {file["rel_path"]: file for model in models.values() for file in model["files"]}
            unet = files["anima-turbo-v1.1-q8_0.gguf"]
            self.assertFalse(unet["present"])
            self.assertTrue(unet["damaged"])
            alt = files["anima-turbo-v1.1-q8_0.gguf"]
            stage_binary(sq_models / "anima" / alt["rel_path"], alt["expected_bytes"])
            unet = self.models()["anima"]["files"][0]
            self.assertTrue(unet["present"])
            self.assertEqual(unet["found"], "anima-turbo-v1.1-q8_0.gguf")
            for rel in ("adapters/alpha.safetensors", "adapters/front_tpose.safetensors",
                        "vae/pixel_alpha_tae.safetensors", "loras/pixel_art.safetensors",
                        "adapters/anima_ref_adapter_v2_r64.safetensors", "vae/qwen_image_vae.safetensors",
                        "dinov2_giant_1022_q8_0.gguf", "dit_turbo_q8_0.gguf", "shape_vae_q8_0.gguf"):
                self.assertTrue(files[rel]["damaged"], (rel, files[rel]))
                self.assertFalse(files[rel]["present"])
        finally:
            self.srv.json("POST", "/api/setup/models-root", {"models_root": str(self.srv.sandbox)})


    def test_licenses(self):
        code, hdrs, data = self.srv.raw("GET", "/api/about/licenses")
        self.assertEqual(code, 200)
        self.assertTrue(hdrs["content-type"].startswith("text/plain"))
        self.assertIn("no-store", hdrs.get("cache-control", ""))
        self.assertEqual(data, (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
