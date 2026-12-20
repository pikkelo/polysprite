"""Pinned Setup cases on the native catalogue and the actual Setup view model."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tomllib
from urllib.parse import urlsplit

import pytest

import checkout_env
from gguf_fixture import install_language
from regressions import ExpectedRegression
from rig_stand_in import stage_binary, stage_character_models, stage_sandbox_character_models
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request
from test_worker_bridge import gpu_probe, stage, start, wait

ROOT = Path(__file__).resolve().parents[3]
MODELS = "/api/lite/models"
FOLDER = "/api/setup/models-root"
PAINTERS = "/api/plugins/lowpoly/texture/painters"
SETUP_JS = ROOT / "app/ui/js/app/models_setup.js"
LOWPOLY = ROOT / "plugins/lowpoly"
LLM = "llm/gemma-4-E2B-it"
GEMMA = "gemma-4-E2B-it-Q4_K_M.gguf"
NORMALIZE = """
const fs = require("fs");
const vm = require("vm");
const env = vm.createContext({status: JSON.parse(fs.readFileSync(0, "utf8"))});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), env);
const out = vm.runInContext("normalizeSetupStatus(status)", env);
process.stdout.write(JSON.stringify(out));
"""


def catalogue(studio):
    return {row["id"]: row for row in request(studio, "GET", MODELS)["models"]}


def status(studio, **extra):
    raw = request(studio, "GET", MODELS)
    raw.update(extra)
    return json.loads(subprocess.check_output(
        ["node", "-e", NORMALIZE, str(SETUP_JS)], input=json.dumps(raw).encode("utf-8"),
    ))


def weights(studio, model):
    return {row["rel_path"]: row for row in catalogue(studio)[model]["files"]}


def touch(studio, rel, data=b"weight fixture"):
    path = studio.models_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def pick(studio, root):
    return request(studio, "POST", FOLDER, {"models_root": str(root)})


def test_status_groups_files_and_marks_a_damaged_one(studio):
    install_language(studio)
    touch(studio, f"{LLM}/{GEMMA}", b"GGUF" + bytes(60))
    summary = status(studio)
    groups = summary["groups"]
    assert [row["id"] for row in groups] == ["pics", "mesh", "tex", "rig"] + (["llm"] if summary["has_builtin"] else [])
    assert all(row["name"] and (row["sub"] or row["id"] == "llm") for row in groups)
    assert {row["group"] for row in summary["items"]} <= {row["id"] for row in groups}
    models = catalogue(studio)
    if summary["has_builtin"]:
        llm = weights(studio, "llm")
        assert llm[GEMMA]["damaged"] and not llm[GEMMA]["present"]
        assert not llm["mmproj-F16.gguf"]["damaged"]
    assert {row["group"] for row in summary["items"] if row["model_id"] == "skintokens"} == {"rig"}
    paint = models["hy3d_paint"]
    assert {row["group"] for row in summary["items"] if row["model_id"] == paint["id"]} == {"tex"}
    assert not paint["required"]
    assert weights(studio, "hy3d_paint")["preview_tae.safetensors"]["optional"]


def test_unwritable_models_folder_keeps_the_selection(host):
    studio = host(extra_env={"POLYSPRITE_MODELS_ROOT": ""})
    previous = pick(studio, studio.sandbox / "chosen")["models_root"]
    saved = json.loads(studio.settings_path.read_text(encoding="utf-8"))["models_root"]
    root = studio.sandbox / "locked/models"
    root.mkdir(parents=True)
    if os.name == "nt":
        whoami = Path(os.environ["SystemRoot"]) / "System32/whoami.exe"
        sid = subprocess.check_output([whoami, "/user", "/fo", "csv", "/nh"]).split(b'"')[-2].decode()
        subprocess.run(["icacls", root, "/deny", f"*{sid}:(WD,AD)"], check=True)
    else:
        mode = root.stat().st_mode
        root.chmod(mode & ~0o222)
    try:
        with pytest.raises(PermissionError):
            (root / "check").touch()
        error = request(studio, "POST", FOLDER, {"models_root": str(root)}, status=400)
        assert "write" in error["detail"].lower() and "choose another" in error["detail"].lower()
        assert request(studio, "GET", MODELS)["models_root"] == previous
        assert json.loads(studio.settings_path.read_text(encoding="utf-8"))["models_root"] == saved
    finally:
        if os.name == "nt":
            subprocess.run(["icacls", root, "/remove:d", f"*{sid}"], check=True)
        else:
            root.chmod(mode)
    assert not list(root.iterdir())
    assert Path(pick(studio, root)["models_root"]) == root
    assert not list(root.iterdir())


def test_status_on_an_empty_models_folder(host):
    studio = host(extra_env={"POLYSPRITE_MODELS_ROOT": ""})
    install_language(studio)
    root = studio.sandbox / "store"
    root.mkdir()
    picked = pick(studio, root)
    assert Path(picked["models_root"]) == root / "models"
    live = catalogue(studio)
    assert Path(live["anima"]["dir"]) == root / "models/anima"
    summary = status(studio, models_root=picked["models_root"])
    assert any(row["display_path"].startswith("models/anima/") for row in summary["items"])
    assert not summary["ready"] and summary["missing_count"] > 0 and summary["missing_mb"] > 0
    assert not summary["download"]["active"]
    assert {"anima_mvpaint", "hy3d_shape"} <= set(live)
    assert all(not row["installed"] for row in live.values())
    assert any(row["rel_path"] == "adapters/front_tpose.safetensors" for row in summary["items"])
    paint = request(studio, "GET", PAINTERS)
    assert paint["shape_model"] == "hy3d" and paint["paint_backend"] == "anima_mvpaint"
    assert {row["id"] for row in paint["paint_backends"]} == {"hunyuan", "anima_mvpaint"}
    assert paint["paint_backends"][0]["default_res"] == 1024
    llm = {row["rel_path"]: row["required"] for row in summary["items"] if row["model_id"] == "llm"}
    assert llm == ({GEMMA: False, "mmproj-F16.gguf": False} if summary["has_builtin"] else {}), llm
    missing = [row for row in summary["items"] if row["required"] and not row["present"]]
    assert summary["missing_count"] == len(missing), summary["missing_count"]


def test_status_with_everything_installed(host):
    studio = host(extra_env={"POLYSPRITE_DEV": "1"}, prepare=lambda srv: stage_sandbox_character_models(
        srv.data_dir, srv.models_dir, "anima_adapters",
    ))
    live = catalogue(studio)
    required = [name for name, model in live.items() if model["required"]]
    assert required
    stage_character_models(studio.models_dir, *(name for name in required if name != "anima_adapters"))
    for name in ("anima_adapters", "anima_mvpaint"):
        for rel in ("vae/pixel_tae.safetensors", "vae/alpha_tae.safetensors"):
            row = weights(studio, name).get(rel)
            if row and row["present"]:
                path = Path(live[name]["dir"]) / rel
                path.unlink()
    stage_character_models(studio.models_dir, "anima_mvpaint")
    summary = status(studio)
    assert summary["ready"] and summary["missing_count"] == 0 and summary["missing_mb"] == 0
    by_name = {row.get("rel_path"): row for row in summary["items"]}
    for path in ("adapters/alpha.safetensors", "vae/pixel_alpha_tae.safetensors", "adapters/mvpaint.safetensors"):
        assert by_name[path]["present"], path
    for path in ("vae/pixel_tae.safetensors", "vae/alpha_tae.safetensors"):
        assert not by_name[path]["present"], path


def test_what_counts_as_installed(studio):
    for name, content in (
        ("anima/nested/my-anima-q8.gguf", b"GGUF"),
        ("anima/qwen_3_06b_base.safetensors", b""),
        ("anima/vae/alpha_tae.safetensors", b"x"),
        ("anima/adapters/mvpaint.safetensors", b"x"),
    ):
        touch(studio, name, content)
    assert not weights(studio, "anima")["qwen_3_06b_base.safetensors"]["present"]
    assert weights(studio, "anima_adapters")["vae/alpha_tae.safetensors"]["damaged"]
    assert weights(studio, "anima_mvpaint")["adapters/mvpaint.safetensors"]["damaged"]
    assert not weights(studio, "anima_adapters")["vae/alpha_tae.safetensors"]["present"]
    assert not weights(studio, "anima_mvpaint")["adapters/mvpaint.safetensors"]["present"]
    painter_installed = request(studio, "GET", PAINTERS)["paint_backends"][0]["installed"]
    unet_present = weights(studio, "anima")["anima-turbo-v1.1-q8_0.gguf"]["present"]
    alternate = "anima-turbo-v1.1.safetensors"  # the upstream original, accepted when it's already there
    touch(studio, "anima/" + alternate)
    assert weights(studio, "anima")["anima-turbo-v1.1-q8_0.gguf"]["found"] == alternate
    assert not painter_installed and not unet_present, "a model in a subfolder is not the diffusion model"


def test_a_folder_named_models_or_holding_models_is_the_models_folder(host):
    studio = host(extra_env={"POLYSPRITE_MODELS_ROOT": ""})
    leaf = studio.sandbox / "drive/models"
    flat = studio.sandbox / "flat"
    leaf.mkdir(parents=True)
    (flat / "anima").mkdir(parents=True)
    for root in (leaf, flat):
        assert Path(pick(studio, root)["models_root"]) == root
        assert Path(catalogue(studio)["anima"]["dir"]) == root / "anima"
    studio.close()
    restarted = host(extra_env={"POLYSPRITE_MODELS_ROOT": str(leaf)})
    assert Path(catalogue(restarted)["anima"]["dir"]) == leaf / "anima"


def test_plugin_catalogue_uses_the_selected_models_root(host, tmp_path):
    payload = b"onnx"
    digest = hashlib.sha256(payload).hexdigest()
    manifest = ('name = "tiny-plug"\nversion = "0.1.0"\napi = "1"\nmain = "plugin.js"\ntitle = "Tiny Plug"\n'
                '[sources]\nmini = ["https://huggingface.co/org/mini/resolve/abcdef1"]\n'
                '[models.mini]\nlabel = "Mini"\nlicense = "Apache-2.0"\n'
                f'files = [{{path = "model.onnx", from = "mini:model.onnx", size_bytes = 4, sha256 = "{digest}"}}]\n')

    def prepare(studio):
        plugin = studio.data_dir / "plugins/tiny-plug"
        plugin.mkdir(parents=True)
        (plugin / "plugin.toml").write_text(manifest, encoding="utf-8")
        (plugin / "plugin.js").write_text("definePlugin({});", encoding="utf-8")

    studio = host(prepare=prepare, extra_env={"POLYSPRITE_MODELS_ROOT": "",
                                             "POLYSPRITE_PLUGIN_MODELS_DIR": str(tmp_path / "plugin-store")})
    store = studio.sandbox / "chosen-store"
    store.mkdir()
    model = store / "models/plugins/tiny-plug/mini/model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(payload)
    app = Client(studio)
    (empty,) = app.info("tiny-plug")["models"]
    assert empty["id"] == "mini" and not empty["installed"]
    picked = pick(studio, store)
    assert Path(picked["models_root"]).samefile(store / "models")
    (installed,) = app.info("tiny-plug")["models"]
    assert installed["id"] == "mini" and installed["installed"]
    assert Path(installed["dir"]).samefile(model.parent)
    assert request(studio, "POST", "/api/lite/plugins/enable", {"name": "tiny-plug"})["state"] == "on"
    assert catalogue(studio)["mini"]["installed"]


def test_shipped_model_sources_are_pinned_in_the_character_manifest(studio):
    source = {}
    sources_by_model = {}
    revisions = set()
    for plugin_name in ("anima", "hunyuan3d", "skintokens"):
        manifest = tomllib.loads((ROOT / "plugins" / plugin_name / "plugin.toml").read_text(encoding="utf-8"))
        for model_id, spec in manifest.get("models", {}).items():
            source[model_id] = spec
            sources_by_model[model_id] = manifest.get("sources", {})
    expected = {
        "anima_adapters": {"adapters/alpha.safetensors", "loras/pixel_art.safetensors", "loras/gamecg.safetensors",
                           "adapters/front_tpose.safetensors", "vae/pixel_tae.safetensors",
                           "vae/pixel_alpha_tae.safetensors", "vae/alpha_tae.safetensors"},
        "anima_mvpaint": {"adapters/mvpaint.safetensors"},
        "hy3d_paint": {"preview_tae.safetensors"},
    }
    live = catalogue(studio)
    for model, files in expected.items():
        pins = {file["path"]: file for file in source[model]["files"]}
        runtime = {file["rel_path"]: file for file in live[model]["files"]}
        for filename in files:
            pin = pins[filename]
            name, relative_path = pin["from"].split(":", 1)
            url = urlsplit(sources_by_model[model][name][0] + "/" + relative_path)
            _, _author, repo, resolve, revision, *relative = url.path.split("/")
            assert (url.scheme, url.netloc, repo, resolve) == ("https", "huggingface.co", "polysprite-models", "resolve")
            assert len(revision) == 40 and all(char in "0123456789abcdef" for char in revision), revision
            revisions.add(revision)
            assert "/".join(relative) == source[model]["dir"] + "/" + filename
            assert len(pin["sha256"]) == 64 and all(char in "0123456789abcdef" for char in pin["sha256"])
            assert runtime[filename]["downloadable"] and runtime[filename]["expected_bytes"] == pin["size_bytes"] > 0
            assert runtime[filename]["source"] == {"host": "huggingface.co", "repo": "pikkelo/polysprite-models", "backups": 0}
    assert len(revisions) == 1, revisions


def test_backend_choice_and_paint_size(studio):
    native = request(studio, "GET", PAINTERS)
    assert native["paint_backend"] == "anima_mvpaint"
    for label, resolution, key in (
        ("hunyuan", 1024, "paint_resolution_hunyuan"), ("hunyuan", 512, "paint_resolution_hunyuan"),
        ("hunyuan", 768, "paint_resolution_hunyuan"), ("anima_mvpaint", 512, "paint_resolution"),
    ):
        update = {"paint_backend": label, "paint_resolution": resolution}
        assert request(studio, "POST", PAINTERS, update) == {"paint_backend": label, key: resolution}
        native = request(studio, "GET", PAINTERS)
        assert native["paint_backend"] == label
        assert next(row for row in native["paint_backends"] if row["id"] == label)["current_res"] == resolution
    before = request(studio, "GET", PAINTERS)
    for backend, size in (("step1x", 256), ("something-else", 512), ("anima_mvpaint", 256)):
        bad = request(studio, "POST", PAINTERS, {"paint_backend": backend, "paint_resolution": size}, status=400)
        assert bad["code"] == "bad_request"
        assert request(studio, "GET", PAINTERS) == before


def test_region_flags_do_not_hide_shipped_models(host):
    def prepare(server):
        (server.sandbox / "no_hy3d.flag").write_text("1", encoding="utf-8")

    studio = host(prepare=prepare, extra_env={"POLYSPRITE_EXCLUDE_HY3D": "1"})
    live = catalogue(studio)
    assert {"hy3d_shape", "hy3d_paint", "anima_mvpaint"} <= set(live)
    assert all(not live[name]["installed"] for name in ("hy3d_shape", "hy3d_paint", "anima_mvpaint"))
    paint = request(studio, "GET", PAINTERS)
    assert {row["id"] for row in paint["paint_backends"]} == {"hunyuan", "anima_mvpaint"}


def test_models_root_refused_while_generation_is_busy(gpu_probe):
    app, worker = gpu_probe
    root = app.server.sandbox / "elsewhere"
    root.mkdir()
    jid = start(app, 8)
    try:
        assert worker.entered.wait(3)
        stage(app, jid)
        before = app.server.settings_path.read_bytes()
        code, error, _ = app.post(FOLDER, {"models_root": str(root)})
        assert code == 409 and error["code"] == "busy" and "generation" in error["detail"], error
        assert app.server.settings_path.read_bytes() == before
    finally:
        worker.release.set()
    assert wait(app, jid)["status"] == "succeeded"


def test_optional_rigging_models_accept_explicit_download_selection(studio):
    rig = catalogue(studio)["skintokens"]
    assert not rig["required"]
    assert {row["group"] for row in status(studio)["items"] if row["model_id"] == "skintokens"} == {"rig"}
    assert {row["rel_path"] for row in rig["files"]} == {"mesh-encoder.gguf", "tokenrig.gguf", "skin-vae.gguf"}
    assert all(row["downloadable"] and not row["present"] for row in rig["files"])
    assert not list(studio.models_dir.rglob(".polysprite_downloading"))


def test_half_downloaded_backends_are_missing(studio):
    shape, paint = catalogue(studio)["hy3d_shape"], catalogue(studio)["hy3d_paint"]
    for file in shape["files"]:
        if file["rel_path"] != "shape_vae_q8_0.gguf":
            stage_binary(Path(shape["dir"]) / file["rel_path"], file["expected_bytes"])
    stage_character_models(studio.models_dir, "hy3d_paint")
    request(studio, "POST", PAINTERS, {"paint_backend": "hunyuan"})
    live = catalogue(studio)
    assert live["hy3d_paint"]["installed"] and not live["hy3d_shape"]["installed"]
    assert request(studio, "GET", PAINTERS)["paint_backend"] == "hunyuan"
    vae = Path(paint["dir"]) / "vae/diffusion_pytorch_model.fp16.safetensors"
    vae.rename(vae.with_suffix(vae.suffix + ".part"))
    assert not catalogue(studio)["hy3d_paint"]["installed"]
    assert not request(studio, "GET", PAINTERS)["paint_backends"][1]["installed"]


def test_download_progress_comes_from_the_downloader(studio):
    progress = {
        "active": True, "current_id": "qwen_te", "message": "Downloading",
        "fraction": 0.25, "file_bytes": 32, "total_bytes": 128,
    }
    assert status(studio, download=progress)["download"] == progress


def test_setup_download_sources_reports_custom_sources_and_never_overwrites_the_file(host, tmp_path):
    env_file = tmp_path / "operator_sources.json"
    env_file.write_text(json.dumps({"repos": {"circlestone-labs/Anima": "moved/anima"}}), encoding="utf-8")
    studio = host(extra_env={
        "POLYSPRITE_MODEL_SOURCES": str(env_file), "POLYSPRITE_HF_ENDPOINT": "https://endpoint.example",
    })
    override = studio.data_dir / "model_sources.json"
    setup = "/api/lite/setup/info"
    edit = "/api/setup/edit-model-sources"
    info = request(studio, "GET", setup)
    assert info["custom_download_sources"] and info["download_sources_error"] is None
    assert weights(studio, "anima")["vae/qwen_image_vae.safetensors"]["source"] == {
        "host": "endpoint.example", "repo": "moved/anima", "backups": 0,
    }
    assert not override.exists()
    assert studio.raw("POST", edit, headers={"X-Polysprite-Actor": "agent"})[0] == 403
    assert not override.exists()
    assert request(studio, "POST", edit, {}) == {"ok": True}
    example = json.loads(override.read_text(encoding="utf-8"))
    assert example["allowed_hosts"] == [] and example["sources"] == example["repos"] == example["mirrors"] == {}
    assert example["_help"]

    custom = json.dumps({"allowed_hosts": ["mirror.example", "backup.example"], "sources": {
        "anima": ["https://mirror.example/custom/anima/resolve/abcdef1", "https://backup.example/custom/anima/resolve/abcdef1"],
    }})
    override.write_text(custom, encoding="utf-8")
    assert request(studio, "POST", edit, {}) == {"ok": True}
    assert override.read_text(encoding="utf-8") == custom
    row = weights(studio, "anima")["vae/qwen_image_vae.safetensors"]
    assert row["source"] == {"host": "mirror.example", "repo": "custom/anima", "backups": 1}
    assert row["expected_bytes"] == 253806246

    override.write_text('{"endpoint":"http://insecure.example"}', encoding="utf-8")
    info = request(studio, "GET", setup)
    assert info["custom_download_sources"] and "HTTPS" in info["download_sources_error"]
    assert request(studio, "POST", "/api/lite/models/download", {"owner": "plugin:anima", "id": "anima"}, status=403)["code"] == "forbidden"


def test_projects_list_without_a_projects_folder(host):
    studio = host()
    studio.projects_dir.rmdir()
    listing = request(studio, "GET", "/api/lite/projects")
    assert listing["entries"] == [] and listing["folders"] == []
    assert Path(listing["folder"]) == studio.projects_dir


def test_desktop_actions_are_not_agent_tools(studio):
    app = Client(studio)
    for stem in ("app.open_url", "app.open_folder", "app_open_url", "app_open_folder"):
        status, error, _ = app.get(f"/api/lite/tools/{stem}")
        assert status == 404 and error["code"] == "not_found", (stem, error)
    assert request(studio, "GET", MODELS)["models"]
    assert request(studio, "GET", PAINTERS)["paint_backends"]


@pytest.fixture
def anima_probe(plugin_host, monkeypatch):
    monkeypatch.setenv("POLYSPRITE_ANIMA_TE_CPU", "1")
    monkeypatch.setenv("POLYSPRITE_ANIMA_LOW_VRAM", "1")
    script = """
import {animaLoraSpecs, animaModels, animaPath, defaultUnet} from "./lib/models.js";
definePlugin({actions: {
  "model_probe.models": {http: "POST /models", effect: "read", run(ctx, {unet}) { return animaModels(ctx, unet); }},
  "model_probe.loras": {http: "POST /loras", effect: "read", run(ctx, {loras}) { return animaLoraSpecs(ctx, loras); }},
  "model_probe.installed": {http: "GET /installed", effect: "read", run(ctx) { return ctx.me.modelList("anima", ""); }},
  "model_probe.default": {http: "GET /default", effect: "read", run(ctx) {
    return {unet: defaultUnet(ctx), alpha: animaPath(ctx, "alpha_adapter"), pixel: animaPath(ctx, "pixel_tae"),
      policy: ctx.gpu.vram().policy, token: ctx.me.modelPath("anima").token};
  }},
}});
"""
    anima_dir = ROOT / "plugins/anima"
    package = (anima_dir / "plugin.toml").read_text(encoding="utf-8")
    model = 'requires = ["shared-2d"]\n[sources]' + package.split("[sources]", 1)[1].split("[models.anima]", 1)[0]
    model += "[models.anima]" + package.split("[models.anima]", 1)[1].split("\n[models.", 1)[0]
    files = {
        path.relative_to(anima_dir).as_posix(): path.read_bytes()
        for path in (anima_dir / "lib").rglob("*.js")
    }
    return plugin_host(
        ("model-probe", script, {"permissions": ["gpu"], "manifest": model, "files": files}),
        extra_env={"POLYSPRITE_ANIMA_TE_CPU": "1", "POLYSPRITE_ANIMA_LOW_VRAM": "1"},
    )


PROBE = "/api/plugins/model-probe"


def test_worker_info_resolves_installed_models_and_quantized_fallbacks(anima_probe):
    studio = anima_probe
    prefix = "$model:anima/"
    dit = "anima-turbo-v1.1-q8_0.gguf"
    encoder = "qwen_3_06b_base.safetensors"
    vae = "vae/qwen_image_vae.safetensors"
    preview = "vae/pixel_tae.safetensors"
    lora = "loras/custom.safetensors"
    for file in (dit, encoder, vae, preview, lora):
        touch(studio, "anima/" + file)
    context = request(studio, "GET", f"{PROBE}/default")
    assert context["unet"] == dit and context["pixel"] == prefix + preview
    actual = request(studio, "POST", f"{PROBE}/models", {})
    assert actual == {"dit_path": prefix + dit, "text_path": prefix + encoder,
                      "vae_path": prefix + vae, "preview_tae_path": prefix + preview,
                      "te_on_cpu": True, "low_vram": True, "lora_merge": "runtime"}, actual
    assert request(studio, "POST", f"{PROBE}/loras", {
        "loras": [["", 1], ["missing.safetensors", 1], [lora, 0], [lora, 0.7]],
    }) == {"loras": [{"path": prefix + lora, "strength": 0.699999988079071}], "pixel_lora_file": ""}
    (studio.models_dir / "anima" / encoder).unlink()
    status_code, _, problem = studio.json("POST", f"{PROBE}/models", {})
    assert problem["code"] == "unavailable" and "Text encoder" in problem["detail"], problem
    assert status_code == 400


def test_models_without_a_models_folder(anima_probe):
    studio = anima_probe
    (studio.models_dir).rmdir()
    catalog = catalogue(studio)
    assert "anima" in catalog and all(not row["installed"] for row in catalog.values())
    context = request(studio, "GET", f"{PROBE}/default")
    assert context["unet"] == "anima-turbo-v1.1-q8_0.gguf"
    assert context["alpha"] is None and context["pixel"] is None
    assert all(row["vram_ok"] for row in request(studio, "GET", PAINTERS)["paint_backends"])


def test_q8_pack_first_and_any_file_with_the_model_prefix_accepted(anima_probe):
    # The hosted Q8 files are the download and the first choice; without them, a file whose name
    # starts with the model's prefix ("-" and "_" alike) works.
    studio = anima_probe
    unet = "anima-turbo-v1.1-q8_0.gguf"
    original = "anima_turboV11_fp16.safetensors"
    touch(studio, "anima/" + original)
    touch(studio, "anima/adapters/anima_vace_depth.safetensors")
    touch(studio, "anima/qwen_3_06b_base-q8_0.gguf")
    assert weights(studio, "anima")[unet]["found"] == original
    assert request(studio, "GET", f"{PROBE}/default")["unet"] == original
    assert weights(studio, "anima")["qwen_3_06b_base.safetensors"]["found"] == "qwen_3_06b_base-q8_0.gguf"
    vace = weights(studio, "anima_vace_depth")["adapters/anima-vace-depth-q8_0.gguf"]
    assert vace["found"] == "adapters/anima_vace_depth.safetensors"
    stage_binary(studio.models_dir / "anima" / unet, weights(studio, "anima")[unet]["expected_bytes"])
    assert request(studio, "GET", f"{PROBE}/default")["unet"] == unet
    assert weights(studio, "anima")[unet]["found"] == unet


def test_models_lists_what_is_in_the_folder(anima_probe):
    studio = anima_probe
    files = ("zeta.safetensors", "Anima-q4.GGUF", "sub/anima-q2.gguf", "readme.txt", "loras/pixel_art.safetensors",
             "loras/deep/b.safetensors", "adapters/anima_ref_adapter_v2_r64.safetensors",
             "adapters/anima-vace-depth.safetensors", "other.safetensors")
    for name in files:
        touch(studio, f"anima/{name}")
    listed = request(studio, "GET", f"{PROBE}/installed")
    assert [row["rel"] for row in listed] == sorted(set(files) - {"readme.txt"})
    assert all(row["size"] == len(b"weight fixture") for row in listed)
    options = request(studio, "GET", "/api/plugins/concept/image-options")
    assert options["loras"] == ["loras/deep/b.safetensors", "loras/pixel_art.safetensors"]
    assert options["default_lora"] == "loras/pixel_art.safetensors" and not options["default_3d_lora"]
    assert "palettes" not in options
    assert request(studio, "GET", f"{PROBE}/default")["unet"] == "Anima-q4.GGUF"
    paint = request(studio, "GET", PAINTERS)
    assert {row["id"] for row in paint["paint_backends"]} == {"hunyuan", "anima_mvpaint"}
    assert all(row["vram_ok"] for row in paint["paint_backends"])
    assert [row["id"] for row in paint["shape_backends"]] == ["hy3d"]
    touch(studio, "anima/anima-turbo-v1.1-q8_0.gguf")
    assert request(studio, "GET", f"{PROBE}/default")["unet"] == "anima-turbo-v1.1-q8_0.gguf"


def test_lora_and_model_names_stay_in_the_models_folder(anima_probe):
    studio = anima_probe
    names = (" ../x.safetensors", "\tC:/x.safetensors", "C:x.safetensors", "/x.safetensors",
             "//fixture.invalid/share/x.safetensors", r"\\fixture.invalid\share\x.safetensors",
             r"\\?\C:\x.safetensors", "anima/../../x.safetensors", "x.safetensors:stream")
    good = "loras/ok.safetensors"
    touch(studio, "anima/" + good)
    assert request(studio, "POST", f"{PROBE}/loras", {"loras": [[f" {good} ", 1]]}) == {
        "loras": [{"path": f"$model:anima/{good}", "strength": 1}], "pixel_lora_file": "",
    }
    for name in names:
        for action, args in (("loras", {"loras": [[name, 1]]}), ("models", {"unet": name})):
            problem = request(studio, "POST", f"{PROBE}/{action}", args, status=400)
            assert problem["code"] == "bad_request" and "inside the models folder" in problem["detail"], problem


def test_model_files_are_only_formats_the_worker_loads(anima_probe):
    studio = anima_probe
    for extension in ("safetensors", "gguf", "bin", "ckpt", "pt", "pth", "onnx"):
        touch(studio, f"anima/loras/style.{extension}")
    files = request(studio, "GET", f"{PROBE}/installed")
    assert [row["rel"] for row in files] == ["loras/style.gguf", "loras/style.safetensors"]
    options = request(studio, "GET", "/api/plugins/concept/image-options")
    assert options["loras"] == ["loras/style.safetensors"]
    for extension in ("gguf", "bin", "ckpt", "pt", "pth", "onnx"):
        args = {"loras": [[f"loras/style.{extension}", 1.0]]}
        error = request(studio, "POST", f"{PROBE}/loras", args, status=400)
        assert error["code"] == "bad_request" and "Choose a .safetensors LoRA" in error["detail"], error
    assert request(studio, "POST", f"{PROBE}/loras", {"loras": [["loras/style.safetensors", 0.5]]}) == {
        "loras": [{"path": "$model:anima/loras/style.safetensors", "strength": 0.5}], "pixel_lora_file": "",
    }


def test_language_model_stays_optional_while_used(studio):
    install_language(studio)
    # Owner decision 2026-12-13: the language model stays optional even while a task uses it.
    settings = "/api/lite/settings/llm"
    selected = request(studio, "POST", settings, {"default": "e:qwen"})
    assert selected["default"] == "e:qwen"
    if not selected["has_builtin"]:
        pytest.skip("requires --llm")
    away = status(studio)
    used = request(studio, "POST", settings, {"tasks": {"language.writer": "b:gemma-4-E2B-it"}})
    assert used["default"] == "e:qwen" and used["tasks"]["language.writer"] == "b:gemma-4-E2B-it"
    local = status(studio)

    def model_requirements(summary):
        return {item["rel_path"]: item["required"] for item in summary["items"] if item.get("model_id") == "llm"}

    assert model_requirements(away) == {GEMMA: False, "mmproj-F16.gguf": False}
    assert all(not row["present"] and row["downloadable"] for row in weights(studio, "llm").values())
    assert model_requirements(local) == {GEMMA: False, "mmproj-F16.gguf": False}
    assert (local["missing_count"], local["missing_mb"]) == (away["missing_count"], away["missing_mb"])
