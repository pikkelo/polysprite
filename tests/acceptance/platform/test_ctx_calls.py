"""Action-call permission and scope cases through real API 1 plugins."""

import base64
from io import BytesIO
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import time

from PIL import Image
import pytest

from regressions import ExpectedRegression
from rig_stand_in import stage_character_models
from stand_in_worker import StandInWorker
from test_agent_curated import _make_textured_glb
from test_plugin_ctx_gpu import request

CALLER = """
definePlugin({
  actions: {
    "call_probe.get": {
      http: "POST /read", effect: "read",
      run(ctx, args) { return ctx.call(args.action, args.args); },
    },
    "call_probe.put": {
      http: "POST /write", effect: "project", undo: "snapshot",
      run(ctx, args) { return ctx.call(args.action, args.args); },
    },
    "call_probe.own": {effect: "read", pluginPerm: "self", run() { return {own: true}; }},
    "call_probe.generate": {
      http: "POST /generate", effect: "read",
      async run(ctx, {options, png}) {
        if (png) options.ref_image = ctx.blobs.create(Uint8Array.from(atob(png), c => c.charCodeAt(0)));
        const result = await ctx.call("generate.2d", {prompt: "1girl", seed: 5, ...options});
        const image = ctx.kernels.image_decode_rgba_nd({image: result.image});
        return {seed: result.seed, pixel: result.used_pixel_tae, shape: image.$nd.shape};
      },
    },
    "call_probe.state": {
      effect: "read", http: "GET /state", run(ctx) { return {info: ctx.project.info(), data: ctx.project.data()}; },
    },
    "call_probe.asset": {
      effect: "read", http: "GET /asset", run(ctx) {
        const files = ctx.variantData("default");
        return {kind: ctx.project.info().kind, variant: ctx.project.activeVariant(),
          low: files.exists("uv_mesh.glb") ? files.read("uv_mesh.glb") : null,
          high: files.exists("hp_mesh.glb") ? files.read("hp_mesh.glb") : null};
      },
    },
  },
});
"""
TARGET = """
definePlugin({
  actions: {
    "target_probe.private": {effect: "read", pluginPerm: "self", run() { return {private: true}; }},
    "target_probe.project": {
      effect: "project", undo: "snapshot", pluginPerm: "projects",
      run(ctx, {name}) {
        ctx.project.setData({pinned_name: name});
        return {name};
      },
    },
    "target_probe.gpu": {effect: "read", pluginPerm: "gpu", run() { return {declared: true}; }},
    "target_probe.export": {effect: "read", pluginPerm: "exports", run() { return {declared: true}; }},
    "target_probe.implicit": {effect: "read", run() { return {implicit: true}; }},
  },
});
"""
ROOT = "/api/plugins/call-probe"


def fixture(plugin_host, permissions, **host_options):
    return plugin_host(
        ("call-probe", CALLER, {"permissions": permissions, "manifest": 'extra_data_types = [".glb"]\n'}),
        ("target-probe", TARGET, {"permissions": ["projects", "gpu", "exports"]}),
        **host_options,
    )


def invoke(studio, action, args=None, *, mode="read", status=200):
    return request(studio, "POST", f"{ROOT}/{mode}", {"action": action, "args": args or {}}, status=status)


@pytest.mark.parametrize("permissions", [[], ["projects", "gpu", "exports"]], ids=["none", "declared"])
def test_the_ctx_call_rule(plugin_host, permissions):
    studio = fixture(plugin_host, permissions)
    assert invoke(studio, "call_probe.own") == {"own": True}
    err = invoke(studio, "target_probe.private", status=403)
    assert err["code"] == "forbidden" and "private to its plugin" in err["detail"]
    for capability in ("gpu", "exports"):
        action = "target_probe." + ("export" if capability == "exports" else capability)
        if capability in permissions:
            assert invoke(studio, action) == {"declared": True}
        else:
            err = invoke(studio, action, status=403)
            assert err["code"] == "forbidden" and f"'{capability}'" in err["detail"]
    if permissions:
        err = invoke(studio, "target_probe.project", {"name": "Knight"}, status=403)
        assert err["code"] == "forbidden" and "read-only" in err["detail"]
        assert invoke(studio, "target_probe.project", {"name": "Knight"}, mode="write") == {"name": "Knight"}
        assert request(studio, "GET", "/api/lite/state")["project"]["data"]["pinned_name"] == "Knight"
        request(studio, "POST", "/api/lite/undo", {})
        assert "pinned_name" not in request(studio, "GET", "/api/lite/state")["project"]["data"]
    else:
        err = invoke(studio, "target_probe.project", {"name": "Knight"}, mode="write", status=403)
        assert err["code"] == "forbidden" and "'projects'" in err["detail"]
        assert "pinned_name" not in request(studio, "GET", "/api/lite/state")["project"]["data"]


def test_what_a_plugin_never_runs(plugin_host):
    studio = fixture(plugin_host, ["gpu", "projects", "library", "exports", "llm"])
    before = request(studio, "GET", "/api/lite/state")["project"]
    protected = (
        "plugins.enable", "plugins.disable", "llm.config.set", "pipeline.step.run", "edits.apply",
        "worker.interrupt", "project.delete", "app.open_folder", "call_action", "project.import",
        "project.folder", "settings.set",
    )
    deviations = []
    for action in protected:
        args = {"step": "concept"} if action == "pipeline.step.run" else {}
        status, _, error = studio.json("POST", f"{ROOT}/write", {"action": action, "args": args})
        if action == "call_action" and status == 400 and error == {
            "detail": "arguments is missing 'name'", "code": "bad_request",
            "retryable": False, "state_changed": False,
        }:
            deviations.append(action)
            continue
        allowed = ((403, "forbidden"), (404, "not_found"), (503, "unavailable")) if action == "pipeline.step.run" else ((403, "forbidden"), (404, "not_found"))
        assert (status, error["code"]) in allowed, (action, error)
        if error["code"] != "unavailable":
            assert action in error["detail"] or "can't run" in error["detail"], (action, error)
    assert request(studio, "GET", "/api/lite/state")["project"] == before
    if deviations == ["call_action"]:
        raise ExpectedRegression("The nested call_action gives a schema error in place of a permission refusal.")


def test_an_undeclared_peer_read_action_is_dispatchable(plugin_host):
    studio = fixture(plugin_host, [])
    assert invoke(studio, "target_probe.implicit") == {"implicit": True}


def test_project_view_withholds_the_workspace_and_keeps_asset_identity(plugin_host):
    studio = fixture(plugin_host, [])
    before = request(studio, "GET", f"{ROOT}/state")
    assert before["info"]["kind"] == "character"
    assert not {"workspace_dir", "paths"} & before["info"].keys()
    assert not {"workspace_dir", "paths"} & before["data"].keys()
    asset = studio.projects_dir / before["info"]["path"] / "variants/default/call-probe/uv_mesh.glb"
    data = _make_textured_glb(asset)
    assert request(studio, "GET", f"{ROOT}/asset") == {
        "kind": "character", "variant": "default",
        "low": {"$b64": base64.b64encode(data).decode("ascii")}, "high": None,
    }
    normalized = json.dumps(request(studio, "GET", f"{ROOT}/state")).casefold().replace("\\\\", "/")
    assert str(studio.sandbox).casefold().replace("\\", "/") not in normalized


def test_nested_texture_options_use_the_checked_schema(plugin_host):
    studio = fixture(plugin_host, ["projects"])
    proj_path = request(studio, "GET", f"{ROOT}/state")["info"]["path"]
    model = studio.projects_dir / proj_path / "variants/default/lowpoly/baked_raw.glb"
    raw = _make_textured_glb(model)
    # Wait for the host file watcher's async bump from writing baked_raw.glb directly on disk.
    time.sleep(0.6)
    before = request(studio, "GET", f"{ROOT}/state")
    names = (" C:/example/x.cube", "C:x.cube", r" \\fixture.invalid\share\x", r"\\?\C:\x",
             "//fixture.invalid/share/x", " /example/x", " ../x", "a/../../x", "x.gpl:stream")
    for name in names:
        for args in ({"lut": name}, {name: 1}, {"p": name}, {"palette_file": name}):
            refusal = invoke(studio, "texture.set_cfg", {"tex_cfg": args}, mode="write", status=400)
            assert refusal["code"] == "bad_request" and refusal["state_changed"] is False, (args, refusal)
    assert model.read_bytes() == raw
    assert request(studio, "GET", f"{ROOT}/state") == before
    invoke(studio, "texture.set_cfg", {"tex_cfg": {}}, mode="write")
    assert (model.parent / "textured_mesh.glb").is_file()


def test_handoff_needs_an_action_that_changes_the_project(plugin_host):
    studio = fixture(plugin_host, ["projects"])
    name = {"character_name": "Knight"}
    before = request(studio, "GET", f"{ROOT}/state")
    refusal = invoke(studio, "handoff.identity", name, status=403)
    assert refusal["code"] == "forbidden" and "read-only" in refusal["detail"]
    typo = invoke(studio, "handoff.identity", {"characterName": "Rook"}, mode="write", status=400)
    assert typo["code"] == "bad_request" and "characterName" in typo["detail"]
    path = invoke(studio, "handoff.concept", {"image": "C:/x.png"}, mode="write", status=400)
    assert path["code"] == "bad_request" and "image" in path["detail"]
    after_err = request(studio, "GET", f"{ROOT}/state")
    assert after_err["data"] == before["data"]
    assert {k: after_err["info"][k] for k in ("path", "kind", "title", "untitled")} == {
        k: before["info"][k] for k in ("path", "kind", "title", "untitled")
    }
    invoke(studio, "handoff.identity", name, mode="write")
    state = request(studio, "GET", f"{ROOT}/state")
    assert state["data"]["character"]["character_name"] == "Knight"
    request(studio, "POST", "/api/lite/undo", {})
    restored = request(studio, "GET", f"{ROOT}/state")
    assert restored["data"] == before["data"]


def test_generate2d_checks_its_options(plugin_host):
    worker = StandInWorker()
    output = Image.new("RGBA", (4, 4), (50, 80, 150, 255))
    for _ in range(2):
        worker.queue("/anima/generate", image=output)
    studio = fixture(plugin_host, ["gpu"], worker=worker)
    stage_character_models(studio.models_dir, "anima", "anima_adapters")
    lora = studio.models_dir / "anima/loras/pixel_art.safetensors"
    lora.parent.mkdir(exist_ok=True)
    lora.write_bytes(b"fixture lora")
    adapter = studio.models_dir / "anima/adapters/anima_ref_adapter_v2_r64.safetensors"
    adapter.write_bytes(b"fixture adapter")
    reference = BytesIO()
    Image.new("RGB", (2, 2), (12, 34, 56)).save(reference, "PNG")
    data = base64.b64encode(reference.getvalue()).decode("ascii")
    route = f"{ROOT}/generate"
    answer = request(studio, "POST", route, {
        "options": {"width": 512, "height": 512, "pixel_post": "portrait", "lora_file": "loras/pixel_art.safetensors",
                    "post_cfg_override": {"grid_mode": "div4"}},
        "png": data,
    })
    assert answer["seed"] == 5 and answer["shape"] == [4, 4, 4], answer
    (sent,) = worker.requests("/anima/generate")
    assert (sent["width"], sent["height"], sent["seed"]) == (512, 512, 5), sent
    assert sent["ref_image_path"] and sent["ref_adapter_path"]
    assert any(row["path"].endswith("pixel_art.safetensors") for row in sent["loras"]), sent
    assert answer["pixel"] is True and sent["pixel_tae_path"], (answer, sent)
    for options, diagnostic in (
        ({"lora_file": "C:/x.safetensors"}, "inside the models"),
        ({"lora_file": "../x"}, "inside the models"),
        ({"ref_image": "C:/a.png"}, "ref_image"),
        ({"loraFile": "x"}, "loraFile"),
        ({"pixel_post": "other"}, "pixel_post"),
    ):
        error = request(studio, "POST", route, {"options": options}, status=400)
        assert error["code"] == "bad_request" and diagnostic in error["detail"], (options, error)
        assert len(worker.requests("/anima/generate")) == 1
    status, _, denied = studio.json("POST", route, {"options": {"width": 9000}})
    if status == 200 and denied == answer:
        _, oversized = worker.requests("/anima/generate")
        assert oversized["width"] == 9000
        raise ExpectedRegression("Generate2D forwards a width beyond 2048 to the CPU worker probe.")
    assert status == 400 and "from 64 to 2048" in denied["detail"], (status, denied)
    assert len(worker.requests("/anima/generate")) == 1


def test_ctx_call_runs_core_actions_with_the_callers_ctx_and_gives_no_paths(plugin_host):
    studio = fixture(plugin_host, ["projects"])
    image = BytesIO()
    Image.new("RGBA", (8, 8), (200, 200, 200, 255)).save(image, "PNG")
    body = {"mode": "scenes", "image_b64": base64.b64encode(image.getvalue()).decode("ascii"), "title": "Stage"}
    before_scenes = next(g for g in request(studio, "GET", "/api/plugins/sprite/state")["groups"] if g["mode"] == "scenes")
    assert not before_scenes["items"]
    state = invoke(studio, "sprite.add", body, mode="write")
    assert state["id"].startswith("scn_") and state["item"]["label"] == "Stage"
    project = request(studio, "GET", f"{ROOT}/state")
    sandbox = studio.projects_dir / project["info"]["path"] / "data/sprite"
    name = state["item"]["path"]
    assert not PureWindowsPath(name).drive and not PurePosixPath(name).is_absolute()
    with Image.open(sandbox / name) as persisted:
        assert persisted.size == (8, 8)
        assert persisted.convert("RGBA").getextrema() == ((200, 200), (200, 200), (200, 200), (255, 255))
    for view in (project, state):
        normalized = json.dumps(view).casefold().replace("\\\\", "/")
        assert str(studio.sandbox).replace("\\", "/").casefold() not in normalized
    assert invoke(studio, "no.such", status=404)["code"] == "not_found"
    assert invoke(studio, "plugins.enable", {"name": "fixture"}, mode="write", status=404)["code"] == "not_found"
    request(studio, "POST", "/api/lite/undo", {})
    after_scenes = next(g for g in request(studio, "GET", "/api/plugins/sprite/state")["groups"] if g["mode"] == "scenes")
    assert not after_scenes["items"]
