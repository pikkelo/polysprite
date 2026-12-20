"""Disabling a plugin cancels its active job and its queued job."""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import tomllib

import pytest

from regressions import ExpectedRegression
from test_agent_jobs import submit, wait
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request
from stand_in_worker import StandInWorker
from tiny_onnx_fixture import write_tiny_onnx_lm


def test_jobs_cancel_owner_called_on_plugin_disable(host):
    def prepare(server):
        folder = server.data_dir / "plugins-dev" / "sleeper"
        folder.mkdir(parents=True)
        (folder / "plugin.toml").write_text(
            'name = "sleeper"\nversion = "1.0.0"\napi = "1"\nmain = "plugin.js"\npermissions = []\n',
            encoding="utf-8",
        )
        (folder / "plugin.js").write_text("""
definePlugin({
  actions: {
    "sleeper.wait": {
      title: "Wait until stopped",
      http: "POST /wait",
      effect: "project",
      undo: "keep",
      long: true,
      run(ctx) {
        ctx.progress(0.5, "waiting");
        const deadline = Date.now() + 5000;
        while (Date.now() < deadline && !ctx.cancelled()) {}
        if (ctx.cancelled()) throw new ActionError("Stopped.", {code: "cancelled"});
        return {done: true};
      }
    }
  }
});
""", encoding="utf-8")

    app = Client(host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"}))
    assert app.post("/api/lite/plugins/enable", {"name": "sleeper"})[0] == 200
    assert app.post("/api/lite/projects/create", {"kind": "character"})[0] == 200
    first_status, first, _ = submit(app, "sleeper_wait", query="wait=0")
    second_status, second, _ = submit(app, "sleeper_wait", query="wait=0")
    assert first_status == second_status == 200, (first, second)
    jid = first["job_id"]
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        status, active, _ = app.get(f"/api/lite/jobs/{jid}")
        assert status == 200, active
        if active["progress"]["stage"] == "waiting":
            break
        time.sleep(0.01)
    assert active["status"] == "running" and active["progress"]["stage"] == "waiting", active
    assert app.get(f"/api/lite/jobs/{second['job_id']}")[1]["status"] == "queued"

    assert app.post("/api/lite/plugins/disable", {"name": "sleeper"})[0] == 200
    for job in (first, second):
        done = wait(app, job["job_id"])
        assert done["status"] == "cancelled", done


CONTENT_TYPES = {
    "html": "text/html", "js": "application/javascript", "svg": "image/svg+xml",
    "xml": "text/xml", "xhtml": "application/xhtml+xml", "dl-js": "text/javascript",
    "two": "text/plain, text/html", "dl-svg": "image/svg+xml", "dl-html": "text/html",
}


def test_plugin_route_blocks_inline_html_js_and_adds_nosniff(plugin_host):
    program = """
const types = CONTENT_TYPES;
const routes = {"GET /ok": {effect: "read", run() { return {ok: true}; }}};
for (const [name, content_type] of Object.entries(types)) {
  const filename = {"dl-js": "report.js", "dl-svg": "report.svg", "dl-html": "r.html"}[name];
  routes["GET /" + name] = {effect: "read", run() {
    return {content_type, ...(filename ? {filename} : {}), body: "<h1>report</h1>"};
  }};
}
definePlugin({routes});
""".replace("CONTENT_TYPES", json.dumps(CONTENT_TYPES))
    studio = plugin_host(("routesec", program, {}))
    base = "/api/plugins/routesec"
    status, headers, raw = studio.raw("GET", f"{base}/ok")
    assert status == 200 and json.loads(raw) == {"ok": True}
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["content-security-policy"] == "sandbox"
    deviations = {}
    for name in ("html", "js", "svg", "xml", "xhtml", "dl-js", "two"):
        status, headers, raw = studio.raw("GET", f"{base}/{name}")
        if status in (400, 403):
            error = json.loads(raw)
            if status == 400 and "can't answer script" in error["detail"]:
                continue
            deviations[name] = (status, error["code"], error["detail"])
        else:
            deviations[name] = (status, headers.get("content-type"))
    for name in ("dl-svg", "dl-html"):
        status, headers, raw = studio.raw("GET", f"{base}/{name}")
        assert status == 200 and raw == b"<h1>report</h1>"
        assert headers["x-content-type-options"] == "nosniff" and headers["content-security-policy"] == "sandbox"
        if name == "dl-html":
            assert headers["content-disposition"] == 'attachment; filename="r.html"'
    script_error = (403, "forbidden", "Plugin routes cannot serve executable script content types.")
    markup_error = (403, "forbidden", "Plugin routes cannot serve inline HTML, SVG, or XML; provide a filename to serve as attachment.")
    observed = dict.fromkeys(("html", "svg", "xml", "xhtml"), markup_error)
    observed.update(dict.fromkeys(("js", "dl-js"), script_error))
    observed["two"] = (200, "text/plain, text/html")
    if deviations == observed:
        raise ExpectedRegression("Native refusals use 403 and the response accepts a compound Content-Type.")
    assert not deviations, deviations


def test_ctx_onnx_run_generate_and_path_rewriting(plugin_host, tmp_path):
    script = """
definePlugin({actions: {"onnx_probe.check": {
  effect: "read", http: "POST /check",
  async run(ctx) {
    const model = ctx.me.modelPath("writer").token + "/onnx/model_q4.onnx";
    const input = ctx.nd("int64", [1, 3], BigInt64Array.from([1n, 0n, 3n]));
    const {logits} = await ctx.onnx.run(model, {input_ids: input});
    const draft = await ctx.onnx.generate(model, {}, {prompt_ids: [1, 0, 3], eos_token_ids: [2],
      max_tokens: 16, temperature: 0});
    const rewrite = await ctx.onnx.generate(model, {}, {prompt_ids: [1, 0, 4], eos_token_ids: [2],
      max_tokens: 16, temperature: 0.75, seed: 7});
    return {model, logits: {...logits.$nd, data: Array.from(new Float32Array(logits.data))}, draft, rewrite};
  },
}}});
"""
    worker = StandInWorker()
    fixture = tmp_path / "onnx-model"
    pins = write_tiny_onnx_lm(fixture)["onnx/model_q4.onnx"]
    manifest = (f'[sources]\nfixture = ["https://huggingface.co/fixture/onnx/resolve/{"1" * 40}"]\n'
                '[models.writer]\nlabel = "Writer"\nlicense = "MIT"\n'
                f'files = [{{path = "onnx/model_q4.onnx", from = "fixture:onnx/model_q4.onnx", size_bytes = {pins["size"]}, sha256 = "{pins["sha256"]}"}}]\n')
    studio = plugin_host(("onnx-probe", script, {
        "permissions": ["gpu"], "manifest": manifest,
    }), worker=worker)
    model_dir = studio.models_dir / "plugins/onnx-probe/writer"
    shutil.copytree(fixture, model_dir)
    answer = request(studio, "POST", "/api/plugins/onnx-probe/check", {})
    assert answer["model"] == "$model:plugins/onnx-probe/writer/onnx/model_q4.onnx"
    logits = answer["logits"]
    assert (logits["dtype"], logits["shape"]) == ("float32", [1, 1, 7]), logits
    row = logits["data"]
    assert row.index(max(row)) == 5
    assert answer["draft"]["token_ids"] == [5] and answer["rewrite"]["token_ids"] == [6], answer
    (run,) = worker.requests("/onnx/run")
    draft, rewrite = worker.requests("/onnx/generate")
    for sent in (run, draft, rewrite):
        assert Path(sent["model_path"]).samefile(model_dir / "onnx/model_q4.onnx")
    tensor = run["inputs"]["input_ids"]
    assert (tensor["dtype"], tensor["shape"]) == ("int64", [1, 3])
    assert struct.unpack("<3q", base64.b64decode(tensor["data_b64"])) == (1, 0, 3)
    assert (draft["eos_token_ids"], draft["max_tokens"], draft["temperature"]) == ([2], 16, 0)
    assert (rewrite["eos_token_ids"], rewrite["max_tokens"], rewrite["temperature"], rewrite["seed"]) == ([2], 16, 0.75, 7)


def test_me_model_reports_a_scoped_reference_and_installation(plugin_host):
    script = """
definePlugin({actions: {"model_probe.read": {
  effect: "read", http: "POST /model",
  run(ctx, {id, file}) {
    const path = ctx.me.modelPath(id);
    return {installed: path.installed, token: path.token, has: ctx.me.modelHas(id, file)};
  },
}}});
"""
    payload = b"fixture model bytes"
    manifest = (f'[sources]\nfixture = ["https://huggingface.co/fixture/models/resolve/{"1" * 40}"]\n'
                '[models.m]\nlabel = "M"\nlicense = "MIT"\n'
                f'files = [{{path = "a.onnx", from = "fixture:a.onnx", size_bytes = {len(payload)}, sha256 = "{hashlib.sha256(payload).hexdigest()}"}}]\n')
    studio = plugin_host(("model-probe", script, {"permissions": ["gpu"], "manifest": manifest}))
    path = studio.models_dir / "plugins/model-probe/m/a.onnx"
    route = "/api/plugins/model-probe/model"
    args = {"id": "m", "file": "a.onnx"}
    token = "$model:plugins/model-probe/m"
    assert request(studio, "POST", route, args) == {"installed": False, "token": token, "has": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    assert request(studio, "POST", route, args) == {"installed": True, "token": token, "has": True}
    traversal = request(studio, "POST", route, {**args, "file": "../b"}, status=400)
    assert traversal["code"] == "bad_request" and "inside the models folder" in traversal["detail"], traversal
    missing = request(studio, "POST", route, {**args, "id": "x"}, status=404)
    assert missing["code"] == "not_found" and "x" in missing["detail"], missing
    assert path.read_bytes() == payload


def test_an_update_adding_a_model_loads_and_the_download_asks_with_its_size(plugin_host):
    studio = plugin_host(("synth", "definePlugin({});", {"manifest": 'title = "Synth"\n'}))
    app = Client(studio)
    initial = app.info("synth")
    assert initial["state"] == "on" and initial["models"] == []
    manifest = studio.data_dir / "plugins-dev/synth/plugin.toml"
    with manifest.open("a", encoding="utf-8") as out:
        out.write(f'''
[sources]
fixture = ["https://huggingface.co/fixture/voice/resolve/{"a" * 40}"]
[models.voice]
label = "Voice Net"
license = "MIT"
files = [{{path = "model.onnx", from = "fixture:model.onnx", size_bytes = 2500000, sha256 = "{"a" * 64}"}}]
''')
    assert app.post("/api/lite/plugins/reload", {})[0] == 200
    active = app.info("synth")
    assert active["state"] == "on" and "Voice Net" in active["download_words"]
    (model,) = active["models"]
    assert (model["label"], model["license"], model["size_bytes"], model["installed"]) == (
        "Voice Net", "MIT", 2_500_000, False,
    )
    args = {"name": "synth", "model_id": "voice"}
    problem = request(studio, "POST", "/api/lite/plugins/download-model", args, status=409)
    assert problem["code"] == "needs_confirm"
    assert not Path(model["dir"]).exists()
    if problem["prompt"] == {"question": "Download Voice Net (2 MB)?", "size_words": "2 MB"} and "fix" not in problem:
        raise ExpectedRegression("Download confirmation rounds the size to 2 MB and omits the checked confirmation args.")
    assert problem["prompt"]["question"] == "Download Voice Net for Synth? It's 2.5 MB."
    assert problem["fix"]["needs_user_ok"] and problem["fix"]["args"] == {**args, "confirm": True}
    assert initial["download_words"] == "Downloads nothing"
