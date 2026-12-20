"""Credentialed endpoint redirects through two isolated loopback services."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import pytest
from PIL import Image

from regressions import ExpectedRegression
from stand_in_worker import StandInWorker
from gguf_fixture import APP_MODEL, fake_gguf, install_language
from test_agent_jobs import wait
from test_plugin_ctx_gpu import request
from test_worker_bridge import gpu_probe, start as start_gpu, stage

SETTINGS = "/api/lite/settings/llm"
WARM = "/api/lite/llm/warm"
APP_KEY = "b:gemma-4-E2B-it"


@contextmanager
def endpoint(port, models=None):
    requests = []
    redirects = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            if self.path in redirects:
                self.send_response(302)
                self.send_header("Location", redirects[self.path])
                self.end_headers()
                return
            payload = {"data": [{"id": "test-model"}]} if models is None else models
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}", requests, redirects
        finally:
            server.shutdown()
            thread.join()


def test_credentialed_endpoint_redirect_is_limited_to_its_origin(studio, platform_ports):
    path = "/api/lite/settings/llm/test"
    with endpoint(platform_ports()) as (origin, requests, redirects):
        redirects["/v1/models"] = f"{origin}/models"
        status, _, answer = studio.json("POST", path, {"endpoint": f"{origin}/v1", "api_key": "test"})
        assert status == 200 and answer["ok"] is True, answer
        assert requests == [("/v1/models", "Bearer test"), ("/models", "Bearer test")], requests

        with endpoint(platform_ports()) as (other_origin, others, _):
            redirects["/v1/models"] = f"{other_origin}/models"
            status, _, answer = studio.json("POST", path, {"endpoint": f"{origin}/v1", "api_key": "test"})
            assert status >= 400 or answer["ok"] is False, answer
            assert requests[-1] == ("/v1/models", "Bearer test"), requests
            assert others == [], others


def test_endpoint_test_remembers_models_and_kind(studio, platform_ports):
    llama = {"models": [{"name": "qwen"}], "data": [{"id": "qwen"}]}
    openai = {"data": [{"id": "gpt"}, {"id": "mini"}]}
    with endpoint(platform_ports(), llama) as (first, requests, _), endpoint(platform_ports(), openai) as (second, others, _):
        url = first + "/v1"
        request(studio, "POST", SETTINGS, {"endpoint": url, "api_key": "test-key", "endpoint_type": "openai_compatible"})
        detected = request(studio, "POST", f"{SETTINGS}/test", {})
        assert detected["ok"] and detected["models"] == ["qwen"] and detected["endpoint_type"] == "llama_cpp"
        stored = request(studio, "GET", SETTINGS)["endpoint"]
        assert stored["models"] == ["qwen"] and stored["endpoint_type"] == "openai_compatible"
        detected = request(studio, "POST", f"{SETTINGS}/test", {"endpoint": second + "/v1"})
        assert detected["ok"] and detected["models"] == ["gpt", "mini"] and detected["endpoint_type"] == "openai_compatible"
        assert request(studio, "GET", SETTINGS)["endpoint"] == stored
        updated = request(studio, "POST", SETTINGS, {"endpoint": second + "/v1"})["endpoint"]
        assert updated["models"] == [] and not updated["has_api_key"]
        assert requests == [("/v1/models", "Bearer test-key")] and others == [("/v1/models", None)]


def avail_package(name):
    script = """
definePlugin({actions: {"PLUGIN.available": {
  http: "POST /available", effect: "read", run(ctx, {task}) { return ctx.llm.available(task); },
}}});
""".replace("PLUGIN", name)
    return (name, script, {"permissions": ["llm"], "manifest": '[llm.writer]\nlabel = "Writer"\n'})


def availability(studio, name="namer"):
    return request(studio, "POST", f"/api/plugins/{name}/available", {"task": "writer"})


def require_builtin(studio):
    install_language(studio)
    if not request(studio, "GET", SETTINGS)["has_builtin"]:
        pytest.skip("requires --llm")


def test_settings_round_trip_task_models_and_availability(plugin_host):
    studio = plugin_host(avail_package("namer"))
    install_language(studio)
    config = request(studio, "GET", SETTINGS)
    if config["has_builtin"]:
        assert config["default"] == APP_KEY and config["builtin_installed"] is False
        assert config["models"] == [] and config["names"] == {APP_KEY: "Gemma 4 E2B"}
        pre = availability(studio)
        assert not pre["ok"] and pre["source"] == "builtin" and pre["reason"] == "Download the language model first."
        fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
        assert availability(studio)["ok"]
    config = request(studio, "POST", SETTINGS, {
        "tasks": {"namer.writer": "e:qwen", "language.writer": "off"}, "endpoint": "http://127.0.0.1:9/v1",
    })
    assert config["tasks"] == {"namer.writer": "e:qwen", "language.writer": "off"}
    assert config["endpoint"]["endpoint"] == "http://127.0.0.1:9/v1"
    names = {"e:qwen": "qwen", "off": "Off"}
    if config["has_builtin"]:
        names[APP_KEY] = "Gemma 4 E2B"
    assert config["names"] == names
    assert availability(studio)["source"] == "endpoint"
    config = request(studio, "POST", SETTINGS, {"tasks": {"language.writer": "default"}, "default": "e:qwen"})
    assert config["tasks"] == {"namer.writer": "e:qwen"} and config["default"] == "e:qwen"
    request(studio, "POST", SETTINGS, {"tasks": {"namer.writer": "e:/models/qwen.gguf"}})
    public = availability(studio)
    assert public["key"] == public["name"] == "<path>"
    if config["has_builtin"]:
        request(studio, "POST", SETTINGS, {"default": "b:gone", "tasks": {"namer.writer": "default"}})
        assert availability(studio)["reason"] == "That language model isn't in the models folder anymore."
    for invalid in ({"default": "gemma"}, {"tasks": {"x": "maybe"}}, {"default": "e:"}, {"endpoint": "ftp://x"}):
        assert request(studio, "POST", SETTINGS, invalid, status=400)["code"] == "bad_request"
    status, _, error = studio.json("POST", SETTINGS, {"source": "builtin"})
    if status == 200 and error["default"] == "b:gone":
        raise ExpectedRegression("LLM settings silently ignore the retired and unknown source field.")
    assert status == 400 and error["code"] == "bad_request"


def test_plugin_tasks_are_named_per_owner(plugin_host):
    studio = plugin_host(avail_package("namer"), avail_package("other"))
    require_builtin(studio)
    fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    request(studio, "POST", SETTINGS, {"tasks": {"namer.writer": "off"}})
    one, two = availability(studio), availability(studio, "other")
    assert one["source"] == "off" and not one["ok"]
    assert two["ok"] and two["source"] == "builtin" and two["name"] == "Gemma 4 E2B"
    assert "model" not in two
    assert request(studio, "GET", SETTINGS)["builtin_installed"]


def test_chat_format_rules(studio):
    require_builtin(studio)
    templates = {
        "gemma4": ("<|turn>", "gemma4"),
        "chatml": ("<|im_start|>assistant<|im_end|>", "template"),
        "llama3": ("llama3", "template"),
        "mistral": ("mistral-v7", "template"),
        "header": ("<|start_header_id|>x<|end_header_id|>", "template"),
        "incomplete": ("<|start_header_id|>", None),
        "absent": (None, None),
    }
    for name, (template, _) in templates.items():
        meta = {"tokenizer.chat_template": template} if template is not None else {}
        fake_gguf(studio.models_dir / "llm" / name / f"{name}.gguf", meta)
    found = {row["key"]: row for row in request(studio, "GET", SETTINGS)["models"]}
    for name, (_, format_name) in templates.items():
        assert found[f"b:{name}"].get("format") == format_name, (name, found[f"b:{name}"])


def test_warm_loads_the_model_only_when_installed_and_used(host):
    worker = StandInWorker()
    studio = host(worker=worker)
    require_builtin(studio)
    out = request(studio, "POST", WARM, {})
    assert out["warmed"] is False and out["reason"] == "not_installed"
    assert not worker.requests("/llm/load")
    model = fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    worker.queue("/llm/load", answer={"ok": True, "elapsed_s": 0.5})
    out = request(studio, "POST", WARM, {})
    assert out["warmed"] is True, out
    wire = worker.requests("/llm/load")[-1]
    assert Path(wire["model_path"]).resolve() == model.resolve() and wire["n_ctx"] == 8192
    assert "mmproj_path" not in wire
    reader = fake_gguf(model.with_name("mmproj-F16.gguf"), {"general.type": "mmproj"})
    worker.queue("/llm/load", answer={"ok": True, "elapsed_s": 2.5})
    assert request(studio, "POST", WARM, {})["warmed"]
    wire = worker.requests("/llm/load")[-1]
    assert Path(wire["mmproj_path"]).resolve() == reader.resolve()
    request(studio, "POST", SETTINGS, {"default": "off"})
    out = request(studio, "POST", WARM, {})
    assert out["warmed"] is False and out["reason"] == "not_used"
    assert len(worker.requests("/llm/load")) == 2


def test_warm_never_waits_for_a_busy_gpu(gpu_probe):
    app, worker = gpu_probe
    studio = app.server
    require_builtin(studio)
    fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    job = start_gpu(app, 2)
    try:
        assert worker.entered.wait(3)
        stage(app, job)
        before = time.monotonic()
        assert request(studio, "POST", WARM, {}) == {"ok": True, "warmed": False, "reason": "busy"}
        assert time.monotonic() - before < 2.0
        assert worker.requests("/llm/load") == []
    finally:
        worker.release.set()
    assert wait(app, job)["status"] == "succeeded"


class LanguageWorker(StandInWorker):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        self.completions = []
        self.received = []

    def _post(self, path, raw):
        if path == "/cancel":
            self.cancelled.set()
        if path != "/llm/generate":
            return super()._post(path, raw)
        self.received.append(json.loads(raw))
        if not self.completions:
            return 500, {"error": "Unexpected model request."}
        response = self.completions.pop(0)
        return response() if callable(response) else response


def model_response(text=None, *, calls=()):
    return 200, {"ok": True, "text": text or "", "tool_calls": list(calls), "finished": True}


@pytest.fixture
def builtin_ask(plugin_host):
    probe = """
definePlugin({actions: {"ask_probe.ask": {
  http: "POST /ask", effect: "read",
  run(ctx, args) {
    const schema = {type: "object", properties: {name: {type: "string"}}, required: ["name"]};
    const check = data => { if (!data.name) throw new Error("name is empty"); };
    return ctx.llm.ask("writer", args.messages, args.structured ? {schema, check, repairs: args.repairs ?? 2} : {});
  },
}, "ask_probe.paint": {
  http: "POST /paint", effect: "global", async run(ctx, {fail}) {
    const model = "$model:anima/anima.safetensors";
    const result = await ctx.gpu.call("/anima/generate", {width: 8, height: 8, models: {dit_path: model},
      out_path: {$out_file: ".png"}});
    if (fail) throw new ActionError("nope", {code: "bad_request"});
    const png = result.$out_blobs.out_path;
    const pixels = ctx.kernels.image_decode_rgba_nd({image: png});
    const crop = ctx.kernels.image_resize({image: png, width: 1, height: 1, filter: "box"}).blob;
    const small = ctx.kernels.image_decode_rgba_nd({image: crop});
    const digest = ctx.kernels.hash_sha256({data: ctx.blobs.read(png)}).sha256;
    return {model, px: new Uint8Array(pixels.data)[0], shape: pixels.$nd.shape, small: small.$nd.shape, digest,
      exposed: result.out_path ?? null};
  },
}, "ask_probe.available": {http: "POST /available", effect: "read", run(ctx, {task}) { return ctx.llm.available(task); }} }});
"""
    worker = LanguageWorker()
    studio = plugin_host(("ask-probe", probe, {
        "permissions": ["llm", "gpu"], "manifest": '[llm.writer]\nlabel = "Writer"\n',
    }), worker=worker)
    require_builtin(studio)
    return studio, worker


def ask_payload(text, *, structured=False):
    return {"messages": [{"role": "user", "content": text}], "structured": structured}


ASK = "/api/plugins/ask-probe/ask"


def test_ask_builtin_sends_prompt_grammar_and_repairs_bad_answers(builtin_ask):
    studio, worker = builtin_ask
    model = fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    worker.completions.extend([model_response('{"name": ""}'), model_response('{"name": "Mira"}')])
    out = request(studio, "POST", ASK, ask_payload("Name a knight.", structured=True))
    assert (out["data"], out["source"], out["tries"]) == ({"name": "Mira"}, "builtin", 2), out
    first, second = worker.received
    assert Path(first["model_path"]).resolve() == model.resolve()
    assert "root ::=" in first["grammar"], first
    assert first["messages"] == [{"role": "user", "content": "Name a knight."}]
    assert second["messages"][-2] == {"role": "assistant", "content": '{"name": ""}'}
    assert "That answer has a problem: name is empty." in second["messages"][-1]["content"]
    worker.completions.append(model_response("Hello."))
    assert request(studio, "POST", ASK, ask_payload("hi"))["text"] == "Hello."
    assert not worker.received[-1].get("grammar")
    worker.completions.extend([model_response("not json")] * 3)
    status, _, err = studio.json("POST", ASK, ask_payload("x", structured=True))
    assert status >= 400 and err["code"] == "bad_answer" and len(worker.received) == 6, err
    assert (first["temperature"], first["top_p"]) == (1.0, 0.95) and not {"max_tokens", "seed"} & first.keys(), first


def test_ask_builtin_stop_too_long_and_missing_model(builtin_ask):
    studio, worker = builtin_ask
    args = ask_payload("x")
    status, _, err = studio.json("POST", ASK, args)
    assert status >= 400 and err["code"] == "unavailable" and "Download" in err["detail"], err
    assert worker.received == []
    fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    worker.completions.append((200, {"ok": True, "interrupted": True}))
    stop_status, _, stopped = studio.json("POST", ASK, args)
    worker.completions.append((413, {"ok": False, "error": "The request is too long for the language model."}))
    status, _, err = studio.json("POST", ASK, args)
    assert len(worker.received) == 2
    if (stop_status, stopped, status, err) == (
        200, {"text": "", "data": None, "source": "builtin", "tries": 1},
        400, {"detail": "The request is too long for the language model.", "code": "bad_request",
              "retryable": False, "state_changed": False},
    ):
        raise ExpectedRegression("Interrupted ask succeeds with empty text and context overflow becomes bad_request.")
    assert stop_status >= 400 and stopped["code"] == "cancelled", stopped
    assert status == 408 and err["code"] == "too_long", err


def test_the_runtime_reaches_kernels_llm_and_the_gpu(builtin_ask):
    studio, worker = builtin_ask
    fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    available = request(studio, "POST", "/api/plugins/ask-probe/available", {"task": "writer"})
    assert available["ok"] and available["source"] == "builtin"
    worker.completions.extend([model_response('{"name": 3}'), model_response('{"name": ""}'),
                               model_response('{"name": "Kat"}')])
    answer = request(studio, "POST", ASK, ask_payload("Name someone.", structured=True))
    assert answer["data"]["name"] == "Kat" and answer["tries"] == 3
    model = studio.models_dir / "anima/anima.safetensors"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"CPU fixture weight")
    paint = "/api/plugins/ask-probe/paint"
    for fail in (False, True):
        worker.queue("/anima/generate", image=Image.new("RGB", (8, 8), (33, 33, 33)))
        out = request(studio, "POST", paint, {"fail": fail}, status=400 if fail else 200)
        path = worker.requests("/anima/generate")[-1]
        assert Path(path["models"]["dit_path"]).samefile(model)
        assert not Path(path["out_path"]).exists()
        if fail:
            assert out["detail"] == "nope"
        else:
            assert (out["model"], out["px"], out["shape"], out["small"], out["exposed"]) == (
                "$model:anima/anima.safetensors", 33, [8, 8, 4], [1, 1, 4], None,
            )
            assert len(out["digest"]) == 64


def test_llm_ask_once_names_the_plugins_task_and_never_retries(builtin_ask):
    studio, worker = builtin_ask
    fake_gguf(studio.models_dir.joinpath(*APP_MODEL))
    route = "/api/plugins/ask-probe/available"
    assert request(studio, "POST", route, {"task": "writer"})["ok"]
    wrong = request(studio, "POST", route, {"task": "critic"}, status=404)
    assert "llm.critic" in wrong["detail"], wrong
    worker.completions.extend([model_response('{"name": 3}'), model_response("plain")])
    args = {**ask_payload("hi", structured=True), "repairs": 0}
    status, _, error = studio.json("POST", ASK, args)
    assert status == 400 and error["code"] == "bad_answer" and len(worker.received) == 1, error
    assert request(studio, "POST", ASK, ask_payload("hi"))["text"] == "plain"
    assert len(worker.received) == 2
