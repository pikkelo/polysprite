"""Endpoint settings and agent isolation on the native Studio Kernel."""

from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Thread

import pytest

from gguf_fixture import APP_MODEL, fake_gguf, install_language
from regressions import ExpectedRegression
from test_llm import LanguageWorker, model_response, require_builtin
from test_agent_jobs import wait
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request
from test_worker_bridge import gpu_probe, start as start_gpu

LLM = "/api/lite/settings/llm"
JOBS = "/api/lite/jobs"
AGENT = {"X-Polysprite-Actor": "agent"}


def settings(app, fields=None):
    if fields is None:
        status, config, _ = app.get(LLM)
    else:
        status, config, _ = app.post(LLM, fields)
    return status, config["endpoint"] if status == 200 else config


def test_llm_endpoint_types_keep_the_address(studio):
    app = Client(studio)
    status, config = settings(app)
    assert status == 200
    assert config["endpoint_type"] == "llama_cpp"
    assert config["endpoint"] == ""

    custom_url = "https://api.example.com/v1"
    status, config = settings(app, {"endpoint_type": "openai_compatible", "endpoint": custom_url})
    assert status == 200 and config["endpoint"] == custom_url and config["endpoint_type"] == "openai_compatible"
    status, config = settings(app, {"endpoint_type": "llama_cpp"})
    assert status == 200 and config["endpoint"] == custom_url

    for endpoint_type in ("unknown", "ollama"):
        status, error = settings(app, {"endpoint_type": endpoint_type})
        assert status == 400 and error["code"] == "bad_request", error


def test_url_validation_rejects_bad_schemes_and_credentials(studio):
    app = Client(studio)
    for bad in (
        "ftp://127.0.0.1:8080/v1",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8080/v1",
        "https://token@api.example.com/v1",
        "http://127.0.0.1:8080/v1?x=1",
    ):
        status, error = settings(app, {"endpoint": bad})
        assert status == 400 and error["code"] == "bad_request", (bad, status, error)
    settings(app, {"endpoint": "http://127.0.0.1:8080/v1"})
    status, config = settings(app, {"endpoint": " "})
    assert status == 200 and config["endpoint"] == "", config


def test_llm_routes_are_blocked_from_agent_jobs_and_call_action(studio):
    app = Client(studio)
    status, catalogue, _ = app.get("/api/lite/tools")
    assert status == 200
    listed = {tool["name"] for tool in catalogue["tools"]}
    for path in (LLM, f"{LLM}/test", "/api/lite/llm/warm"):
        status, error, _ = app.post(path, {}, headers=AGENT)
        assert status == 403 and error["code"] == "forbidden", (path, error)

    llm_ids = (
        ("llm.config.get", "llm_config_get", {}),
        ("llm.config.set", "llm_config_set", {"endpoint_model": "evil"}),
        ("llm.config.test", "llm_config_test", {}),
        ("llm.warm", "llm_warm", {}),
    )
    for action_id, tool_name, args in llm_ids:
        assert tool_name not in listed
        for target in (action_id, tool_name):
            status, error, _ = app.post(JOBS, {"tool": target, "args": args}, headers=AGENT)
            assert status == 404 and error["code"] == "not_found" and error["retryable"] is False and error["state_changed"] is False, (target, status, error)
            assert f"Unknown tool '{target}'." in error["detail"], (target, status, error)
            status, error, _ = app.post(
                JOBS, {"tool": "call_action", "args": {"name": target, "args": args}}, headers=AGENT,
            )
            if status == 404:
                assert error["code"] == "not_found", (target, status, error)
            else:
                assert status == 200 and error["tool"] == "call_action", (target, status, error)
                status, done, _ = app.get(f"{JOBS}/{error['job_id']}", query="wait=5")
                assert status == 200 and done["status"] == "failed", done
                assert done["error"]["code"] == "not_found", done


MODEL = "test-model"


def answer(text=None, *, calls=()):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = list(calls)
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}]}


class Script:
    def __init__(self):
        self.requests = []
        self.routes = {}
        self.calls = []
        self.replies = deque()
        self.entered = Event()
        self.release = Event()

    def send(self, status, body):
        self.replies.append((status, body))


@contextmanager
def endpoint(port):
    backend = Script()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, status, body):
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self.calls_append("GET", None)
            if self.path in backend.routes:
                self.send_json(*backend.routes[self.path])
                return
            self.send_json(200, {"data": [{"id": MODEL}]})

        def calls_append(self, method, payload):
            backend.calls.append((method, self.path, payload, self.headers.get("Authorization")))

        def do_POST(self):
            content = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = json.loads(content) if content else None
            self.calls_append("POST", payload)
            self.payload = payload
            if self.path in backend.routes:
                status, body = backend.routes[self.path]
                if callable(body):
                    body(self)
                else:
                    self.send_json(status, body)
                return
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": f"Unexpected route {self.path}"}})
                return
            backend.requests.append(payload)
            if not backend.replies:
                self.send_json(500, {"error": {"message": "Unexpected extra inference request."}})
                return
            status, body = backend.replies.popleft()
            if callable(body):
                body(self)
                return
            self.send_json(status, body)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}/v1", backend
        finally:
            backend.release.set()
            server.shutdown()
            thread.join()


def start_language(studio, content):
    request_job = {"action": "language.ask", "args": {"content": content}}
    code, _, job = studio.json("POST", JOBS, request_job, headers={"X-Polysprite-Actor": "plugin:language"})
    assert code == 200, job
    return job["job_id"]


def completed(studio, content):
    done = wait(Client(studio), start_language(studio, content))
    assert done["status"] == "succeeded", done
    return done["result"]


@pytest.fixture
def language_endpoint(studio, platform_ports):
    install_language(studio)
    with endpoint(platform_ports()) as (url, backend):
        configured = request(studio, "POST", LLM, {
            "endpoint": url, "endpoint_type": "openai_compatible", "default": f"e:{MODEL}",
            "local_llm_evict": "off",
        })
        assert configured["default"] == f"e:{MODEL}"
        yield studio, backend


@pytest.mark.parametrize("model", [MODEL, str(Path("models/qwen.gguf").resolve())])
def test_an_endpoint_model_gets_sampling_only_when_a_temperature_is_set(language_endpoint, model):
    studio, backend = language_endpoint
    key = f"e:{model}"
    request(studio, "POST", LLM, {"default": key})
    backend.send(200, answer("One."))
    completed(studio, "Hi")
    assert backend.requests[-1]["model"] == model
    assert not {"temperature", "top_p", "max_tokens", "seed"} & backend.requests[-1].keys(), backend.requests[-1]
    assert request(studio, "POST", LLM, {"temperatures": {key: 0.4}})["temperatures"] == {key: 0.4}
    backend.send(200, answer("Two."))
    completed(studio, "Hi again")
    assert backend.requests[-1]["temperature"] == 0.4
    assert request(studio, "POST", LLM, {"temperatures": {key: None}})["temperatures"] == {}
    backend.send(200, answer("Three."))
    completed(studio, "Once more")
    assert "temperature" not in backend.requests[-1]


def test_llama_slot_save_failure_keeps_model_loaded(gpu_probe, platform_ports):
    app, worker = gpu_probe
    install_language(app.server)
    with endpoint(platform_ports()) as (url, backend):
        request(app.server, "POST", LLM, {
            "endpoint": url, "endpoint_type": "llama_cpp", "api_key": "fixture", "default": f"e:{MODEL}",
        })
        slot = (200, [{"id": 0, "is_processing": False, "n_prompt_tokens": 0}])
        save_path = "/slots/0?action=save"
        backend.routes.update({
            f"/slots?model={MODEL}": slot,
            save_path: (400, {"error": "Slot save path unavailable."}),
            "/models/unload": (200, {}),
        })
        backend.send(200, answer("Hello."))
        assert completed(app.server, "hi")["text"] == "Hello."
        assert backend.requests[0]["id_slot"] == 0
        for seed in (1, 2):
            try:
                job = start_gpu(app, seed)
                assert worker.entered.wait(3)
            finally:
                worker.release.set()
            assert wait(app, job)["status"] == "succeeded"
        evictions = [row for row in backend.calls if row[1] == save_path or row[1].startswith("/models/")]
        assert len(evictions) == 2
        for method, path, body, auth in evictions:
            assert (method, path, auth) == ("POST", save_path, "Bearer fixture")
            assert body["model"] == MODEL and body["filename"].startswith("polysprite-slot-")
        request(app.server, "POST", LLM, {"local_llm_evict": "off"})
        assert wait(app, start_gpu(app, 3))["status"] == "succeeded"
        assert [row for row in backend.calls if row[1] == save_path or row[1].startswith("/models/")] == evictions


def test_stop_reaches_the_worker_on_the_builtin_model(host):
    worker = LanguageWorker()
    studio = host(worker=worker)
    require_builtin(studio)
    fake_gguf(studio.models_dir.joinpath(*APP_MODEL))

    def slow():
        worker.entered.set()
        assert worker.release.wait(8)
        return 200, {"ok": True, "interrupted": True}

    worker.completions.append(slow)
    job = start_language(studio, "hello")
    try:
        assert worker.entered.wait(4)
        request(studio, "POST", f"/api/lite/jobs/{job}/cancel", {})
        reached_worker = worker.cancelled.wait(3)
    finally:
        worker.release.set()
    done = wait(Client(studio), job)
    assert done["status"] == "cancelled" and len(worker.received) == 1, done
    worker.completions.append(model_response("Recovered."))
    following = wait(Client(studio), start_language(studio, "Still there?"))
    assert following["status"] == "succeeded" and following["result"]["text"] == "Recovered."
    if not reached_worker:
        raise ExpectedRegression("The language job cancels but never sends the active worker its cancellation request.")
