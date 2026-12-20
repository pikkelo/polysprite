"""The native host's GPU turn and Stop tested against a gated CPU worker."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
from threading import Event
import time

import pytest

from regressions import ExpectedRegression
from stand_in_worker import StandInWorker
from test_agent_jobs import submit, wait
from test_plugin_authoring import Client

ENDPOINT = "/anima/generate"


class GatedWorker(StandInWorker):
    def __init__(self):
        self.entered = Event()
        self.release = Event()
        self.calls = []
        self.cancels = []
        self.errors = {}
        super().__init__()

    def _post(self, path, raw):
        if path == "/cancel":
            self.cancels.append(json.loads(raw) if raw else {})
        if path != ENDPOINT:
            return super()._post(path, raw)
        payload = json.loads(raw)
        self.calls.append(payload)
        self.entered.set()
        if not self.release.wait(10):
            return 500, {"error": "Test did not release the worker."}
        if payload["seed"] in self.errors:
            return 500, {"error": self.errors[payload["seed"]]}
        return 200, {"ok": True, "n": 1}


@pytest.fixture
def gpu_probe(host):
    def prepare(server):
        plugin = server.data_dir / "plugins-dev" / "gpu-probe"
        plugin.mkdir(parents=True)
        (plugin / "plugin.toml").write_text(
            'name = "gpu-probe"\nversion = "1.0.0"\napi = "1"\nmain = "plugin.js"\npermissions = ["gpu", "projects"]\n',
            encoding="utf-8",
        )
        (plugin / "plugin.js").write_text("""
definePlugin({
  actions: {
    "gpu_probe.run": {
      title: "Run the worker probe",
      effect: "global",
      http: "POST /run",
      args: {type: "object", properties: {seed: {type: "integer"}}},
      async run(ctx, {seed}) {
        ctx.progress(0.5, "generate_anima");
        const result = await ctx.gpu.call("/anima/generate", {seed});
        return {ok: result.ok, n: result.n};
      }
    },
    "gpu_probe.twice": {
      title: "Submit two worker requests",
      effect: "global",
      long: true,
      async run(ctx) {
        await ctx.gpu.call("/anima/generate", {seed: 7});
        ctx.progress(0.5, "halfway");
        const deadline = Date.now() + 3000;
        while (Date.now() < deadline && !ctx.cancelled()) {}
        if (ctx.cancelled()) throw new ActionError("Stopped.", {code: "cancelled"});
        await ctx.gpu.call("/anima/generate", {seed: 8});
        return {done: true};
      }
    },
    "gpu_probe.project": {
      title: "Run a project worker action", effect: "project", undo: "snapshot", gpu: true,
      args: {type: "object", properties: {seed: {type: "integer"}}, required: ["seed"]},
      async run(ctx, {seed}) {
        ctx.progress(0.5, "project worker");
        await ctx.gpu.call("/anima/generate", {seed});
        ctx.project.setData({worker_seed: seed});
        return {seed};
      }
    },
    "gpu_probe.info": {
      title: "Read the scoped worker run", effect: "read", http: "POST /info",
      async run(ctx, {seed}) {
        const empty = await ctx.gpu.lastRun();
        const vram = ctx.gpu.vram();
        if (seed != null) await ctx.gpu.call("/anima/generate", {seed});
        return {empty, last: await ctx.gpu.lastRun(), policy: vram.policy};
      }
    }
  }
});
""", encoding="utf-8")

    worker = GatedWorker()
    app = Client(host(prepare=prepare, worker=worker, extra_env={"POLYSPRITE_DEV": "1"}))
    status, body, _ = app.post("/api/lite/plugins/enable", {"name": "gpu-probe"})
    assert status == 200 and body["state"] == "on", body
    return app, worker


def start(app, seed):
    status, job, _ = submit(app, "gpu_probe_run", {"seed": seed}, query="wait=0")
    assert status == 200, job
    return job["job_id"]


def stage(app, jid):
    for _ in range(100):
        status, job, _ = app.get(f"/api/lite/jobs/{jid}")
        assert status == 200 and job["status"] == "running", job
        if job["progress"]["stage"] == "generate_anima":
            return
        time.sleep(0.01)
    raise AssertionError(f"{jid} never reached the worker stage")


def test_http_internal_job_header_cannot_claim_an_existing_gpu_turn(gpu_probe):
    app, worker = gpu_probe
    first = start(app, 7)
    try:
        assert worker.entered.wait(3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            request = pool.submit(
                app.post, "/api/plugins/gpu-probe/run", {"seed": 8},
                headers={"X-Polysprite-Internal-Job": "1"},
            )
            try:
                with pytest.raises(TimeoutError):
                    request.result(timeout=0.3)
                assert worker.calls == [{"seed": 7}]
            finally:
                worker.release.set()
            status, result, _ = request.result(timeout=5)
            assert status == 200 and result == {"ok": True, "n": 1}
        assert wait(app, first)["status"] == "succeeded"
        assert worker.calls == [{"seed": 7}, {"seed": 8}]
    finally:
        worker.release.set()


def test_a_job_sends_events_and_stop_prevents_more_worker_calls(gpu_probe):
    from test_agent_confirm import event

    app, worker = gpu_probe
    with app.events() as stream:
        status, start_job, _ = submit(app, "gpu_probe_twice", query="wait=0")
        assert status == 200
        jid = start_job["job_id"]
        try:
            assert worker.entered.wait(3)
            assert worker.calls == [{"seed": 7}]
            worker.release.set()
            for _ in range(10):
                message = event(stream, "job")
                if message.get("id") == jid and message.get("progress", {}).get("fraction") == 0.5:
                    break
            else:
                pytest.fail(f"{jid} never sent its first progress event")
            assert message["progress"]["stage"] == "halfway"
            assert app.post(f"/api/lite/jobs/{jid}/cancel", {})[0] == 200
        finally:
            worker.release.set()
        done = wait(app, jid)
        assert done["status"] == "cancelled" and done["error"]["code"] == "cancelled", done
        assert worker.calls == [{"seed": 7}]


def test_stop_cancels_the_active_worker_call_as_well_as_the_plugin(gpu_probe):
    app, worker = gpu_probe
    jid = start(app, 44)
    try:
        assert worker.entered.wait(3) and worker.calls == [{"seed": 44}]
        assert app.post(f"/api/lite/jobs/{jid}/cancel", {})[0] == 200
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not worker.cancels:
            time.sleep(0.01)
    finally:
        worker.release.set()
    cancelled = wait(app, jid)
    assert cancelled["status"] == "cancelled" and cancelled["error"]["code"] == "cancelled", cancelled
    assert wait(app, start(app, 45))["status"] == "succeeded"
    assert worker.calls == [{"seed": 44}, {"seed": 45}]
    if not worker.cancels:
        raise ExpectedRegression("The plugin job is cancelled but the in-flight worker receives no Stop signal.")
    assert len(worker.cancels) == 1, worker.cancels


def test_exclusive_job_waits_for_project_writer_and_cancels_without_interrupting_it(gpu_probe):
    app, worker = gpu_probe
    assert app.post("/api/lite/projects/create", {"kind": "character"})[0] == 200
    status, first, _ = app.post("/api/lite/jobs", {"action": "gpu_probe.project", "args": {"seed": 31}}, query="wait=0")
    assert status == 200, first
    try:
        assert worker.entered.wait(3)
        waiting = []
        for seed in (32, 33, 34):
            status, job, _ = submit(app, "gpu_probe_project", {"seed": seed}, query="wait=0")
            assert status == 200 and job["status"] == "queued", job
            waiting.append(job["job_id"])
        for position, jid in enumerate(waiting, 1):
            status, job, _ = app.get(f"/api/lite/jobs/{jid}", query="wait=0")
            assert status == 200 and job["status"] == "queued" and job["queue_position"] == position, job
        status, read, _ = submit(app, "find_tools", {"task": "palette"}, query="wait=3")
        assert status == 200 and read["status"] == "succeeded", read
        status, cancelled, _ = app.post(f"/api/lite/jobs/{waiting[1]}/cancel", {})
        assert status == 200 and cancelled["status"] == "cancelled" and "queue_position" not in cancelled, cancelled
        assert app.get(f"/api/lite/jobs/{waiting[2]}")[1]["queue_position"] == 2
        stopped = wait(app, waiting[1])
        assert stopped["status"] == "cancelled" and stopped["error"]["code"] == "cancelled", stopped
        assert worker.calls == [{"seed": 31}] and worker.cancels == []
        assert app.get(f"/api/lite/jobs/{first['job_id']}", query="wait=0")[1]["status"] == "running"
    finally:
        worker.release.set()
    for jid, seed in zip((first["job_id"], waiting[0], waiting[2]), (31, 32, 34)):
        done = wait(app, jid)
        assert done["status"] == "succeeded" and done["result"] == {"seed": seed}, done
    assert worker.calls == [{"seed": seed} for seed in (31, 32, 34)] and worker.cancels == []
    assert app.get("/api/lite/state")[1]["project"]["data"]["worker_seed"] == 34
    if stopped["error"]["detail"] == "Stopped.":
        raise ExpectedRegression("Queued work cancels correctly, but its error omits that it stopped before starting.")
    assert "before it started" in stopped["error"]["detail"], stopped
    assert cancelled["cancel_requested"] is True


def test_an_error_in_the_block_still_gives_the_turn_back(gpu_probe):
    app, worker = gpu_probe
    worker.errors[2] = "Worker fixture ran out of memory."
    first = start(app, 2)
    try:
        assert worker.entered.wait(3)
        stage(app, first)
        second = start(app, 3)
        stage(app, second)
        assert worker.calls == [{"seed": 2}]
    finally:
        worker.release.set()
    failed = wait(app, first)
    assert failed["status"] == "failed" and "out of memory" in failed["error"]["detail"], failed
    result = wait(app, second)
    assert result["status"] == "succeeded" and result["result"] == {"ok": True, "n": 1}
    assert worker.calls == [{"seed": 2}, {"seed": 3}]
    status, out, _ = app.get("/api/lite/jobs")
    assert status == 200 and all(row["status"] not in ("running", "queued") for row in out["jobs"])


def test_worker_info_keeps_the_last_run_scoped_to_the_call(gpu_probe):
    app, worker = gpu_probe
    worker.release.set()
    route = "/api/plugins/gpu-probe/info"
    status, report, _ = app.post(route, {"seed": 9})
    assert status == 200, report
    status, vram, _ = app.get("/api/lite/vram")
    assert status == 200 and report["policy"] == vram["policy"], (report, vram)
    assert isinstance(report["policy"]["low_vram"], bool)
    assert not report["empty"] and report["last"]["endpoint"] == ENDPOINT
    assert report["last"]["elapsed_s"] >= 0 and worker.calls == [{"seed": 9}]
    status, fresh, _ = app.post(route, {})
    assert status == 200 and not fresh["empty"] and not fresh["last"], fresh


def test_gpu_job_oom_error_is_normalized_in_job_record(gpu_probe):
    app, worker = gpu_probe
    worker.release.set()
    hints = (
        "CUDA out of memory", "torch.OutOfMemoryError: failed", "CUDNN_STATUS_ALLOC_FAILED",
        "VK_ERROR_OUT_OF_DEVICE_MEMORY at 0x1", "VRAM full during sampling",
        "Ran out of GPU memory while decoding",
    )
    worker.errors.update(enumerate((*hints, "invalid mesh index")))
    errors = []
    for seed, message in worker.errors.items():
        failed = wait(app, start(app, seed))
        assert failed["status"] == "failed", failed
        error = failed["error"]
        assert message in error["detail"]
        errors.append(error)
    assert errors[-1]["code"] != "out_of_memory"
    observed = [error["code"] for error in errors[:-1]]
    if observed == ["out_of_memory", "unavailable", "unavailable", "unavailable", "out_of_memory", "unavailable"]:
        assert all("kind" not in error and "fix" not in error for error in errors[:-1]), errors
        raise ExpectedRegression("Only two pinned OOM messages are recognized and job records omit recovery guidance.")
    for error in errors[:-1]:
        assert error["code"] == "out_of_memory" and error["kind"] == "oom", error
        assert error["retryable"] is True
        assert error["fix"] == {"tool": "free_gpu_memory", "args": {}, "needs_user_ok": False}
        assert "Next: free_gpu_memory {}." in error["detail"]


def test_gpu_oom_hints_catch_webgpu_buffer_failures(gpu_probe):
    app, worker = gpu_probe
    worker.release.set()
    hints = (
        "vkAllocateMemory failed with VK_ERROR_OUT_OF_DEVICE_MEMORY",
        "dit_turbo step 0: WebGPU error scope failed. type=2. [Invalid Buffer (unlabeled)]",
        "CUDA out of memory",
    )
    worker.errors.update(enumerate((*hints, "Missing HY3D ONNX file")))
    errors = []
    for seed, message in worker.errors.items():
        failed = wait(app, start(app, seed))
        assert failed["status"] == "failed", failed
        assert message in failed["error"]["detail"]
        errors.append(failed["error"])
    assert errors[-1]["code"] != "out_of_memory"
    assert all(error["code"] == "out_of_memory" and error["kind"] == "oom" for error in errors[:-1]), errors


def test_errors_reach_plugins_without_paths(gpu_probe):
    app, worker = gpu_probe
    worker.errors[1] = r"Diffusion model not found: C:\fixture\models\anima\x.st"
    worker.errors[2] = "POST /api/plugins/gpu-probe/run failed"
    worker.release.set()
    first = wait(app, start(app, 1))["error"]["detail"]
    second = wait(app, start(app, 2))["error"]["detail"]
    assert "/api/plugins/gpu-probe/run" in second
    assert "C:" not in first and "fixture" not in first
    if first == "Diffusion model not found: <path>":
        raise ExpectedRegression("Path stripping also removes the model basename needed to identify the missing file.")
    assert first == "Diffusion model not found: x.st"


def test_the_block_waits_for_a_running_job_and_stop_gives_up_the_wait(gpu_probe):
    app, worker = gpu_probe
    first = start(app, 3)
    try:
        assert worker.entered.wait(2)
        stage(app, first)
        second = start(app, 4)
        stage(app, second)
        assert worker.calls == [{"seed": 3}], worker.calls
        assert app.post(f"/api/lite/jobs/{second}/cancel", {})[0] == 200
        status, stopped, _ = app.get(f"/api/lite/jobs/{second}", query="wait=2")
        assert status == 200, stopped
        waiting_for_turn = stopped["status"] == "running"
        if not waiting_for_turn:
            assert stopped["status"] == "cancelled" and stopped["error"]["code"] == "cancelled", stopped
        assert worker.calls == [{"seed": 3}], worker.calls
    finally:
        worker.release.set()
    done = wait(app, first)
    assert done["status"] == "succeeded" and done["result"] == {"ok": True, "n": 1}, done

    third = wait(app, start(app, 5))
    assert third["status"] == "succeeded" and third["result"] == {"ok": True, "n": 1}, third
    assert worker.calls == [{"seed": 3}, {"seed": 5}], worker.calls
    if waiting_for_turn:
        stopped = wait(app, second)
        assert stopped["status"] == "cancelled" and stopped["error"]["code"] == "cancelled", stopped
        raise ExpectedRegression("The waiting call did not finish cancellation until the active turn was released.")
