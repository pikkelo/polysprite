"""Job reads, errors and cancellation from the app-layer acceptance suite."""

import time

import pytest

from regressions import ExpectedRegression
from test_plugin_authoring import Client

JOBS = "/api/lite/jobs"
AGENT = {"X-Polysprite-Actor": "agent"}

PLUGIN = """
definePlugin({
  actions: {
    "probe.slow": {
      title: "Work until stopped",
      description: "Work until stopped.",
      effect: "project",
      undo: "keep",
      run(ctx) {
        ctx.progress(0.5, "halfway");
        const deadline = Date.now() + 5000;
        while (Date.now() < deadline && !ctx.cancelled()) {}
        if (ctx.cancelled()) throw new ActionError("Stopped.", {code: "cancelled"});
        return {done: true};
      }
    },
    "probe.stopped": {
      title: "Stop part-way",
      description: "Stop part-way.",
      effect: "project",
      undo: "keep",
      args: {type: "object", properties: {wait: {type: "boolean", default: false}}},
      run(ctx, {wait}) {
        const deadline = Date.now() + (wait ? 5000 : 0);
        while (Date.now() < deadline && !ctx.cancelled()) {}
        return {interrupted: true, generated: []};
      }
    },
    "probe.invalid": {
      title: "Refuse an invalid change", effect: "read",
      run() { throw new ActionError("Draw at least one knife line first.", {code: "bad_request"}); }
    },
    "probe.echo": {
      title: "Echo the arguments", effect: "project", undo: "keep",
      args: {type: "object", additionalProperties: false, properties: {tag: {type: "string"}}},
      run(ctx, args) { return args; }
    },
    "probe.boom": {
      title: "Run the error probe", effect: "read",
      run() { throw new Error("Job correlation probe"); }
    },
    "probe.meta": {
      http: "POST /meta", effect: "project", undo: "snapshot",
      run(ctx, {tag}) {
        ctx.progress(0.25, "metadata");
        ctx.project.setData({probe_tag: tag});
        return {tag, cancelled: ctx.cancelled()};
      }
    }
  }
});
"""


@pytest.fixture
def app_with_probe(host):
    def prepare(server):
        root = server.data_dir / "plugins-dev" / "probe"
        root.mkdir(parents=True)
        (root / "plugin.toml").write_text(
            'name = "probe"\nversion = "1.0.0"\napi = "1"\nmain = "plugin.js"\npermissions = ["projects"]\n',
            encoding="utf-8",
        )
        (root / "plugin.js").write_text(PLUGIN, encoding="utf-8")

    app = Client(host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"}))
    status, info, _ = app.post("/api/lite/plugins/enable", {"name": "probe"})
    assert status == 200 and info["state"] == "on", info
    assert app.post("/api/lite/projects/create", {"kind": "character"})[0] == 200
    return app


def submit(app, tool, args=None, *, query=None):
    return app.post(JOBS, {"tool": tool, "args": args or {}}, query=query, headers=AGENT)


def wait(app, jid):
    status, job, _ = app.get(f"{JOBS}/{jid}", query="wait=20")  # returns as soon as the job ends; a busy machine needs the room
    assert status == 200, job
    return job


def test_jobs_survive_a_reload(app_with_probe):
    status, first, _ = submit(app_with_probe, "get_state", query="wait=5")
    assert status == 200 and first["status"] == "succeeded"
    assert app_with_probe.post("/api/lite/plugins/reload", {})[0] == 200
    after = wait(app_with_probe, first["job_id"])
    assert after == first


def test_call_action_names_the_expected_arguments(app_with_probe):
    status, error, _ = submit(app_with_probe, "call_action", {"action_name": "probe_echo"})
    assert status == 400 and error["unknown"] == ["action_name"]
    assert "name: string" in error["detail"] and "args?: object" in error["detail"]


def test_nested_actions_keep_actor_client_and_progress(app_with_probe):
    from test_agent_confirm import event

    app = app_with_probe
    with app.events() as stream:
        status, body, _ = app.post("/api/plugins/probe/meta", {"tag": "ui"},
                                   headers={"X-Polysprite-Actor": "ui", "X-Polysprite-Client": "w-abc"})
        assert status == 200 and body == {"tag": "ui", "cancelled": False}, body
        ui = event(stream, "state")
        assert ui["actor"] == "ui" and ui["client"] == "w-abc", ui

        envelope = {"tool": "call_action", "args": {"name": "probe_meta", "args": {"tag": "agent"}}}
        status, started, _ = app.post(JOBS, envelope, query="wait=0", headers={**AGENT, "X-Polysprite-Client": "win-1"})
        assert status == 200, started
        for _ in range(15):
            progress = event(stream, "job")
            if progress["id"] == started["job_id"] and progress["progress"]["fraction"] == 0.25:
                break
        else:
            pytest.fail("The nested action's 25% progress did not reach the outer job")
        assert progress["progress"]["stage"] == "metadata"
        changed = event(stream, "state")
        assert changed["actor"] == "agent" and changed["client"] == "win-1", changed
        assert changed["version"] > ui["version"]
        done = wait(app, started["job_id"])
        assert done["status"] == "succeeded" and done["result"] == {"tag": "agent", "cancelled": False}, done
        assert app.get("/api/lite/state")[1]["project"]["data"]["probe_tag"] == "agent"
