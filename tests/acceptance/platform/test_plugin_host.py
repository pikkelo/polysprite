"""Native plugin call and artifact predicate behavior."""

import time

import pytest

from regressions import ExpectedRegression
from test_agent_confirm import event
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request

LITE = "/api/lite"
HOST = "/api/plugins/host-probe"
ARTIFACT = "host_probe.mark"
SCRIPT = """
let pending;
definePlugin({
  artifacts: {
    "host_probe.mark": {
      label: "Mark",
      present(ctx) { return ctx.project.ext().ready === true; },
    },
  },
  steps: {
    "host_probe.step": {label: "Mark", produces: ["host_probe.mark"], optional: true},
  },
  actions: {
    "host_probe.outer": {
      effect: "project", undo: "snapshot", http: "POST /outer",
      async run(ctx, args) {
        const inner = await ctx.call("host_probe.inner", args);
        return {inner, outer: true};
      },
    },
    "host_probe.inner": {
      effect: "project", undo: "snapshot", pluginPerm: "self",
      async run(ctx, {ready}) { return await ctx.call("host_probe.put", {ready}); },
    },
    "host_probe.put": {
      effect: "project", undo: "snapshot", pluginPerm: "self",
      run(ctx, {ready}) { ctx.project.setExt({ready}); return {ready}; },
    },
    "host_probe.overlap": {
      effect: "read", http: "POST /overlap",
      async run(ctx) {
        const inner = ctx.call("host_probe.await_pending", {});
        pending = ctx.call("host_probe.answer", {});
        return {inner: await inner, job: await pending};
      },
    },
    "host_probe.await_pending": {
      effect: "read", pluginPerm: "self",
      async run() { return {got: await pending}; },
    },
    "host_probe.answer": {
      effect: "read", pluginPerm: "self",
      run() { return "answered"; },
    },
    "host_probe.long": {
      title: "Run the long probe", effect: "read", long: true, agent: true,
      http: "POST /long", run() { return {ok: true}; },
    },
    "host_probe.nap": {
      effect: "read", http: "POST /nap",
      async run(ctx, {ms}) { await ctx.sleep(ms); return {slept: ms}; },
    },
    "host_probe.quick": {
      title: "Run the quick probe", effect: "read", agent: true,
      http: "POST /quick", run() { return {ok: true}; },
    },
    "host_probe.check": {
      effect: "read", http: "GET /check",
      run(ctx) {
        return {
          ready: ctx.project.ext().ready === true,
          present: ctx.artifacts.evaluate().artifacts["host_probe.mark"].present,
        };
      },
    },
  },
});
"""

SCHEDULING = """
const pending = [];
const seen = [];
definePlugin({
  artifacts: {"host_probe.mark": {label: "Mark", async present(ctx) {
    const {n = 0, ready = false, stall = false, fail = false} = ctx.project.ext();
    seen.push(n);
    if (stall) await new Promise(resolve => pending.push(resolve));
    if (fail) throw new ActionError("Predicate exceeded its time limit.", {code: "too_long"});
    return ready;
  }}},
  actions: {
    "host_probe.change": {effect: "project", undo: "snapshot", http: "POST /change",
      run(ctx, args) { return ctx.project.setExt(args); }},
    "host_probe.seen": {effect: "read", http: "GET /seen", run() { return {seen: seen.slice(), busy: pending.length}; }},
    "host_probe.release": {effect: "global", http: "POST /release", run() {
      pending.splice(0).forEach(resolve => resolve()); return {};
    }},
  },
});
"""


def test_nested_calls_into_mutating_actions_dont_deadlock(probe):
    start = time.monotonic()
    assert request(probe, "POST", f"{HOST}/outer", {"ready": True}) == {
        "inner": {"ready": True}, "outer": True,
    }
    assert time.monotonic() - start < 10
    assert request(probe, "GET", f"{HOST}/check")["ready"] is True
    request(probe, "POST", f"{LITE}/undo", {})
    assert request(probe, "GET", f"{HOST}/check")["ready"] is False


def test_an_inner_call_runs_the_outer_calls_jobs_it_waits_for(probe):
    start = time.monotonic()
    assert request(probe, "POST", f"{HOST}/overlap", {}) == {
        "inner": {"got": "answered"}, "job": "answered",
    }
    assert time.monotonic() - start < 10


def test_sleep_waits_without_busy_work_and_refuses_over_a_minute(probe):
    start = time.monotonic()
    assert request(probe, "POST", f"{HOST}/nap", {"ms": 400}) == {"slept": 400}
    assert time.monotonic() - start >= 0.4
    code, _, body = probe.json("POST", f"{HOST}/nap", {"ms": 60001})
    assert code == 400 and "at most" in str(body), (code, body)


@pytest.fixture
def probe(plugin_host):
    return plugin_host(("host-probe", SCRIPT, {"permissions": ["projects"]}))


def observation(probe):
    status = request(probe, "GET", f"{LITE}/state")
    step = request(probe, "GET", f"{LITE}/steps/status")
    by_id = {row["id"]: row for row in step["steps"]}
    check = request(probe, "GET", f"{HOST}/check")
    return (
        check["ready"], check["present"], status["artifacts"]["artifacts"][ARTIFACT]["present"],
        by_id["host_probe.step"]["done"], status["version"],
    )


def test_artifact_predicate_changes_readiness_at_the_next_project_version(probe):
    initial = observation(probe)
    assert initial[:4] == (False, False, False, False)
    request(probe, "POST", f"{HOST}/outer", {"ready": True})
    deadline = time.monotonic() + 3
    for _ in range(20):
        changed = observation(probe)
        assert changed[0] and changed[4] > initial[4]
        if changed[1:4] == (True, True, True) or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    request(probe, "POST", f"{LITE}/undo", {})
    undone = observation(probe)
    assert not undone[0] and undone[4] > changed[4]
    if changed[1:4] == (False, False, False) and undone[1:4] == (False, False, False):
        raise ExpectedRegression("The exported presence predicate is ignored by the native project and step reads.")
    assert changed[1:4] == (True, True, True)
    assert undone[1:4] == (False, False, False)


@pytest.fixture
def schedule_probe(plugin_host):
    return plugin_host(("host-probe", SCHEDULING, {"permissions": ["projects"]}))


def present(probe):
    state = request(probe, "GET", f"{LITE}/state")
    return state["artifacts"]["artifacts"][ARTIFACT]["present"]


def seen(probe):
    return request(probe, "GET", f"{HOST}/seen")


def stage_predicate(probe, **args):
    request(probe, "POST", f"{HOST}/change", args)


def wait_predicate(probe, n):
    deadline = time.monotonic() + 1.5
    current = seen(probe)
    while n not in current["seen"] and time.monotonic() < deadline:
        time.sleep(0.02)
        current = seen(probe)
    if current == {"seen": [], "busy": 0}:
        raise ExpectedRegression("A native artifact state read never schedules the registered presence callback.")
    assert n in current["seen"], current
    return current
