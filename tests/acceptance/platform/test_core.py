"""Pinned registry, dispatch and error contracts on the native HTTP host."""

import re
import time

import pytest

from regressions import ExpectedRegression
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request

LITE = "/api/lite"
HEURISTICS = f"{LITE}/settings/heuristics"
STEPS = f"{LITE}/steps"


def test_errors_have_the_one_shape(studio):
    status, _, body = studio.json("POST", HEURISTICS, {"id": "nope", "value": 1})
    assert status == 400, body
    assert set(body) >= {"detail", "code", "retryable", "state_changed", "fix"}, body
    assert body["fix"]["tool"] == "settings_heuristics_list", body


def test_tool_names_are_valid_for_agent_clients(studio):
    status, _, result = studio.json("POST", f"{LITE}/tools/find_tools?wait=10", {"task": "generate mesh"})
    assert status == 200 and result["status"] == "succeeded", result
    names = [tool["name"] for tool in result["result"]["tools"]]
    assert "generate_mesh" in names, names
    status, _, catalogue = studio.json("GET", f"{LITE}/tools")
    assert status == 200, catalogue
    for name in [*names, *(tool["name"] for tool in catalogue["tools"])]:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name), name


def test_hooks_run_in_order_and_a_failing_one_leaves_the_plugin_on(plugin_host):
    caller = '''
definePlugin({
  stages: {"test.hook": {doc: "Order probe"}},
  actions: {"orchestrate.hooks": {
    effect: "read", http: "POST /run",
    run(ctx, args) { return ctx.runHooks("test.hook", {order: [], fail: args.fail}); },
  }},
});
'''
    beta = '''
definePlugin({hooks: [{stage: "test.hook", after: ["plugin:hook-alpha"],
  run(ctx, value) { return {...value, order: [...value.order, "b"]}; },
}]});
'''
    alpha = '''
definePlugin({hooks: [{stage: "test.hook",
  run(ctx, value) { return {...value, order: [...value.order, "a"]}; },
}]});
'''
    broken = '''
definePlugin({hooks: [{stage: "test.hook", after: ["plugin:hook-alpha", "plugin:hook-beta"],
  run(ctx, value) {
    if (value.fail) throw new Error("Broken hook probe");
    return value;
  },
}]});
'''
    studio = plugin_host(*[(name, script, {}) for name, script in [
        ("orchestrate", caller), ("hook-beta", beta), ("hook-alpha", alpha), ("hook-broken", broken),
    ]])
    route = "/api/plugins/orchestrate/run"
    assert request(studio, "POST", route, {"fail": False}) == {"order": ["a", "b"], "fail": False}
    error = request(studio, "POST", route, {"fail": True}, status=500)
    assert error["code"] == "internal" and "Broken hook probe" in error["detail"], error
    info = Client(studio).info("hook-broken")
    assert info["state"] == "on" and info["enabled"] and info["loaded"]
    assert request(studio, "POST", route, {"fail": False})["order"] == ["a", "b"]


def test_a_step_runs_its_chosen_method(plugin_host):
    script = '''
definePlugin({
  steps: {practice: {card: "Practice", mainAction: "practice.run"}},
  actions: {"practice.run": {
    effect: "read", run() { return {rigged_by: "builtin"}; },
  }},
});
'''
    extender = '''
definePlugin({methods: [{step: "practice", id: "other", label: "Other",
  run() { return {rigged_by: "other"}; },
}]});
'''
    studio = plugin_host(("practice", script, {}), ("other-method", extender, {}), enabled=False)
    request(studio, "POST", f"{LITE}/plugins/enable", {"name": "practice"})
    def entry():
        return next(row for row in request(studio, "GET", f"{STEPS}/methods")["steps"] if row["id"] == "practice")
    original = entry()
    assert original["method"] == "builtin" and [row["id"] for row in original["methods"]] == ["builtin"]
    assert request(studio, "POST", f"{STEPS}/run", {"step": "practice"}) == {"rigged_by": "builtin"}
    request(studio, "POST", f"{LITE}/plugins/enable", {"name": "other-method"})
    options = entry()
    assert [row["id"] for row in options["methods"]] == ["builtin", "other"]
    request(studio, "POST", f"{STEPS}/methods", {"step": "practice", "method": "other"})
    assert entry()["method"] == "other"
    status, _, body = studio.json("POST", f"{STEPS}/run", {"step": "practice"})
    if status == 409 and body.get("code") == "stale" and body.get("detail") == "The plugin action changed. Run it again.":
        assert entry()["method"] == "other"
        retry, _, repeated = studio.json("POST", f"{STEPS}/run", {"step": "practice"})
        assert retry == status and repeated == body
        raise ExpectedRegression("The selected third-party method cannot dispatch on repeat.")
    assert status == 200 and body == {"rigged_by": "other"}, body


def test_mutation_declarations_drive_catalogue_and_cannot_contradict_writes(plugin_host):
    source = """
definePlugin({actions: {"effect_probe.invalid": {
  effect: "read", writes: ["base_mesh"], run() { return {}; },
}}});
"""
    studio = plugin_host(("effect-probe", source, {}), enabled=False)
    for name in ("outfits_create", "character_meta"):
        entry = request(studio, "GET", f"{LITE}/tools/{name}")
        assert entry["mutates"] and entry["effect"] == "project" and entry["kind"] == "action", entry
        assert entry["annotations"]["readOnlyHint"] is False
    opened = request(studio, "GET", f"{LITE}/tools/open_project")
    assert opened["effect"] == "global" and opened["annotations"]["readOnlyHint"] is False
    free = request(studio, "GET", f"{LITE}/tools/free_gpu_memory")
    assert free["effect"] == "global" and not free["mutates"] and free["annotations"]["readOnlyHint"] is False
    state_tool = request(studio, "GET", f"{LITE}/tools/get_state")
    assert not state_tool["mutates"] and state_tool["effect"] == "read" and state_tool["kind"] == "read"
    # Let the plugins-dev watcher finish any async reload bump from staging effect-probe.
    time.sleep(0.6)
    current = request(studio, "GET", f"{LITE}/state")
    target = current["project"]["path"]
    request(studio, "POST", f"{LITE}/projects/pending", {"path": target, "count": 1})
    request(studio, "POST", f"{LITE}/projects/pending", {"path": target, "count": 0})
    assert request(studio, "POST", f"{LITE}/jobs/stop", {}) == {"stopping": True}
    assert request(studio, "GET", f"{LITE}/state")["version"] == current["version"]
    error = request(studio, "POST", f"{LITE}/plugins/enable", {"name": "effect-probe"}, status=400)
    assert "artifact writes" in error["detail"] and not Client(studio).info("effect-probe")["loaded"]
