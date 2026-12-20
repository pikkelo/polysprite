"""The public tool catalogue and discovery queries from the pinned app."""

from test_plugin_authoring import Client

TOOLS = "/api/lite/tools"


def call(app, tool, args):
    status, job, _ = app.post(f"{TOOLS}/{tool}", args, query="wait=10")
    assert status == 200 and job["status"] == "succeeded", job
    return job["result"]


def test_find_tools_matches_argument_names(plugin_host):
    code = '''
definePlugin({actions: {"probe.rename": {
  title: "Rename it", doc: "Change it", effect: "read",
  args: {type: "object", properties: {zorbnotes: {type: "string"}}},
  run() { return {}; },
}}});
'''
    app = Client(plugin_host(("probe", code, {})))
    matches = call(app, "find_tools", {"task": "zorbnotes"})["tools"]
    assert matches[0]["name"] == "probe_rename"
    assert matches[0]["arguments"] == "zorbnotes?: string"
    assert "input_schema" not in matches[0]
    for tool in ("call_action", "describe_action"):
        status, body, _ = app.post(f"{TOOLS}/{tool}", {"name": "zorbnotes"}, query="wait=10")
        error = body["error"] if status == 200 else body
        assert error["code"] == "not_found" and error["matches"] == matches


def test_find_tools_kind_filter(plugin_host):
    code = '''
definePlugin({actions: {"probe.wheel_spin": {
  title: "Spin the wheels", doc: "Spin wheels", effect: "read", kinds: ["prop"],
  run() { return {}; },
}}});
'''
    studio = plugin_host(("probe", code, {}))
    app = Client(studio)
    unrestricted = call(app, "find_tools", {"task": "spin wheels"})["tools"]
    filtered = call(app, "find_tools", {"task": "spin wheels", "kind": "character"})["tools"]
    assert "probe_wheel_spin" in {row["name"] for row in unrestricted}
    assert "probe_wheel_spin" not in {row["name"] for row in filtered}
