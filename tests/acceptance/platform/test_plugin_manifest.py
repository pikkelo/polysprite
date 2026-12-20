"""Manifest metadata and activation over the live plugin registry."""

import pytest

from regressions import ExpectedRegression
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request

PLUGINS = "/api/lite/plugins"
MANIFEST = """title = "PNG tool"
description = "Makes small PNGs."
author = "Someone"
kinds = ["character"]
[settings.level]
label = "Level"
default = 3
min = 1
max = 6
[llm.name]
label = "Naming"
"""
SCRIPT = """
import {value} from "./lib/a.js";
definePlugin({actions: {
  "png_tool.show": {
    title: "Show value", effect: "read", http: "GET /show",
    run() { return {value}; },
  },
  "png_tool.library": {
    title: "List projects", effect: "read", http: "GET /library",
    async run(ctx) { return await ctx.library.projects(); },
  },
}});
"""
SHOW = "/api/plugins/png-tool/show"


def package():
    return ("png-tool", SCRIPT, {
        "permissions": ["exports", "gpu"], "manifest": MANIFEST,
        "files": {"lib/a.js": "export const value = 1;", "ui/panel.js": "// UI"},
    })


def test_updates_and_new_permissions_just_load(plugin_host):
    studio = plugin_host(package())
    library = "/api/plugins/png-tool/library"
    assert request(studio, "GET", library, status=403)["code"] == "forbidden"
    manifest = studio.data_dir / "plugins-dev/png-tool/plugin.toml"
    before = manifest.read_text(encoding="utf-8")
    assert '["exports", "gpu"]' in before
    manifest.write_text(before.replace('["exports", "gpu"]', '["exports", "gpu", "library"]'), encoding="utf-8")
    request(studio, "POST", f"{PLUGINS}/reload")
    entry = Client(studio).info("png-tool")
    assert (entry["state"], entry["problem"]) == ("on", "")
    assert set(entry["permissions"]) == {
        "Reads your other projects", "Uses the graphics card", "Saves files to your exports folder",
    }
    assert isinstance(request(studio, "GET", library), list)


def test_a_js_plugin_made_for_a_newer_app_needs_an_update(plugin_host):
    fixture = package()
    fixture[2]["files"]["plugin.toml"] = 'name = "png-tool"\nversion = "1.0.0"\napi = "2.9"\nmain = "plugin.js"\n' + MANIFEST
    studio = plugin_host(fixture, enabled=False)
    entry = Client(studio).info("png-tool")
    assert studio.json("GET", SHOW)[0] == 404
    code, _, error = studio.json("POST", f"{PLUGINS}/enable", {"name": "png-tool"})
    assert code == 400 and error["code"] == "bad_request"
    reason = "its api '2.9' is for plugin API 2, and this Polysprite runs plugin API 1"
    if entry["state"] == "broken" and reason in entry["problem"] and reason in error["detail"]:
        raise ExpectedRegression("Incompatible API is refused, but categorized as broken instead of needs_update.")
    assert (entry["state"], entry["problem"]) == ("needs_update", "it requires a different plugin API")
    assert error["detail"] == "PNG tool needs an update: it requires a different plugin API."


def test_reload_applies_engine_source_changes(plugin_host):
    studio = plugin_host(package())
    assert request(studio, "GET", SHOW) == {"value": 1}
    plugin = studio.data_dir / "plugins-dev/png-tool"
    (plugin / "ui/panel.js").write_text("// UI only edit", encoding="utf-8")
    request(studio, "POST", f"{PLUGINS}/reload")
    assert request(studio, "GET", SHOW) == {"value": 1}
    (plugin / "lib/a.js").write_text("export const value = 2;", encoding="utf-8")
    request(studio, "POST", f"{PLUGINS}/reload")
    assert request(studio, "GET", SHOW) == {"value": 2}
