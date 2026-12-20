"""Developer authoring cases exercised through a sandboxed Studio Kernel host."""

from __future__ import annotations

import re
import base64
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer
from test_agent_tools import McpClient

E = "/api/lite/plugins"
DEV = f"{E}/dev"


def _next_event(response):
    while line := response.readline():
        if line.startswith(b"event:"):
            return line.partition(b":")[2].strip().decode("ascii")
    raise AssertionError("the event stream ended")


class Client:
    def __init__(self, server):
        self.server = server

    def request(self, method, path, payload=None, *, query=None, headers=None):
        url = f"{path}?{query}" if query else path
        status, response_headers, body = self.server.json(method, url, payload, headers=headers)
        return status, body, response_headers

    def get(self, path, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path, payload, **kwargs):
        return self.request("POST", path, payload, **kwargs)

    def info(self, name):
        return next(p for p in self.get(E)[1]["plugins"] if p["name"] == name)

    def state(self):
        path = self.server.data_dir / "plugins_state.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    @contextmanager
    def events(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        try:
            connection.request("GET", "/api/lite/events")
            response = connection.getresponse()
            assert response.status == 200 and _next_event(response) == "hello"
            yield response
        finally:
            connection.close()


@contextmanager
def app(tmp_path, *, dev):
    server = StudioServer(sandbox=tmp_path, build_fixtures=False, extra_env={"POLYSPRITE_DEV": str(int(dev))})
    try:
        yield Client(server)
    finally:
        server.close()


def _set_ai_editing(a, on):
    return a.post(f"{E}/ai-editing", {"on": on})


def _run_job(a, tool, args):
    return a.post("/api/lite/jobs?wait=10", {"tool": tool, "args": args})[:2]


# ---------------------------------------------------------------------------------------------
# double-lock gate & UI-only toggle


def test_ai_editing_switch_gates_authoring_with_or_without_dev_mode(tmp_path):
    # 1) Without developer mode the switch is the only gate: off refuses, and it can be turned on.
    with app(tmp_path, dev=False) as a:
        s, body, _ = a.get(E)
        assert s == 200 and body["dev_mode"] is False and body["ai_editing"] is False

        for method, path, payload in (
            ("POST", f"{DEV}/create", {"name": "demo"}),
            ("GET", f"{DEV}/file", None),
            ("POST", f"{DEV}/file", {"name": "demo", "path": "plugin.toml", "content": "x"}),
            ("POST", f"{DEV}/check", {"name": "demo"}),
        ):
            kw = {"query": "name=demo"} if method == "GET" else {}
            st, err, _ = a.request(method, path, payload, **kw)
            assert st == 403 and err["code"] == "forbidden", (method, path, st, err)
        assert _set_ai_editing(a, True)[1]["ai_editing"] is True
        assert _set_ai_editing(a, False)[1]["ai_editing"] is False

    # 2) dev_mode=True, ai_plugin_editing=False (default): authoring refused, UI toggle & UI revert allowed.
    with app(tmp_path, dev=True) as a:
        s, body, _ = a.get(E)
        assert s == 200 and body["dev_mode"] is True and body["ai_editing"] is False
        assert a.state().get("ai_editing", False) is False

        assert a.post(f"{DEV}/create", {"name": "demo"})[0] == 403
        assert a.get(f"{DEV}/file", query="name=demo")[0] == 403
        assert a.post(f"{DEV}/file", {"name": "demo", "path": "plugin.toml", "content": "x"})[0] == 403
        assert a.post(f"{DEV}/check", {"name": "demo"})[0] == 403

        # Agent calling plugin.revert via /jobs is refused while ai_plugin_editing is False.
        s_job, err_job = _run_job(a, "plugin_revert", {"name": "demo"})
        assert s_job == 200 and err_job["status"] == "failed"
        assert err_job["error"]["status_code"] == 403 and err_job["error"]["code"] == "forbidden"

        # Agent calling plugins.ai_editing.set via POST /jobs or agent header is refused (403).
        s_toggle, err_toggle = _run_job(a, "plugins_ai_editing_set", {"on": True})
        assert s_toggle == 403 and err_toggle["code"] == "forbidden", err_toggle
        s_hdr, err_hdr, _ = a.post(
            f"{E}/ai-editing", {"on": True}, headers={"x-polysprite-actor": "agent"}
        )
        assert s_hdr == 403 and err_hdr["code"] == "forbidden"

        # UI toggle turns it on and returns PluginList-shaped dict.
        s_on, list_body, _ = _set_ai_editing(a, True)
        assert s_on == 200
        assert list_body["dev_mode"] is True and list_body["ai_editing"] is True
        assert a.state().get("ai_editing", False) is True


# ---------------------------------------------------------------------------------------------
# strict sandbox fence (paths, symlinks, extensions, limits)


def test_sandbox_fence_rejects_bad_paths_and_extensions(tmp_path):
    bad_paths = [
        "",
        "   ",
        "../escape.js",
        "pkg/../../escape.js",
        "..\\escape.js",
        "/abs/escape.js",
        "C:/Windows/escape.js",
        "D:\\evil.js",
        "my_tool/x.js:ads",
        "my_tool/con.js",
        ".snapshots/x.js",
        ".git/config",
        ".env.txt",
        "my_tool/mod.py",
        "my_tool/run.exe",
        "my_tool/native.pyd",
        "my_tool/lib.dll",
        "my_tool/pic.png",
        "my_tool/README",
    ]
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "fenced-one", "template": "hook", "enable": False})[0] == 200

        for bad_path in bad_paths:
            s, err, _ = a.post(f"{DEV}/file", {"name": "fenced-one", "path": bad_path, "content": "x"})
            assert s == 400 and err["code"] == "bad_request", (bad_path, s, err)
            assert not (tmp_path / "escape.js").exists()
            assert not (tmp_path / "data" / "escape.js").exists()
            assert not (tmp_path / "data" / "plugins-dev" / "fenced-one" / bad_path).exists() if "/" in bad_path and ":" not in bad_path and ".." not in bad_path else True


def test_sandbox_fence_rejects_bad_plugin_names(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        for bad_name in ("", ".snapshots", "_private", "BadName", "a", "../oops", "a/b"):
            s, err, _ = a.post(f"{DEV}/create", {"name": bad_name})
            assert s == 400 and err["code"] == "bad_request", (bad_name, s, err)


def test_sandbox_fence_rejects_symlinks(tmp_path):
    outside = tmp_path / "outside.js"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "sym-test", "template": "hook", "enable": False})[0] == 200
        pdir = tmp_path / "data" / "plugins-dev" / "sym-test"
        link = pdir / "lib"
        # A junction exercises the same checked path component on Windows without an elevated shell.
        if os.name == "nt":
            subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(tmp_path)], check=True,
                           capture_output=True)
        else:
            link.symlink_to(tmp_path, target_is_directory=True)
        outside.rename(tmp_path / "leak.js")
        outside = tmp_path / "leak.js"

        s, err, _ = a.get(f"{DEV}/file", query="name=sym-test&path=lib/leak.js")
        assert s == 400 and err["code"] == "bad_request", err
        s2, err2, _ = a.post(f"{DEV}/file", {"name": "sym-test", "path": "lib/leak.js", "content": "x"})
        assert s2 == 400 and err2["code"] == "bad_request", err2
        assert outside.read_text(encoding="utf-8") == "SECRET = 1\n"
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_sandbox_fence_enforces_size_and_file_count_limits(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "lim-test", "template": "hook", "enable": False})[0] == 200

        # Oversized single file (> 512 KB)
        too_big = "x" * (512 * 1024 + 1)
        s, err, _ = a.post(f"{DEV}/file", {"name": "lim-test", "path": "lim_test/big.txt", "content": too_big})
        assert s == 400 and err["code"] == "bad_request", err

        # Fill to 199 files on disk, then exercise the configured 200-file cap.
        folder = tmp_path / "data/plugins-dev/lim-test"
        for i in range(197):
            (folder / f"fixture-{i}.txt").write_text("filler", encoding="utf-8")
        assert a.post(f"{DEV}/file", {"name": "lim-test", "path": "lim_test/extra1.txt", "content": "1"})[0] == 200
        s_cnt, err_cnt, _ = a.post(f"{DEV}/file", {"name": "lim-test", "path": "lim_test/extra2.txt", "content": "2"})
        assert s_cnt == 400 and err_cnt["code"] == "bad_request", err_cnt

        # A separate plugin hits the tree size limit before the file count limit.
        assert a.post(f"{DEV}/create", {"name": "size-test", "template": "hook", "enable": False})[0] == 200
        folder = tmp_path / "data/plugins-dev/size-test"
        for i in range(20):
            (folder / f"blob-{i}.txt").write_bytes(b"x" * (512 * 1024 - 64))
        s_total, err_total, _ = a.post(f"{DEV}/file", {
            "name": "size-test", "path": "overflow.txt", "content": "x" * 2048, "reload": False,
        })
        assert s_total == 400 and err_total["code"] == "bad_request" and "10 MB" in err_total["detail"]


# ---------------------------------------------------------------------------------------------
# starter templates, hot-reload lifecycle, and revert


def test_templates_gallery_and_hook_create_and_enable(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200

        s1, b1, _ = a.post(f"{DEV}/create", {"name": "gal-demo", "template": "gallery", "enable": True})
        assert s1 == 200 and b1["ok"] is True and b1["enabled"] is True and b1["check"]["ok"] is True
        assert "gal_demo.run" in b1["check"]["actions"]
        assert "gal_demo" in b1["check"]["screens"]

        s2, b2, _ = a.post(f"{DEV}/create", {"name": "hk-demo", "template": "hook", "enable": True})
        assert s2 == 200 and b2["ok"] is True and b2["enabled"] is True and b2["check"]["ok"] is True
        assert "export.files" in b2["check"]["hooks"]


def test_create_read_valid_write_broken_write_keeps_old_serving_and_revert(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200

        # 1) Create workbench plugin (auto-enabled in dev mode)
        s, created, _ = a.post(f"{DEV}/create", {"name": "my-tool", "template": "workbench", "enable": True})
        assert s == 200 and created["ok"] is True and created["enabled"] is True and created["check"]["ok"] is True
        assert set(created["files"]) == {"plugin.toml", "plugin.js", "ui/workbench.js", "ui/workbench.css"}
        assert set(created["check"]["actions"]) == {"my_tool.ping", "my_tool.bump"} and created["check"]["screens"] == ["my_tool"]
        assert a.get("/api/plugins/my-tool/ping")[:2] == (200, {"ok": True, "plugin": "my-tool", "bumps": 0})
        _, mf1, _ = a.get("/api/lite/ui/manifest")
        assert any(sc["id"] == "my_tool" and sc["layout"] == "workbench" for sc in mf1["screens"])

        # 2) Read directory listing & single file
        s, listing, _ = a.get(f"{DEV}/file", query="name=my-tool")
        assert s == 200 and len(listing["files"]) == 4 and listing["snapshots"] == []
        s, file_res, _ = a.get(f"{DEV}/file", query="name=my-tool&path=plugin.js")
        assert s == 200 and 'layout: "workbench"' in file_res["content"]
        v1 = (tmp_path / "data" / "plugins-dev" / "my-tool" / "plugin.js").read_text(encoding="utf-8")

        # 3) Valid plugin.js write -> checked in the engine, hot-reloads + pre-write snapshot
        v2 = re.sub(r"run: \(ctx\) => \(\{\n        ok: true,.*?\n      \}\),", "run: () => ({ ok: true, v: 2 }),", v1, count=1, flags=re.S)
        assert v2 != v1
        s, w1, _ = a.post(f"{DEV}/file", {"name": "my-tool", "path": "plugin.js", "content": v2})
        assert s == 200 and w1["ok"] is True and w1["files"][0]["written"] is True and w1["reloaded"] is True
        assert w1["rolled_back"] is False and w1["snapshot_id"]
        assert a.get("/api/plugins/my-tool/ping")[:2] == (200, {"ok": True, "v": 2})

        # Valid page script write -> emits registry-reloaded
        with a.events() as events:
            s, wjs, _ = a.post(f"{DEV}/file", {"name": "my-tool", "path": "ui/workbench.js", "content": "ps.mount(\"screen.workbench\", null, { screen: \"my_tool\", mount() { window.__myToolV = 2; } });\n"})
            assert s == 200 and wjs["ok"] is True and wjs["reloaded"] is True
            assert _next_event(events) == "plugins"

        # CSS @import write -> rejected on reload check, rolled_back=True
        s, wcss, _ = a.post(f"{DEV}/file", {"name": "my-tool", "path": "ui/workbench.css", "content": '@import url("evil.css");\n'})
        assert s == 200 and wcss["ok"] is False and wcss["files"] == []
        assert wcss["reloaded"] is False and wcss["rolled_back"] is True and "@import" in wcss["error"]

        # 4) Broken plugin.js -> rolled back with the engine's file and line; v2 keeps serving
        broken = v2.replace("effect: \"read\",", "effect: \"read\",\n      run2: (,")
        s, w2, _ = a.post(f"{DEV}/file", {"name": "my-tool", "path": "plugin.js", "content": broken})
        assert s == 200 and w2["ok"] is False and w2["files"] == []
        assert w2["reloaded"] is False and w2["rolled_back"] is True and w2["snapshot_id"]
        err = w2["check"]["errors"][0]
        assert err["file"] == "plugin.js" and err["line"] == broken.splitlines().index("      run2: (,") + 1
        assert err["message"].startswith("SyntaxError") and "\n" not in err["message"]
        assert (tmp_path / "data" / "plugins-dev" / "my-tool" / "plugin.js").read_text(encoding="utf-8") == v2
        assert a.get("/api/plugins/my-tool/ping")[:2] == (200, {"ok": True, "v": 2})
        info = next(p for p in a.get(E)[1]["plugins"] if p["name"] == "my-tool")
        assert info["state"] == "on" and info["snapshot_count"] == 4

        # 5) Turn AI editing OFF, then UI 1-click revert restores the pre-broken v2 state
        assert _set_ai_editing(a, False)[0] == 200
        s, rev, _ = a.post(f"{DEV}/revert", {"name": "my-tool"})
        assert s == 200 and rev["ok"] is True and rev["reloaded"] is True
        assert rev["reverted_to"] == w2["snapshot_id"] and rev["snapshots_remaining"] == 3
        assert a.get("/api/plugins/my-tool/ping")[:2] == (200, {"ok": True, "v": 2})


def test_check_plugin_never_mutates_live_registry_settings_or_engines(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        status, created, _ = a.post(f"{DEV}/create", {"name": "probe-one", "template": "workbench", "enable": True})
        assert status == 200, created

        live_reg_before = a.get("/api/lite/ui/manifest")[1]
        assert a.info("probe-one")["source"] == "dev"

        # Page warnings, CSS @import and an action without the plugin's prefix, none of them reloaded
        for path, content in (
            ("ui/workbench.js", "const x = eval('1+1');\nconst y = new Function('return 1');\nconst z = '<script>';\n"),
            ("ui/workbench.css", "@import 'a.css';\n"),
            ("plugin.js", 'export default definePlugin({ actions: { "wrong_prefix.ping": { run: () => ({}) } } });\n'),
        ):
            assert a.post(f"{DEV}/file", {"name": "probe-one", "path": path, "content": content, "reload": False})[0] == 200

        settings_mid = a.server.settings_path.read_bytes()
        s, chk, _ = a.post(f"{DEV}/check", {"name": "probe-one"})
        assert s == 200 and chk["ok"] is False
        assert any("@import" in e["message"] for e in chk["errors"])
        assert any("wrong_prefix.ping" in e["message"] and e["file"] == "plugin.js" for e in chk["errors"])
        assert len(chk["warnings"]) == 3

        # The companion Rust test also asserts registry isolation and actual Engine identity.
        assert live_reg_before["screens"] == a.get("/api/lite/ui/manifest")[1]["screens"]
        assert a.server.settings_path.read_bytes() == settings_mid
        assert a.get("/api/plugins/probe-one/ping")[0] == 200


def test_check_plugin_maps_engine_errors_to_files_and_lines(tmp_path):
    cases = [
        ('import { y } from "./lib/util.js";\nexport default definePlugin({});\n', "plugin.js", None, "no file"),
        ('import { boom } from "./lib/boom.js";\nboom();\nexport default definePlugin({});\n', "lib/boom.js", 2,
         "TypeError"),
        ('export default definePlugin({ actions: { "js_err.go": { run: 3 } } });\n', "plugin.js", None, "run"),
        ('export default definePlugin({ screens: { s: { label: "S" } }, pages: [{ id: "js-err.view", slot: "screen.view", screen: "s", '
         'scripts: ["none.js"] }] });\n', "plugin.js", None, "none.js"),
    ]
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "js-err", "template": "hook", "enable": False})[0] == 200
        pdir = tmp_path / "data" / "plugins-dev" / "js-err"
        (pdir / "lib").mkdir()
        (pdir / "lib" / "boom.js").write_text("// boom\nexport function boom() { return null.x; }\n", encoding="utf-8")
        for code, file, line, words in cases:
            (pdir / "plugin.js").write_text(code, encoding="utf-8")
            s, chk, _ = a.post(f"{DEV}/check", {"name": "js-err"})
            assert s == 200
            assert chk["ok"] is False and len(chk["errors"]) == 1, (code, chk)
            err = chk["errors"][0]
            assert (err["file"], err["line"]) == (file, line) and words in err["message"], err
            assert "__ps/" not in err["message"] and str(pdir) not in err["message"]


def test_a_write_outside_the_plugins_prefix_is_rolled_back_and_the_old_code_keeps_serving(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "js-one", "template": "workbench", "enable": True})[0] == 200
        main = tmp_path / "data" / "plugins-dev" / "js-one" / "plugin.js"
        good = main.read_text(encoding="utf-8")
        live_before = a.get("/api/lite/ui/manifest")[1]["screens"]
        s, w, _ = a.post(f"{DEV}/file", {"name": "js-one", "path": "plugin.js", "content": good.replace(
            '"js_one.ping"', '"wrong_prefix.ping"')})
        assert s == 200 and w["ok"] is False and w["rolled_back"] is True and w["reloaded"] is False
        assert any("wrong_prefix.ping" in e["message"] and e["file"] == "plugin.js" for e in w["check"]["errors"])
        s, w, _ = a.post(f"{DEV}/file", {"name": "js-one", "path": "plugin.toml", "content": 'name = "js-one"\n'})
        assert s == 200 and w["rolled_back"] is True and w["check"]["errors"][0]["file"] == "plugin.toml"
        assert main.read_text(encoding="utf-8") == good
        assert a.get("/api/lite/ui/manifest")[1]["screens"] == live_before
        assert a.get("/api/plugins/js-one/ping")[:2] == (200, {"ok": True, "plugin": "js-one", "bumps": 0})


def test_snapshot_pruning_keeps_at_most_20_and_discover_ignores_snapshots(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "snap-cap", "template": "hook", "enable": False})[0] == 200
        for i in range(25):
            s, res, _ = a.post(
                f"{DEV}/file",
                {"name": "snap-cap", "path": "snap_cap/note.txt", "content": f"v{i}\n", "reload": False},
            )
            assert s == 200 and res["ok"] is True

        snaps = a.get(f"{DEV}/file", query="name=snap-cap")[1]["snapshots"]
        assert len(snaps) == 20
        assert a.info("snap-cap")["snapshot_count"] == 20
        # Newest snapshot was taken right before writing v24, so it contains v23
        s, rev, _ = a.post(f"{DEV}/revert", {"name": "snap-cap"})
        assert s == 200 and rev["ok"] is True
        note = (tmp_path / "data" / "plugins-dev" / "snap-cap" / "snap_cap" / "note.txt").read_text(encoding="utf-8")
        assert note == "v23\n"
        # .snapshots is never treated as a plugin
        assert not any(p["name"] == ".snapshots" for p in a.get(E)[1]["plugins"])


def test_source_files_watches_js_css_and_open_folder_supports_plugins(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "watch-me", "template": "workbench", "enable": True})[0] == 200
        folder = tmp_path / "data/plugins-dev/watch-me"
        for relative in ("plugin.toml", "plugin.js", "ui/workbench.js", "ui/workbench.css"):
            with a.events() as events:
                path = folder / relative
                suffix = "\n# watcher\n" if path.suffix == ".toml" else "\n/* watcher */\n"
                path.write_text(path.read_text(encoding="utf-8") + suffix, encoding="utf-8")
                assert _next_event(events) == "plugins"

        s1, b1, _ = a.post("/api/open-folder", {"which": "plugins"})
        assert s1 == 200 and Path(b1["folder"]) == tmp_path / "data" / "plugins" and Path(b1["folder"]).is_dir()

        s2, b2, _ = a.post("/api/open-folder", {"which": "plugins-dev"})
        assert s2 == 200 and Path(b2["folder"]) == tmp_path / "data" / "plugins-dev" and Path(b2["folder"]).is_dir()

    with app(tmp_path, dev=False) as a:
        s3, err3, _ = a.post("/api/open-folder", {"which": "plugins-dev"})
        assert s3 == 403 and err3["detail"] == "Developer plugins folder is only available in developer mode."


# ---------------------------------------------------------------------------------------------
# Wave 2: JS syntax check, ranged read, search, patch, fork & unfork


def test_new_routes_double_lock_and_unfork_agent_gate(tmp_path):
    with app(tmp_path, dev=False) as a:
        for path, payload in (
            (f"{DEV}/search", {"name": "demo", "query": "x"}),
            (f"{DEV}/patch", {"name": "demo", "path": "plugin.toml", "edits": [{"target": "a", "replacement": "b"}]}),
        ):
            st, err, _ = a.post(path, payload)
            assert st == 403 and err["code"] == "forbidden", (path, st, err)

    with app(tmp_path, dev=True) as a:
        assert a.post(f"{DEV}/search", {"name": "demo", "query": "x"})[0] == 403
        assert a.post(f"{DEV}/patch", {"name": "demo", "path": "plugin.toml", "edits": [{"target": "a", "replacement": "b"}]})[0] == 403

        # Agent cannot fork while ai_plugin_editing is off, whereas UI in dev mode can.
        s_job, err_job = _run_job(a, "plugin_fork", {"name": "palette"})
        assert s_job == 200 and err_job["status"] == "failed"
        assert err_job["error"]["status_code"] == 403 and err_job["error"]["code"] == "forbidden"

        s_fork, fork_res, _ = a.post(f"{DEV}/fork", {"name": "palette", "enable": False})
        assert s_fork == 200 and fork_res["ok"] is True, fork_res

        # Agent cannot unfork even after enabling ai_plugin_editing (both /jobs and agent header refused).
        assert _set_ai_editing(a, True)[0] == 200
        s_unfork_job, err_unfork_job = _run_job(a, "plugin_unfork", {"name": "palette"})
        assert s_unfork_job == 403 and err_unfork_job["code"] == "forbidden"
        s_unfork_hdr, err_unfork_hdr, _ = a.post(
            f"{DEV}/unfork", {"name": "palette"}, headers={"x-polysprite-actor": "agent"}
        )
        assert s_unfork_hdr == 403 and err_unfork_hdr["code"] == "forbidden"

        # UI can unfork even with ai_plugin_editing off.
        assert _set_ai_editing(a, False)[0] == 200
        s_unfork_ui, unfork_res, _ = a.post(f"{DEV}/unfork", {"name": "palette"})
        assert s_unfork_ui == 200 and unfork_res["ok"] is True and unfork_res["restored_source"] == "bundled"


def test_js_syntax_check_rollbacks_write_and_reports_in_check(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "js-chk", "template": "workbench", "enable": True})[0] == 200

        js_path = tmp_path / "data" / "plugins-dev" / "js-chk" / "ui" / "workbench.js"
        original_js = js_path.read_text(encoding="utf-8")

        # Invalid page script syntax on write_file triggers rollback.
        s, w_bad, _ = a.post(f"{DEV}/file", {"name": "js-chk", "path": "ui/workbench.js",
                                             "content": "const x = 1;\nconst y = (;\n"})
        assert s == 200 and w_bad["ok"] is False and w_bad["files"] == []
        assert w_bad["rolled_back"] is True and w_bad["reloaded"] is False
        err0 = w_bad["check"]["errors"][0]
        assert err0["file"] == "ui/workbench.js" and err0["line"] == 2 and "SyntaxError" in err0["message"]
        assert js_path.read_text(encoding="utf-8") == original_js

        # With reload=False, check_plugin reports page syntax in errors and pattern warnings in warnings.
        assert a.post(f"{DEV}/file", {"name": "js-chk", "path": "ui/workbench.js",
                                      "content": "const w = eval('1');\nconst broken = (;\n", "reload": False})[0] == 200
        s_chk, chk, _ = a.post(f"{DEV}/check", {"name": "js-chk"})
        assert s_chk == 200 and chk["ok"] is False and chk["actions"] == ["js_chk.bump", "js_chk.ping"]
        assert any(e["file"] == "ui/workbench.js" and e["line"] == 2 and "SyntaxError" in e["message"] for e in chk["errors"])
        assert any(w["file"] == "ui/workbench.js" and "eval()" in w["message"] for w in chk["warnings"])
        assert a.post(f"{DEV}/file", {"name": "js-chk", "path": "ui/workbench.js", "content": original_js,
                                      "reload": False})[0] == 200

        # A module the engine loads is compiled by the engine, never by node.
        s, w_lib, _ = a.post(f"{DEV}/file", {"name": "js-chk", "path": "lib.js", "content": "export const a = (;\n"})
        assert w_lib["ok"] is True and w_lib["reloaded"] is True  # nothing imports it yet
        main = (tmp_path / "data" / "plugins-dev" / "js-chk" / "plugin.js").read_text(encoding="utf-8")
        s, w_imp, _ = a.post(f"{DEV}/file", {"name": "js-chk", "path": "plugin.js",
                                             "content": 'import { a } from "./lib.js";\n' + main})
        assert w_imp["rolled_back"] is True
        assert (w_imp["check"]["errors"][0]["file"], w_imp["check"]["errors"][0]["line"]) == ("lib.js", 1)



def test_read_file_line_counts_and_ranged_reads(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "range-demo", "template": "hook", "enable": False})[0] == 200

        # Non-UTF-8 file gets lines=None in directory listing
        bin_path = tmp_path / "data" / "plugins-dev" / "range-demo" / "range_demo" / "blob.txt"
        bin_path.parent.mkdir()
        bin_path.write_bytes(b"\xff\xfe\x00\x80")

        body_250 = "".join(f"line-{i}\n" for i in range(1, 251))
        assert a.post(
            f"{DEV}/file",
            {"name": "range-demo", "path": "range_demo/big.txt", "content": body_250, "reload": False},
        )[0] == 200
        assert a.post(
            f"{DEV}/file",
            {"name": "range-demo", "path": "range_demo/empty.txt", "content": "", "reload": False},
        )[0] == 200

        s_list, listing, _ = a.get(f"{DEV}/file", query="name=range-demo")
        assert s_list == 200
        by_path = {f["path"]: f for f in listing["files"]}
        assert by_path["range_demo/big.txt"]["lines"] == 250
        assert by_path["range_demo/empty.txt"]["lines"] == 0
        assert by_path["range_demo/blob.txt"]["lines"] is None

        # Lines come numbered; a read that stops early names the next start_line
        s_full, full_res, _ = a.get(f"{DEV}/file", query="name=range-demo&path=range_demo/big.txt")
        assert s_full == 200 and full_res["total_lines"] == 250 and full_res["start_line"] == 1
        assert "next_start_line" not in full_res and full_res["content"].startswith("     1\u2502line-1\n")

        s_rng, rng_res, _ = a.get(
            f"{DEV}/file", query="name=range-demo&path=range_demo/big.txt&start_line=2&limit=3"
        )
        assert s_rng == 200
        assert rng_res["content"] == "     2\u2502line-2\n     3\u2502line-3\n     4\u2502line-4\n"
        assert rng_res["start_line"] == 2 and rng_res["end_line"] == 4 and rng_res["next_start_line"] == 5
        assert rng_res["total_lines"] == 250

        s_emp, emp_res, _ = a.get(f"{DEV}/file", query="name=range-demo&path=range_demo/empty.txt")
        assert s_emp == 200 and emp_res["content"] == "" and emp_res["end_line"] == 0 and "next_start_line" not in emp_res

        # Invalid bounds
        assert a.get(f"{DEV}/file", query="name=range-demo&path=range_demo/big.txt&start_line=0")[0] == 400
        assert a.get(f"{DEV}/file", query="name=range-demo&path=range_demo/big.txt&limit=0")[0] == 400
        assert a.get(f"{DEV}/file", query="name=range-demo&path=range_demo/big.txt&start_line=251")[0] == 400


def test_search_files_literal_regex_limits_and_skipping(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "srch-demo", "template": "hook", "enable": False})[0] == 200

        pdir = tmp_path / "data" / "plugins-dev" / "srch-demo"
        # Nested .snapshots & non-UTF-8 files must be skipped cleanly
        (pdir / ".snapshots").mkdir()
        (pdir / ".snapshots" / "ignored.txt").write_text("FINDME inside snapshots\n", encoding="utf-8")
        (pdir / "srch_demo").mkdir()
        (pdir / "srch_demo" / "raw.txt").write_bytes(b"\xff\xfeFINDME")

        long_line = "FINDME " + ("x" * 250)
        lines_txt = "\n".join([long_line] + [f"FINDME item {i}" for i in range(1, 10)])
        assert a.post(
            f"{DEV}/file",
            {"name": "srch-demo", "path": "srch_demo/notes.txt", "content": lines_txt, "reload": False},
        )[0] == 200

        # Search across all files
        s1, r1, _ = a.post(f"{DEV}/search", {"name": "srch-demo", "query": "FINDME"})
        assert s1 == 200 and r1["truncated"] is False
        assert len(r1["matches"]) == 10
        assert all(m["file"] == "srch_demo/notes.txt" for m in r1["matches"])
        assert len(r1["matches"][0]["text"]) == 200

        # Regex search on single path with max_matches clamping/truncation
        s2, r2, _ = a.post(
            f"{DEV}/search",
            {"name": "srch-demo", "query": r"item \d+", "path": "srch_demo/notes.txt", "regex": True, "max_matches": 3},
        )
        assert s2 == 200 and len(r2["matches"]) == 3 and r2["truncated"] is True
        assert [m["line"] for m in r2["matches"]] == [2, 3, 4]

        # Error cases
        assert a.post(f"{DEV}/search", {"name": "srch-demo", "query": ""})[0] == 400
        assert a.post(f"{DEV}/search", {"name": "srch-demo", "query": "[unclosed", "regex": True})[0] == 400
        assert a.post(f"{DEV}/search", {"name": "srch-demo", "query": "x", "path": "../outside.js"})[0] == 404
        assert a.post(f"{DEV}/search", {"name": "srch-demo", "query": "x", "path": "srch_demo/missing.txt"})[0] == 404


def test_patch_file_single_multi_conflicts_and_rollback(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "patch-demo", "template": "workbench", "enable": True})[0] == 200

        # Patch the plugin's action uniquely -> hot reloads
        s1, p1, _ = a.post(
            f"{DEV}/patch",
            {
                "name": "patch-demo",
                "path": "plugin.js",
                "edits": [{"target": "plugin: ctx.me.name,", "replacement": "plugin: ctx.me.name,\n        patched: 1,"}],
            },
        )
        assert s1 == 200 and p1["ok"] is True and p1["reloaded"] is True and p1["files"][0]["replacements"] == [1]
        assert a.get("/api/plugins/patch-demo/ping")[:2] == (200, {"ok": True, "plugin": "patch-demo", "patched": 1, "bumps": 0})

        # Multiple occurrences: conflict without replace_all, succeeds with replace_all=True
        assert a.post(
            f"{DEV}/file",
            {"name": "patch-demo", "path": "patch_demo/multi.txt", "content": "foo 1\nfoo 2\nfoo 3\n", "reload": False},
        )[0] == 200
        s_conf, err_conf, _ = a.post(
            f"{DEV}/patch",
            {"name": "patch-demo", "path": "patch_demo/multi.txt", "edits": [{"target": "foo", "replacement": "bar"}]},
        )
        assert s_conf == 409 and err_conf["code"] == "conflict"

        s_all, p_all, _ = a.post(
            f"{DEV}/patch",
            {
                "name": "patch-demo",
                "path": "patch_demo/multi.txt",
                "edits": [{"target": "foo", "replacement": "bar", "replace_all": True}],
                "reload": False,
            },
        )
        assert s_all == 200 and p_all["ok"] is True and p_all["files"][0]["replacements"] == [3]
        assert (
            tmp_path / "data" / "plugins-dev" / "patch-demo" / "patch_demo" / "multi.txt"
        ).read_text(encoding="utf-8") == "bar 1\nbar 2\nbar 3\n"

        # Broken JS syntax patch triggers rollback
        s_badjs, p_badjs, _ = a.post(
            f"{DEV}/patch",
            {
                "name": "patch-demo",
                "path": "ui/workbench.js",
                "edits": [{"target": 'const shell = document.createElement("div");', "replacement": 'const shell = document.createElement("div"); const broken = (;'}],
            },
        )
        assert s_badjs == 200 and p_badjs["ok"] is False and p_badjs["rolled_back"] is True and p_badjs["files"] == []

        # Error cases: empty target, missing file, missing target
        assert a.post(
            f"{DEV}/patch", {"name": "patch-demo", "path": "patch_demo/multi.txt", "edits": [{"target": "", "replacement": "x"}]}
        )[0] == 400
        assert a.post(
            f"{DEV}/patch", {"name": "patch-demo", "path": "patch_demo/none.txt", "edits": [{"target": "a", "replacement": "b"}]}
        )[0] == 404
        assert a.post(
            f"{DEV}/patch", {"name": "patch-demo", "path": "patch_demo/multi.txt", "edits": [{"target": "nope", "replacement": "b"}]}
        )[0] == 404


def test_fork_and_unfork_bundled_and_user_plugins(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200

        assert a.post(f"{E}/enable", {"name": "sprite"})[0] == 200
        assert a.info("sprite")["loaded"] is True

        # Fork enabled bundled plugin -> copies to plugins-dev, updates source='dev', reloads
        s_fork, fork_res, _ = a.post(f"{DEV}/fork", {"name": "sprite"})
        assert s_fork == 200 and fork_res["ok"] is True, fork_res
        assert fork_res["from_source"] == "bundled"
        assert fork_res["enabled"] is True and fork_res["reloaded"] is True
        assert "plugin.toml" in fork_res["files"]
        assert "plugin.js" in fork_res["files"]
        assert "ui/workbench.js" in fork_res["files"]
        assert a.info("sprite")["source"] == "dev"
        assert "sprites" in fork_res["screens"]

        # Patch forked file so snapshot is created too
        s_p, p_res, _ = a.post(
            f"{DEV}/patch",
            {
                "name": "sprite",
                "path": "plugin.js",
                "edits": [{"target": "// 2D Sprites workflow plugin", "replacement": "// 2D Sprites workflow plugin // forked-edit"}],
            },
        )
        assert s_p == 200 and p_res["ok"] is True and p_res["snapshot_id"]
        assert (tmp_path / "data" / "plugins-dev" / ".snapshots" / "sprite").is_dir()

        # Forking again -> 409 conflict; nonexistent -> 404
        assert a.post(f"{DEV}/fork", {"name": "sprite"})[0] == 409
        assert a.post(f"{DEV}/fork", {"name": "does-not-exist"})[0] == 404

        # Unfork -> removes dev copy + snapshots, restores bundled source and reloads
        s_unfork, unfork_res, _ = a.post(f"{DEV}/unfork", {"name": "sprite"})
        assert s_unfork == 200 and unfork_res["ok"] is True
        assert unfork_res["restored_source"] == "bundled" and unfork_res["reloaded"] is True
        assert not (tmp_path / "data" / "plugins-dev" / "sprite").exists()
        assert not (tmp_path / "data" / "plugins-dev" / ".snapshots" / "sprite").exists()
        assert a.info("sprite")["source"] == "bundled"
        assert a.info("sprite")["source"] == "bundled"

        # Unfork missing dev plugin -> 404
        assert a.post(f"{DEV}/unfork", {"name": "sprite"})[0] == 404

        # Unfork dev-only plugin (no bundled/user copy) -> 400
        assert a.post(f"{DEV}/create", {"name": "dev-only", "template": "hook", "enable": False})[0] == 200
        s_no_restore, err_no_restore, _ = a.post(f"{DEV}/unfork", {"name": "dev-only"})
        assert s_no_restore == 400 and err_no_restore["code"] == "bad_request"

        # User plugin fork & unfork restores the user copy
        user_plug = tmp_path / "data" / "plugins" / "user-plug"
        user_plug.mkdir(parents=True)
        (user_plug / "plugin.toml").write_text(
            'name = "user-plug"\nversion = "0.1.0"\napi = "1"\nmain = "plugin.js"\ntitle = "User Plug"\n', encoding="utf-8")
        (user_plug / "plugin.js").write_text(
            'export default definePlugin({ actions: { "user_plug.hi": '
            '{ http: "GET /hi", effect: "read", run: async () => ({ hi: 1 }) } } });\n', encoding="utf-8")
        assert a.post(f"{E}/reload", {})[0] == 200
        assert a.post(f"{E}/enable", {"name": "user-plug"})[0] == 200
        assert a.info("user-plug")["source"] == "user"

        s_uf, uf_res, _ = a.post(f"{DEV}/fork", {"name": "user-plug"})
        assert s_uf == 200 and uf_res["from_source"] == "user" and uf_res["enabled"] is True and uf_res["reloaded"] is True
        assert a.info("user-plug")["source"] == "dev"

        s_uu, uu_res, _ = a.post(f"{DEV}/unfork", {"name": "user-plug"})
        assert s_uu == 200 and uu_res["restored_source"] == "user" and uu_res["reloaded"] is True
        st_after = a.info("user-plug")
        assert st_after["source"] == "user"
        assert a.get("/api/plugins/user-plug/hi")[:2] == (200, {"hi": 1})


def test_agent_sees_authoring_tools_with_the_reason_when_off_and_create_starts_on(tmp_path):
    ids = ("create", "read_file", "search", "patch_file", "write_file", "write_files", "move_file", "diff", "delete_file", "remove",
           "fork", "check", "revert")
    with app(tmp_path, dev=False) as a:
        for id in ids:
            status, tool, _ = a.get(f"/api/lite/tools/plugin_{id}")
            assert status == 200 and tool["action"] == f"plugin.{id}"
        status, answer = _run_job(a, "plugin_read_file", {"name": "demo"})
        assert answer["status"] == "failed" and "Allow AI plugin editing" in answer["error"]["detail"], answer
        assert _set_ai_editing(a, True)[0] == 200
        status, found = _run_job(a, "find_tools", {"task": "plugin patch_file"})
        assert status == 200 and found["status"] == "succeeded"
        assert any(tool["name"] == "plugin_patch_file" for tool in found["result"]["tools"])

        status, answer, _ = a.post("/api/lite/jobs?wait=10", {"tool": "call_action", "args": {
            "name": "plugin.create", "args": {"name": "agent-only", "template": "hook", "enable": True},
        }}, headers={"X-Polysprite-Actor": "agent"})
        assert status == 200 and answer["status"] == "succeeded", answer
        assert answer["result"]["enabled"] is True
        assert a.info("agent-only")["approval"]["snapshot"]
        assert a.get("/api/lite/tools/plugin_unfork")[0] == 404
        assert a.get("/api/lite/tools/plugins_ai_editing_set")[0] == 404


def test_mcp_authoring_uses_the_open_gate_and_checked_dispatch(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert a.post(f"{DEV}/fork", {"name": "palette"})[0] == 200
        env = dict(os.environ, POLYSPRITE_PORT=str(a.server.port), POLYSPRITE_DATA_DIR=str(a.server.data_dir),
                   CUDA_VISIBLE_DEVICES="-1")
        env.pop("POLYSPRITE_URL", None)
        mcp = McpClient(a.server.exe, ("--url", a.server.base, "--max-wait", "20"), env)
        try:
            mcp.init()
            blocked = mcp.call("call_action", {"name": "plugin.read_file", "args": {"name": "palette"}})
            assert blocked["isError"], blocked
            assert _set_ai_editing(a, True)[0] == 200
            found = mcp.call("find_tools", {"task": "plugin read_file"})
            assert not found["isError"], found
            assert any(tool["name"] == "plugin_read_file" for tool in found["structuredContent"]["tools"])
            answer = mcp.call("call_action", {"name": "plugin.read_file", "args": {
                "name": "palette", "path": "plugin.toml", "start_line": 1, "limit": 3,
            }})
            assert not answer["isError"], answer
            assert 'name = "palette"' in answer["structuredContent"]["content"]
            assert answer["structuredContent"]["start_line"] == 1
            assert answer["structuredContent"]["end_line"] == 3
        finally:
            mcp.close()


# ---------------------------------------------------------------------------------------------
# coding tools: several files or edits in one call, move, diff, PNG, read-only reach


def _tool(a, tool, args):
    status, answer = _run_job(a, tool, args)
    assert status == 200, answer
    return answer


def test_write_files_checks_once_and_rolls_everything_back_together(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "multi", "template": "workbench", "enable": True})[0] == 200
        folder = tmp_path / "data" / "plugins-dev" / "multi"
        before = (folder / "plugin.js").read_text(encoding="utf-8")

        bad = _tool(a, "plugin_write_files", {"name": "multi", "files": [
            {"path": "ui/extra.js", "content": "window.__extra = 1;\n"},
            {"path": "plugin.js", "content": "definePlugin({ actions: (,"}]})["result"]
        assert bad["rolled_back"] is True and bad["ok"] is False
        assert not (folder / "ui/extra.js").exists() and (folder / "plugin.js").read_text(encoding="utf-8") == before

        good = _tool(a, "plugin_write_files", {"name": "multi", "files": [
            {"path": "ui/extra.js", "content": "window.__extra = 1;\n"},
            {"path": "notes.md", "content": "# notes\n"}]})["result"]
        assert good["ok"] is True and good["reloaded"] is True and len(good["files"]) == 2
        assert (folder / "ui/extra.js").is_file() and (folder / "notes.md").is_file()


def test_patch_file_edits_apply_in_order_and_fail_together(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "edits", "template": "hook", "enable": False})[0] == 200
        _tool(a, "plugin_write_file", {"name": "edits", "path": "notes.txt", "content": "one\ntwo\n", "reload": False})
        path = tmp_path / "data" / "plugins-dev" / "edits" / "notes.txt"

        failed = _tool(a, "plugin_patch_file", {"name": "edits", "path": "notes.txt", "reload": False, "edits": [
            {"target": "one", "replacement": "1"}, {"target": "missing", "replacement": "x"}]})
        assert failed["status"] == "failed" and "Edit 2" in failed["error"]["detail"]
        assert path.read_text(encoding="utf-8") == "one\ntwo\n"

        done = _tool(a, "plugin_patch_file", {"name": "edits", "path": "notes.txt", "reload": False, "edits": [
            {"target": "one", "replacement": "1"}, {"target": "1\ntwo", "replacement": "1\n2"}]})["result"]
        assert done["files"][0]["replacements"] == [1, 1]
        assert path.read_text(encoding="utf-8") == "1\n2\n"


def test_move_file_diff_and_png_files(tmp_path):
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        assert a.post(f"{DEV}/create", {"name": "tools", "template": "hook", "enable": False})[0] == 200
        folder = tmp_path / "data" / "plugins-dev" / "tools"
        _tool(a, "plugin_write_file", {"name": "tools", "path": "notes.md", "content": "a\nb\nc\n", "reload": False})
        _tool(a, "plugin_write_file", {"name": "tools", "path": "notes.md", "content": "a\nB\nc\n", "reload": False})

        diff = _tool(a, "plugin_diff", {"name": "tools"})["result"]
        assert [(f["path"], f["status"]) for f in diff["files"]] == [("notes.md", "modified")]
        assert "-b\n+B\n" in diff["diff"] and "@@" in diff["diff"]
        assert _tool(a, "plugin_diff", {"name": "tools", "path": "plugin.js"})["result"]["files"] == []

        moved = _tool(a, "plugin_move_file", {"name": "tools", "from": "notes.md", "to": "docs/notes.md", "reload": False})["result"]
        assert moved["files"][0]["moved_to"] == "docs/notes.md"
        assert not (folder / "notes.md").exists() and (folder / "docs/notes.md").is_file()

        _tool(a, "plugin_write_file", {"name": "tools", "path": "ui/dot.png", "content": png, "reload": False})
        assert (folder / "ui/dot.png").read_bytes()[:4] == b"\x89PNG"
        assert _tool(a, "plugin_read_file", {"name": "tools", "path": "ui/dot.png"})["result"]["content"] == png
        bad = _tool(a, "plugin_write_file", {"name": "tools", "path": "ui/bad.png", "content": "not an image", "reload": False})
        assert bad["status"] == "failed"


def test_read_and_search_reach_installed_plugins_and_sdk_read_only(tmp_path):
    with app(tmp_path, dev=True) as a:
        assert _set_ai_editing(a, True)[0] == 200
        toml = _tool(a, "plugin_read_file", {"name": "palette", "path": "plugin.toml", "limit": 2})["result"]
        assert toml["content"].startswith("     1\u2502") and toml["next_start_line"] == 3
        assert _tool(a, "plugin_read_file", {"name": "palette"})["result"]["writable"] is False
        write = _tool(a, "plugin_write_file", {"name": "palette", "path": "plugin.toml", "content": "x", "reload": False})
        assert write["status"] == "failed" and "plugin.fork" in write["error"]["detail"] and "plugin.create" in write["error"]["detail"]
        missing = _tool(a, "plugin_read_file", {"name": "Invalid"})
        assert missing["status"] == "failed"
        missing = _tool(a, "plugin_read_file", {"name": "no-such-plugin"})["error"]["detail"]
        assert "Installed plugin ids:" in missing and "palette" in missing

        sdk = _tool(a, "plugin_read_file", {"name": "sdk"})["result"]
        assert {"frame/ps_frame.js", "ps_ui.js", "engine/prelude.js", "engine/runtime.js"} <= {f["path"] for f in sdk["files"]}
        assert _tool(a, "plugin_read_file", {"name": "sdk", "path": "../plugins_state.json"})["status"] == "failed"
        hits = _tool(a, "plugin_search", {"name": "sdk", "query": "definePlugin", "path": "engine", "before": 1, "after": 1})["result"]
        assert hits["matches"] and hits["matches"][0]["plugin"] == "sdk" and "after" in hits["matches"][0]

        everywhere = _tool(a, "plugin_search", {"query": "name = \"palette\"", "max_matches": 100})["result"]
        assert {m["plugin"] for m in everywhere["matches"]} >= {"palette"}
        assert _tool(a, "plugin_create", {"name": "sdk"})["status"] == "failed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
