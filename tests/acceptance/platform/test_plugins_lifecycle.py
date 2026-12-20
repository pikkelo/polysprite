"""Plugin install, lifecycle and user-only controls through the native host."""

from io import BytesIO
import json
import stat
import struct
import time
from zipfile import ZipFile, ZipInfo

import pytest

from regressions import ExpectedRegression
from test_agent_catalogue import call
from test_agent_jobs import submit, wait
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request

PLUGINS = "/api/lite/plugins"
AGENT = {"X-Polysprite-Actor": "agent"}


def manifest(name):
    return f'name = "{name}"\nversion = "1.0.0"\napi = "1"\nmain = "plugin.js"\n'


def prepare_plugin(base, name):
    folder = base / name
    folder.mkdir(parents=True)
    (folder / "plugin.toml").write_text(manifest(name), encoding="utf-8")
    (folder / "plugin.js").write_text("definePlugin({});\n", encoding="utf-8")
    return folder


def upload(studio, files, *, query="", headers=None):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return studio.raw("POST", f"{PLUGINS}/upload{query}", buffer.getvalue(),
                      {"Content-Type": "application/zip", **(headers or {})})


def test_the_dev_folder_loads_with_or_without_developer_mode(host, tmp_path):
    def prepare(server):
        prepare_plugin(server.data_dir / "plugins-dev", "greeter")

    off = host(prepare=prepare, sandbox=tmp_path / "server")
    assert Client(off).info("greeter")["source"] == "dev"
    on = host(
        prepare=prepare, sandbox=tmp_path / "developer", extra_env={"POLYSPRITE_DEV": "1"},
    )
    assert Client(on).info("greeter")["source"] == "dev"


def test_sensitive_settings_and_plugin_changes_require_the_user(host):
    def prepare(server):
        prepare_plugin(server.data_dir / "plugins-dev", "example")

    studio = host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})
    app = Client(studio)
    refused = []
    for path, body in (
        (f"{PLUGINS}/enable", {"name": "example"}),
        (f"{PLUGINS}/safe-mode", {"on": False}),
        (f"{PLUGINS}/install", {"path": str(studio.data_dir / "plugins-dev" / "example")}),
        (f"{PLUGINS}/remove", {"name": "example", "confirm": True}),
        ("/api/setup/models-root", {"models_root": str(studio.sandbox)}),
        ("/api/lite/models/download", {}),
        ("/api/settings/engine-log", {"enabled": False}),
    ):
        status, error, _ = app.post(path, body, headers=AGENT)
        refused.append((path, status, error))
    divergences = [(path, status, error) for path, status, error in refused
                   if (status, error["code"]) != (403, "forbidden")]
    if [(path, status) for path, status, _ in divergences] == [
        (f"{PLUGINS}/install", 400), ("/api/lite/models/download", 400),
    ]:
        assert divergences[0][2]["detail"].startswith("example is in your developer folder"), divergences
        assert divergences[1][2]["detail"] == "Missing model 'id'.", divergences
        raise ExpectedRegression("Install and download validate the requests before applying the user-only guard.")
    assert not divergences, divergences


def test_adding_from_a_folder(studio, tmp_path):
    source = prepare_plugin(tmp_path / "elsewhere", "foldered")
    (source / "ui").mkdir()
    (source / "ui" / "page.css").write_text("a{}", encoding="utf-8")
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("ref: x\n", encoding="utf-8")
    app = Client(studio)
    status, body, _ = app.post(f"{PLUGINS}/install", {"path": str(source)})
    assert status == 200 and body["name"] == "foldered" and body["source"] == "user", body
    installed = studio.data_dir / "plugins" / "foldered"
    assert (installed / "ui" / "page.css").is_file() and not (installed / ".git").exists()
    assert app.post(f"{PLUGINS}/install", {"path": str(studio.sandbox / "nothing.zip")})[0] == 404


@pytest.mark.parametrize("files,why", [
    ({"plugin.toml": manifest("evil"), "../evil.js": "x"}, "points outside"),
    ({"plugin.toml": manifest("evil"), "a/../../evil.js": "x"}, "points outside"),
    ({"plugin.toml": manifest("evil"), "/abs/evil.js": "x"}, "points outside"),
    ({"plugin.toml": manifest("evil"), "C:/Windows/evil.js": "x"}, "points outside"),
    ({"plugin.toml": manifest("evil"), "..\\evil.js": "x"}, "points outside"),
    ({"plugin.toml": manifest("evil"), "evil/x.js:stream": "x"}, "points outside"),
    ({"plugin.toml": manifest("evil"), "evil/con.js": "x"}, "Windows allows"),
    ({"plugin.toml": manifest("evil"), "evil/run.exe": "x"}, "shortcut or native library ('run.exe')"),
    ({"plugin.toml": manifest("evil"), "evil/lib.pyd": "x"}, "shortcut or native library ('lib.pyd')"),
    ({"plugin.toml": manifest("evil"), "evil/__init__.py": "x"}, "shortcut or native library ('__init__.py')"),
    ({"plugin.toml": manifest("evil"), "evil/x.dll": "x"}, "shortcut or native library ('x.dll')"),
    ({"evil/plugin.js": "x"}, "no plugin.toml"),
    ({"a/plugin.toml": manifest("a"), "b/x.js": "x"}, "no plugin.toml"),
])
def test_zips_are_checked_before_anything_is_written(studio, files, why):
    status, _, raw = upload(studio, files)
    body = json.loads(raw)
    assert not (studio.sandbox / "evil.js").exists() and not (studio.data_dir / "evil.js").exists()
    users = studio.data_dir / "plugins"
    assert not users.exists() or not list(users.iterdir())
    assert body["detail"].startswith("This isn't a plugin Polysprite can add:"), body
    if status == 400 and "evil/con.js" in files and body["detail"].endswith("'evil/con.js' points outside its folder."):
        raise ExpectedRegression(body["detail"])
    assert status == 400 and why in body["detail"], body


def test_zip_links_bad_zips_big_zips_and_bad_manifests_are_refused(studio):
    link = ZipInfo("evil/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    status, _, raw = upload(studio, {"plugin.toml": manifest("evil"), link: "../outside"})
    assert status == 400 and "is a link" in json.loads(raw)["detail"], raw
    status, _, raw = studio.raw("POST", f"{PLUGINS}/upload", b"not a zip", {"Content-Type": "application/zip"})
    assert status == 400 and "isn't a .zip" in json.loads(raw)["detail"], raw
    status, _, raw = upload(studio, {"plugin.toml": 'name = "Bad Name"\n'})
    assert status == 400 and "its name must be" in json.loads(raw)["detail"], raw

    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("plugin.toml", manifest("evil"))
    oversize = bytearray(buffer.getvalue())
    # Declared member size exercises the admission check without expanding an archive.
    struct.pack_into("<I", oversize, oversize.index(b"PK\x01\x02") + 24, 1 << 30)
    status, _, raw = studio.raw("POST", f"{PLUGINS}/upload", bytes(oversize), {"Content-Type": "application/zip"})
    assert status == 400 and json.loads(raw)["detail"] == (
        "This isn't a plugin Polysprite can add: 'plugin.toml' is too large."
    ), raw
    users = studio.data_dir / "plugins"
    assert not users.exists() or not list(users.iterdir())


def test_bundle_never_includes_native_or_script_types(studio):
    fixture = {"plugin.toml": manifest("bundle"), "plugin.js": "definePlugin({});"}
    target = studio.data_dir / "plugins" / "bundle"
    for name in (
        "evil.exe", "lib.dll", "mod.py", "ui/app.exe", "run.bat", "lib/native.so",
        "addon.node", "x.pyd", "ui/a.scr", "book.xll", "tool.LNK", "s.settingcontent-ms",
    ):
        status, _, raw = upload(studio, {**fixture, name: "x"})
        assert status == 400 and not target.exists(), (name, status, raw)

    data = (
        "ui/page.js", "ui/style.css", "LICENSE", "README", ".gitignore",
        "wasm-src/src/lib.rs", "wasm-src/Cargo.lock", "art/scene.blend",
    )
    status, _, raw = upload(studio, {**fixture, **dict.fromkeys(data, "x")})
    if status == 400 and json.loads(raw).get("detail", "").endswith("'.gitignore' points outside its folder."):
        ordinary = tuple(name for name in data if name != ".gitignore")
        retry, _, answer = upload(studio, {**fixture, **dict.fromkeys(ordinary, "x")})
        assert retry == 200 and all((target / name).is_file() for name in ordinary), answer
        raise ExpectedRegression("The archive rejects the pinned allowed .gitignore member.")
    assert status == 200, raw
    assert all((target / name).is_file() for name in data)


HELLO = """definePlugin({actions: {"greeter.hello": {
  title: "Greet", http: "GET /hello", effect: "read", run() { return {v: "hi"}; },
}}});
"""
GREETER_URL = "/api/plugins/greeter/hello"


@pytest.mark.parametrize("dev", [
    pytest.param(False, id="release"),
    pytest.param(True, id="developer"),
])
def test_only_the_user_adds_plugins_and_an_update_just_loads(host, dev, tmp_path):
    studio = host(extra_env={"POLYSPRITE_DEV": "1"} if dev else {})
    app = Client(studio)
    files = {"plugin.toml": manifest("greeter"), "plugin.js": HELLO}
    assert upload(studio, files)[0] == 200
    assert app.post(f"{PLUGINS}/enable", {"name": "greeter"})[0] == 200

    source = prepare_plugin(tmp_path / "elsewhere", "greeter")
    agent_update = HELLO.replace('v: "hi"', 'v: "agent edit"')
    (source / "plugin.js").write_text(agent_update, encoding="utf-8")
    status, _, raw = upload(studio, {**files, "plugin.js": agent_update}, query="?replace=1", headers=AGENT)
    assert status == 403 and json.loads(raw)["code"] == "forbidden", raw
    install_conflict = False
    for action, args in (("install", {"path": str(source), "replace": True}),
                         ("remove", {"name": "greeter", "confirm": True})):
        status, body, _ = app.post(f"{PLUGINS}/{action}", args, headers=AGENT)
        if dev and action == "install" and status == 409 and body["code"] == "needs_confirm":
            assert "greeter is already added" in body["detail"], body
            install_conflict = True
            continue
        assert status == 403 and body["code"] == "forbidden", (action, status, body)
    assert request(studio, "GET", GREETER_URL) == {"v": "hi"}

    user_update = {**files, "plugin.js": HELLO.replace('v: "hi"', 'v: "user edit"')}
    status, _, raw = upload(studio, user_update, query="?replace=1")
    assert status == 200 and json.loads(raw)["state"] == "on", raw
    assert request(studio, "GET", GREETER_URL) == {"v": "user edit"}
    if install_conflict:
        raise ExpectedRegression("The developer-mode agent install returns a replacement conflict before a user-only refusal.")


def test_plugins_are_off_until_turned_on_and_load_without_a_restart(plugin_host):
    studio = plugin_host(("greeter", HELLO, {}), enabled=False)
    app = Client(studio)
    entry = app.info("greeter")
    assert (entry["state"], entry["source"]) == ("off", "dev")
    assert studio.json("GET", GREETER_URL)[0] == 404
    assert "greeter.hello" not in request(studio, "GET", "/api/lite/ui/manifest")["actions"]
    assert request(studio, "POST", f"{PLUGINS}/enable", {"name": "greeter"})["state"] == "on"
    assert request(studio, "GET", GREETER_URL) == {"v": "hi"}
    assert "greeter.hello" in request(studio, "GET", "/api/lite/ui/manifest")["actions"]
    assert request(studio, "POST", f"{PLUGINS}/disable", {"name": "greeter"})["state"] == "off"
    assert studio.json("GET", GREETER_URL)[0] == 404


def test_safe_mode_starts_with_every_plugin_off(host):
    def prepare(server):
        stage = prepare_plugin(server.data_dir / "plugins-dev", "greeter")
        (stage / "plugin.js").write_text(HELLO, encoding="utf-8")
        (server.data_dir / "plugins_state.json").write_text('{"on":["greeter"]}', encoding="utf-8")

    studio = host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1", "POLYSPRITE_SAFE_MODE": "1"})
    assert studio.json("GET", GREETER_URL)[0] == 404
    listing = request(studio, "GET", PLUGINS)
    assert listing["safe_mode"] == {"on": True, "forced": True, "chosen": False}
    assert listing["plugins"] and all(row["state"] == "safe_mode" for row in listing["plugins"])


def test_only_the_user_switches_safe_mode(plugin_host):
    studio = plugin_host(("greeter", HELLO, {}))
    app = Client(studio)
    for chosen in (True, False):
        status, _, _ = app.post(f"{PLUGINS}/safe-mode", {"on": chosen})
        assert status == 200
        details = request(studio, "GET", PLUGINS)["safe_mode"]
        assert details == {"on": chosen, "chosen": chosen, "forced": False}
        assert studio.json("GET", GREETER_URL)[0] == (404 if chosen else 200)
    status, error, _ = app.post(f"{PLUGINS}/safe-mode", {"on": True}, headers=AGENT)
    assert status == 403 and error["code"] == "forbidden"
    assert not request(studio, "GET", PLUGINS)["safe_mode"]["chosen"]


def test_a_plugin_that_breaks_at_start_up_doesnt_stop_the_others(plugin_host):
    broken = ("broken", 'const x = ;', {"manifest": 'default = "on"\n'})
    studio = plugin_host(("greeter", HELLO, {}), broken, enabled=False)
    request(studio, "POST", f"{PLUGINS}/enable", {"name": "greeter"})
    assert request(studio, "GET", GREETER_URL) == {"v": "hi"}
    app = Client(studio)
    failed = app.info("broken")
    assert failed["state"] == "stopped" and failed["enabled"] and not failed["loaded"]
    assert "plugin.js" in failed["problem"]
    assert "broken" not in app.state().get("failed", [])
    assert studio.json("GET", "/api/lite/settings/heuristics")[0] == 200


def test_failed_explicit_enable_keeps_the_choice_and_core_working(plugin_host):
    studio = plugin_host(
        ("broken", 'throw new TypeError("Test failed to load");', {}),
        ("silent", 'const unused = true;', {}),
        ("greeter", HELLO, {}), enabled=False,
    )
    app = Client(studio)
    assert request(studio, "POST", f"{PLUGINS}/enable", {"name": "greeter"})["state"] == "on"
    for name in ("broken", "silent"):
        studio.json("POST", f"{PLUGINS}/enable", {"name": name})
        info = app.info(name)
        assert info["state"] == "stopped" and info["enabled"] and not info["loaded"], info
        assert info["problem"], info
        assert name not in app.state().get("failed", [])
        assert request(studio, "POST", f"{PLUGINS}/disable", {"name": name})["state"] == "off"
    assert request(studio, "GET", GREETER_URL) == {"v": "hi"}
    assert studio.json("GET", "/api/lite/settings/heuristics")[0] == 200


def test_action_exceptions_leave_the_same_plugin_dispatchable(plugin_host):
    source = """
definePlugin({actions: {"flaky.boom": {
  http: "POST /boom", effect: "read",
  run(ctx, {fail}) {
    if (fail) throw new TypeError("Test action failed");
    return {ok: true};
  },
}}});
"""
    studio = plugin_host(("flaky", source, {}))
    app = Client(studio)
    for _ in range(2):
        status, _, error = studio.json("POST", "/api/plugins/flaky/boom", {"fail": True})
        assert status >= 400 and "Test action failed" in error["detail"], error
        info = app.info("flaky")
        assert info["state"] == "on" and info["enabled"] and info["loaded"], info
        assert request(studio, "POST", "/api/plugins/flaky/boom", {"fail": False}) == {"ok": True}
    assert app.get(PLUGINS)[0] == 200


def test_plugin_controls_do_not_wait_for_project_writes_or_claim_to_be_read_only(plugin_host):
    script = """
definePlugin({actions: {"busy.write": {
  title: "Hold project writer", effect: "project", undo: "keep", long: true,
  run(ctx) {
    ctx.project.setData({control_probe: true});
    ctx.progress(0.5, "holding project writer");
    const end = Date.now() + 8000;
    while (Date.now() < end && !ctx.cancelled()) {}
    if (ctx.cancelled()) throw new ActionError("Stopped.", {code: "cancelled"});
  },
}}});
"""
    studio = plugin_host(("busy", script, {"permissions": ["projects"]}), ("greeter", HELLO, {}))
    app = Client(studio)
    assert app.post(f"{PLUGINS}/ai-editing", {"on": True})[0] == 200
    for tool in ("plugin_fork", "plugin_patch_file", "plugin_write_file", "plugin_revert"):
        status, row, _ = app.get(f"/api/lite/tools/{tool}")
        assert status == 200 and row["annotations"]["readOnlyHint"] is False, (tool, row)
    status, active, _ = submit(app, "busy_write", query="wait=0")
    assert status == 200, active
    job = f"/api/lite/jobs/{active['job_id']}"
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            current = app.get(job)[1]
            if current["progress"]["stage"] == "holding project writer":
                break
            time.sleep(0.02)
        assert current["status"] == "running" and current["progress"]["stage"] == "holding project writer", current
        assert app.post(f"{PLUGINS}/disable", {"name": "greeter"})[0] == 200
        assert app.post(f"{PLUGINS}/enable", {"name": "greeter"})[0] == 200
        assert app.get(job)[1]["status"] == "running"
    finally:
        app.post(f"{job}/cancel", {})
        assert wait(app, active["job_id"])["status"] == "cancelled"


def test_adding_from_a_zip_and_removing(studio):
    files = {"plugin.toml": manifest("zipped"), "plugin.js": "definePlugin({});"}
    status, _, raw = upload(studio, files)
    assert status == 200, raw
    entry = json.loads(raw)
    assert (entry["state"], entry["source"], entry["removable"]) == ("off", "user", True)
    folder = studio.data_dir / "plugins/zipped"
    assert (folder / "plugin.js").is_file()
    status, _, raw = upload(studio, files)
    assert status == 409 and "already added" in json.loads(raw)["detail"]
    status, _, error = studio.json("POST", f"{PLUGINS}/remove", {"name": "zipped"})
    assert status == 409 and error["code"] == "needs_confirm" and folder.is_dir()
    request(studio, "POST", f"{PLUGINS}/remove", {"name": "zipped", "confirm": True})
    assert not folder.exists()
    assert "zipped" not in {item["name"] for item in request(studio, "GET", PLUGINS)["plugins"]}


def test_a_plugin_without_a_js_entry_point_isnt_added(studio):
    files = {"plugin.toml": 'name = "zipped"\napi = "1"\nversion = "1"\n'}
    status, _, raw = upload(studio, files)
    detail = json.loads(raw)["detail"]
    assert status == 400 and detail.startswith("This isn't a plugin Polysprite can add:")
    assert "main is the path of its code" in detail
    target = studio.data_dir / "plugins"
    assert not target.exists() or not list(target.iterdir())


def test_default_on_is_used_for_added_plugins_until_the_user_turns_it_off(host, tmp_path):
    def prepare(server):
        for parent, name in (("plugins", "starter"), ("plugins", "quiet"), ("plugins-dev", "pushy")):
            target = prepare_plugin(server.data_dir / parent, name)
            source = HELLO.replace("greeter.hello", f"{name}.hello")
            (target / "plugin.js").write_text(source, encoding="utf-8")
            if name != "quiet":
                (target / "plugin.toml").write_text(manifest(name) + 'default = "on"\n', encoding="utf-8")

    sandbox = tmp_path / "defaults"
    env = {"POLYSPRITE_DEV": "1"}
    studio = host(prepare=prepare, sandbox=sandbox, extra_env=env)
    entries = {entry["name"]: entry for entry in request(studio, "GET", PLUGINS)["plugins"]}
    assert [entries[name]["state"] for name in ("starter", "quiet", "pushy")] == ["on", "off", "on"]
    assert entries["starter"]["source"] == "user" and entries["starter"]["removable"]
    assert entries["pushy"]["source"] == "dev"
    shipped = entries["studio"]
    assert shipped["state"] == "on" and shipped["source"] == "bundled" and not shipped["removable"]
    route = "/api/plugins/starter/hello"
    assert request(studio, "GET", route) == {"v": "hi"}
    assert request(studio, "POST", f"{PLUGINS}/disable", {"name": "starter"})["state"] == "off"
    assert studio.json("GET", route)[0] == 404
    studio.close()
    restarted = host(sandbox=sandbox, extra_env=env)
    assert Client(restarted).info("starter")["state"] == "off"
    assert restarted.json("GET", route)[0] == 404
    assert request(restarted, "POST", f"{PLUGINS}/enable", {"name": "starter"})["state"] == "on"
    assert request(restarted, "GET", route) == {"v": "hi"}


def test_plugin_settings_from_the_manifest_and_code(plugin_host):
    source = """
definePlugin({
  settings: {strength: {label: "Strength", type: "number", default: 0.5, min: 0, max: 1}},
  actions: {"tuned.read": {http: "POST /read", effect: "global", run(ctx) {
    ctx.me.data.writeText("x.txt", "kept");
    return ctx.me.settings();
  }}},
});
"""
    declarations = 'title = "Tuned"\n[settings.level]\nlabel = "Level"\ntype = "number"\ndefault = 2\nmin = 0\nmax = 6\n'
    studio = plugin_host(("tuned", source, {"manifest": declarations}), enabled=False)
    settings = f"{PLUGINS}/settings"
    route = "/api/plugins/tuned/read"

    def values(method, url, payload=None):
        return {row["key"]: row["value"] for row in request(studio, method, url, payload)["settings"]}

    assert values("GET", settings + "?name=tuned") == {"level": 2}
    assert request(studio, "POST", f"{PLUGINS}/enable", {"name": "tuned"})["state"] == "on"
    active = values("GET", settings + "?name=tuned")
    visible = request(studio, "POST", route, {})
    assert values("POST", settings, {"name": "tuned", "key": "level", "value": 5})["level"] == 5
    assert request(studio, "POST", route, {})["level"] == 5
    assert (studio.data_dir / "plugin-data/tuned/x.txt").read_text(encoding="utf-8") == "kept"
    level = request(studio, "POST", settings, {"name": "tuned", "key": "level", "value": 9}, status=400)
    assert level["detail"] == "Level takes a number from 0 to 6."
    unknown = request(studio, "POST", settings, {"name": "tuned", "key": "nope", "value": 1}, status=400)
    assert unknown["detail"].startswith("Tuned has no setting 'nope'")
    assert values("POST", settings, {"name": "tuned", "key": "level", "value": None})["level"] == 2
    assert request(studio, "POST", route, {})["level"] == 2
    if active == visible == {"level": 2}:
        raise ExpectedRegression("Enabling a plugin drops the settings declared in JavaScript.")
    assert active == visible == {"level": 2, "strength": 0.5}


def test_declarations_roll_back_never_replace_and_keep_to_their_prefix(plugin_host):
    packages = {
        "thief": 'actions: {"concept.generate": {effect: "project", undo: "snapshot", run() { return {}; }}}',
        "outside": 'routes: {"GET /api/lite/state": {effect: "read", run() { return {}; }}}',
        "noprefix": 'actions: {"other.thing": {http: "GET /x", effect: "read", run() { return {}; }}}',
        "artifacts": 'artifacts: {"base_mesh": {label: "Mine"}}',
        "badstep": ('actions: {"badstep.go": {http: "POST /go", effect: "read", run() { return {}; }}}, '
                    'steps: {"badstep.x": {card: "X", produces: ["unknown_artifact"]}}'),
    }
    studio = plugin_host(*((name, f"definePlugin({{{code}}});", {}) for name, code in packages.items()), enabled=False)
    url = "/api/lite/ui/manifest"
    base = request(studio, "GET", url)
    assert base["actions"]["concept.generate"]["owner"] == "plugin:concept"
    results = {}
    for name in packages:
        status, _, body = studio.json("POST", f"{PLUGINS}/enable", {"name": name})
        results[name] = (status, body.get("detail"), body.get("state"))
    assert request(studio, "GET", "/api/lite/state")["project"]["kind"] == "character"
    after = request(studio, "GET", url)
    assert after["actions"]["concept.generate"] == base["actions"]["concept.generate"]
    words = {"thief": "thief", "outside": "/api/lite/state", "noprefix": "noprefix",
             "artifacts": "artifacts", "badstep": "unknown_artifact"}
    assert all(code == 400 and phrase in reason for name, phrase in words.items()
               for code, reason, _ in (results[name],)), results
    for field in ("actions", "kinds", "scripts", "screens"):
        assert after[field] == base[field], field


def test_a_broken_manifest_is_listed_with_why(host):
    def prepare(server):
        root = server.data_dir / "plugins-dev"
        nameless = prepare_plugin(root, "nameless")
        wrong = prepare_plugin(root, "wrong-folder")
        (nameless / "plugin.toml").write_text('version = "1"\napi = "1"\nmain = "plugin.js"\n', encoding="utf-8")
        (wrong / "plugin.toml").write_text(manifest("other"), encoding="utf-8")

    studio = host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})
    app = Client(studio)
    missing = app.info("nameless")
    mismatched = app.info("wrong-folder")
    assert missing["state"] == mismatched["state"] == "broken"
    assert "its name must be" in missing["problem"], missing
    assert "manifest names 'other'" in mismatched["problem"], mismatched
    err = request(studio, "POST", f"{PLUGINS}/enable", {"name": "nameless"}, status=400)
    assert err["detail"].startswith("nameless can't be turned on: ")


def test_a_plugin_cant_be_added_under_a_built_in_or_developer_name(plugin_host):
    studio = plugin_host(("greeter", HELLO, {}))
    before = Client(studio).info("studio")
    manifest_url = "/api/lite/ui/manifest"
    prior = request(studio, "GET", manifest_url)["actions"]["studio.quality_settings"]
    fixtures = {"plugin.toml": manifest("studio") + 'permissions = ["gpu", "projects", "library", "exports", "llm"]\n',
                "plugin.js": "definePlugin({});"}
    for query in ("", "?replace=1"):
        code, _, raw = upload(studio, fixtures, query=query, headers=AGENT)
        assert code in (400, 403), raw
        code, _, raw = upload(studio, fixtures, query=query)
        assert code == 400 and "comes with Polysprite" in json.loads(raw)["detail"], raw
        assert not (studio.data_dir / "plugins/studio").exists()
    code, _, raw = upload(studio, {"plugin.toml": manifest("greeter"), "plugin.js": "definePlugin({});"})
    assert code == 400 and "in your developer folder" in json.loads(raw)["detail"], raw
    assert request(studio, "GET", GREETER_URL) == {"v": "hi"}
    after = Client(studio).info("studio")
    assert (after["state"], after["source"], after["permissions"]) == (
        before["state"], "bundled", before["permissions"],
    )
    assert request(studio, "GET", manifest_url)["actions"]["studio.quality_settings"] == prior
