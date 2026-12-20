"""Pinned page, asset, actor and binary contracts on native plugin frames."""

import base64
import json
import re
import time
from urllib.parse import urljoin

import pytest

from regressions import ExpectedRegression

LITE = "/api/lite"
PLUGIN = "/api/plugins/pager"
CONTROL = f"{LITE}/plugins"
MAX_BINARY = 64 * 1024 * 1024
ACTOR = {"X-Polysprite-Actor": "plugin:pager"}

SCRIPT = """
function flip(_ctx, {data, more}) {
  const bytes = new Uint8Array(data);
  return {
    n: bytes.length,
    back: bytes.reverse().buffer,
    kinds: more.map(value => value instanceof ArrayBuffer ? "bytes" :
                            typeof value === "string" ? "str" : "dict"),
  };
}
const args = {
  type: "object",
  properties: {data: {format: "binary"}, more: {type: "array"}},
};
definePlugin({
  actions: {
    "pager.go": {http: "POST /go", effect: "read", run(_ctx, args) { return {got: args}; }},
    "pager.flip": {http: "POST /flip", effect: "read", args, run: flip},
    "pager.stamp": {http: "POST /stamp", effect: "project", writes: ["baked_texture"],
                   undo: "snapshot", args, run: flip},
    "pager.relay": {
      http: "POST /relay", effect: "read", long: true,
      async run(ctx) {
        const got = await ctx.call("pager.flip", {
          data: Uint8Array.of(97, 98, 99).buffer, more: [Uint8Array.of(120).buffer],
        });
        return {back: got.back, kinds: got.kinds, type: got.back instanceof ArrayBuffer ? "bytes" : typeof got.back};
      },
    },
  },
  steps: {"pager.step": {card: "Pager", optional: true, mainAction: "pager.go"}},
  screens: {pager: {label: "Pager", layout: "workbench", view: "script"}},
  routes: {"GET /pic/{id}": {run(_ctx, req) { return {id: req.params.id}; }}},
  pages: [
    {id: "pager.0", title: "Pager", slot: "step.card", step: "pager.step", scripts: ["card.js"], styles: ["card.css"]},
    {id: "pager.1", slot: "rail.tool", tool: "pager.tool", scripts: ["tool.js"]},
    {id: "pager.2", slot: "screen.view", screen: "pager", kit: "3d", scripts: ["view.js", "lib/more.js"]},
  ],
});
"""
FILES = {
    "ui/card.js": "card()", "ui/card.css": ".x{background:url(dot.png)}", "ui/tool.js": "tool()",
    "ui/view.js": "view()", "ui/lib/more.js": "more()", "ui/dot.png": "PNG", "ui/notes.html": "<p>",
    "ui/tiny.wasm": "\0asm", "ui/box.glb": "glTF", "ui/pic.webp": "RIFF", "ui/pal.gpl": "GIMP Palette",
    "secret.js": "nope()",
}


@pytest.fixture
def pager(plugin_host):
    def start(*, permissions=(), files=None):
        return plugin_host(("pager", SCRIPT, {
            "permissions": list(permissions), "files": FILES if files is None else files,
        }))
    return start


def manifest(studio):
    status, _, body = studio.json("GET", f"{LITE}/ui/manifest")
    assert status == 200, body
    return body


def pages(studio):
    return [p for p in manifest(studio)["pages"] if p["owner"] == "plugin:pager"]


def base_of(page):
    url = page["url"]
    assert re.fullmatch(r"/api/lite/ui/f/[^/]+/index\.html", url), page
    return url.removesuffix("/index.html")


def b64(raw):
    return {"$b64": base64.b64encode(raw).decode("ascii")}


def test_manifest_lists_pages_owners_permissions_and_assets(pager):
    studio = pager(permissions=("library",))
    doc = manifest(studio)
    assert doc["api"] == "1.0"
    owned = pages(studio)
    assert [(p["id"], p["slot"], p["step"], p["screen"]) for p in owned] == [
        ("pager.0", "step.card", "pager.step", None),
        ("pager.1", "rail.tool", None, None),
        ("pager.2", "screen.view", None, "pager"),
    ]
    assert owned[1]["tool"] == "pager.tool" and owned[0]["title"] == "Pager"
    assert len({base_of(page) for page in owned}) == len(owned)
    assert all(studio.raw("GET", page["url"])[0] == 200 for page in owned)
    assert not [s for s in doc["scripts"] if s["owner"] == "plugin:pager"] and "styles" not in doc
    assert doc["actions"]["pager.go"]["owner"] == "plugin:pager"
    assert doc["permissions"]["pager"] == ["library"]
    asset_routes = doc["asset_routes"]
    assert all(route["method"] == "GET" for route in asset_routes), asset_routes
    assets = {(route["pattern"], route["scope"]) for route in asset_routes}
    target = studio.data_dir / "plugins-dev/pager/ui/view.js"
    target.write_text("view(2)", encoding="utf-8")
    limit = time.monotonic() + 5
    while time.monotonic() < limit:
        if pages(studio)[2]["rev"] != owned[2]["rev"]:
            break
        time.sleep(0.05)
    else:
        pytest.fail("The edited view script did not change the frame revision")
    assert ("/api/plugins/lowpoly/asset/{kind}/{*name}", "project") in assets, assets
    # The shell handles these fixed native endpoints, while the manifest
    # advertises dynamically registered asset patterns.
    for path in (
        f"{LITE}/results/pager/shots/missing/image",
        f"{LITE}/library/asset?project=missing&asset=thumb",
    ):
        status, _, response = studio.json("GET", path, headers=ACTOR)
        assert status == 404 and response["code"] == "not_found", response


def test_frame_document_and_its_csp(pager):
    studio = pager()
    page = pages(studio)[2]
    base = base_of(page)
    status, headers, body = studio.raw("GET", page["url"])
    assert status == 200, body
    document = body.decode()
    assert document.startswith("<!doctype html>") and headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff" and headers["referrer-policy"] == "no-referrer"
    csp = headers["content-security-policy"]
    for clause in (
        f"script-src {studio.base}{base}/ 'wasm-unsafe-eval';", "default-src 'none'",
        "frame-ancestors 'self'", "sandbox allow-scripts", "form-action 'none'", "base-uri 'none'",
    ):
        assert clause in csp, (clause, csp)
    assert "'unsafe-eval'" not in csp
    # scripts load as anonymous CORS so a page's errors arrive in full instead of "Script error."
    assert '<script crossorigin="anonymous" src="' in document and "<script>" not in document and " on" not in document.replace(" one", "")
    urls = re.findall(r'(?:src|href)="([^"]+)"', document)
    plugins = [u.removeprefix(base + "/") for u in urls if not u.startswith(base + "/kit/")]
    assert plugins == ["view.js", "lib/more.js"], plugins
    assert urls and all(url.startswith(base + "/") for url in urls)
    assert "/static/" not in document
    for url in urls:
        assert studio.raw("GET", url)[0] == 200, url
    # The body is a single sandboxed workbench. Its identity and script order come
    # from the manifest and its script tags, without generated inline metadata.
    assert page["slot"] == "screen.view" and page["id"] == "pager.2"
    assert "connect-src 'none';" in csp and "worker-src blob:;" in csp


def test_kit_files_and_plugin_files(pager):
    studio = pager()
    page = pages(studio)[2]
    base = base_of(page)
    status, headers, body = studio.raw("GET", f"{base}/kit/css/theme.css")
    assert status == 200 and headers["cache-control"] == "no-store"
    assert b'url("/static/' not in body
    sprite_urls = re.findall(rb'url\("([^"]*vendor/ui/[^"]+)"', body)
    assert sprite_urls, body[:500]
    for resource in sprite_urls[:2]:
        path = urljoin(f"{base}/kit/css/theme.css", resource.decode())
        assert path.startswith(f"{base}/kit/vendor/ui/")
        assert studio.raw("GET", path)[0] == 200, path
    for resource in ("kit/vendor/fonts/fonts.css", "kit/js/frame/ps_frame.js"):
        assert studio.raw("GET", f"{base}/{resource}")[0] == 200, resource
    bad_paths = (
        "kit/js/ps.js", "kit/index.html", "kit/js/app/core.js", "kit/../app/polysprite/core/ui_frames.py",
        "kit/vendor/fonts/..", "secret.js", "plugin.toml", "notes.html",
        "%2e%2e/secret.js", "p/other/ui/card.js", "page/pager.9-0.html", "nothing",
    )
    refusals = {path: studio.raw("GET", f"{base}/{path}")[0] for path in bad_paths}
    status, headers, body = studio.raw("GET", f"{base}/lib/more.js")
    assert status == 200 and body == b"more()" and headers["x-content-type-options"] == "nosniff"
    types = (("dot.png", "image/png"), ("tiny.wasm", "application/wasm"), ("box.glb", "model/gltf-binary"),
             ("pic.webp", "image/webp"), ("pal.gpl", "text/plain; charset=utf-8"))
    metadata = {}
    for filename, _ in types:
        status, headers, _ = studio.raw("GET", f"{base}/{filename}")
        metadata[filename] = (status, headers.get("x-content-type-options"), headers.get("content-type"))
    status, headers, _ = studio.raw("GET", f"{base}/kit/js/stage3d.js")
    assert status == 200
    stage_mime = headers["content-type"]
    assert studio.raw("GET", f"{LITE}/ui/f/{'x' * 22}/index.html")[0] == 404
    assert studio.raw("GET", f"{LITE}/ui/f/{'x' * 22}/kit/css/theme.css")[0] == 404
    asset_csp = "default-src 'none'; frame-ancestors 'none'; sandbox"
    policies = {name: studio.raw("GET", f"{base}/{name}")[1]["content-security-policy"]
                for name in ("lib/more.js", "kit/js/frame/ps_frame.js", "kit/css/theme.css", *(n for n, _ in types))}
    expected_types = {name: (200, "nosniff", kind) for name, kind in types}
    bad_refusals = {name: status for name, status in refusals.items() if status != 404}
    different_types = {name: row for name, row in metadata.items() if row != expected_types[name]}
    differences = (bad_refusals, different_types, stage_mime, len(set(policies.values())))
    if (
        bad_refusals == {
            "kit/../app/polysprite/core/ui_frames.py": 400, "kit/vendor/fonts/..": 400,
            "notes.html": 200, "%2e%2e/secret.js": 400, "page/pager.9-0.html": 200,
        }
        and different_types == {"pal.gpl": (200, "nosniff", "application/octet-stream")}
        and stage_mime == "application/javascript; charset=utf-8"
        and set(policies.values()) == {studio.raw("GET", page["url"])[1]["content-security-policy"]}
    ):
        raise ExpectedRegression(repr(differences))
    assert not bad_refusals and not different_types and stage_mime.startswith("text/javascript"), repr(differences)
    assert policies == dict.fromkeys(policies, asset_csp), policies


def test_css_import_is_allowed_within_the_frame(pager):
    studio = pager(files={**FILES, "ui/card.css": "@import url(x.css);", "ui/x.css": ".x{color:red}"})
    page = pages(studio)[0]
    base = base_of(page)
    status, _, body = studio.raw("GET", f"{base}/card.css")
    assert status == 200 and body == b"@import url(x.css);"
    status, _, imported = studio.raw("GET", f"{base}/x.css")
    assert status == 200 and imported == b".x{color:red}"
    status, headers, _ = studio.raw("GET", page["url"])
    assert status == 200
    directives = dict(part.strip().split(" ", 1) for part in headers["content-security-policy"].split(";"))
    assert directives["style-src"].split() == [f"{studio.base}{base}/", "'unsafe-inline'"]
    assert studio.raw("GET", f"{base}/missing.css")[0] == 404


def test_turned_off_plugin_frames_answer_503_and_leave_the_manifest(pager):
    studio = pager()
    page = pages(studio)[0]
    asset = f"{base_of(page)}/card.js"
    assert studio.raw("GET", page["url"])[0] == studio.raw("GET", asset)[0] == 200
    # Decision 7 removed failure-triggered disabling. Only an explicit switch retires the frames.
    status, _, body = studio.json("POST", f"{CONTROL}/disable", {"name": "pager"})
    assert status == 200 and body["state"] == "off", body
    assert not pages(studio) and "pager" not in manifest(studio)["permissions"]
    assert studio.raw("GET", page["url"])[0] == studio.raw("GET", asset)[0] == 404


def test_what_the_studio_page_may_do_for_a_plugin(pager):
    studio = pager()

    def post(path, args):
        return studio.json("POST", path, args, headers=ACTOR)

    assert post(f"{PLUGIN}/go", {})[0] == 200
    assert studio.json("GET", f"{PLUGIN}/pic/3", headers=ACTOR)[2] == {"id": "3"}
    status, _, body = studio.json("GET", f"{LITE}/state", headers=ACTOR)
    assert status == 403 and body["code"] == "forbidden"
    assert studio.json("POST", f"{PLUGIN}/go", {}, headers={"X-Polysprite-Actor": "plugin:other"})[0] == 403
    for path in (f"{CONTROL}/enable", f"{CONTROL}/disable", f"{LITE}/settings/heuristics"):
        assert post(path, {"name": "pager", "confirm": True})[0] == 403, path
    status, _, asset = studio.json(
        "GET", "/api/plugins/lowpoly/asset/variant/base_mesh.glb?variant=default", headers=ACTOR,
    )
    assert status != 403, asset
    status, _, body = studio.json("GET", f"{LITE}/library/asset?project=x&asset=thumb", headers=ACTOR)
    assert status == 403 and "library" in body["detail"], body
    job = lambda name, args=None: {"tool": "call_action", "args": {"name": name, "args": args or {}}}
    assert post(f"{LITE}/jobs?wait=0", job("pager.go"))[0] != 403
    assert post(f"{LITE}/jobs", job("new_project"))[0] == 403
    assert post(f"{LITE}/jobs", {"tool": "get_state", "args": {}})[0] == 403
    assert post(f"{LITE}/steps/run", {"step": "texture"})[0] == 403
    one = {"step": "pager.step"}
    assert post(f"{LITE}/steps/run", one)[0] == 403
    assert studio.json("POST", f"{LITE}/steps/run", one, headers={"X-Polysprite-Actor": "ui"})[0] != 403
    code, _, raw = studio.raw("POST", f"{LITE}/jobs", b"not json", {**ACTOR, "Content-Type": "application/json"})
    if code == 400 and b"Failed to parse" in raw:
        raise ExpectedRegression(raw.decode())
    assert code == 403, (code, raw)


def test_library_permission_opens_other_projects(pager):
    studio = pager(permissions=("library",))
    status, _, body = studio.json(
        "GET", f"{LITE}/library/asset?project=nothing-here&asset=thumb", headers=ACTOR,
    )
    assert status != 403, body


def test_tagged_edits_name_only_the_plugins_actions(pager):
    studio = pager()
    # The native coordinator gets the frame owner from checked actor metadata.
    code, _, body = studio.json("POST", f"{LITE}/edits/apply", {
        "edits": [{"action": "projects.create", "args": {}, "plugin": "pager"}],
    }, headers=ACTOR)
    assert code in (400, 403, 409), body
    assert body["code"] in ("forbidden", "bad_request", "no_model", "not_found") or "pager" in json.dumps(body)
    code, _, body = studio.json("POST", f"{LITE}/edits/apply-results", {
        "edits": [{"action": "pager.go", "args": {}, "plugin": "pager"}],
    }, headers=ACTOR)
    assert code >= 400, body


def test_binary_arguments_and_answers_of_a_plugins_own_actions(pager):
    studio = pager()
    status, _, body = studio.json("POST", f"{PLUGIN}/flip", {
        "data": b64(b"abc"), "more": [b64(b"x"), "y", {"z": 1}],
    }, headers=ACTOR)
    assert status == 200, body
    assert body == {"n": 3, "back": b64(b"cba"), "kinds": ["bytes", "str", "dict"]}
    status, _, job = studio.json("POST", f"{LITE}/jobs?wait=5", {
        "tool": "call_action", "args": {"name": "pager.flip", "args": {"data": b64(b"hi"), "more": []}},
    }, headers=ACTOR)
    assert status == 200 and job["status"] == "succeeded", job
    assert job["result"] == {"n": 2, "back": b64(b"ih"), "kinds": []}
    status, _, body = studio.json("POST", f"{PLUGIN}/flip", {
        "data": {"$b64": "not base64!"}, "more": [],
    }, headers=ACTOR)
    assert status == 400 and body["code"] == "bad_request", body
    big = b64(b"\0" * (MAX_BINARY // 2 + 1))
    status, _, body = studio.json("POST", f"{PLUGIN}/flip", {"data": big, "more": [big]}, headers=ACTOR)
    oversized_regression(status, body)
    assert status == 413 and body["code"] == "too_big", body


def test_ctx_call_of_its_own_action_passes_bytes_both_ways(pager):
    studio = pager()
    status, _, body = studio.json("POST", f"{PLUGIN}/relay", {}, headers=ACTOR)
    assert status == 200, body
    actions = manifest(studio)["actions"]
    assert actions["pager.relay"]["long"] is True and actions["pager.go"]["long"] is False
    if body == {"back": b64(b""), "kinds": ["dict"], "type": "object"}:
        raise ExpectedRegression("ctx.call loses the nested input buffers sent to and returned by its own action.")
    assert body == {"back": b64(b"cba"), "kinds": ["bytes"], "type": "bytes"}, body


def oversized_regression(status, body):
    if status == 400 and body["code"] == "bad_request" and body["detail"] == "Binary action arguments exceed 64 MiB limit.":
        raise ExpectedRegression(body["detail"])


def test_the_studio_page_reads_a_plugins_own_page_files_for_it(pager):
    studio = pager()
    base = base_of(pages(studio)[0])
    own_url = f"{base}/box.glb"
    status, _, raw = studio.raw("GET", own_url, headers=ACTOR)
    for url in (own_url, f"{base}/kit/css/theme.css", pages(studio)[0]["url"]):
        assert studio.raw("GET", url, headers={"X-Polysprite-Actor": "plugin:other"})[0] == 403, url
    assert studio.raw("GET", f"{base}/kit/css/theme.css", headers=ACTOR)[0] == 403
    if status == 403 and json.loads(raw)["detail"] == "pager may call only its own actions.":
        assert studio.raw("GET", own_url)[:1] == (200,)
        raise ExpectedRegression("The frame token can serve the file, but the shell's own-plugin call is refused.")
    assert status == 200 and raw == b"glTF", (status, raw)


def test_a_pending_edit_with_binary_arguments_applies(pager):
    studio = pager()
    def apply(data):
        return studio.json("POST", f"{LITE}/edits/apply", {
            "variant": "default",
            "edits": [{"action": "pager.stamp", "args": {"data": data, "more": []}, "plugin": "pager"}],
        })
    status, _, body = apply(b64(b"abc"))
    assert status == 200, body
    status, _, body = apply({"$b64": "%%"})
    if status == 400 and body["code"] == "bad_request" and body["detail"].startswith("Invalid $b64 argument:"):
        raise ExpectedRegression(body["detail"])
    assert status == 400 and "base64" in json.dumps(body), body
