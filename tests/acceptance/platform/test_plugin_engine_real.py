"""The pinned Hello JS interface on a real API 1 QuickJS engine."""

import json

from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request

LIB = "export function twice(n) { return n * 2; }\n"
HOME = "/api/plugins/hello-js"
PLUGINS = "/api/lite/plugins"
SCRIPT = """
import {twice} from "./lib/util.js";
const encoder = new TextEncoder();
definePlugin({
  actions: {
    "hello_js.greet": {title: "Greet", http: "POST /greet", effect: "read",
      args: {type: "object", additionalProperties: false, properties: {
        name: {type: "string", default: "you"}, times: {type: "integer", default: 1},
      }},
      run(ctx, args) {
        const {greeting, loud} = ctx.me.settings();
        return {text: greeting + " " + args.name + (loud ? "!" : ""), twice: twice(args.times)};
      }},
    "hello_js.globals": {http: "POST /globals", effect: "read", run(ctx) {
      return {host: typeof __host, hostAsync: typeof __hostAsync, ActionError: typeof ActionError,
        cancelled: ctx.cancelled(), me: ctx.me.name};
    }},
    "hello_js.bytes": {http: "POST /bytes", effect: "global", run(ctx) {
      ctx.me.data.write("blob.bin", Uint8Array.of(1, 2, 3, 250));
      ctx.me.data.writeJson("cfg/opts.json", {a: 1});
      const back = new Uint8Array(ctx.me.data.read("blob.bin"));
      return {sum: back.reduce((a, b) => a + b, 0), files: ctx.me.data.list(), opts: ctx.me.data.readJson("cfg/opts.json")};
    }},
    "hello_js.pixels": {http: "POST /pixels", effect: "read", async run(ctx) {
      const {path, active_variant: id} = ctx.project.info();
      const asset = `variant:${id}/lowpoly/tpose.png`;
      const image = await ctx.library.readAssetBlob(path, asset);
      const pixels = ctx.kernels.image_decode_rgba_nd({image});
      const bytes = new Uint8Array(pixels.data);
      return {...pixels.$nd, typed: bytes instanceof Uint8Array, sum: bytes.reduce((a, b) => a + b, 0), asset};
    }},
    "hello_js.shoot": {title: "Shoot", http: "POST /shoot", effect: "project", undo: "snapshot", run(ctx) {
      const tensor = ctx.nd("uint8", [2, 3, 4], new Uint8Array(24).fill(200));
      const image = ctx.kernels.image_encode_rgba_nd({tensor}).blob;
      const item = ctx.results("shots").add(image, {label: "Shot"});
      return {width: item.width, height: item.height, listed: ctx.results("shots").list().length};
    }},
    "hello_js.fail": {http: "POST /fail", effect: "read", run() {
      throw new ActionError("Pick a part first.", {code: "not_found", field: "part", fix: {tool: "x"}});
    }},
    "hello_js.bug": {http: "POST /bug", effect: "read", run() { return null.x; }},
    "hello_js.remember": {http: "POST /remember", effect: "project", undo: "snapshot", run(ctx, {note}) {
      return {meta: ctx.project.setExt({note})};
    }},
    "hello_js.grab": {http: "POST /grab", effect: "project", undo: "snapshot", run(ctx) {
      ctx.project.setData({prompt: "mine now"});
      return {prompt: ctx.project.data().prompt};
    }},
    "hello_js.peek": {http: "POST /peek", effect: "read", async run(ctx) {
      let refused;
      try { await ctx.call("project.delete", {}); } catch (error) { refused = error.code; }
      return {own: await ctx.call("hello_js.greet", {name: "Kat"}), refused, cancelled: ctx.cancelled()};
    }},
    "hello_js.exports": {http: "POST /exports", effect: "read", async run(ctx) {
      const files = await ctx.runHooks("export.files", {"a.txt": encoder.encode("x")});
      const result = await ctx.exporters.run("hello_js.txt", {kind: "final", glb: encoder.encode("glTF1234"),
        rig: null, atlas: ctx.nd("uint8", [2, 2, 4], new Uint8Array(16))}, {shout: true});
      const decoder = new TextDecoder();
      return {files: Object.fromEntries(Object.entries(files).map(([name, data]) => [name, decoder.decode(data)])),
        exported: decoder.decode(result["report.txt"])};
    }},
  },
  routes: {
    "GET /thumb/{id}": {effect: "read", run(ctx, req) { return {status: 200, contentType: "image/png",
      body: encoder.encode("PNG:" + req.params.id), headers: {"cache-control": "no-store", "set-cookie": "x"}}; }},
    "POST /echo": {effect: "read", run(ctx, req) { return {length: req.bodyBytes.byteLength, type: req.headers["content-type"]}; }},
  },
  hooks: [{stage: "export.files", run(ctx, files) {
    return {...files, "hello.txt": encoder.encode("hello " + Object.keys(files).length)};
  }}],
  artifacts: {"hello_js.mark": {label: "Mark", present(ctx) { return ctx.project.ext().ready === true; }}},
  steps: {"hello_js.step": {card: "Hello", produces: ["hello_js.mark"], optional: true,
    done(ctx, variant) { return variant === "default"; }}},
  exporters: {"hello_js.txt": {label: "Hello text", ext: "txt", accepts: ["final"],
    options: {type: "object", properties: {shout: {type: "boolean", default: false}}},
    run(ctx, model, options) {
      return {"report.txt": encoder.encode(model.kind + " " + model.glb.byteLength + " " + options.shout)};
    }}},
  screens: {hello: {label: "Hello", results: {name: "shots", label: "Shots"}}},
  pages: [{id: "hello", slot: "screen.view", screen: "hello", scripts: ["view.js"]}],
});
"""
MANIFEST = '''title = "Hello JS"
kinds = ["character", "prop"]
[settings.greeting]
label = "Greeting"
type = "text"
default = "Hello"
[settings.loud]
label = "Loud"
type = "bool"
default = false
'''


def hello(plugin_host, *extras, enabled=True):
    studio = plugin_host(("hello-js", SCRIPT, {
        "permissions": ["exports", "projects", "library"], "manifest": MANIFEST,
        "files": {"lib/util.js": LIB, "ui/view.js": "window.ps.state.get();"},
    }), *extras, enabled=enabled)
    if enabled:
        request(studio, "POST", f"{PLUGINS}/settings", {"name": "hello-js", "key": "loud", "value": False})
    return studio


def test_actions_settings_and_routes(plugin_host):
    studio = hello(plugin_host)
    assert request(studio, "POST", f"{HOME}/greet", {"name": "Kat", "times": 4}) == {"text": "Hello Kat", "twice": 8}
    assert request(studio, "POST", f"{HOME}/greet", {}) == {"text": "Hello you", "twice": 2}
    unknown = request(studio, "POST", f"{HOME}/greet", {"nmae": "x"}, status=400)
    assert unknown["code"] == "bad_request" and "nmae" in unknown["detail"]
    request(studio, "POST", f"{PLUGINS}/settings", {"name": "hello-js", "key": "loud", "value": True})
    assert request(studio, "POST", f"{HOME}/greet", {"name": "Kat"})["text"] == "Hello Kat!"
    assert request(studio, "POST", f"{HOME}/globals", {}) == {
        "host": "undefined", "hostAsync": "undefined", "ActionError": "function", "me": "hello-js", "cancelled": False,
    }
    code, headers, raw = studio.raw("GET", f"{HOME}/thumb/7")
    assert (code, raw) == (200, b"PNG:7") and headers["cache-control"] == "no-store"
    assert "set-cookie" not in headers and headers["x-content-type-options"] == "nosniff"
    code, _, raw = studio.raw("POST", f"{HOME}/echo", b"\x00\x01\x02", {"Content-Type": "application/octet-stream"})
    assert code == 200 and json.loads(raw) == {"length": 3, "type": "application/octet-stream"}


def test_buffers_and_pixels_both_ways(plugin_host):
    studio = hello(plugin_host)
    assert request(studio, "POST", f"{HOME}/bytes", {}) == {
        "sum": 256, "files": ["blob.bin", "cfg/opts.json"], "opts": {"a": 1},
    }
    assert (studio.data_dir / "plugin-data/hello-js/blob.bin").read_bytes() == bytes([1, 2, 3, 250])
    project = request(studio, "GET", "/api/lite/state")["project"]
    path = studio.projects_dir / project["path"] / "variants/default/lowpoly/tpose.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (2, 3), (0, 0, 0, 255))
    image.putpixel((0, 0), (7, 0, 0, 255))
    image.save(path)
    assert request(studio, "POST", f"{HOME}/pixels", {}) == {
        "dtype": "uint8", "shape": [3, 2, 4], "typed": True, "sum": 7 + 6 * 255,
        "asset": "variant:default/lowpoly/tpose.png",
    }
    assert request(studio, "POST", f"{HOME}/shoot", {}) == {"width": 3, "height": 2, "listed": 1}


def test_thrown_action_error_and_a_bug(plugin_host):
    studio = hello(plugin_host)
    problem = request(studio, "POST", f"{HOME}/fail", {}, status=404)
    assert (problem["detail"], problem["code"], problem["field"]) == ("Pick a part first.", "not_found", "part")
    assert "fix" not in problem
    app = Client(studio)
    assert app.info("hello-js")["state"] == "on"
    code, _, problem = studio.json("POST", f"{HOME}/bug", {})
    assert code >= 400 and "TypeError" in problem["detail"], problem
    assert app.info("hello-js")["state"] == "on"
    assert request(studio, "POST", f"{HOME}/greet", {}) == {"text": "Hello you", "twice": 2}


def test_predicates_hooks_and_exporters(plugin_host):
    studio = hello(plugin_host)
    steps = request(studio, "GET", "/api/lite/steps/status")["steps"]
    assert next(row for row in steps if row["id"] == "hello_js.step")["done"] is True
    result = request(studio, "POST", f"{HOME}/exports", {})
    assert result["files"]["a.txt"] == "x" and result["files"]["hello.txt"] == "hello 1"
    assert result["exported"] == "final 8 true"
    assert Client(studio).info("hello-js")["state"] == "on"


def test_relative_imports_and_reserved_files(plugin_host):
    studio = hello(plugin_host)
    assert request(studio, "POST", f"{HOME}/greet", {"times": 5})["twice"] == 10
    endpoint = f"{PLUGINS}/enable"
    args = {"name": "hello-js"}
    request(studio, "POST", f"{PLUGINS}/disable", args)
    folder = studio.data_dir / "plugins-dev/hello-js"
    reserved = folder / "__ps/runtime.js"
    reserved.parent.mkdir()
    reserved.write_text("export const unused = true;\n", encoding="utf-8")
    status, _, error = studio.json("POST", endpoint, args)
    assert status == 400 and "__ps/" in error["detail"], error
    reserved.unlink()
    reserved.parent.rmdir()
    (folder / "plugin.js").write_text('import "../outside.js";\n', encoding="utf-8")
    status, _, error = studio.json("POST", endpoint, args)
    assert status == 400 and "outside.js" in error["detail"], error
    assert studio.json("POST", f"{HOME}/greet", {})[0] == 404
