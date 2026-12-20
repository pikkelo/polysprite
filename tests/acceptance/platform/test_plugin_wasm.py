"""API 1 Wasm checks on the native host."""

from regressions import ExpectedRegression
from test_plugin_ctx_gpu import request
from test_plugin_ctx_storage import b64, brokers, refused
from test_plugins_lifecycle import manifest, upload


def test_wasm_bundle_policy_and_hash_invalidation(brokers):
    data = b"\x00asm\x01\x00\x00\x00"
    for broker in ("own", "exports"):
        error = refused(brokers, broker, "write", "compute.wasm", b64(data))
        assert "wasm" in error["detail"].casefold(), error
    files = {
        "plugin.toml": manifest("wasm-bundle"),
        "plugin.js": "definePlugin({});",
        "compute/example.wasm": data,
    }
    status, _, raw = upload(brokers, files)
    assert status == 200, raw
    installed = brokers.data_dir / "plugins/wasm-bundle/compute/example.wasm"
    assert installed.read_bytes() == data


def test_raw_wasm_globals_hidden_and_path_traversal_refused(plugin_host):
    script = """
definePlugin({actions: {"wasm_guard.check": {
  http: "POST /check", effect: "read",
  run(ctx) {
    function failure(name) {
      try { ctx.wasm.load(name); return ""; } catch (error) { return error.message; }
    }
    return {
      globals: ["__wasmCompile", "__wasmCall", "__wasmHas", "__wasmDrop"].map(key => typeof globalThis[key]),
      badExt: failure("plugin.js"),
      badPath: failure("../escape.wasm"),
    };
  },
}}});
"""
    studio = plugin_host(("wasm-guard", script, {}))
    answer = request(studio, "POST", "/api/plugins/wasm-guard/check", {})
    assert answer["globals"] == ["undefined"] * 4
    if answer["badExt"] == "WASM module 'plugin.js' not found in plugin." and answer["badPath"] == "WASM module '../escape.wasm' not found in plugin.":
        raise ExpectedRegression("Wasm filenames are refused but get missing-module errors rather than extension or filename diagnostics.")
    assert ".wasm" in answer["badExt"]
    assert "isn't a file name" in answer["badPath"]
