"""Check callback scope with a real project, hook, and exporter."""

from stand_in_worker import StandInWorker
from test_plugin_ctx_gpu import request


SCRIPT = """
const encoder = new TextEncoder();
const decoder = new TextDecoder();
function scope(ctx) {
  const before = ctx.project.activeVariant();
  const hadFile = ctx.variantData(before).exists("a.txt");
  const own = ctx.me.data.exists("peer.json") ? ctx.me.data.readJson("peer.json") : null;
  let data = "allowed", file = "allowed", privateWrite = "allowed";
  try { ctx.project.setData({callback_write: true}); } catch (error) { data = error.code; }
  try { ctx.variantData(before).writeText("a.txt", "x"); } catch (error) { file = error.code; }
  try { ctx.me.data.writeText("own.txt", "owned"); } catch (error) { privateWrite = error.code; }
  return {before, hadFile, data, file, own, privateWrite};
}
definePlugin({
  stages: {"callback.scope": {}, "callback.ops": {}},
  actions: {
    "callback.read": {http: "POST /hook-read", effect: "read", run(ctx) { return ctx.runHooks("callback.scope", {}); }},
    "callback.write": {http: "POST /hook-write", effect: "project", undo: "snapshot",
      run(ctx) { return ctx.runHooks("callback.scope", {}); }},
    "callback.export": {http: "POST /export", effect: "read", async run(ctx) {
      const files = await ctx.exporters.run("callback.scope", {kind: "final", glb: encoder.encode("glTFfixture")});
      return JSON.parse(decoder.decode(files["scope.txt"]));
    }},
    "callback.ops": {http: "POST /hook-ops", effect: "read", run(ctx) { return ctx.runHooks("callback.ops", {}); }},
  },
  hooks: [
    {stage: "callback.scope", run(ctx) { return scope(ctx); }},
    {stage: "callback.ops", async run(ctx) {
      let identity = "allowed";
      try { await ctx.call("handoff.identity", {character_name: "Blocked"}); } catch (error) { identity = error.code; }
      return {identity, active: ctx.project.activeVariant()};
    }},
  ],
  exporters: {"callback.scope": {label: "Callback scope", ext: "txt", accepts: ["final"],
    run(ctx) { return {"scope.txt": encoder.encode(JSON.stringify(scope(ctx)))}; }}},
});
"""


def test_hooks_exporters_and_checks_only_read_when_their_caller_reads(plugin_host):
    studio = plugin_host(("callback", SCRIPT, {"permissions": ["projects", "exports"]}))
    route = "/api/plugins/callback"
    state = "/api/lite/state"
    before = request(studio, "GET", state)["project"]
    peer = studio.data_dir / "plugin-data/other/peer.json"
    peer.parent.mkdir(parents=True)
    peer.write_text('{"value":"isolated"}', encoding="utf-8")
    expected = {"before": "default", "hadFile": False, "data": "forbidden", "file": "forbidden",
                "own": None, "privateWrite": "forbidden"}
    for endpoint in ("hook-read", "export"):
        assert request(studio, "POST", f"{route}/{endpoint}", {}) == expected
        assert request(studio, "GET", state)["project"] == before
    assert request(studio, "POST", f"{route}/hook-ops", {}) == {"identity": "forbidden", "active": "default"}
    result = request(studio, "POST", f"{route}/hook-write", {})
    assert result == {**expected, "data": "allowed", "file": "allowed", "privateWrite": "allowed"}
    project = request(studio, "GET", state)["project"]
    saved = studio.projects_dir / project["path"] / "variants/default/callback/a.txt"
    assert project["data"]["callback_write"] is True and saved.read_bytes() == b"x"
    assert (studio.data_dir / "plugin-data/callback/own.txt").read_bytes() == b"owned"
    request(studio, "POST", "/api/lite/undo", {})
    assert request(studio, "GET", state)["project"]["data"] == before["data"]
    assert not saved.exists()


def test_callback_worker_access_follows_permissions_and_handoff_follows_effect(plugin_host):
    class Worker(StandInWorker):
        def _answer_inner(self, endpoint, body):
            if endpoint == "/anima/generate":
                return 200, {"ok": True, "probe_seed": body["seed"]}
            return super()._answer_inner(endpoint, body)

    program = """
const encoder = new TextEncoder();
const decoder = new TextDecoder();
async function probe(ctx, seed) {
  let handoff = "allowed", gpu = "forbidden";
  try { await ctx.call("handoff.identity", {character_name: "Callback"}); } catch (error) { handoff = error.code; }
  try { gpu = (await ctx.gpu.call("/anima/generate", {seed})).probe_seed; } catch (error) { gpu = error.code; }
  return {gpu, handoff};
}
definePlugin({
  stages: {"callback.check": {}},
  actions: {
    "callback.hook": {http: "POST /hook", effect: "read", run(ctx) { return ctx.runHooks("callback.check", {}); }},
    "callback.export": {http: "POST /export", effect: "read", async run(ctx) {
      const files = await ctx.exporters.run("callback.check", {kind: "final", glb: encoder.encode("glTFfixture")});
      return JSON.parse(decoder.decode(files["scope.txt"]));
    }},
  },
  hooks: [{stage: "callback.check", run(ctx) { return probe(ctx, 71); }}],
  exporters: {"callback.check": {label: "Callback check", ext: "txt", accepts: ["final"],
    async run(ctx) { return {"scope.txt": encoder.encode(JSON.stringify(await probe(ctx, 72)))}; }}},
});
"""
    worker = Worker()
    studio = plugin_host(("callback", program, {"permissions": ["projects", "exports", "gpu"]}), worker=worker)
    state = "/api/lite/state"
    before = request(studio, "GET", state)["project"]
    for name, seed in (("hook", 71), ("export", 72)):
        assert request(studio, "POST", f"/api/plugins/callback/{name}", {}) == {"gpu": seed, "handoff": "forbidden"}
    assert request(studio, "GET", state)["project"] == before
