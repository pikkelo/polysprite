"""The native application layer inside the real exe: dispatch, guard, reload and project writes."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import StudioServer  # noqa: E402

PROBE_SOURCE = r"""
definePlugin({
  actions: {
    "probe.say": {
      effect: "read", http: "GET /probe/say",
      run(ctx) { return {v: 1, plugin: ctx.me.name}; },
    },
    "probe.state": {
      effect: "read", http: "GET /probe/state",
      run(ctx) {
        return {variants: ctx.project.listVariants(), info: ctx.project.info(), data: ctx.project.ext()};
      },
    },
    "probe.change": {
      effect: "project", undo: "snapshot", http: "POST /probe/change",
      args: {type: "object", properties: {title: {type: "string"}}, additionalProperties: false},
      run(ctx, {title}) {
        ctx.project.setExt({title: title || "probe", mesh_stats: {tris: 42, probe: true}});
        return {read: ctx.project.ext()};
      },
    },
    "probe.loop": {
      effect: "project", undo: "keep", http: "POST /probe/session-loop",
      run(ctx) {
        let n = 0;
        for (let i = 0; i < 25; i++) {
          ctx.project.setExt({counter: i});
          if (ctx.project.ext().counter === i) n++;
        }
        return {n};
      },
    },
    "probe.blocked": {
      effect: "read", agent: "user only", http: "GET /probe/blocked",
      run() { return {blocked: false}; },
    },
  },
  routes: {
    "GET /probe/items/{item}": {
      effect: "read",
      run(ctx, req) { return {content_type: "text/plain; charset=utf-8", body: "item=" + decodeURIComponent(req.params.item)}; },
    },
  },
});
"""


class AppLayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def prepare(server):
            folder = server.data_dir / "plugins-dev" / "probe"
            folder.mkdir(parents=True)
            (folder / "plugin.toml").write_text(
                """api = "1"
name = "probe"
version = "1"
main = "plugin.js"
default = "on"
permissions = ["projects"]
""",
                encoding="utf-8",
            )
            cls.probe = folder / "plugin.js"
            cls.probe.write_text(PROBE_SOURCE, encoding="utf-8")

        cls.srv = StudioServer(build_fixtures=False, prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})
        cls.addClassCleanup(cls.srv.close)
        code, _, body = cls.srv.json("POST", "/api/lite/projects/create", {"kind": "character"})
        assert code == 200, body

    def state(self):
        code, _, body = self.srv.json("GET", "/api/lite/state")
        self.assertEqual(code, 200, body)
        return body

    def _events_until(self, predicate, action):
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=10)
        conn.request("GET", "/api/lite/events")
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertIn("text/event-stream", response.getheader("content-type", ""))
        events = []
        ready = threading.Event()

        def read():
            for raw in response:
                line = raw.decode().strip()
                if line.startswith("data:"):
                    event = json.loads(line[5:])
                    events.append(event)
                    if event["kind"] == "hello":
                        ready.set()
                    if predicate(event):
                        return

        reader = threading.Thread(target=read, daemon=True)
        try:
            reader.start()
            self.assertTrue(ready.wait(5), "event stream did not acknowledge subscription")
            result = action()
            reader.join(5)
            self.assertFalse(reader.is_alive(), events)
            return result, events
        finally:
            conn.close()

    def test_plugin_routes_answer_for_the_user_and_agent(self):
        code, headers, body = self.srv.json("GET", "/api/plugins/probe/probe/say")
        self.assertEqual(code, 200, body)
        self.assertEqual(body, {"v": 1, "plugin": "probe"})
        code, _, body = self.srv.json("GET", "/api/plugins/probe/probe/say", headers={"X-Polysprite-Actor": "agent"})
        self.assertEqual((code, body["plugin"]), (200, "probe"))
        self.assertEqual(self.srv.json("GET", "/api/studio/probe/say")[0], 404)

    def test_path_params_and_raw_routes(self):
        code, headers, data = self.srv.raw("GET", "/api/plugins/probe/probe/items/a%20b")
        self.assertEqual((code, data), (200, b"item=a b"))
        self.assertTrue(headers["content-type"].startswith("text/plain"))

    def test_project_action_refuses_a_stale_version(self):
        version = self.state()["version"]
        code, _, body = self.srv.json("POST", "/api/plugins/probe/probe/change", {"title": "matched", "if_version": version})
        self.assertEqual(code, 200, body)
        code, _, body = self.srv.json("POST", "/api/plugins/probe/probe/change", {"title": "stale", "if_version": version})
        self.assertEqual((code, body["code"]), (409, "stale"))
        self.assertEqual(self.srv.json("GET", "/api/plugins/probe/probe/state")[2]["data"]["title"], "matched")

    def test_in_process_changes_count_once(self):
        version = self.state()["version"]
        code, _, body = self.srv.json("POST", "/api/plugins/probe/probe/change", {})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.state()["version"], version + 1)

    def test_project_bridge_round_trip(self):
        code, _, body = self.srv.json("POST", "/api/plugins/probe/probe/change", {"title": "round trip"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["read"]["mesh_stats"], {"tris": 42, "probe": True})
        project = self.state()["project"]
        self.assertIn(project["active_variant"], project["variants"])
        self.assertEqual(project["kind"], "character")
        self.assertEqual(project["ext"]["probe"], body["read"])
        self.assertTrue((self.srv.projects_dir / project["path"] / "project.json").is_file())
        code, _, err = self.srv.json("POST", "/api/plugins/probe/probe/change", {"max_facez": 1})
        self.assertEqual((code, err["code"]), (400, "bad_request"))

    def test_undo_clears_a_project_edit(self):
        original = self.srv.json("GET", "/api/plugins/probe/probe/state")[2]["data"]
        code, headers, body = self.srv.json("POST", "/api/plugins/probe/probe/change", {"title": "undo this edit"})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.srv.json("POST", "/api/lite/undo", {})[0], 200)
        self.assertEqual(self.srv.json("GET", "/api/plugins/probe/probe/state")[2]["data"], original)
        self.assertEqual(self.srv.json("POST", "/api/studio/undo", {})[0], 404)

    def test_project_writes_racing_actions(self):
        with ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(self.srv.json, "POST", "/api/plugins/probe/probe/session-loop", {}) for _ in range(3)]
            for _ in range(20):
                futures.append(pool.submit(self.srv.json, "POST", "/api/plugins/probe/probe/change", {}))
                futures.append(pool.submit(self.srv.json, "GET", "/api/lite/state"))
            done, pending = wait(futures, timeout=60)
        self.assertFalse(pending, "requests hung between the plugin bridge and the kernel")
        for future in done:
            code, _, body = future.result()
            self.assertEqual(code, 200, body)
            if "n" in body:
                self.assertEqual(body["n"], 25)

    def test_state_route_is_kernel_owned(self):
        code, headers, body = self.srv.json("GET", "/api/lite/state")
        self.assertEqual(code, 200)
        self.assertIn("variants", body["project"])
        code, _, _ = self.srv.json("GET", "/api/plugins/probe/probe/blocked", headers={"X-Polysprite-Actor": "agent"})
        self.assertEqual(code, 403)

    def test_reload_on_save_and_a_broken_edit(self):
        try:
            self.probe.write_text(PROBE_SOURCE.replace("v: 1", "v: 2"), encoding="utf-8")
            deadline = time.monotonic() + 5
            body = {}
            while time.monotonic() < deadline:
                body = self.srv.json("GET", "/api/plugins/probe/probe/say")[2]
                if body.get("v") == 2:
                    break
                time.sleep(0.05)
            self.assertEqual(body.get("v"), 2)
            self.probe.write_text("definePlugin({broken(:", encoding="utf-8")
            deadline = time.monotonic() + 5
            probe_info = {}
            while time.monotonic() < deadline:
                _, _, plist = self.srv.json("GET", "/api/lite/plugins")
                probe_info = next((p for p in plist.get("plugins", []) if p.get("name") == "probe"), {})
                if probe_info.get("problem"):
                    break
                time.sleep(0.05)
            self.assertTrue(probe_info.get("problem"), probe_info)
            self.assertEqual(self.srv.json("GET", "/api/plugins/probe/probe/say")[0], 200)
            self.assertEqual(self.srv.json("GET", "/api/lite/settings/heuristics")[0], 200)
        finally:
            self.probe.write_text(PROBE_SOURCE, encoding="utf-8")
            time.sleep(1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
