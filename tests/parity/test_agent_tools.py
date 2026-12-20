"""HTTP and stdio MCP acceptance tests for the Studio plugin and the native job manager."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import ROOT, StudioServer  # noqa: E402

PROBE: Path
PROBE_SRC = r'''
definePlugin({actions: {
  "probe.agent_hello": {
    doc: "Say hello (version 1).", effect: "read",
    run(ctx) { return {plugin: ctx.me.name, state: ctx.project.listVariants().includes("default")}; },
  },
  "probe.agent_slow": {
    effect: "project", undo: "keep", long: true,
    run(ctx) {
      for (let i = 1; i <= 4; i++) {
        const until = Date.now() + 400;
        while (Date.now() < until && !ctx.cancelled()) {}
        ctx.progress(i / 5, "part " + i);
      }
      ctx.project.setExt({parts: 4});
      return {parts: 4};
    },
  },
  "probe.pick": {
    effect: "project", undo: "snapshot",
    args: {type: "object", properties: {variant: {type: "string"}}, required: ["variant"], additionalProperties: false},
    run(ctx, {variant}) {
      if (!ctx.project.listVariants().includes(variant)) throw new ActionError("Variant is required.", {code: "bad_request"});
      ctx.project.setExt({picked: variant});
      return {variant};
    },
  },
},});
'''
SHAPE = {"detail", "code", "retryable", "state_changed"}


class McpClient:
    """`polysprite.exe --mcp` over stdio: requests by id, notifications in order."""

    def __init__(self, exe, args=(), env=None):
        self.proc = subprocess.Popen([str(exe), "--mcp", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, cwd=str(ROOT), env=env)
        self.replies: dict = {}
        self.notes: list = []
        self.next_id = 100
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            msg = json.loads(line)
            if "id" in msg and "method" not in msg:
                self.replies[msg["id"]] = msg
            else:
                self.notes.append(msg)

    def rpc(self, method, params=None, timeout=30, notify=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            self.next_id += 1
            msg["id"] = i = self.next_id
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        if notify:
            return None
        t0 = time.time()
        while i not in self.replies and time.time() - t0 < timeout:
            time.sleep(0.02)
        if i not in self.replies:
            raise AssertionError(f"no reply to {method}")
        return self.replies[i]

    def call(self, name, arguments=None, timeout=60, **params):
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}, **params}, timeout)["result"]

    def wait_note(self, pred, timeout=10.0, since=0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            for n in self.notes[since:]:
                if pred(n):
                    return n
            time.sleep(0.05)
        return None

    def init(self, protocol="2025-06-18"):
        return self.rpc("initialize", {"protocolVersion": protocol, "capabilities": {},
                                       "clientInfo": {"name": "test", "version": "0"}})["result"]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(10)
        except Exception:
            self.proc.kill()
        self.proc.stdout.close()


class AgentToolsTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        global PROBE
        def prepare(server):
            global PROBE
            folder = server.data_dir / "plugins-dev" / "probe"
            folder.mkdir(parents=True)
            (folder / "plugin.toml").write_text(
                'api = "1"\nname = "probe"\nversion = "1"\nmain = "plugin.js"\ndefault = "on"\n',
                encoding="utf-8",
            )
            PROBE = folder / "plugin.js"
            PROBE.write_text(PROBE_SRC, encoding="utf-8")

        cls.srv = StudioServer(build_fixtures=False, prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})
        cls.addClassCleanup(cls.srv.close)
        code, _, body = cls.srv.json("GET", "/api/lite/tools")
        assert code == 200 and "get_state" in {row["name"] for row in body["tools"]}, body
        code, _, body = cls.srv.json("POST", "/api/lite/projects/create", {"kind": "character"})
        assert code == 200, body

    # -- helpers ---------------------------------------------------------------------------------

    def submit(self, tool, args=None):
        return self.srv.json("POST", "/api/lite/jobs", {"tool": tool, "args": args or {}},
                             headers={"X-Polysprite-Actor": "agent"})

    def run_tool(self, tool, args=None, wait=20):
        code, _, job = self.submit(tool, args)
        self.assertEqual(code, 200, job)
        if job["status"] not in ("succeeded", "failed", "cancelled", "interrupted"):
            code, _, job = self.srv.json("GET", f"/api/lite/jobs/{job['job_id']}?wait={wait}")
            self.assertEqual(code, 200, job)
        return job

    def version(self):
        return self.run_tool("get_state")["result"]["version"]

    # -- tests -----------------------------------------------------------------------------------

    def test_catalogue(self):
        code, _, cat = self.srv.json("GET", "/api/lite/tools")
        names = {t["name"] for t in cat["tools"]}
        self.assertEqual(cat["count"], len(cat["tools"]))
        self.assertTrue({"get_state", "new_project", "render_preview"} <= names)
        self.assertTrue({"list_projects", "find_tools", "describe_action", "call_action"} <= names)
        self.assertFalse([n for n in names if n.startswith("rust_")])
        self.assertGreaterEqual(cat["actions"], 150)
        for action in ("set_detail_regions", "recolor_hidden_areas", "apply_suggested_cuts", "mesh.save_edits"):
            self.assertEqual(self.srv.json("GET", f"/api/lite/tools/{action}")[0], 200, action)
        self.assertEqual(self.srv.json("GET", "/api/lite/tools/get_state")[2]["name"], "get_state")
        self.assertEqual(self.srv.json("GET", "/api/lite/tools/no_such_tool")[0], 404)

    def test_palette_choices_resolve_by_id(self):
        result = self.run_tool("get_palette")["result"]
        self.assertIn("source", result["concept_palette"])
        choices = result["choices"]["classic"]
        self.assertTrue(choices and all(set(item) == {"id", "name"} for item in choices))
        self.assertIn("palette.get", result["hint"])
        job = self.run_tool("call_action", {"name": "palette.get", "args": {
            "kind": "classic", "id": choices[0]["id"]}})
        self.assertTrue(job["result"]["palette"]["ramps"], job)

    def test_find_and_call(self):
        found = self.run_tool("find_tools", {"task": "GPU memory info"})
        self.assertEqual(found["status"], "succeeded", found)
        self.assertEqual(found["result"]["tools"][0]["name"], "gpu_memory")
        d = self.run_tool("describe_action", {"name": "gpu_memory"})["result"]
        self.assertEqual(d["action"], "gpu_memory")
        self.assertEqual(d["source"], "plugin:studio")
        self.assertFalse(d["mutates"])
        self.assertNotIn("rust_route", d)
        job = self.run_tool("call_action", {"name": "gpu_memory", "args": {}})
        self.assertEqual((job["status"], job["tool"]), ("succeeded", "gpu_memory"), job)
        self.assertIn("vram", job["result"])

    def test_a_change_through_call_action_moves_the_version(self):
        v0 = self.version()
        job = self.run_tool("call_action", {"name": "probe_pick",
                                            "args": {"variant": "default", "if_version": v0}})
        self.assertEqual(job["status"], "succeeded", job)
        self.assertGreater(self.version(), v0, "the project job committed through the kernel")
        code, _, failed = self.submit("call_action", {"name": "probe_pick", "args": {"variant": "default", "if_version": v0}})
        self.assertEqual((code, failed["code"]), (409, "stale"), failed)
        self.assertTrue(SHAPE <= set(failed))

    def test_application_actions_through_jobs(self):
        job = self.run_tool("list_projects")
        self.assertEqual(job["status"], "succeeded", job)
        self.assertTrue(job["job_id"])
        st = self.run_tool("get_state")
        self.assertIsInstance(st["result"]["version"], int)
        listing = self.srv.json("GET", "/api/lite/jobs?limit=50")[2]["jobs"]
        ids = [j["job_id"] for j in listing]
        self.assertIn(job["job_id"], ids)
        self.assertEqual(self.srv.json("GET", "/api/lite/jobs/no_such_job_999")[0], 404)
        self.assertEqual(self.srv.json("POST", "/api/lite/jobs/no_such_job_999/cancel", {})[0], 404)
        code, _, j = self.srv.json("POST", "/api/lite/tools/get_state?wait=10", {})
        self.assertEqual((code, j["status"]), (200, "succeeded"), j)

    def test_a_plugin_action_as_a_tool(self):
        job = self.run_tool("call_action", {"name": "probe_agent_hello"})
        self.assertEqual(job["result"], {"plugin": "probe", "state": True})
        listing = self.srv.json("GET", "/api/lite/jobs?limit=50")[2]["jobs"]
        self.assertIn(job["job_id"], [j["job_id"] for j in listing])

    def test_the_error_shape(self):
        job = self.run_tool("call_action", {"name": "probe_pick", "args": {"variant": "no-such-variant"}})
        self.assertEqual(job["status"], "failed", job)
        self.assertTrue(SHAPE <= set(job["error"]), job["error"])
        code, _, err = self.submit("call_action", {"name": "probe_pick", "args": {"typo": []}})
        self.assertEqual((code, err["code"]), (400, "bad_request"))
        code, _, err = self.submit("no_such_tool")
        self.assertEqual((code, err["code"]), (404, "not_found"))
        self.assertIn(self.srv.raw("POST", "/api/lite/jobs", b"{not json", {"Content-Type": "application/json"})[0],
                      (400, 415, 422))
        job = self.run_tool("new_project", {"kind": "spaceship"})
        self.assertEqual(job["status"], "failed", job)
        self.assertEqual(job["error"]["code"], "bad_request", job["error"])
        self.assertTrue(SHAPE <= set(job["error"]), job["error"])

    def test_reload_changes_the_catalogue_version(self):
        v0 = self.srv.json("GET", "/api/lite/tools")[2]["version"]
        try:
            PROBE.write_text(PROBE_SRC.replace("(version 1)", "(version 2)"), encoding="utf-8")
            t0, v1 = time.perf_counter(), v0
            while time.perf_counter() - t0 < 5 and v1 == v0:
                time.sleep(0.1)
                code, _, cat = self.srv.json("GET", "/api/lite/tools")
                self.assertIn("version", cat, (code, str(cat)[:400]))
                v1 = cat["version"]
            self.assertNotEqual(v1, v0)
            d = self.run_tool("describe_action", {"name": "probe_agent_hello"})["result"]
            self.assertIn("version 2", d["description"])
        finally:
            PROBE.write_text(PROBE_SRC, encoding="utf-8")
            time.sleep(1.0)

    def mcp(self, *args, port_file=False):
        """An MCP proxy on this server: told its URL, or finding it from the port file."""
        env = {k: v for k, v in os.environ.items() if k != "POLYSPRITE_URL"}
        if port_file:
            env["POLYSPRITE_DATA_DIR"] = str(self.srv.data_dir)
            return McpClient(self.srv.exe, ("--max-wait", "20", *args), env)
        return McpClient(self.srv.exe, ("--url", self.srv.base, "--max-wait", "20", *args), env)

    def test_mcp_proxy_on_top(self):
        """`polysprite.exe --mcp` stdio proxy against this server."""
        m = self.mcp()
        try:
            init = m.init()
            self.assertIn("tools", init["capabilities"])
            for word in ("find_tools", "call_action", "if_version"):
                self.assertIn(word, init["instructions"])
            tools = m.rpc("tools/list")["result"]["tools"]
            names = {t["name"] for t in tools}
            self.assertTrue({"find_tools", "call_action", "get_state", "wait_job"} <= names)
            for name in ("wait_job", "cancel_job"):
                res = m.call(name)
                self.assertTrue(res["isError"], res)
                self.assertIn("job_id", res["content"][0]["text"])
            by_name = {t["name"]: t for t in tools}
            self.assertEqual(by_name["find_tools"]["outputSchema"]["type"], "object")
            res = m.call("find_tools", {"task": "GPU memory"})
            self.assertFalse(res["isError"], res)
            self.assertIn("gpu_memory", res["content"][0]["text"])
            self.assertIn("gpu_memory", [t["name"] for t in res["structuredContent"]["tools"]])
            res = m.call("call_action", {"name": "gpu_memory", "args": {}})
            self.assertFalse(res["isError"], res)
            res = m.call("call_action", {"name": "probe_pick", "args": {"variant": "unknown"}})
            self.assertTrue(res["isError"], res)
            res = m.call("get_state")
            self.assertIn('"version"', res["content"][0]["text"])
            self.assertIsInstance(res["structuredContent"]["version"], int)
            # an older protocol gets neither output schemas nor structured results
            old = self.mcp()
            try:
                old.init("2025-03-26")
                tools = old.rpc("tools/list")["result"]["tools"]
                self.assertFalse([t for t in tools if "outputSchema" in t])
                self.assertNotIn("structuredContent", old.call("find_tools", {"task": "GPU memory"}))
            finally:
                old.close()
        finally:
            m.close()

    def test_mcp_errors_carry_the_whole_error_object(self):
        m = self.mcp()
        try:
            m.init()
            res = m.call("call_action", {"name": "probe_pick", "args": {"typo": []}})  # a 400 at submit
            self.assertTrue(res["isError"], res)
            head, _, obj = res["content"][0]["text"].partition("\n")
            err = json.loads(obj)
            self.assertTrue(SHAPE <= set(err), err)
            self.assertEqual(err["code"], "bad_request")
            self.assertIn(err["detail"], head)
            v = json.loads(m.call("get_state")["content"][0]["text"])["version"]
            m.call("call_action", {"name": "probe_pick", "args": {"variant": "default", "if_version": v}})
            res = m.call("call_action", {"name": "probe_pick",
                                         "args": {"variant": "default", "if_version": v}})  # 409 stale
            err = json.loads(res["content"][0]["text"].partition("\n")[2])
            self.assertEqual((err["code"], err["retryable"]), ("stale", True))
            res = m.call("call_action", {"name": "probe_pick", "args": {"variant": "unknown"}})  # fails as a job
            err = json.loads(res["content"][0]["text"].partition("\n")[2])
            self.assertTrue(SHAPE <= set(err) and err["code"] == "bad_request", err)
            jobs = m.call("list_jobs", {"limit": 5})
            rows = jobs["structuredContent"]["jobs"]
            failed = next(r for r in rows if r["status"] == "failed")
            self.assertTrue(SHAPE <= set(failed["error"]), failed)
            for name in ("list_jobs", "wait_job", "cancel_job"):
                args = {} if name == "list_jobs" else {"job_id": failed["job_id"]}
                res = m.call(name, {**args, "bogus": True})
                self.assertTrue(res["isError"], res)
                self.assertIn("bogus", res["content"][0]["text"])
        finally:
            m.close()

    def test_mcp_progress_notifications(self):
        m = self.mcp()
        try:
            m.init()
            since = len(m.notes)
            res = m.call("call_action", {"name": "probe_agent_slow"}, _meta={"progressToken": "tok-1"})
            self.assertFalse(res["isError"], res)
            self.assertEqual(res["structuredContent"], {"parts": 4})
            prog = [n["params"] for n in m.notes[since:] if n.get("method") == "notifications/progress"]
            self.assertTrue(prog, "no progress notifications")
            self.assertTrue(all(p["progressToken"] == "tok-1" and p["total"] == 1 for p in prog), prog)
            values = [p["progress"] for p in prog]
            self.assertEqual(values, sorted(set(values)), "progress must grow with every notification")
            self.assertTrue(any(0 < v < 1 for v in values), values)
            self.assertTrue(any("part" in p["message"] for p in prog), prog)
        finally:
            m.close()

    def test_mcp_finds_the_studio_from_its_port_file(self):
        pf = json.loads((self.srv.data_dir / "studio.port").read_text(encoding="utf-8"))
        self.assertEqual((pf["port"], pf["pid"]), (self.srv.port, self.srv.proc.pid))
        m = self.mcp(port_file=True)
        try:
            m.init()
            names = {t["name"] for t in m.rpc("tools/list")["result"]["tools"]}
            self.assertIn("find_tools", names, "the full list, from the studio the port file names")
        finally:
            m.close()

    def test_mcp_resources_follow_the_event_stream(self):
        m = self.mcp()
        try:
            init = m.init()
            self.assertEqual(init["capabilities"]["resources"]["subscribe"], True)
            uris = {r["uri"] for r in m.rpc("resources/list")["result"]["resources"]}
            self.assertEqual(uris, {"polysprite://state", "polysprite://jobs"})
            state = json.loads(m.rpc("resources/read", {"uri": "polysprite://state"})["result"]["contents"][0]["text"])
            self.assertIsInstance(state["version"], int)
            self.assertIn("variants", state["project"])
            self.assertEqual(m.rpc("resources/read", {"uri": "polysprite://nope"})["error"]["code"], -32002)
            m.rpc("resources/subscribe", {"uri": "polysprite://state"})
            m.rpc("resources/subscribe", {"uri": "polysprite://jobs"})
            time.sleep(1.0)  # the proxy's event reader is connected
            since = len(m.notes)

            def updated(uri):
                return lambda n: n.get("method") == "notifications/resources/updated" and n["params"]["uri"] == uri

            # a change made by someone else (the user in the app): the state resource is updated
            code, _, _ = self.srv.json("POST", "/api/lite/variants/select", {"id": "default"})
            self.assertEqual(code, 200)
            self.assertIsNotNone(m.wait_note(updated("polysprite://state"), 10, since), m.notes[since:])
            # a changing job: the jobs resource is updated
            since = len(m.notes)
            self.run_tool("call_action", {"name": "probe_agent_slow"}, wait=20)
            self.assertIsNotNone(m.wait_note(updated("polysprite://jobs"), 10, since))
            after = json.loads(m.rpc("resources/read", {"uri": "polysprite://state"})["result"]["contents"][0]["text"])
            self.assertGreater(after["version"], state["version"])
            # unsubscribed: no more updates
            m.rpc("resources/unsubscribe", {"uri": "polysprite://state"})
            since = len(m.notes)
            self.srv.json("POST", "/api/lite/variants/select", {"id": "default"})
            self.assertIsNone(m.wait_note(updated("polysprite://state"), 2, since))
        finally:
            m.close()

    def test_mcp_list_changed_after_a_reload(self):
        m = self.mcp()
        try:
            m.init()
            m.rpc("tools/list")
            time.sleep(1.0)
            since = len(m.notes)
            try:
                PROBE.write_text(PROBE_SRC.replace("(version 1)", "(version 3)"), encoding="utf-8")
                note = m.wait_note(lambda n: n.get("method") == "notifications/tools/list_changed", 10, since)
                self.assertIsNotNone(note, "no tools/list_changed after the registry reloaded")
            finally:
                since = len(m.notes)
                PROBE.write_text(PROBE_SRC, encoding="utf-8")
                # the reload back is done (and announced) before the next test reads the catalogue
                m.wait_note(lambda n: n.get("method") == "notifications/tools/list_changed", 10, since)
                time.sleep(0.5)
        finally:
            m.close()

    def test_event_stream_pings_and_carries_who_changed_it(self):
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=15)
        conn.request("GET", "/api/lite/events", headers={"Accept": "text/event-stream"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        events = []
        heartbeat = threading.Event()

        def read():
            try:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("data:"):
                        ev = json.loads(line[5:].strip())
                        events.append(ev)
                        if ev.get("kind") == "ping":
                            heartbeat.set()
                    elif line == ": ping":
                        heartbeat.set()
            except (AttributeError, OSError, ValueError):
                pass  # closed by the test

        threading.Thread(target=read, daemon=True).start()
        try:
            self.assertTrue(heartbeat.wait(8), [e["kind"] for e in events])
            self.srv.raw("POST", "/api/lite/variants/select", json.dumps({"id": "default"}).encode(),
                         {"Content-Type": "application/json", "X-Polysprite-Client": "w-test1",
                          "X-Polysprite-Actor": "ui"})
            self.run_tool("call_action", {"name": "probe_pick", "args": {"variant": "default"}})
            t0 = time.time()
            while len([e for e in events if e["kind"] == "state"]) < 2 and time.time() - t0 < 5:
                time.sleep(0.1)
            changes = [e["data"] for e in events if e["kind"] == "state"]
            self.assertEqual((changes[0].get("client"), changes[0]["actor"]), ("w-test1", "ui"), changes)
            self.assertEqual((changes[-1].get("client"), changes[-1]["actor"]), (None, "agent"), changes)
            jobs = [e["data"] for e in events if e["kind"] == "job"]
            self.assertEqual(jobs[-1]["status"], "succeeded", jobs)
        finally:
            conn.close()


class CleanExitTest(unittest.TestCase):
    """The shell stops the studio by closing its stdin: open event streams hear `bye` and end, and the
    port file goes."""

    def test_closing_stdin_says_bye_and_removes_the_port_file(self):
        import http.client
        import shutil

        from test_backend_contracts import checkout_env, free_port, resolve_rust_exe
        from sandbox_ports import make_sandbox

        exe = resolve_rust_exe()  # first: it fills in this checkout's root and runtimes
        sb = make_sandbox("ps_exit_")
        env = {k: v for k, v in os.environ.items() if not k.startswith("POLYSPRITE_")}
        for key in ("POLYSPRITE_ROOT", "POLYSPRITE_ORT_DIR"):
            if key in os.environ:
                env[key] = os.environ[key]
        for key, sub in (("POLYSPRITE_DATA_DIR", "data"), ("POLYSPRITE_PROJECTS_DIR", "projects"),
                         ("POLYSPRITE_LOGS_DIR", "logs"), ("POLYSPRITE_SETTINGS_PATH", "settings.json"),
                         ("POLYSPRITE_EXPORTS_DIR", "exports")):
            env[key] = str(sb / sub)
        env.update({"POLYSPRITE_MODELS_ROOT": str(sb / "models"), "CUDA_VISIBLE_DEVICES": "-1",
                    "POLYSPRITE_EXIT_ON_STDIN_EOF": "1", "POLYSPRITE_DEV": "0", "POLYSPRITE_NO_OPEN": "1"})
        port = free_port()
        env["POLYSPRITE_PORT"] = str(port)
        log = open(sb / "out.log", "wb")
        proc = subprocess.Popen([str(exe), "--studio-server", "--port", str(port)], cwd=str(ROOT),
                                env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            while time.time() - t0 < 30:
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                    c.request("GET", "/api/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    time.sleep(0.15)
            checkout_env.check_root(f"http://127.0.0.1:{port}")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/api/lite/events", headers={"Accept": "text/event-stream"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise AssertionError("this exe has no event stream")
            pf = sb / "data" / "studio.port"
            self.assertEqual(json.loads(pf.read_text(encoding="utf-8"))["port"], port)
            kinds = []
            done = threading.Event()

            def read():
                try:
                    for raw in resp:
                        line = raw.decode("utf-8", "replace").strip()
                        if line.startswith("data:"):
                            kinds.append(json.loads(line[5:].strip())["kind"])
                except (AttributeError, OSError, ValueError):
                    pass
                done.set()

            threading.Thread(target=read, daemon=True).start()
            time.sleep(0.5)
            proc.stdin.close()
            self.assertTrue(done.wait(10), "the event stream stayed open")
            self.assertEqual(kinds[0], "hello")
            self.assertEqual(kinds[-1], "bye", kinds)
            self.assertEqual(proc.wait(10), 0)
            self.assertFalse(pf.exists(), "the port file is left behind")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)
            log.close()
            shutil.rmtree(sb, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
