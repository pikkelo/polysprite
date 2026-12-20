"""Live sync: the page follows changes made outside it (an agent, a plugin) and says
"Reconnecting…" while the studio restarts."""

import json
import os

from harness import E2ETest, Suite, api, ws_concept, ws_import


class LiveSync(E2ETest):
    def prepare(self):
        ws_concept()

    def camera(self):
        return self.editor_js("(() => { const a = LiteViewer.getViewAngles(); return [a.elevation.toFixed(4), a.azimuth.toFixed(4)]; })()")

    def test_outside_change_shows_without_reload_and_keeps_camera_and_tool(self):
        self.wait_js("liveSync.online === true", 20, "event stream")
        self.goto_3d(wait_mesh=False)
        # an agent imports a mesh: the page shows it on its own
        ws_import()
        self.wait_mesh_loaded()
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "Paint tool")
        self.editor_js("() => { LiteViewer.orbitCameraStep(1, 0); window.__loads = 0; const prev = LiteViewer.onModelLoaded;"
                       " LiteViewer.onModelLoaded = (i) => { window.__loads++; if (prev) prev(i); }; return 0; }")
        cam = self.camera()
        reads = len(self.project_requests("/api/lite/state", "GET"))
        ws_import()  # a new mesh for the same outfit, from outside
        self.wait_editor("window.__loads > 0", 30, "outside mesh reloaded")
        self.wait_until(lambda: len(self.project_requests("/api/lite/state", "GET")) > reads, 10, "live sync /api/lite/state refresh")
        self.wait_idle()
        self.assertEqual(self.editor_js("uiState.editTool"), "paint")
        self.assertEqual(self.camera(), cam)
        self.assertGreater(len(self.project_requests("/api/lite/state", "GET")), reads)

    def test_own_change_is_not_read_twice(self):
        self.wait_js("liveSync.online === true", 20, "event stream")
        concept = self.gallery_frame("concept")
        self.wait_until(lambda: concept.evaluate("Array.from(document.images).every(i => !i.getAttribute('src') || i.complete)"), 10, "concept images loaded")
        self.js("() => { window.__refresh = 0; const f = window.liveSyncRefresh;"
                " window.liveSyncRefresh = () => { window.__refresh++; return f(); }; return 0; }")
        v = self.js("liveSync.version")
        # a change this window makes (the app's own api(), as its buttons do)
        self.js("() => ps.call('character.meta', { character_name: 'Echo' }).then(() => 0)")
        self.wait_js(f"liveSync.version > {v}", 10, "its own change on the stream")
        self.page.wait_for_timeout(600)
        self.assertEqual(self.js("window.__refresh"), 0, "re-read the state after its own change")
        api("/api/plugins/concept/character/meta", {"character_name": "Someone Else"})  # the same change, from outside
        self.wait_js("window.__refresh > 0", 10)
        self.wait_until(lambda: concept.input_value("#char-name") == "Someone Else", 10)

    def test_an_agent_job_is_listed_from_its_events_without_polling(self):
        self.wait_js("liveSync.online === true", 20, "event stream")
        self.wait_until(lambda: bool(self.project_requests("/api/lite/jobs", "GET")), 10, "initial jobs request")
        self.wait_js("!agentJobs.inflight && !agentJobs.again", 10, "initial jobs read completed")
        reads = len(self.project_requests("/api/lite/jobs", "GET"))
        job = api("/jobs", {"tool": "call_action", "args": {"name": "outfits_select",
                                                              "args": {"variant": "default"}}})
        jid = job["job_id"]
        self.wait_js(f"uiState.activity.some((a) => a.agentJobId === {json.dumps(jid)} && a.status === 'ok')", 5,
                     "the agent's job in the activity list")
        self.assertGreater(len(self.project_requests("/api/lite/jobs", "GET")), reads)

    def test_agent_job_strip_shows_running_then_next_queued_job(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        self.page.screenshot(path=os.path.join(Suite.sandbox, "agent-job-strip-empty-1366x768.png"))
        self.js("""() => {
          uiState.activity = [
            { agent: true, title: "Queued later", agentStatus: "queued", queuePosition: 2, t0: 1 },
            { agent: true, title: "Running mesh", agentStatus: "running", queuePosition: null, t0: 2 },
            { agent: true, title: "Queued first", agentStatus: "queued", queuePosition: 1, t0: 3 },
          ];
          renderAgentJobStrip();
        }""")
        self.assertTrue(self.page.locator("#agent-job-strip").is_visible())
        self.assertEqual(self.page.locator("#agent-job-label").text_content(), "Running mesh")
        self.assertEqual(self.page.locator("#agent-job-status").text_content(), "Running")
        self.page.wait_for_timeout(200)
        self.page.screenshot(path=os.path.join(Suite.sandbox, "agent-job-strip-running-1366x768.png"))

        self.js("""() => {
          uiState.activity.find((job) => job.title === "Running mesh").agentStatus = "succeeded";
          renderAgentJobStrip();
        }""")
        self.assertEqual(self.page.locator("#agent-job-label").text_content(), "Queued first")
        self.assertEqual(self.page.locator("#agent-job-status").text_content(), "Queued")

        self.js("() => { uiState.busy = true; renderAgentJobStrip(); }")
        self.assertTrue(self.page.locator("#agent-job-strip").is_hidden())
        self.js("() => { uiState.busy = false; renderAgentJobStrip(); }")
        self.assertTrue(self.page.locator("#agent-job-strip").is_visible())

    def test_reconnecting_while_the_studio_restarts(self):
        self.allow_console(r"ERR_CONNECTION_(REFUSED|RESET)|Failed to load resource|Can't reach the (app|Polysprite engine)")
        self.wait_js("liveSync.online === true", 20, "event stream")
        slot_box = self.page.locator("#job-slot").bounding_box()
        Suite.engine.stop()
        try:
            self.wait_js("!document.getElementById('job-reconnect').hidden", 15, "Reconnecting shown")
            self.assertEqual(self.page.locator("#job-reconnect .job-label").text_content().strip(), "Reconnecting…")
            self.assertEqual(self.page.locator("#job-slot").bounding_box(), slot_box, "the job slot moved")
        finally:
            Suite.engine.start()
        self.wait_js("liveSync.online === true && document.getElementById('job-reconnect').hidden", 30, "back online")
        # it reads the state again and still follows outside changes
        api("/api/plugins/concept/character/meta", {"character_name": "After Restart"})
        concept = self.gallery_frame("concept")
        self.wait_until(lambda: concept.input_value("#char-name") == "After Restart", 10, "outside change after restart")


class TypingDuringLiveSync(E2ETest):
    viewport = {"width":1366, "height":768}

    def prepare(self):
        ws_concept()

    def hold_refresh(self):
        self.wait_js("liveSync.online === true && !liveSync.inflight && !uiState.busy", 20)
        self.js("""() => {
            clearTimeout(liveSync.timer);
            const origApi = window.api;
            window.__typingOldApi = origApi;
            window.__typingGateReached = false;
            const gate = new Promise(resolve => { window.__typingRelease = resolve; });
            window.api = async (path, opts) => {
                if (path === '/state') {
                    window.__typingGateReached = true;
                    await gate;
                }
                return origApi(path, opts);
            };
            liveSync.wanted = true;
            liveSync.meshHint = false;
            window.__typingRefreshDone = false;
            liveSyncRefresh().then(() => { window.__typingRefreshDone = true; });
            return 0;
        }""")
        self.wait_js("window.__typingGateReached && liveSync.inflight", 10)

    def release_refresh(self):
        self.js("""() => {
            window.api = window.__typingOldApi;
            window.__typingRelease();
            return 0;
        }""")
        self.wait_js("window.__typingRefreshDone", 10)

    def test_typing_during_refresh_keeps_the_latest_draft(self):
        concept = self.gallery_frame("concept")
        concept.fill("#char-name", "Before refresh")
        self.hold_refresh()
        try:
            self.assertEqual(concept.input_value("#char-name"), "Before refresh")
            concept.fill("#char-name", "Typed during refresh")
        finally:
            self.release_refresh()
        self.assertEqual(concept.input_value("#char-name"), "Typed during refresh")
