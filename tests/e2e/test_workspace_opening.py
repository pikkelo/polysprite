"""The shared launch screen remains until the current workspace is usable."""
from pathlib import Path
import json
import re
import time
from harness import ARTIFACTS_DIR, E2ETest, ws_import, ws_save


class WorkspaceOpening(E2ETest):
    viewport = {"width": 1366, "height": 768}
    open_page = False

    def prepare(self):
        ws_import()
        ws_save("opening_test")

    def shot(self, name):
        folder = Path(ARTIFACTS_DIR) / "workspace-opening"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / (name + ".png")))

    def test_launch_screen_waits_for_state_and_mesh(self):
        held = {"state": [], "mesh": []}
        def gate(page):
            # init scripts also run in plugin page frames, which have no storage
            page.add_init_script("try { localStorage.setItem('polysprite.studioMode', '3d'); } catch (e) {}")
            for name, pattern in [("state", r"/api/lite/state$"),
                                  ("mesh", r"/api/plugins/lowpoly/asset/variant/(base|uv)_mesh\.glb\?")]:
                page.route(re.compile(pattern), lambda route, request, name=name: held[name].append(route))
        started = int(time.time() * 1000) - 4500
        self.open_app(before_goto=gate, wait=False, path=f"/?boot_started={started}&keep=1#workspace")
        self.wait_until(lambda: held["state"], 10, "startup requests")
        self.assertTrue(self.page.is_visible("#startup-restore"))
        self.assertEqual(self.page.inner_text("#status-msg"), "Opening workspace…")
        self.wait_js("performance.getEntriesByName('first-contentful-paint').length", 10)
        self.assertTrue(self.js("""() => {
            const paint = performance.getEntriesByName('first-paint')[0].startTime;
            return performance.getEntriesByName('first-contentful-paint')[0].startTime === paint &&
                [...document.querySelectorAll('link[rel=preload]')].every(link =>
                    performance.getEntriesByName(link.href).some(entry => entry.responseEnd <= paint));
        }"""))
        self.assertEqual(self.js("psStartup.startedAt"), started)
        self.assertGreaterEqual(float(self.page.inner_text("#status-meta")[:-1]), 4.5)
        self.assertNotIn("boot_started", self.page.url)
        self.assertIn("keep=1", self.page.url)
        self.assertTrue(self.page.url.endswith("#workspace"))
        self.assertTrue(self.js("Boolean(document.getElementById('btn-new-proj').closest('[inert]'))"))
        self.requests.clear()
        for key in ["Tab", "Tab", "Enter", "Control+s", "Delete", "b"]:
            self.page.keyboard.press(key)
        self.assertFalse(self.js("Boolean(document.activeElement.closest('[inert]'))"))
        mutations = [url for method, url in self.requests if method == "POST" and
                     re.search(r"/project/(save|new|load)|/edits/apply", url)]
        self.assertEqual(mutations, [], mutations)
        self.shot("opening-workspace")
        held["state"].pop().continue_()
        self.wait_until(lambda: held["mesh"], 15, "active workspace model request")
        self.assertTrue(self.page.is_visible("#startup-restore"), "Model has not arrived")
        self.shot("opening-model")
        held["mesh"].pop().continue_()
        self.wait_ready()
        self.wait_mesh_loaded()
        self.assertTrue(self.page.is_hidden("#startup-restore"))
        self.assertTrue(self.page.is_visible("#panel-3d"))
        self.assertGreater(self.editor_js("document.querySelector('#viewport canvas').width"), 100)
        self.shot("workspace-ready")

    def test_failed_state_stays_on_launch_screen_and_retry_opens_workspace(self):
        self.allow_console(r"status of 500")
        def fail(page):
            page.route(re.compile(r"/api/lite/state$"), lambda route: route.fulfill(
                status=500, content_type="application/json", body=json.dumps({"detail": "Workspace read failed"})))
        self.open_app(before_goto=fail, wait=False)
        self.wait_until(lambda: self.page.is_visible("#diag-panel"), 15, "workspace failure")
        self.assertTrue(self.page.is_visible("#startup-restore"))
        self.assertEqual(self.page.inner_text("#status-msg"), "Could not open workspace.")
        self.assertIn("Workspace read failed", self.page.inner_text("#diag-console"))
        self.shot("workspace-error")
        self.page.unroute(re.compile(r"/api/lite/state$"))
        self.page.locator("#btn-retry").focus()
        self.page.keyboard.press("Enter")
        self.wait_ready()
        self.assertTrue(self.page.is_hidden("#startup-restore"))

    def test_invalid_mesh_reaches_launch_error(self):
        self.allow_console(r"SyntaxError")
        def fail(page):
            page.add_init_script("try { localStorage.setItem('polysprite.studioMode', '3d'); } catch (e) {}")
            page.route(re.compile(r"/api/plugins/lowpoly/asset/variant/(base|uv)_mesh\.glb\?"),
                       lambda route: route.fulfill(body="broken"))
        self.open_app(before_goto=fail, wait=False)
        self.wait_until(lambda: self.page.is_visible("#diag-panel"), 15, "model parse failure")
        self.assertIn("not valid JSON", self.page.inner_text("#diag-console"))
        self.wait_until(lambda: not self.js("uiState.busy"), 5, "The failed launch ends busy")

    def test_failed_mesh_does_not_reveal_an_empty_workspace(self):
        self.allow_console(r"status of 404|Error: HTTP 404")
        def fail(page):
            page.add_init_script("try { localStorage.setItem('polysprite.studioMode', '3d'); } catch (e) {}")
            page.route(re.compile(r"/api/plugins/lowpoly/asset/variant/(base|uv)_mesh\.glb\?"), lambda route: route.fulfill(status=404, body="Missing model"))
        self.open_app(before_goto=fail, wait=False)
        self.wait_until(lambda: self.page.is_visible("#diag-panel"), 15, "model failure")
        self.assertTrue(self.page.is_visible("#startup-restore"))
        self.assertEqual(self.page.inner_text("#status-msg"), "Could not open workspace.")
        self.wait_until(lambda: (self.editor_js("uiState.loadedMeshUrl") is None) if self.editor else True, 5, "loadedMeshUrl cleared")
        self.page.unroute(re.compile(r"/api/plugins/lowpoly/asset/variant/(base|uv)_mesh\.glb\?"))
        self.page.click("#btn-retry")
        self.wait_ready()
        self.wait_mesh_loaded()
