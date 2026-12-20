"""Busy state: cleared after a failed request, outfit switch refused while busy, superseded loads."""

import json
import re

from harness import E2ETest, api, fixture, ws_import, ws_new, ws_save


class BusyState(E2ETest):
    def _locked(self):
        return self.js("Array.from(document.querySelectorAll('[data-lock-busy]')).filter(b => b.disabled).map(b => b.id)")

    def test_elapsed_time_advances_without_progress_events(self):
        self.js("setBusy(true, 'Apply')")
        try:
            self.wait_js("document.getElementById('progress-elapsed').textContent !== '0s'")
        finally:
            self.js("setBusy(false)")

    def test_busy_clears_after_a_failed_request(self):
        self.allow_console(r"status of 500")
        self.page.route(re.compile(r"/api/plugins/concept/concept/upload-image$"), lambda route: route.fulfill(
            status=500, content_type="application/json", body=json.dumps({"detail": "Synthetic upload failure"})))
        self.assertFalse(self.js("uiState.busy"))
        concept = self.gallery_frame("concept")
        concept.set_input_files("#file-concept", fixture("concept.png"))
        msg = self.wait_toast(r"Synthetic upload failure", error=True)
        self.assertEqual(msg, "Synthetic upload failure")
        self.wait_idle(10)
        self.assertTrue(self.js("document.getElementById('progress-strip').hidden"))
        self.assertFalse(concept.is_disabled("#btn-gen-concept"))
        self.assertFalse(concept.is_disabled("#panel-concept .xs-galacts button:has-text('Upload')"))
        self.assertFalse(self.page.is_disabled("#btn-open-projects"))
        self.assertTrue(self.page.is_disabled("#btn-stop"))
        self.assertEqual(self.js("uiState.busyDepth || 0"), 0)
        # the next request works normally
        self.page.unroute(re.compile(r"/api/plugins/concept/concept/upload-image$"))
        concept.set_input_files("#file-concept", fixture("concept.png"))
        self.wait_toast(r"Concept image loaded")
        self.wait_idle(10)
        self.assertTrue(concept.evaluate("!!uiState.conceptUrl"))

    def test_busy_clears_when_the_engine_is_unreachable(self):
        self.allow_console(r"Failed to load resource|ERR_")
        self.page.route(re.compile(r"/api/plugins/concept/concept/upload-image$"), lambda route: route.abort("connectionrefused"))
        concept = self.gallery_frame("concept")
        concept.set_input_files("#file-concept", fixture("concept.png"))
        self.wait_toast(r"Can't reach the Polysprite engine", error=True)
        self.wait_idle(10)
        self.assertFalse(concept.is_disabled("#btn-gen-concept"))


class OutfitSwitchWhileBusy(E2ETest):
    def prepare(self):
        ws_import()
        created = api("/api/plugins/lowpoly/variants/create", {"name": "Second Outfit", "outfit_prompt": "", "outfit_negative": ""})
        self.variant = created["active_variant"]
        api("/api/plugins/lowpoly/variants/select", {"variant": "default"})

    def test_outfit_switch_refused_while_busy(self):
        self.goto_3d()
        cards = self.editor.locator("#outfit-deck-grid .outfit-card")
        self.assertEqual(cards.count(), 2)
        held = []
        self.page.route(re.compile(r"/api/plugins/lowpoly/variants/update$"), lambda route: held.append(route))
        self.editor_js("""variant => { ps.runJob('Saving outfit details…', 'outfits.update',
            { variant, outfit_prompt: 'Coat' }); }""", self.variant)
        self.wait_until(lambda: held, 10, "the held outfit update")
        self.wait_js("uiState.busy", 5)
        self.wait_editor("uiState.busy", 5)
        # (the floating progress strip covers the deck while busy: dispatch the click on the card)
        self.editor.locator("#outfit-deck-grid .outfit-card:not(.active)").first.dispatch_event("click")
        self.wait_toast(r"A job is running: switch outfits when it finishes")
        self.assertEqual(self.editor_js("uiState.activeOutfit"), "default")
        self.assertEqual(self.project_requests("/variants/select"), [])
        self.assertEqual(self.editor.locator("#outfit-deck-grid .outfit-card.active").count(), 1)
        held[0].continue_()
        self.wait_idle(20)
        # once idle the switch works
        self.editor.locator("#outfit-deck-grid .outfit-card:not(.active)").first.click()
        self.wait_editor("uiState.activeOutfit !== 'default'", 10, "the outfit switch")
        self.wait_idle()
        self.assertEqual(len(self.project_requests("/variants/select", "POST")), 1)

    def test_a_job_started_while_busy_is_refused_with_an_error(self):
        self.goto_3d()
        held = []
        self.page.route(re.compile(r"/api/plugins/lowpoly/variants/update$"), lambda route: held.append(route))
        self.editor_js("""variant => { ps.runJob('Saving outfit details…', 'outfits.update',
            { variant, outfit_prompt: 'Coat' }); }""", self.variant)
        self.wait_until(lambda: held, 10, "the held outfit update")
        self.wait_editor("uiState.busy", 5)
        code = self.editor_js("""() => ps.runJob('Second', 'outfits.update', { variant: 'default' }, { rethrow: true, toast: false })
            .then(() => 'answered', e => e.code)""")
        self.assertEqual(code, "busy")
        held[0].continue_()
        self.wait_idle(20)


class SupersededLoads(E2ETest):
    def prepare(self):
        ws_import()
        ws_save("e2e_sup")
        ws_new()
        ws_import()  # another project with a mesh is open, so picking e2e_sup opens it

    def test_superseded_mesh_load_settles_and_busy_clears(self):
        self.goto_3d()
        url = self.editor_js("uiState.loadedMeshUrl")
        self.assertTrue(url)
        r = self.editor_js("""async (u) => {
          const T = (p) => Promise.race([p, new Promise(r => setTimeout(() => r('HANG'), 15000))]);
          const a = LiteViewer.loadGLB(u + '&t=a'); const b = LiteViewer.loadGLB(u + '&t=b');
          const ra = await T(a); const rb = await T(b);
          return { ra, rbOk: !!rb && rb !== 'HANG' && !rb.superseded };
        }""", url)
        self.assertEqual(r["ra"], {"superseded": True})
        self.assertTrue(r["rbOk"])
        # a project load whose mesh load is superseded mid-way (what an outfit click did) must not
        # leave the UI busy
        held = []

        def hold_first(route):
            if held:
                route.continue_()
            else:
                held.append(route)

        self.page.route(re.compile(r"/api/plugins/lowpoly/asset/variant/(base|uv|textured|rigged)_mesh\.glb\?"), hold_first)
        self.pick_project("e2e_sup", wait=False)
        self.wait_until(lambda: held, 15, "the project load's mesh request")
        self.wait_editor("uiState.busy", 5)
        self.editor_js("() => { LiteViewer.loadGLB(uiState.loadedMeshUrl + '&t=sup'); return 0; }")
        held[0].continue_()
        self.wait_idle(30)
        self.wait_editor("!uiState.busy", 30)
        # nothing left locked: the project bar works again
        self.assertFalse(self.page.is_disabled("#btn-open-projects"))
        self.assertFalse(self.page.is_disabled("#btn-new-proj"))
        self.assertEqual(self.status_text(), "e2e_sup · saved")
        ghost = self.editor_js("""async () => { const a = LiteViewer.setGhostGLB('data:application/octet-stream;base64,AAAAAAAA');
            const b = LiteViewer.setGhostGLB(null);
            return await Promise.race([a.catch(() => 'REJ'), new Promise(r => setTimeout(() => r('HANG'), 5000))]); }""")
        self.assertFalse(ghost, "a superseded ghost load settles (false), never hangs")
