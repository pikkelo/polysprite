"""Start-up: first-run dialogs, restore after an engine restart, New gives a clean workspace."""

import re
import time

from harness import E2ETest, Suite, api, ws_concept, ws_save


class FirstRun(E2ETest):
    first_run = True
    open_page = False

    def test_first_run_opens_guide_once(self):
        self.open_app(first_run=True, wait=False)
        # Models dialog first when models are missing, then the Getting Started guide (one at a time)
        self.wait_until(lambda: self.overlay_open("#guide-overlay") or self.overlay_open("#models-modal-overlay"),
                        30, "a first-run dialog")
        if self.overlay_open("#models-modal-overlay"):
            self.assertFalse(self.overlay_open("#guide-overlay"), "Guide opened under the Models dialog")
            self.page.click("#btn-close-models")
        self.wait_overlay("#guide-overlay", True, 30)
        self.assertEqual(self.page.locator("#guide-steps > li").count(), 3, "three illustrated stages rendered")
        self.page.click("#btn-guide-close")
        self.wait_overlay("#guide-overlay", False)
        self.assertEqual(self.js("localStorage.getItem('polysprite.guideSeen')"), "1")
        # a second start in the same browser profile doesn't open it again
        self.page.reload(wait_until="domcontentloaded")
        self.wait_ready(close_models=True)
        self.assertFalse(self.overlay_open("#guide-overlay"))
        # ? Guide reopens it; Esc closes it
        self.page.click("#btn-open-guide")
        self.wait_overlay("#guide-overlay", True)
        self.page.keyboard.press("Escape")
        self.wait_overlay("#guide-overlay", False)


class NewProject(E2ETest):
    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Leftover Knight", "appearance_tags": "red cape, catgirl",
                                "gender_tag": "1girl"})

    def test_new_character_gives_clean_neutral_workspace(self):
        kept = api("/state")["project"]["title"]
        self.assertEqual(self.status_text(), f"{kept} · saved")
        concept = self.gallery_frame("concept")
        self.assertEqual(concept.input_value("#char-name"), "Leftover Knight")
        self.page.click("#btn-new-proj")
        self.page.click('#new-proj-menu [data-new-kind="character"]')
        self.wait_toast("Started new character")
        self.wait_idle()
        self.assertFalse(self.choice_open(), "the open project is already saved: nothing to ask")
        st = api("/state")
        self.assertNotEqual(st["project"]["title"], kept)
        self.assertEqual(self.status_text(), f"{st['project']['title']} · new")
        concept = self.gallery_frame("concept")
        self.assertEqual(concept.input_value("#char-name"), "")
        self.assertEqual(concept.input_value("#char-appearance"), "")
        self.assertEqual(concept.input_value("#char-gender"), "1other")
        defaults = api("/api/plugins/concept/image-options")["defaults"]
        self.assertEqual(concept.input_value("#prompt").strip(), defaults["prompt"].strip())
        self.assertNotRegex(concept.input_value("#prompt"), re.compile("catgirl|knight|cape", re.I))
        self.assertFalse(concept.evaluate("!!uiState.conceptUrl"), "concept image left over")
        self.assertFalse(st["project"]["exists"])
        self.assertFalse(st["project"]["data"].get("concept"))
        self.assertIn(kept, [p["path"] for p in api("/projects")["entries"]], "the other project is kept")


class RestoreAfterRestart(E2ETest):
    open_page = False

    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Restore Hero"})
        ws_save("e2e_restore")

    def test_last_project_opens_after_engine_restart(self):
        api("/api/plugins/concept/character/meta", {"character_name": "Changed After Rename"})  # saved as it changes
        Suite.engine.restart()
        st = api("/state")
        self.assertEqual((st["project"]["title"], st["project"]["exists"]), ("e2e_restore", True))

        def slow_models(page):  # hold /models so the "Loading" card has time to show
            def handler(route):
                time.sleep(0.8)
                route.continue_()
            page.route(re.compile(r"/api/lite/models$"), handler)

        self.open_app(before_goto=slow_models, wait=False)
        self.wait_js("!document.getElementById('startup-restore').hidden", 15, "the Loading card")
        self.wait_ready()
        self.assertTrue(self.js("document.getElementById('startup-restore').hidden"))
        self.assertEqual(self.status_text(), "e2e_restore · saved")
        concept = self.gallery_frame("concept")
        self.assertEqual(concept.input_value("#char-name"), "Changed After Rename")
        self.assertTrue(concept.evaluate("!!uiState.conceptUrl"), "concept restored")
