"""Projects: the folder is the working copy (saved as it changes), the Projects dialog, New ▾, and reads
that never write."""

import json
import os
from pathlib import Path

from harness import ARTIFACTS_DIR, E2ETest, Suite, api, http, ws_concept, ws_new, ws_save


def _meta(name):
    with open(Suite.path("projects", name, "project.json"), encoding="utf-8") as f:
        return json.load(f)


def _shot(page, name):
    folder = Path(ARTIFACTS_DIR) / "projects"
    folder.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(folder / name))


def _meta_bytes(name):
    with open(Suite.path("projects", name, "project.json"), "rb") as f:
        return f.read()


class WorkingCopy(E2ETest):
    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Save Hero"})
        ws_save("e2e_alpha")

    def test_changes_save_themselves_and_reopen(self):
        self.assertEqual(self.status_text(), "e2e_alpha · saved")
        concept = self.gallery_frame("concept")
        concept.fill("#char-name", "Typed Hero")
        with self.page.expect_response(lambda r: r.url.endswith("/api/plugins/concept/character/meta")
                                       and r.request.method == "POST") as updated:
            concept.locator("#char-name").blur()
        self.assertTrue(updated.value.ok)
        self.assertEqual(_meta("e2e_alpha")["data"]["character"]["character_name"], "Typed Hero", "written at once")
        self.assertEqual(self.status_text(), "e2e_alpha · saved")
        # a fresh window opens the same project, as it was left
        self.reload_app()
        self.assertEqual(self.status_text(), "e2e_alpha · saved")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-name"), "Typed Hero")
        # Ctrl+S with nothing waiting for Apply sends nothing and opens no dialog
        self.blur()
        self.page.keyboard.press("Control+s")
        self.wait_idle()
        self.assertFalse(self.choice_open())
        self.assertEqual(self.project_requests("/edits/apply"), [])


class ProjectsDialog(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Alpha"})
        ws_save("e2e_alpha")
        ws_new("prop")
        api("/api/plugins/concept/character/meta", {"character_name": "Beta", "category": "vehicle"})
        ws_save("e2e_beta")

    def _tiles(self):
        return self.js("() => Array.from(document.querySelectorAll('#projects-grid .project-tile')).map(t => ({"
                       " name: t.dataset.name || '', kind: t.dataset.newKind || '',"
                       " open: !!t.querySelector('.project-tile-open'), prop: !!t.querySelector('.project-tile-kind') }))")

    def test_locked_project_double_click_warns_once(self):
        self.allow_console("409")
        self.page.route("**/api/lite/projects/open", lambda route: route.fulfill(
            status=409, json={"detail": "Project already open"}))
        self.page.click("#btn-open-projects")
        self.page.dblclick('#projects-grid .project-tile[data-name="e2e_alpha"]')
        self.wait_toast("Project already open")
        self.wait_idle()
        self.assertEqual(self.error_toasts(), ["Project already open"])
        self.assertEqual(self.js("uiState.activityUnseen"), 1)

    def test_projects_waits_for_a_successful_list(self):
        held = []
        self.allow_console("500.*api/lite/projects")
        self.page.route("**/api/lite/projects", lambda route: held.append(route))
        grid = self.page.locator("#projects-grid")
        for failed in (True, False):
            self.page.click("#btn-open-projects")
            self.wait_until(lambda: held, 10, "project list request")
            self.assertEqual(grid.inner_text(), "Loading…")
            self.assertFalse(self.page.locator("#projects-filter .projects-count").first.inner_text())
            if failed:
                held.pop().fulfill(status=500, json={"detail": "Listing failed"})
                self.wait_until(lambda: grid.inner_text() == "Listing failed", 10, "list error")
                self.page.keyboard.press("Escape")
            else:
                held.pop().fulfill(json={"entries": []})
                self.wait_until(lambda: len(self._tiles()) == 2, 10, "only New tiles")
                self.assertEqual(self.page.locator("#projects-filter .projects-count").first.inner_text(), "0")

    def test_dialog_lists_opens_and_starts_projects(self):
        self.assertEqual(self.status_text(), "e2e_beta · saved")
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self.wait_until(lambda: len(self._tiles()) == 4, 10, "the project tiles")
        tiles = self._tiles()
        self.assertEqual([t["kind"] for t in tiles[:2]], ["character", "prop"], "New tiles first")
        self.assertEqual([t["name"] for t in tiles[2:]], ["e2e_beta", "e2e_alpha"], "newest first")
        self.assertEqual([(t["open"], t["prop"]) for t in tiles[2:]], [(True, True), (False, False)])
        _shot(self.page, "projects-dialog.png")
        # the open project's tile only closes the dialog
        self.assertTrue(self.page.is_disabled("#btn-projects-open"))
        # select + Open
        self.page.click('#projects-grid .project-tile[data-name="e2e_alpha"]')
        self.assertFalse(self.page.is_disabled("#btn-projects-open"))
        self.assertEqual(self.page.locator("#projects-foot-name").text_content(), "e2e_alpha")
        self.page.click("#btn-projects-open")
        self.wait_overlay("#projects-modal-overlay", False)
        self.wait_until(lambda: self.status_text() == "e2e_alpha · saved", 20, "e2e_alpha open")
        self.wait_idle()
        self.wait_gallery("uiState.character?.character_name === 'Alpha'")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-name"), "Alpha")
        self.assertEqual(self.js("uiState.kind"), "character")
        # back with a double-click
        self.pick_project("e2e_beta")
        self.assertEqual(self.js("uiState.kind"), "prop")
        # New Character from the dialog: an untitled project, not written until its first change
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self.page.click('#projects-grid .project-tile[data-new-kind="character"]')
        self.wait_overlay("#projects-modal-overlay", False)
        self.wait_toast("Started new character")
        self.wait_idle()
        st = api("/state")
        self.assertFalse(st["project"]["exists"])
        self.assertEqual(self.status_text(), f"{st['project']['title']} · new")
        self.assertTrue(self.js("document.getElementById('project-saved').hidden"))
        # leaving it untouched leaves nothing behind
        self.pick_project("e2e_alpha")
        self.assertEqual(sorted(p for p in os.listdir(Suite.path("projects")) if not p.startswith(".")), ["e2e_alpha", "e2e_beta"])

    def test_new_character_opens_3d_without_reading_the_previous_prop(self):
        ws_concept()
        self.reload_app()
        self.wait_gallery("uiState.concepts.length > 0")
        self.page.click("#btn-new-proj")
        self.page.click('#new-proj-menu [data-new-kind="character"]')
        self.wait_toast("Started new character")
        self.assertFalse(self.project_requests("/api/plugins/lowpoly/editor/state"))
        before = len(self.project_requests("/api/plugins/concept/concepts/"))
        self.goto_3d(wait_mesh=False)
        self.wait_editor("uiState.kind === 'character' && !uiState.concepts.length")
        self.assertEqual(len(self.project_requests("/api/plugins/concept/concepts/")), before)

    def test_new_menu_starts_a_prop(self):
        self.page.click("#btn-new-proj")
        self.wait_js("!document.getElementById('new-proj-menu').hidden", 5, "the New menu")
        _shot(self.page, "new-menu.png")
        self.page.click('#new-proj-menu [data-new-kind="prop"]')
        self.wait_toast("Started a new prop")
        self.wait_idle()
        self.assertEqual(self.js("uiState.kind"), "prop")
        self.assertTrue(self.js("document.getElementById('new-proj-menu').hidden"))
        self.assertEqual(self.page.locator("#project-kind").count(), 0, "the kind is fixed at creation")


class ProjectMenu(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Kat"})  # named after the character: no ws_save
        ws_new("prop")
        api("/api/plugins/concept/character/meta", {"character_name": "House", "category": "furniture"})

    def _names(self):
        return self.js("() => Array.from(document.querySelectorAll('#projects-grid .project-tile[data-name]'))"
                       ".map(t => t.dataset.name)")

    def _menu(self):
        return self.js("() => document.getElementById('project-menu').hidden ? null : "
                       "Array.from(document.querySelectorAll('#project-menu button')).map(b => b.textContent + (b.disabled ? ' (off)' : ''))")

    def _menu_click(self, label):
        self.page.locator("#project-menu button", has_text=label).first.click()

    def _open_dialog(self):
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self.wait_until(lambda: len(self._names()) >= 2, 10, "the project tiles")

    def test_the_name_follows_the_character_until_renamed_from_the_chip(self):
        self.assertEqual(self.status_text(), "House · saved")
        concept = self.gallery_frame("concept")
        concept.fill("#char-name", "Cottage")
        with self.page.expect_response(lambda r: r.url.endswith("/api/plugins/concept/character/meta")):
            concept.locator("#char-name").blur()
        self.wait_until(lambda: self.status_text() == "Cottage · saved", 10, "the project named after it")
        self.page.click("#project-chip")
        self.wait_until(lambda: self._menu() is not None, 5, "the project menu")
        self.assertEqual(self._menu(), ["Keep a Version…", "Rename", "Move to…", "Duplicate", "Versions…",
                                        "Show in Folder", "Export as .zip…", "Delete"])
        _shot(self.page, "project-menu.png")
        self._menu_click("Rename")
        self.wait_choice("Rename project")
        self.page.fill("#choice-modal-input", "My House")
        self.choose("Rename")
        self.wait_toast("Renamed to My House")
        self.wait_until(lambda: self.status_text() == "My House · saved", 10, "the new name")
        concept = self.gallery_frame("concept")
        concept.fill("#char-name", "Villa")
        with self.page.expect_response(lambda r: r.url.endswith("/api/plugins/concept/character/meta")):
            concept.locator("#char-name").blur()
        self.wait_idle()
        self.assertEqual(self.status_text(), "My House · saved", "renamed by you: it stays")
        self.assertTrue(os.path.isdir(Suite.path("projects", "My House")))

    def test_filter_search_sort_and_the_tile_menu(self):
        self._open_dialog()
        self.assertEqual(self._names(), ["House", "Kat"])
        self.page.click('#projects-filter [data-filter="character"]')
        self.assertEqual(self._names(), ["Kat"])
        self.page.click('#projects-filter [data-filter="all"]')
        self.page.fill("#projects-search", "ka")
        self.assertEqual(self._names(), ["Kat"])
        self.page.fill("#projects-search", "zzz")
        self.assertIn('Nothing called "zzz"', self.page.locator("#projects-grid").text_content())
        self.page.fill("#projects-search", "")
        self.page.click('#projects-sort [data-sort="name"]')
        self.assertEqual(self._names(), ["House", "Kat"])
        self.assertRegex(self.page.locator('.project-tile[data-name="Kat"] .project-tile-meta').text_content(), "^Concept · ")
        # ··· on the picked tile: Duplicate, then the copy's name is ready to change
        self.page.click('#projects-grid .project-tile[data-name="Kat"]')
        self.page.click('.project-tile[data-name="Kat"] .project-tile-more')
        self.wait_until(lambda: self._menu() is not None, 5, "the tile menu")
        self.assertEqual(self._menu()[0], "Open")
        self.assertIn("Copy Path", self._menu())
        _shot(self.page, "tile-menu.png")
        self._menu_click("Duplicate")
        self.page.locator(".project-tile-rename").wait_for(timeout=10000)
        self.wait_js("[...document.querySelectorAll('#projects-grid img')].every(i => i.complete)", 10, "the pictures, gone under this name after a rename")
        self.page.fill(".project-tile-rename", "House")
        self.page.keyboard.press("Enter")
        self.wait_toast("Renamed to House 2: the name was taken")
        self.wait_until(lambda: self._names() == ["House", "House 2", "Kat"], 10, "the renamed copy")
        self.assertTrue(os.path.isfile(Suite.path("projects", "House 2", "project.json")))
        # Delete takes effect at once; Undo puts it back
        self.wait_js("[...document.querySelectorAll('#projects-grid img')].every(i => i.complete)", 10, "the pictures, gone under this name after a delete")
        self.page.click('.project-tile[data-name="House 2"] .project-tile-more')
        self._menu_click("Delete")
        self.wait_toast("Deleted House 2")
        self.wait_until(lambda: self._names() == ["House", "Kat"], 10, "the tile gone")
        self.assertFalse(os.path.exists(Suite.path("projects", "House 2")))
        _shot(self.page, "deleted-undo.png")
        self.page.locator(".toast .toast-action", has_text="Undo").click()
        self.wait_toast("House 2 is back")
        self.wait_until(lambda: self._names() == ["House", "House 2", "Kat"], 10, "the tile back")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#projects-modal-overlay", False)

    def test_deleting_the_open_project_opens_the_newest_other(self):
        self.assertEqual(self.status_text(), "House · saved")
        self.page.click("#project-chip")
        self._menu_click("Delete")
        self.wait_toast("Deleted House. Opened Kat")
        self.wait_idle()
        self.assertEqual(self.status_text(), "Kat · saved")
        self.assertEqual(self.js("uiState.kind"), "character")
        concept = self.gallery_frame("concept")
        self.wait_until(lambda: concept.evaluate("Array.from(document.images).every(i => !i.getAttribute('src') || i.complete)"), 10, "Kat concept image loaded")
        self.page.locator(".toast .toast-action", has_text="Undo").click()
        self.wait_until(lambda: self.status_text() == "House · saved", 20, "House open again")

    def test_more_menu_imports_an_exported_project(self):
        out = api("/projects/export", {"project": "Kat"})
        self._open_dialog()
        self.page.click("#btn-projects-more")
        self.wait_js("!document.getElementById('projects-more-menu').hidden", 5, "the More menu")
        _shot(self.page, "more-menu.png")
        with self.page.expect_file_chooser() as fc:
            self.page.click("#btn-projects-import")
        fc.value.set_files(out["path"])
        self.wait_toast("Imported Kat 2")
        self.wait_until(lambda: "Kat 2" in self._names(), 10, "the imported project")
        self.assertEqual(self.js("projectsDlg.sel"), ["p:Kat 2"])

    def test_an_agent_opening_a_project_shows_it_and_says_who(self):
        self.assertEqual(self.status_text(), "House · saved")
        job = api("/jobs", {"tool": "open_project", "args": {"project": "Kat"}})
        done = api(f"/jobs/{job['job_id']}?wait=20", method="GET")
        self.assertEqual(done["status"], "succeeded", done.get("error"))
        self.wait_toast("The agent opened Kat")
        _shot(self.page, "agent-opened.png")
        self.wait_until(lambda: self.status_text() == "Kat · saved", 10, "Kat shown")
        self.assertEqual(self.js("uiState.kind"), "character")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-name"), "Kat")
        self.wait_js("!liveSync.wanted && !liveSync.inflight", 10, "live sync settled before rename")
        # The 3D page is hidden while the agent opens the project: it gets Kat when it is shown.
        self.click_mode("3d")
        self.wait_editor("uiState.lastSnapshot?.project?.path?.includes('Kat')", 10, "Kat loaded in the 3D page")
        self.click_mode("concept")
        self.wait_idle()
        job = api("/jobs", {"tool": "rename_project", "args": {"new_name": "Kitty"}})
        done = api(f"/jobs/{job['job_id']}?wait=20", method="GET")
        self.assertEqual(done["status"], "succeeded", done.get("error"))
        self.wait_until(lambda: self.status_text() == "Kitty · saved", 10, "the new name")
        self.wait_js("!liveSync.wanted && !liveSync.inflight", 10, "live sync settled before second rename")
        self.wait_idle()
        r = http(Suite.base(), "/api/lite/projects/rename", {"path": "Kitty", "name": "Kat2"}, headers={"X-Polysprite-Actor": "agent"})
        self.assertEqual(r.status, 200, r.body)
        self.wait_toast("The agent renamed the project to Kat2")
        self.wait_until(lambda: self.status_text() == "Kat2 · saved", 10, "agent rename toast")


class ReadsDontWrite(E2ETest):
    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Clean"})
        ws_save("e2e_clean")

    def test_reads_tabs_and_panels_do_not_write(self):
        before = _meta_bytes("e2e_clean")
        # every collapsible panel open (their toggles fetch things), every tab visited
        for tab in ("#mode-tab-3d", "#mode-tab-sprites", "#mode-tab-concept"):
            self.click_mode(tab.removeprefix("#mode-tab-"))
            self.js("document.querySelectorAll('details').forEach(d => { d.open = true; })")
        self.click_mode('3d')
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self.page.keyboard.press("Escape")
        # GET requests and the read-only POSTs the UI makes
        self.js("""async () => {
            for (const p of ['/api/lite/state', '/api/lite/models', '/api/lite/projects',
                             '/api/plugins/lowpoly/variants/warnings?variant=default&change=export',
                             '/api/plugins/concept/palette/choices', '/api/lite/vram'])
                await fetch(p).catch(() => null);
            await api('/projects/pending', { method: 'POST', body: JSON.stringify({ path: 'e2e_clean', count: 0 }) }).catch(() => null);
        }""")
        self.wait_idle()
        self.assertEqual(self.status_text(), "e2e_clean · saved")
        self.assertEqual(_meta_bytes("e2e_clean"), before, "nothing was written")


class Versions(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "First"})
        ws_save("e2e_versions")

    def _rows(self):
        return self.js("() => Array.from(document.querySelectorAll('#projects-versions .version-row'))"
                       ".map(r => r.querySelector('.version-label').textContent)")

    def _ctrl_s(self):
        self.blur()
        self.page.keyboard.press("Control+s")

    def _versions(self, name):
        """Versions… from the picked tile's ··· menu."""
        tile = self.page.locator('#projects-grid .project-tile[data-name="%s"]' % name)
        tile.wait_for(timeout=10000)
        tile.click()
        tile.locator(".project-tile-more").click()
        self.page.locator("#project-menu button", has_text="Versions…").click()

    def test_ctrl_s_keeps_a_version_only_when_something_changed_and_restore_undoes(self):
        self._ctrl_s()
        self.wait_toast("Kept a version of e2e_versions")
        self._ctrl_s()
        self.wait_toast("No changes since the last version")
        concept = self.gallery_frame("concept")
        concept.fill("#char-name", "Second")
        with self.page.expect_response(lambda r: r.url.endswith("/api/plugins/concept/character/meta")):
            concept.locator("#char-name").blur()
        # Keep a Version… from the dialog, named
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self._versions("e2e_versions")
        self.wait_until(lambda: self._rows() == ["Now", "Kept by you"], 10, "the versions list")
        self.page.click("#btn-projects-keep")
        self.wait_choice("Keep a version")
        self.page.fill("#choice-modal-input", "Before the new hair")
        self.choose("Keep")
        self.wait_toast('Kept "Before the new hair"')
        self.wait_until(lambda: self._rows() == ["Now", "Before the new hair", "Kept by you"], 10, "the kept version")
        _shot(self.page, "versions.png")
        # a change after the newest version, then restore the first: the name comes back, and what it had is a
        # version now (unchanged since the newest version, it would need none)
        api("/api/plugins/concept/character/meta", {"character_name": "Third"})
        self.page.click('#projects-versions .version-row:last-child button[data-act="restore"]')
        self.wait_toast('Restored "Kept by you"')
        self.wait_idle()
        self.wait_until(lambda: self._rows()[:2] == ["Now", "Before restore"], 10, "Before restore")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-name"), "First")
        # Esc goes back to the projects, then closes
        self.page.keyboard.press("Escape")
        self.wait_until(lambda: self.js("!document.getElementById('projects-grid').hidden"), 5, "the grid")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#projects-modal-overlay", False)

    def test_open_as_copy_makes_a_new_project(self):
        original = api("/api/plugins/concept/state")["concepts"][0]
        self._ctrl_s()
        self.wait_toast("Kept a version")
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self._versions("e2e_versions")
        self.wait_until(lambda: len(self._rows()) == 2, 10, "the versions list")
        self.page.click('#projects-versions .version-row:last-child button[data-act="copy"]')
        self.wait_toast(r"Made e2e_versions \(Kept by you\)")
        self.page.locator('#projects-grid .project-tile[data-name="e2e_versions (Kept by you)"]').wait_for(timeout=10000)
        self.assertEqual(self.status_text(), "e2e_versions · saved", "the open project stays open")
        self.page.dblclick('#projects-grid .project-tile[data-name="e2e_versions (Kept by you)"]')
        self.wait_overlay("#projects-modal-overlay", False)
        first = lambda: api("/api/plugins/concept/state")["concepts"][0]
        self.wait_until(lambda: first()["url"] != original["url"], 20, "the copy's own picture address")
        self.assertEqual(first()["id"], original["id"])
