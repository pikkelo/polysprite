"""Project folders in the Projects dialog: the folder list, + New Folder, Move to… with its folder picker,
dragging onto a folder, New ▾ into a chosen folder, renaming and moving a folder that holds the open project,
and deleting a folder with Undo."""

import json
import os
from pathlib import Path

from harness import ARTIFACTS_DIR, E2ETest, Suite, api, open_project_path, ws_concept, ws_new, ws_plugin_action, ws_save


def _shot(page, name):
    folder = Path(ARTIFACTS_DIR) / "project-folders"
    folder.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(folder / name))


def _written(*parts):
    return os.path.isfile(Suite.path("projects", *parts, "project.json"))


class ProjectFolders(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()
        ws_plugin_action("character.meta", {"character_name": "Kat"})
        ws_save("Kat")
        ws_new("prop")
        ws_plugin_action("character.meta", {"character_name": "House", "category": "furniture"})
        ws_save("House")

    # ---- reading the dialog

    def _open_dialog(self):
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self.wait_until(lambda: len(self._names()) >= 1 or self._cards(), 10, "the dialog's tiles")

    def _names(self):
        return self.js("() => Array.from(document.querySelectorAll('#projects-grid .project-tile[data-name]')).map(t => t.dataset.name)")

    def _cards(self):
        return self.js("() => Array.from(document.querySelectorAll('#projects-grid .pf-card')).map(c => c.dataset.folder)")

    def _tree(self):
        return self.js("() => document.getElementById('projects-tree').hidden ? null : Array.from(document.querySelectorAll('#projects-tree .pf-row'))"
                       ".map(r => ({ folder: r.dataset.folder, name: r.querySelector('.pf-name') ? r.querySelector('.pf-name').textContent : '',"
                       " sel: r.classList.contains('sel'), count: r.querySelector('.pf-count') ? r.querySelector('.pf-count').textContent : null,"
                       " mini: !!r.querySelector('.pf-mini') }))")

    def _picker(self):
        return self.js("() => document.getElementById('folder-picker').hidden ? null : Array.from(document.querySelectorAll('#folder-picker-list .pf-row'))"
                       ".map(r => ({ folder: r.dataset.folder, off: r.getAttribute('aria-disabled') === 'true', sel: r.classList.contains('sel') }))")

    def _menu(self):
        return self.js("() => document.getElementById('project-menu').hidden ? null : "
                       "Array.from(document.querySelectorAll('#project-menu button')).map(b => b.textContent + (b.disabled ? ' (off)' : ''))")

    def _menu_click(self, label):
        self.wait_until(lambda: self._menu() is not None, 5, "the menu")
        self.page.locator("#project-menu button", has_text=label).first.click()

    def _tile_menu(self, name, label):
        tile = self.page.locator('#projects-grid .project-tile[data-name="%s"]' % name)
        tile.click()
        tile.locator(".pf-more").click()
        self._menu_click(label)

    def _card_menu(self, folder, label):
        card = self.page.locator('#projects-grid .pf-card[data-folder="%s"]' % folder)
        card.click()
        card.locator(".pf-more").click()
        self._menu_click(label)

    def _pick_in_picker(self, folder):
        self.page.locator('#folder-picker-list .pf-row[data-folder="%s"]' % folder).click()
        self.page.click("#btn-folder-picker-go")
        self.wait_js("document.getElementById('folder-picker').hidden", 5, "the picker closed")

    def _open_path(self):
        return self.js("uiState.project.path")

    # ---- the flows

    def test_new_folder_then_move_to_and_drag(self):
        self._open_dialog()
        self.assertIsNone(self._tree(), "no folder list before the first folder")
        self.assertEqual(self._names(), ["House", "Kat"])
        # + New Folder: a card with its name ready to type; the folder list appears
        self.page.click("#btn-projects-new-folder")
        field = self.page.locator("#projects-grid .pf-card .project-tile-rename")
        field.wait_for(timeout=10000)
        self.assertEqual(field.input_value(), "New folder")
        self.page.keyboard.type("Heroes")
        self.page.keyboard.press("Enter")
        self.wait_until(lambda: self._cards() == ["Heroes"], 10, "the Heroes card")
        self.assertTrue(os.path.isdir(Suite.path("projects", "Heroes")))
        tree = self._tree()
        self.assertEqual([(r["folder"], r["count"]) for r in tree], [("", "2"), ("Heroes", "")])
        self.assertTrue(tree[0]["sel"] and tree[0]["mini"], "the top level is shown and holds the open project")
        self.assertEqual(self.error_toasts(), [])
        # Move to… from Kat's menu: the picker, then Move
        self._tile_menu("Kat", "Move to…")
        self.wait_until(lambda: self._picker() is not None, 5, "the folder picker")
        rows = self._picker()
        self.assertEqual([(r["folder"], r["off"]) for r in rows], [("", True), ("Heroes", False)], "Kat is at the top level already")
        self.assertTrue(self.page.is_disabled("#btn-folder-picker-go"), "nothing picked yet")
        self.page.locator('#folder-picker-list .pf-row[data-folder="Heroes"]').click()
        self.assertFalse(self.page.is_disabled("#btn-folder-picker-go"))
        _shot(self.page, "move-picker.png")
        self.page.click("#btn-folder-picker-go")
        self.wait_toast("Moved Kat to Heroes")
        self.wait_until(lambda: self._names() == ["House"], 10, "Kat gone from the top level")
        self.assertTrue(_written("Heroes", "Kat"))
        self.assertEqual(self._tree()[1]["count"], "1")
        _shot(self.page, "tree-and-cards.png")
        # Undo puts it back
        self.page.locator(".toast .toast-action", has_text="Undo").click()
        self.wait_until(lambda: sorted(self._names()) == ["House", "Kat"], 10, "Kat back")
        self.assertTrue(_written("Kat"))
        # dragging Kat's tile onto the folder in the list moves it too
        tile = self.page.locator('#projects-grid .project-tile[data-name="Kat"]').bounding_box()
        row = self.page.locator('#projects-tree .pf-row[data-folder="Heroes"]').bounding_box()
        self.page.mouse.move(tile["x"] + tile["width"] / 2, tile["y"] + 60)
        self.page.mouse.down()
        self.page.mouse.move(tile["x"] + 40, tile["y"] + 80, steps=4)
        self.page.mouse.move(row["x"] + row["width"] / 2, row["y"] + row["height"] / 2, steps=8)
        self.wait_js("!!document.querySelector('#projects-tree .pf-row.pf-drop-ok')", 5, "the folder lit as a target")
        _shot(self.page, "drag-over-folder.png")
        self.page.mouse.up()
        self.wait_toast("Moved Kat to Heroes")
        self.wait_until(lambda: _written("Heroes", "Kat"), 10, "Kat in Heroes")
        self.wait_until(lambda: self._tree()[1]["count"] == "1", 10, "the folder list redrawn")
        # going in: double-click the card shows what's inside, with the footer's folder
        self.page.locator('#projects-tree .pf-row[data-folder="Heroes"]').click()
        self.wait_until(lambda: self._names() == ["Kat"], 10, "inside Heroes")
        self.page.locator('#projects-grid .project-tile[data-name="Kat"]').click()
        self.assertEqual(self.page.locator("#projects-foot-loc").text_content().strip(), "Heroes")

    def test_new_into_a_chosen_folder(self):
        # (short names: the test sandbox is deep, and Windows' path limit counts it)
        api("/folders/create", {"name": "Foes"})
        api("/folders/create", {"name": "Imp", "parent": "Foes"})
        api("/folders/create", {"name": "Bag"})
        self.page.click("#btn-new-proj")
        self.wait_js("!document.getElementById('new-proj-menu').hidden", 5, "the New menu")
        self.wait_js("!document.getElementById('new-proj-in').hidden", 5, "the folder row")
        self.assertEqual(self.page.locator("#new-proj-in-name").text_content(), "Projects", "the open project's folder")
        _shot(self.page, "new-menu.png")
        self.page.click("#new-proj-in")
        self.wait_until(lambda: self._picker() is not None, 5, "the folder picker")
        self.assertEqual([r["folder"] for r in self._picker()], ["", "Bag", "Foes"], "only the path to the folder is open")
        self.assertEqual([r["sel"] for r in self._picker()], [True, False, False], "the open project's folder is picked")
        self.assertEqual(self.page.locator("#btn-folder-picker-go").text_content(), "Choose")
        # the arrow opens Foes; Foes is picked
        self.page.locator('#folder-picker-list .pf-row[data-folder="Foes"] .pf-tri').click()
        self.wait_until(lambda: [r["folder"] for r in self._picker()] == ["", "Bag", "Foes", "Foes/Imp"], 5, "Foes open")
        self.page.locator('#folder-picker-list .pf-row[data-folder="Foes"]').click()
        _shot(self.page, "new-picker.png")
        self.page.click("#btn-folder-picker-go")
        self.wait_js("!document.getElementById('new-proj-menu').hidden", 5, "back in the New menu")
        self.assertEqual(self.page.locator("#new-proj-in-name").text_content(), "Foes")
        _shot(self.page, "new-menu-folder-picked.png")
        self.page.click('#new-proj-menu [data-new-kind="prop"]')
        self.wait_toast("Started a new prop")
        self.wait_idle()
        self.assertEqual(open_project_path().rpartition("/")[0], "Foes")
        # its chip menu starts with its folder
        self.page.click("#project-chip")
        self.wait_until(lambda: self._menu() is not None, 5, "the chip menu")
        self.assertEqual(self._menu()[0], "Foes")
        _shot(self.page, "new-project-chip.png")
        self.page.keyboard.press("Escape")
        # the Projects dialog's New tiles make it in the folder shown
        self._open_dialog()
        self.assertEqual([r["folder"] for r in self._tree() if r["sel"]], ["Foes"], "opens on the open project's folder")
        self.page.locator('#projects-tree .pf-row[data-folder="Bag"]').hover()
        self.page.mouse.down()
        api("/folders/create", {"name": "Late"})  # a list that comes while the button is down keeps the click
        self.js("() => { refreshProjectsDialog(); }")
        self.wait_js("() => projectsDlg.folders.some((f) => f.path === 'Late')", 10, "the new list")
        self.page.mouse.up()
        self.page.click('#projects-grid .project-tile[data-new-kind="prop"]')
        self.wait_until(lambda: open_project_path().rpartition("/")[0] == "Bag", 20, "the new prop in Bag")
        self.wait_idle()

    def test_rename_and_move_a_folder_holding_the_open_project(self):
        api("/folders/create", {"name": "Heroes"})
        api("/folders/create", {"name": "Game"})
        api("/projects/move", {"path": "House", "dest": "Heroes"})
        self.wait_until(lambda: self._open_path() == "Heroes/House", 10, "the chip's project moved")
        self._open_dialog()
        tree = self._tree()
        self.assertEqual([r["folder"] for r in tree if r["sel"]], ["Heroes"], "opens on the open project's folder")
        self.assertEqual(self.js("projectsDlg.sel"), ["p:Heroes/House"], "with its tile picked")
        self.assertTrue(next(r for r in tree if r["folder"] == "Heroes")["mini"], "the open project's picture on its folder")
        # Rename from the folder row's ···
        self.page.locator('#projects-tree .pf-row[data-folder="Heroes"] .pf-more').click()
        self.wait_until(lambda: self._menu() is not None, 5, "the folder menu")
        self.assertEqual(self._menu(), ["Rename", "Move to…", "Show in Folder", "Delete"])
        _shot(self.page, "folder-menu.png")
        self._menu_click("Rename")
        field = self.page.locator("#projects-tree .project-tile-rename")
        field.wait_for(timeout=5000)
        field.fill("Cast")
        field.press("Enter")
        self.wait_until(lambda: self._open_path() == "Cast/House", 10, "the open project followed")
        self.assertTrue(_written("Cast", "House"))
        self.assertFalse(os.path.exists(Suite.path("projects", "Heroes")))
        self.wait_until(lambda: [r["folder"] for r in self._tree() or [] if r["sel"]] == ["Cast"], 5, "the renamed folder selected")
        self.assertEqual([r["folder"] for r in self._tree() if r["sel"]], ["Cast"], "the dialog stays on it")
        self.assertEqual(self.error_toasts(), [])
        # Move to… into Game: the chip's folder line follows
        self.page.locator('#projects-tree .pf-row[data-folder="Cast"] .pf-more').click()
        self._menu_click("Move to…")
        self.wait_until(lambda: self._picker() is not None, 5, "the folder picker")
        self._pick_in_picker("Game")
        self.wait_toast("Moved Cast to Game")
        self.wait_until(lambda: self._open_path() == "Game/Cast/House", 10, "the open project followed again")
        self.assertTrue(_written("Game", "Cast", "House"))
        self.assertEqual(self.status_text(), "House · saved")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#projects-modal-overlay", False)
        self.page.click("#project-chip")
        self.wait_until(lambda: self._menu() is not None, 5, "the chip menu")
        self.assertEqual(self._menu()[0], "Game › Cast")

    def test_delete_a_folder_with_undo(self):
        api("/folders/create", {"name": "Townsfolk"})
        api("/projects/move", {"path": "Kat", "dest": "Townsfolk"})
        self._open_dialog()
        self.wait_until(lambda: self._cards() == ["Townsfolk"], 10, "the folder card")
        self._card_menu("Townsfolk", "Delete")
        self.wait_toast("Deleted Townsfolk and 1 project")
        self.wait_until(lambda: self._cards() == [], 10, "the card gone")
        self.assertFalse(os.path.exists(Suite.path("projects", "Townsfolk")))
        _shot(self.page, "delete-toast.png")
        self.page.locator(".toast .toast-action", has_text="Undo").click()
        self.wait_toast("Townsfolk is back")
        self.wait_until(lambda: self._cards() == ["Townsfolk"], 10, "the card back")
        self.assertTrue(_written("Townsfolk", "Kat"))
        # deleting the folder that holds the open project opens the newest one outside it; Undo opens it again
        ws_new("character")
        ws_plugin_action("character.meta", {"character_name": "Villager"})
        ws_save("Villager")
        api("/projects/open", {"path": "House"})
        api("/projects/move", {"path": "House", "dest": "Townsfolk"})
        self.wait_until(lambda: self._open_path() == "Townsfolk/House", 10, "House in Townsfolk")
        self.page.locator('#projects-tree .pf-row[data-folder="Townsfolk"]').click()
        self.page.locator('#projects-tree .pf-row[data-folder="Townsfolk"] .pf-more').click()
        self._menu_click("Delete")
        self.wait_toast(r"Deleted Townsfolk and 2 projects\. Opened ")
        self.wait_idle()
        self.assertNotIn("Townsfolk", self._open_path())
        self.page.locator(".toast .toast-action", has_text="Undo").click()
        self.wait_until(lambda: self._open_path() == "Townsfolk/House", 20, "House open again")

    def test_the_picker_disables_a_folders_own_subtree(self):
        api("/folders/create", {"name": "Enemies"})
        api("/folders/create", {"name": "Undead", "parent": "Enemies"})
        api("/folders/create", {"name": "Bosses", "parent": "Enemies/Undead"})
        api("/folders/create", {"name": "Heroes"})
        self._open_dialog()
        self.wait_until(lambda: self._cards() == ["Enemies", "Heroes"] or sorted(self._cards()) == ["Enemies", "Heroes"], 10, "the cards")
        self._card_menu("Enemies", "Move to…")
        self.wait_until(lambda: self._picker() is not None, 5, "the folder picker")
        off = lambda: {r["folder"]: r["off"] for r in self._picker()}  # noqa: E731
        self.assertEqual(off(), {"": True, "Enemies": True, "Heroes": False}, "where it is and itself can't be picked")
        self.page.locator('#folder-picker-list .pf-row[data-folder="Enemies"] .pf-tri').click()
        self.page.locator('#folder-picker-list .pf-row[data-folder="Enemies/Undead"] .pf-tri').click()
        self.wait_until(lambda: "Enemies/Undead/Bosses" in off(), 5, "the branch open")
        self.assertEqual(off(), {"": True, "Enemies": True, "Enemies/Undead": True, "Enemies/Undead/Bosses": True, "Heroes": False})
        # clicking a disabled row picks nothing
        self.page.locator('#folder-picker-list .pf-row[data-folder="Enemies/Undead"]').click(force=True)
        self.assertTrue(self.page.is_disabled("#btn-folder-picker-go"))
        _shot(self.page, "folder-move-picker.png")
        self._pick_in_picker("Heroes")
        self.wait_toast("Moved Enemies to Heroes")
        self.assertTrue(os.path.isdir(Suite.path("projects", "Heroes", "Enemies", "Undead", "Bosses")))
        # the server refuses a move into its own subtree too (the picker never sends one)
        r = api("/folders/move", {"path": "Heroes", "dest": "Heroes/Enemies"}, expect=400)
        self.assertIn("can't go into itself", json.dumps(r))
