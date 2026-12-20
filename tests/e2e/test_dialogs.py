"""Dialogs: askChoice re-entrancy, Esc, shortcuts and Ctrl+S ignored behind dialogs."""

from harness import E2ETest, ws_import, ws_save


class ChoiceDialog(E2ETest):
    def test_askchoice_reentrancy_first_resolves_cancelled(self):
        r = self.js("""async () => {
          const T = (p) => Promise.race([p, new Promise(r => setTimeout(() => r('HANG'), 2000))]);
          const a = askChoice({ title: 'First', message: 'one', choices: [CHOICE_CANCEL, { id: 'x', label: 'X', primary: true }] });
          const b = askChoice({ title: 'Second', message: 'two', choices: [CHOICE_CANCEL, { id: 'y', label: 'Y', primary: true }] });
          const ra = await T(a);
          return { ra, title: document.getElementById('choice-modal-title').textContent,
                   buttons: Array.from(document.querySelectorAll('#choice-modal-actions button')).map(b => b.textContent),
                   bPending: (await Promise.race([b.then(() => 'settled'), new Promise(r => setTimeout(() => r('pending'), 50))])) };
        }""")
        self.assertIsNone(r["ra"], "the superseded dialog resolves as cancelled, not left hanging")
        self.assertEqual(r["title"], "Second")
        self.assertEqual(r["buttons"], ["Cancel", "Y"])
        self.assertEqual(r["bPending"], "pending")
        self.assertTrue(self.choice_open())
        # one Esc closes the second dialog only once (no stale key handler from the first)
        self.js("() => { window.__second = null; }")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#choice-modal-overlay", False)
        # a third dialog still works with a click
        self.js("() => { askChoice({ title: 'Third', choices: [CHOICE_CANCEL, { id: 'z', label: 'Zed', primary: true }] }).then(v => (window.__third = v)); }")
        self.wait_choice("Third")
        self.choose("Zed")
        self.assertEqual(self.wait_js("window.__third"), "z")

    def test_escape_closes_the_new_menu_and_projects(self):
        self.page.click("#btn-new-proj")
        self.wait_js("!document.getElementById('new-proj-menu').hidden", 5, "the New menu")
        self.page.keyboard.press("Escape")
        self.wait_js("document.getElementById('new-proj-menu').hidden", 5, "the New menu closed")
        self.page.click("#btn-open-projects")
        self.wait_overlay("#projects-modal-overlay", True)
        self.page.keyboard.press("Escape")
        self.wait_overlay("#projects-modal-overlay", False)
        self.assertEqual(self.project_requests("/projects/create"), [])
        self.assertEqual(self.project_requests("/projects/open"), [])


class ShortcutsBehindDialogs(E2ETest):
    def prepare(self):
        ws_import()
        ws_save("e2e_keys")

    def _tool(self):
        return self.editor_js("uiState.editTool")

    def test_tool_shortcuts_ignored_behind_dialogs(self):
        self.goto_3d()
        self.blur()
        self.assertEqual(self._tool(), "orbit")
        # Settings (About) open: B does nothing
        self.page.click("#btn-open-models")
        self.wait_overlay("#models-modal-overlay", True)
        self.page.click("#settings-tab-about")
        self.blur()
        self.page.keyboard.press("b")
        self.assertEqual(self._tool(), "orbit")
        self.page.click("#btn-close-models")
        self.wait_overlay("#models-modal-overlay", False)
        # a choice dialog open: E does nothing, Esc closes the dialog (and not the tool)
        self.js("() => { askChoice({ title: 'Dlg', choices: [CHOICE_CANCEL, { id: 'z', label: 'Z' }] }); }")
        self.wait_choice("Dlg")
        self.blur()
        self.page.keyboard.press("e")
        self.assertEqual(self._tool(), "orbit")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#choice-modal-overlay", False)
        # the Guide open: D does nothing
        self.page.click("#btn-open-guide")
        self.wait_overlay("#guide-overlay", True)
        self.blur()
        self.page.keyboard.press("d")
        self.assertEqual(self._tool(), "orbit")
        self.page.click("#btn-guide-close")
        self.wait_overlay("#guide-overlay", False)
        # no dialog: B picks Paint, V goes back to Orbit
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "B = Paint")
        self.assertTrue(self.editor_js("document.querySelector('.touchup-tool[data-tool=paint]').classList.contains('active')"))
        self.page.keyboard.press("v")
        self.wait_editor("uiState.editTool === 'orbit'", 5, "V = Orbit")
        # typing in a text field never switches tools
        self.click_mode('concept')
        self.gallery_frame('concept').click("#char-name")
        self.page.keyboard.type("bed")
        self.assertEqual(self._tool(), "orbit")

    def test_ctrl_s_behind_a_dialog_does_not_apply(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "Paint tool")
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#ff00ff', size: 40, strength: 1 }); return 0; }")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5, "a pending stroke")
        for opener, overlay, closer in (("#btn-open-models", "#models-modal-overlay", "#btn-close-models"),
                                        ("#btn-open-projects", "#projects-modal-overlay", "#btn-projects-close")):
            self.page.click(opener)
            self.wait_overlay(overlay, True)
            self.blur()
            self.page.keyboard.press("Control+s")
            self.page.click(closer)
            self.wait_overlay(overlay, False)
        self.js("() => { askChoice({ title: 'Dlg', choices: [CHOICE_CANCEL] }); }")
        self.wait_choice("Dlg")
        self.page.keyboard.press("Control+s")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#choice-modal-overlay", False)
        self.wait_idle()
        self.assertEqual(self.project_requests("/edits/apply"), [])
        self.assertTrue(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        # without a dialog Ctrl+S applies the waiting edits
        self.focus_editor()
        self.page.keyboard.press("Control+s")
        self.wait_toast(r"^Applied", 60)
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1)
        self.assertEqual(self.status_text(), "e2e_keys · saved")


# ==== UI-FIX: toasts stay visible above modals without covering the modal header / close button ====
class ModalToastClearance(E2ETest):
    def test_sticky_toast_clears_modal_header_and_close_button(self):
        self.js("() => toast('Reopened your last workspace for demo — not saved yet.', false, { sticky: true })")
        self.wait_toast(r"Reopened your last workspace")
        for width, height in ((1440, 900), (1100, 700)):
            self.page.set_viewport_size({"width": width, "height": height})
            for mode_btn in ("#mode-tab-concept", "#mode-tab-3d"):
                self.page.click(mode_btn)
                self.page.click("#btn-open-models")
                self.wait_overlay("#models-modal-overlay", True)
                info = self.js("""() => {
                  const stack = document.getElementById('toast-stack');
                  const toastEl = stack && stack.querySelector('.toast.sticky');
                  const modal = document.getElementById('models-modal-overlay');
                  const head = modal && modal.querySelector('.models-modal-head');
                  const closeBtn = document.getElementById('btn-close-models');
                  const rT = toastEl.getBoundingClientRect();
                  const rH = head.getBoundingClientRect();
                  const rC = closeBtn.getBoundingClientRect();
                  const hit = (a, b) => !(a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom);
                  return {
                    toastZ: Number(getComputedStyle(stack).zIndex),
                    modalZ: Number(getComputedStyle(modal).zIndex),
                    overlapsHead: hit(rT, rH),
                    overlapsClose: hit(rT, rC),
                    toastBottom: Math.round(window.innerHeight - rT.bottom),
                  };
                }""")
                self.assertGreater(info["toastZ"], info["modalZ"], f"{width}x{height} {mode_btn}: toast behind modal")
                self.assertFalse(info["overlapsHead"], f"{width}x{height} {mode_btn}: toast overlaps modal header ({info})")
                self.assertFalse(info["overlapsClose"], f"{width}x{height} {mode_btn}: toast overlaps close button ({info})")
                self.page.click("#btn-close-models")
                self.wait_overlay("#models-modal-overlay", False)
# ==== /UI-FIX ====
