"""GRAB-PART / CUT-SPLIT (3D layout step 4): Grab › Part selects a whole part (a loose piece, or a
prop's found part): click it / its row in 4 Parts & Motion, click it again / empty space / Esc lets go;
the gizmo's arrows move it (one pending step per drag, one Undo step, baked by Apply); Delete is
pending (a ghost) until Apply and Undo brings it back; every found part starts as Still and its Role
is a per-part choice (props only). Cut: a selected cut splits the view in half, the side view in the
right half, and the view keeps its size."""

from harness import E2ETest, api, ws_import

ST = "LiteViewer.getPartToolState()"


class PartsBase(E2ETest):
    kind = "prop"

    def prepare(self):
        ws_import("prop.glb")  # a cart: a body and four separate wheels

    def _state(self):
        return self.editor_js(f"() => {{ const s = {ST}; return {{ on: s.on, sel: s.sel, parts: s.parts, gizmo: s.gizmo }}; }}")

    def _grab_part(self):
        if self.editor_js("uiState.editTool") != "sculpt_grab":
            self.focus_editor()
            self.page.keyboard.press("m")
            self.wait_editor("uiState.editTool === 'sculpt_grab'", 5, "Grab")
        if self.editor_js("uiState.grabMode") != "part":
            self.editor.click('.grab-mode-btn[data-grab-mode="part"]')

    def _enter_part_mode(self, n=5):
        self.goto_3d()
        if self.editor_js("document.getElementById('card-parts').classList.contains('is-collapsed')"):
            self.editor.click("#card-parts > .stage-head")
        self._grab_part()
        self.wait_editor(f"{ST}.on && {ST}.parts.length === {n}", 5, f"{n} parts in Grab › Part")

    def _body(self):
        parts = self._state()["parts"]
        return max(parts, key=lambda p: p["tris"])["id"]

    def _click_part(self, pid):
        p = self.editor_js("(id) => LiteViewer.partToolScreenOf(id)", pid)
        b = self.canvas_box()
        self.page.mouse.click(b["x"] + p["x"], b["y"] + p["y"])

    def _click_empty(self):
        b = self.canvas_box()
        self.page.mouse.click(b["x"] + 24, b["y"] + 24)

    def _row(self, pid):
        return self.editor.locator(f'#parts-list .parts-row[data-part-id="{pid}"]')

    def _sel(self):
        return self.editor_js(f"{ST}.sel")

    def _count(self):
        return self.editor_js("LiteViewer.getUnsavedEditCount().count")

    def _apply(self):
        self.editor.click("#btn-save-edits")
        self.wait_editor("!uiState.busy && !LiteViewer.hasUnsavedEdits()", 60, "Apply")
        self.wait_editor("!uiState.busy", 60)
        self.wait_mesh_loaded()


class PartSelection(PartsBase):
    viewport = {"width": 1366, "height": 768}

    def test_select_and_deselect_a_part(self):
        self._enter_part_mode()
        # Prop 3D layout hides #outfit-deck (.no-variants) and gives .viewport-pane the full right column
        prop_layout = self.editor_js("""() => {
            const p = document.getElementById('panel-3d');
            const d = document.getElementById('outfit-deck');
            const v = document.querySelector('#panel-3d > .viewport-pane').getBoundingClientRect();
            const s = document.querySelector('#panel-3d > .sidebar').getBoundingClientRect();
            return {
                noVariants: p.classList.contains('no-variants'),
                deckDisplay: getComputedStyle(d).display,
                vpLeft: v.x,
                vpWidth: v.width,
                sideRight: s.x + s.width,
            };
        }""")
        self.assertTrue(prop_layout["noVariants"], f"Prop must have .no-variants: {prop_layout}")
        self.assertEqual(prop_layout["deckDisplay"], "none", f"Prop must hide #outfit-deck: {prop_layout}")
        self.assertLessEqual(abs(prop_layout["vpLeft"] - prop_layout["sideRight"]), 4, f"Prop viewport must sit directly beside sidebar: {prop_layout}")
        self.assertGreaterEqual(prop_layout["vpWidth"], 950, f"Prop viewport must span full right column at 1366x768: {prop_layout}")
        body = self._body()
        # the options row with nothing selected: the part count only (no duplicate Find Parts, no Role / Delete)
        self.assertTrue(self.editor.is_visible("#grab-part-count"))
        self.assertIn("5 parts", self.editor.text_content("#grab-part-count"))
        self.assertFalse(self.editor.is_visible("#btn-part-delete"))
        self.assertEqual(self.editor.locator("#btn-part-find").count(), 0)
        # click it: selected (with the gizmo), its row too, and the options row shows it
        self._click_part(body)
        self.wait_editor(f"{ST}.sel === '{body}'", 5, "the clicked part selected")
        self.assertIsNotNone(self._state()["gizmo"], "a gizmo on the selected part")
        self.assertEqual(self._row(body).get_attribute("aria-selected"), "true")
        self.assertTrue(self.editor.is_visible("#btn-part-delete"))
        self.assertTrue(self.editor.is_visible("#part-role"), "a prop's part has a Role")
        self.assertEqual(self.editor.input_value("#part-role"), "none")
        self.assertIn("Del deletes", self.editor.text_content("#touchup-hint"))
        # click it again: let go
        self._click_part(body)
        self.wait_editor(f"{ST}.sel === null", 5, "click again lets go")
        self.assertEqual(self._row(body).get_attribute("aria-selected"), "false")
        # empty space lets go
        self._click_part(body)
        self.wait_editor(f"{ST}.sel === '{body}'", 5)
        self._click_empty()
        self.wait_editor(f"{ST}.sel === null", 5, "a click on empty space lets go")
        # Esc lets go; Grab stays on
        self._click_part(body)
        self.wait_editor(f"{ST}.sel === '{body}'", 5)
        self.page.keyboard.press("Escape")
        self.wait_editor(f"{ST}.sel === null", 5, "Esc lets go")
        self.assertEqual(self.editor_js("uiState.editTool"), "sculpt_grab")
        self.assertEqual(self._count(), 0, "selecting is not an edit")
        # the list: a row selects (from another tool too: Grab › Part), the same row again lets go
        self.page.keyboard.press("Escape")
        self.wait_editor("uiState.editTool === 'orbit'", 5, "Esc leaves the tool")
        wheel = [p["id"] for p in self._state()["parts"] if p["id"] != body][0]
        self._row(wheel).click()
        self.wait_editor(f"uiState.editTool === 'sculpt_grab' && uiState.grabMode === 'part' && {ST}.sel === '{wheel}'", 5,
                     "a row opens Grab › Part with that part")
        self._row(wheel).click()
        self.wait_editor(f"{ST}.sel === null", 5, "the same row again lets go")


class PartMove(PartsBase):
    def test_gizmo_move_is_pending_undoable_and_applied(self):
        self._enter_part_mode()
        body = self._body()
        self._click_part(body)
        self.wait_editor(f"{ST}.sel === '{body}' && !!{ST}.gizmo", 5)
        c0 = self.editor_js(f"{ST}.selCenter")
        g = self._state()["gizmo"]
        b = self.canvas_box()
        x0, y0 = b["x"] + g["x"]["x"], b["y"] + g["x"]["y"]
        dx, dy = g["x"]["x"] - g["centre"]["x"], g["x"]["y"] - g["centre"]["y"]
        k = 60 / max(1e-6, (dx * dx + dy * dy) ** 0.5)
        self.stroke(x0, y0, x0 + dx * k, y0 + dy * k)  # along the X arrow
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5, "one drag, one pending change")
        c1 = self.editor_js(f"{ST}.selCenter")
        self.assertGreater(c1[0] - c0[0], 0.02, "moved along +X")
        self.assertAlmostEqual(c1[1], c0[1], delta=1e-4)
        self.assertAlmostEqual(c1[2], c0[2], delta=1e-4)
        self.assertEqual(self.edit_pending_text(), "1 change")
        # one Undo step, Redo brings it back
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 0", 5, "Undo")
        self.assertAlmostEqual(self.editor_js(f"{ST}.selCenter")[0], c0[0], delta=1e-5)
        self.page.keyboard.press("Control+y")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5, "Redo")
        self.assertAlmostEqual(self.editor_js(f"{ST}.selCenter")[0], c1[0], delta=1e-5)
        # the number fields under More move it too (one more step)
        self.editor.click("#part-more > summary")
        self.editor.fill("#part-move-y", "10")
        self.editor.press("#part-move-y", "Enter")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 2", 5, "a typed move")
        self.assertAlmostEqual(self.editor_js(f"{ST}.selCenter")[1] - c1[1], 0.10, delta=1e-3)
        self.editor.click("#part-more > summary")
        # Apply bakes it: the reloaded mesh has the body where it was moved to
        self.editor_js("() => { window.__partMoveModel = editModel; return 0; }")
        self._apply()
        self.wait_editor("!!editModel && editModel !== window.__partMoveModel", 10, "applied mesh replaced")
        self.editor_js("() => { delete window.__partMoveModel; return 0; }")
        self.wait_mesh_loaded()
        self._grab_part()
        self.wait_editor(f"{ST}.on && {ST}.parts.length === 5", 10)
        # Parts metadata can refresh between browser evaluations. Select and read the
        # current body's centre together so a refresh cannot clear it between calls.
        c2 = self.wait_until(lambda: self.editor_js("""() => {
            const state = LiteViewer.getPartToolState();
            if (!state.on || state.parts.length !== 5) return null;
            const body = state.parts.reduce((a, b) => a.tris >= b.tris ? a : b);
            gpSelect(body.id);
            return LiteViewer.getPartToolState().selCenter;
        }"""), 10, "reloaded body selected")
        self.assertAlmostEqual(c2[0], c1[0], delta=2e-3, msg="the move was applied")
        self.assertAlmostEqual(c2[1], c1[1] + 0.10, delta=2e-3)


class PartDelete(PartsBase):
    def _tris(self):
        return self.editor_js("editModel.meshRecords.reduce((n, rec) => n + (rec.index ? rec.index.count : rec.posAttr.count) / 3, 0)")

    def test_delete_is_pending_undoable_and_applied(self):
        self._enter_part_mode()
        tris0 = self._tris()
        body = self._body()
        wheel = [p for p in self._state()["parts"] if p["id"] != body][0]
        self._row(wheel["id"]).click()
        self.wait_editor(f"{ST}.sel === '{wheel['id']}'", 5)
        self.focus_editor()
        self.page.keyboard.press("Delete")
        self.wait_editor(f"{ST}.parts.find((p) => p.id === '{wheel['id']}').removed", 5, "Del deletes (pending)")
        self.assertEqual(self._count(), 1)
        self.assertIn("deleted", self._row(wheel["id"]).text_content())
        self.assertEqual(self._tris(), tris0, "nothing is removed before Apply")
        # Delete flips to Restore while a pending-deleted part is selected, and clicking Restore brings it back
        self.assertFalse(self.editor.is_disabled("#btn-part-delete"))
        self.assertEqual(self.editor.text_content("#btn-part-delete").strip(), "Restore")
        self.editor.click("#btn-part-delete")
        self.wait_editor(f"!{ST}.parts.find((p) => p.id === '{wheel['id']}').removed", 5, "Restore button brings part back")
        self.assertEqual(self.editor.text_content("#btn-part-delete").strip(), "Delete")
        # Undo brings the delete back, Undo again restores cleanly
        self.page.keyboard.press("Control+z")
        self.wait_editor(f"{ST}.parts.find((p) => p.id === '{wheel['id']}').removed", 5, "Undo of Restore")
        self.page.keyboard.press("Control+z")
        self.wait_editor(f"!{ST}.parts.find((p) => p.id === '{wheel['id']}').removed && LiteViewer.getUnsavedEditCount().count === 0", 5, "Undo of Delete")
        self.assertNotIn("deleted", self._row(wheel["id"]).text_content())
        self.page.keyboard.press("Control+y")
        self.wait_editor(f"{ST}.parts.find((p) => p.id === '{wheel['id']}').removed", 5, "Redo")
        self.page.keyboard.press("Control+z")
        self.wait_editor(f"!{ST}.parts.find((p) => p.id === '{wheel['id']}').removed", 5)
        self._row(wheel["id"]).click()  # lets go (it was still selected)
        self._row(wheel["id"]).click()
        self.wait_editor(f"{ST}.sel === '{wheel['id']}'", 5)
        self.editor.click("#btn-part-delete")
        self.wait_editor(f"{ST}.parts.find((p) => p.id === '{wheel['id']}').removed", 5, "the Delete button")
        # Apply: the part is gone
        self._apply()
        self.assertEqual(self._tris(), tris0 - wheel["tris"])
        self._grab_part()
        self.wait_editor(f"{ST}.on && {ST}.parts.length === 4", 10, "4 parts left")


class PartRoles(PartsBase):
    def test_suggested_names_keep_named_parts_and_suggested_cuts_confirm_once(self):
        self._enter_part_mode()
        self.editor.click("#btn-parts-detect")
        self.wait_editor("partsUi.st?.baked && !uiState.busy")
        self.editor_js("""() => partsPost("prop.parts_edit", {
            parts: [{id: partsUi.st.root, name: "Chassis"}]
        })""")
        self.editor.click("#btn-parts-use-suggested")
        self.wait_editor("!partsUi.inFlight && $('parts-names-bar').hidden")
        self.assertEqual(self.editor.locator("#parts-list .parts-row").count(), 5)
        self.assertIn("Chassis", self.editor.inner_text("#parts-list"))

        self.editor_js("""() => {
            runEditorJob = async (label, action, args) => {
                if (action === "prop.parts_suggest_cuts") return {
                    variant: partsOutfitId(), textured: true, can_carve: true,
                    cuts: [{id: "lid", default_on: true, cut: {
                        eye: [0, 0, 1], r0: [-1, 0, -1], r1: [1, 0, -1], dmin: 0, dmax: 1
                    }}]
                };
                if (action === "mesh.knife.set") window.requestedCuts = args.cuts;
            };
        }""")
        self.editor.click("#parts-fix > summary")
        self.editor.click("#btn-parts-suggest")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1")
        self.editor.click("#btn-parts-cuts-close")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 0")
        self.wait_editor("!LiteViewer.getUnsavedEditCount().dirty", 5, "a dismissed suggestion leaves no change")
        self.editor.click("#btn-parts-suggest")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1")
        for other_edit in (False, True):
            if other_edit:
                self.editor_js("partsMovePivot(partsUi.st.root, {pivot: [0, 0, 0]})")
            self.editor.click("#btn-parts-cuts-apply")
            self.wait_choice("Cut the textured mesh")
            self.choose("Apply Cuts & Find Parts")
            if other_edit:
                self.wait_choice("Unsaved touch-ups")
                self.assertIn("1 unsaved 3D touch-up", self.page.inner_text("#choice-modal-overlay"))
                self.choose("Apply & Continue")
            self.wait_until(lambda: self.choice_open() or self.editor_js("!!window.requestedCuts"))
            self.assertFalse(self.choice_open())
            self.assertEqual(self.editor_js("window.requestedCuts.length"), 1)
            self.editor_js("window.requestedCuts = null")

    def test_prop_size_and_texture_choices(self):
        self.goto_3d()
        self.assertTrue(self.editor.locator("#prop-size-preset option[value=car]").count())
        self.assertEqual(self.editor.locator("#paint-source button").all_inner_texts(), ["Clean View", "Concept"])

    def test_parts_start_still_and_take_a_role(self):
        self._enter_part_mode()
        self.editor.click("#btn-parts-detect")
        self.wait_editor("partsUi.st && partsUi.st.has_parts && partsUi.st.baked && !uiState.busy", 60, "parts found")
        self.wait_mesh_loaded()
        self.wait_editor(f"{ST}.parts.length === 5", 10)
        roles = self.editor_js("partsUi.st.parts.map((p) => p.role)")
        self.assertTrue(all(r in ("none", "root") for r in roles), f"every part starts still: {roles}")
        rows = self.editor.locator("#parts-list .parts-row .parts-row-role").all_text_contents()
        self.assertEqual(rows, ["still"] * 5)
        wheel = self.editor_js("partsUi.st.parts.find((p) => p.role !== 'root').id")
        self._row(wheel).click()
        self.wait_editor(f"{ST}.sel === '{wheel}'", 5)
        self.assertEqual(self.editor.input_value("#part-role"), "none")
        self.assertFalse(self.editor.is_visible("#part-motion-fields"), "no axis / range for a still part")
        self.editor.select_option("#part-role", "wheel")
        self.wait_editor(f"partsUi.st.parts.find((p) => p.id === '{wheel}').role === 'wheel' && !uiState.busy", 30, "the role saved")
        self.wait_editor(f"document.querySelector('#parts-list .parts-row[data-part-id=\"{wheel}\"] .parts-row-role').textContent === 'wheel'", 10)
        self.assertEqual(self.editor.input_value("#part-role"), "wheel")
        self.wait_editor("[...document.getElementById('anim-select').options].some((o) => o.value === 'Drive')", 10, "the role's clip is in the menu")
        self.editor.click("#part-more > summary")
        self.assertTrue(self.editor.is_visible("#part-motion-fields"), "a moving part's axis and range under More")
        self.editor_js("LiteViewer.setPartTestAngle(partsUi.primary, 75)")
        self.assertIsNone(self.editor_js(f"{ST}.gizmo"))
        self.assertFalse(self.editor_js("partTool.ov.sel.visible || LiteViewer.getPartsViewState().gizmo"))
        self.editor_js("LiteViewer.resetPartTest()")
        self.assertTrue(self.editor_js(f"{ST}.gizmo !== null && partTool.ov.sel.visible"))
        # and back to Still
        self.editor.click("#part-more > summary")
        self.editor.select_option("#part-role", "none")
        self.wait_editor(f"partsUi.st.parts.find((p) => p.id === '{wheel}').role === 'none' && !uiState.busy", 30)


class CharacterParts(E2ETest):
    def prepare(self):
        ws_import()  # the humanoid box character: one piece

    def test_a_character_has_parts_but_no_roles(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("m")
        self.wait_editor("uiState.editTool === 'sculpt_grab'", 5)
        self.editor.click('.grab-mode-btn[data-grab-mode="part"]')
        self.wait_editor(f"{ST}.on && {ST}.parts.length >= 1", 5)
        self.assertEqual(self.editor.locator("#btn-part-find").count(), 0, "no duplicate Find Parts button")
        n_parts = self.editor_js(f"{ST}.parts.length")
        if n_parts < 2:
            self.assertNotIn("Del deletes", self.editor.text_content("#touchup-hint"))
        else:
            self.assertIn("Del deletes", self.editor.text_content("#touchup-hint"))
        pid = self.editor_js(f"{ST}.parts[0].id")
        self.editor_js("(id) => LiteViewer.selectToolPart(id, true)", pid)
        self.wait_editor("!document.getElementById('grab-part-sel').hidden", 5)
        self.assertFalse(self.editor.is_visible("#part-role"), "no Role on a character")
        self.assertTrue(self.editor.is_visible("#grab-part-name"))


class CutSideView(E2ETest):
    def prepare(self):
        ws_import()
        api("/api/plugins/lowpoly/mesh/remesh-solid", {})

    def _box(self, sel):
        return self.editor.locator(sel).first.bounding_box()

    def test_side_view_splits_the_view_and_keeps_its_size(self):
        self.goto_3d()
        view0 = self._box(".viewport-view")
        canvas0 = self.canvas_box()
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5, "Cut tool")
        b = canvas0
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] * 0.45
        self.page.keyboard.down("Control")
        self.stroke(cx - 120, cy, cx + 120, cy)
        self.page.keyboard.up("Control")
        self.wait_editor("knife.selKind === 'pending'", 5, "the new line selected")
        self.wait_editor("knife.inset && knife.inset.t === 1", 5, "the split slid in")
        self.assertIn("Side view · ", self.editor.text_content(".knife-inset-title"))
        # the side view is the right half of the same view, not a box over it; the view keeps its size
        self.assertEqual(self._box(".viewport-view"), view0)
        self.assertEqual(self.canvas_box(), canvas0)
        pane = self._box(".knife-split")
        self.assertAlmostEqual(pane["x"], canvas0["x"] + canvas0["width"] / 2, delta=2)
        self.assertAlmostEqual(pane["x"] + pane["width"], canvas0["x"] + canvas0["width"], delta=1)
        self.assertAlmostEqual(pane["y"], canvas0["y"], delta=1)
        self.assertAlmostEqual(pane["height"], canvas0["height"], delta=1)
        # the main view moved into the left half (its frustum shifted, same size)
        off = self.editor_js("camera.view && camera.view.enabled ? camera.view.offsetX / camera.view.fullWidth : 0")
        self.assertAlmostEqual(off, 0.25, delta=0.01)
        # a drag on empty space in the side view turns the main view, as in the left half
        pos0 = self.editor_js("camera.position.toArray()")
        side = self._box(".knife-split .knife-inset-view")
        x0, y0 = side["x"] + side["width"] - 20, side["y"] + 20
        self.stroke(x0, y0, x0 - 80, y0)
        pos1 = self.editor_js("camera.position.toArray()")
        self.assertNotEqual(pos0, pos1, "orbiting works in the side view")
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        self.assertEqual(self.edit_pending_text(), "1 change")
        # letting go of the cut slides it out: the main view is whole again
        self.page.keyboard.press("Escape")
        self.wait_editor("knife.selKind === null", 5)
        self.wait_editor("knife.inset.t === 0 && !knife.inset.shown", 5, "the split slid out")
        self.assertFalse(self.editor_js("!!(camera.view && camera.view.enabled)"))
        self.assertEqual(self.canvas_box(), canvas0)
        self.assertEqual(self._box(".viewport-view"), view0)
        # re-selecting the cut and pressing Delete removes it (and Ctrl+Z brings it back)
        self.editor_js("LiteViewer.selectPendingKnifeCut(0)")
        self.wait_editor("knife.selKind === 'pending'", 5)
        self.page.keyboard.press("Delete")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 0 && knife.selKind === null", 5, "Del removes the selected cut")
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1", 5, "Undo restores the deleted cut")

    def test_vertex_drag_reorients_plane_with_opposite_corner_pinned(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5)
        b = self.canvas_box()
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] * 0.45
        self.page.keyboard.down("Control")
        self.stroke(cx - 110, cy, cx + 110, cy)
        self.page.keyboard.up("Control")
        self.wait_editor("knife.selKind === 'pending'", 5)
        # Orbit to a 3/4 view so all four corners of the cut quad are clearly separated on screen
        self.editor_js("LiteViewer.setCameraView(30, 35)")
        self.wait_editor("knife.inset && knife.inset.t === 1", 5)
        c0 = self.editor_js("() => knifeCorners(knife.selData).map((v) => v.toArray())")
        # Clean rectangle: near edge width matches far edge width
        w_near = sum((c0[1][i] - c0[0][i]) ** 2 for i in range(3)) ** 0.5
        w_far = sum((c0[2][i] - c0[3][i]) ** 2 for i in range(3)) ** 0.5
        self.assertAlmostEqual(w_near, w_far, delta=w_near * 0.08, msg="cut starts as a clean rectangle")
        # Grab corner 0 in the main view and drag it up: opposite corner (2) stays pinned and plane tilts in 3D
        sc0 = self.editor_js("""() => {
          currentGroup.updateMatrixWorld(true);
          const p = knifeCorners(knife.selData)[0].clone().applyMatrix4(currentGroup.matrixWorld).project(camera);
          const r = renderer.domElement.getBoundingClientRect();
          return { x: r.left + ((p.x + 1) / 2) * r.width, y: r.top + ((1 - p.y) / 2) * r.height };
        }""")
        self.editor_stroke(sc0["x"], sc0["y"], sc0["x"], sc0["y"] - 70)
        c1 = self.editor_js("() => knifeCorners(knife.selData).map((v) => v.toArray())")
        # Corner 0 moved noticeably upward
        self.assertGreater(c1[0][1] - c0[0][1], 0.05, f"corner 0 should lift: {c0[0]} -> {c1[0]}")
        # Adjacent corners (1 and 3) stayed anchored near their starting height while corner 0 lifted
        self.assertLess(abs(c1[1][1] - c0[1][1]), 0.03, f"adjacent corner 1 should stay near start height: {c0[1]} -> {c1[1]}")
        self.assertLess(abs(c1[3][1] - c0[3][1]), 0.03, f"adjacent corner 3 should stay near start height: {c0[3]} -> {c1[3]}")
        # Far-left corner 3 did NOT move with corner 0 (plane pitched freely, not locked to r0 edge)
        self.assertGreater((c1[0][1] - c0[0][1]) - (c1[3][1] - c0[3][1]), 0.05, "plane should pitch freely, not lock corner 3 to corner 0")
        # Dragging the mint rotation handle in the side view spins the cut around its normal axis
        r0 = self.editor_js("""() => {
          const r = knifeToRect(knife.selData);
          const rh = knifeRotHandlePoints(knife.selData);
          const v = knifeInsetView();
          currentGroup.updateMatrixWorld(true);
          const p = rh.tip.clone().applyMatrix4(currentGroup.matrixWorld).project(v.camera);
          const c = r.M.clone().applyMatrix4(currentGroup.matrixWorld).project(v.camera);
          return {
            M: r.M.toArray(), n: r.n.toArray(), u: r.u.toArray(), w: r.halfW, l: r.halfL,
            hx: v.rect.left + ((p.x + 1) / 2) * v.rect.width,
            hy: v.rect.top + ((1 - p.y) / 2) * v.rect.height,
            cx: v.rect.left + ((c.x + 1) / 2) * v.rect.width,
            cy: v.rect.top + ((1 - c.y) / 2) * v.rect.height,
          };
        }""")
        # drag handle sideways around the center to rotate ~45+ degrees
        self.editor_stroke(r0["hx"], r0["hy"], r0["cx"] + 80, r0["cy"])
        r1 = self.editor_js("""() => {
          const r = knifeToRect(knife.selData);
          return { M: r.M.toArray(), n: r.n.toArray(), u: r.u.toArray(), w: r.halfW, l: r.halfL };
        }""")
        # Normal and center stayed fixed while u rotated noticeably in-plane
        dot_n = abs(sum(r0["n"][i] * r1["n"][i] for i in range(3)))
        dot_u = abs(sum(r0["u"][i] * r1["u"][i] for i in range(3)))
        d_m = sum((r0["M"][i] - r1["M"][i]) ** 2 for i in range(3)) ** 0.5
        self.assertGreater(dot_n, 0.999, f"plane normal must stay fixed: {r0['n']} vs {r1['n']}")
        self.assertLess(d_m, 0.01, f"center must stay fixed, moved {d_m}")
        self.assertLess(dot_u, 0.85, f"rectangle should rotate around normal, dot_u={dot_u}")
        self.assertAlmostEqual(r0["w"], r1["w"], delta=0.01)
        self.assertAlmostEqual(r0["l"], r1["l"], delta=0.01)
