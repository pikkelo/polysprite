"""ONE-EDIT-MODEL: every 3D tool's edits are pending until the one Apply; one Undo / Redo history
across tools (and back over the last Apply); Discard can be undone; Esc and tool switches never drop
pending work; Save applies first; leaving the 3D screen with pending edits asks first."""

import base64
import json
import shutil
from pathlib import Path

from PIL import Image

from harness import (ARTIFACTS_DIR, E2ETest, Suite, api, fixture, known_bug, open_project_path, stand_in_engine,
                     ws_concept, ws_import, ws_rig, ws_save)


def editor_state():
    state = api("/api/plugins/lowpoly/editor/state")
    return {**state, "undo": api("/state")["undo"]}

JOINT_SCREEN_JS = """(i) => {
  const s = jointState.spheres[i]; const v = new THREE.Vector3();
  s.getWorldPosition(v); v.project(camera);
  const r = renderer.domElement.getBoundingClientRect();
  return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height };
}"""


class EditModelBase(E2ETest):
    def prepare(self):
        ws_import()

    def blur(self):
        self.focus_editor()

    def _count(self):
        return self.editor_js("LiteViewer.getUnsavedEditCount().count")

    def _paint(self, dx=30, oy=-20):
        self.blur()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "Paint tool")
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#ff00ff', size: 40, strength: 1 }); return 0; }")
        n = self._count()
        self.center_stroke(dx=dx, oy=oy)
        self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {n + 1}", 5, "the paint stroke")

    def _sculpt(self):
        self.blur()
        self.page.keyboard.press("s")
        self.wait_editor("uiState.editTool === 'sculpt_smooth'", 5, "Smooth tool")
        self.editor_js("() => { LiteViewer.setBrushOptions({ size: 70, strength: 1 }); return 0; }")  # the box fixture has few vertices
        n = self._count()
        self.center_stroke(dx=25, oy=-50)
        self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {n + 1}", 5, "the sculpt stroke")

    def _cut_line(self):
        self.blur()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5, "Cut tool")
        n = self._count()
        b = self.canvas_box()
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] * 0.45
        self.page.keyboard.down("Control")  # Ctrl+drag starts off the mesh
        self.stroke(cx - 120, cy, cx + 120, cy)
        self.page.keyboard.up("Control")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1", 5, "a drawn cut line")
        self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {n + 1}", 5, "the line counted")

    def _texture_pixel(self):
        """A digest of the live texture (to see paint come and go)."""
        return self.editor_js("""() => { const d = editModel.liveImageData.data; let h = 0;
            for (let i = 0; i < d.length; i += 97) h = (h * 31 + d[i]) >>> 0; return h; }""")

    def _positions(self):
        return self.editor_js("""() => { const p = editModel.worldPositions; let h = 0;
            for (let i = 0; i < p.length; i += 7) h = (h * 31 + Math.round(p[i] * 1e5)) >>> 0; return h; }""")


class CrossToolHistory(EditModelBase):
    cpu_rig = True
    def prepare(self):
        ws_import()
        ws_rig()

    def test_paint_sculpt_joint_undo_in_reverse_order(self):
        self.goto_3d()
        tex0, pos0 = self._texture_pixel(), self._positions()
        self._paint()
        tex1 = self._texture_pixel()
        self.assertNotEqual(tex0, tex1)
        self._sculpt()
        pos1 = self._positions()
        self.assertNotEqual(pos0, pos1)
        # a joint move
        self.blur()
        self.page.keyboard.press("j")
        self.wait_editor("uiState.editTool === 'joints' && jointState && jointState.spheres.length > 5 && jointGizmoGroup.visible", 15, "Joints tool")
        self.page.wait_for_timeout(300)
        j0 = self.editor_js("Array.from(LiteViewer.getJointPositions()[3])")
        pt = self.editor_js(JOINT_SCREEN_JS, 3)
        box = self.page.locator("iframe[data-page=editor3d]").bounding_box()
        x, y = pt["x"] + box["x"], pt["y"] + box["y"]
        self.stroke(x, y, x + 25, y - 15)
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 3", 5, "the joint move")
        self.assertNotEqual(self.editor_js("Array.from(LiteViewer.getJointPositions()[3])"), j0)
        self.assertEqual(self.edit_pending_text(), "3 changes")
        # Undo walks back across the tools, newest first (from the Joints tool)
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 2", 5)
        self.assertEqual(self.editor_js("Array.from(LiteViewer.getJointPositions()[3])"), j0, "the joint goes back first")
        self.assertEqual(self._positions(), pos1)
        self.editor.click("#btn-edit-undo")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5)
        self.assertEqual(self._positions(), pos0, "then the sculpt")
        self.assertEqual(self._texture_pixel(), tex1)
        self.page.keyboard.press("Control+z")
        self.wait_editor("!LiteViewer.hasUnsavedEdits()", 5)
        self.assertEqual(self._texture_pixel(), tex0, "then the paint")
        self.assertEqual(self.edit_pending_text(), "No changes")
        # Redo (Ctrl+Shift+Z and Ctrl+Y) forward again in order
        self.page.keyboard.press("Control+Shift+z")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5)
        self.assertEqual(self._texture_pixel(), tex1)
        self.page.keyboard.press("Control+y")
        self.page.keyboard.press("Control+y")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 3", 5)
        self.assertEqual(self._positions(), pos1)
        self.assertNotEqual(self.editor_js("Array.from(LiteViewer.getJointPositions()[3])"), j0)
        # leaving and re-entering Joints keeps the moved joint and its step
        self.page.keyboard.press("b")
        self.page.wait_for_timeout(400)
        self.page.keyboard.press("j")
        self.wait_editor("uiState.editTool === 'joints' && jointGizmoGroup && jointGizmoGroup.visible", 15)
        self.page.wait_for_timeout(400)
        self.assertEqual(self._count(), 3)
        self.assertNotEqual(self.editor_js("Array.from(LiteViewer.getJointPositions()[3])"), j0)


class DiscardAndTools(EditModelBase):
    def prepare(self):
        super().prepare()
        api("/api/plugins/lowpoly/mesh/remesh-solid", {})

    def test_discard_can_be_undone(self):
        self.goto_3d()
        tex0, pos0 = self._texture_pixel(), self._positions()
        self._paint()
        self._sculpt()
        tex1, pos1 = self._texture_pixel(), self._positions()
        self.editor.click("#btn-edit-reset")
        self.wait_editor("!LiteViewer.hasUnsavedEdits()", 5, "Discard")
        self.assertEqual(self.edit_pending_text(), "No changes")
        self.assertEqual((self._texture_pixel(), self._positions()), (tex0, pos0))
        self.assertTrue(self.editor.is_disabled("#btn-save-edits"))
        self.assertFalse(self.editor.is_disabled("#btn-edit-undo"), "Discard can be undone")
        self.editor.click("#btn-edit-undo")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 2", 5, "Undo of Discard")
        self.assertEqual((self._texture_pixel(), self._positions()), (tex1, pos1))
        # each brought-back step undoes on its own again
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5)
        self.assertEqual(self._positions(), pos0)
        self.page.keyboard.press("Control+y")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 2", 5)
        # Redo of the Discard
        self.editor.click("#btn-edit-reset")
        self.wait_editor("!LiteViewer.hasUnsavedEdits()", 5)
        self.editor.click("#btn-edit-undo")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 2", 5)
        self.editor.click("#btn-edit-redo")
        self.wait_editor("!LiteViewer.hasUnsavedEdits()", 5, "Redo discards again")
        self.assertEqual((self._texture_pixel(), self._positions()), (tex0, pos0))

    def test_esc_and_tool_switches_keep_a_drawn_cut_line(self):
        self.goto_3d()
        self._cut_line()
        self.assertTrue(self.editor_js("knife.selKind === 'pending'"), "a new line is selected to fine-tune")
        # Esc 1: lets go of the selected line; the Cut tool stays on
        self.page.keyboard.press("Escape")
        self.wait_editor("knife.selKind === null", 5, "selection cleared")
        self.assertTrue(self.editor_js("uiState.knifeOn"))
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        # Esc 2: leaves the tool; the line stays, drawn on the model, and still counts
        self.page.keyboard.press("Escape")
        self.wait_editor("!uiState.knifeOn", 5, "left the Cut tool")
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        self.assertTrue(self.editor_js("knife.group.visible"), "the drawn line stays visible")
        self.assertEqual(self.edit_pending_text(), "1 change")
        # Paint, then back to Cut: the line is still there
        self._paint()
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        self.blur()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5)
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        self.assertTrue(self.editor_js("knife.selKind === 'pending'"), "back in Cut, the drawn line is picked up again")
        self.assertEqual(self.edit_pending_text(), "2 changes")
        # one history: Undo takes the paint stroke, then the line (from inside the Cut tool)
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5)
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 0 && !LiteViewer.hasUnsavedEdits()", 5, "the line undone")
        self.page.keyboard.press("Control+y")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1", 5, "the line redone")

    def test_stop_keeps_paint_pending_until_apply_again(self):
        self.goto_3d()
        self._paint()
        painted = self._texture_pixel()
        pending = self.edit_pending_text()
        hold = []
        self.page.route("**/api/lite/edits/apply", lambda route: hold.append(route), times=1)
        self.editor.click("#btn-save-edits")
        self.wait_until(lambda: hold, 10, "Apply to start")
        self.page.click("#btn-stop")
        hold[0].fulfill(json={"interrupted": True})
        self.wait_toast(r"^Stopped\.$")
        self.wait_editor("!uiState.busy")
        self.assertFalse(self.error_toasts())
        self.assertEqual(self._count(), 1)
        self.assertEqual(self.edit_pending_text(), pending)
        self.assertEqual(self._texture_pixel(), painted)
        self.assertFalse(editor_state()["variants"][0]["has_final_mesh"])

        self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied", 60)
        self.wait_editor("!uiState.busy", 60)
        self.assertEqual(self._count(), 0)
        self.assertTrue(editor_state()["variants"][0]["has_final_mesh"])
        self.assertEqual(self._texture_pixel(), painted)

    def test_failed_apply_keeps_every_edit_pending(self):
        """An imported mesh can't be re-carved: the cut step fails, the touch-ups saved before it are
        put back, and the view keeps every edit pending (nothing reloaded, nothing lost)."""
        self.allow_console(r"status of 400.*edits/apply")
        self.goto_3d()
        self.page.route("**/api/lite/edits/apply", lambda r: r.fulfill(
            status=400, content_type="application/json", body='{"detail": "Could not apply cuts: Test: cut failed."}'))
        self._paint()
        self._cut_line()
        tex1 = self._texture_pixel()
        can_undo0 = api("/state")["undo"]["can_undo"]
        self.editor.click("#btn-save-edits")
        msg = self.wait_toast(r"Could not apply", 30, error=True)
        self.assertIn("Test: cut failed.", msg)
        self.wait_editor("!uiState.busy", 30)
        self.assertEqual(self._count(), 2, "both edits still pending")
        self.assertEqual(self._texture_pixel(), tex1)
        self.assertEqual(self.editor_js("LiteViewer.getKnifeCuts().length"), 1)
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1, "one shared Apply request")
        self.assertEqual(self.project_requests("/mesh/save-edits", "POST"), [])
        o = editor_state()["variants"][0]
        self.assertFalse(o["has_final_mesh"], "the saved paint was put back")
        self.assertEqual(api("/state")["undo"]["can_undo"], can_undo0)


class ApplyUndoSave(EditModelBase):
    def prepare(self):
        ws_import()
        ws_save("e2e_apply")

    def test_undo_after_apply_and_redo(self):
        self.goto_3d()
        self.assertEqual(self.status_text(), "e2e_apply · saved")
        self._paint()
        self._sculpt()
        tex1, pos1 = self._texture_pixel(), self._positions()
        self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied 2 changes\.", 60)
        self.wait_mesh_loaded()
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        st = editor_state()
        self.assertTrue(st["variants"][0]["has_final_mesh"])
        self.assertTrue(st["undo"]["can_undo"])
        self.assertEqual(self.status_text(), "e2e_apply · saved")
        self.assertTrue(self.editor_js("uiState.loadedMeshUrl.includes('/asset/variant/textured_mesh.glb')"))
        self.assertEqual(self._texture_pixel(), tex1)
        # The history snapshot can lag behind the action.
        self.editor_js("uiState.applyHistory.undo_label = 'Render the icons'")
        self.assertFalse(self.editor.is_disabled("#btn-edit-undo"))
        self.page.keyboard.press("Control+z")
        self.wait_toast(r"Undone: the last Apply", 30)
        self.wait_mesh_loaded()
        st = editor_state()
        self.assertFalse(st["variants"][0]["has_final_mesh"], "back to the mesh before the Apply")
        self.assertTrue(st["undo"]["can_redo"])
        self.assertTrue(self.editor_js("uiState.loadedMeshUrl.match(/\\/(base|uv)_mesh\\.glb\\?/)"))
        self.assertNotEqual(self._positions(), pos1)
        self.assertEqual(self.status_text(), "e2e_apply · saved")
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        # Redo: the applied outfit again
        self.editor.click("#btn-edit-redo")
        self.wait_toast(r"Redone: the last Apply", 30)
        self.wait_mesh_loaded()
        self.assertTrue(editor_state()["variants"][0]["has_final_mesh"])
        self.assertEqual(self._texture_pixel(), tex1)
        self.assertEqual(self._positions(), pos1)
        self.assertEqual(self.status_text(), "e2e_apply · saved")
        # older applies are final: a new edit and Apply replaces the pair; another change drops it
        api("/api/plugins/lowpoly/variants/update", {"variant": "default", "name": "Renamed"})
        self.assertFalse(api("/state")["undo"]["can_undo"])

    def test_ctrl_s_applies_pending_changes(self):
        """Projects save as they change: Ctrl+S applies the edits waiting for Apply."""
        self.goto_3d()
        self._paint()
        self.page.keyboard.press("Control+s")
        self.wait_toast(r"^Applied", 60)
        self.wait_editor("!uiState.busy", 60)
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        self.assertEqual(self.status_text(), "e2e_apply · saved")
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1)
        self.assertTrue(editor_state()["variants"][0]["has_final_mesh"])
        self.page.keyboard.press("Control+s")  # nothing waiting: nothing sent
        self.page.wait_for_timeout(300)
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1)

    def test_leaving_with_pending_edits_asks_first(self):
        self.goto_3d()
        self._paint()
        self._paint(oy=-50)
        self.assertEqual(self._count(), 2)
        self.click_mode('concept')
        self.wait_choice("Apply your changes")
        self.assertIn("unapplied changes", self.page.locator("#choice-modal-msg").text_content())
        self.choose("Cancel")
        self.assertEqual(self.js("uiState.activeMode"), "3d")
        self.assertTrue(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        # Discard: goes, and the discard is one step Undo brings back
        self.click_mode('concept')
        self.wait_choice("Apply your changes")
        self.choose("Discard Changes")
        self.wait_js("uiState.activeMode === 'concept'", 5)
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.goto_3d()
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5, "the discarded stroke back")
        # Apply: applied, then the tab changes
        self.click_mode('concept')
        self.wait_choice("Apply your changes")
        self.choose("Apply")
        self.wait_js("uiState.activeMode === 'concept' && !uiState.busy", 60)
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        self.assertTrue(editor_state()["variants"][0]["has_final_mesh"])
        # A new project with pending edits: Apply them or Discard them first
        self.goto_3d()
        self._paint(oy=20)
        self.page.click("#btn-new-proj")
        self.page.click('#new-proj-menu [data-new-kind="character"]')
        self.wait_choice("Apply your edits")
        self.assertIn("waiting for Apply", self.page.locator("#choice-modal-msg").text_content())
        self.choose("Cancel")
        self.assertTrue(self.editor_js("LiteViewer.hasUnsavedEdits()"))


class DensityApply(EditModelBase):
    def test_density_stroke_is_pending_until_apply_then_rebuilds(self):
        self.goto_3d()
        self.blur()
        self.page.keyboard.press("d")
        self.wait_editor("uiState.editTool === 'detail'", 5, "Density tool")
        self.editor_js("() => { LiteViewer.setBrushOptions({ size: 60 }); return 0; }")
        self.center_stroke(dx=30, oy=-40)
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5, "the density stroke")
        self.page.wait_for_timeout(500)
        self.assertEqual(self.project_requests("/mesh/detail-stamps", "POST"), [], "nothing saved per stroke")
        self.assertEqual(self.edit_pending_text(), "1 change")
        self.editor.click("#btn-save-edits")
        try:
            self.wait_choice(timeout=3)  # a rebuild may ask first
            self.page.locator("#choice-modal-actions button.primary").first.click()
        except AssertionError:
            pass
        self.wait_toast(r"^Applied 1 change", 90)
        self.wait_mesh_loaded(60)
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1)
        self.assertEqual(self.project_requests("/mesh/detail-stamps", "POST"), [])
        self.assertEqual(self.project_requests("/mesh/redecimate", "POST"), [])
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        self.assertGreater(len(api("/api/plugins/lowpoly/mesh/detail-stamps?variant=default")["stamps"]), 0)
        self.assertTrue(api("/state")["undo"]["can_undo"])
        # Undo past the Apply: the stamps are gone again
        self.page.keyboard.press("Control+z")
        self.wait_toast(r"Undone: the last Apply", 60)
        self.wait_mesh_loaded(60)
        self.assertEqual(api("/api/plugins/lowpoly/mesh/detail-stamps?variant=default")["stamps"], [])

    def test_rebuild_choices_keep_apply_or_discard_the_pending_stroke(self):
        self.goto_3d()
        self.editor_js("() => setStageCardCollapsed(document.getElementById('card-step-mesh'), false)")
        self.editor.get_by_text("Fix Shape & Mesh Options", exact=True).click()
        rebuild = self.editor.locator("#btn-redecimate")
        self._paint()
        rebuild.click()
        self.wait_choice("Unsaved touch-ups")
        self.choose("Cancel")
        self.assertEqual(self._count(), 1)
        self.assertFalse(self.project_requests("/mesh/redecimate", "POST"))

        rebuild.click()
        self.wait_choice("Unsaved touch-ups")
        self.choose("Discard Changes")
        self.wait_toast(r"^Re-decimated", 60)
        self.wait_mesh_loaded()
        self.assertEqual(self._count(), 0)
        self.assertFalse(self.project_requests("/edits/apply", "POST"))

        self._paint()
        rebuild.click()
        self.wait_choice("Unsaved touch-ups")
        with self.page.expect_response("**/api/plugins/lowpoly/mesh/redecimate", timeout=60000) as done:
            self.choose("Apply & Continue")
        self.assertEqual(done.value.status, 200, done.value.json())
        self.wait_idle(60)
        self.assertEqual(self._count(), 0)
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1)
        self.assertEqual(len(self.project_requests("/mesh/redecimate", "POST")), 2)

    def test_texture_relayout_without_cached_views_keeps_pending_edits_on_cancel(self):
        view = base64.b64encode(Path(fixture("concept.png")).read_bytes()).decode("ascii")
        api("/api/plugins/lowpoly/texture/bake", {"views": [view] * 6}, timeout=120)
        self.goto_3d()
        self.editor.click('[data-tool="detail"]')
        self.editor.click('[data-detail-target="texture"]')
        self.center_stroke(dx=30, oy=-40)
        self.wait_editor("LiteViewer.getDirtyFlags().dirtyTexel", 10, "texture-density stroke")
        self.editor.click("#btn-save-edits")
        self.wait_choice("No cached bake views")
        self.choose("Cancel")
        self.assertEqual(self._count(), 1)
        self.assertFalse(self.project_requests("/edits/apply", "POST"))

        self.editor.click("#btn-save-edits")
        self.wait_choice("No cached bake views")
        self.choose("Apply Anyway")
        self.wait_toast(r"^Applied 1 change", 60)
        self.wait_mesh_loaded()
        result = api("/api/plugins/lowpoly/mesh/texel-stamps?variant=default")
        self.assertTrue(result["applied"])
        self.assertGreater(result["count"], 0)


class PictureMode(EditModelBase):
    viewport = {"width": 1366, "height": 768}
    CAMERAS = [[0, 0], [0, 90], [0, 180], [0, 270], [90, 0], [-90, 180]]

    def prepare(self):
        ws_import(decimate=True)
        self.outfit = Path(Suite.engine.sandbox, "projects", open_project_path(), "variants/default/lowpoly")
        painted = self.outfit / "views/painted"
        painted.mkdir(parents=True)
        for i in range(len(self.CAMERAS)):
            shutil.copy(fixture("concept.png"), painted / f"view_{i}.png")
        shutil.copy(fixture("concept.png"), self.outfit / "tpose.png")
        (self.outfit / "views/cameras.json").write_text(json.dumps({"views": self.CAMERAS}))
        (self.outfit / "mv_views.json").write_text(
            json.dumps([{"file": f"views/painted/view_{i}.png"} for i in range(len(self.CAMERAS))]))
        api("/api/plugins/lowpoly/texture/bake", {}, timeout=120)

    def view_pixel(self, index):
        with Image.open(self.outfit / f"views/painted/view_{index}.png") as im:
            return im.convert("RGBA").getpixel((im.width // 2, im.height // 2))

    def paint_center(self):
        self.wait_editor("$('pic-frame').classList.contains('is-paint-open')", 5, "Paint on the picture")
        box = self.editor.locator("#pic-frame .pixel-paint-canvas").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.stroke(x - 15, y, x + 15, y)

    def test_painted_views_apply_with_one_bake_and_one_undo(self):
        self.goto_3d()
        self.editor.click("#views-grid .vt[data-pic-idx='0']")
        self.editor.click("#views-grid .vt[data-pic-idx='0'] .vt-zoom")
        self.wait_editor("uiState.mvPreviewOpen && uiState.mvPreviewMode === 'cube'")
        self.page.keyboard.press("ArrowRight")
        self.assertEqual(self.editor_js("picItem().label"), "Front")
        self.editor.click("[data-mv-mode='flat']")
        before = self.editor_js("uiState.mvPreviewIdx")
        self.page.keyboard.press("ArrowRight")
        self.assertNotEqual(self.editor_js("uiState.mvPreviewIdx"), before)
        self.page.keyboard.press("Escape")
        self.wait_editor("!uiState.mvPreviewOpen")
        self.assertEqual(self.editor_js("picItem().label"), "Front")
        self.editor.click("#pic-rail [data-pic-tool='paint']")
        # opening Paint picks the first palette color
        self.wait_editor("$('pic-frame').classList.contains('is-paint-open')", 5, "Paint on the picture")
        self.editor_js("() => { paintState.color = '#ff00ff'; paintState.size = 8; }")
        self.paint_center()
        self.wait_editor("$('edit-pending').textContent === '1 change'", 5)
        self.page.keyboard.press("Control+z")
        self.wait_editor("$('edit-pending').textContent === 'No changes'", 5)
        self.page.keyboard.press("Control+y")
        self.wait_editor("$('edit-pending').textContent === '1 change'", 5)
        self.editor.click("#pic-strip .pic-tile[title='Back']")
        self.paint_center()
        self.wait_editor("$('edit-pending').textContent === '2 changes'", 5)

        before = [self.view_pixel(i) for i in range(6)]
        with self.page.expect_response("**/edits/apply", timeout=60000) as done:
            self.editor.click("#btn-save-edits")
        applied = [row["result"] for row in done.value.json()["applied"]]
        self.assertEqual(["view_count" in row for row in applied], [False, True], "the last view bakes for both")
        self.wait_toast(r"^Applied", 30)
        magenta = (255, 0, 255, 255)
        self.assertEqual([self.view_pixel(i) for i in range(6)],
                         [magenta, before[1], magenta, *before[3:]])

        self.wait_editor("!uiState.busy && !$('btn-edit-undo').disabled", 10)
        self.page.keyboard.press("Control+z")
        self.wait_toast(r"^Undone", 30)
        self.assertEqual([self.view_pixel(i) for i in range(6)], before)

class PictureModeRedraw(EditModelBase):
    viewport = {"width": 1366, "height": 768}
    CAMERAS = PictureMode.CAMERAS

    def prepare(self):
        self.worker = stand_in_engine(self, "anima", "anima_adapters", "anima_ref", "anima_snapref", "anima_mvpaint", "hy3d_shape")
        api("/projects/create", {"kind": "character"})
        ws_concept()
        api("/api/plugins/concept/concept/style-ref", {"image_b64": base64.b64encode(Path(fixture("concept.png")).read_bytes()).decode()})
        PictureMode.prepare(self)

    def test_palette_and_outline_apply_together_with_one_bake(self):
        self.goto_3d()
        self.editor.click("#views-grid .vt[data-pic-idx='0']")
        changes = 0
        for picture in ("Front", "T-Pose"):
            if picture != "Front":
                self.editor.click(f"#pic-strip .pic-tile[title='{picture}']")
            self.page.keyboard.press("a")
            self.editor.locator(".ppal .ppal-li[data-key^='classic:']").first.click()
            self.assertEqual(len(self.worker.requests("/anima/generate")), changes)
            palette = set(self.editor_js("ppalColors(ppalCurrent())"))
            with Image.open(fixture("concept.png")) as drawn:
                self.worker.queue("/anima/generate", image=drawn.convert("RGBA"))
            self.editor.click(".ppal .style-actions button:has-text('Preview')")
            changes += 1
            self.wait_editor(f"$('edit-pending').textContent === '{changes} change{'s' if changes > 1 else ''}'", 30)
            rgb = self.worker.requests("/anima/generate")[-1]["papify"]["palette_rgb"]
            self.assertEqual({"#%02x%02x%02x" % tuple(color) for color in rgb}, palette)
            self.wait_editor("$('pic-img').getAttribute('src').startsWith('data:image/png')", 10, "the picture in its palette")
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-palette-{picture.lower()}-1366x768.png")
            self.assertEqual(self.editor.locator("#pic-rail [data-pic-tool='outline']").is_visible(), picture == "T-Pose")
            if picture != "T-Pose":
                self.page.keyboard.press("a")
                continue
            self.page.keyboard.press("o")
            self.editor.click("#pic-outline-host button:has-text('Outer')")
            self.editor.click("#pic-outline-host button:has-text('Solid')")
            changes += 1
            self.wait_editor(f"$('edit-pending').textContent === '{changes} changes'", 5)
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-outline-{picture.lower()}-1366x768.png")

        with self.page.expect_response("**/edits/apply", timeout=60000) as done:
            self.editor.click("#btn-save-edits")
        applied = [row["result"] for row in done.value.json()["applied"]]
        self.assertEqual(sum("view_count" in row for row in applied), 1, "one bake for all the edits")
        self.wait_toast(r"^Applied", 30)
        for file, outline in (("views/painted/view_0.png", set()), ("tpose.png", {"#141013"})):
            with Image.open(self.outfit / file) as im:
                colors = {"#%02x%02x%02x" % p[:3] for _, p in im.convert("RGBA").getcolors(1 << 24) if p[3] > 127}
            self.assertTrue(colors & palette, file)
            self.assertLessEqual(colors, palette | outline, file)
        self.wait_editor("!uiState.busy && !$('btn-edit-undo').disabled", 10)
        for target in ("view", "outfit"):
            saved = self.editor_js(f"ppalColors(picItems().find(it => it.target === '{target}').palette)")
            self.assertEqual(set(saved), palette)
        self.page.keyboard.press("Control+z")
        self.wait_toast(r"^Undone", 30)
        self.wait_editor("picItems().every(it => !it.palette)", 10, "undo restores the pictures' palettes")

    def test_inpaint_takes_the_strokes_and_applies_with_one_bake(self):
        strokes = "['cut', 'paint'].filter((t) => ps.pending.value(`${t}:${pic.key}`)).length"
        self.goto_3d()
        self.editor.click("#views-grid .vt[data-pic-idx='0']")
        for done, name in enumerate(("Front", "T-Pose")):
            if done:
                self.editor.click(f"#pic-strip .pic-tile[title='{name}']")
            self.page.keyboard.press("b")
            self.wait_editor("$('pic-frame').classList.contains('is-paint-open')", 5, "Paint on the picture")
            self.editor_js("() => { paintState.color = '#ff00ff'; paintState.size = 8; }")
            PictureMode.paint_center(self)
            self.wait_editor(f"{strokes} === 1", 5, "the stroke")
            self.page.keyboard.press("i")
            self.wait_editor("picInpaint.active()", 5, "Inpaint on the picture")
            box = self.editor.locator("#pic-frame .picture-mask").bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 4
            self.stroke(x - 20, y, x + 20, y)
            self.editor.fill("[data-role='inpaint-prompt']", "red scarf")
            if done:
                self.editor.click("#pic-inpaint-host button:has-text('Style ref')")
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-inpaint-{name.lower()}-mask-1366x768.png")

            # The 3D view shows again while the pass runs: the result waits on the picture it was started on.
            drawn = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
            drawn.paste((0, 0, 0, 0), (0, 0, 64, 4))
            self.worker.queue("/anima/generate", image=drawn)
            key = self.editor_js("() => { const { key } = pic; picInpaint.run(); closePictures(); return key; }")
            self.wait_editor(f"!uiState.busy && !!picTries.url('{key}')", 30, "the try")
            self.editor_js(f"() => {{ openPicture('{key}'); picSetTool('inpaint'); }}")
            self.editor.locator("#pic-frame .picture-mask").wait_for()
            self.wait_editor(f"{strokes} === 0 && $('edit-pending').textContent.startsWith('{done + 1} change')", 5, "the try holds the stroke")
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-inpaint-{name.lower()}-1366x768.png")
            self.assertEqual(bool(self.worker.requests("/anima/generate")[done].get("ref_slots")), not done, "Style ref on, then off")
            self.blur()
            self.page.keyboard.press("Control+z")
            self.wait_editor(f"{strokes} === 1 && !picTries.url(pic.key)", 5, "undo brings the stroke back")
            self.page.keyboard.press("Control+y")
            self.wait_editor(f"{strokes} === 0 && !!picTries.url(pic.key)", 5, "redo")

        with self.page.expect_response("**/edits/apply", timeout=60000) as applied:
            self.editor.click("#btn-save-edits")
        rows = [row["result"] for row in applied.value.json()["applied"]]
        self.assertEqual(sum("view_count" in row for row in rows), 1, "one bake for both pictures")
        self.wait_toast(r"^Applied", 30)
        for file in ("views/painted/view_0.png", "tpose.png"):
            with Image.open(self.outfit / file) as im, Image.open(fixture("concept.png")) as before:
                im, before = im.convert("RGBA"), before.convert("RGBA")
                w, h = im.size
                self.assertEqual(im.size, before.size)
                self.assertEqual(im.getpixel((w // 2, h // 2)), (255, 0, 255, 255), "the stroke outside the area")
                self.assertEqual(im.getpixel((w // 2, h // 4))[:3], (255, 0, 0), "the area")
                self.assertEqual(im.getpixel((w // 4, h * 3 // 4)), before.getpixel((w // 4, h * 3 // 4)), "the rest")

    def test_restore_reads_generated_colours_under_transparency(self):
        from io import BytesIO

        hidden = (180, 30, 90)
        figure = Image.new("RGBA", (176, 176), (*hidden, 0))
        figure.paste((200, 150, 60, 255), (70, 12, 101, 161))

        def check(target):
            layers = api("/api/plugins/concept/cutout/layers?target=" + target)
            cut, raw = [Image.open(BytesIO(base64.b64decode(layers[key]))).convert("RGBA")
                        for key in ("cutout_b64", "raw_b64")]
            point = (cut.width // 4, cut.height // 2)
            self.assertEqual(cut.getpixel(point), (*hidden, 0))
            self.assertEqual(raw.getpixel(point), (*hidden, 255))

        self.worker.queue("/anima/generate", image=figure)
        result = api("/api/plugins/concept/concept/generate", {
            "lora_file": "loras/pixel_art.safetensors", "post_cfg": {"grid_mode": "fixed", "target_px": 64, "remove_bg": True}})
        check("concept&id=" + result["concept_result_id"])
        self.worker.queue("/anima/generate", image=figure)
        api("/api/plugins/lowpoly/tpose/generate", {"use_pixel_lora": True})
        check("outfit")
        for group in api("/api/plugins/sprite/state")["groups"]:
            if group["mode"] not in ("sprites", "layers"):
                continue
            self.worker.queue("/anima/generate", image=figure)
            item = api("/api/plugins/sprite/generate", {
                "group_id": group["id"], "source_concept_id": "main", "prompt": "coat", "remove_bg": True,
                "use_pixel_lora": True})["generated"][0]
            raw = Image.open(BytesIO(api(item["restore_url"]))).convert("RGBA")
            self.assertEqual(raw.getpixel((raw.width // 4, raw.height // 2)), (*hidden, 255))

    def test_tpose_build_sliders(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        self.goto_3d()
        self.open_stage_card("card-step-tpose")
        self.editor.check("#ref-use-pixel-lora")
        self.editor_js("""() => { $("ref-aspect").value = "1:1"; $("tpose-megapixels").value = "1"; }""")
        card = self.editor.locator("#tpose-build")
        card.locator(".ssl-right").click()
        card.locator(".ssl-add").click()
        card.locator(".ssl-edit input").first.fill("slender")
        card.locator(".ssl-edit input").last.fill("muscular")
        card.locator(".ssl-edit input").last.press("Enter")
        card.locator(".ssl-left").last.click()
        self.wait_editor("$('tpose-final-prompt').textContent.includes('(slender:0.50)')")
        preview = self.editor.text_content("#tpose-final-prompt .final-prompt-body")
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/build.png")
        self.assertIn("(chibi:0.50)", preview)
        with Image.open(fixture("concept.png")) as drawn:
            self.worker.queue("/anima/generate", image=drawn.convert("RGBA"))
        self.editor.click("#btn-gen-tpose")
        self.wait_editor("!uiState.busy && getActiveOutfitObj().tpose_seed != null", 30)
        self.assertEqual(self.worker.requests("/anima/generate")[-1]["prompt"], preview)
        self.reload_app()
        self.goto_3d()
        self.wait_editor("$('tpose-build').querySelectorAll('.ssl-range').length === 2")
        self.assertEqual(self.editor.locator("#tpose-build .ssl-range").evaluate_all("els => els.map(el => el.value)"), ["0.5", "-0.5"])
        self.open_stage_card("card-step-tpose")

        def settings():
            return self.editor_js("""() => [$("ref-prompt").value, $("ref-negative").value,
                $("ref-use-pixel-lora").checked, $("ref-aspect").value, $("tpose-megapixels").value,
                $("ref-strength").value, $("ref-megapixels").value,
                ...Array.from($("tpose-build").querySelectorAll(".ssl-range"), el => el.value)]""")

        original = settings()
        self.assertEqual(original[2:5], [True, "1:1", "1"])
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/default-concept.png")
        self.editor.click("#btn-new-outfit")
        self.wait_editor("uiState.activeOutfit !== 'default' && !uiState.busy")
        self.wait_editor("$('outfit-source-concept').classList.contains('active')")
        self.assertEqual(settings(), original)
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/variant-concept.png")
        self.editor.click("#btn-edit-undo")
        self.wait_editor("uiState.activeOutfit === 'default' && !uiState.busy")
        self.editor.click("#btn-edit-redo")
        self.wait_editor("uiState.activeOutfit !== 'default' && !uiState.busy")
        self.open_stage_card("card-step-tpose")
        self.assertEqual(settings(), original)
        self.editor.click("#outfit-source-swap")
        self.wait_editor("!$('swap-strength').hidden && !uiState.busy")
        slider = self.editor.locator("#swap-strength .ssl-range")
        field = self.editor.locator("#ref-strength")
        self.assertTrue(slider.is_visible())
        self.assertEqual(slider.input_value(), "0.5")
        self.assertTrue(field.evaluate("el => el.closest('label').hidden"))
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/variant-base.png")
        slider.press("ArrowRight")
        self.assertEqual(field.input_value(), "0.55")
        self.editor.click("#swap-strength .ssl-reset")
        self.assertEqual(field.input_value(), "0.5")
        self.editor.fill("#swap-outfit-prompt", "armor")
        self.editor.press("#swap-outfit-prompt", "Tab")
        self.wait_editor("getActiveOutfitObj().outfit_prompt === 'armor'")
        self.editor.click("#outfit-source-concept")
        self.wait_editor("$('swap-strength').hidden && !uiState.busy")
        self.assertEqual(field.input_value(), "1")
        self.assertFalse(field.evaluate("el => el.closest('label').hidden"))
        self.assertEqual(settings(), original)
        self.wait_editor("$('tpose-final-prompt').textContent.includes('(slender:0.50)')")
        self.assertEqual(self.editor.text_content("#tpose-final-prompt .final-prompt-body"), preview)
        with Image.open(fixture("concept.png")) as drawn:
            self.worker.queue("/anima/generate", image=drawn.convert("RGBA"))
        self.editor.click("#btn-gen-tpose")
        self.wait_editor("!uiState.busy && getActiveOutfitObj().tpose_seed != null", 30)
        self.assertEqual(self.worker.requests("/anima/generate")[-1]["prompt"], preview)
        self.editor.click("#btn-edit-undo")
        self.wait_editor("!getActiveOutfitObj().has_tpose && !uiState.busy")
        self.editor.click("#btn-edit-redo")
        self.wait_editor("getActiveOutfitObj().has_tpose && !uiState.busy")
        self.reload_app()
        self.goto_3d(wait_mesh=False)
        self.open_stage_card("card-step-tpose")
        self.assertEqual(settings(), original)
        self.assertEqual(self.editor.get_attribute("#outfit-source-concept", "aria-pressed"), "true")
        slider = self.editor.locator("#swap-strength .ssl-range")
        self.editor.click("#outfit-source-swap")
        self.wait_editor("!$('swap-strength').hidden && !uiState.busy")
        self.assertEqual(slider.input_value(), "0.5")
        self.assertEqual(self.editor.locator("#swap-outfit-prompt").input_value(), "armor")
        self.editor.click("#outfit-kind-garment")
        self.wait_editor("isActiveGarment() && !uiState.busy")
        self.assertEqual(slider.input_value(), "1")
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/garment.png")
        self.editor.click("#outfit-kind-full")
        self.wait_editor("!isActiveGarment() && !uiState.busy")
        slider.press("ArrowRight")
        with Image.open(fixture("concept.png")) as drawn:
            self.worker.queue("/anima/generate", image=drawn.convert("RGBA"))
        self.editor.click("#btn-gen-tpose")
        self.wait_editor("!uiState.busy && getActiveOutfitObj().tpose_seed != null", 30)
        self.assertAlmostEqual(self.worker.requests("/anima/generate")[-1]["ref_strength"], 0.55)
        self.reload_app()
        self.goto_3d(wait_mesh=False)
        self.open_stage_card("card-step-tpose")
        self.assertEqual(self.editor.locator("#swap-strength .ssl-range").input_value(), "0.55")
        self.editor.click('.outfit-card[data-outfit-id="default"]')
        self.wait_editor("uiState.activeOutfit === 'default' && psPipelineSteps() && !uiState.busy")
        self.open_stage_card("card-step-tpose")
        card = self.editor.locator("#tpose-build")
        self.assertEqual(card.locator(".ssl-range").last.input_value(), "-0.5")
        card.locator(".ssl-reset").click()
        self.assertEqual(card.locator(".ssl-range").evaluate_all("els => els.map(el => el.value)"), ["0", "0"])

        self.editor.click('.outfit-card:not([data-outfit-id="default"])[data-outfit-id]')
        self.wait_editor("uiState.activeOutfit !== 'default' && !uiState.busy")
        self.editor.get_by_role("button", name="Make Default", exact=True).click()
        self.wait_editor("uiState.activeOutfit === 'default' && !uiState.busy && !getBaseOutfitObj().has_lp_mesh")

    def test_pixel_art_tpose_is_edited_at_its_own_pixels(self):
        figure = Image.new("RGBA", (176, 176), (0, 0, 0, 0))
        figure.paste((60, 90, 160, 255), (14, 44, 161, 57))
        figure.paste((200, 150, 60, 255), (70, 12, 101, 161))
        self.worker.queue("/anima/generate", image=figure)
        out = api("/api/plugins/lowpoly/tpose/generate", {"seed": 5, "use_tpose_lora": False, "use_pixel_lora": True}, timeout=60)
        blocks = out["variants"][0]["tpose_blocks"]
        side, left, top = blocks["scale"], blocks["x"], blocks["y"]
        self.assertGreater(side, 1)
        before = Image.open(self.outfit / "tpose.png").convert("RGBA")
        self.goto_3d()
        self.editor.click("#views-grid .vt[data-pic-idx='0']")
        self.editor.click("#pic-strip .pic-tile[title='T-Pose']")
        self.wait_editor(f"$('pic-img').naturalWidth === {(1024 - left) // side}", 5, "the picture at its own pixels")
        self.page.keyboard.press("b")
        self.wait_editor("$('pic-frame').classList.contains('is-paint-open')", 5, "Paint on the picture")
        self.editor_js("() => { paintState.color = '#ff00ff'; paintState.size = 1; }")
        box = self.editor.locator("#pic-frame .pixel-paint-canvas").bounding_box()
        self.page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        self.wait_editor("$('edit-pending').textContent === '1 change'", 5)

        self.editor.click('[data-paint-mode="smooth"]')
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/paint.png")
        self.page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        pixel = """el => Array.from(el.getContext('2d').getImageData(el.width / 2, el.height / 2, 1, 1).data)"""
        canvas = self.editor.locator("#pic-frame .pixel-paint-canvas")
        self.assertEqual(canvas.evaluate(pixel), [211, 120, 99, 255])
        self.page.keyboard.press("Control+z")
        self.assertEqual(canvas.evaluate(pixel), [255, 0, 255, 255])

        # A restyled area is drawn on the stored picture, off its blocks, and comes back on them.
        self.page.keyboard.press("s")
        self.wait_editor("picStyle.active()", 5, "Style on the picture")
        self.editor.click(".style-panel .ssl-single button:has-text('Painted')")
        mask = self.editor.locator("#pic-frame .picture-mask").bounding_box()
        x, y = mask["x"] + mask["width"] / 2, mask["y"] + mask["height"] / 4
        self.stroke(x - 20, y, x + 20, y)
        self.editor.locator('.style-panel .ssl-row[data-slider="realistic|toy"] input').evaluate(
            "el => { el.value = '1.5'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
        drawn = Image.linear_gradient("L").resize((1024, 1024)).convert("RGBA")
        self.worker.queue("/anima/generate", image=drawn)
        self.editor.locator(".style-panel [data-style='preview']").click()
        self.wait_editor("!uiState.busy && !!picTries.url(pic.key)", 30, "the try")
        request = self.worker.requests("/anima/generate")[-1]
        self.assertEqual((request["width"], request["height"]), before.size)
        with self.page.expect_response("**/edits/apply", timeout=60000):
            self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied", 30)

        after = Image.open(self.outfit / "tpose.png").convert("RGBA")
        self.assertEqual(after.size, before.size)
        changed = {"paint": 0, "style": 0}
        for by in range(top, 1024 - side + 1, side):
            for bx in range(left, 1024 - side + 1, side):
                area = (bx, by, bx + side, by + side)
                colors = after.crop(area).getcolors()
                self.assertEqual(len(colors), 1, f"one color in the block at {area}")
                color = colors[0][1]
                if color[3] and color != before.getpixel((bx, by)):
                    changed["paint" if color == (255, 0, 255, 255) else "style"] += 1
        self.assertEqual(changed["paint"], 1, "one click paints one of its pixels")
        self.assertGreater(changed["style"], 1)

    def test_running_generation_shows_step_and_moves_bar(self):
        self.goto_3d()
        self.worker.queue("/hy3d/generate", delay=6, interrupted=True)
        self.editor_js("() => { generateLowPolyMesh(); }")
        self.page.locator("#choice-modal-actions button").last.click()
        self.wait_until(lambda: self.worker.requests("/hy3d/generate"), 30, "mesh generation")
        job = next(j for j in api("/jobs")["jobs"] if j["action"] == "mesh.generate" and j["status"] == "running")
        progress = dict(running=True, step=2, total=8, fraction=0.2)
        get = self.worker._get

        def preview(path):
            if path == "/progress/preview":
                return 200, dict(job_id=job["job_id"], step=256, progress=progress)
            return get(path)

        self.worker._get = preview
        self.wait_js("$('progress-label').textContent.includes('Step 2/8')", 4, "current step")
        start = self.page.locator("#progress-bar").evaluate("el => el.value")
        progress.update(step=3, fraction=0.3)
        self.wait_js(f"$('progress-bar').value > {start}", 4, "progress bar moved")
        self.wait_js("$('progress-label').textContent.includes('Step 3/8')", 4, "mesh step")
        self.assertNotIn("Step", self.editor.text_content("#tpose-live-overlay"))
        self.wait_editor("!uiState.busy", 30, "mesh generation ended")

    def test_a_new_mesh_closes_a_picture_without_edits(self):
        def generate(answer, meanwhile=None):
            if answer:
                self.worker.queue("/hy3d/generate", **answer)
            runs = len(self.worker.requests("/hy3d/generate"))
            self.editor_js("() => { generateLowPolyMesh(); }")
            choice = "#choice-modal-overlay"
            self.wait_until(lambda: self.overlay_open(choice) or self.editor_js("uiState.busy"), 10, "the mesh job or its question")
            if self.overlay_open(choice):
                buttons = self.page.locator("#choice-modal-actions button")
                (buttons.last if answer else buttons.first).click()
            if not answer:
                return
            self.wait_until(lambda: len(self.worker.requests("/hy3d/generate")) > runs, 30, "the mesh job")
            if meanwhile:
                self.editor_js(meanwhile)
            self.wait_editor("!uiState.busy", 60, "the mesh job ended")

        mesh = Path(fixture("humanoid.glb")).read_bytes()
        self.goto_3d()
        self.editor.click("#views-grid .vt[data-pic-idx='0']")
        self.editor.click("#pic-strip .pic-tile[title='T-Pose']")
        generate({"interrupted": True})
        self.assertTrue(self.editor_js("picActive()"), "a stopped job changes nothing")

        self.editor.click("#pic-rail [data-pic-tool='paint']")
        self.wait_editor("$('pic-frame').classList.contains('is-paint-open')", 5, "Paint on the picture")
        self.editor_js("() => { paintState.color = '#ff00ff'; paintState.size = 8; }")
        PictureMode.paint_center(self)
        stroke = f"ps.pending.value('paint:{self.editor_js('pic.key')}')"
        self.wait_editor(f"{stroke}?.n === 1", 5, "the stroke")
        value = self.editor_js(stroke)
        generate(None)
        self.assertEqual((self.editor_js("picActive()"), self.editor_js(stroke)), (True, value), "Cancel keeps it")

        # an edit that waits when the mesh arrives
        self.editor.click("#btn-edit-undo")
        self.wait_editor("!picPendingEdits().length", 5, "no edit waits")
        restore = f"() => ps.pending.restore('paint:' + pic.key, {json.dumps(value)})"
        generate({"glb": mesh, "delay": 2}, meanwhile=restore)
        self.assertEqual((self.editor_js("picActive()"), self.editor_js(stroke)), (True, value), "the stroke waits for Apply")

        self.editor_js("() => ps.pending.restore('paint:' + pic.key, null)")
        self.wait_editor("!picPendingEdits().length", 5, "no edit waits")
        generate({"glb": mesh})
        self.assertFalse(self.editor_js("picActive()"), "back in 3D, with the new mesh")

    def test_style_restyles_a_picture_and_its_painted_area(self):
        strokes = "['cut', 'paint'].filter((t) => ps.pending.value(`${t}:${pic.key}`)).length"
        summary = "document.querySelector('.style-panel .ppal-nm').textContent"
        shown = "document.querySelector('#pic-img').naturalWidth"
        self.goto_3d()
        self.editor.click("#views-grid .vt[data-pic-idx='0']")
        for done, name in enumerate(("Front", "T-Pose")):
            if done:
                self.editor.click(f"#pic-strip .pic-tile[title='{name}']")
            self.page.keyboard.press("b")
            self.wait_editor("$('pic-frame').classList.contains('is-paint-open')", 5, "Paint on the picture")
            self.editor_js("() => { paintState.color = '#ff00ff'; paintState.size = 8; }")
            compare = self.editor.locator("#edit-bar .xs-cmp-btn:visible")
            self.assertFalse(compare.count())
            PictureMode.paint_center(self)
            self.wait_editor(f"{strokes} === 1", 5, "the stroke")
            compare.click()
            self.wait_editor("pic.compare.cmpEls.bimg.src === picItem().url && !pic.compare.cmpEls.box.hidden")
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/compare-{name}.png")
            self.page.keyboard.press("s")
            self.wait_editor(f"picStyle.active() && {summary} === 'As generated'", 5, "Style on the picture")
            self.assertEqual(self.editor_js("[...document.querySelectorAll('.style-panel .ssl-list .ssl-row')].map((r) => r.dataset.slider)"),
                             ["look", "render", "realistic|toy", "flat|shaded"])
            self.editor.locator('.style-panel .ssl-row[data-slider="realistic|toy"] input').evaluate(
                "el => { el.value = '1.5'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
            if not done:
                self.editor.click(".style-panel .ssl-single button:has-text('Painted')")
                self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-style-empty-1366x768.png")
                self.assertTrue(self.editor.locator(".style-panel [data-style='preview']").is_disabled())
                box = self.editor.locator("#pic-frame .picture-mask").bounding_box()
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 4
                self.stroke(x - 20, y, x + 20, y)
            else:
                self.editor.click(".style-panel .ssl-single button:has-text('Whole')")
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-style-{name.lower()}-before-1366x768.png")

            drawn = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
            drawn.paste((0, 0, 0, 0), (0, 0, 64, 4))
            self.worker.queue("/anima/generate", image=drawn)
            preview = self.editor.locator(".style-panel [data-style='preview']")
            preview.click()
            self.wait_editor("!uiState.busy && !!picTries.url(pic.key)", 30, "the try")
            self.wait_editor(f"{strokes} === 0 && {shown} > 0", 5, "the try holds the stroke")
            self.assertEqual(preview.inner_text(), "Reroll")
            self.page.screenshot(path=f"{ARTIFACTS_DIR}/picture-style-{name.lower()}-1366x768.png")
            request = self.worker.requests("/anima/generate")[done]
            self.assertEqual([d["words"] for d in request["directions"]["items"]], ["toy-like", "realistic"])
            self.assertEqual(bool(request.get("noise_mask_path")), not done, "only the painted area, then all of it")

            self.blur()
            self.page.keyboard.press("Control+z")
            self.wait_editor(f"{strokes} === 1 && !picTries.url(pic.key) && {summary} === 'toy'", 5, "undo brings the stroke back")
            self.page.keyboard.press("Control+y")
            self.wait_editor(f"{strokes} === 0 && !!picTries.url(pic.key) && {summary} === 'toy'", 5, "redo")
            self.assertTrue(self.editor_js("!picTries.draft(pic.key, 'Inpaint') && !!picTries.base(pic.key, 'Inpaint').kept"),
                            "Inpaint starts from the restyled picture")
            for reset, event in ((".ssl-row[data-slider='realistic|toy'] input", "dblclick"), (".ssl-reset", "click")):
                self.editor.locator(f".style-panel {reset}").dispatch_event(event)
                self.wait_editor(f"{strokes} === 1 && !picTries.url(pic.key) && {summary} === 'As generated'", 5,
                                 "with the sliders in the middle the picture is the one before the restyle")
                self.page.keyboard.press("Control+z")
                self.wait_editor(f"{strokes} === 0 && !!picTries.url(pic.key) && {summary} === 'toy'", 5, "undo brings both back")
        self.editor.click(".style-panel [data-style='keep']")
        self.wait_editor(f"{summary} === 'As generated' && !!picTries.url(pic.key)", 5, "the kept restyle is the picture")

        self.editor.click(".style-panel button:has-text('+ Slider')")
        self.editor.fill(".style-panel .ssl-edit input[aria-label='Right end']", "Rough")
        self.editor.click(".style-panel .ssl-edit button:has-text('Add')")
        self.wait_until(lambda: api("/api/plugins/concept/state")["style_sliders"][-1] == {"left": "", "right": "Rough"}, 5,
                        "the project's list, which Concept shows too")

        with self.page.expect_response("**/edits/apply", timeout=60000) as applied:
            self.editor.click("#btn-save-edits")
        rows = [row["result"] for row in applied.value.json()["applied"]]
        self.assertEqual(sum("view_count" in row for row in rows), 1, "one bake for both pictures")
        self.wait_toast(r"^Applied", 30)
        for file, rest in (("views/painted/view_0.png", (255, 0, 255)), ("tpose.png", (255, 0, 0))):
            with Image.open(self.outfit / file) as im, Image.open(fixture("concept.png")) as before:
                im = im.convert("RGBA")
                w, h = im.size
                self.assertEqual(im.size, before.size)
                self.assertEqual(im.getpixel((w // 2, h // 4))[:3], (255, 0, 0), "restyled")
                self.assertEqual(im.getpixel((w // 2, h // 2))[:3], rest, "the stroke, kept outside the painted area")
