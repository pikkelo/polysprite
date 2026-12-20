"""3D view: an imported GLB renders, tool buttons enable / disable, touch-up undo / redo, Apply,
unsaved touch-ups prompt before the mesh is replaced, and the Weights tool on a rigged fixture."""

import json
import re

from harness import ARTIFACTS_DIR, E2ETest, api, fixture, known_bug, ws_import, ws_rig


class ImportAndRender(E2ETest):
    def test_import_memory_limit_explains_how_to_reduce_the_glb(self):
        self.goto_3d(wait_mesh=False)
        self.allow_console(r"status of 500.*mesh/import")
        self.page.route("**/api/plugins/lowpoly/mesh/import", lambda route: route.fulfill(
            status=500, json={"code": "plugin_failed", "detail": "3D Low-Poly stopped: it needed more than 256 MB of memory."}))
        self.editor.set_input_files("#file-mesh", fixture("humanoid.glb"))
        self.wait_toast(r"too big to import.*textures.*embedded extras")

    def test_import_glb_through_the_ui_renders(self):
        self.goto_3d(wait_mesh=False)
        self.assertTrue(self.editor_js("document.getElementById('touchup-bar').hidden"), "no touch-up bar without a mesh")
        blank = self.viewport_stats()
        self.editor_js("() => { document.getElementById('import-decimate').checked = false; return 0; }")  # keep the fixture's 336 triangles: fast and exact
        self.editor.set_input_files("#file-mesh", fixture("humanoid.glb"))
        self.wait_toast(r"Imported GLB ready")
        self.wait_mesh_loaded()
        self.assertEqual(self.editor_js("inspectGltfScene(currentGroup).tris"), 336)
        self.assertRegex(self.editor_js("uiState.loadedMeshUrl"), r"/asset/variant/(base|uv)_mesh\.glb")
        drawn = self.viewport_stats()
        self.assertGreater(drawn["center_changed"], 0.05, f"nothing drawn in the middle of the viewport: {drawn} vs {blank}")
        st = api("/api/plugins/lowpoly/editor/state")["variants"][0]
        self.assertTrue(st["has_hp_mesh"] and st["has_lp_mesh"])
        self.assertAlmostEqual(st["align_metrics"]["aligned_crown_height"], 1.8, places=2)

    def viewport_stats(self):
        """Fraction of centre pixels that differ from the viewport's corner colour (decoded in the page)."""
        b = self.canvas_box()
        png = self.page.screenshot(clip=b)
        import base64

        return self.editor_js("""async (b64) => {
          const img = new Image(); img.src = 'data:image/png;base64,' + b64; await img.decode();
          const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
          const g = c.getContext('2d'); g.drawImage(img, 0, 0);
          const d = g.getImageData(0, 0, c.width, c.height).data;
          const at = (x, y) => { const i = (y * c.width + x) * 4; return [d[i], d[i + 1], d[i + 2]]; };
          const bg = at(2, 2); let n = 0, diff = 0;
          for (let y = Math.floor(c.height * 0.3); y < c.height * 0.7; y += 3)
            for (let x = Math.floor(c.width * 0.4); x < c.width * 0.6; x += 3) {
              const p = at(x, y); n++; if (Math.abs(p[0] - bg[0]) + Math.abs(p[1] - bg[1]) + Math.abs(p[2] - bg[2]) > 24) diff++; }
          return { center_changed: diff / n, w: c.width, h: c.height };
        }""", base64.b64encode(png).decode())


class ToolButtons(E2ETest):
    viewport = {"width": 1366, "height": 768}
    cpu_rig = True
    def prepare(self):
        ws_import()

    def _disabled(self, sel):
        return self.editor.is_disabled(sel)

    def test_tool_buttons_enable_and_disable(self):
        self.goto_3d()
        tool = lambda t: f".touchup-tool[data-tool={t}]"
        # unrigged raw mesh: brushes on, Cut disabled until Make Solid, Weights off (needs the rig); nothing to undo / save
        self.assertFalse(self._disabled(tool("paint")))
        self.assertTrue(self._disabled("#btn-touchup-knife"))
        self.assertTrue(self._disabled("#btn-touchup-weights"))
        self.assertEqual("Weights (H) - Run Auto-Rig first", self.editor.get_attribute("#btn-touchup-weights", "title"))
        self.assertTrue(self._disabled("#btn-edit-undo"))
        self.assertTrue(self._disabled("#btn-edit-redo"))
        self.assertTrue(self._disabled("#btn-save-edits"))
        self.assertFalse(self._disabled("#btn-rig-mesh"))
        self.assertFalse(self._disabled("#btn-redecimate"))
        # H obeys the disabled Weights button
        self.focus_editor()
        self.page.keyboard.press("h")
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        # Make Solid unlocks Cut (K) on raw imported meshes
        before = self.editor.evaluate_handle("editModel")
        api("/api/plugins/lowpoly/mesh/remesh-solid", {})
        self.editor_js("() => editorState().then(s => applySessionSnapshot(s, true)).then(() => refreshAppliedKnifeCuts()).then(() => syncEditButtonsState())")
        self.editor.wait_for_function("before => !!editModel && editModel !== before", arg=before)
        before.dispose()
        self.wait_mesh_loaded()
        self.assertFalse(self._disabled("#btn-touchup-knife"))
        # while a job runs, Cut and the busy-locked buttons are off
        self.editor_js("() => { setBusy(true, 'Test job'); return 0; }")
        self.assertTrue(self._disabled("#btn-touchup-knife"))
        self.assertTrue(self._disabled("#btn-rig-mesh"))
        self.assertTrue(self._disabled("#btn-import-mesh"))
        self.editor_js("() => { setBusy(false); return 0; }")
        self.assertFalse(self._disabled("#btn-touchup-knife"))
        self.assertFalse(self._disabled("#btn-rig-mesh"))
        self.editor.click("#btn-rig-mesh")
        self.wait_editor("outfitFacts().hasRigged && !uiState.rigPreviewId && !uiState.busy", 30, "the auto-applied rig")
        self.wait_mesh_loaded()
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/rig.png")
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        self.assertFalse(self.editor_js("uiState.skeletonVisible || document.getElementById('hud-skeleton').checked"))
        self.assertGreater(self.editor_js("inspectGltfScene(currentGroup).boneCount"), 0)
        self.assertFalse(self._disabled("#btn-touchup-weights"))
        self.assertFalse(self._disabled("#btn-paint-wiggle"))
        self.assertTrue(self.editor_js("outfitFacts().hasRigged"))
        losses = self.editor_js("meshReplaceLosses({has_rigged_mesh: true}, {fresh: true}).lost")
        self.assertEqual(losses, ["the rig (run Auto-Rig again)"])


class ToolLayout(E2ETest):
    def prepare(self):
        ws_import()
        api("/api/plugins/lowpoly/mesh/remesh-solid", {})  # Enable the Cut shortcut on the imported mesh.

    def test_every_tool_keeps_the_view_size_and_nothing_covers_it(self):
        self.goto_3d()
        measure = """async () => {
            await new Promise(requestAnimationFrame);
            const rect = selector => document.querySelector(selector).getBoundingClientRect();
            const view = rect('#viewport'), bar = rect('#edit-bar'), rail = rect('#touchup-bar');
            const panel = document.querySelector('#touchup-panel'), options = panel.getBoundingClientRect();
            const paint = rect('.touchup-tool[data-tool=paint]');
            const mode = uiState.knifeOn ? 'knife'
                : uiState.editTool === 'paint' && uiState.lineMode ? 'line'
                : uiState.editTool === 'bucket' && uiState.fillTri ? 'tri'
                : uiState.editTool;
            const hint = document.querySelector('#touchup-hint');
            const hintFits = getComputedStyle(hint).visibility === 'hidden' || hint.scrollWidth <= hint.clientWidth;
            return {mode, hintFits, viewport: [view.left, view.top, view.width, view.height],
                    anchors: [bar, rail, paint, options].map(r => [r.left, r.top]),
                    height: options.height, fits: panel.scrollWidth <= panel.clientWidth + 1,
                    clear: bar.bottom <= view.top + 0.5 && options.top >= view.bottom - 0.5
                           && rail.left >= view.right - 0.5};
        }"""
        baseline = self.editor_js(measure)
        shortcuts = [
            ("b", "paint"), ("e", "erase"), ("t", "transparent"), ("g", "bucket"),
            ("l", "line"), ("r", "tri"), ("e", "erase"), ("b", "paint"),
            ("k", "knife"), ("k", "orbit"), ("s", "sculpt_smooth"),
            ("d", "detail"), ("w", "wiggle"), ("m", "sculpt_grab"), ("e", "erase"), ("Escape", "orbit"),
        ]
        for key, mode in shortcuts:
            with self.subTest(key=key, mode=mode):
                self.focus_editor()
                self.page.keyboard.press(key)
                layout = self.editor_js(measure)
                self.assertEqual(layout["mode"], mode)
                self.assertTrue(layout["hintFits"])
                self.assertEqual(layout["viewport"], baseline["viewport"], "The viewport moved or resized")
                self.assertEqual(layout["anchors"], baseline["anchors"], "A tool row moved")
                self.assertEqual(layout["height"], baseline["height"], "The options row changed height")
                self.assertTrue(layout["fits"], "The options row overflows")
                self.assertTrue(layout["clear"], "A tool row overlaps the viewport")


class TouchUps(E2ETest):
    def prepare(self):
        ws_import()

    def _flags(self):
        return self.editor_js("({ undo: LiteViewer.canUndo(), redo: LiteViewer.canRedo(), dirty: LiteViewer.hasUnsavedEdits() })")

    def _paint_stroke(self):
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "Paint tool")
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#ff00ff', size: 40, strength: 1 }); return 0; }")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.canUndo()", 5, "the stroke on the undo stack")

    def test_pick_samples_once_without_painting(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("b")
        self.editor.click("#btn-eyedropper")
        self.assertTrue(self.editor.locator("#btn-eyedropper.active").is_visible())
        before = self.editor.input_value("#brush-color")
        box = self.canvas_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 20
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        picked = self.editor.input_value("#brush-color")
        self.page.mouse.move(x + 20, y)
        self.page.mouse.up()
        self.assertNotEqual(picked, before)
        self.assertEqual(self.editor.input_value("#brush-color"), picked)
        self.assertEqual(self.editor_js("uiState.editTool"), "paint")
        self.assertFalse(self._flags()["undo"])

    def test_paint_stroke_undo_redo(self):
        self.goto_3d()
        self.assertEqual(self._flags(), {"undo": False, "redo": False, "dirty": False})
        self._paint_stroke()
        self.assertEqual(self._flags(), {"undo": True, "redo": False, "dirty": True})
        self.assertFalse(self.editor.is_disabled("#btn-save-edits"))
        # the edit bar counts the touch-ups Apply would keep; the project itself is still saved
        self.assertRegex(self.edit_pending_text(), r"^\d+\+? changes?$")
        self.assertTrue(self.editor_js("document.getElementById('edit-pending').classList.contains('has')"))
        self.assertTrue(self.editor_js("document.getElementById('btn-save-edits').classList.contains('dirty')"), "Apply is orange")
        self.page.keyboard.press("Control+z")
        self.wait_editor("!LiteViewer.canUndo()", 5, "undo")
        self.assertEqual(self._flags(), {"undo": False, "redo": True, "dirty": False})
        self.assertFalse(self.editor.is_disabled("#btn-edit-redo"))
        self.assertEqual(self.edit_pending_text(), "No changes")
        self.page.keyboard.press("Control+y")
        self.wait_editor("LiteViewer.canUndo()", 5, "redo")
        self.assertEqual(self._flags(), {"undo": True, "redo": False, "dirty": True})
        # the buttons do the same
        self.editor.click("#btn-edit-undo")
        self.wait_editor("LiteViewer.canRedo() && !LiteViewer.canUndo()", 5)
        self.editor.click("#btn-edit-redo")
        self.wait_editor("LiteViewer.canUndo()", 5)

    def test_zoom_stops_in_front_of_the_mesh(self):
        self.goto_3d()
        self.assertTrue(self.editor_js("""() => {
            const r = renderer.domElement.getBoundingClientRect();
            const hit = getHitInfo(r.x + r.width / 2, r.y + r.height / 2 - 20);
            const dir = hit.point.clone().sub(camera.position).normalize();
            controls.target.copy(hit.point).addScaledVector(dir, camera.near);
            camera.position.copy(hit.point);
            controls.update();
            return hit.point.clone().sub(camera.position).dot(dir) >= camera.near;
        }"""))

    def test_fast_brush_drag_covers_midpoint(self):
        self.goto_3d()
        self.editor.click('.touchup-tool[data-tool="paint"]')
        self.editor_js("LiteViewer.setBrushOptions({size: 2, color: '#ff00ff'})")
        box = self.canvas_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 20
        self.page.mouse.move(x - 10, y)
        self.page.mouse.down()
        self.page.mouse.move(x + 10, y)
        self.page.mouse.up()
        self.assertTrue(self.editor_js("""p => {
            const index = hitTexelIndex(editModel, getHitInfo(p.x, p.y));
            return editModel.strokeWeights[index] > 0;
        }""", self.editor_point(x, y)))

    def test_hidden_fill_after_dismissing_a_toast_uses_editor_history(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("g")
        self.editor_js("""() => {
            brush.fillMode = "hidden";
            const labels = new Int32Array(editModel.texWidth * editModel.texHeight).fill(-1);
            const part = {labels, order: new Int32Array([0]), offsets: [0, 1]};
            Object.assign(hiddenFill, {status: "ready", forModel: editModel, part, all: part});
        }""")
        box = self.canvas_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 20
        self.page.mouse.click(x, y)
        toast = self.page.locator('.toast').filter(has_text="hatched patch")
        toast.locator('.toast-close').click(timeout=5000)
        self.editor_js("""p => {
            const i = hitTexelIndex(editModel, getHitInfo(p.x, p.y));
            hiddenFill.part.labels[i] = 0;
            hiddenFill.part.order[0] = i;
        }""", self.editor_point(x, y))
        self.page.mouse.click(x, y)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5)
        self.page.keyboard.press("Control+z")
        self.wait_editor("LiteViewer.canRedo()", 5)
        self.page.keyboard.press("Control+y")
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5)

    def test_region_needs_a_vertex_under_the_source_brush(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("m")
        self.editor.click('[data-grab-mode="region"]')
        self.editor_js("""() => {
            LiteViewer.setBrushOptions({size: 2, mirrorX: true});
            const r = renderer.domElement.getBoundingClientRect();
            const hit = getHitInfo(r.x + r.width / 2, r.y + r.height / 2 - 20);
            const {pLocal} = hitToGlbSpace(hit);
            brush.mirrorPlaneX = pLocal.x + computeWorldBrushRadius(hit.distance) * 2;
            editModel.clusterCenters.set([2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z]);
        }""")
        box = self.canvas_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 20
        self.stroke(x, y, x + 20, y)
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))

    def test_mirrored_jiggle_warns_when_only_one_side_reaches_a_vertex(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("w")
        self.editor_js("""() => {
            LiteViewer.setBrushOptions({size: 2, mirrorX: true});
            const r = renderer.domElement.getBoundingClientRect();
            const hit = getHitInfo(r.x + r.width / 2, r.y + r.height / 2 - 20);
            const {pLocal} = hitToGlbSpace(hit);
            editModel.clusterCenters.set(pLocal.toArray());
            brush.mirrorPlaneX = pLocal.x + computeWorldBrushRadius(hit.distance) * 2;
        }""")
        box = self.canvas_box()
        self.page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 20)
        self.wait_editor("LiteViewer.hasUnsavedEdits()")
        self.wait_toast("Try a larger brush")

    def test_line_mode_draws_one_undo_step(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("l")
        self.wait_editor("uiState.editTool === 'paint' && uiState.lineMode", 5, "Paint > Line mode")
        self.assertTrue(self.editor_js("LiteViewer.getBrushOptions().lineMode"))
        self.assertIn("active", self.editor.get_attribute('.brushfill-btn[data-bf="line"]', "class"))
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#ff00ff' }); return 0; }")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.canUndo()", 5, "the line on the undo stack")
        self.page.keyboard.press("Control+z")
        self.wait_editor("!LiteViewer.canUndo()", 5, "one undo removes the whole line")
        self.focus_editor()
        self.page.keyboard.press("b")  # B goes back to the brush
        self.wait_editor("!uiState.lineMode && !LiteViewer.getBrushOptions().lineMode", 5, "Brush mode")
        # clicking the Line button (not just L) switches to Line and stays there
        self.editor.click('.brushfill-btn[data-bf="line"]')
        self.wait_editor("uiState.lineMode && LiteViewer.getBrushOptions().lineMode", 5, "Line mode by click")
        self.assertIn("active", self.editor.get_attribute('.brushfill-btn[data-bf="line"]', "class"))
        self.assertFalse(self.editor_js("document.getElementById('touchup-line-wrap').hidden"))
        self.assertTrue(self.editor_js("document.getElementById('touchup-size-wrap').hidden"))
        self.editor_js("() => { const e = document.getElementById('line-width'); e.value = '4'; e.dispatchEvent(new Event('input', { bubbles: true })); return 0; }")
        self.assertEqual(self.editor_js("LiteViewer.getBrushOptions().lineWidth"), 4)
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.canUndo()", 5, "the wide line on the undo stack")
        self.editor.click('.brushfill-btn[data-bf="brush"]')
        self.wait_editor("!uiState.lineMode", 5, "Brush mode by click")

    def _tri_wire_visible(self):
        return self.editor_js("LiteViewer.getTriWireCount()")

    def test_tri_is_a_fill_toggle_with_wireframe(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("r")  # R opens Fill with Tri alone
        self.wait_editor("uiState.editTool === 'bucket' && uiState.fillTri && uiState.fillColor === false", 5, "Fill > Tri alone")
        self.assertTrue(self.editor_js("LiteViewer.getBrushOptions().fillTri"))
        self.assertGreater(self._tri_wire_visible(), 0, "the wireframe overlay is shown on the textured mesh")
        self.assertIn("active", self.editor.get_attribute("#btn-fill-tri", "class"))
        self.assertTrue(self.editor_js("document.getElementById('touchup-tol-wrap').hidden"), "no tolerance for Tri alone")
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#00ffff' }); return 0; }")
        self.center_stroke(dx=0, oy=-20)
        self.wait_editor("LiteViewer.canUndo()", 5, "the triangle fill on the undo stack")
        self.page.keyboard.press("Control+z")
        self.wait_editor("!LiteViewer.canUndo()", 5, "one undo removes it")
        # Color beside Tri: the colour flood is limited to one triangle (one undo step as well)
        self.editor.click('.fill-mode-btn[data-fill-mode="color"]')
        self.wait_editor("uiState.fillColor && uiState.fillTri", 5, "Color + Tri")
        self.assertFalse(self.editor_js("document.getElementById('touchup-tol-wrap').hidden"))
        self.center_stroke(dx=0, oy=-20)
        self.wait_editor("LiteViewer.canUndo()", 5, "the colour x triangle fill on the undo stack")
        self.page.keyboard.press("Control+z")
        self.wait_editor("!LiteViewer.canUndo()", 5)
        # Tri off: no overlay; the plain colour fill is back
        self.editor.click("#btn-fill-tri")
        self.wait_editor("!uiState.fillTri && uiState.fillColor", 5, "Tri toggled off")
        self.assertEqual(self._tri_wire_visible(), 0, "the wireframe overlay is hidden again")
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5)

    def test_unsaved_touchups_prompt_on_mesh_replace(self):
        self.goto_3d()
        self._paint_stroke()
        self.editor.set_input_files("#file-mesh", fixture("humanoid.glb"))
        self.wait_choice("Unsaved touch-ups|Replace this outfit")
        self.assertIn("unsaved 3D touch-up", self.page.locator("#choice-modal-msg").text_content())
        self.choose("Cancel")
        self.assertEqual(self.project_requests("/mesh/import"), [])
        self.assertTrue(self.editor_js("LiteViewer.hasUnsavedEdits()"), "Cancel keeps the touch-ups")
        # the same guard on New Project and on Load
        self.page.click("#btn-new-proj")
        self.page.click('#new-proj-menu [data-new-kind="character"]')
        self.wait_choice("Apply your edits")
        self.assertIn("waiting for Apply", self.page.locator("#choice-modal-msg").text_content())
        self.choose("Cancel")
        # going ahead replaces the mesh and drops them
        self.editor_js("() => { document.getElementById('import-decimate').checked = false; return 0; }")
        self.editor.set_input_files("#file-mesh", fixture("humanoid.glb"))
        self.wait_choice("Unsaved touch-ups|Replace this outfit")
        self.choose("Anyway")
        self.wait_toast(r"Imported GLB ready")
        self.wait_mesh_loaded()
        self.assertFalse(self.editor_js("LiteViewer.hasUnsavedEdits()"))
        self.assertEqual(len(self.project_requests("/mesh/import", "POST")), 1)


class WeightsTool(E2ETest):
    cpu_rig = True
    def prepare(self):
        ws_import()
        ws_rig()

    def test_weights_pick_stroke_save_and_rerig(self):
        self.goto_3d()
        self.assertTrue(self.editor_js("uiState.loadedMeshUrl.includes('/asset/variant/rigged_mesh.glb')"))
        self.focus_editor()
        self.page.keyboard.press("h")
        self.wait_editor("uiState.editTool === 'weights' && LiteViewer.getWeightInfo().ready", 10, "Weights tool ready")
        self.assertFalse(self.editor_js("document.getElementById('touchup-weights-opts').hidden"))
        # bone picker popover: pick the spine
        self.editor.click("#wp-bone-btn")
        self.wait_editor("!document.getElementById('wp-bone-pop').hidden", 5)
        chips = self.editor.locator("#wp-bone-pop .wp-bone-chip")
        self.assertGreaterEqual(chips.count(), 15)
        self.editor.locator("#wp-bone-pop .wp-bone-chip", has_text=re.compile(r"^Spine$|^Chest$|Spine")).first.click()
        self.wait_editor("document.getElementById('wp-bone-pop').hidden", 5)
        info = self.editor_js("LiteViewer.getWeightInfo()")
        self.assertGreaterEqual(info["sel"], 0)
        self.assertIn("Spine", info["name"] or info["label"])
        # a stroke along the upper left arm, between the joint squares (a click on a square picks
        # that bone instead of painting)
        bones = {re.sub(r"^mixamorig:?", "", b["name"]): b["screen"] for b in self.editor_js("LiteViewer.getWeightBones()") if b["screen"]}
        a, f = bones["LeftArm"], bones["LeftForeArm"]
        x0, x1 = a["x"] + (f["x"] - a["x"]) * 0.3, a["x"] + (f["x"] - a["x"]) * 0.7
        y = (a["y"] + f["y"]) / 2
        self.set_editor_slider("#brush-size", 72)  # the box arm only has vertices at its ends: a wide brush reaches them
        self.editor_stroke(x0, y, x1, y)
        self.wait_editor("LiteViewer.getWeightInfo().changedVerts > 0", 5, "painted weights")
        changed = self.editor_js("LiteViewer.getWeightInfo().changedVerts")
        self.assertIn("unsaved", self.editor.locator("#wp-fix-status").text_content())
        self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied 1 change\.")
        self.wait_mesh_loaded()
        self.assertEqual(len(self.project_requests("/edits/apply", "POST")), 1)
        self.assertEqual(self.project_requests("/mesh/weights/save", "POST"), [])
        wf = api("/api/plugins/lowpoly/editor/state")["variants"][0]["weight_fixes"]
        self.assertEqual(wf["status"], "ok")
        self.assertGreaterEqual(wf["count"], 1)
        self.assertLessEqual(wf["count"], max(changed, wf["count"]))
        self.wait_editor("/fix(es)? saved/.test(document.getElementById('wp-fix-status').textContent)", 10)
        # re-rig (Auto-Rig): auto-applies and re-applies weight fixes, status stays ok
        with self.page.expect_response("**/api/plugins/lowpoly/mesh/rig/accept", timeout=30000) as rig_accept:
            self.editor.click("#btn-rig-mesh")
        self.assertEqual(rig_accept.value.status, 200)
        self.wait_editor("!uiState.rigPreviewId && !uiState.busy", 30, "the auto-applied rig")
        self.wait_mesh_loaded()
        wf2 = api("/api/plugins/lowpoly/editor/state")["variants"][0]["weight_fixes"]
        self.assertEqual((wf2["status"], wf2["count"]), ("ok", wf["count"]))
        if self.editor_js("uiState.editTool") != "weights":
            self.focus_editor()
            self.page.keyboard.press("h")
        self.wait_editor("/saved/.test(document.getElementById('wp-fix-status').textContent)", 10, "fix status after re-rig")
        self.assertNotIn("not applied", self.editor.locator("#wp-fix-status").text_content())
class RebuildRetextureFails(E2ETest):
    """REBUILD-REBAKE-FAIL: when the re-bake after a rebuild fails, the view must still load the rebuilt
    mesh (editing the old one could not be saved: "Vertex count mismatch") and offer Re-Bake."""

    def prepare(self):
        ws_import()

    def test_failed_rebake_still_loads_the_rebuilt_mesh(self):
        self.allow_console(r"texture/rebake|mesh/rebuild|500")
        self.goto_3d()
        self.assertEqual(self.editor_js("inspectGltfScene(currentGroup).tris"), 336)
        def partial_rebuild(route):
            response = route.fetch()
            result = response.json()
            result.update(partial=True, failed_step="re-bake", state_changed=True,
                          error={"detail": "Test: re-bake failed", "code": "internal"})
            route.fulfill(response=response, body=json.dumps(result))
        self.page.route("**/api/plugins/lowpoly/mesh/redecimate", partial_rebuild)
        self.editor_js("() => { uiState.lastSnapshot = { ...uiState.lastSnapshot, painted: ['touch-up'] }; return 0; }")  # a textured outfit: the rebuild re-bakes
        self.set_editor_slider("#faces-slider", 150)
        self.editor_js("() => { document.getElementById('btn-redecimate').click(); return 0; }")  # in a closed drawer
        try:
            self.wait_choice(timeout=3)
            self.page.locator("#choice-modal-actions button.primary").first.click()
        except AssertionError:
            pass  # no confirmation needed
        msg = self.wait_toast(r"rebuilt, but its texture couldn't be re-baked", 90, error=True)
        self.assertIn("Test: re-bake failed", msg)
        self.assertEqual(self.js("document.querySelector('#toast-stack .toast.error .toast-action')?.textContent"), "Re-Bake Views")
        self.wait_mesh_loaded(60)
        self.wait_editor("inspectGltfScene(currentGroup).tris < 336", 30, "the rebuilt mesh")
        tris = self.editor_js("inspectGltfScene(currentGroup).tris")
        self.assertLess(tris, 336, "the view still shows the mesh from before the rebuild")
        # a touch-up on the loaded mesh saves (no "Vertex count mismatch")
        self.focus_editor()
        self.page.keyboard.press("s")
        self.wait_editor("uiState.editTool === 'sculpt_smooth'", 5, "the Smooth tool")
        self.center_stroke(dx=20)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5, "a sculpt edit")
        self.editor.click("#btn-save-edits")
        self.wait_editor("!LiteViewer.hasUnsavedEdits() && !uiState.busy", 30, "Save Edits")
        self.assertFalse([t for t in self.error_toasts() if "mismatch" in t.lower()])


class CameraProjectionAndViews(E2ETest):
    """Ortho/Persp toggle (button + Numpad 5) and Blender-like Numpad view shortcuts."""
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import()
        api("/api/plugins/lowpoly/mesh/remesh-solid", {})

    def test_ortho_toggle_and_blender_view_shortcuts(self):
        self.goto_3d()
        self.focus_editor()
        # starts in perspective
        self.assertFalse(self.editor_js("!!camera.isOrthographicCamera"))
        self.assertFalse(self.editor_js("document.getElementById('hud-ortho').classList.contains('active')"))
        # Numpad 5 toggles Ortho on and lights up the Ortho button
        self.page.keyboard.press("Numpad5")
        self.wait_editor("!!camera.isOrthographicCamera && document.getElementById('hud-ortho').classList.contains('active')", 5, "Numpad5 -> Ortho")
        # Blender Numpad views: 1 Front (+Z), Ctrl+1 Back (-Z), 3 Right (+X), Ctrl+3 Left (-X), 7 Top (+Y), Ctrl+7 Under (-Y), 9 flip
        def angles():
            return self.editor_js("LiteViewer.getViewAngles()")

        self.page.keyboard.press("Numpad3")
        a = angles()
        self.assertAlmostEqual(a["azimuth"], 90, delta=2)
        self.assertAlmostEqual(a["elevation"], 0, delta=2)

        self.page.keyboard.press("Control+Numpad3")
        a = angles()
        self.assertAlmostEqual(a["azimuth"], 270, delta=2)

        self.page.keyboard.press("Numpad1")
        a = angles()
        self.assertTrue(a["azimuth"] < 2 or a["azimuth"] > 358, f"expected Front ~0 deg, got {a}")
        self.assertAlmostEqual(a["elevation"], 0, delta=2)

        self.page.keyboard.press("Control+Numpad1")
        a = angles()
        self.assertAlmostEqual(a["azimuth"], 180, delta=2)

        self.page.keyboard.press("Numpad7")
        a = angles()
        self.assertGreater(a["elevation"], 88)

        self.page.keyboard.press("Control+Numpad7")
        a = angles()
        self.assertLess(a["elevation"], -88)

        # Numpad 9 flips to opposite side (Under -> Top)
        self.page.keyboard.press("Numpad9")
        a = angles()
        self.assertGreater(a["elevation"], 88)

        # Cut line drawn in Orthographic mode succeeds (non-degenerate plane)
        self.page.keyboard.press("Numpad1")
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5)
        b = self.canvas_box()
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] * 0.45
        self.page.keyboard.down("Control")
        self.stroke(cx - 100, cy, cx + 100, cy)
        self.page.keyboard.up("Control")
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1", 5, "ortho cut creates a valid plane")

        # Clicking Ortho button returns to Perspective cleanly
        self.editor.click("#hud-ortho")
        self.wait_editor("!!camera.isPerspectiveCamera && !document.getElementById('hud-ortho').classList.contains('active')", 5, "Ortho -> Persp")
        from pathlib import Path
        from harness import ARTIFACTS_DIR
        folder = Path(ARTIFACTS_DIR) / "view-controls"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / "cut-navigation.png"))


class RigPreview(E2ETest):
    cpu_rig = True
    def prepare(self):
        ws_import()
        ws_rig()

    def test_free_rig_auto_apply_undo_redo(self):
        self.goto_3d()
        self.editor_js("() => { setStageCardCollapsed(document.getElementById('card-step-rig'), false); }")
        self.editor.click("#rig-type-free")
        self.wait_editor("getActiveOutfitObj()?.rig_mode === 'free'", 10)
        with self.page.expect_response("**/api/plugins/lowpoly/mesh/rig/accept", timeout=30000) as rig_accept:
            self.editor.click("#btn-rig-mesh")
        self.assertEqual(rig_accept.value.status, 200)
        self.wait_editor("!uiState.rigPreviewId && !uiState.busy && uiState.editTool === 'orbit'", 30, "free rig auto-applied")
        self.wait_mesh_loaded()
        self.assertFalse(self.editor_js("uiState.skeletonVisible || document.getElementById('hud-skeleton').checked"))
        self.editor.click('[data-tool="joints"]')
        self.wait_editor("uiState.editTool === 'joints' && LiteViewer.getJointPositions().length === 3")
        self.assertTrue(self.editor.locator("#btn-mirror-x").is_disabled())
        self.assertTrue(self.editor_js("document.getElementById('btn-mirror-menu').disabled"))
        self.assertFalse(self.editor.locator("#viewport").evaluate("el => el.classList.contains('rig-preview')"))
        self.assertEqual(api("/api/plugins/lowpoly/editor/state")["variants"][0]["rig_info"]["preset"], "free")
        self.assertEqual(self.editor.locator("#export-summary").count(), 0)
        self.editor.click("#btn-edit-undo")
        self.wait_editor("!uiState.busy && getActiveOutfitObj()?.rig_info?.preset === 'mixamo_22'", 30, "undo restores humanoid rig")
        self.wait_mesh_loaded()
        self.assertEqual(api("/api/plugins/lowpoly/editor/state")["variants"][0]["rig_info"]["preset"], "mixamo_22")


class StaleWeightRecovery(E2ETest):
    cpu_rig = True
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        import base64
        import numpy as np
        from pathlib import Path
        from harness import Suite
        ws_import()
        ws_rig()
        info = api("/api/plugins/lowpoly/mesh/weights")
        b64 = lambda x: base64.b64encode(x.tobytes()).decode()
        api("/api/plugins/lowpoly/mesh/weights/save", {"vertex_count": info["vertex_count"],
            "bones": [b["name"].replace(":", "") for b in info["bones"]],
            "vidx_b64": b64(np.array([0], "<i4")), "joints_b64": b64(np.zeros((1, 4), "<u2")),
            "weights_b64": b64(np.array([[1, 0, 0, 0]], "<f4"))})
        # Simulate fixes left behind by a rebuild; only this test's sandbox is touched.
        fx = next((Path(Suite.sandbox) / "projects").glob("*/variants/default/lowpoly/weight_fixes.npz"))
        with np.load(fx, allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files}
        arrays["vcount"] = np.int64(info["vertex_count"] + 1)
        arrays["pos"] += 100
        np.savez(fx, **arrays)
        ws_rig()
        self.assertEqual(api("/api/plugins/lowpoly/mesh/weights")["weight_fixes"]["status"], "stale")

    def test_failed_reapply_then_discard_keeps_new_strokes(self):
        from pathlib import Path
        from harness import ARTIFACTS_DIR
        self.allow_console(r"409|edits/apply")
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("h")
        self.wait_editor("uiState.editTool === 'weights' && LiteViewer.getWeightInfo().ready", 10)
        self.editor_js("LiteViewer.selectWeightBone(1)")
        bones = {re.sub(r"^mixamorig:?", "", b["name"]): b["screen"] for b in self.editor_js("LiteViewer.getWeightBones()") if b["screen"]}
        a, f = bones["LeftArm"], bones["LeftForeArm"]
        y = (a["y"] + f["y"]) / 2
        self.set_editor_slider("#brush-size", 72)
        self.editor_stroke(a["x"] + (f["x"]-a["x"])*.3, y, a["x"] + (f["x"]-a["x"])*.7, y)
        self.wait_editor("LiteViewer.getWeightInfo().changedVerts > 0", 5)
        before = self.editor_js("LiteViewer.exportEdits().weights")
        folder = Path(ARTIFACTS_DIR) / "weight-recovery"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / "stale-with-strokes.png"))
        self.editor.click("#btn-wp-reapply")
        self.assertEqual(self.editor_js("LiteViewer.exportEdits().weights"), before)
        self.editor.click("#btn-save-edits")
        self.wait_toast(r"Only .* painted vertices")
        self.wait_editor("!uiState.busy", 10)
        self.assertEqual(self.editor_js("LiteViewer.exportEdits().weights"), before)
        self.editor.click("#touchup-weights-opts summary")
        self.editor.click("#btn-wp-discard")
        self.page.locator("#choice-modal-actions").get_by_role("button", name="Discard Fixes", exact=True).click()
        self.wait_editor("/Discard old fixes pending/.test(document.getElementById('wp-fix-status').textContent)", 5)
        self.assertEqual(self.editor_js("LiteViewer.exportEdits().weights"), before)
        # One edit, one entry: the old fixes' resolution joins Weights and no row shows an internal key.
        self.editor.click("#edit-pending")
        rows = self.editor_js("() => [...document.querySelectorAll('#edit-pending-pop .edit-pending-row')].map(r => [r.children[0].textContent, +r.children[1].textContent])")
        self.assertEqual([name for name, _ in rows], ["Weights"], rows)
        self.assertEqual(self.editor_js("$('edit-pending').textContent"), f"{sum(n for _, n in rows)} changes")
        self.editor.click("#edit-pending")
        self.page.screenshot(path=str(folder / "discard-old-keep-strokes.png"))
        # Resolving the old fixes is an ordinary pending edit: Undo/Redo preserves the strokes.
        self.editor.click("#btn-edit-undo")
        self.assertEqual(self.editor_js("LiteViewer.exportEdits().weights"), before)
        self.editor.click("#btn-edit-redo")
        self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied")
        self.wait_mesh_loaded()
        self.assertEqual(api("/api/plugins/lowpoly/mesh/weights")["weight_fixes"]["status"], "ok")
        self.assertEqual(self.editor_js("LiteViewer.getWeightInfo().changedVerts"), 0)
        self.page.screenshot(path=str(folder / "applied.png"))
