"""CSG Cut Tool E2E contract: Box & Cylinder primitives, Separate/Carve modes, Mirror X,
world-aligned placement, live selection toggles, Side View inset, and real CPU-SDF Apply."""

import os

from harness import E2ETest, api, ws_import


def _maybe_shot(page, name):
    out = os.environ.get("POLYSPRITE_CSG_SHOTS")
    if out:
        os.makedirs(out, exist_ok=True)
        page.wait_for_timeout(220)
        page.screenshot(path=os.path.join(out, name))


class CutCsgControlsAndApply(E2ETest):
    def prepare(self):
        ws_import()
        api("/api/plugins/lowpoly/mesh/remesh-solid", {"variant": "default", "max_faces": 1500})

    def test_csg_controls_fit_and_toggle(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        self.goto_3d()
        self.editor.click("#btn-mirror-x")
        self.wait_editor("brush.mirrorX && mirrorGuide.group?.visible", 5)
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn && !$('knife-panel').hidden", 5, "Cut tool open")

        self.assertTrue(self.editor_js("""$('btn-mirror-x').disabled && $('btn-mirror-menu').disabled
            && $('btn-mirror-x').getAttribute('aria-pressed') === 'false'
            && !brush.mirrorX && !mirrorGuide.group?.visible"""))
        self.assertIn("Box", self.editor_js("$('btn-mirror-x').title"))
        _maybe_shot(self.page, "line.png")

        # Line mode (default): Separate/Carve and Mirror X hidden, Gap visible
        self.assertTrue(self.editor_js("$('knife-op-seg').hidden"))
        self.assertTrue(self.editor_js("$('btn-knife-mirror').hidden"))
        self.assertFalse(self.editor_js("$('knife-gap-wrap').hidden"))

        # Switch to Box: Separate/Carve and Mirror X appear, still fits on one row inside options bar
        self.editor.click(".knife-shape-btn[data-knife-shape='box']")
        self.wait_editor("uiState.knifeShape === 'box'", 5, "Box shape active")
        self.assertFalse(self.editor_js("$('knife-op-seg').hidden"))
        self.assertFalse(self.editor_js("$('btn-knife-mirror').hidden"))
        self.assertFalse(self.editor_js("$('knife-gap-wrap').hidden"))

        _maybe_shot(self.page, "box.png")
        # Switch to Carve: Gap hides cleanly
        self.editor.click(".knife-op-btn[data-knife-op='carve']")
        self.wait_editor("uiState.knifeOp === 'carve'", 5, "Carve mode active")
        self.assertTrue(self.editor_js("$('knife-gap-wrap').hidden"))

        # Switch back to Separate and check layout bounds at 1366x768 (no clipping / overflow)
        self.editor.click(".knife-op-btn[data-knife-op='separate']")
        self.wait_editor("!$('knife-gap-wrap').hidden", 5, "Gap back in Separate mode")
        fit = self.editor_js("""() => {
          const panel = $('knife-panel');
          const row = panel.parentElement;
          const pr = panel.getBoundingClientRect();
          const rr = row.getBoundingClientRect();
          const kids = Array.from(panel.children).filter(el => !el.hidden);
          const wrapped = kids.some(el => Math.abs(el.getBoundingClientRect().top - kids[0].getBoundingClientRect().top) > 10);
          return { overflowX: pr.right > rr.right + 2, wrapped, h: Math.round(pr.height) };
        }""")
        self.assertFalse(fit["overflowX"], f"knife-panel overflowed horizontally: {fit}")
        self.assertFalse(fit["wrapped"], f"knife-panel wrapped onto two rows: {fit}")

        # Switch back to Line: CSG-only controls hide again
        self.editor.click(".knife-shape-btn[data-knife-shape='plane']")
        self.wait_editor("$('knife-op-seg').hidden && $('btn-knife-mirror').hidden", 5, "Line mode hides CSG controls")

        self.focus_editor()
        self.page.keyboard.press("Escape")
        self.wait_editor("!uiState.knifeOn && !$('btn-mirror-menu').disabled", 5)
        self.editor.click("#btn-mirror-x")
        self.wait_editor("brush.mirrorX && mirrorGuide.group?.visible", 5)

    def test_place_box_and_cylinder_toggle_props_and_apply(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5, "Cut tool")

        # 1) Place a world-aligned Box cut on the mesh
        self.editor.click(".knife-shape-btn[data-knife-shape='box']")
        self.wait_editor("uiState.knifeShape === 'box'", 5)
        b = self.canvas_box()
        cx, cy = b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.5
        self.stroke(cx - 32, cy - 28, cx + 32, cy + 28)
        self.wait_editor("LiteViewer.getKnifeCuts().length === 1", 5, "box cut placed")

        cut0 = self.editor_js("LiteViewer.getKnifeCuts()[0]")
        self.assertEqual(cut0["kind"], "box")
        self.assertEqual(cut0["mode"], "separate")
        self.assertEqual(cut0["axis_u"], [1, 0, 0])
        self.assertEqual(cut0["axis_v"], [0, 1, 0])
        self.assertEqual(cut0["axis_w"], [0, 0, 1])
        self.assertFalse(cut0["mirror_x"])
        self.wait_editor("!!LiteViewer.getSelectedKnifeInfo()", 5, "new box selected")
        # Side view inset slides open for selected CSG cut
        self.wait_editor("!!document.querySelector('.knife-inset:not([hidden])')", 5, "Side view inset open")

        # 2) Toggle Carve and Mirror X live on the selected box cut
        self.editor.click(".knife-op-btn[data-knife-op='carve']")
        self.wait_editor("LiteViewer.getKnifeCuts()[0].mode === 'carve'", 5, "live Carve toggle")
        self.assertTrue(self.editor_js("$('knife-gap-wrap').hidden"))
        self.editor.click("#btn-knife-mirror")
        self.wait_editor("LiteViewer.getKnifeCuts()[0].mirror_x === true", 5, "live Mirror X toggle")
        _maybe_shot(self.page, "01_box_carve_mirror.png")

        # 3) Deselect with Esc, place an off-center Cylinder Separate cut on the right arm (+X)
        #    with Mirror X active so the X-mirrored ghost appears on the opposite arm, then Apply.
        self.page.keyboard.press("Escape")
        self.wait_editor("!LiteViewer.hasKnifeCutSelection()", 5, "deselected")
        self.page.wait_for_timeout(250)  # let side view slide closed so viewport is centered
        self.editor.click(".knife-shape-btn[data-knife-shape='cylinder']")
        self.editor.click(".knife-op-btn[data-knife-op='separate']")
        self.wait_editor("uiState.knifeShape === 'cylinder' && uiState.knifeOp === 'separate'", 5)
        arm = self.editor_js("""() => {
          currentGroup.updateMatrixWorld(true);
          let sumX = 0, sumY = 0, sumZ = 0, n = 0;
          const v = new THREE.Vector3();
          currentGroup.traverse(o => {
            if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
            const pos = o.geometry.attributes.position;
            for (let i = 0; i < pos.count; i++) {
              v.fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld);
              if (v.x > 0.25 && v.x < 0.55) { sumX += v.x; sumY += v.y; sumZ += v.z; n++; }
            }
          });
          const p = new THREE.Vector3(sumX / n, sumY / n, sumZ / n);
          p.project(camera);
          const r = renderer.domElement.getBoundingClientRect();
          return { x: r.left + (p.x + 1) / 2 * r.width, y: r.top + (1 - p.y) / 2 * r.height };
        }""")
        self.editor_stroke(arm["x"], arm["y"], arm["x"] + 26, arm["y"])
        self.wait_editor("LiteViewer.getKnifeCuts().length === 2", 5, "cylinder cut placed")
        cut1 = self.editor_js("LiteViewer.getKnifeCuts()[1]")
        self.assertEqual(cut1["kind"], "cylinder")
        self.assertEqual(cut1["mode"], "separate")
        self.assertTrue(cut1["mirror_x"])
        self.assertGreater(abs(cut1["center"][0]), 0.1)
        # World-aligned axis: exactly one cardinal component is 1
        self.assertEqual(sorted(abs(x) for x in cut1["axis"]), [0, 0, 1])
        _maybe_shot(self.page, "02_cyl_separate.png")

        # Apply both CSG cuts and verify persistence + auto-exit Cut tool + applied list badges
        self.editor.click("#btn-save-edits")
        self.wait_editor("!uiState.busy && LiteViewer.getKnifeCuts().length === 0", 45, "CSG apply finished")
        self.assertFalse(self.editor_js("uiState.knifeOn"), "Cut tool exits automatically after applying cuts")
        self.assertFalse(self.editor_js("!!document.querySelector('.knife-split:not([hidden])')"), "Knife side view closes after Apply")
        st = api("/api/plugins/lowpoly/mesh/knife-state")
        self.assertEqual(st["knife_applied"], 2)
        self.assertEqual([c.get("kind") for c in st["cuts"]], ["box", "cylinder"])
        self.assertEqual(st["cuts"][0]["mode"], "carve")
        self.assertTrue(st["cuts"][0]["mirror_x"])
        self.assertEqual(st["cuts"][1]["mode"], "separate")

        # Re-open Cut tool and verify More ▾ applied list shows badges cleanly
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn && !$('knife-panel').hidden", 5, "Cut tool reopened")
        self.editor.click("#knife-panel .opt-more summary")
        self.wait_editor("document.querySelectorAll('#knife-applied-list .knife-row').length === 2", 5, "2 applied rows")
        texts = self.editor_js("Array.from(document.querySelectorAll('#knife-applied-list .knife-row')).map(r => r.textContent)")
        self.assertIn("Box 1", texts[0])
        self.assertIn("Carve", texts[0])
        self.assertIn("×2", texts[0])
        self.assertIn("Cyl 2", texts[1])
        self.assertIn("Sep", texts[1])
        _maybe_shot(self.page, "03_applied_list.png")

    def test_cut_mode_shows_base_pose_for_moved_parts(self):
        self.goto_3d()
        self.focus_editor()

        def rendered_mean_x():
            return self.editor_js("""() => {
              currentGroup.updateMatrixWorld(true);
              let sum = 0, n = 0;
              const v = new THREE.Vector3();
              for (const rec of editModel.meshRecords) {
                const pos = rec.posAttr;
                for (let i = 0; i < pos.count; i++) {
                  v.fromBufferAttribute(pos, i).applyMatrix4(rec.mesh.matrixWorld);
                  sum += v.x; n++;
                }
              }
              return sum / Math.max(1, n);
            }""")

        base_x = rendered_mean_x()

        # Move the part with Part tool (pre-Apply pending edit)
        self.page.keyboard.press("m")
        self.wait_editor("uiState.editTool === 'sculpt_grab'", 5, "Move tool")
        self.editor.click('.grab-mode-btn[data-grab-mode="part"]')
        self.wait_editor("LiteViewer.getPartToolState().on && LiteViewer.getPartToolState().parts.length >= 1", 5, "Part tool ready")
        self.editor_js("() => { LiteViewer.selectToolPart(LiteViewer.getPartToolState().parts[0].id, true); }")
        self.wait_editor("!!LiteViewer.getPartToolState().gizmo", 5, "Part selected")
        self.editor.click("#part-more > summary")
        self.editor.fill("#part-move-x", "40")
        self.editor.press("#part-move-x", "Enter")
        self.wait_editor("LiteViewer.getUnsavedEditCount().count === 1", 5, "Pending part move")
        moved_x = rendered_mean_x()
        self.assertGreater(abs(moved_x - base_x), 0.25, f"expected moved part: base={base_x}, moved={moved_x}")

        # Entering Cut mode snaps rendered geometry back to base without losing the pending edit
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5, "Cut mode active")
        self.assertAlmostEqual(rendered_mean_x(), base_x, delta=1e-3, msg="Cut mode must display base geometry (pre-Apply)")
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"), 1, "Pending edit preserved during Cut mode")

        # Exiting Cut mode restores the pending moved pose
        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("!uiState.knifeOn", 5, "Cut mode exited")
        self.assertAlmostEqual(rendered_mean_x(), moved_x, delta=1e-3, msg="Moved pose restored after exiting Cut mode")

        # Apply the move, then verify Cut mode still snaps back to sculpt-base (post-Apply)
        self.editor.click("#btn-save-edits")
        self.wait_editor("!uiState.busy && LiteViewer.getUnsavedEditCount().count === 0", 45, "Apply part move")
        self.wait_editor("!!editModel && !!editModel.sculptBasePositions", 10, "sculptBasePositions loaded")
        applied_x = rendered_mean_x()
        self.assertAlmostEqual(applied_x, moved_x, delta=1e-2, msg="Applied mesh keeps moved pose")

        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("uiState.knifeOn", 5, "Cut mode active post-Apply")
        self.assertAlmostEqual(rendered_mean_x(), base_x, delta=1e-2, msg="Cut mode must display sculpt-base geometry (post-Apply)")

        self.focus_editor()
        self.page.keyboard.press("k")
        self.wait_editor("!uiState.knifeOn", 5, "Cut mode exited post-Apply")
        self.assertAlmostEqual(rendered_mean_x(), applied_x, delta=1e-3, msg="Applied pose restored after exiting Cut mode")

