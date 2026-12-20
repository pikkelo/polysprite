"""Texture readiness and compact paint choices at the supported artist viewport."""
from pathlib import Path
from harness import ARTIFACTS_DIR, E2ETest, Suite, http
from test_edit_model import EditModelBase


class TextureReadiness(EditModelBase):
    viewport = {"width": 1366, "height": 768}

    def tearDown(self):
        try:
            painter = getattr(self, "_original_painter", None)
            if painter:
                response = http(
                    Suite.base(),
                    "/api/plugins/lowpoly/texture/painters",
                    # 0 is no chosen size: a saved one would outlast the Fast quality in the next tests
                    body={"paint_backend": painter, "paint_resolution": 0},
                )
                if response.status != 200:
                    raise AssertionError(f"could not restore paint settings: {response.status} {response.body!r}")
        finally:
            super().tearDown()

    def shot(self, name):
        folder = Path(ARTIFACTS_DIR) / "texture-readiness"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / (name + ".png")))

    def locked_cards(self):
        return self.editor_js("""() => ['card-step-texture', 'card-colors']
          .filter((id) => document.getElementById(id).classList.contains('step-locked'))""")

    def test_existing_texture_and_generate_reference_are_independent(self):
        self.goto_3d()
        status = self.editor.locator("#step-status-texture")
        self.assertEqual(status.inner_text(), "Generate needs a concept or T-pose")
        self.assertTrue(self.editor.is_disabled("#btn-paint-bake"))
        self.assertEqual(self.locked_cards(), ["card-step-texture", "card-colors"])
        self.shot("before-apply")
        self._paint()
        self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied 1 change", 60)
        self.wait_mesh_loaded()
        self.wait_editor("document.getElementById('step-status-texture').classList.contains('ready')", 10)
        self.assertEqual(status.inner_text(), "✓ Texture ready\nGenerate needs a concept or T-pose")
        self.assertTrue(self.editor.is_disabled("#btn-paint-bake"))
        self.assertEqual(self.locked_cards(), [])
        self.assertTrue(self.editor_js("document.getElementById('card-step-texture').classList.contains('step-done')"))
        self.assertTrue(self.editor_js("document.getElementById('card-colors').classList.contains('step-done')"))
        self.assertFalse(self.editor_js("document.getElementById('card-step-texture').classList.contains('step-next')"))
        self.assertFalse(self.editor_js("document.getElementById('btn-refine-texture').classList.contains('primary')"))
        self.assertFalse(self.editor.is_disabled("#btn-edit-undo"))
        self.shot("after-apply")
        self.editor.click("#btn-edit-undo")
        self.wait_toast(r"Undone", 30)
        self.wait_mesh_loaded()
        self.wait_editor("!document.getElementById('step-status-texture').classList.contains('ready')", 10)
        self.assertFalse(self.editor_js("document.getElementById('card-colors').classList.contains('step-done')"))
        self.assertEqual(status.inner_text(), "Generate needs a concept or T-pose")
        self.shot("after-undo")

    def test_resolution_labels_fit_and_selection_persists(self):
        initial = http(Suite.base(), "/api/plugins/lowpoly/texture/painters")
        self.assertEqual(initial.status, 200)
        self._original_painter = initial.json()["paint_backend"]
        response = http(
            Suite.base(),
            "/api/plugins/lowpoly/texture/painters",
            body={"paint_backend": "anima_mvpaint", "paint_resolution": 768},
        )
        self.assertEqual(response.status, 200)
        self.assertEqual(response.json()["paint_backend"], "anima_mvpaint")
        self.reload_app()
        self.goto_3d()
        if self.editor_js("document.getElementById('card-step-texture').classList.contains('is-collapsed')"):
            self.editor.click("#card-step-texture > .stage-head")
        self.editor_js("() => { document.getElementById('tex-more').open = true; }")  # Texture › More › Paint size
        self.editor.locator("#paint-resolution").scroll_into_view_if_needed()
        # Exercise options populated from backend metadata, including the widest supported size.
        self.editor_js("() => fillPaintResOptions(document.getElementById('paint-resolution'), [512, 768, 1024], 'hunyuan')")
        self.assertEqual(self.editor.locator("#paint-resolution option").all_text_contents(),
                         ["512 px", "768 px", "1024 px"])
        self.editor_js("() => fillPaintResOptions(document.getElementById('paint-resolution'), [512, 768, 1024], 'anima_mvpaint')")
        labels = self.editor.locator("#paint-resolution option").all_text_contents()
        self.assertEqual(labels, ["512 px", "768 px", "1024 px"])
        fit = self.editor_js("""() => {
          const el = document.getElementById('paint-resolution');
          const ctx = document.createElement('canvas').getContext('2d');
          const style = getComputedStyle(el); ctx.font = style.font;
          const width = Math.max(...Array.from(el.options, o => ctx.measureText(o.text).width));
          return width + parseFloat(style.paddingLeft) + parseFloat(style.paddingRight) + 24 <= el.clientWidth;
        }""")
        self.assertTrue(fit, "Each resolution label must fit beside the native select arrow")
        self.editor_js("() => updatePaintBackendUi(false)")
        self.assertEqual(self.editor.locator("#paint-resolution-warning").count(), 0)
        self.assertIsNone(self.editor.locator("#paint-resolution").get_attribute("aria-describedby"))
        self.editor.select_option("#paint-resolution", "1024")
        self.wait_editor("document.getElementById('paint-resolution').value === '1024'", 5)
        self.assertIsNone(self.editor.locator("#paint-resolution").get_attribute("aria-describedby"))
        self.shot("resolution-1024")
        self.editor.select_option("#paint-resolution", "512")
        self.wait_editor("document.getElementById('paint-resolution').value === '512'", 5)
        self.shot("resolution")
        # The editor saves 200 ms after the last change; a reload before that brings back the stored size.
        self.wait_editor("workspaceUnsaved === false", 10, "the workspace settings save")
        self.reload_app()
        self.goto_3d()
        self.assertEqual(self.editor.input_value("#paint-resolution"), "512")


class PropSidebarCompletionInheritance(E2ETest):
    viewport = {"width": 1366, "height": 768}
    kind = "prop"

    def prepare(self):
        from harness import api, ws_import
        ws_import()
        api("/api/plugins/lowpoly/props/parts/detect", {"variant": "default"})

    def test_colors_inherit_step_done(self):
        self.goto_3d()
        self.wait_editor("document.getElementById('card-parts').classList.contains('step-done')", 10, "Parts done")
        # Paint + apply so Texture becomes ready without Refine
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5)
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#ff00ff', size: 60, strength: 1 }); return 0; }")
        hit = self.editor_js("""() => {
          currentGroup.updateMatrixWorld(true);
          const box = new THREE.Box3();
          for (const rec of editModel.meshRecords) box.expandByObject(rec.mesh);
          const p = box.getCenter(new THREE.Vector3()).project(camera);
          const r = renderer.domElement.getBoundingClientRect();
          return { x: r.left + (p.x + 1) / 2 * r.width, y: r.top + (1 - p.y) / 2 * r.height };
        }""")
        frame = self.page.locator("iframe[data-page=editor3d]").bounding_box()
        x, y = hit["x"] + frame["x"], hit["y"] + frame["y"]
        self.stroke(x - 25, y, x + 25, y)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5)
        self.editor.click("#btn-save-edits")
        self.wait_toast(r"^Applied 1 change", 60)
        self.wait_mesh_loaded()
        self.wait_editor("document.getElementById('card-step-texture').classList.contains('step-done')", 10)
        self.assertTrue(self.editor_js("document.getElementById('card-colors').classList.contains('step-done')"))
        self.assertTrue(self.editor_js("document.getElementById('card-parts').classList.contains('step-done')"))
        self.assertFalse(self.editor_js("document.getElementById('card-step-texture').classList.contains('step-next')"))
        self.assertFalse(self.editor_js("document.getElementById('btn-refine-texture').classList.contains('primary')"))
        # Collapse cards so all step badges are visible at 1366x768 for visual inspection
        self.editor_js("""() => {
          document.querySelectorAll('#panel-3d > .sidebar > .stage-card').forEach(c => setStageCardCollapsed(c, true));
        }""")
        self.page.wait_for_timeout(150)
        folder = Path(ARTIFACTS_DIR) / "texture-readiness"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / "prop-sidebar-completion-1366x768.png"))
