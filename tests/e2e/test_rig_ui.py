"""Rig controls use the pixel theme and keep joints in bind pose."""
from pathlib import Path
from harness import ARTIFACTS_DIR, E2ETest, fixture, ws_import, ws_rig, ws_new, ws_concept


class RigUi(E2ETest):
    cpu_rig = True
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import()
        ws_rig()

    def capture(self, name):
        folder = Path(ARTIFACTS_DIR) / "rig-ui"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
        self.page.screenshot(path=str(folder / name))

    def test_outline_follows_wiggle(self):
        self.goto_3d()
        self.wait_mesh_loaded()
        self.editor_js("""() => {
            currentGroup.traverse(m => {
                if (m.isMesh && m.geometry.attributes._wiggle) {
                    const w = m.geometry.attributes._wiggle;
                    w.array.fill(1);
                    w.needsUpdate = true;
                }
            });
        }""")
        self.editor.select_option("#anim-select", "Walk_Cycle")
        self.wait_editor("LiteViewer.getAnimationState().clip === 'Walk_Cycle'")
        self.editor_js("() => tshEdit('Outline', cfg => { cfg.outline = 'black'; })")
        self.capture("outline.png")
        self.assertTrue(self.editor_js("""outlineEntries.some(e => e.mesh.isSkinnedMesh) &&
            outlineEntries.every(({mesh, hull, geo, mat}) => hull.skeleton === mesh.skeleton &&
                mat.skinning === !!mesh.isSkinnedMesh && geo.attributes.skinWeight === mesh.geometry.attributes.skinWeight &&
                geo.attributes._wiggle && geo.attributes._wiggle === mesh.geometry.attributes._wiggle &&
                mat.userData._ps1SnapHooked)"""))

    def test_joint_editor_locks_animation_until_tool_changes(self):
        self.goto_3d()
        self.editor.select_option("#anim-select", "Walk_Cycle")
        self.wait_editor("LiteViewer.getAnimationState().clip === 'Walk_Cycle'")
        self.editor.click('[data-tool="joints"]')
        self.wait_editor("brush.tool === 'joints' && document.getElementById('anim-select').disabled")
        self.assertEqual(self.editor_js("LiteViewer.getAnimationState().clip"), "bind")
        self.assertTrue(self.editor.locator("#anim-select").is_disabled())
        self.assertTrue(self.editor.locator("#anim-transport").is_hidden())
        self.assertFalse(self.editor_js("LiteViewer.playAnimation('Walk_Cycle')"))
        self.assertEqual(self.editor_js("LiteViewer.getAnimationState().clip"), "bind")
        self.editor_js("() => updateViewerRigControls({hasRig: true, boneCount: 22, animations: ['Walk_Cycle']})")
        self.assertTrue(self.editor.locator("#anim-select").is_disabled())
        reset = self.editor.locator("#btn-joints-auto")
        before = reset.bounding_box()
        self.editor_js("LiteViewer.onJointHover('Forearm.L')")
        self.assertEqual(reset.bounding_box(), before)
        self.editor_js("LiteViewer.onJointHover(null)")
        self.capture("joints.png")
        self.editor.click('[data-tool="weights"]')
        self.assertTrue(self.editor.locator("#anim-select").is_enabled())
        self.editor.select_option("#anim-select", "Walk_Cycle")
        self.assertEqual(self.editor_js("LiteViewer.getAnimationState().clip"), "Walk_Cycle")


class PipelineInitialCards(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def open_steps(self):
        self.wait_editor("Boolean(uiState.autoFoldKey)")
        return self.editor_js("Array.from(document.querySelectorAll('#panel-3d > .sidebar > .stage-card')).filter(c => c.offsetParent && !c.classList.contains('is-collapsed')).map(c => c.dataset.step)")

    def screenshot(self, name):
        folder = Path(ARTIFACTS_DIR) / "pipeline-initial"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / name))

    def test_new_character_opens_only_tpose_and_keeps_manual_choice(self):
        self.goto_3d(wait_mesh=False)
        self.assertEqual(self.open_steps(), ["tpose"])
        self.screenshot("new-character.png")
        self.editor.click("#card-step-rig > .stage-head")
        self.editor_js("() => syncPipelineState()")
        self.assertEqual(self.open_steps(), ["tpose", "rig"])

    def test_new_prop_opens_tpose_and_mesh(self):
        ws_new("prop")
        self.reload_app()
        self.goto_3d(wait_mesh=False)
        self.assertEqual(self.open_steps(), ["tpose", "mesh"])
        self.screenshot("new-prop.png")
        # A finished job gives each button its owner's readiness back: no mesh, no turning or finding parts
        mesh_only = ["btn-prop-turn-left", "btn-prop-flip", "btn-parts-detect"]
        locked = f"() => {mesh_only!r}.map(id => document.getElementById(id).disabled)"
        self.assertEqual(self.editor_js(locked), [True, True, True])
        self.editor_js("async () => { setBusy(true, 'Working…'); setBusy(false); }")
        self.assertEqual(self.editor_js(locked), [True, True, True])
        self.editor.set_input_files("#file-tpose", fixture("concept.png"))
        self.wait_toast("Clean View image uploaded")
        edit = self.editor.locator("#btn-edit-tpose")
        self.screenshot("clean-view.png")
        edit.click()
        self.wait_editor("picItem()?.key === 'outfit:default' && $('pic-img').naturalWidth")
        self.page.keyboard.press("Escape")
        self.editor.click("#btn-clear-tpose")
        self.wait_editor("uiState.applyHistory?.undo_label === 'Clear the T-pose or Clean View'")
        self.assertTrue(edit.is_hidden())
        self.editor.click("#btn-edit-undo")
        self.wait_toast("Undone: Clear the T-pose or Clean View")
        self.assertTrue(edit.is_visible())

    def test_imported_character_closes_done_and_later_steps(self):
        ws_concept()
        ws_import()
        self.reload_app()
        self.goto_3d()
        self.assertEqual(self.open_steps(), ["mesh", "texture"])
        self.screenshot("imported-character.png")
