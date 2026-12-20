"""Approved view menus and model-relative CSS camera navigation on the real studio."""
from pathlib import Path
from harness import ARTIFACTS_DIR, E2ETest, known_bug, ws_import, ws_save


class ViewControls(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import()
        ws_save("view_controls")

    def shot(self, name):
        folder = Path(ARTIFACTS_DIR) / "view-controls"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / (name + ".png")))

    def test_same_outfit_id_in_another_project_resets_the_camera(self):
        self.goto_3d()
        self.editor_js("""async () => {
            const st = uiState.lastSnapshot;
            LiteViewer.setCameraView(0, 90);
            uiState._outfitSessionProj = uiState.project.path = "another_project";
            await applySessionSnapshot(st, true);
        }""")
        self.assertAlmostEqual(self.editor_js("LiteViewer.getViewAngles().azimuth"), 0, delta=1)

    def test_grid_and_preview_survive_reload(self):
        self.goto_3d()
        self.editor.click('#hud-overlays-menu > summary')
        self.editor.uncheck('#hud-grid')
        self.editor.click('#hud-preview-menu > summary')
        self.editor.check('#hud-ps1')
        self.editor.click('[data-view-light=dither]')
        self.page.reload()
        self.wait_ready()
        self.goto_3d()
        self.assertFalse(self.editor.is_checked('#hud-grid'))
        self.assertTrue(self.editor.is_checked('#hud-ps1'))
        self.assertEqual(self.editor_js('LiteViewer.state.light'), 'dither')

    def test_pixelated_preserves_lighting_and_shading(self):
        self.goto_3d()
        # Use diffuse test surfaces so lighting choices are visible regardless of imported material extensions.
        self.editor_js("""() => {
            for (const rec of editModel.meshRecords) {
                rec.mesh.geometry.computeVertexNormals();
                const material = new THREE.MeshStandardMaterial({ map: rec.stdMat.map,
                    metalness: 0, roughness: 1, skinning: !!rec.mesh.isSkinnedMesh, side: rec.stdMat.side });
                originalMaterials.set(rec.mesh, material);
                rec.stdMat = material;
            }
        }""")
        self.editor.locator('#hud-preview-menu > summary').click()
        if self.editor.is_visible('#hud-wiggle'):
            self.editor.uncheck('#hud-wiggle')
        for unlit in (False, True):
            self.editor.click(f'[data-view-option="unlit"][data-value="{str(unlit).lower()}"]')
            for flat in (False, True):
                self.editor.click('[data-view-option="unlit"][data-value="false"]')
                self.editor.click(f'[data-view-option="flatShading"][data-value="{str(flat).lower()}"]')
                self.editor.click(f'[data-view-option="unlit"][data-value="{str(unlit).lower()}"]')
                for pixelated in (True, False):
                    self.editor.set_checked('#hud-ps1', pixelated)
                    actual = self.editor_js("""() => {
                        const materials = [];
                        currentGroup.traverse(node => {
                            if (node.isMesh && !node.userData.partsOverlay) {
                                materials.push({ basic: !!node.material.isMeshBasicMaterial,
                                    flat: node.material.flatShading === undefined ? null : node.material.flatShading });
                            }
                        });
                        return { unlit: LiteViewer.state.unlit, flat: LiteViewer.state.flatShading,
                            pixelated: LiteViewer.state.ps1, materials };
                    }""")
                    self.assertEqual(actual['unlit'], unlit)
                    self.assertEqual(actual['flat'], flat)
                    self.assertEqual(actual['pixelated'], pixelated)
                    self.assertTrue(actual['materials'])
                    for material in actual['materials']:
                        self.assertEqual(material['basic'], unlit)
                        if not unlit:
                            self.assertEqual(material['flat'], flat)
                    if pixelated:
                        # every drawn pixel covers the same whole number of screen pixels, up to the view's edges
                        block = self.editor_js("""() => {
                            const view = document.getElementById('viewport'), canvas = view.querySelector('canvas');
                            const box = canvas.getBoundingClientRect();
                            return [box.width * devicePixelRatio / canvas.width, box.height * devicePixelRatio / canvas.height,
                                box.width >= view.clientWidth && box.height >= view.clientHeight];
                        }""")
                        self.assertAlmostEqual(block[0], round(block[0]), places=3)
                        self.assertAlmostEqual(block[0], block[1], places=3)
                        self.assertTrue(block[2], 'the canvas leaves a gap in the view')
                        lighting = 'unlit' if unlit else 'lit'
                        shading = 'flat' if flat else 'smooth'
                        self.shot(f'pixelated-{self.kind}-{lighting}-{shading}')
        self.assertFalse(self.editor_js('LiteViewer.hasUnsavedEdits()'))

    def test_edit_bar_waits_until_narrow_to_use_two_rows(self):
        self.goto_3d()
        pane = self.editor.locator('.viewport-pane')
        for width in (1026, 850, 724, 716, 724, 1026):
            pane.evaluate("(el, width) => { el.style.width = width + 'px'; el.style.flex = 'none'; }", width)
            self.editor_js("async () => { await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))); }")
            narrow = width < 720
            self.wait_editor(f"document.querySelector('.viewport-pane').classList.contains('is-narrow') === {str(narrow).lower()}", 5)
            state = self.editor_js("""() => {
                const bar = document.getElementById('edit-bar');
                const rect = el => { const r = el.getBoundingClientRect(); return { x:r.x, right:r.right, y:r.y, bottom:r.bottom }; };
                return { bar:rect(bar), history:rect(bar.querySelector('.edit-history')),
                    middle:rect(bar.querySelector('.toolbar-scroll-shell')), commit:rect(bar.querySelector('.edit-commit')) };
            }""")
            self.assertGreaterEqual(state['history']['x'], state['bar']['x'])
            self.assertLessEqual(state['commit']['right'], state['bar']['right'])
            self.assertLessEqual(state['history']['right'], state['commit']['x'])
            if narrow:
                self.assertLessEqual(state['middle']['bottom'], state['history']['y'])
            else:
                self.assertAlmostEqual(state['history']['y'], state['commit']['y'], delta=1)
                self.assertLessEqual(state['history']['right'], state['middle']['x'])
                self.assertLessEqual(state['middle']['right'], state['commit']['x'])
            self.shot(f'edit-bar-{self.kind}-{width}')
        self.assertFalse(self.editor_js('LiteViewer.hasUnsavedEdits()'))

    def test_lighting_precedes_conditional_shading(self):
        self.goto_3d()
        viewport = self.editor.locator('#viewport').bounding_box()
        self.editor.locator('#hud-preview-menu > summary').click()
        self.editor.click('[data-view-option="unlit"][data-value="true"]')
        self.assertEqual(*self.editor_js("(() => { const pop = document.querySelector('.view-preview'); return [pop.scrollWidth, pop.clientWidth]; })()"))
        shading = self.editor.locator('#hud-shading-options')
        self.assertFalse(shading.is_visible())
        labels = self.editor.locator('.view-preview > .view-choice:visible > span').all_text_contents()
        self.assertEqual([label.strip() for label in labels], ['Lighting', 'Texture filter'])
        self.shot(f'preview-{self.kind}-unlit')
        self.editor.click('[data-view-option="unlit"][data-value="false"]')
        self.assertTrue(shading.is_visible())
        labels = self.editor.locator('.view-preview > .view-choice:visible > span').all_text_contents()
        self.assertEqual([label.strip() for label in labels], ['Lighting', 'Shading', 'Texture filter'])
        self.editor.click('[data-view-option="flatShading"][data-value="false"]')
        self.shot(f'preview-{self.kind}-lit')
        self.editor.click('[data-view-option="unlit"][data-value="true"]')
        self.assertFalse(shading.is_visible())
        self.editor.click('[data-view-option="unlit"][data-value="false"]')
        self.assertTrue(shading.is_visible())
        self.assertEqual(self.editor.locator('[data-view-option="flatShading"][data-value="false"]').get_attribute('aria-pressed'), 'true')
        self.assertEqual(viewport, self.editor.locator('#viewport').bounding_box())
        self.assertTrue(self.editor_js("document.getElementById('hud-preview-menu').open"))
        self.assertFalse(self.editor_js('LiteViewer.hasUnsavedEdits()'))

    def test_menus_are_independent_and_backdrops_stay_open(self):
        # With the Outfits sidebar open by default, check wide centered bar controls at 1620x768
        # (compact 1366x768 bar scrolling is verified separately in test_responsive_bars.py).
        self.page.set_viewport_size({"width": 1620, "height": 768})
        self.goto_3d()
        self.shot("loaded")
        self.assertEqual(self.editor.locator('.view-menu > summary').all_text_contents()[0].strip(), 'Overlays ▾')
        self.assertEqual(self.editor.locator('.view-menu > summary').all_text_contents()[1].strip(), 'Preview ▾')
        def center():
            bar = self.editor.locator('#edit-bar').bounding_box()
            controls = self.editor.get_by_role('group', name='View controls').bounding_box()
            self.assertAlmostEqual(bar['x'] + bar['width'] / 2, controls['x'] + controls['width'] / 2, delta=1)
        center()
        mirror = self.editor.locator('#btn-mirror-x').bounding_box()
        controls = self.editor.get_by_role('group', name='View controls').bounding_box()
        self.assertGreaterEqual(mirror['x'], controls['x'])
        self.assertLessEqual(mirror['x'] + mirror['width'], controls['x'] + controls['width'])
        viewport = self.editor.locator('#viewport').bounding_box()
        self.editor.locator('#hud-preview-menu > summary').click()
        self.assertEqual(self.editor.locator('.preview-checks input').evaluate_all('es=>es.map(e=>e.id)'), ['hud-ps1', 'hud-texture', 'hud-wiggle'])
        self.editor.uncheck('#hud-wiggle')
        self.assertFalse(self.editor_js('LiteViewer.state.wiggle'))
        self.editor.check('#hud-wiggle')
        self.assertTrue(self.editor_js('LiteViewer.state.wiggle'))
        self.editor.uncheck('#hud-texture')
        self.assertTrue(self.editor_js('LiteViewer.state.noTexture'))
        self.editor.click('[data-view-option="unlit"][data-value="false"]')
        self.editor.click('[data-view-option="nearestFilter"][data-value="false"]')
        self.assertFalse(self.editor_js('LiteViewer.state.unlit'))
        self.assertFalse(self.editor_js('LiteViewer.state.nearestFilter'))
        self.shot("appearance")
        self.editor.locator('#hud-overlays-menu > summary').click()
        self.assertFalse(self.editor_js("document.getElementById('hud-preview-menu').open"))
        self.editor.check('#hud-wire')
        self.assertTrue(self.editor_js('LiteViewer.state.wireframe'))
        self.editor.uncheck('#hud-grid')
        self.assertFalse(self.editor_js('LiteViewer.state.showGrid'))
        self.shot("overlays")
        for name in ['night', 'studio', 'workshop']:
            self.editor.select_option('#hud-backdrop', name)
            self.assertEqual(self.editor_js('document.documentElement.dataset.backdrop'), name)
            self.assertTrue(self.editor_js("document.getElementById('hud-overlays-menu').open"))
        self.editor.select_option('#hud-backdrop', 'custom')
        self.editor.fill('#hud-backdrop-color', '#336699')
        self.wait_editor("document.documentElement.dataset.backdrop === '#336699'", 5)
        self.assertEqual(self.editor_js("getComputedStyle(document.getElementById('viewport')).backgroundColor"), 'rgb(51, 102, 153)')
        self.assertEqual(self.js("[localStorage.getItem('polysprite.backdrop'), document.getElementById('settings-backdrop-color').value]"), ['#336699'] * 2)
        self.shot("backdrop")
        self.page.keyboard.press('Escape')
        self.assertFalse(self.editor_js("document.getElementById('hud-overlays-menu').open"))
        self.editor.locator('#hud-overlays-menu > summary').click()
        self.assertTrue(self.editor.is_checked('#hud-wire'))
        self.editor.locator('#viewport').click(position={"x": 20, "y": 20})
        self.assertFalse(self.editor_js("document.getElementById('hud-overlays-menu').open"))
        self.assertEqual(viewport, self.editor.locator('#viewport').bounding_box())
        self.assertFalse(self.editor_js('LiteViewer.hasUnsavedEdits()'))
        self.focus_editor()
        self.page.keyboard.press('b')
        self.editor_js("() => LiteViewer.setBrushOptions({ color: '#ff00ff', size: 40, strength: 1 })")
        self.center_stroke(dx=25, oy=-20)
        self.wait_editor('LiteViewer.hasUnsavedEdits()', 5)
        center()
        self.shot('pending')

    def test_cube_tracks_orbit_snap_projection_hold_and_drag(self):
        self.goto_3d()
        self.editor_js('() => LiteViewer.setCameraView(15, 35)')
        self.wait_editor("document.getElementById('view-cube').style.transform.includes('rotateY(-35')", 5)
        stage = self.editor.locator('#view-cube-stage')
        face = self.editor.locator('.view-cube-front')
        before = face.evaluate('e=>getComputedStyle(e).transform')
        rect = face.bounding_box()
        self.page.mouse.move(rect['x'] + rect['width'] / 2, rect['y'] + rect['height'] / 2)
        self.page.mouse.down()
        self.assertEqual(before, face.evaluate('e=>getComputedStyle(e).transform'))
        self.shot('cube-held')
        self.page.mouse.up()
        self.wait_editor('Math.abs(LiteViewer.getViewAngles().azimuth)<.2', 5)
        rect = stage.bounding_box()
        x, y = rect['x'] + rect['width'] / 2, rect['y'] + rect['height'] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x + 30, y + 15, steps=6)
        self.page.mouse.up()
        self.wait_editor('LiteViewer.getViewAngles().azimuth>1', 5)
        angles = self.editor_js('LiteViewer.getViewAngles()')
        self.page.wait_for_timeout(150)
        self.assertAlmostEqual(angles['azimuth'], self.editor_js('LiteViewer.getViewAngles().azimuth'), delta=.2)
        stage.focus()
        self.page.keyboard.press('ArrowUp')
        self.wait_editor(f'LiteViewer.getViewAngles().elevation>{angles["elevation"] + 5}', 5)
        self.editor.click('#hud-ortho')
        self.assertTrue(self.editor_js('LiteViewer.state.ortho'))
        self.assertIn('Orthographic', self.editor.locator('#hud-ortho').get_attribute('aria-label'))
        self.assertEqual(self.editor.locator('#hud-ortho').inner_text(), '')
        self.shot('orthographic')
        self.focus_editor()
        self.page.keyboard.press('Numpad5')
        self.wait_editor('!LiteViewer.state.ortho', 5)
        self.assertIn('Perspective', self.editor.locator('#hud-ortho').get_attribute('aria-label'))
        self.editor.click('#hud-reset')
        self.assertFalse(self.editor_js('LiteViewer.hasUnsavedEdits()'))


class EmptyViewControls(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def test_empty_view_has_no_cube_and_disabled_menus(self):
        self.goto_3d(wait_mesh=False)
        self.assertFalse(self.editor.is_visible('#view-navigation'))
        for name in ['preview', 'overlays']:
            summary = self.editor.locator(f'#hud-{name}-menu > summary')
            self.assertEqual(summary.get_attribute('aria-disabled'), 'true')
            summary.focus()
            self.page.keyboard.press('Enter')
            self.assertFalse(self.editor_js(f"document.getElementById('hud-{name}-menu').open"))
        folder = Path(ARTIFACTS_DIR) / 'view-controls'
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / 'empty.png'))


class PropViewControls(E2ETest):
    kind = "prop"
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import("prop.glb")
        ws_save("prop_view_controls")

    def test_animation_availability_rebalances_without_window_resize(self):
        self.goto_3d()
        self.page.set_viewport_size({"width": 1260, "height": 768})
        self.wait_editor("!document.querySelector('.viewport-pane').classList.contains('is-compact')", 5)
        self.editor.locator('#anim-select').evaluate('el=>el.disabled=false')
        self.wait_editor("document.querySelector('.viewport-pane').classList.contains('is-compact')", 5)
        self.editor.locator('#anim-select').evaluate('el=>el.disabled=true')
        self.wait_editor("!document.querySelector('.viewport-pane').classList.contains('is-compact')", 5)
