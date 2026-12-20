"""Illustrated onboarding: usable examples, project-aware stages and visible actions."""
from pathlib import Path
from harness import ARTIFACTS_DIR, E2ETest, api, known_bug, ws_concept, ws_new


class IllustratedGuide(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def open_guide(self, name):
        self.page.click("#btn-open-guide")
        self.wait_overlay("#guide-overlay", True)
        self.assertEqual(self.page.locator("#guide-steps > li").count(), 3)
        self.page.wait_for_function("() => document.querySelectorAll('.guide-model[data-ready=true]').length === 2")
        bounds = self.page.locator(".guide-card").bounding_box()
        self.assertGreaterEqual(bounds["y"], 0)
        self.assertLessEqual(bounds["y"] + bounds["height"], 768)
        action = self.page.locator("#btn-guide-start").bounding_box()
        body = self.page.locator(".guide-body").bounding_box()
        self.assertLessEqual(action["y"] + action["height"], body["y"] + body["height"] + 1)
        folder = Path(ARTIFACTS_DIR) / "illustrated-guide"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / name))

    def test_character_example_starts_concept_with_identity(self):
        self.gallery_frame().click("#btn-gen-concept")
        self.assertTrue(self.gallery_frame().is_visible("#subject-nudge"))
        self.open_guide("character.png")
        self.assertIn("Rig & Export", self.page.locator("#guide-steps").inner_text())
        self.assertEqual(self.page.locator("#guide-steps > li:first-child img").get_attribute("src"), "/static/vendor/guide/warrior-cleaned-concept.png")
        knight = self.page.locator("#guide-steps > li:first-child img")
        knight_size = knight.evaluate("el => ({width: el.width, height: el.height, nativeWidth: el.naturalWidth, nativeHeight: el.naturalHeight})")
        self.assertEqual(knight_size, {"width": 128, "height": 128, "nativeWidth": 128, "nativeHeight": 128})
        frog = self.page.get_by_role("button", name="Frog wizard", exact=True)
        knight_choice = self.page.get_by_role("button", name="Knight, chunky armour", exact=True)
        frog.click()
        self.assertTrue(self.overlay_open("#guide-overlay"))
        self.assertEqual(frog.get_attribute("aria-pressed"), "true")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-name"), "")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-appearance"), "")
        self.assertEqual(self.project_requests("/character/meta", "POST"), [])
        self.assertEqual(self.project_requests("/projects/create", "POST"), [])
        knight_choice.click()
        self.assertEqual(frog.get_attribute("aria-pressed"), "false")
        self.assertEqual(knight_choice.get_attribute("aria-pressed"), "true")
        frog.click()
        self.assertEqual(knight_choice.get_attribute("aria-pressed"), "false")
        self.page.screenshot(path=str(Path(ARTIFACTS_DIR) / "illustrated-guide/selected.png"))
        held = []
        self.page.route("**/api/plugins/concept/character/meta", lambda route: held.append(route))
        self.page.click("#btn-guide-start")
        self.wait_until(lambda: held, what="the example being filled")
        self.assertTrue(self.gallery_frame().is_disabled("#btn-gen-concept"))
        held[0].continue_()
        self.wait_overlay("#guide-overlay", False)
        self.wait_gallery("(uiState.character?.appearance_tags || '').includes('frog wizard')")
        self.assertFalse(self.gallery_frame().is_visible("#subject-nudge"))
        self.assertEqual(self.gallery_frame().input_value("#char-name"), "Fennel")
        self.assertIn("frog wizard", self.gallery_frame().input_value("#char-appearance"))
        self.wait_gallery("(uiState.character?.appearance_tags || '').includes('frog wizard')")
        self.assertEqual(self.project_requests("/concept/generate", "POST"), [])

    def test_prop_guide_and_start_then_about(self):
        ws_new("prop")
        self.reload_app()
        self.open_guide("prop.png")
        self.assertIn("Parts & Export", self.page.locator("#guide-steps").inner_text())
        chest_img = self.page.locator("#guide-steps > li:first-child img")
        self.assertEqual(chest_img.get_attribute("src"), "/static/vendor/guide/chest-concept.png")
        chest_size = chest_img.evaluate("el => ({width: el.width, height: el.height, nativeWidth: el.naturalWidth, nativeHeight: el.naturalHeight})")
        self.assertEqual(chest_size, {"width": 128, "height": 128, "nativeWidth": 128, "nativeHeight": 128})
        info = self.js("""() => {
          const tank = document.querySelector('[data-guide-model=tank]')._psStage3d;
          const chest = document.querySelector('[data-guide-model=chest]')._psStage3d;
          return {tank: tank.getActor('model').tris, wire: !!tank.getActor('wire'),
            bones: chest.getActor('model').boneCount, clips: chest.listClips('model'),
            playing: chest.getClipState('model').playing,
            clip: chest.getClipState('model').clip};
        }""")
        self.assertLessEqual(info["tank"], 2400)
        self.assertTrue(info["wire"])
        self.assertEqual(info["bones"], 3)
        self.assertTrue(any("open" in name.lower() for name in info["clips"]))
        self.assertTrue(info["playing"])
        self.assertIn("open", info["clip"].lower())
        tank = self.page.get_by_role("button", name="Toon tank, chunky treads", exact=True)
        tank.click()
        self.assertTrue(self.overlay_open("#guide-overlay"))
        self.assertEqual(tank.get_attribute("aria-pressed"), "true")
        self.page.click("#btn-guide-start")
        self.wait_overlay("#guide-overlay", False)
        self.wait_gallery("uiState.character?.character_name === 'Toon Tank'")
        self.assertEqual(self.gallery_frame().input_value("#prop-category"), "vehicle")
        self.assertTrue(self.page.locator("#mode-tab-concept").evaluate("el => el.classList.contains('active')"))
        self.page.click("#btn-open-guide")
        self.page.click("#btn-guide-about")
        self.wait_overlay("#guide-overlay", False)
        self.wait_overlay("#models-modal-overlay", True)
        self.wait_js("!document.getElementById('settings-pane-about').hidden", 5, "Settings > About open")
        self.page.click("#btn-close-models")

    def test_prop_reduced_motion_keeps_open_chest_without_autoplay(self):
        ws_new("prop")
        self.reload_app()
        self.page.emulate_media(reduced_motion="reduce")
        self.open_guide("prop-reduced-motion.png")
        info = self.js("() => document.querySelector('[data-guide-model=chest]')._psStage3d.getClipState('model')")
        self.assertIn("open", info["clip"].lower())
        self.assertFalse(info["playing"])
        self.assertGreater(info["time"], 0)

    def test_real_models_animate_and_release_their_viewports_on_close(self):
        self.open_guide("real-models.png")
        info = self.js("""() => {
          const frog = document.querySelector('[data-guide-model=frog]')._psStage3d;
          const courier = document.querySelector('[data-guide-model=courier]')._psStage3d;
          return {frog: frog.getActor('model').tris, wire: !!frog.getActor('wire'),
            bones: courier.getActor('model').boneCount, clips: courier.listClips('model'),
            playing: courier.getClipState('model').playing,
            clip: courier.getClipState('model').clip,
            facesRight: new THREE.Vector3(0,1,1).project(courier.camera).x > new THREE.Vector3(0,1,0).project(courier.camera).x};
        }""")
        self.assertLessEqual(info["frog"], 800)
        self.assertTrue(info["wire"])
        self.assertEqual(info["bones"], 22)
        self.assertTrue(any("walk" in name.lower() for name in info["clips"]))
        self.assertTrue(info["playing"])
        self.assertIn("walk", info["clip"].lower())
        self.assertTrue(info["facesRight"])
        self.page.click("#btn-guide-close")
        self.assertEqual(self.page.locator(".guide-model canvas").count(), 0)
        self.open_guide("reopened-models.png")
        self.assertEqual(self.page.locator(".guide-model canvas").count(), 2)

    def test_reduced_motion_keeps_a_posed_rig_without_autoplay(self):
        self.page.emulate_media(reduced_motion="reduce")
        self.open_guide("reduced-motion.png")
        info = self.js("() => document.querySelector('[data-guide-model=courier]')._psStage3d.getClipState('model')")
        self.assertIn("walk", info["clip"].lower())
        self.assertFalse(info["playing"])
        self.assertGreater(info["time"], 0)

    def test_loading_frog_keeps_placeholder_until_both_models_are_fitted(self):
        pending = []
        calls = []
        def load_frog(route):
            calls.append(route.request.url)
            if len(calls) == 2:
                pending.append(route)
            else:
                route.continue_()
        self.page.route("**/static/vendor/guide/models/frog.glb", load_frog)
        self.page.click("#btn-open-guide")
        self.wait_until(lambda: len(pending) == 1, 15, "wireframe model loading")
        frog = self.page.locator("[data-guide-model=frog]")
        self.assertTrue(frog.locator("img").is_visible())
        self.assertFalse(frog.locator("canvas").is_visible())
        self.assertTrue(frog.evaluate("el => !!el._psStage3d.getActor('model')"))
        self.assertFalse(frog.evaluate("el => !!el._psStage3d.getActor('wire')"))
        folder = Path(ARTIFACTS_DIR) / "illustrated-guide"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / "loading.png"))
        pending[0].continue_()
        self.page.wait_for_function("() => document.querySelector('[data-guide-model=frog]').dataset.ready === 'true'")
        self.assertTrue(frog.locator("canvas").is_visible())
        self.assertFalse(frog.locator("img").is_visible())
        self.page.screenshot(path=str(folder / "loaded.png"))

    def test_drag_rotates_both_previews_then_restores_original_framing(self):
        self.open_guide("orbit-home.png")
        homes = self.js("""() => Object.fromEntries(Array.from(document.querySelectorAll('.guide-model')).map(el =>
          [el.dataset.guideModel, {camera: el._psStage3d.camera.position.toArray(), angle: el._psStage3d.getActor('model').group.rotation.y}]))""")
        for kind in ("frog", "courier"):
            box = self.page.locator(f"[data-guide-model={kind}] canvas").bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            self.page.mouse.move(x, y)
            self.page.mouse.down()
            self.page.mouse.move(x + 48, y - 12, steps=8)
            moved = self.js(f"document.querySelector('[data-guide-model={kind}]')._psStage3d.camera.position.toArray()")
            if kind == "frog":
                self.assertEqual(moved, homes[kind]["camera"])
                turns = self.js("""() => {
                  const stage = document.querySelector('[data-guide-model=frog]')._psStage3d;
                  return ['model','wire'].map(id => stage.getActor(id).group.rotation.toArray().slice(0,3));
                }""")
                self.assertGreater(abs(turns[0][1]), 0.1)
                self.assertEqual(turns[0], turns[1])
                self.assertEqual(turns[0][0], 0)
                self.assertEqual(turns[0][2], 0)
            else:
                self.assertGreater(sum((a-b)**2 for a, b in zip(moved, homes[kind]["camera"])), 0.1)
            self.page.mouse.up()
        folder = Path(ARTIFACTS_DIR) / "illustrated-guide"
        self.page.screenshot(path=str(folder / "orbit-dragged.png"))
        self.page.wait_for_function("""homes => Object.entries(homes).every(([kind, home]) => {
          const stage = document.querySelector(`[data-guide-model=${kind}]`)._psStage3d;
          return stage.camera.position.distanceTo(new THREE.Vector3(...home.camera)) < 0.001 &&
            Math.abs(stage.getActor('model').group.rotation.y - home.angle) < 0.001;
        })""", arg=homes, timeout=8000)
        self.page.screenshot(path=str(folder / "orbit-restored.png"))
        self.assertTrue(self.js("document.querySelector('[data-guide-model=courier]')._psStage3d.getClipState('model').playing"))

    def test_closing_guide_cancels_pending_camera_return(self):
        self.open_guide("orbit-before-close.png")
        box = self.page.locator("[data-guide-model=frog] canvas").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x + 40, y, steps=6)
        self.page.mouse.up()
        self.page.click("#btn-guide-close")
        self.assertEqual(self.page.locator(".guide-model canvas").count(), 0)
        self.open_guide("orbit-reopened.png")
        self.page.wait_for_timeout(3800)
        self.assertEqual(self.page.locator(".guide-model canvas").count(), 2)
        self.assertTrue(self.js("document.querySelector('[data-guide-model=courier]')._psStage3d.getClipState('model').playing"))


class IllustratedGuideExisting(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()
        api("/api/plugins/concept/character/meta", {"character_name": "Keep Me", "appearance_tags": "red robot"})

    def test_unpick_starts_blank_and_cancel_protects_existing_work(self):
        concept = self.gallery_frame("concept")
        self.wait_until(lambda: concept.evaluate("Array.from(document.images).every(i => !i.getAttribute('src') || i.complete)"), 10, "concept images loaded")
        IllustratedGuide.open_guide(self, "existing.png")
        frog = self.page.get_by_role("button", name="Frog wizard", exact=True)
        frog.click()
        frog.click()
        self.assertEqual(frog.get_attribute("aria-pressed"), "false")
        self.assertEqual(concept.input_value("#char-name"), "Keep Me")
        self.assertEqual(concept.input_value("#char-appearance"), "red robot")
        self.page.screenshot(path=str(Path(ARTIFACTS_DIR) / "illustrated-guide/unpicked.png"))
        # the open project is already saved: starting asks nothing and leaves it in Projects
        kept = api("/api/plugins/concept/state")["project"]["path"]
        self.page.click("#btn-guide-start")
        self.wait_gallery("uiState.character.character_name === '' && !uiState.busy && !uiState.conceptUrl")
        self.assertFalse(self.choice_open())
        self.assertIn(kept, [p["path"] for p in api("/projects")["entries"]])
        self.assertEqual(self.gallery_frame().input_value("#char-name"), "")
        self.assertEqual(self.gallery_frame().input_value("#char-appearance"), "")
        self.assertEqual(self.project_requests("/concept/generate", "POST"), [])
