"""Concept card actions, crisp image switching, and Reuse Its Seed."""
import base64
import io
from pathlib import Path
from PIL import Image
from harness import ARTIFACTS_DIR, E2ETest, api, stand_in_engine, ws_concept, ws_new, ws_open, ws_plugin_action


class ConceptControls(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()

    @property
    def concept(self):
        return self.screen_frame("concept")

    def wait_concept(self, expression, timeout=20, what=None):
        return self.wait_until(lambda: self.concept.evaluate(expression), timeout, what or expression)

    def wait_ready(self, timeout=60.0, close_models=True):
        super().wait_ready(timeout, close_models)
        self.wait_concept("typeof uiState !== 'undefined' && !!uiState.concepts?.length && !!document.querySelector('#concept-grid .xs-tile')", timeout)

    def screenshot(self, name):
        folder = Path(ARTIFACTS_DIR) / "concept-controls"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / name))

    def test_automatic_avoid_tags_follow_the_settings_until_changed(self):
        self.concept.evaluate("document.getElementById('concept-advanced').open = true")
        field, reset = self.concept.locator("#concept-auto-avoid"), self.concept.locator("#btn-reset-concept-auto-avoid")
        value = "document.getElementById('concept-auto-avoid').value"
        self.assertEqual(self.concept.locator("#negative").input_value(), "", "Avoid starts empty")
        self.wait_concept(f"{value}.includes('sticker border')", what="the cutout tags show")
        self.concept.uncheck("#post-rembg")
        self.wait_concept(f"{value} === ''", what="no cutout, no tags")
        self.concept.check("#post-rembg")
        self.wait_concept(f"{value}.includes('sticker border')")
        field.fill("gradient")
        self.assertTrue(reset.is_visible())
        self.concept.uncheck("#post-rembg")
        self.page.wait_for_timeout(600)
        self.assertEqual(field.input_value(), "gradient", "what was typed stays")
        self.screenshot("auto-avoid.png")
        self.concept.check("#post-rembg")
        reset.click()
        self.wait_concept(f"{value}.includes('sticker border')", what="reset follows the settings again")

    def test_stopping_upload_keeps_saved_concepts(self):
        before = self.concept.evaluate("uiState.concepts.map(c => c.id)")
        image = io.BytesIO()
        Image.new("RGB", (4608, 4608), "blue").save(image, "PNG")
        self.concept.set_input_files("#file-concept", {
            "name": "big.png", "mimeType": "image/png", "buffer": image.getvalue()})
        self.wait_until(lambda: api("/jobs?action=concept.upload&status=active")["jobs"], 10, "upload job")
        self.page.click("#btn-stop")
        self.wait_toast(r"^Stopped")
        self.wait_idle()
        self.page.reload()
        self.wait_ready()
        self.assertEqual(self.concept.evaluate("uiState.concepts.map(c => c.id)"), before)

    def test_stopping_generate_keeps_the_concept_draft(self):
        hold = []
        self.page.route("**/api/plugins/concept/concept/generate", lambda route: hold.append(route))
        self.concept.fill("#char-appearance", "blue metal, square head")
        self.concept.select_option("#char-gender", "none")
        self.concept.click("#concept-use-pixel-lora")
        self.concept.locator("#concept-gen-sliders input[type=range]").first.press("ArrowRight")
        self.concept.click('[data-xs-seg="concept-aspect"] button[data-v="3:4"]')
        self.concept.uncheck("#post-rembg")
        self.concept.fill("#seed", "42")
        self.concept.fill("#negative", "glare")
        draft = """[identityFormValues(), conceptStyleArgs(), conceptImageSize(),
                    $('post-rembg').checked, $('seed').value, $('negative').value]"""
        expected = self.concept.evaluate(draft)
        self.concept.click("#btn-gen-concept")
        self.wait_until(lambda: hold, 10, "Generate to start")
        self.page.click("#btn-stop")
        self.concept.evaluate("window.beforeStop = uiState.lastSnapshot")
        hold[0].fulfill(json={"interrupted": True})
        self.wait_concept("!uiState.busy && uiState.lastSnapshot !== window.beforeStop")
        self.assertEqual(self.concept.evaluate(draft), expected)

    def test_reroll_replaces_one_run_and_keeps_the_seed_lock(self):
        runs, stops = [], []
        self.page.route("**/api/plugins/concept/concept/generate", lambda route: runs.append(route))
        self.page.route("**/api/lite/jobs/stop", lambda route: stops.append(route))
        self.concept.fill("#char-appearance", "blue robot")
        self.concept.fill("#seed", "42")
        button = self.concept.locator("#btn-gen-concept")
        button.click()
        self.wait_until(lambda: runs, 10, "Generate")
        self.assertEqual(runs[0].request.post_data_json["seed"], 42)
        self.assertEqual(button.inner_text(), "Reroll")
        self.js("""window.busyChanges = [];
                   document.addEventListener('ps:busy', e => window.busyChanges.push(e.detail.on))""")
        self.concept.fill("#negative", "glare")
        self.screenshot("reroll.png")
        button.dblclick()
        self.wait_until(lambda: stops, 10, "one cancellation")
        stops[0].fulfill(json={"stopping": True})
        self.allow_console("status of 409")
        runs[0].fulfill(status=409, json={"code": "cancelled", "detail": "Stopped."})
        self.wait_until(lambda: len(runs) == 2, 10, "replacement")
        self.assertEqual(len(stops), 1)
        self.assertEqual(self.js("window.busyChanges"), [])
        self.assertNotIn("stopped", self.page.inner_text("#toast-stack").lower())
        self.assertEqual(runs[1].request.post_data_json["negative"], "glare")
        self.assertEqual(runs[1].request.post_data_json["seed"], -1)
        self.assertEqual(self.concept.input_value("#seed"), "42")
        self.assertEqual(self.concept.get_attribute(".xs-seed-lock", "aria-pressed"), "true")
        self.page.click("#btn-stop")
        self.wait_until(lambda: len(stops) == 2, 10, "Stop")
        stops[1].fulfill(json={"stopping": True})
        runs[1].fulfill(json={"interrupted": True})
        self.wait_concept("!uiState.busy")
        self.assertEqual(button.inner_text(), "New")
        self.assertEqual(len(runs), 2)

    def test_generate_in_header_and_reuse_its_seed(self):
        requests = []
        state = api("/api/plugins/concept/state")
        self.page.route("**/api/plugins/concept/state", lambda route: route.fulfill(json=state))

        def generate(route):
            body = route.request.post_data_json
            requests.append(body)
            seed = body["seed"] if body["seed"] >= 0 else 1729
            state["seed"] = state["concepts"][-1]["seed"] = seed
            state["concepts"][-1]["meta"] = {**state["meta"], **body}
            state["concepts"][-1]["post_cfg"] = body["post_cfg"]
            route.fulfill(json={**state, "concept_result_id": state["concepts"][-1]["id"]})
        self.page.route("**/api/plugins/concept/concept/generate", generate)
        self.concept.evaluate("""() => {
            const style = $('anima-lora');
            for (const [file, value] of [['gamecg', 0.45], ['3d Anima', 1.35]]) {
                style.add(new Option(file, 'loras/' + file + '.safetensors'));
                style.value = style.lastChild.value;
                style.dispatchEvent(new Event('change'));
                $('lora-strength').value = value;
                $('lora-strength').dispatchEvent(new Event('input'));
            }
        }""")
        self.concept.fill("#char-appearance", "a blue robot")
        self.assertEqual(self.concept.locator("#card-concept-gen > .stage-head #btn-gen-concept").inner_text(), "New")
        self.concept.click("#card-concept-gen > .stage-head")
        self.assertTrue(self.concept.locator("#card-concept-gen").evaluate("el => el.classList.contains('is-collapsed')"))
        self.assertTrue(self.concept.locator("#btn-gen-concept").is_visible())
        self.concept.click("#btn-gen-concept")
        self.wait_concept("uiState.lastSeed === 1729 && !uiState.busy")
        self.assertEqual(requests[-1]["seed"], -1)
        self.assertEqual(self.concept.locator("#seed-readout, #concept-dims").count(), 0, "no seed chip over the view")
        self.assertNotIn("seed 1729", self.concept.locator("#panel-concept .xs-opts").text_content(),
                         "no developer seed caption in the options row")
        lock = self.concept.locator("[data-xs-seed='concept'] .xs-seed-lock")
        self.assertEqual(self.concept.locator("#seed").input_value(), "", "Random")
        self.assertEqual(lock.get_attribute("aria-pressed"), "false")
        self.concept.click("#concept-grid .xs-tile.sel .xs-tb-menu")
        self.concept.click(".xs-tmenu .xs-tmenu-item:has-text('Reuse Its Seed')")
        self.assertEqual(self.concept.locator("#seed").input_value(), "1729")
        label = self.concept.evaluate("() => xsDefs.get('concept').items().find(x => x.id === xsSelected('concept')).label")
        self.assertEqual(self.concept.locator("[data-xs-seed='concept'] .xs-seed-from").inner_text(), label, "where it came from")
        self.assertEqual(lock.get_attribute("aria-pressed"), "true")
        self.screenshot("reused-seed.png")
        self.concept.click("#btn-gen-concept")
        self.wait_concept("!uiState.busy")
        self.assertEqual([r["seed"] for r in requests], [-1, 1729])
        self.concept.click("#card-concept-gen > .stage-head")  # open the card again
        lock.click()  # back to Random
        self.assertEqual(self.concept.locator("#seed").input_value(), "")
        lock.click()  # keeps the picked result's seed
        self.assertEqual(self.concept.locator("#seed").input_value(), "1729")
        self.concept.fill("#seed", "42")  # typed: kept, from nothing
        self.assertEqual(self.concept.locator("[data-xs-seed='concept'] .xs-seed-from").inner_text(), "")
        self.concept.click("#btn-gen-concept")
        self.wait_concept("!uiState.busy")
        self.assertEqual(requests[-1]["seed"], 42)
        self.page.reload()
        self.wait_ready()
        self.assertEqual(self.concept.input_value("#lora-strength"), "1.35")
        style = self.concept.locator("#anima-lora")
        style.evaluate("s => s.add(new Option('Game CG', 'loras/gamecg.safetensors'))")
        style.select_option("loras/gamecg.safetensors")
        self.assertEqual(self.concept.input_value("#lora-strength"), "0.45")

    def test_palette_fit_survives_generation_and_reopening(self):
        worker = stand_in_engine(self, "anima", "anima_adapters")
        ws_new()
        ws_concept()
        self.reload_app()
        self.concept.fill("#char-appearance", "blue robot")
        self.concept.click("#concept-gen-palette-btn")
        self.concept.locator('.ppal-li[data-key="classic:sweetie-16-1x"]').click()
        self.page.keyboard.press("Escape")
        row = self.concept.locator("#concept-gen-palette-fit")
        self.assertEqual(row.locator(".active").inner_text(), "Bold")
        for fit, shift in (("subtle", None), ("balanced", 5.5), ("bold", 8)):
            row.locator(f'[data-fit="{fit}"]').click()
            count = self.concept.evaluate("uiState.concepts.length")
            self.concept.click("#btn-gen-concept")
            self.wait_concept(f"!uiState.busy && uiState.concepts.length > {count}")
            request = worker.requests("/anima/generate")[-1]
            self.assertIn("papify", request)
            if shift is None:
                self.assertNotIn("flow_shift", request)
            else:
                self.assertEqual(request["flow_shift"], shift)
            path = api("/state")["project"]["path"]
            ws_new()
            ws_open(path)
            self.reload_app()
            self.assertEqual(self.concept.evaluate("selectedConceptRow().meta.gen_palette.fit"), fit)
            row = self.concept.locator("#concept-gen-palette-fit")
            self.assertEqual(row.locator(".active").get_attribute("data-fit"), fit)

    def test_keep_seed_after_reopening_project(self):
        stand_in_engine(self, "anima", "anima_adapters")
        ws_new()
        ws_concept()
        self.reload_app()
        self.assertTrue(self.concept.locator(".xs-seed-lock").is_disabled())
        self.concept.fill("#char-appearance", "blue robot")
        self.concept.click("#btn-gen-concept")
        self.wait_concept("uiState.lastSeed != null && !uiState.busy")
        seed = str(self.concept.evaluate("uiState.lastSeed"))

        self.reload_app()
        lock = self.concept.locator(".xs-seed-lock")
        self.assertTrue(lock.is_enabled())
        self.assertEqual(self.concept.input_value("#seed"), "")
        self.assertEqual(self.concept.get_attribute("#seed", "placeholder"), seed)
        lock.scroll_into_view_if_needed()
        self.screenshot("reopened-seed.png")
        lock.click()
        self.assertEqual(self.concept.input_value("#seed"), seed)

        ws_new()
        self.wait_concept("!uiState.concepts.length")
        self.assertTrue(self.concept.locator(".xs-seed-lock").is_disabled())
        self.assertEqual(self.concept.get_attribute("#seed", "placeholder"), "Random")
        self.screenshot("empty-seed.png")

    def test_concept_stays_crisp_without_raw_toggle(self):
        self.assertEqual(self.concept.locator("#panel-concept .xs-toggles button:has-text('Raw')").count(), 0)
        self.assertEqual(self.concept.locator("#panel-concept .xs-toggles button:has-text('Processed')").count(), 0)
        self.assertEqual(self.concept.locator("#concept-img").evaluate("el => getComputedStyle(el).imageRendering"), "pixelated")
        self.screenshot("concept-crisp.png")

    def test_identity_saves_automatically_and_save_bio_is_removed(self):
        self.assertEqual(self.concept.locator("#btn-save-bio").count(), 0)
        self.concept.fill("#char-name", "Robot")
        self.concept.fill("#char-notes", "An old clockwork courier")
        with self.page.expect_response(lambda r: r.url.endswith("/character/meta") and r.request.method == "POST"):
            self.concept.evaluate("document.activeElement?.blur()")
        # Project-level Name & Notes auto-save immediately; Appearance stays draft for Generate New
        # once concepts exist so browsing or drafting doesn't mutate the Main Concept's identity.
        self.wait_concept("uiState.character.character_name === 'Robot' && uiState.character.notes === 'An old clockwork courier'")
        self.concept.fill("#char-appearance", "blue metal, square head")
        self.concept.evaluate("refreshImageState()")
        character = api("/api/plugins/concept/state")["character"]
        self.assertEqual(character["character_name"], "Robot")
        self.assertEqual(character["notes"], "An old clockwork courier")
        self.assertEqual(self.concept.locator("#char-appearance").input_value(), "blue metal, square head")
        self.assertEqual(self.project_requests("/concept/generate", "POST"), [])

    def test_megapixels_and_shape_compute_size(self):
        self.assertEqual(self.concept.locator("#img-w, #img-h, #cfg, #anima-model").count(), 0)
        self.concept.click('[data-xs-seg="concept-aspect"] button[data-v="3:4"]')
        self.assertEqual(self.concept.evaluate("conceptImageSize()"), {"width": 640, "height": 832})
        self.assertIsNone(self.concept.locator("#concept-megapixels").evaluate("el => el.closest('details')"),
                          "Megapixels sits directly outside More")
        plus = self.concept.locator("#card-concept-gen [data-mp='0.25']")
        plus.click()
        self.assertEqual(self.concept.locator("#concept-megapixels").input_value(), "0.75")
        self.concept.fill("#concept-megapixels", "1,5")  # a comma reads as the point, and it shows with a dot
        self.concept.evaluate("document.activeElement?.blur()")
        self.assertEqual(self.concept.locator("#concept-megapixels").input_value(), "1.5")
        self.concept.fill("#concept-megapixels", "2.6")
        self.concept.evaluate("document.activeElement?.blur()")
        self.assertEqual(self.concept.locator("#concept-megapixels").input_value(), "2", "at most 2")
        self.assertTrue(plus.is_disabled())
        size = self.concept.evaluate("conceptImageSize()")
        self.assertGreater(size["width"], 896)
        self.assertGreater(size["height"], 1152)
        self.assertEqual(self.concept.locator("#concept-size").inner_text(), f"{size['width']} × {size['height']} px")
        self.screenshot("megapixels.png")

    def test_concept_size_and_tpose_aspect_are_independent(self):
        self.page.locator("#mode-tab-3d").click()
        tpose_aspect = self.editor.locator("#ref-aspect")
        self.assertEqual(tpose_aspect.count(), 1)
        self.page.locator("#mode-tab-concept").click()
        self.concept.click('[data-xs-seg="concept-aspect"] button[data-v="3:4"]')
        self.assertEqual(self.concept.evaluate("conceptImageSize()"), {"width": 640, "height": 832})
        self.assertEqual(tpose_aspect.input_value(), "4:3")
        size = self.concept.evaluate("conceptImageSize()")
        tpose_aspect.evaluate("el => { el.value = '2:3'; el.dispatchEvent(new Event('change')); }")
        self.assertEqual(self.concept.evaluate("conceptImageSize()"), size)

    def test_pixel_art_toggle_stacks_with_nonpixel_style(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        self.concept.check("#concept-use-pixel-lora")
        self.assertTrue(self.concept.locator("#concept-gen-pixel-controls").is_visible())
        self.concept.evaluate("() => { const s = document.getElementById('anima-lora'); s.add(new Option('Soft Anime', 'loras/soft_anime.safetensors')); }")
        self.concept.select_option("#anima-lora", "loras/soft_anime.safetensors")
        strength = self.concept.locator("#lora-strength")
        default = strength.input_value()
        strength.press("ArrowLeft")
        soft = strength.input_value()
        style = self.concept.locator("#anima-lora")
        style.evaluate("s => s.add(new Option('Game CG', 'loras/gamecg.safetensors'))")
        style.select_option("loras/gamecg.safetensors")
        self.assertEqual(strength.input_value(), default)
        strength.press("ArrowRight")
        style.select_option("loras/soft_anime.safetensors")
        self.assertEqual(strength.input_value(), soft)
        for sx, sy in ((0, 0), (3, -3), (-3, 3)):
            self.concept.evaluate(f"() => {{ conceptGen.values = {{ ...conceptGen.values, look: {sx}, render: {sy} }}; renderConceptGenControls(); }}")
            self.assertEqual(self.concept.locator("#concept-gen-sliders .ssl-range").evaluate_all(
                "els => els.slice(0, 2).map(el => el.valueAsNumber)"), [sx, sy])
            args = self.concept.evaluate("conceptStyleArgs()")
            self.assertIn("pixel_art", args["lora_file"])
            self.assertAlmostEqual(args["style_x"], sx, places=6)
            self.assertAlmostEqual(args["style_y"], sy, places=6)
            self.assertEqual(args["extra_lora_file"], "loras/soft_anime.safetensors")
        self.screenshot("pixel-art-style.png")
        self.concept.uncheck("#concept-use-pixel-lora")
        self.assertFalse(self.concept.locator("#concept-gen-pixel-controls").is_visible())
        args = self.concept.evaluate("conceptStyleArgs()")
        self.assertEqual(args["lora_file"], "")
        self.assertNotIn("style_x", args)
        self.assertNotIn("style_y", args)
        self.assertEqual(args["extra_lora_file"], "loras/soft_anime.safetensors")
        self.screenshot("pixel-art-style-off.png")
        self.concept.check("#concept-use-pixel-lora")
        self.assertTrue(self.concept.locator("#concept-gen-pixel-controls").is_visible())

    def test_edit_style_slider_keeps_value_and_saves_its_ends(self):
        panel = self.concept.locator(".style-panel")
        style = self.concept.locator('#panel-concept .xs-rail button[data-tool="style"]')
        style.click()
        row = panel.locator('[data-slider="realistic|toy"]')
        row.locator(".ssl-right").click()
        row.locator(".ssl-pencil").click()
        right = panel.get_by_label("Right end")
        right.fill("Miniature")
        with self.page.expect_response("**/concept/style-sliders"):
            right.press("Enter")
        slider = panel.get_by_label("Realistic to Miniature", exact=True)
        self.assertEqual(slider.input_value(), "0.5")
        self.reload_app()
        self.concept.click('#panel-concept .xs-rail button[data-tool="style"]')
        self.concept.locator(".style-panel").get_by_label("Realistic to Miniature", exact=True).wait_for()

    def test_style_sliders_preview_auto_toggle_and_restyle_field(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        preview_calls = []
        tiny_png = ("iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAADklEQVR4nGP4z8DAwMDAwAABAwMB"
                    "t7N1twAAAABJRU5ErkJggg==")
        def on_preview(route):
            body = route.request.post_data_json
            preview_calls.append(body)
            route.fulfill(json={"ok": True, "interrupted": False, "preview_b64": tiny_png,
                                "width": 4, "height": 4, "style_x": body["style_x"], "style_y": body["style_y"]})
        self.page.route("**/api/plugins/concept/concept/style-preview", on_preview)
        # Card 2 never reflects selected concept; Card 3 (Tune) is replaced by right-rail Style & Outline tools.
        self.assertFalse(self.concept.evaluate("document.getElementById('card-concept-gen').classList.contains('is-reflecting')"))
        self.assertIsNone(self.concept.evaluate("document.getElementById('card-concept-pixel-look')"))
        sliders = "[...document.querySelectorAll('.style-panel .ssl-list .ssl-row')].map(r => r.dataset.slider)"

        # Uploaded concept -> Style tool (S): the pixel axes and the project's word sliders, plus Restyle
        self.concept.locator('#panel-concept .xs-rail button[data-tool="style"]').click()
        self.wait_concept("!!document.querySelector('#panel-concept .ppal.style-panel')", 5, "style panel opened")
        self.assertEqual(self.concept.evaluate(sliders)[:2], ["look", "render"])
        self.assertIn("realistic|toy", self.concept.evaluate(sliders))
        self.assertTrue(self.concept.locator(".style-panel .ssl-single").is_visible())

        # Edited generated concept -> restyles the picture as it is: Restyle stays
        self.concept.evaluate("""() => {
            const c = uiState.concepts[0];
            c.seed = 41754;
            c.edited_pixels = true;
            c.meta = { ...(c.meta || {}), lora_file: 'loras/pixel_art.safetensors', lora_strength: 1.0,
                       style_x: 0, style_y: 0, gen_style_x: 0, gen_style_y: 0 };
            syncPadFromRow(c);
            xsRender('concept');
        }""")
        self.assertEqual(self.concept.evaluate(sliders)[:2], ["look", "render"])
        self.assertTrue(self.concept.locator(".style-panel .ssl-single").is_visible())
        self.screenshot("style-panel-edited.png")

        # A painted area is restyled by itself, with the brush bar Inpaint has
        self.concept.click(".style-panel .ssl-single button:has-text('Painted')")
        box = self.concept.locator("#concept-frame .picture-mask").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.stroke(x - 20, y, x + 20, y)
        clear = self.concept.locator("#concept-style-host button:has-text('Clear')")
        self.assertFalse(clear.is_disabled())
        self.screenshot("style-painted-area-1366x768.png")
        clear.click()
        self.assertTrue(clear.is_disabled())
        self.concept.click(".style-panel .ssl-single button:has-text('Whole')")
        self.assertEqual(self.concept.locator("#concept-frame .picture-mask").count(), 0)

        # Separate Palette tool (A) opens docked palette picker + its restyle controls
        self.concept.locator('#panel-concept .xs-rail button[data-tool="palette"]').click()
        self.wait_concept("!!document.querySelector('#panel-concept .ppal:not(.style-panel)') && !!document.querySelector('#concept-palette-host .palette-bar')", 5, "palette tool opened")
        self.assertIsNone(self.concept.evaluate("document.querySelector('#panel-concept .ppal.style-panel')"))
        self.assertTrue(self.concept.locator(".ppal label:has-text('Keep edits') input").is_visible())
        self.assertTrue(self.concept.locator(".ppal [data-style='strength']").is_visible())
        self.concept.locator(".ppal-li[data-key^='classic:']").first.wait_for()
        self.screenshot("palette-tool-edited-1366x768.png")
        self.concept.click(".ppal [data-style='auto']")
        self.concept.locator(".ppal-li[data-key^='classic:']").first.click()
        self.wait_concept("conceptPreviewMatchesPad() && !uiState.busy", 5, "palette preview")
        self.concept.locator(".ppal [data-style='strength']").press("ArrowRight")
        self.wait_concept("conceptPreviewMatchesPad() && !uiState.busy", 5, "strength preview")
        self.assertGreater(preview_calls[-1]["denoise"], preview_calls[-2]["denoise"])
        self.concept.click(".ppal label:has-text('Keep edits') input")
        self.wait_concept("conceptPreviewMatchesPad() && !uiState.busy", 5, "seed preview")
        self.assertFalse(preview_calls[-1]["use_img2img"])
        self.concept.click(".ppal [data-style='auto']")
        self.concept.click(".ppal button:has-text('Reset')")
        preview_calls.clear()
        # My palettes edits go through Concept's own actions: a page can't call the palette plugin's.
        mine = self.concept.evaluate("""async () => {
            const saved = await ps.call(PALETTE_ACTIONS.mine + "save", { name: "E2E Cloth", ramps: [{ name: "A", colors: ["#112233", "#445566"] }] });
            await ps.call(PALETTE_ACTIONS.mine + "rename", { id: saved.id, name: "E2E Cloak" });
            const hex = new TextEncoder().encode("aabbcc\\nddeeff\\n");
            await ps.call(PALETTE_ACTIONS.mine + "import", { filename: "e2e.hex", file: hex.buffer });
            const file = new TextEncoder().encode("JASC-PAL\\n0100\\n2\\n170 187 204\\n221 238 255\\n");
            const imported = await ppalMine("import", { filename: "cloth.pal", file: file.buffer });
            return imported.mine.map((m) => m.name);
        }""")
        self.assertIn("E2E Cloak", mine)
        self.assertIn("e2e", mine)
        self.assertIn("cloth", mine)
        cloak = self.concept.locator(".ppal-li", has_text="E2E Cloak")
        cloak.hover()
        cloak.locator("[title='Delete']").click()
        cloak.wait_for(state="detached")
        self.screenshot("palette-deleted.png")
        self.page.locator(".toast-action", has_text="Undo").click()
        cloak.wait_for()
        self.assertEqual(self.concept.evaluate("ppalRows().mine.find(r => r.name === 'E2E Cloak').colors"),
                         ["#112233", "#445566"])
        # Return to Style tool (S) for unedited generated concept checks
        self.concept.locator('#panel-concept .xs-rail button[data-tool="style"]').click()
        self.wait_concept("!!document.querySelector('#panel-concept .ppal.style-panel')", 5, "style panel reopened")

        # Unedited generated concept -> restyled from its seed: no Restyle field
        self.concept.evaluate("""() => {
            const c = uiState.concepts[0];
            c.seed = 41754;
            c.edited_pixels = false;
            c.meta = { ...(c.meta || {}), lora_file: 'loras/pixel_art.safetensors', lora_strength: 1.0,
                       style_x: 0, style_y: 0, gen_style_x: 0, gen_style_y: 0 };
            syncPadFromRow(c);
            xsRender('concept');
        }""")
        self.assertTrue(self.concept.evaluate("document.querySelector('.style-panel .ssl-single').hidden"))
        self.assertTrue(self.concept.locator(".style-panel [data-style='preview']").is_disabled())
        self.assertEqual(self.concept.locator(".style-panel [data-style='preview']").inner_text(), "Preview")

        self.assertTrue(self.concept.locator("#panel-concept .xs-toggles .xs-cmp-btn").is_hidden(),
                        "Compare button stays hidden until a before/after comparison exists")
        # Move sliders -> Preview button activates orange
        for sid, v in (("look", -2), ("realistic|toy", 1.5)):
            self.concept.locator(f'.style-panel .ssl-list .ssl-row[data-slider="{sid}"] input').evaluate(
                f"el => {{ el.value = '{v}'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }}")
        self.assertEqual(self.concept.locator(".style-panel .ppal-nm").inner_text(), "very game asset, toy")
        self.assertFalse(self.concept.locator(".style-panel [data-style='preview']").is_disabled())
        self.assertTrue(self.concept.locator(".style-panel [data-style='preview']").evaluate("b => b.classList.contains('primary')"))
        self.screenshot("style-sliders-manual.png")

        # Toggle Auto ON -> Preview grays out with "Auto-preview" and automatically triggers preview
        self.concept.click(".style-panel [data-style='auto']")
        self.wait_concept("conceptHasPendingStyle() && !uiState.busy", 5, "auto-preview completed")
        self.assertEqual(len(preview_calls), 1)
        self.assertAlmostEqual(preview_calls[0]["style_x"], -2.0, places=6)
        self.assertAlmostEqual(preview_calls[0]["style_y"], 0, places=6)
        moved = [(e["left"], e["right"], e["value"]) for e in preview_calls[0]["style_sliders"]]
        self.assertEqual(moved, [("Realistic", "Toy", 1.5)])
        self.assertTrue(self.concept.locator(".style-panel [data-style='preview']").is_disabled())
        self.assertEqual(self.concept.locator(".style-panel [data-style='preview']").inner_text(), "Auto-preview")
        self.assertEqual(self.concept.locator(".style-panel [data-style='auto']").get_attribute("aria-pressed"), "true")
        self.assertTrue(self.concept.locator("#panel-concept .xs-toggles .xs-cmp-btn").is_visible(),
                        "Compare button appears next to Checker once preview exists")
        self.assertTrue(self.concept.locator("#btn-concept-save-copy").is_visible())
        # Toggle Compare ON to test Before / After chips
        self.concept.click("#panel-concept .xs-toggles .xs-cmp-btn")
        self.concept.click("#panel-concept .xs-cmp-tag:has-text('Before')")
        self.assertAlmostEqual(self.concept.evaluate("xsCompare.split"), 1.0, places=2)
        self.assertTrue(self.concept.locator("#panel-concept .xs-cmp-tag:has-text('After')").is_visible())
        self.concept.click("#panel-concept .xs-cmp-tag:has-text('Before')")
        self.assertAlmostEqual(self.concept.evaluate("xsCompare.split"), 0.5, places=2)
        self.concept.click("#panel-concept .xs-cmp-tag:has-text('After')")
        self.assertAlmostEqual(self.concept.evaluate("xsCompare.split"), 0.0, places=2)
        self.assertTrue(self.concept.locator("#panel-concept .xs-cmp-tag:has-text('Before')").is_visible())
        self.concept.click("#panel-concept .xs-cmp-tag:has-text('After')")
        self.assertAlmostEqual(self.concept.evaluate("xsCompare.split"), 0.5, places=2)
        self.screenshot("style-sliders-auto-preview.png")

        # Turn Auto back off so the preference doesn't leak to other tests
        self.concept.click(".style-panel [data-style='auto']")
        self.assertEqual(self.concept.locator(".style-panel [data-style='auto']").get_attribute("aria-pressed"), "false")

        # Sliders back in the middle ask for no restyle: the preview goes with them, and Undo brings both back
        self.concept.locator(".style-panel .ssl-reset").click()
        self.wait_concept("!conceptHasPendingStyle() && !conceptStyleMoved()", 5, "the preview went with the sliders")
        self.page.keyboard.press("Control+z")
        self.wait_concept("conceptHasPendingStyle() && conceptPreviewMatchesPad()", 5, "undo brought both back")
        self.assertEqual(self.concept.locator(".style-panel .ppal-nm").inner_text(), "very game asset, toy")
        self.assertEqual(len(preview_calls), 1, "the same preview, not a new one")

    def test_outline_tool_live_preview_and_controls(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        self.concept.locator('#panel-concept .xs-rail button[data-tool="outline"]').click()
        self.wait_concept("!!document.querySelector('#concept-outline-host .outline-bar')", 5, "outline bar opened")
        # Starts on None with no pending changes
        self.assertEqual(self.concept.locator("#panel-concept .edit-pending").inner_text(), "No changes")
        # Pick Outer -> live preview renders and pending count becomes 1 change
        self.concept.locator("#concept-outline-host button:has-text('Outer')").click()
        self.wait_concept("conceptHasPendingOutline() && document.getElementById('concept-img').src.startsWith('data:image/png')", 5, "outline live preview")
        self.assertEqual(self.concept.locator("#panel-concept .edit-pending").inner_text(), "1 change")
        self.assertTrue(self.concept.locator("#btn-concept-save-copy").is_visible())
        # Switch to Solid color -> color picker appears
        self.concept.locator("#concept-outline-host button:has-text('Solid')").click()
        self.assertTrue(self.concept.locator("#concept-outline-host input[type='color']").is_visible())
        self.screenshot("outline-tool-1366x768.png")
        # Click None -> clears pending outline
        self.concept.locator("#concept-outline-host button:has-text('None')").click()
        self.wait_concept("!conceptHasPendingOutline()", 5, "outline cleared")
        self.assertEqual(self.concept.locator("#panel-concept .edit-pending").inner_text(), "No changes")

    def test_pixel_paint_tool_bucket_fill_undo_apply_and_distinct_inpaint_icon(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        # Distinct SVG symbols on right tool rail: Paint, Cut Out, Inpaint, Style & Palette, Outline
        icons = self.concept.evaluate("""() => {
            const rail = document.querySelector('#panel-concept .xs-rail');
            return Array.from(rail.querySelectorAll('button[data-tool]')).map(b => [
                b.dataset.tool,
                b.querySelector('use')?.getAttribute('href') || '',
                b.querySelector('kbd')?.textContent || '',
            ]);
        }""")
        self.assertEqual(icons, [
            ["paint", "#ps-icon-paint", "B"],
            ["cut", "#ps-icon-erase", "C"],
            ["inpaint", "#ps-icon-inpaint", "I"],
            ["style", "#ps-icon-sliders", "S"],
            ["palette", "#ps-icon-palette", "A"],
            ["outline", "#ps-icon-outline", "O"],
        ])
        self.assertTrue(self.concept.evaluate("!!document.getElementById('ps-icon-inpaint')"), "ps-icon-inpaint symbol injected")
        self.assertTrue(self.concept.evaluate("!!document.getElementById('ps-icon-palette')"), "ps-icon-palette symbol injected")

        # Enter Paint tool -> canvas & compact options bar open with zero horizontal overflow at 1366x768
        self.concept.locator('#panel-concept .xs-rail button[data-tool="paint"]').click()
        self.wait_concept("!!document.querySelector('#concept-frame canvas.pixel-paint-canvas')", 10, "paint canvas mounted")
        self.assertEqual(self.concept.locator("#concept-paint-host [data-paint-size]").input_value(), "1")
        overflow = self.concept.evaluate("""() => {
            const opts = document.querySelector('#panel-concept .xs-opts');
            return { optsOverflow: opts.scrollWidth - opts.clientWidth, docOverflow: document.documentElement.scrollWidth - window.innerWidth };
        }""")
        self.assertLessEqual(overflow["optsOverflow"], 2, f"Paint options row overflowed at 1366x768: {overflow}")
        self.assertLessEqual(overflow["docOverflow"], 2, f"Concept frame overflowed at 1366x768: {overflow}")

        # Open color swatch popover -> verify swatches render, pick red custom color
        self.concept.locator("#concept-paint-host [data-paint-swatch]").click()
        self.wait_concept("!!document.querySelector('.brush-color-pop:not([hidden])')", 5, "color popover visible")
        self.concept.evaluate("""() => {
            const inp = document.querySelector('.brush-color-pop [data-paint-color]');
            inp.value = '#ff2244';
            inp.dispatchEvent(new Event('input', { bubbles: true }));
        }""")
        self.screenshot("concept-paint-brush-1366x768.png")

        # Paint a pixel stroke on the canvas center
        cv = self.concept.locator("#concept-frame canvas.pixel-paint-canvas")
        box = cv.bounding_box()
        self.assertIsNotNone(box)
        cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
        self.page.mouse.move(cx, cy)
        self.page.mouse.down()
        self.page.mouse.move(cx + 8, cy + 4)
        self.page.mouse.up()
        self.wait_concept("xsPendingCount(xsDefs.get('concept')) >= 1", 5, "paint stroke registered pending")

        # Compare must NOT auto-enable while painting, yet Compare button is visible and toggles cleanly
        cmp_btn = self.concept.locator("#panel-concept .xs-toggles .xs-cmp-btn")
        self.assertTrue(cmp_btn.is_visible(), "Compare button visible once paint edit exists")
        self.assertEqual(cmp_btn.get_attribute("aria-pressed"), "false", "Compare must NOT auto-enable while painting")

        # Switch to Bucket Fill -> Size hides, Contiguous & Tolerance show, fill a corner
        self.concept.locator('#concept-paint-host [data-paint-mode="fill"]').click()
        self.assertTrue(self.concept.evaluate("document.querySelector('#concept-paint-host [data-paint-size-wrap]').hidden"))
        self.assertFalse(self.concept.evaluate("document.querySelector('#concept-paint-host [data-paint-fill-wrap]').hidden"))
        self.assertFalse(self.concept.evaluate("document.querySelector('#concept-paint-host [data-paint-tol-wrap]').hidden"))
        self.concept.evaluate("""() => {
            const inp = document.querySelector('.brush-color-pop [data-paint-color]');
            inp.value = '#22cc88';
            inp.dispatchEvent(new Event('input', { bubbles: true }));
        }""")
        self.page.mouse.click(box["x"] + 6, box["y"] + 6)
        self.wait_concept("pictureDocs.get('concept:' + selectedConceptRow().id)?.edits.paint.n === 2", 5, "bucket fill recorded 2nd stroke")
        self.screenshot("concept-paint-fill-1366x768.png")

        # Undo & Redo step through individual strokes pre-Apply
        self.concept.locator("#panel-concept .edit-history button:has-text('Undo')").click()
        self.wait_concept("pictureDocs.get('concept:' + selectedConceptRow().id)?.edits.paint.n === 1", 5, "undo reverted bucket fill")
        self.concept.locator("#panel-concept .edit-history button:has-text('Redo')").click()
        self.wait_concept("pictureDocs.get('concept:' + selectedConceptRow().id)?.edits.paint.n === 2", 5, "redo restored bucket fill")

        # Apply persists via /edits/apply -> concept.paint_save
        with self.page.expect_response(lambda r: r.url.endswith("/edits/apply") and r.request.method == "POST") as resp_info:
            self.concept.locator("#panel-concept .xs-apply").click()
        self.assertEqual(resp_info.value.status, 200)
        apply_body = resp_info.value.request.post_data_json
        self.assertEqual([e["action"] for e in apply_body["edits"]], ["concept.paint_save"])
        self.wait_concept("xsPendingCount(xsDefs.get('concept')) === 0 && !uiState.busy", 15, "paint applied cleanly")

    def test_paint_offers_the_palette_the_concept_shows(self):
        """The swatches are the unsaved palette pick, else the applied swap, else the palette it was generated with."""
        swatches = """({ generated, applied, picked }) => {
            const pal = (name, color) => (color ? { source: 'custom', name, ramps: [{ colors: [color] }] } : { source: 'none' });
            const row = selectedConceptRow();
            row.meta = { ...row.meta, palette: pal('Generated', generated) };
            row.post_cfg = { ...row.post_cfg, palette_swap: pal('Applied', applied) };
            conceptPad.swapPal = pal('Picked', picked);
            document.querySelector('#concept-paint-host [data-paint-swatch]').click();
            const pop = document.querySelector('.brush-color-pop [data-paint-palette]');
            const seen = [pop.title, ...[...pop.querySelectorAll('[data-hex]')].map(b => b.dataset.hex)];
            document.querySelector('#concept-paint-host [data-paint-swatch]').click();
            return seen;
        }"""
        self.concept.locator('#panel-concept .xs-rail button[data-tool="paint"]').click()
        self.wait_concept("!!document.querySelector('#concept-frame canvas.pixel-paint-canvas')", 10, "paint canvas mounted")
        colors = {"generated": "#112233", "applied": "#445566", "picked": "#778899"}
        for name, title in (("picked", "Picked"), ("applied", "Applied"), ("generated", "Generated")):
            self.assertEqual(self.concept.evaluate(swatches, colors), [f"{title} (1 colors)", colors[name]])
            colors[name] = None

    def test_cutout_remove_background(self):
        worker = stand_in_engine(self, "anima", "anima_adapters")
        ws_new()
        image = Image.new("RGB", (128, 128), "white")
        image.paste("blue", (32, 32, 96, 96))
        worker.queue("/anima/generate", image=image)
        ws_plugin_action("concept.generate", {"seed": 1, "post_cfg": {"remove_bg": False, "grid_mode": "none"}})
        self.reload_app()
        self.concept.click('#panel-concept .xs-rail button[data-tool="cut"]')
        remove = self.concept.locator("[data-cut-remove]")
        remove.wait_for()
        self.screenshot("bar.png")
        corner = "document.querySelector('.cutout-edit-canvas').getContext('2d').getImageData(0,0,1,1).data[3]"
        count = "xsPendingCount(xsDefs.get('concept'))"
        original = f"{corner} === 255 && {count} === 0"
        self.assertTrue(self.concept.evaluate(original))
        mask = Image.new("RGBA", image.size)
        mask.paste("blue", (32, 32, 96, 96))
        worker.queue("/anima/alpha", image=mask, delay=1)
        remove.click()
        self.wait_until(lambda: worker.requests("/anima/alpha"), 10, "alpha started")
        self.page.click("#btn-stop")
        self.wait_concept("!uiState.busy")
        self.assertTrue(self.concept.evaluate(original))
        worker.queue("/anima/alpha", image=mask)
        remove.click()
        pending = f"{corner} === 0 && {count} === 1 && !uiState.busy"
        self.wait_concept(pending)
        self.page.set_viewport_size({"width": 1280, "height": 800})
        self.screenshot("bar-pending.png")
        self.concept.click("#panel-concept .edit-history button:has-text('Undo')")
        self.wait_concept(original)
        self.concept.click("#panel-concept .edit-history button:has-text('Redo')")
        self.wait_concept(pending)
        self.concept.click("#panel-concept .xs-apply")
        self.wait_concept(f"{count} === 0 && !uiState.busy")
        saved = self.concept.evaluate("async () => (await ps.call('cutout.layers', { target: 'concept', id: selectedConceptRow().id })).cutout_b64")
        with Image.open(io.BytesIO(base64.b64decode(saved))) as applied:
            self.assertEqual(applied.getpixel((0, 0))[3], 0)
            self.assertEqual(applied.getpixel((64, 64))[3], 255)

    def test_paint_and_cutout_strokes_on_one_picture(self):
        """Paint, Cut Out and Paint again on one picture: Undo takes the strokes back one by one, and Apply saves them all."""
        self.page.set_viewport_size({"width": 1366, "height": 768})
        spots = {"red": (0.5, 0.4), "cut": (0.5, 0.5), "blue": (0.5, 0.6)}
        pixels = """async ([url, spots]) => {
            const im = await loadImageElement(url || pictureEditUrl('concept', selectedConceptRow().id) || selectedConceptRow().url);
            const c = document.createElement('canvas');
            c.width = im.naturalWidth;
            c.height = im.naturalHeight;
            const g = c.getContext('2d');
            g.drawImage(im, 0, 0);
            return Object.fromEntries(Object.entries(spots).map(([name, [x, y]]) =>
                [name, [...g.getImageData(Math.floor(x * c.width), Math.floor(y * c.height), 1, 1).data].join()]));
        }"""
        seen = lambda: self.concept.evaluate(pixels, [None, spots])

        def stroke(tool, canvas, spot, setup):
            before = self.concept.evaluate("pictureStrokeSeq")
            self.concept.locator(f'#panel-concept .xs-rail button[data-tool="{tool}"]').click()
            cv = self.concept.locator(f"#concept-frame canvas.{canvas}")
            cv.wait_for()
            self.concept.evaluate(setup)
            box = cv.bounding_box()
            x, y = box["x"] + box["width"] * spots[spot][0], box["y"] + box["height"] * spots[spot][1]
            self.page.mouse.move(x - 2, y)
            self.page.mouse.down()
            self.page.mouse.move(x + 2, y)
            self.page.mouse.up()
            self.wait_concept(f"pictureStrokeSeq === {before + 1}", 5, f"{spot} stroke recorded")

        states = [seen()]
        for tool, canvas, spot, setup in (
            ("paint", "pixel-paint-canvas", "red", "() => { paintState.size = 4; paintState.color = '#ff0000'; }"),
            ("cut", "cutout-edit-canvas", "cut", "() => document.getElementById('concept-frame')._setCutoutTool('erase')"),
            ("paint", "pixel-paint-canvas", "blue", "() => { paintState.color = '#0000ff'; }"),
        ):
            stroke(tool, canvas, spot, setup)
            states.append(seen())
        done = states[-1]
        self.assertEqual((done["red"], done["cut"][-2:], done["blue"]), ("255,0,0,255", ",0", "0,0,255,255"))

        undo = self.concept.locator("#panel-concept .edit-history button:has-text('Undo')")
        redo = self.concept.locator("#panel-concept .edit-history button:has-text('Redo')")
        strokes = "pictureStrokes(pictureDocs.get('concept:' + selectedConceptRow().id)).length"
        for left in (2, 1, 0):
            undo.click()
            self.wait_concept(f"{strokes} === {left}", 5, f"undo left {left} strokes")
            self.assertEqual(seen(), states[left])
        for left in (1, 2, 3):
            redo.click()
            self.wait_concept(f"{strokes} === {left}", 5, f"redo brought back {left} strokes")
            self.assertEqual(seen(), states[left])

        self.concept.locator("#panel-concept .xs-apply").click()
        self.wait_concept("xsPendingCount(xsDefs.get('concept')) === 0 && !uiState.busy", 15, "strokes applied")
        saved = self.concept.evaluate("async ([, spots]) => (" + pixels + ")([selectedConceptRow().url, spots])", [None, spots])
        self.assertEqual((saved["red"], saved["cut"][-2:], saved["blue"]), ("255,0,0,255", ",0", "0,0,255,255"))

    def test_cutout_shows_unapplied_inpaint_and_keep_label(self):
        """Enabling Cut Out with an unapplied inpaint must show the inpainted pixels (never a stale pre-inpaint doc), and Keep button says 'Keep'."""
        self.page.set_viewport_size({"width": 1366, "height": 768})
        # 1) Use Cut Out first, make an erase stroke, then undo it (leaves pre-inpaint state if doc isn't invalidated).
        self.concept.locator('#panel-concept .xs-rail button[data-tool="cut"]').click()
        self.wait_concept("!!document.querySelector('#concept-frame canvas.cutout-edit-canvas')", 10, "initial cutout opened")
        cv = self.concept.locator("#concept-frame canvas.cutout-edit-canvas")
        box = cv.bounding_box()
        self.assertIsNotNone(box)
        self.page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        self.page.mouse.down()
        self.page.mouse.move(box["x"] + box["width"] * 0.5 + 6, box["y"] + box["height"] * 0.5 + 6)
        self.page.mouse.up()
        self.wait_concept("xsPendingCount(xsDefs.get('concept')) >= 1", 5, "cutout stroke pending")
        self.concept.locator("#panel-concept .edit-history button:has-text('Undo')").click()
        self.wait_concept("xsPendingCount(xsDefs.get('concept')) === 0", 5, "cutout stroke undone")

        # 2) Open Inpaint, register an unapplied solid-green inpaint try, and check the 'Keep' button label.
        self.concept.locator('#panel-concept .xs-rail button[data-tool="inpaint"]').click()
        self.wait_concept("conceptInpaint.active() && !!document.querySelector('.ps-inpaint-panel')", 5, "inpaint opened")
        self.concept.evaluate("""() => {
            const row = selectedConceptRow();
            const makePng = (r, g, b) => {
                const c = document.createElement('canvas');
                c.width = row.width || 64;
                c.height = row.height || 64;
                const x = c.getContext('2d');
                x.fillStyle = `rgb(${r},${g},${b})`;
                x.fillRect(0, 0, c.width, c.height);
                return c.toDataURL('image/png').split(',')[1];
            };
            const green = makePng(20, 220, 40);
            return conceptTries.add(`concept:${row.id}`,
                { imageB64: green, url: 'data:image/png;base64,' + green, seed: 1, already1x: true, tool: 'Inpaint', label: 'green' });
        }""")
        keep_btn = self.concept.locator('.ps-inpaint-panel [data-action="inpaint-keep-next"]')
        self.assertTrue(keep_btn.is_visible())
        self.assertEqual(keep_btn.inner_text().strip(), "Keep")

        # 3) Enable Cut Out with the inpaint still unapplied -> Cut Out canvas must show the green inpaint pixels.
        self.concept.locator('#panel-concept .xs-rail button[data-tool="cut"]').click()
        self.wait_concept("!!document.querySelector('#concept-frame canvas.cutout-edit-canvas')", 10, "cutout reopened on inpaint")
        px = self.concept.evaluate("""() => {
            const c = document.querySelector('#concept-frame canvas.cutout-edit-canvas');
            const d = c.getContext('2d').getImageData(Math.floor(c.width / 2), Math.floor(c.height / 2), 1, 1).data;
            return [d[0], d[1], d[2], d[3]];
        }""")
        self.assertGreater(px[1], 180, f"Cutout canvas should show green unapplied inpaint, got RGBA={px}")
        self.assertLess(px[0], 60, f"Cutout canvas should show green unapplied inpaint, got RGBA={px}")
        self.assertEqual(px[3], 255)
        self.concept.locator("#panel-concept .edit-bar button:has-text('Discard')").click()
        self.wait_concept("xsPendingCount(xsDefs.get('concept')) === 0", 5, "pending inpaint discarded")



