"""Concept on the shared results layout: the strip, the picked tile's crown (Use as Main) and ··· menu,
Delete and Undo, Pixel Art and Cut Out as pending edits until Apply, and persistence."""
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw
from harness import ARTIFACTS_DIR, E2ETest, Suite, api, stand_in_engine, ws_concept, ws_new


class ConceptGallery(E2ETest):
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
        folder = Path(ARTIFACTS_DIR) / "concept-gallery"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.evaluate("() => document.querySelectorAll('#toast-stack .toast').forEach(el => el.remove())")
        self.page.screenshot(path=str(folder / name))

    def crowns(self):
        return self.concept.locator("#concept-grid :is(.xs-tb-corner.active, .xs-tb-corner.is-faint, .xs-corner-mark) svg").count()

    def test_concept_tab_marks_strokes_while_on_sprites(self):
        self.concept.click('.xs-tool[data-tool="paint"]')
        self.concept.locator(".pixel-paint-canvas").click()
        self.wait_concept("ps.pending.count() === 1")
        self.click_mode("sprites")
        tab = self.page.locator('.mode-tab[data-mode="concept"]')
        self.assertEqual(tab.evaluate("e => getComputedStyle(e, '::after').content"), '"1"')
        tab.click()
        self.concept.get_by_text("Discard", exact=True).click()
        self.wait_until(lambda: not tab.get_attribute("data-pending"), 5, "pending count cleared")

    def test_upload_keeps_opaque_background_when_unchecked(self):
        source = Path(Suite.fixtures) / "opaque.png"
        image = Image.new("RGB", (64, 64), "ivory")
        image.save(source)
        self.concept.uncheck("#post-rembg")
        self.concept.set_input_files("#file-concept", str(source))
        self.wait_concept("uiState.concepts.length === 2 && !uiState.busy")
        self.assertFalse(self.concept.is_checked("#post-rembg"))
        uploaded = Image.open(BytesIO(api(self.concept.evaluate("selectedConceptRow().asset_url"))))
        self.assertEqual(uploaded.convert("RGBA").tobytes(), image.convert("RGBA").tobytes())

    def test_delete_keeps_generated_words_with_and_without_the_crown(self):
        stand_in_engine(self, "anima", "anima_adapters")
        ws_new("character")
        ws_concept()
        self.reload_app()
        for pinned in (False, True):
            if pinned:
                self.concept.click("#concept-grid .xs-tile.sel .xs-tb-corner")
                self.wait_concept("uiState.mainConceptPinned && !uiState.busy")
            words = "blue robot" if pinned else "red robot"
            self.concept.fill("#char-appearance", words)
            self.concept.click("#btn-gen-concept")
            self.wait_concept("uiState.concepts.length === 2 && !uiState.busy")
            self.assertEqual(self.concept.evaluate("uiState.mainConceptId === uiState.selectedConceptId"), not pinned)
            # The cards follow the new concept, and the state refresh lands without the delete answer.
            self.concept.evaluate("fillConceptCards(selectedConceptRow(), true)")
            self.concept.evaluate("""() => {
                const apply = applySessionSnapshot;
                applySessionSnapshot = st => (st?.undo ? undefined : apply(st));
            }""")
            self.concept.click("#concept-grid .xs-tile.sel .xs-tb-menu")
            self.concept.click(".xs-tmenu .xs-tmenu-item:has-text('Delete')")
            self.wait_until(lambda: len(api("/api/plugins/concept/state")["concepts"]) == 1, what="the delete done")
            self.concept.evaluate("refreshImageState()")
            self.wait_concept("uiState.concepts.length === 1 && !uiState.busy")
            self.assertEqual(self.concept.input_value("#char-appearance"), words)

    def test_preview_main_delete_undo_and_reopen(self):
        first = api("/api/plugins/concept/state")["main_concept_id"]
        api("/api/plugins/concept/concept/postprocess", {"result_id": first, "post_cfg": {"grid_mode": "fixed", "target_px": 16, "outline": "inner"}})
        self.wait_concept(f"xsSelected('concept') === '{first}'", 5, "the main concept picked")
        self.assertEqual(self.concept.locator("#btn-gen-concept").inner_text(), "New")
        crown = "#concept-grid .xs-tile.sel .xs-tb-corner"
        # Auto-crown sits on the latest concept until manually pinned
        self.assertEqual(self.crowns(), 1)
        self.assertEqual(self.concept.get_attribute(crown, "aria-pressed"), "false", "auto-crown is not pinned yet")
        self.concept.click(crown)
        self.wait_concept("uiState.mainConceptPinned === true && !uiState.busy")
        self.assertEqual(self.concept.get_attribute(crown, "aria-pressed"), "true", "first concept is now pinned")

        source = Path(Suite.fixtures) / "concept-second.png"
        image = Image.new("RGBA", (64, 64))
        draw = ImageDraw.Draw(image)
        draw.rectangle((24, 4, 40, 18), fill=(230, 180, 120, 255))
        draw.rectangle((12, 20, 52, 28), fill=(120, 60, 200, 255))
        draw.rectangle((24, 20, 40, 45), fill=(120, 60, 200, 255))
        draw.rectangle((24, 45, 30, 60), fill=(35, 25, 70, 255))
        draw.rectangle((34, 45, 40, 60), fill=(35, 25, 70, 255))
        image.save(source)
        self.concept.set_input_files("#file-concept", str(source))
        self.wait_concept("uiState.concepts.length === 2 && !uiState.busy")
        uploaded = Image.open(BytesIO(api(self.concept.evaluate("selectedConceptRow().asset_url")))).convert("RGBA")
        self.assertEqual(uploaded.size, image.size)
        self.assertEqual(uploaded.tobytes(), image.tobytes())
        second = self.concept.evaluate("uiState.selectedConceptId")
        self.assertNotEqual(first, second)
        self.assertEqual(self.concept.evaluate("xsSelected('concept')"), second, "the new one is picked")
        # Newest appears on the left of the strip
        first_tile_id = self.concept.locator("#concept-grid .xs-tile").first.get_attribute("data-id")
        self.assertEqual(first_tile_id, second, "newest concept appears on the left")
        self.assertEqual(self.concept.locator("#concept-grid .xs-tile .xs-tl").all_text_contents(), ["#2", "#1"])
        # Pinned crown stayed on first
        self.assertEqual(api("/api/plugins/concept/state")["main_concept_id"], first)
        self.assertEqual(self.crowns(), 1)
        self.assertEqual(self.concept.get_attribute(crown, "aria-pressed"), "false")
        self.assertEqual(self.concept.locator("#panel-concept .xs-opts button, #panel-concept .xs-opts a").count(), 0,
                         "no row of buttons under the results")
        self.screenshot("preview.png")
        # Looking at another concept leaves the card's draft alone, also when the window refreshes
        self.concept.fill("#char-appearance", "a draft")
        for picked in (first, second):
            self.concept.click(f'#concept-grid .xs-tile[data-id="{picked}"]')
            self.concept.evaluate("refreshImageState()")
            self.assertEqual(self.concept.evaluate("xsSelected('concept')"), picked)
            self.assertEqual(self.concept.input_value("#char-appearance"), "a draft")
        self.concept.click(crown)
        self.wait_concept("uiState.mainConceptId === uiState.selectedConceptId && !uiState.busy")
        self.assertEqual(api("/api/plugins/concept/state")["main_concept_id"], second)
        self.assertEqual(self.concept.get_attribute(crown, "aria-pressed"), "true")
        self.assertEqual(self.crowns(), 1)
        self.screenshot("main.png")
        self.concept.click("#concept-grid .xs-tile.sel .xs-tb-menu")
        self.assertEqual(self.concept.locator(".xs-tmenu .xs-tmenu-item").all_text_contents(),
                         ["Use its settings", "Download PNG", "DeleteDel"], "an upload has no seed to reuse")
        self.screenshot("menu.png")
        self.concept.click(".xs-tmenu .xs-tmenu-item:has-text('Delete')")
        self.wait_concept("uiState.concepts.length === 1 && !uiState.busy")
        self.assertEqual(api("/api/plugins/concept/state")["main_concept_id"], first)
        self.concept.evaluate("document.activeElement?.blur()")
        self.page.keyboard.press("Control+z")
        self.wait_concept("uiState.concepts.length === 2 && !uiState.busy")
        self.assertEqual(api("/api/plugins/concept/state")["main_concept_id"], second)
        self.reload_app()
        self.wait_concept("uiState.concepts?.length === 2")
        self.assertEqual(self.concept.evaluate("uiState.concepts.length"), 2)
        self.assertEqual(self.concept.evaluate("uiState.mainConceptId"), second)
        self.assertEqual(self.crowns(), 1)
        self.screenshot("reopened.png")

    def test_cut_out_reopens_on_background_by_key_and_button(self):
        button = self.concept.locator('.xs-tool[data-tool="cut"]')
        button.click()
        for open_tool in (lambda: self.page.keyboard.press("c"), button.click):
            self.concept.click('[data-cut-tool="restore"]')
            button.click()
            open_tool()
            self.concept.locator('[data-cut-tool="erase_background"].active').wait_for()

    def test_pixel_art_and_cut_out_wait_for_apply(self):
        result = api("/api/plugins/concept/state")["main_concept_id"]
        self.wait_concept(f"xsSelected('concept') === '{result}'", 5, "the main concept picked")
        pending = "() => document.querySelector('#panel-concept .edit-pending').textContent"
        revision = lambda: api("/api/plugins/concept/state")["concepts"][0]["revision"]
        before = revision()
        self.concept.evaluate("document.activeElement?.blur()")
        self.concept.locator('#panel-concept .xs-rail button[data-tool="outline"]').click()
        self.wait_concept("!!document.querySelector('#concept-outline-host .outline-bar')", 5, "Outline tool on")
        self.concept.locator("#concept-outline-host button:has-text('Outer')").click()
        self.assertEqual(self.concept.evaluate(pending), "1 change")
        self.wait_concept("document.getElementById('concept-img').src.startsWith('data:image/png')", 10, "the preview")
        self.assertEqual(revision(), before, "nothing changes before Apply")
        self.page.keyboard.press("c")
        self.wait_concept("!!document.querySelector('#concept-frame .cutout-edit-canvas')", 10, "Cut Out on")
        canvas = self.concept.locator("#concept-frame .cutout-edit-canvas")
        box = canvas.bounding_box()
        self.concept.click("#concept-cutout-host [data-cut-tool='erase']")
        self.page.mouse.move(box["x"] + box["width"] * 0.42, box["y"] + box["height"] * 0.40)
        self.page.mouse.down()
        self.page.mouse.move(box["x"] + box["width"] * 0.48, box["y"] + box["height"] * 0.44, steps=6)
        self.page.mouse.up()
        self.assertEqual(self.concept.evaluate(pending), "2 changes")
        self.screenshot("pending.png")
        self.concept.click("#panel-concept .xs-edit .xs-apply")
        self.wait_concept("document.querySelector('#panel-concept .edit-pending').textContent === 'No changes' && !uiState.busy", 20, "applied")
        state = api("/api/plugins/concept/state")
        self.assertNotEqual(state["concepts"][0]["revision"], before)
        self.assertEqual(state["concepts"][0]["post_cfg"]["outline"], "none")
        self.assertTrue(state["concepts"][0]["edited_pixels"])


class GeneratedConcepts(E2ETest):
    def prepare(self):
        stand_in_engine(self, "anima", "anima_adapters")
        ws_new("character")

    @property
    def concept(self):
        return self.gallery_frame("concept")

    def generate(self, words, count):
        self.concept.fill("#char-appearance", words)
        self.concept.click("#btn-gen-concept")
        self.wait_gallery(f"uiState.concepts.length === {count} && !uiState.busy")

    def test_generated_history(self):
        self.generate("blue robot", 1)
        self.concept.uncheck("#concept-use-pixel-lora")
        self.generate("red robot", 2)
        ids = "uiState.concepts.map(c => c.id)"
        saved = self.concept.evaluate(ids)

        def header(action):
            # The shell toolbar is hidden on workbench screens.
            button = self.page.locator(f"#btn-shell-{action.lower()}")
            self.assertTrue(button.is_enabled())
            button.evaluate("b => b.click()")

        def toolbar(action):
            self.concept.get_by_role("button", name=action, exact=True).click()

        for click in (toolbar, header):
            if click == header:
                self.reload_app()
            click("Undo")
            self.wait_gallery("uiState.concepts.length === 1 && !uiState.busy")
            self.assertEqual(self.concept.evaluate(ids), saved[:1])
            click("Redo")
            self.wait_gallery("uiState.concepts.length === 2 && !uiState.busy")
            self.assertEqual(self.concept.evaluate(ids), saved)

    def test_outfit_words(self):
        self.generate("blue robot", 1)
        self.generate("red robot", 2)
        self.click_mode("sprites")
        sf = self.screen_frame("sprites")
        sf.locator(".sp-tabs button", has_text="Outfits").click()
        box = sf.locator('textarea[data-field="Base prompt"]')
        self.wait_until(lambda: "Concept 2" in sf.locator(".sp-from").inner_text(), what="the main base")
        self.assertIn("red robot", box.input_value())
        sf.locator(".sp-from").click()
        sf.locator(".sp-sources .xs-pk", has_text="Concept 1").click()
        self.wait_until(lambda: "Concept 1" in sf.locator(".sp-from").inner_text(), what="the first base")
        self.assertIn("blue robot", box.input_value())
        box.fill("green robot")
        box.blur()
        sf.locator(".sp-sources .xs-pk", has_text="Concept 2").click()
        self.wait_until(lambda: "Concept 2" in sf.locator(".sp-from").inner_text(), what="the second base")
        self.assertEqual(box.input_value(), "green robot")

    def test_inpaint_copy(self):
        self.generate("blue robot", 1)
        source = self.concept.evaluate("selectedConceptRow().asset_url")
        original = api(source)
        self.concept.click('.xs-tool[data-tool="inpaint"]')
        self.concept.locator(".picture-mask .ps-pixel-brush").click()
        self.concept.evaluate("conceptInpaint.run()")
        self.concept.click("#btn-concept-save-copy")
        self.wait_gallery("uiState.concepts.length === 2 && !uiState.busy")
        self.concept.get_by_role("button", name="Undo", exact=True).click()
        self.wait_gallery("uiState.concepts.length === 1 && !uiState.busy")
        self.assertEqual(api(source), original)

        self.click_mode("sprites")
        sf = self.screen_frame("sprites")
        sf.locator(".sp-tabs button", has_text="Outfits").click()
        sf.locator(".picture-mask .ps-pixel-brush").click()
        sf.locator('textarea[data-field="Describe"]').fill("red scarf")
        sf.locator(".stage-action.primary").click()
        sf.get_by_role("button", name="Save as Copy").click()
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 2, what="the copy")
        sf.locator(".edit-history button", has_text="Undo").click()
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 1, what="only New Piece")
