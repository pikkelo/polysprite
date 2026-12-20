"""Unified 2D Sprites workbench and all four modular workflow plugin combinations at 1366x768."""

import base64
import os
import shutil
import struct
import zlib
from pathlib import Path

from PIL import Image

from harness import ARTIFACTS_DIR, E2ETest, Suite, api, fixture, http, stand_in_engine, ws_concept


def _fixture_b64(name="concept.png"):
    return base64.b64encode(Path(fixture(name)).read_bytes()).decode("ascii")


def _solid_b64(rgb, size=16):
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def _primary_modes(test):
    return test.js(
        "() => [...document.querySelectorAll('.mode-tabs > .mode-tab[data-mode]')].map((el) => el.dataset.mode)"
    )


class UnifiedSpritesWorkbench(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_concept()
        img = _fixture_b64("concept.png")
        api("/api/plugins/sprite/add", {"mode": "portraits", "image_b64": img, "expr_id": "happy", "label": "Happy"})
        api("/api/plugins/sprite/add", {"mode": "layers", "image_b64": img, "label": "Winter Coat"})
        api("/api/plugins/sprite/add", {"mode": "layers", "image_b64": _solid_b64((200, 60, 40)), "label": "Travel Hat"})
        api("/api/plugins/sprite/add", {"mode": "scenes", "image_b64": img, "title": "Forest Clearing", "prompt": "mossy forest clearing"})
        api("/history/clear", {})

    def sprites_frame(self):
        frame = self.screen_frame("sprites")
        self.wait_until(
            lambda: frame.locator(".sp-tabs button").count() == 4,
            20,
            "Sprites workbench loaded",
        )
        return frame

    def open_tab(self, sf, kind):
        sf.locator(".sp-tabs button", has_text=kind).click()

    def test_sprite_group_row(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        row = sf.locator(".sp-group.sel")
        self.assertEqual(row.locator(".ppal-nm").inner_text(), "Sprites 1")
        self.assertEqual(row.locator(".sp-count").inner_text(), "0")
        self.assertTrue(row.locator("[aria-haspopup=menu]").is_visible())
        self.assertEqual(row.locator(".xs-pk-im").count(), 0)
        min_height = "el => getComputedStyle(el).minHeight"
        self.assertEqual(row.evaluate(min_height), sf.locator(".sp-from").evaluate(min_height))

    def test_sprite_textareas_grow_with_content(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        box = sf.locator('[data-field="Describe"]')
        height = box.bounding_box()["height"]
        words = "sword swing\n" * 6
        box.fill(words)
        self.assertGreater(box.bounding_box()["height"], height)
        self.open_tab(sf, "Scenes")
        self.open_tab(sf, "Sprites")
        self.assertGreater(box.bounding_box()["height"], height)
        box.evaluate("el => el.value = ''")
        self.assertEqual(box.bounding_box()["height"], height)
        tags = sf.locator("#sp-auto-tags")
        tags.evaluate("(el, words) => el.value = words", words)
        sf.locator(".sp-more summary").click()
        self.assertGreater(tags.bounding_box()["height"], height)

    def test_sprite_empty_describe(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        fields = sf.locator("textarea[data-field]:visible").evaluate_all("els => els.map(el => el.dataset.field)")
        self.assertEqual(fields, ["Describe", "Avoid / Exclude", "Base prompt"])
        sf.locator(".stage-action", has_text="Generate").click()
        self.wait_toast("Describe", error=True)
        self.assertEqual(sf.evaluate("document.activeElement.dataset.field"), "Describe")

    def test_failed_generate_reports_one_readable_error(self):
        self.allow_console("400|503")
        self.click_mode("sprites")
        sf = self.sprites_frame()
        sf.locator('textarea[data-field="Describe"]').fill("hero")
        sf.locator(".stage-action", has_text="Generate").click()
        message = self.wait_toast("Download Concept & portraits", error=True)
        self.wait_idle()
        self.js("() => pollAgentJobs()")
        self.assertEqual(self.js("uiState.activityUnseen"), 1)
        self.page.click("#btn-activity")
        self.assertEqual(self.page.locator(".activity-error").all_text_contents(), [message])

    def test_unified_sprites_groups_outfits_and_tools(self):
        self.assertEqual(_primary_modes(self), ["concept", "sprites", "3d"])
        self.click_mode("sprites")
        self.wait_js("uiState.activeMode === 'sprites'", 10, "Sprites tab active")
        sf = self.sprites_frame()

        # 1. Portraits group: expression chips, the app's Megapixels stepper, result tile
        self.open_tab(sf, "Portraits")
        self.wait_until(
            lambda: sf.evaluate("document.querySelectorAll('.sp-expr-grid button').length >= 8"),
            10,
            "Portraits expression chips",
        )
        self.assertTrue(sf.locator("#sp-megapixels").is_visible())
        self.wait_until(
            lambda: sf.evaluate("document.querySelectorAll('.xs-tile').length >= 1"),
            10,
            "Portraits result tile",
        )
        self.assertTrue(sf.locator("#sp-seed").input_value().isdigit())

        # 2. Outfits group: both pieces drawn over the base; the eye on a piece takes it off and puts it back on
        self.open_tab(sf, "Outfits")
        hat = sf.locator(".xs-tile", has_text="Travel Hat")
        hat.click()
        eye = hat.locator(".xs-tb-corner")
        self.wait_until(lambda: self._outfit(sf), 10, "The stage shows the worn outfit from the group thumbnail")
        dressed = self._outfit(sf)
        eye.click()
        self.wait_until(lambda: self._outfit(sf) not in ("", dressed), 10, "taken off: the picture is without it")
        sf.locator(".xs-tile", has_text="New Piece").click()
        self.assertTrue(hat.evaluate("el => el.classList.contains('off')"))
        eye.click()
        self.wait_until(lambda: self._outfit(sf) == dressed, 10, "worn again: the whole outfit is back")

        # 3. Scenes group: Shape and Megapixels as on Concept
        self.open_tab(sf, "Scenes")
        self.wait_until(
            lambda: sf.evaluate("document.querySelectorAll('.sp-sidebar .xs-shapes button').length === 4"),
            10,
            "Scene shapes",
        )

        # 4. A new Sprites group, with its name ready to type, and a sprite in it
        self.open_tab(sf, "Sprites")
        sf.locator(".stage-card .stage-action", has_text="New").click()
        self.wait_until(lambda: sf.locator(".sp-group input").count() == 1, 10, "the new group's name is being typed")
        self.assertEqual(sf.locator(".sp-group input").input_value(), "Sprites 2")
        sf.locator(".sp-group input").fill("Combat Sprites")
        self.page.keyboard.press("Enter")
        group = sf.locator(".sp-group.sel", has_text="Combat Sprites")
        self.wait_until(lambda: group.count() == 1, 10, "Combat Sprites group made and picked")
        group_id = group.get_attribute("data-group")
        # The new picture's state is asked for on another tab and answered once Sprites is open again: it still gets picked.
        self.open_tab(sf, "Portraits")
        held = []
        self.page.route("**/api/plugins/sprite/state", lambda route: held.append(route))
        api("/api/plugins/sprite/add", {"mode": "sprites", "group_id": group_id, "image_b64": _fixture_b64(), "label": "Slash"})
        self.wait_until(lambda: held, 10, "the state answer is held back")
        self.open_tab(sf, "Sprites")
        self.page.unroute("**/api/plugins/sprite/state")  # lets the held answers through
        self.wait_until(
            lambda: self._picture(sf).startswith("blob:"),
            10,
            "Sprite item rendered on stage",
        )

        # The template's tool rail, with Concept's icons and keys
        rail_icons = sf.evaluate("""() => Array.from(document.querySelectorAll('.xs-rail .xs-tool')).map(b => [
            b.dataset.tool,
            b.querySelector('use')?.getAttribute('href') || '',
            b.querySelector('kbd')?.textContent || '',
        ])""")
        self.assertEqual(rail_icons, [
            ["paint", "#ps-icon-paint", "B"],
            ["cut", "#ps-icon-erase", "C"],
            ["inpaint", "#ps-icon-inpaint", "I"],
            ["style", "#ps-icon-sliders", "S"],
            ["palette", "#ps-icon-palette", "A"],
            ["outline", "#ps-icon-outline", "O"],
        ])

        # Paint a pixel and Apply via sprite.apply_edits (paint_b64)
        sf.locator('.xs-tool[data-tool="paint"]').click()
        self.wait_until(
            lambda: sf.evaluate(
                "!!document.querySelector('.xs-frame .pixel-paint-canvas')"
                " && !!document.querySelector('.xs-opts [data-paint-mode=\"fill\"]')"
            ),
            10,
            "Sprites Paint tool active",
        )
        pbox = sf.locator(".pixel-paint-canvas").bounding_box()
        self.assertIsNotNone(pbox)
        self.page.mouse.click(pbox["x"] + pbox["width"] * 0.5, pbox["y"] + pbox["height"] * 0.5)
        apply_btn = sf.locator(".edit-commit .xs-apply")
        self.wait_until(lambda: apply_btn.evaluate("b => !b.disabled && b.classList.contains('primary')"), 10, "Sprites paint edit pending")
        with self.page.expect_response(lambda r: r.url.endswith("/edits/apply") and r.request.method == "POST") as sp_resp:
            apply_btn.click()
        self.assertEqual(sp_resp.value.status, 200)
        sp_edits = sp_resp.value.request.post_data_json["edits"]
        self.assertEqual([e["action"] for e in sp_edits], ["sprite.apply_edits"])
        self.assertTrue(bool(sp_edits[0]["args"].get("paint_b64")))
        self.wait_until(
            lambda: sf.evaluate("document.querySelector('.edit-commit .edit-pending')?.textContent === 'No changes'"),
            10,
            "Sprites paint edit applied",
        )
        sp_overflow = sf.evaluate("""() => ({
            optsOverflow: document.querySelector('.xs-opts').scrollWidth - document.querySelector('.xs-opts').clientWidth,
            docOverflow: document.documentElement.scrollWidth - window.innerWidth,
        })""")
        self.assertLessEqual(sp_overflow["optsOverflow"], 2, f"Sprites options row overflowed: {sp_overflow}")
        self.assertLessEqual(sp_overflow["docOverflow"], 2, f"Sprites workbench overflowed: {sp_overflow}")
        folder = Path(ARTIFACTS_DIR) / "sprites-paint"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / "sprites-paint-1366x768.png"))

        # The result strip's ··· menu is fixed and compact (<= 280px wide, never full-width).
        sf.locator(".xs-tile.sel .xs-tb-menu").click()
        menu_info = sf.evaluate("""() => {
            const m = document.querySelector('.xs-tmenu');
            if (!m) return null;
            const r = m.getBoundingClientRect();
            return { width: r.width, height: r.height, position: getComputedStyle(m).position };
        }""")
        self.assertIsNotNone(menu_info)
        self.assertEqual(menu_info["position"], "fixed", f"Result strip menu must be fixed: {menu_info}")
        self.assertLessEqual(menu_info["width"], 280, f"Result strip menu must be compact (<= 280px): {menu_info}")
        self.page.keyboard.press("Escape")

        # The palette row switches to a Classic palette with swatches, and back to the concept's
        row = sf.locator(".sp-sidebar button.ppal-btn:not(.sp-from)")
        before = row.inner_text()
        row.click()
        sf.locator('.ppal .ppal-li[data-key^="classic:"]').first.click()
        self.wait_until(
            lambda: row.locator(".ppal-sws i").count() >= 2,
            10,
            "Picked palette shows its swatches",
        )
        sf.locator('.ppal .ppal-li[data-key="inherited"]').click()
        self.wait_until(lambda: row.inner_text() == before, 10, "Palette back to the concept's")
        self.page.keyboard.press("Escape")
        self.assertEqual(sf.locator(".ppal").count(), 0)

        # Inpaint: the card redraws the painted area of the picked sprite, with the brush and the one set of words in it
        sf.locator('.xs-tool[data-tool="inpaint"]').click()
        self.wait_until(lambda: sf.locator(".picture-mask").count() == 1, 10, "the brush is in hand")
        self.assertEqual(sf.locator(".ps-inpaint-panel").count(), 0)
        self.assertTrue(sf.locator('.sp-sidebar .stage-card', has_text="Slash").locator('button', has_text="Painted Area").evaluate("b => b.classList.contains('active')"))
        self.assertTrue(sf.locator(".stage-action", has_text="Generate").is_disabled(), "nothing is painted yet")
        mask_btn = sf.locator('.sp-sidebar button[title="Show or hide mask overlay"]')
        self.assertTrue(mask_btn.is_visible())
        self.assertTrue(mask_btn.evaluate("el => el.classList.contains('active')"))
        mask_btn.click()
        self.assertEqual(sf.evaluate("document.querySelector('.picture-mask .ps-pixel-brush')?.style.opacity"), "0")
        mask_btn.click()
        self.assertEqual(sf.evaluate("document.querySelector('.picture-mask .ps-pixel-brush')?.style.opacity"), "1")
        self.page.screenshot(path=str(folder / "sprites-inpaint-1366x768.png"))
        sf.locator('.xs-tool[data-tool="inpaint"]').click()
        self.wait_until(lambda: sf.locator(".picture-mask").count() == 0, 10, "Inpaint again puts the brush down")
        self.assertTrue(sf.locator(".sp-sidebar .stage-card", has_text="New Sprite").is_visible())

    def test_undo_of_base_source_change_redraws_the_old_base(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        self.open_tab(sf, "Outfits")
        self.wait_until(lambda: self._outfit(sf), 10, "Outfit drawn over its base")
        before = self._outfit(sf)

        api("/api/plugins/sprite/sources/upload", {"image_b64": _solid_b64((0, 0, 255))})
        sf.locator(".sp-from").click()
        sf.locator('.sp-sources[aria-label="Uploads"] .xs-pk').click()
        self.wait_until(
            lambda: self._outfit(sf) not in ("", before),
            10,
            "Base shows the chosen source",
        )

        sf.get_by_role("button", name="Undo").click()
        self.wait_until(
            lambda: self._outfit(sf) == before,
            10,
            "Undo brings the previous base back",
        )

    def _outfit(self, sf):
        return sf.evaluate("""() => {
            const img = document.querySelector('.xs-frame > img:not(.xs-cmp-img)');
            if (!img?.naturalWidth || !img.complete || img.src !== document.querySelector('.sp-group.sel img')?.src) return '';
            const canvas = document.createElement('canvas');
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
            canvas.getContext('2d').drawImage(img, 0, 0);
            return canvas.toDataURL();
        }""")

    def _picture(self, sf):
        """The picked result's picture: a saved one's blob, or what the page draws from its parts."""
        return sf.evaluate("document.querySelector('.xs-frame > img:not(.xs-cmp-img):not([hidden])')?.getAttribute('src') || ''")

    def _scene_frame(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        self.open_tab(sf, "Scenes")
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 1, 10, "Scene tile")
        self.wait_until(lambda: self._picture(sf), 10, "Scene drawn")
        return sf

    def _scale(self, sf):
        """Screen pixels per pixel of the shown picture, or of the canvas a tool lays over it."""
        return round(sf.evaluate("""() => {
            const el = document.querySelector('.pixel-paint-canvas') || document.querySelector('.xs-frame > img');
            const r = el.getBoundingClientRect();
            return Math.min(r.width / (el.naturalWidth || el.width), r.height / (el.naturalHeight || el.height));
        }"""), 2)

    def _drag_on(self, sf, selector):
        self.wait_until(lambda: sf.locator(selector).count() == 1, 10, f"{selector} mounted")
        box = sf.locator(selector).bounding_box()
        x, y = box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.5
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x + 12, y + 4, steps=4)
        self.page.mouse.up()

    def test_undo_brings_a_deleted_scene_back(self):
        sf = self._scene_frame()
        undo = sf.get_by_role("button", name="Undo")
        self.assertTrue(undo.is_disabled(), "nothing to undo yet")
        self.page.keyboard.press("Delete")
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 0, 10, "the scene is gone")
        self.wait_until(undo.is_enabled, 10, "Undo can take the delete back")
        undo.click()
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 1, 10, "the scene is back")

    def test_restore_preserves_transparent_margin(self):
        sf = self._scene_frame()
        sf.click('.xs-tool[data-tool="cut"]')
        sf.click('.xs-opts [data-cut-tool="restore"]')
        canvas = sf.locator(".cutout-edit-canvas")
        box = canvas.bounding_box()
        canvas.click(position={"x": box["width"] / 4, "y": box["height"] / 4})
        self.assertEqual(canvas.evaluate("e => e.getContext('2d').getImageData(e.width/4, e.height/4, 1, 1).data[3]"), 0)

    def test_undo_group_delete_after_discard(self):
        sf = self._scene_frame()
        sf.click('.xs-tool[data-tool="cut"]')
        sf.click('.xs-opts [data-cut-tool="erase"]')
        self._drag_on(sf, ".cutout-edit-canvas")
        sf.get_by_text("Discard", exact=True).click()
        self.page.keyboard.press("Escape")
        # a menu opened while the page's own step runs follows it when the step ends
        sf.evaluate("setBusy(true)")
        sf.click(".sp-group.sel button")
        self.assertTrue(sf.get_by_text("Duplicate", exact=True).is_disabled())
        sf.evaluate("setBusy(false)")
        self.wait_until(lambda: sf.get_by_text("Duplicate", exact=True).is_enabled(), 5, "Duplicate follows the step's end")
        sf.get_by_text("Duplicate", exact=True).click()
        sf.locator(".sp-group input").fill("Blue")
        self.page.keyboard.press("Enter")
        sf.locator(".sp-group.sel", has_text="Blue").locator("button").click()
        sf.get_by_text("Delete", exact=True).click()
        blue = sf.locator(".sp-group", has_text="Blue")
        blue.wait_for(state="detached")
        sf.get_by_role("button", name="Undo").click()
        blue.wait_for()
        self.assertEqual(sf.locator(".edit-pending").inner_text(), "No changes")

    def test_paint_stroke_keeps_the_zoom(self):
        sf = self._scene_frame()
        sf.locator('.xs-toggles button[data-v="2x"]').click()
        self.wait_until(lambda: self._scale(sf) == 2, 10, "Zoomed to 2x")
        sf.locator('.xs-tool[data-tool="paint"]').click()
        zoom = sf.locator('.xs-toggles button[data-v="2x"]')
        x = zoom.bounding_box()["x"]
        self._drag_on(sf, ".pixel-paint-canvas")
        self.wait_until(
            lambda: sf.evaluate("document.querySelector('.edit-commit .edit-pending')?.textContent === '1 change'"),
            10,
            "Paint stroke pending",
        )
        self.page.wait_for_timeout(500)  # the page redraws once the edit is queued
        self.assertEqual(self._scale(sf), 2, "A paint stroke keeps the zoom")
        self.assertAlmostEqual(zoom.bounding_box()["x"], x, places=0)

    def test_cut_out_undo_takes_back_the_stroke_not_the_project(self):
        sf = self._scene_frame()
        pending = "document.querySelector('.edit-commit .edit-pending')?.textContent"
        sf.locator('.xs-tool[data-tool="cut"]').click()
        sf.locator('.xs-opts [data-cut-tool="erase"]').click()
        self._drag_on(sf, ".cutout-edit-canvas")
        self.wait_until(lambda: sf.evaluate(pending) == "1 change", 10, "Cut Out stroke pending")
        self.page.keyboard.press("Control+z")
        self.wait_until(lambda: sf.evaluate(pending) == "No changes", 10, "Ctrl+Z took the stroke back")
        self.assertEqual(sf.locator(".xs-tile").count(), 1, "Ctrl+Z left the project alone")
        self.page.keyboard.press("Control+y")
        self.wait_until(lambda: sf.evaluate(pending) == "1 change", 10, "Ctrl+Y brought the stroke back")

    def test_keys_and_view_buttons_follow_the_screen(self):
        sf = self._scene_frame()
        sf.locator(".xs-galh b").click()  # focus in the page, off the results strip
        self.page.keyboard.press("Escape")
        self.wait_until(lambda: not self._picture(sf), 10, "Esc cleared the picked result")
        sf.locator(".xs-galh b").click()
        self.page.keyboard.press("ArrowRight")
        self.wait_until(lambda: self._picture(sf), 10, "An arrow key picked a result")
        sf.locator('.xs-toggles button[data-v="2x"]').click()
        active = "[...document.querySelectorAll('.xs-toggles .xs-seg .hud-btn.active')].map(b => b.dataset.v)"
        self.wait_until(lambda: sf.evaluate(active) == ["2x"], 10, "2x is the active view button")

class SpriteLooks(E2ETest):
    viewport = {"width": 1366, "height": 768}
    sprites_frame = UnifiedSpritesWorkbench.sprites_frame
    open_tab = UnifiedSpritesWorkbench.open_tab

    def prepare(self):
        self.worker = stand_in_engine(self, "anima", "anima_adapters", "anima_ref", "anima_snapref")
        api("/projects/create", {"kind": "character"})
        UnifiedSpritesWorkbench.prepare(self)

    def test_palette_outline_and_style_change_the_picked_picture_only(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        count = sf.locator(".edit-pending")
        history = sf.locator(".edit-history button")
        outline = sf.locator(".xs-rail [data-tool='outline']")

        def pending(n, what):
            text = {0: "No changes", 1: "1 change"}.get(n, f"{n} changes")
            self.wait_until(lambda: count.text_content() == text and not sf.evaluate("uiState.busy"), 30, what)

        def saved():
            groups = api("/api/plugins/sprite/state")["groups"]
            return {it["label"]: http(Suite.engine.base, it["url"]).body for g in groups for it in g["items"]}

        def apply():
            sf.locator(".xs-apply").click()
            pending(0, "applied")

        # a piece of an outfit: its own palette and style, and no outline of its own
        self.open_tab(sf, "Outfits")
        sf.locator(".xs-tile", has_text="Winter Coat").click()
        before = saved()
        self.assertTrue(outline.is_disabled())
        sf.locator(".xs-rail [data-tool='palette']").click()
        sf.locator(".ppal-li", has_text="Sweetie 16").first.click()
        pending(0, "picking a palette waits for Preview")
        self.assertFalse(self.worker.requests("/anima/generate"))
        preview = sf.locator(".ppal .style-actions button", has_text="Preview")
        drawn = Image.new("RGBA", (1024, 1024), "red")
        self.worker.queue("/anima/generate", image=drawn)
        preview.click()
        pending(1, "the palette waits")
        request = self.worker.requests("/anima/generate")[-1]
        self.assertTrue(request["noise_mask_path"])
        palette = set(sf.evaluate("ppalColors(ppalCurrent())"))
        self.assertTrue(palette)
        self.assertEqual({"#%02x%02x%02x" % tuple(color) for color in request["papify"]["palette_rgb"]}, palette)
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/sprite-palette-1366x768.png")
        history.nth(0).click()
        pending(0, "undo")
        self.assertFalse(preview.is_enabled())
        history.nth(1).click()
        pending(1, "redo")
        sf.locator(".edit-commit button", has_text="Discard").click()
        pending(0, "discarded")
        self.assertEqual(saved(), before)
        sf.locator(".ppal-li", has_text="Sweetie 16").first.click()
        self.worker.queue("/anima/generate", image=drawn)
        preview.click()
        pending(1, "the palette waits again")
        apply()
        recolored = saved()
        self.assertEqual([name for name in before if before[name] != recolored[name]], ["Winter Coat"])

        sf.locator(".xs-rail [data-tool='style']").click()
        sf.locator('.style-panel .ssl-row[data-slider="realistic|toy"] input').evaluate(
            "el => { el.value = '1.5'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
        self.worker.queue("/anima/generate", image=Image.linear_gradient("L").resize((1024, 1024)).convert("RGBA"))
        sf.locator(".style-panel [data-style='preview']").click()
        pending(1, "the restyle waits")
        self.assertTrue(self.worker.requests("/anima/generate")[-1].get("noise_mask_path"), "only the piece is drawn again")
        self.assertEqual(self.worker.requests("/anima/generate")[-1]["papify"]["palette_rgb"], request["papify"]["palette_rgb"])
        history.nth(0).click()
        pending(0, "undo takes the restyle back")
        history.nth(1).click()
        pending(1, "redo")
        apply()
        restyled = saved()
        self.assertEqual([name for name in before if recolored[name] != restyled[name]], ["Winter Coat"])

        # a picture of its own, with its edge outlined
        self.open_tab(sf, "Portraits")
        self.wait_until(outline.is_enabled, 10, "the portrait has an edge")
        outline.click()
        sf.locator(".outline-bar button", has_text="Outer").click()
        pending(1, "the outline waits")
        apply()
        outlined = saved()
        self.assertEqual([name for name in before if restyled[name] != outlined[name]], ["Happy"])


    def test_sprite_pixel_art_follows_concept_until_edited(self):
        api("/projects/create", {"kind": "character"})
        ws_concept()
        self.worker.queue("/anima/generate", image=Image.open(fixture("concept.png")).convert("RGBA"))
        api("/api/plugins/concept/concept/generate", {"seed": 46, "lora_file": "loras/pixel_art.safetensors"})
        self.click_mode("sprites")
        sf = self.sprites_frame()
        pixel = sf.get_by_label("Pixel Art", exact=True)
        concepts = sf.locator('.sp-sources[aria-label="Concepts"] .xs-pk')

        def choose(label):
            concepts.filter(has_text=label).click()
            self.wait_until(lambda: label in sf.locator(".sp-from").inner_text(), 10, "From changed")

        self.page.locator(".toast").first.wait_for(state="hidden")
        for tab in ("Portraits", "Outfits", "Scenes", "Sprites"):
            self.open_tab(sf, tab)
            for label, expected in (("Concept 1", False), ("Concept 2", True)):
                sf.locator(".sp-from").click()
                choose(label)
                self.assertEqual(pixel.is_checked(), expected, tab)
                sf.locator(".ppal-head button[aria-label='Close']").click()
                sf.locator(".sp-checks").evaluate("el => el.scrollIntoView({block: 'end', behavior: 'instant'})")
                style = "pixel" if expected else "smooth"
                self.page.screenshot(path=f"{ARTIFACTS_DIR}/{tab.lower()}-{style}.png")
        pixel.uncheck()
        sf.locator(".sp-from").click()
        choose("Concept 1")
        choose("Concept 2")
        self.assertFalse(pixel.is_checked())

    def _pending_piece(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        self.open_tab(sf, "Outfits")
        generate = sf.locator(".stage-action.primary")
        self.assertEqual(sf.locator(".xs-tile.sel").inner_text().strip(), "New Piece")
        self.assertEqual(generate.count(), 0)
        UnifiedSpritesWorkbench._drag_on(self, sf, ".picture-mask .ps-pixel-brush")
        self.wait_until(lambda: generate.count() == 1, 10, "a painted area can be generated")
        # another tool takes the brush's place; Generate takes the brush up again
        self.page.keyboard.press("Escape")
        sf.locator('textarea[data-field="Describe"]').fill("red scarf")
        self.worker.queue("/anima/generate", image=Image.new("RGBA", (1024, 1024), (200, 20, 20, 255)))
        generate.click()
        self.wait_until(lambda: sf.locator(".edit-pending").text_content() == "1 change", 30, "the piece waits for Apply")
        self.assertIn("red scarf", self.worker.requests("/anima/generate")[-1]["prompt"])
        self.assertTrue(sf.locator(".stage-action", has_text="Reroll").is_visible())
        return sf

    def test_cut_out_underneath(self):
        sf = self._pending_piece()
        sf.locator('.xs-tool[data-tool="cut"]').click()
        canvas = sf.locator(".cutout-edit-canvas")
        canvas.wait_for()

        def check_alpha(expected):
            alpha = """img => {
                if (img instanceof HTMLCanvasElement)
                    return img.getContext('2d').getImageData(img.width / 4, img.height / 4, 1, 1).data[3];
                if (!img.complete || !img.naturalWidth) return;
                const ctx = document.createElement('canvas').getContext('2d');
                ctx.drawImage(img, -img.naturalWidth / 4, -img.naturalHeight / 4);
                return ctx.getImageData(0, 0, 1, 1).data[3];
            }"""
            stage = sf.locator(".xs-frame > .cutout-edit-canvas, .xs-frame:not(.is-cutout-open) > img:not(.xs-cmp-img)")
            self.wait_until(lambda: stage.evaluate(alpha) == expected, 20, f"outfit alpha {expected}")

        box = canvas.bounding_box()
        point = {"x": box["width"] / 4, "y": box["height"] / 4}
        check_alpha(255)
        sf.get_by_role("button", name="Underneath").click()
        self.assertTrue(sf.locator('[data-cut-tool="erase_background"]').is_disabled())
        canvas.click(position=point)
        check_alpha(0)
        self.wait_until(lambda: sf.locator(".edit-pending").text_content() == "2 changes", 10, "mask stroke")
        sf.locator(".xs-apply").click()
        piece = sf.locator(".xs-tile", has_text="red scarf")
        piece.wait_for()
        piece.click()
        check_alpha(0)
        eye = piece.locator(".xs-tb-corner")
        eye.click()
        check_alpha(255)
        eye.click()
        check_alpha(0)
        self.page.keyboard.press("Control+z")
        check_alpha(255)
        self.page.keyboard.press("Control+z")
        check_alpha(0)
        sf.locator('.xs-tool[data-tool="cut"]').click()
        sf.get_by_role("button", name="Underneath").click()
        sf.locator('[data-cut-tool="restore"]').click()
        canvas.click(position=point)
        check_alpha(255)
        self.page.keyboard.press("Control+z")
        check_alpha(0)

    def test_outfit_seed_dice(self):
        sf = self._pending_piece()
        seed = self.worker.requests("/anima/generate")[-1]["seed"]
        field = sf.locator("#sp-seed")
        self.assertEqual(field.input_value(), str(seed))
        sf.get_by_role("button", name="New Seed").click()
        self.assertNotEqual(field.input_value(), str(seed))
        self.assertTrue(sf.locator(".stage-action", has_text="Generate").is_visible())
        field.fill(str(seed))
        field.blur()
        sf.locator(".xs-tile", has_text="Winter Coat").click()
        sf.locator(".xs-tile.sel", has_text="Winter Coat").wait_for()
        UnifiedSpritesWorkbench._drag_on(self, sf, ".picture-mask .ps-pixel-brush")
        self.assertEqual(sf.locator("#sp-seed").input_value(), str(seed))
        self.worker.queue("/anima/generate", image=Image.new("RGBA", (1024, 1024), "blue"))
        sf.locator(".stage-action", has_text="Generate").click()
        self.wait_until(lambda: len(self.worker.requests("/anima/generate")) == 2, 30, "generate on another piece")
        self.assertEqual(self.worker.requests("/anima/generate")[-1]["seed"], seed)
        self.wait_idle()

    def test_an_outfit_gets_a_painted_piece_named_after_its_words(self):
        sf = self._pending_piece()
        sf.locator('.xs-tool[data-tool="paint"]').click()
        UnifiedSpritesWorkbench._drag_on(self, sf, ".pixel-paint-canvas")
        sf.locator('.xs-tool[data-tool="cut"]').click()
        sf.click('.xs-opts [data-cut-tool="erase"]')
        UnifiedSpritesWorkbench._drag_on(self, sf, ".cutout-edit-canvas")
        self.wait_until(lambda: sf.locator(".edit-pending").text_content() == "3 changes", 10, "piece and both strokes")
        sf.locator(".xs-apply").click()
        self.wait_until(lambda: sf.locator(".xs-tile", has_text="red scarf").count() == 1, 20, "the piece is in the outfit")
        self.assertEqual(sf.locator(".xs-tile").count(), 4, "New Piece and three pieces")

        # Duplicate the outfit, then copy a piece of the first one to it, and delete it again
        rows = sf.locator(".sp-group")
        rows.first.locator("[aria-haspopup=menu]").click()
        sf.locator(".xs-tmenu-item", has_text="Duplicate").click()
        self.wait_until(lambda: sf.locator(".sp-group input").count() == 1, 10, "the copy's name is being typed")
        self.page.keyboard.press("Enter")
        self.assertEqual(sf.locator(".xs-tile").count(), 4)
        rows.first.click()
        sf.locator(".xs-tile", has_text="red scarf").click()
        sf.locator(".xs-tile.sel .xs-tb-menu").click()
        sf.locator(".xs-tmenu-item", has_text="Copy to").click()
        sf.locator(".xs-tmenu-item", has_text="Outfit 2").click()
        self.wait_until(lambda: rows.nth(1).locator(".sp-count").text_content() == "4", 10, "the piece is in the other outfit too")
        rows.nth(1).click()
        rows.nth(1).locator("[aria-haspopup=menu]").click()
        sf.locator(".xs-tmenu-item", has_text="Delete").click()
        self.wait_until(lambda: rows.count() == 1 and rows.first.evaluate("el => el.classList.contains('sel')"), 10, "the first outfit is open again")

    def test_sprite_keep_edits(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        sf.get_by_label("Pixel Art", exact=True).check()
        sf.locator('textarea[data-field="Describe"]').fill("hero")
        self.worker.queue("/anima/generate", image=Image.open(fixture("concept.png")).convert("RGBA"))
        sf.locator(".stage-action", has_text="Generate").click()
        sf.locator(".xs-tile", has_text="Sprite 1").first.wait_for(timeout=30000)
        original = self.worker.requests("/anima/generate")[-1]

        def sprite():
            return next(g for g in api("/api/plugins/sprite/state")["groups"] if g["mode"] == "sprites")["items"][0]

        api("/api/plugins/sprite/apply-edits", {"item_id": sprite()["id"], "paint_b64": _fixture_b64()})
        self.reload_app()
        self.click_mode("sprites")
        sf = self.sprites_frame()
        sf.locator(".xs-rail [data-tool='style']").click()
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/sprite-style-on.png")
        keep = sf.locator(".style-panel label:has-text('Keep edits') input")
        self.assertTrue(keep.is_checked())
        self.assertTrue(sf.locator(".style-panel .ssl-single").is_visible())
        keep.click()
        self.assertFalse(sf.locator(".style-panel .ssl-single").is_visible())
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/sprite-style-off.png")
        keep.click()
        self.page.keyboard.press("Escape")
        with self.page.expect_file_chooser() as upload:
            sf.locator("[title='Add a picture of your own as a result']").click()
        upload.value.set_files(fixture("concept.png"))
        tiles = sf.locator(".xs-tile")
        self.wait_until(lambda: tiles.count() == 2, 10, "second sprite added")
        self.page.keyboard.press("Delete")
        self.wait_until(lambda: tiles.count() == 1, 10, "second sprite deleted")
        sf.evaluate("""seed => ps.call("sprite.group_settings", {group_id: "sprites", settings: {seed}})""", original["seed"])
        sf.get_by_role("button", name="Undo").click()
        self.wait_until(lambda: tiles.count() == 2, 10, "one Undo restores the deleted sprite")
        self.assertEqual(next(g for g in api("/api/plugins/sprite/state")["groups"] if g["id"] == "sprites")["settings"]["seed"], original["seed"])
        sf.locator(".xs-rail [data-tool='style']").click()
        keep.click()
        sf.locator("#restyle-outline-tag button", has_text="Black").click()
        self.worker.queue("/anima/generate", image=Image.open(fixture("concept.png")).convert("RGBA"))
        sf.locator(".style-panel [data-style='preview']").click()
        self.wait_until(lambda: sf.locator(".edit-pending").text_content() == "1 change", 30, "seed preview")
        sent = self.worker.requests("/anima/generate")[-1]
        self.assertEqual(sent["seed"], original["seed"])
        self.assertIn("black outline", sent["prompt"])
        self.assertFalse(sent.get("init_image_path"))
        sf.locator(".xs-apply").click()
        self.wait_until(lambda: not sprite()["edited_pixels"], 10, "redraw replaces the edit")
        history = sf.locator(".edit-history button")
        history.first.click()
        self.wait_until(lambda: sprite()["edited_pixels"], 10, "undo restores the edit")
        history.last.click()
        self.wait_until(lambda: not sprite()["edited_pixels"], 10, "redo restores the redraw")

    def test_a_picture_is_made_again_with_its_settings(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        describe = sf.locator('textarea[data-field="Describe"]')
        auto, avoid = sf.locator("#sp-auto-tags"), sf.locator("#sp-auto-avoid")
        generate = sf.locator(".stage-action", has_text="Generate")

        def make():
            count = sf.locator(".xs-tile").count()
            self.worker.queue("/anima/generate", image=Image.new("RGBA", (1024, 1024), (200, 20, 20, 255)))
            generate.click()
            self.wait_until(lambda: sf.locator(".xs-tile").count() == count + 1, 30, "the sprite is made")
            return self.worker.requests("/anima/generate")[-1]

        pixel = sf.get_by_label("Pixel Art", exact=True)
        pixel.check()
        describe.fill("sword")
        sf.locator(".sp-checks label", has_text="Pixel Art").locator("input").check()
        sf.locator(".sp-more summary").click()
        self.wait_until(lambda: "pixel art" in auto.input_value(), 10, "the tags the settings add")
        self.assertIn("sticker border", avoid.input_value())
        pixel.uncheck()
        self.wait_until(lambda: "pixel art" not in auto.input_value(), 10, "they follow the settings")
        pixel.check()
        auto.fill("green background")
        sent = make()
        self.assertTrue(sent["prompt"].startswith("green background, "), sent["prompt"])
        self.assertNotIn("grey background", sent["prompt"])
        self.assertIn("sticker border", sent["negative"])

        sf.locator("#btn-reset-sp-auto-tags").click()
        self.wait_until(lambda: "grey background" in auto.input_value(), 10, "reset: the settings' tags again")
        pixel.uncheck()
        describe.fill("potion")
        sf.get_by_role("button", name="New Seed").click()
        sf.locator(".xs-tile.sel .xs-tb-menu").click()
        sf.locator(".xs-tmenu-item", has_text="Use its settings").click()
        self.wait_until(lambda: describe.input_value() == "sword" and auto.input_value() == "green background", 10, "the card holds what it was made with")
        self.assertTrue(pixel.is_checked())
        self.assertEqual(sf.locator("#sp-seed").input_value(), str(sent["seed"]))
        sf.locator(".xs-tile.sel .xs-tb-menu").click()
        sf.locator(".xs-tmenu-item", has_text="Reuse Its Seed").click()
        again = make()
        self.assertEqual([again[k] for k in ("prompt", "negative", "seed")], [sent[k] for k in ("prompt", "negative", "seed")])

    def test_a_portrait_is_made_from_an_outfit(self):
        self.click_mode("sprites")
        sf = self.sprites_frame()
        pending = sf.locator(".edit-pending")
        outfits = lambda: next(g for g in api("/api/plugins/sprite/state")["groups"] if g["mode"] == "layers")

        # The outline goes around the whole outfit and is a setting of it
        self.open_tab(sf, "Outfits")
        sf.locator(".xs-tile", has_text="Travel Hat").click()
        sf.locator(".xs-tile.sel .xs-tb-corner").click()  # it covers everything
        self.wait_until(lambda: sf.locator(".xs-tile.off").count() == 1, 10, "the hat is off")
        pieces = [it["url"] for it in outfits()["items"]]
        outline = sf.locator(".xs-rail [data-tool='outline']")
        self.wait_until(outline.is_enabled, 10, "the outfit has an edge")
        outline.click()
        sf.locator(".outline-bar button", has_text="Outer").click()
        self.wait_until(lambda: pending.text_content() == "1 change", 10, "the outline waits")
        sf.locator(".xs-apply").click()
        self.wait_until(lambda: pending.text_content() == "No changes" and outfits()["settings"]["outline"], 20, "the outline is saved")
        self.assertEqual([it["url"] for it in outfits()["items"]], pieces, "the pieces stay clean")

        # From: the outfit, with words of the group's own
        self.open_tab(sf, "Portraits")
        sf.locator(".sp-from").click()
        sf.locator(".sp-sources .xs-pk", has_text="Outfit 1").click()
        self.wait_until(lambda: "Outfit 1" in sf.locator(".sp-from").inner_text(), 10, "made from the outfit")
        self.page.keyboard.press("Escape")
        self.assertEqual(sf.locator(".sp-sources").count(), 0)
        box = sf.locator('textarea[data-field="Base prompt"]')
        own = box.input_value()
        group = next(g for g in api("/api/plugins/sprite/state")["groups"] if g["mode"] == "portraits")
        box.fill("1girl, coat")
        # the page refreshes while the words are typed
        api(f"/api/plugins/sprite/groups/{group['id']}", {"name": "Studies"})
        self.wait_until(lambda: "Studies" in sf.locator("body").inner_text(), 10, "refreshed while typing")
        self.assertEqual(box.input_value(), "1girl, coat")
        # and while they are being saved
        box.fill("1girl, winter coat")
        held = []
        self.page.route("**/api/plugins/sprite/groups/*/settings", lambda route: held.append(route))
        box.blur()
        self.wait_until(lambda: held, 10, "the words are sent")
        with self.page.expect_response("**/api/plugins/sprite/state*"):
            api(f"/api/plugins/sprite/groups/{group['id']}", {"name": "Portrait studies"})
        self.wait_until(lambda: "Portrait studies" in sf.locator("body").inner_text(), 10, "refreshed")
        self.assertEqual(box.input_value(), "1girl, winter coat")
        held[0].continue_()
        self.page.unroute("**/api/plugins/sprite/groups/*/settings")
        for chip in ("Neutral", "Happy", "Angry"):
            sf.locator(".sp-expr-grid button", has_text=chip).click()
        self.worker.queue("/anima/generate", image=Image.new("RGBA", (1024, 1024), (200, 20, 20, 255)))
        sf.locator(".stage-action", has_text="Generate").click()
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 2, 30, "the portrait is made")
        self.wait_idle()
        sf.locator(".stage-action", has_text="Reroll").wait_for()
        self.assertIn("1girl, winter coat, sad", self.worker.requests("/anima/generate")[-1]["prompt"])
        seed = sf.locator("#sp-seed").input_value()
        self.assertEqual(int(seed), self.worker.requests("/anima/generate")[-1]["seed"])
        self.worker.queue("/anima/generate", image=Image.new("RGBA", (1024, 1024), "blue"))
        sf.locator(".stage-action", has_text="Reroll").click()
        self.wait_until(lambda: sf.locator(".xs-tile").count() == 3, 30, "rerolled")
        rolled = sf.locator("#sp-seed").input_value()
        self.assertNotEqual(rolled, seed)
        self.assertEqual(int(rolled), self.worker.requests("/anima/generate")[-1]["seed"])
        saved = next(g for g in api("/api/plugins/sprite/state")["groups"] if g["id"] == group["id"])
        self.assertEqual(saved["settings"]["seed"], int(rolled))
        sf.locator(".sp-expr-grid button", has_text="Happy").click()
        self.assertTrue(sf.locator(".stage-action", has_text="Generate").is_visible())
        self.assertEqual(sf.locator("#sp-seed").input_value(), rolled)
        self.open_tab(sf, "Scenes")
        self.assertEqual(box.input_value(), own)
        self.open_tab(sf, "Portraits")
        self.assertEqual(box.input_value(), "1girl, winter coat")
        sf.locator('[data-action="reset-base-prompt"]').click()
        self.assertEqual(box.input_value(), own)

        # Without the outfit, From is the main concept again
        api("/api/plugins/sprite/groups", {"name": "Spare", "mode": "layers"})
        http(Suite.base(), f"/api/plugins/sprite/groups/{outfits()['id']}", method="DELETE")
        self.reload_app()
        self.click_mode("sprites")
        sf = self.sprites_frame()
        self.open_tab(sf, "Portraits")
        self.wait_until(lambda: "Concept" in sf.locator(".sp-from").inner_text(), 10, "made from the main concept")


class ModularWorkflowModes(E2ETest):
    dev = True
    viewport = {"width": 1366, "height": 768}

    WORKFLOW_PLUGINS = ("concept", "sprite", "lowpoly")
    FORK_NAME = "custom-sprites"

    def prepare(self):
        ws_concept()

    def _set_enabled(self, name, enabled):
        route = "/api/lite/plugins/enable" if enabled else "/api/lite/plugins/disable"
        r = http(Suite.base(), route, body={"name": name})
        assert r.status == 200, (name, enabled, r.status, r.body[:300])

    def after_page(self):
        http(Suite.base(), "/api/lite/plugins/disable", body={"name": self.FORK_NAME})
        fork_dir = Suite.path("data", "plugins-dev", self.FORK_NAME)
        if os.path.isdir(fork_dir):
            shutil.rmtree(fork_dir, ignore_errors=True)
        for name in self.WORKFLOW_PLUGINS:
            http(Suite.base(), "/api/lite/plugins/enable", body={"name": name})
        http(Suite.base(), "/api/lite/plugins/reload", body={})

    def test_all_four_modular_workflow_combinations_and_fork(self):
        # 1. All 3 ON: [Concept] [Sprites] [3D]
        self.assertFalse(self.page.is_visible("#mode-tab-more"))
        self.assertEqual(_primary_modes(self), ["concept", "sprites", "3d"])
        self.assertFalse(self.js("() => { const e = document.getElementById('shell-empty-state'); return !!e && !e.hidden; }"))
        self.wait_until(
            lambda: self.gallery_frame("concept").evaluate("Array.from(document.images).every(i => !i.getAttribute('src') || i.complete)"),
            10,
            "Concept preview ready for overview shot",
        )
        folder = Path(ARTIFACTS_DIR) / "modular-modes"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / "all-3-on-1366x768.png"))
        overview_shot = os.environ.get("POLYSPRITE_OVERVIEW_SHOT", "").strip()
        if overview_shot:
            os.makedirs(os.path.dirname(overview_shot), exist_ok=True)
            self.page.screenshot(path=overview_shot)

        # 2. 2D-only: lowpoly disabled -> [Concept] [Sprites]
        # Disabling a currently-mounted plugin via raw HTTP can race with its open frame's SSE refresh before reload_app().
        # A request that is already under way then gets 404, or 503 "... was turned off".
        self.allow_console(r"status of (404|503)|was turned off")
        self.allow_engine_error(r" 503 .*was turned off")
        self._set_enabled("lowpoly", False)
        self.reload_app()
        self.assertEqual(_primary_modes(self), ["concept", "sprites"])
        self.assertEqual(self.page.locator("#mode-tab-3d").count(), 0)
        self.click_mode("sprites")
        self.wait_js("uiState.activeMode === 'sprites'", 10, "Sprites active in 2D-only mode")
        self.wait_until(
            lambda: self.screen_frame("sprites").locator(".sp-group").count() >= 1,
            15,
            "Sprites loaded in 2D-only mode",
        )
        self.page.screenshot(path=str(folder / "2d-only-1366x768.png"))

        # 3. 3D-only: concept + sprite disabled, lowpoly enabled -> [3D]
        self._set_enabled("lowpoly", True)
        self._set_enabled("concept", False)
        self._set_enabled("sprite", False)
        self.reload_app()
        self.assertEqual(_primary_modes(self), ["3d"])
        self.assertEqual(self.page.locator("#mode-tab-concept").count(), 0)
        self.assertEqual(self.page.locator("#mode-tab-sprites").count(), 0)
        self.wait_js("uiState.activeMode === '3d'", 10, "3D active in 3D-only mode")
        self.wait_editor("typeof uiState !== 'undefined' && Boolean(uiState.autoFoldKey)", 20, "3D editor ready in 3D-only mode")
        self.page.screenshot(path=str(folder / "3d-only-1366x768.png"))

        # 4. Blank-slate: all workflow plugins disabled -> #shell-empty-state renders cleanly, then plugin.fork creates & loads custom workflow
        self._set_enabled("lowpoly", False)
        self.reload_app()
        self.assertEqual(_primary_modes(self), [])
        self.wait_js(
            "() => { const e = document.getElementById('shell-empty-state'); return !!e && !e.hidden; }",
            10,
            "#shell-empty-state visible",
        )
        empty_text = self.page.locator("#shell-empty-state").inner_text()
        self.assertIn("No workflows enabled", empty_text)
        self.assertTrue(self.page.locator("#btn-empty-open-plugins").is_visible())
        self.page.screenshot(path=str(folder / "blank-slate-1366x768.png"))

        # Fork a custom workflow plugin from blank slate via plugin.fork (/api/lite/plugins/dev/fork)
        fork_res = http(
            Suite.base(),
            "/api/lite/plugins/dev/fork",
            body={"name": "sprite", "new_name": self.FORK_NAME, "title": "Custom Sprites", "enable": True},
        )
        self.assertEqual(fork_res.status, 200, fork_res.body[:400])
        payload = fork_res.json()
        self.assertTrue(payload.get("ok"), payload)
        self.assertEqual(payload.get("name"), self.FORK_NAME)
        self.assertTrue(payload.get("enabled"), payload)
        self.assertTrue(payload.get("reloaded"), payload)

        # Reload: custom forked workflow plugin is live and replaces the blank-slate empty state
        self.reload_app()
        self.assertTrue(
            self.js("() => { const e = document.getElementById('shell-empty-state'); return !e || e.hidden; }"),
            "Empty state hides once custom forked workflow is enabled",
        )
        modes_after_fork = _primary_modes(self)
        self.assertTrue(len(modes_after_fork) >= 1, f"Expected a primary tab from forked plugin: {modes_after_fork}")
        self.page.screenshot(path=str(folder / "forked-workflow-1366x768.png"))
