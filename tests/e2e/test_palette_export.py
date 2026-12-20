"""Size & Shading (material ramps and tones, preview, Apply, Undo), the project palette panel, and Export (zip in
exports with a unique name, out-of-date parts warning, Show in Folder route)."""

import json
import os
import re
import shutil

from harness import ARTIFACTS_DIR, E2ETest, Suite, api, known_bug, ws_concept, ws_import, ws_open, ws_rig, ws_save


def baked_project(name):
    """A saved project whose outfit looks baked, without the GPU: the imported, textured low-poly
    mesh doubles as the raw bake and the final mesh, and a PICO-8 project palette (Size & Shading lists
    materials only for a limited palette: new projects start with No limit)."""
    ws_import()
    ws_save(name)
    variant = Suite.path("projects", name, "variants", "default", "lowpoly")
    for dst in ("uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
        shutil.copy(os.path.join(variant, "base_mesh.glb"), os.path.join(variant, dst))
    shade_texture(os.path.join(variant, "baked_raw.glb"))
    ws_open(name)
    pico = api("/api/plugins/concept/palette/resolve", {"source": "saved", "origin": {"kind": "classic", "id": "pico-8-1x"}})
    api("/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {"palette_swap": pico}})


def shade_texture(path):
    """Light to dark inside each checker cell of the fixture's flat colors, so each material has tones."""
    import trimesh
    from PIL import Image
    scene = trimesh.load(path, force="scene")
    for geom in scene.geometry.values():
        mat = geom.visual.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        rgb = img.convert("RGB")
        px = rgb.load()
        cell = max(1, rgb.height // 4)
        for y in range(rgb.height):
            f = 1.0 - 0.6 * (y % cell) / cell
            for x in range(rgb.width):
                px[x, y] = tuple(int(c * f) for c in px[x, y])
        if hasattr(mat, "baseColorTexture"):
            mat.baseColorTexture = rgb
        else:
            mat.image = rgb
    scene.export(path)


class SizeShading(E2ETest):
    """The 3D Size & Shading card: a size previews through texture.preview and waits for Apply; a material
    picked on the card opens the ramps it can take, and its ramp and tones join the one pending entry;
    Apply writes the outfit's tex_cfg and Undo takes it back."""

    def prepare(self):
        baked_project("e2e_shading")

    def _outfit_cfg(self):
        project = api("/state")["project"]
        return project["data"]["variants"][project["active_variant"]]["tex_cfg"]

    def _pending(self):
        return self.editor_js("tshCount()")

    def test_size_material_ramp_tones_apply_and_undo(self):
        self.goto_3d()
        if self.editor_js("document.getElementById('card-colors').classList.contains('is-collapsed')"):
            self.editor.click("#card-colors > .stage-head")
        self.wait_editor("document.querySelectorAll('#tsh-mats .tsh-mat').length > 0", 30, "the Shading materials")
        self.editor.locator("#card-colors").scroll_into_view_if_needed()
        before = self._outfit_cfg()
        self.assertNotEqual(before["tex_size"], 128)
        # Size: previewed at once, one pending entry named after the card, saved only on Apply
        size = self.editor.locator('#tsh-size button[data-v="128"]')
        with self.page.expect_response(lambda r: r.url.endswith("/api/plugins/lowpoly/texture/preview")) as pv:
            size.click()
        self.assertEqual(pv.value.status, 200)
        self.assertEqual(pv.value.json()["tex_cfg"]["tex_size"], 128, "the preview is at the picked size")
        self.assertIn("active", size.get_attribute("class"))
        self.assertFalse(self.editor_js("tsh.cmp.on"), "Changing Size must not auto-enable Compare")
        self.wait_editor("!document.getElementById('btn-save-edits').disabled", 5, "Apply enabled")
        self.editor.click("#edit-pending")
        self.assertEqual(self.editor.locator("#edit-pending-pop .edit-pending-row span").first.text_content(), "Tune")
        self.page.keyboard.press("Escape")
        self.assertEqual(self._outfit_cfg()["tex_size"], before["tex_size"])
        # a material: its ramp choices open; another ramp and a tone count join the same entry
        # the material with the most room for tones
        mats = self.editor_js("tsh.info.materials.map(m => [m.name, m.levels, m.max_levels])")
        mi = max(range(len(mats)), key=lambda i: mats[i][2])
        self.assertGreaterEqual(mats[mi][2], 2, mats)
        self.editor.locator("#tsh-mats .tsh-mat").nth(mi).click()
        self.wait_editor("!!document.querySelector('.tsh-mat.sel + .tsh-exp')", 5, "the ramp choices")
        key = self.editor_js("tsh.info.materials.find(m => m.id === tsh.sel).key")
        # another ramp of the palette with room to step the tones
        target = self.editor_js("""() => [...document.querySelectorAll('.tsh-exp .tsh-ch:not(.sel):not(.off):not(.model)')]
            .find(c => c.querySelectorAll('.tsh-cells i').length >= 2)?.dataset.id""")
        self.assertTrue(target, "a ramp with two tones or more")
        self.editor.click(".tsh-exp .tsh-ch[data-id='%s']" % target)
        self.wait_editor("document.querySelector('.tsh-exp .tsh-ch.sel')?.dataset.id === %s" % json.dumps(target), 5, "the ramp picked")
        n = int(self.editor.locator(".tsh-mat.sel .tsh-n").text_content())
        step = self.editor.locator(".tsh-mat.sel .tsh-step").nth(0 if n > 1 else 1)
        step.click()
        want = n - 1 if n > 1 else n + 1
        self.wait_editor("document.querySelector('.tsh-mat.sel .tsh-n')?.textContent === '%d'" % want, 5, "the tones stepped")
        self.assertEqual(self._pending(), 1, "one pending entry for the card")
        # Escape drops the selection, not the edit
        self.page.keyboard.press("Escape")
        self.wait_editor("!tsh.sel && !document.querySelector('.tsh-exp')", 5, "Esc clears the material")
        self.assertEqual(self._pending(), 1)
        # Apply writes the outfit's Size & Shading
        self.editor.click("#btn-save-edits")
        self.wait_editor("tshCount() === 0", 60, "Apply committed")
        self.wait_idle()
        cfg = self._outfit_cfg()
        self.assertEqual(cfg["tex_size"], 128)
        ramp = self.editor_js("(a) => tshEntryOf(a.key, a.ramps)", {"key": key, "ramps": cfg["shading"]["ramps"]})
        self.assertIsNotNone(ramp, cfg)
        self.assertEqual(ramp["target"]["id"], target)
        self.assertEqual(ramp["levels"], want)
        self.assertIn("active", size.get_attribute("class"))
        # Undo takes the Apply back
        self.editor.click("#btn-edit-undo")
        self.wait_editor("tsh.applied.tex_size !== 128", 60, "Undo of the Apply")
        self.wait_idle()
        self.assertEqual(self._outfit_cfg(), before)
        self.assertNotIn("active", size.get_attribute("class"))


class PalettePanel(E2ETest):
    """Per-asset palette panel: Card 3 Palette swap button opens the docked panel beside the picture;
    the list previews the hovered palette on uploaded concepts and a click makes it pending; Ramps edits it;
    Apply saves it and Undo takes the Apply back."""

    def prepare(self):
        ws_concept()
        ws_save("e2e_paled")

    def _tones(self):
        return self.gallery_frame("concept").evaluate("() => ppalCurrent().ramps.reduce((n, r) => n + r.colors.length, 0)")

    def test_pick_preview_edit_undo_and_apply(self):
        import base64, io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGBA", (16, 16), (90, 140, 220, 255)).save(buf, format="PNG")
        tiny_png = base64.b64encode(buf.getvalue()).decode("ascii")
        previews = []
        def on_style_preview(route):
            body = route.request.post_data_json
            previews.append(body)
            route.fulfill(json={
                "ok": True, "interrupted": False,
                "preview_b64": tiny_png, "image_b64": tiny_png,
                "preview_transparent": True, "already1x": True,
                "width": 4, "height": 4,
                "style_x": body.get("style_x", 0), "style_y": body.get("style_y", 0),
                "restyle_mode": "img2img",
            })
        self.page.route("**/api/plugins/concept/concept/style-preview", on_style_preview)
        concept = self.gallery_frame("concept")
        pending = lambda: concept.locator("#panel-concept .edit-pending").inner_text()
        undo = "#panel-concept .xs-edit button:has-text('Undo')"
        main_id = api("/api/plugins/concept/state")["main_concept_id"]
        self.wait_gallery(f"xsSelected('concept') === '{main_id}'", 5, "the concept picked")
        concept.evaluate("document.activeElement?.blur()")
        self.assertEqual(concept.locator("#ppal-strip").count(), 0, "global top-bar palette strip removed")
        # Open dedicated Palette tool (A) directly (no nested panel inside Style)
        view = concept.locator("#panel-concept .xs-view")
        size = view.bounding_box()
        concept.locator('#panel-concept .xs-rail button[data-tool="palette"]').click()
        concept.wait_for_selector("#panel-concept .ppal:not(.style-panel) .ppal-search input", timeout=15000)
        concept.wait_for_selector("#concept-palette-host .palette-bar", timeout=5000)
        self.assertEqual(view.bounding_box(), size, "the view keeps its size")
        self.assertEqual(pending(), "No changes")
        # Auto is OFF by default: picking Pico 8 does NOT run style-preview until clicking Preview
        self.assertEqual(concept.locator(".ppal [data-style='auto']").get_attribute("aria-pressed"), "false")
        concept.fill(".ppal:not(.style-panel) .ppal-search input", "pico")
        row = ".ppal:not(.style-panel) .ppal-li[data-key='classic:pico-8-1x']"
        concept.wait_for_selector(row, timeout=15000)
        concept.click(row)
        self.wait_gallery("conceptPad.swapPal?.origin?.id === 'pico-8-1x'", 5, "palette picked")
        self.assertEqual(len(previews), 0, "Auto OFF must not auto-preview on palette pick")
        self.assertFalse(concept.locator(".ppal [data-style='preview']").is_disabled())
        concept.click(".ppal [data-style='preview']")
        self.wait_until(lambda: len(previews) == 1 and pending() == "1 change", 10, "manual diffusion palette swap previewed")
        self.assertEqual(previews[-1]["palette_swap"]["origin"]["id"], "pico-8-1x")
        # Switch to Ramps face: insert tones at start, middle, and end (plus Remove & Undo/Redo)
        concept.click(".ppal:not(.style-panel) .ppal-mode-btn")
        concept.wait_for_selector(".ppal:not(.style-panel) .ppal-ramp", timeout=5000)
        r0_before = concept.evaluate("() => ppalCurrent().ramps[0].colors.slice()")
        n = self._tones()
        # Insert at start (index 0)
        concept.locator(".ppal:not(.style-panel) .ppal-ramp >> nth=0 >> .ppal-ins[data-insert='0']").click(force=True)
        self.wait_until(lambda: self._tones() == n + 1, 5, "tone inserted at start")
        r0_after_start = concept.evaluate("() => ppalCurrent().ramps[0].colors.slice()")
        self.assertEqual(r0_after_start[1:], r0_before, "start insert shifts previous tones right")
        # The spot under the pointer grows without moving the next one away from it.
        here, there = (concept.locator(f".ppal:not(.style-panel) .ppal-ramp >> nth=0 >> .ppal-ins[data-insert='{i}']") for i in (0, 1))
        concept.hover(".ppal:not(.style-panel) .ppal-head")
        self.wait_until(lambda: here.bounding_box()["width"] == 6, 5, "the spot at rest")
        at = there.bounding_box()
        here.hover(force=True)
        self.wait_until(lambda: here.bounding_box()["width"] == 16, 5, "the spot grown")
        self.assertEqual(there.bounding_box(), at)
        # Insert in middle (index 1, between new index 0 and old index 0)
        concept.locator(".ppal:not(.style-panel) .ppal-ramp >> nth=0 >> .ppal-ins[data-insert='1']").click(force=True)
        self.wait_until(lambda: self._tones() == n + 2, 5, "tone inserted in middle")
        r0_after_mid = concept.evaluate("() => ppalCurrent().ramps[0].colors.slice()")
        self.assertEqual(r0_after_mid[0], r0_after_start[0])
        self.assertEqual(r0_after_mid[2:], r0_before, "middle insert lands cleanly between tones")
        # Insert at end via trailing + button
        concept.locator(".ppal:not(.style-panel) .ppal-ramp >> nth=0 >> .ppal-add").click()
        self.wait_until(lambda: self._tones() == n + 3, 5, "tone appended at end")
        r0_after_end = concept.evaluate("() => ppalCurrent().ramps[0].colors.slice()")
        self.assertEqual(r0_after_end[:-1], r0_after_mid)
        # Auto is off, so no picture changed: the insert is still one Undo step.
        concept.click(undo)
        self.wait_until(lambda: self._tones() == n + 2, 5, "the appended tone taken back")
        concept.click("#panel-concept .xs-edit button:has-text('Redo')")
        self.wait_until(lambda: self._tones() == n + 3, 5, "the appended tone put back")
        # Footer +◀ / +▶ buttons are visible when a tone is selected
        self.assertTrue(concept.locator(".ppal:not(.style-panel) [data-ppal='ins-before']").is_visible())
        self.assertTrue(concept.locator(".ppal:not(.style-panel) [data-ppal='ins-after']").is_visible())
        from pathlib import Path
        from harness import ARTIFACTS_DIR
        ss_dir = Path(ARTIFACTS_DIR) / "concept-controls"
        ss_dir.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(ss_dir / "palette-ramps-insert-1366x768.png"))
        # Auto ON: removing a tone auto-triggers preview
        concept.click(".ppal [data-style='auto']")
        self.assertEqual(concept.locator(".ppal [data-style='auto']").get_attribute("aria-pressed"), "true")
        concept.click(".ppal:not(.style-panel) .ppal-foot button:has-text('Remove')")
        self.wait_until(lambda: self._tones() == n + 2 and len(previews) >= 2, 10, "Auto ON previewed tone edit")
        # Turn Auto back off so the preference doesn't leak to other tests
        concept.click(".ppal [data-style='auto']")
        # Undo takes the remove back, Redo puts it forward
        concept.click(undo)
        self.wait_until(lambda: self._tones() == n + 3, 5, "the tone back")
        concept.click("#panel-concept .xs-edit button:has-text('Redo')")
        self.wait_until(lambda: self._tones() == n + 2, 5, "removed again")
        # Apply commits cached diffusion preview cleanly; Undo takes the Apply back
        concept.click("#panel-concept .xs-apply")
        self.wait_until(lambda: pending() == "No changes", 20, "applied")
        self.wait_idle()
        c0 = api("/api/plugins/concept/state")["concepts"][0]
        swap = c0["post_cfg"]["palette_swap"]
        self.assertEqual((swap["source"], swap["origin"]["id"], swap["edited"]), ("saved", "pico-8-1x", True))
        concept.click(undo)
        self.wait_until(lambda: api("/api/plugins/concept/state")["concepts"][0]["post_cfg"]["palette_swap"]["source"] == "none", 20, "the Apply undone")
        concept.evaluate("document.activeElement?.blur()")
        for _ in range(3):
            self.page.keyboard.press("Escape")
        self.wait_gallery("!document.querySelector('.ppal')", 5, "Esc closes the panel")


class Export(E2ETest):
    viewport = {"width": 1366, "height": 768}
    cpu_rig = True
    def prepare(self):
        ws_import()
        ws_rig()
        ws_save("e2e_export")

    def _exports(self):
        d = Suite.path("exports")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def _export(self):
        before = set(self._exports())
        self.js("() => { document.querySelectorAll('#toast-stack .toast').forEach(t => t.remove()); return 0; }")
        self.editor.click("#btn-export-zip")
        self.wait_toast(r"Saved .*\.zip in the exports folder")
        self.wait_idle()
        new = sorted(set(self._exports()) - before)
        self.assertEqual(len(new), 1, new)
        return new[0]

    def test_export_zip_unique_names_show_folder_and_stale_warning(self):
        self.goto_3d()
        self.editor.locator("#card-step-export").scroll_into_view_if_needed()
        self.wait_editor("!document.getElementById('btn-export-zip').disabled", 10, "Export enabled")
        a = self._export()
        self.page.locator(".boxed-card").evaluate("el => Promise.all(el.getAnimations().map(a => a.finished))")
        self.page.screenshot(path=f"{ARTIFACTS_DIR}/boxed.png")
        self.assertIn(a, self.page.locator(".boxed-card").inner_text())
        self.page.locator(".boxed-optout input").check()
        self.page.keyboard.press("Escape")
        b = self._export()
        self.assertFalse(self.page.locator(".boxed-card").count())
        self.assertNotEqual(a, b)
        self.assertTrue(a.endswith(".zip") and b.endswith(".zip"))
        self.assertEqual(self.editor.locator("#export-last-file").text_content(), b)
        self.assertEqual(self.status_text(), "e2e_export · saved")
        # Show in Folder: the engine route answers ok (POLYSPRITE_NO_OPEN: no Explorer window)
        with self.page.expect_response(re.compile(r"/api/open-folder$")) as resp:
            self.editor.click("#btn-export-show")
        r = resp.value
        self.assertEqual(r.status, 200)
        body = r.json()
        self.assertTrue(body["ok"])
        self.assertEqual(os.path.basename(body["file"] or ""), b)
        # what a plugin says is out of date (faked: GET /variants/warnings) is announced first
        stale = re.compile(r"/api/plugins/lowpoly/variants/warnings\?.*change=export")
        self.page.route(stale, lambda route: route.fulfill(
            status=200, content_type="application/json",
            body=json.dumps({"variant": "default", "change": "export", "lost": [], "stale": ["1 decal"]})))
        n = len(self._exports())
        self.editor.click("#btn-export-zip")
        self.wait_choice(r"Some parts are out of date")
        self.assertIn("1 decal", self.page.locator("#choice-modal-msg").text_content())
        self.choose("Cancel")
        self.wait_idle()
        self.assertEqual(len(self._exports()), n)
        self.js("() => { document.querySelectorAll('#toast-stack .toast').forEach(t => t.remove()); return 0; }")
        self.editor.click("#btn-export-zip")
        self.wait_choice(r"out of date")
        self.page.emulate_media(reduced_motion="reduce")
        self.js("localStorage.setItem('polysprite.celebrate', '1')")
        self.choose("Export Without Them")
        self.wait_toast(r"Saved .*\.zip in the exports folder")
        self.wait_idle()
        self.wait_until(lambda: len(self._exports()) == n + 1, 10, "third export zip")
        self.assertEqual(len(self._exports()), n + 1)
        self.assertTrue(self.page.locator(".boxed-card").is_visible())
        self.assertFalse(self.page.locator(".ps-confetti").count())
        self.page.unroute(stale)
        api("/projects/create", {"kind": "prop", "title": "Another project"})
        self.wait_editor("uiState.kind === 'prop' && document.getElementById('export-last').hidden",
                         10, "the receipt stays with its project")
