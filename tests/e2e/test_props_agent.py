"""Props (kind switch, no face tools, Front & Size, its touch-up guard, framing) and the MCP server
over stdio against the sandbox engine (get_state, list_options, guarded new_project, render_preview)."""

import base64
import json
import os
import re
import subprocess
import threading
from pathlib import Path

from harness import ARTIFACTS_DIR, ROOT, E2ETest, Suite, api, fixture, http, ws_concept, ws_import, ws_new, ws_save

VIEWPORT_JS = """async (b64) => {
  const img = new Image(); img.src = 'data:image/png;base64,' + b64; await img.decode();
  const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
  const g = c.getContext('2d'); g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data;
  const at = (x, y) => { const i = (y * c.width + x) * 4; return [d[i], d[i + 1], d[i + 2]]; };
  const bg = at(2, 2); let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
  for (let y = 0; y < c.height; y += 2) for (let x = 0; x < c.width; x += 2) {
    const p = at(x, y);
    if (Math.abs(p[0] - bg[0]) + Math.abs(p[1] - bg[1]) + Math.abs(p[2] - bg[2]) > 30) {
      x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); } }
  return x1 < 0 ? null : { w: (x1 - x0) / c.width, h: (y1 - y0) / c.height, cx: (x0 + x1) / 2 / c.width, cy: (y0 + y1) / 2 / c.height };
}"""


class PropKind(E2ETest):
    def prepare(self):
        ws_import()

    def _visible(self, sel):
        return self.editor_js("(s) => { const e = document.querySelector(s); return !!e && !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length); }", sel)

    def test_a_prop_project_hides_character_only_tools(self):
        self.goto_3d()
        self.assertTrue(self._visible("#btn-touchup-weights"))
        self.assertTrue(self._visible("#card-step-rig"))
        self.assertFalse(self._visible("#card-parts"))
        character = api("/state")["project"]["title"]
        self.page.click("#btn-new-proj")
        self.page.click('#new-proj-menu [data-new-kind="prop"]')
        self.wait_toast(r"Started a new prop")
        self.wait_idle()
        self.assertEqual(api("/state")["project"]["kind"], "prop")
        ws_concept()
        ws_import("prop.glb")
        self.reload_app()
        self.goto_3d()
        # Parts instead of the humanoid rig
        self.assertFalse(self._visible("#card-step-rig"))
        self.assertFalse(self._visible("#btn-touchup-weights"))
        self.assertTrue(self._visible("#card-parts"))
        self.assertFalse(self.js("() => { const e = document.querySelector('#mode-tab-portraits'); return !!e && !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length); }"))
        self.focus_editor()
        self.page.keyboard.press("h")  # no Weights shortcut either
        self.assertEqual(self.editor_js("uiState.editTool"), "orbit")
        held = []
        self.page.route("**/api/plugins/lowpoly/editor/state", lambda route: held.append(route), times=1)
        self.editor_js("""() => {
            window.refresh = applySessionSnapshot(null, true).catch(err => toast(err.message, true));
        }""")
        self.wait_until(lambda: held)
        prop = held[0].fetch().json()
        normal = "/api/plugins/lowpoly/asset/variant/views/layouts/normals/view_0.png?variant=default"
        prop["normals"] = [normal]
        self.page.click("#btn-new-proj")
        self.page.click('#new-proj-menu [data-new-kind="character"]')
        self.wait_toast("Started new character")
        self.requests.clear()
        self.goto_3d(wait_mesh=False)
        self.wait_editor("uiState.kind === 'character' && !uiState.loadedMeshUrl")
        held[0].fulfill(json=prop)
        self.editor_js("window.refresh")
        self.assertFalse(self.project_requests("/asset/"))
        self.assertFalse(self.project_requests("/concepts/"))
        self.assertFalse(self.error_toasts())
        self.allow_console(r"404 .*normals/view_0.png")
        self.editor_js("""url => applySessionSnapshot({...uiState.lastSnapshot, normals: [url]})
            .catch(err => toast(err.message, true))""", normal)
        self.wait_toast("normals/view_0.png", error=True)
        # and back to the character project
        self.pick_project(character)
        self.wait_idle()
        self.goto_3d()
        self.assertTrue(self._visible("#btn-touchup-weights"))


class PropFrontSize(E2ETest):
    kind = "prop"

    def prepare(self):
        ws_import("prop.glb")
        ws_save("e2e_prop")

    def _dims(self):
        t = self.editor.locator("#prop-dims-readout").text_content()
        m = re.match(r"([\d.]+) × ([\d.]+) × ([\d.]+) m", t)
        self.assertTrue(m, t)
        return tuple(float(x) for x in m.groups())

    def test_category_names_fit(self):
        self.click_mode("concept")
        category = self.screen_frame("concept").locator("#prop-category")
        self.assertTrue(category.evaluate("""e => {
            const ctx = document.createElement('canvas').getContext('2d');
            const s = getComputedStyle(e);
            ctx.font = s.font;
            const room = e.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
            return [...e.options].every(o => ctx.measureText(o.text).width <= room);
        }"""))

    def test_front_and_size_turn_resize_and_touchup_guard(self):
        self.goto_3d()
        if self.editor.locator("#card-step-mesh").evaluate("el => el.classList.contains('is-collapsed')"):
            self.editor.click("#card-step-mesh > .stage-head")
        self.assertFalse(self.editor.is_disabled("#btn-prop-turn-left"))
        length, width, height = self._dims()
        self.assertNotAlmostEqual(length, width, delta=0.05, msg="the cart's footprint isn't square")
        # Turn 90: length and width swap
        self.editor.click("#btn-prop-turn-left")
        self.wait_until(lambda: abs(self._dims()[0] - width) < 0.02, 20, "turned dims")
        self.wait_idle()
        self.wait_mesh_loaded()
        self.assertAlmostEqual(self._dims()[1], length, delta=0.02)
        # Resize: height 2 m (applies on Enter without a separate Apply button)
        self.editor.select_option("#prop-size-dim", "height")
        self.editor.fill("#prop-size-m", "2")
        self.editor.press("#prop-size-m", "Enter")
        self.wait_until(lambda: abs(self._dims()[2] - 2.0) < 0.02, 20, "resized")
        self.wait_idle()
        self.wait_mesh_loaded()
        # unsaved touch-ups: Front & Size asks first (the reload would drop them); Cancel = nothing sent
        n = len(self.project_requests("/props/align"))
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5)
        self.center_stroke(dx=30)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5, "a touch-up")
        self.editor.click("#btn-prop-flip")
        self.wait_choice("Unsaved touch-ups")
        self.choose("Cancel")
        self.assertEqual(len(self.project_requests("/props/align")), n)
        self.assertTrue(self.editor_js("LiteViewer.hasUnsavedEdits()"))

    def test_prop_is_framed_in_the_viewport(self):
        self.goto_3d()
        self.editor_js("() => { LiteViewer.setOption('showGrid', false); return 0; }")
        # nothing floats over the canvas: the tool options sit in their own row under it
        self.assertTrue(self.editor_js("document.getElementById('touchup-panel').getBoundingClientRect().top >= document.getElementById('viewport').getBoundingClientRect().bottom - 0.5"))
        self.page.wait_for_timeout(200)  # one rendered frame without the floor grid
        png = self.page.screenshot(clip=self.canvas_box())
        box = self.editor_js(VIEWPORT_JS, base64.b64encode(png).decode())
        self.assertIsNotNone(box, "nothing drawn")
        self.assertTrue(0.15 < max(box["w"], box["h"]) < 0.98, f"prop not framed: {box}")
        self.assertTrue(0.25 < box["cx"] < 0.75 and 0.2 < box["cy"] < 0.8, f"prop off-centre: {box}")


class PropPluginCards(E2ETest):
    kind = "prop"
    viewport = {"width": 1366, "height": 768}

    def test_parts_and_icons_in_character_frames(self):
        artifacts = Path(ARTIFACTS_DIR) / "prop-cards"
        artifacts.mkdir(parents=True, exist_ok=True)
        concept = self.gallery_frame("concept")
        concept.locator("#prop-category").wait_for()
        concept.locator("#prop-view").wait_for()
        self.page.screenshot(path=str(artifacts / "concept.png"))

        self.goto_3d(wait_mesh=False)
        self.editor.locator("#card-parts").wait_for()
        self.editor.locator("#prop-icons-grid").wait_for(state="attached")
        self.page.screenshot(path=str(artifacts / "empty.png"))

        mesh = Path(fixture("prop.glb"))
        result = http(Suite.base(), "/api/plugins/lowpoly/mesh/import", method="POST", body={
            "filename": mesh.name, "data": base64.b64encode(mesh.read_bytes()).decode(),
            "keep_size": True,
        })
        self.assertEqual(result.status, 200, result.body)
        self.wait_mesh_loaded()
        if self.editor_js("document.getElementById('card-parts').classList.contains('is-collapsed')"):
            self.editor.click("#card-parts > .stage-head")
        self.editor.click("#btn-parts-detect")
        self.editor.locator("#parts-list .parts-row").first.wait_for()
        if self.editor_js("document.getElementById('card-step-export').classList.contains('is-collapsed')"):
            self.editor.click("#card-step-export > .stage-head")
        self.editor.click("#btn-prop-icons")
        self.wait_toast(r"Rendered \d+ icons\.")
        self.editor.locator("#prop-icons-grid img, #prop-icons-grid canvas").first.wait_for()
        self.page.screenshot(path=str(artifacts / "parts-and-icons.png"))
        self.editor.click("#parts-fix > summary")
        self.editor.click("#btn-parts-suggest")
        self.wait_editor("cutsUi.open && !document.getElementById('parts-cuts').hidden", 10,
                         "suggestions for the current variant stay open")
