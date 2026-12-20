"""Critical edit/playback controls stay reachable in compact and comparison layouts."""
import math
import zipfile
from pathlib import Path

import numpy as np

from gpu_golden_path import read_glb
from harness import ARTIFACTS_DIR, E2ETest, api, ws_import, ws_new, ws_rig, ws_save, ws_concept


class BarLayout(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import()
        ws_save("responsive_bars")

    def shot(self, name):
        folder = Path(ARTIFACTS_DIR) / "responsive-bars"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / (name + ".png")))


class ResponsiveBars(BarLayout):
    cpu_rig = True

    def prepare(self):
        ws_import()
        api("/api/plugins/lowpoly/mesh/remesh-solid", {})
        ws_rig()
        ws_save("responsive_bars")

    def test_commit_and_playback_stay_visible_and_tools_keep_view_size(self):
        self.goto_3d()
        self.assertTrue(self.editor_js("""() => {
            const preview = document.querySelector('#hud-preview-menu').getBoundingClientRect();
            const row = document.querySelector('.edit-view-controls').getBoundingClientRect();
            return preview.left >= row.left && preview.right <= row.right;
        }"""))
        clip = self.editor.locator('#anim-select option:not([value="bind"])').first.get_attribute("value")
        self.focus_editor()
        self.page.keyboard.press("b")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5)
        for width, height in [(1366, 768), (1740, 940), (1120, 768), (960, 600)]:
            self.page.set_viewport_size({"width": width, "height": height})
            sizes = set()
            for key in ["b", "p", "k", "Escape"]:
                self.focus_editor()
                self.page.keyboard.press(key)
                self.editor.select_option("#anim-select", clip)
                self.wait_editor("!document.getElementById('anim-transport').hidden", 5)
                layout = self.editor_js("""() => {
                  const pane = document.querySelector('#panel-3d .viewport-pane').getBoundingClientRect();
                  const view = document.querySelector('#panel-3d .viewport-view').getBoundingClientRect();
                  const ids = ['btn-edit-undo', 'btn-edit-redo', 'edit-pending', 'btn-edit-reset', 'btn-save-edits',
                    'anim-step-back', 'anim-play', 'anim-step-fwd', 'anim-frame'];
                  const rect = at => { const r = (at.nodeType ? at : document.querySelector(at)).getBoundingClientRect(); return {left:r.left,top:r.top,right:r.right,centerY:r.top+r.height/2}; };
                  const bar = {narrow:document.querySelector('#panel-3d .viewport-pane').classList.contains('is-narrow'),
                    history:rect('#edit-bar .edit-history'),commit:rect('#edit-bar .edit-commit'),controls:rect('#edit-bar > .toolbar-scroll-shell')};
                  const shown = [...document.querySelectorAll('#touchup-panel .toolbar-scroll-arrow, #anim-transport :is(button, summary)')]
                    .filter(el => el.getClientRects().length).map(el => ({ arrow: el.matches('.toolbar-scroll-arrow'), ...rect(el) }));
                  const covered = shown.filter(a => a.arrow).some(a => shown.some(b => !b.arrow && a.left < b.right && b.left < a.right));
                  return { bar, covered, size: [view.width, view.height], outside: ids.filter(id => {
                    const r = document.getElementById(id).getBoundingClientRect();
                    return r.left < pane.left || r.right > pane.right || r.bottom > innerHeight || r.top < 0;
                  }) };
                }""")
                self.assertEqual(layout["outside"], [], (width, key, layout))
                self.assertFalse(layout["covered"], f"a scroll arrow lies over the player ({width}, {key})")
                bar=layout["bar"]
                if bar["narrow"]:
                    self.assertAlmostEqual(bar["history"]["top"],bar["commit"]["top"],delta=1)
                    self.assertLess(bar["controls"]["top"],bar["history"]["top"])
                    self.assertLessEqual(bar["history"]["right"],bar["commit"]["left"],"history and commit groups must not overlap")
                else:
                    self.assertAlmostEqual(bar["history"]["top"],bar["commit"]["top"],delta=1)
                    self.assertAlmostEqual(bar["history"]["centerY"],bar["controls"]["centerY"],delta=1)
                sizes.add(tuple(layout["size"]))
                self.assertFalse(self.editor.is_disabled("#btn-save-edits"))
                self.assertFalse(self.editor.is_disabled("#btn-edit-reset"))
                if key == "b":
                    self.shot(f"{width}-compact-paint")
            self.assertEqual(len(sizes), 1, (width, sizes))
            self.shot(f"{width}-compact")
        # Open menus from a scrolled bar: the whole popup remains visible and clickable.
        self.page.set_viewport_size({"width": 1366, "height": 768})
        right = self.editor.get_by_role("button", name="Scroll view controls right", exact=True)
        self.assertTrue(right.is_visible(), "Narrow bars advertise their overflow")
        self.assertTrue(right.is_enabled())
        icon = right.locator("svg").bounding_box()
        self.assertAlmostEqual(icon["width"], icon["height"], delta=0.5, msg="The pixel arrow must not be squeezed into a line")
        self.assertGreaterEqual(icon["width"], 12)

        self.editor_js("window.getSelection().removeAllRanges()")
        arrow = right.bounding_box()
        self.page.mouse.move(arrow["x"] + 4, arrow["y"] + arrow["height"] / 2)
        self.page.mouse.down()
        self.page.mouse.move(arrow["x"] + arrow["width"] - 4, arrow["y"] + arrow["height"] / 2, steps=4)
        self.page.mouse.up()
        self.assertEqual(self.editor_js("window.getSelection().toString()"), "", "Arrow dragging must not select text")
        self.editor_js("document.querySelector('.edit-view-controls').scrollLeft = 0")
        right.hover()
        self.page.mouse.wheel(0, 160)
        self.wait_editor("document.querySelector('.edit-view-controls').scrollLeft > 0", 5, "wheel scrolled view controls")
        self.page.mouse.wheel(0, -160)
        self.wait_editor("document.querySelector('.edit-view-controls').scrollLeft === 0", 5, "wheel scrolled back")
        right.click()
        self.wait_editor("document.querySelector('.edit-view-controls').scrollLeft > 0", 5)
        self.editor.locator("#hud-overlays-menu > summary").click()
        self.assertTrue(self.editor.is_visible("#hud-grid"))
        self.editor.click("#hud-grid")
        self.page.keyboard.press("Escape")
        self.focus_editor()
        self.page.keyboard.press("k")
        self.assertFalse(self.editor.is_visible("#knife-panel details > summary"))
        self.focus_editor()
        self.page.keyboard.press("b")
        options = self.editor.locator(".tool-options-scroll")
        options.evaluate("el => { el.scrollLeft = 0; }")
        self.editor.get_by_role("button", name="Scroll tool options right", exact=True).hover()
        self.page.mouse.wheel(0, 160)
        self.wait_editor("document.querySelector('.tool-options-scroll').scrollLeft > 0", 5, "wheel scrolled tool options")
        self.editor.click("#brush-swatch-btn")
        self.assertTrue(self.editor.is_visible("#brush-color-pop"))
        self.page.set_viewport_size({"width": 1080, "height": 768})
        self.wait_editor("document.getElementById('brush-color-pop').hidden", 5)
        self.editor.click("#btn-edit-reset")
        self.wait_editor("!LiteViewer.hasUnsavedEdits()", 5)
        self.assertFalse(self.editor.is_disabled("#btn-edit-undo"))

    def test_clip_settings_save_whichever_control_picked_the_clip(self):
        self.goto_3d()
        saved = lambda: {c["name"]: c for c in api("/api/plugins/lowpoly/clips")["clips"]}

        def option(name, value):
            button = self.editor.locator(f"#anim-more [data-anim-option='{name}'][data-value='{value}']")
            if not button.is_visible():
                self.editor.click("#anim-more > summary")
            button.click()

        self.editor.select_option("#anim-select", "Walk_Cycle")
        self.wait_editor("!document.getElementById('anim-transport').hidden", 5)
        for name, value in [("fps", "12"), ("play", "once"), ("inPlace", "true")]:
            option(name, value)
        self.wait_until(lambda: (c := saved()["Walk_Cycle"]) and (c["stepped_fps"], c["play"], c["in_place"]) == (12, "once", True),
                        10, "settings of a clip picked above the view are saved")
        self.assertEqual(len(saved()), len(api("/api/plugins/lowpoly/clips")["clips"]), "saving settings adds no second clip")

        self.editor.select_option("#anim-select", "Run_Cycle")
        self.wait_editor("animState().label === 'Run_Cycle' && animState().steppedFps === null && animState().loop", 10,
                         "the next clip plays with its own settings")
        self.assertEqual(self.editor.locator("#anim-select").input_value(), "Run_Cycle")
        option("fps", "8")
        self.wait_until(lambda: saved()["Run_Cycle"]["stepped_fps"] == 8, 10, "settings of a clip picked in the menu are saved")
        self.assertEqual(saved()["Walk_Cycle"]["stepped_fps"], 12)

        self.editor.select_option("#anim-select", "Walk_Cycle")
        self.wait_editor("animState().label === 'Walk_Cycle' && animState().steppedFps === 12 && !animState().loop && animState().inPlace",
                         10, "saved settings come back with the clip")

        api("/api/plugins/lowpoly/clips/run_cycle/rename", {"name": "Sprint"})
        self.reload_app()
        self.goto_3d()
        self.wait_editor("[...document.getElementById('anim-select').options].some((o) => o.textContent === 'Sprint')", 10,
                         "the menu calls a clip what the user called it")
        self.editor.select_option("#anim-select", label="Sprint")
        self.wait_editor("animState().steppedFps === 8", 10)
        option("fps", "12")
        self.wait_until(lambda: saved()["Sprint"]["stepped_fps"] == 12, 10, "a renamed clip saves its settings too")

        ws_new("prop")
        ws_import("prop.glb")
        ws_save("responsive_bars_prop")
        api("/api/plugins/lowpoly/props/parts/detect", {"variant": "default"})
        state = api("/api/plugins/lowpoly/props/parts")
        lid = next(p["id"] for p in state["parts"] if p["id"] != state["root"])
        opens_to = lambda degrees: api("/api/plugins/lowpoly/props/parts", {
            "parts": [{"id": lid, "role": "lid", "limits": {"min": 0, "max": degrees}}], "clips": ["open_close"]})
        opens_to(75)
        self.reload_app()
        self.goto_3d()
        self.editor.select_option("#anim-select", "Open")
        option("fps", "12")
        option("play", "once")
        kept = lambda: (c := saved()["Open"]) and (c["stepped_fps"], c["play"]) == (12, "once")
        self.wait_until(kept, 10, "a prop's built-in clip saves its settings too")
        opens_to(30)
        self.assertTrue(kept(), "the settings stay when the lid changes")
        self.assertAlmostEqual(self.exported_open(), 30, delta=0.1)
        api("/undo", {})
        api("/undo", {})
        self.assertEqual((saved()["Open"]["stepped_fps"], saved()["Open"]["play"]), (12, "loop"))
        api("/redo", {})
        self.assertTrue(kept())

    def exported_open(self):
        """How far Open turns the lid in the exported model, in degrees; its saved frame rate must be in it."""
        with zipfile.ZipFile(api("/api/plugins/lowpoly/export/save", {"rig": "skinned"}, timeout=120)["path"]) as files:
            doc, binary = read_glb(files.read(next(n for n in files.namelist() if n.endswith(".glb"))))
        clip, = (a for a in doc["animations"] if a["name"] == "Open")
        sampler, = clip["samplers"]
        self.assertEqual(sampler["interpolation"], "STEP")
        accessor = doc["accessors"][sampler["output"]]
        turns = np.frombuffer(binary, "<f4", accessor["count"] * 4, doc["bufferViews"][accessor["bufferView"]].get("byteOffset", 0))
        return math.degrees(2 * math.acos(min(1, abs(turns.reshape(-1, 4)[:, 3]).min())))

    def test_frame_step_icons_align_and_pending_labels_do_not_select(self):
        self.goto_3d()
        clip = self.editor.locator('#anim-select option:not([value="bind"])').first.get_attribute("value")
        self.editor.select_option("#anim-select", clip)
        self.wait_editor("!document.getElementById('anim-transport').hidden", 5)
        icons = self.editor_js("""() => ['anim-step-back', 'anim-step-fwd'].map(id => {
          const button = document.getElementById(id), svg = button.querySelector('svg');
          const b = button.getBoundingClientRect(), s = svg?.getBoundingClientRect();
          return { label: button.getAttribute('aria-label'), text: button.textContent.trim(),
            crisp: svg?.getAttribute('shape-rendering'), width: s?.width, height: s?.height,
            dx: s ? s.left + s.width / 2 - b.left - b.width / 2 : null,
            dy: s ? s.top + s.height / 2 - b.top - b.height / 2 : null };
        })""")
        self.assertEqual([icon["label"] for icon in icons], ["Previous frame", "Next frame"])
        for icon in icons:
            self.assertEqual(icon["text"], "")
            self.assertEqual(icon["crisp"], "crispEdges")
            self.assertGreaterEqual(icon["width"], 12)
            self.assertAlmostEqual(icon["width"], icon["height"], delta=0.5)
            self.assertAlmostEqual(icon["dx"], 0, delta=0.5)
            self.assertAlmostEqual(icon["dy"], 0, delta=0.5)
        before = self.editor_js("() => { LiteViewer.setAnimationPaused(true); LiteViewer.seekAnimation(Math.floor(animState().duration * ANIM_FPS / 2) / ANIM_FPS); syncAnimTransport(); return animState().time; }")
        self.editor.get_by_role("button", name="Next frame", exact=True).click()
        self.assertGreater(self.editor_js("animState().time"), before)
        self.editor.get_by_role("button", name="Previous frame", exact=True).click()
        self.assertAlmostEqual(self.editor_js("animState().time"), before, places=5)

        def pending_does_not_select():
            modes = self.editor_js("Array.from(document.querySelectorAll('.edit-pending')).map(e => getComputedStyle(e).userSelect)")
            self.assertTrue(modes)
            self.assertTrue(all(mode == "none" for mode in modes), modes)
            self.editor_js("window.getSelection().removeAllRanges()")
            box = self.editor.locator("#edit-pending").bounding_box()
            y = box["y"] + box["height"] / 2
            self.page.mouse.move(box["x"] + 2, y)
            self.page.mouse.down()
            self.page.mouse.move(box["x"] + box["width"] - 2, y, steps=6)
            self.page.mouse.up()
            self.assertEqual(self.editor_js("window.getSelection().toString()"), "")

        self.assertEqual(self.editor.locator("#edit-pending").inner_text(), "No changes")
        pending_does_not_select()
        # The pending-label check needs a visible edit, independent of the paused animation pose or palette colour.
        self.editor.select_option("#anim-select", "bind")
        self.editor_js("() => LiteViewer.setCameraView(0, 0)")
        self.focus_editor()
        self.page.keyboard.press("b")
        self.editor_js("() => LiteViewer.setBrushOptions({ color: '#ff00ff', size: 40, strength: 1 })")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5)
        self.editor.select_option("#anim-select", clip)
        self.assertIn("change", self.editor.locator("#edit-pending").inner_text())
        pending_does_not_select()
        if self.editor.is_visible("#edit-pending-pop"):
            self.page.keyboard.press("Escape")
        self.editor.locator("#edit-pending").click()
        self.assertTrue(self.editor.is_visible("#edit-pending-pop"), "pending details still open normally")
        self.page.keyboard.press("Escape")
        self.shot("balanced-frame-icons-and-pending")


class ResponsiveBarsSidebar(BarLayout):
    def test_compact_outfit_strip_and_sidebar_resizer_remember_width(self):
        self.goto_3d()
        self.assertTrue(self.editor.locator("#outfit-deck .pane-label").is_visible())
        self.assertEqual(self.editor.locator("#btn-new-outfit").inner_text().strip(), "+ Variant")
        self.assertEqual(self.editor.locator("#btn-new-garment").inner_text().strip(), "+ Garment")
        self.assertTrue(self.editor.locator("#outfit-deck .outfit-deck-resizer").is_visible())
        self.shot("outfits-sidebar")
        # The shared drag behavior resizes the step sidebar and persists its width across reload.
        side = self.editor.locator("#panel-3d > .sidebar")
        initial = side.bounding_box()["width"]
        handle = self.editor.locator("#panel-3d > .sidebar-resizer")
        box = handle.bounding_box()
        self.page.mouse.move(box["x"] + 3, box["y"] + 80)
        self.page.mouse.down()
        self.page.mouse.move(box["x"] + 23, box["y"] + 80, steps=4)
        self.page.mouse.up()
        resized = side.bounding_box()["width"]
        self.assertAlmostEqual(resized, initial + 20, delta=2)
        self.page.reload(wait_until="domcontentloaded")
        self.wait_ready()
        self.wait_mesh_loaded()
        self.assertAlmostEqual(self.editor.locator("#panel-3d > .sidebar").bounding_box()["width"], resized, delta=2)
        handle = self.editor.locator("#panel-3d > .sidebar-resizer")
        handle.focus()
        self.page.keyboard.press("ArrowRight")
        self.assertAlmostEqual(self.editor.locator("#panel-3d > .sidebar").bounding_box()["width"], resized + 10, delta=2)
        handle.dblclick()
        self.assertAlmostEqual(self.editor.locator("#panel-3d > .sidebar").bounding_box()["width"], initial, delta=2)

    def test_texture_tools_and_view_menu_are_compact(self):
        ws_concept()
        self.reload_app()
        self.goto_3d()
        self.wait_editor("Boolean(uiState.lastSnapshot)", 15)
        self.wait_idle()
        tools = self.editor.locator('#touchup-bar [aria-label="Texture"] button:not([data-tool^="ps:"])').evaluate_all("buttons => buttons.map(button => button.dataset.tool)")
        self.assertEqual(tools, ["paint", "erase", "transparent"])
        self.editor.locator("#hud-overlays-menu > summary").click()
        self.wait_editor("Boolean(document.querySelector('#hud-overlays-menu > .hud-popover').style.top)", 5)
        menu = self.editor.locator('#hud-overlays-menu > .hud-popover').bounding_box()
        self.assertLessEqual(menu['width'], 520)
        self.assertLessEqual(menu['height'], 140)
        self.assertEqual(self.editor_js("getComputedStyle(document.querySelector('#hud-overlays-menu .ov-top-row')).borderTopWidth"), '0px')
        self.shot("view-overlays")

    def test_sidebar_spacing_stays_equal_with_and_without_overflow(self):
        self.goto_3d()
        before = None
        for overflow in [False, True, False]:
            measurements = self.editor_js("""(overflow) => {
              const side = document.querySelector('#panel-3d > .sidebar');
              side.style.height = overflow ? '250px' : '100%';
              side.querySelectorAll('.stage-card').forEach(card => setStageCardCollapsed(card, !overflow));
              side.scrollTop = 0;
              const s = side.getBoundingClientRect(), c = side.querySelector('.stage-card').getBoundingClientRect();
              return { left: c.left - s.left, top: c.top - s.top,
                right: s.right - parseFloat(getComputedStyle(side).borderRightWidth) - c.right,
                cardWidth: c.width, overflows: side.scrollHeight > side.clientHeight,
                gutter: s.width - side.clientWidth - parseFloat(getComputedStyle(side).borderRightWidth) };
            }""", overflow)
            self.assertEqual(measurements["overflows"], overflow, measurements)
            self.assertAlmostEqual(measurements["left"], measurements["right"], delta=1, msg=str(measurements))
            self.assertAlmostEqual(measurements["top"], measurements["right"], delta=1, msg=str(measurements))
            self.assertGreater(measurements["gutter"], 0)
            if before is not None:
                self.assertAlmostEqual(measurements["cardWidth"], before, delta=1)
            before = measurements["cardWidth"]
            self.shot('sidebar-scroll' if overflow else 'sidebar-no-scroll')
