"""Page API 1.0 in the 3D view: a stamp brush on a rail tool records its strokes through the one
pending list (Undo / Redo come back through show); a texture overlay never touches the paint or the
pending list and goes on a model reload; a surface brush reports the texels each dab covers, in the
mode its modeOf picks, with Mirror X; the camera moves only when asked (views, fitting a box, reading it)."""

from harness import E2ETest, ws_import

SETUP_JS = """() => {
  window.__strokes = [];
  const brush = ps.viewer.stampBrush({
    id: 'probe.mask', label: 'Mask', color: '#ec4899', kinds: ['character'],
    onStroke: (before, after) => {
      window.__strokes.push([before.length, after.length]);
      ps.pending.add({ key: 'probe.mask', label: 'Mask', value: after, previous: before,
        action: 'outfits.update', args: (v) => ({ stamps: v }), show: (v) => brush.set(v) });
      LiteViewer.pushAppEdit('pending:probe.mask', before, after);
    },
  });
  window.__brush = brush;
  return brush.activate().then(() => 0);
}"""

TINTED_JS = """() => {
  let n = 0;
  for (const rec of editModel.meshRecords) {
    const a = rec.mesh.geometry.attributes._stamp;
    if (a) for (let i = 0; i < a.count; i++) if (a.array[i] > 0.5) n++;
  }
  return n;
}"""


class StampBrush(E2ETest):
    def prepare(self):
        ws_import()

    def test_strokes_are_pending_edits_with_one_undo(self):
        self.goto_3d()
        self.editor_js(SETUP_JS)
        self.wait_editor("uiState.editTool === 'stamp' && LiteViewer.activeStampLayer() === 'lowpoly.probe.mask'", 5, "brush active")
        self.assertEqual(self.editor.text_content("#touchup-tool-name").strip(), "Mask")
        self.assertIn("Ctrl erases", self.editor.text_content("#touchup-hint"))
        self.editor_js("() => { LiteViewer.setBrushOptions({ size: 60 }); return 0; }")
        self.center_stroke(dx=30, oy=-40)
        self.wait_editor("window.__strokes.length === 1 && ps.pending.count() === 1", 5, "the stroke recorded")
        rows = self.editor_js("window.__brush.get().length")
        self.assertGreater(rows, 0)
        self.assertGreater(self.editor_js(TINTED_JS), 0, "painted vertices aren't tinted")
        self.assertEqual(self.editor_js("window.__strokes[0]"), [0, rows])
        self.wait_until(lambda: self.edit_pending_text() == "1 change", 5, "1 change pending")
        # Undo / Redo go through the app's one history and come back through show()
        self.focus_editor()
        self.page.keyboard.press("Control+z")
        self.wait_editor("ps.pending.count() === 0 && window.__brush.get().length === 0", 5, "undone")
        self.page.keyboard.press("Control+y")
        self.wait_editor(f"ps.pending.count() === 1 && window.__brush.get().length === {rows}", 5, "redone")
        self.assertEqual(self.editor_js("ps.extensions.pending()"), 1)  # no screen named: the page's own screen
        # replace / clear are recorded edits too; set is not
        self.editor_js("() => window.__brush.replace([[0, 0, 0, 0.1]])")
        self.wait_editor("window.__strokes.length === 2 && window.__brush.get().length === 1", 5, "replace recorded")
        self.editor_js("() => window.__brush.set([])")
        self.assertEqual(self.editor_js("window.__strokes.length"), 2)
        # Density keeps its own layer, colours and pending key
        self.focus_editor()
        self.page.keyboard.press("d")
        self.wait_editor("uiState.editTool === 'detail' && LiteViewer.activeStampLayer() === 'detail:mesh'", 5, "Density tool")
        self.assertIsNone(self.editor_js("ps.tools.active()"))
        self.editor_js("() => window.__brush.activate()")
        self.wait_editor("uiState.editTool === 'stamp'", 5, "brush again")
        # its tool off: the view stops painting the layer
        self.editor_js("() => { setActiveEditTool('orbit'); return 0; }")
        self.wait_editor("uiState.editTool === 'orbit'", 5, "tool off")
        self.editor_js("() => window.__brush.remove()")
        self.assertIsNone(self.editor_js("LiteViewer.getStampLayerInfo('lowpoly.probe.mask')"))


class TextureOverlay(E2ETest):
    def prepare(self):
        ws_import()

    def test_overlay_leaves_the_paint_alone_and_goes_on_reload(self):
        self.goto_3d()
        before = self.editor_js("LiteViewer.getUnsavedEditCount().count")
        digest = "(() => { const d = editModel.liveImageData.data; let h = 0; for (let i = 0; i < d.length; i += 97) h = (h * 31 + d[i]) >>> 0; return h; })()"
        paint = self.editor_js(digest)
        drawn = self.editor_js("""() => { const c = document.createElement('canvas'); c.width = c.height = 8;
            const g = c.getContext('2d'); g.fillStyle = '#00ff00'; g.fillRect(0, 0, 8, 8);
            return ps.viewer.overlay('probe', { rect: [0, 0, 0.5, 0.5], src: c }); }""")
        self.assertTrue(drawn)
        self.assertEqual(self.editor_js("LiteViewer.getTextureOverlays().map((o) => o.key)"), ["lowpoly.probe"])
        self.assertEqual(self.editor_js(digest), paint, "the overlay changed the paint data")
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"), before)
        self.assertEqual(self.editor_js("ps.pending.count()"), 0)
        # a second key draws after the first; null removes one
        self.editor_js("() => ps.viewer.overlay('probe2', { rect: [0.5, 0.5, 1, 1], src: document.createElement('canvas') })")
        self.assertEqual(self.editor_js("LiteViewer.getTextureOverlays().map((o) => o.key)"), ["lowpoly.probe", "lowpoly.probe2"])
        self.assertTrue(self.editor_js("ps.viewer.overlay('probe2', null)"))
        # a model reload clears them
        self.editor_js("() => { window.__reloaded = false; ps.viewer.reload().then(() => (window.__reloaded = true)); return 0; }")
        self.wait_editor("window.__reloaded === true", 30, "reloaded")
        self.wait_mesh_loaded()
        self.assertEqual(self.editor_js("LiteViewer.getTextureOverlays().length"), 0)


SURFACE_JS = """() => {
  window.__dabs = [];
  window.__strokes = [];
  window.__tinted = false;
  window.__shown = null;
  const brush = ps.viewer.surfaceBrush({
    id: 'probe.surf', label: 'Surf', kinds: ['character'],
    modes: [{ id: 'erase', color: '#ef4444' }, { id: 'restore', color: '#22c55e' }],
    modeKeys: { ctrl: { erase: 'restore', restore: 'erase' } },
    onDab: (d) => {
      window.__dabs.push({ mode: d.mode, points: d.points.length, size: d.size, texels: Array.from(d.texels) });
      window.__tinted = window.__tinted || LiteViewer.getTextureOverlays().some((o) => o.key === 'surface:lowpoly.probe.surf');
    },
    onStroke: (st) => {
      window.__strokes.push({ mode: st.mode, texels: Array.from(st.texels), size: st.size, dabs: st.dabs });
      const n = window.__strokes.length;
      ps.pending.add({ key: 'probe.surf', label: 'Surf', value: n, previous: n - 1,
        action: 'outfits.update', args: (v) => ({ strokes: v }), show: (v) => (window.__shown = v) });
      LiteViewer.pushAppEdit('pending:probe.surf', n - 1, n);
    },
  });
  window.__surf = brush;
  return brush.activate().then(() => 0);
}"""

MODEL_BOX_JS = """() => {
  const p = editModel.worldPositions;
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[i + k]); hi[k] = Math.max(hi[k], p[i + k]); }
  const c = lo.map((v, k) => (v + hi[k]) / 2), s = (hi[1] - lo[1]) / 10;
  return { min: c.map((v) => v - s), max: c.map((v) => v + s) };
}"""


class SurfaceBrush(E2ETest):
    def prepare(self):
        ws_import()

    def ctrl_stroke(self):
        self.page.keyboard.down("Control")
        self.center_stroke(dx=30, oy=-40)
        self.page.keyboard.up("Control")

    def test_dabs_report_texels_and_a_stroke_is_one_pending_step(self):
        self.goto_3d()
        cam = self.editor_js("ps.viewer.camera.get()")
        self.editor_js(SURFACE_JS)
        self.wait_editor("uiState.editTool === 'surface' && LiteViewer.activeSurfaceBrush() === 'lowpoly.probe.surf'", 5, "brush active")
        self.assertEqual(self.editor.text_content("#touchup-tool-name").strip(), "Surf")
        self.assertEqual(self.editor_js("ps.viewer.camera.get()"), cam, "turning the brush on moved the view")
        self.editor_js("() => { LiteViewer.setBrushOptions({ size: 40, mirrorX: false }); return 0; }")
        self.center_stroke(dx=30, oy=-40)
        self.wait_editor("window.__strokes.length === 1 && ps.pending.count() === 1", 5, "the stroke recorded")
        st = self.editor_js("window.__strokes[0]")
        dabs = self.editor_js("window.__dabs")
        self.assertEqual(st["mode"], "erase")
        w, h = st["size"]
        pairs = list(zip(st["texels"][0::2], st["texels"][1::2]))
        self.assertGreater(len(pairs), 0)
        self.assertEqual(len(pairs), len(set(pairs)), "a texel reported twice in one stroke")
        self.assertTrue(all(0 <= x < w and 0 <= y < h for x, y in pairs))
        # the dabs hand over only the texels new to the stroke: together they are the stroke
        from_dabs = [(d["texels"][i], d["texels"][i + 1]) for d in dabs for i in range(0, len(d["texels"]), 2)]
        self.assertEqual(sorted(from_dabs), sorted(pairs))
        self.assertEqual(st["dabs"], len(dabs))
        self.assertTrue(all(d["points"] == 1 and d["mode"] == "erase" for d in dabs))
        # the brush's tint shows while the stroke is drawn and goes at release
        self.assertTrue(self.editor_js("window.__tinted"))
        self.assertFalse(self.editor_js("LiteViewer.getTextureOverlays().some((o) => o.key.startsWith('surface:'))"))
        # one stroke, one Undo step
        self.focus_editor()
        self.page.keyboard.press("Control+z")
        self.wait_editor("ps.pending.count() === 0 && window.__shown === 0", 5, "undone")
        self.page.keyboard.press("Control+y")
        self.wait_editor("ps.pending.count() === 1 && window.__shown === 1", 5, "redone")
        # Ctrl swaps the mode for a stroke, both ways; Mirror X dabs the mirrored point too
        self.editor_js("() => { window.__dabs = []; LiteViewer.setBrushOptions({ mirrorX: true }); return 0; }")
        self.ctrl_stroke()
        self.wait_editor("window.__strokes.length === 2", 5, "the Ctrl stroke")
        self.assertEqual(self.editor_js("window.__strokes[1].mode"), "restore")
        self.assertTrue(self.editor_js("window.__dabs.length > 0 && window.__dabs.every((d) => d.points === 2)"))
        self.assertTrue(self.editor_js("window.__surf.mode('restore')"))
        self.assertEqual(self.editor_js("window.__surf.mode()"), "restore")
        self.ctrl_stroke()
        self.wait_editor("window.__strokes.length === 3", 5, "the Ctrl stroke from Restore")
        self.assertEqual(self.editor_js("window.__strokes[2].mode"), "erase")
        self.assertFalse(self.editor_js("window.__surf.mode('nope')"))
        self.assertEqual(self.editor_js("ps.viewer.camera.get()"), cam, "painting moved the view")
        # the tool off: the view stops painting; remove() drops the brush
        self.editor_js("() => { setActiveEditTool('orbit'); return 0; }")
        self.wait_editor("uiState.editTool === 'orbit'", 5, "tool off")
        self.editor_js("() => window.__surf.remove().then(() => { LiteViewer.setBrushOptions({ mirrorX: false }); return 0; })")
        self.assertIsNone(self.editor_js("LiteViewer.getSurfaceBrushInfo('lowpoly.probe.surf')"))


class CameraApi(E2ETest):
    def prepare(self):
        ws_import()

    def test_views_fit_and_read_back(self):
        self.goto_3d()
        c0 = self.editor_js("ps.viewer.camera.get()")
        self.assertEqual(sorted(c0), ["azimuth", "distance", "elevation", "ortho", "target"])
        self.assertEqual(self.editor_js("ps.viewer.camera.views"), ["front", "right", "back", "left", "top", "under"])
        # a named view keeps the point the view turns around and its distance
        self.editor_js("() => ps.viewer.camera.view('back')")
        c1 = self.editor_js("ps.viewer.camera.get()")
        self.assertAlmostEqual(c1["azimuth"], 180, delta=0.01)
        self.assertAlmostEqual(c1["elevation"], 0, delta=0.01)
        self.assertAlmostEqual(c1["distance"], c0["distance"], delta=1e-4)
        for a, b in zip(c1["target"], c0["target"]):
            self.assertAlmostEqual(a, b, delta=1e-5)
        self.editor_js("() => ps.viewer.camera.view({ elevation: 30, azimuth: 45 })")
        c2 = self.editor_js("ps.viewer.camera.get()")
        self.assertAlmostEqual(c2["elevation"], 30, delta=0.01)
        self.assertAlmostEqual(c2["azimuth"], 45, delta=0.01)
        # fit: the box's centre becomes the target and a small box comes close, from the view asked for
        box = self.editor_js(MODEL_BOX_JS)
        self.assertTrue(self.editor_js("(b) => ps.viewer.camera.fit(b, { view: 'front' })", box))
        c3 = self.editor_js("ps.viewer.camera.get()")
        for k in range(3):
            self.assertAlmostEqual(c3["target"][k], (box["min"][k] + box["max"][k]) / 2, delta=1e-4)
        self.assertLess(min(c3["azimuth"], 360 - c3["azimuth"]), 0.01)
        self.assertLess(c3["distance"], c0["distance"])
        # without a view the direction is kept
        self.editor_js("() => ps.viewer.camera.view('left')")
        self.assertTrue(self.editor_js("(b) => ps.viewer.camera.fit(b)", box))
        self.assertAlmostEqual(self.editor_js("ps.viewer.camera.get()")["azimuth"], 270, delta=0.01)
        # the flat view too
        self.editor_js("() => { LiteViewer.setOrthoMode(true); return 0; }")
        self.assertTrue(self.editor_js("(b) => ps.viewer.camera.fit(b, { view: 'right' })", box))
        c4 = self.editor_js("ps.viewer.camera.get()")
        self.assertTrue(c4["ortho"])
        self.assertAlmostEqual(c4["azimuth"], 90, delta=0.01)
        self.editor_js("() => { LiteViewer.setOrthoMode(false); return 0; }")
        # reading doesn't move it; a name it doesn't know is refused
        self.assertEqual(self.editor_js("ps.viewer.camera.get()"), self.editor_js("ps.viewer.camera.get()"))
        self.allow_console(r"editorCameraAngles")
        err = self.editor_js("() => ps.viewer.camera.view('sideways').then(() => '', (e) => String(e?.message || e))")
        self.assertTrue(err)
