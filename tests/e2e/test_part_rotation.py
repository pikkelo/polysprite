"""XYZ part rotation through real gizmo drags, precision fields, history and Apply."""
import math
from pathlib import Path

from harness import ARTIFACTS_DIR, ws_import
from test_parts import PartsBase, ST


class PartRotation(PartsBase):
    viewport = {"width": 1366, "height": 768}

    def _start(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press("m")
        self.wait_editor("uiState.editTool === 'sculpt_grab'", 5)
        self.editor.click('.grab-mode-btn[data-grab-mode="part"]')
        self.wait_editor(f"{ST}.on && {ST}.parts.length >= 1", 5)
        self.editor_js("(id) => LiteViewer.selectToolPart(id, true)", self._body())
        self.wait_editor(f"!!{ST}.gizmo", 5)
        self.editor_js("LiteViewer.setCameraView(25, 35)")

    def _positions(self):
        return self.editor_js("Array.from(editModel.worldPositions)")

    def _selection(self):
        return self.editor_js("""() => {
          const set = partTool.byId.get(partTool.sel);
          return {center: ptCenter(set).toArray(), vertices: set.clusters.flatMap(c => editModel.clusterMembersList[c])};
        }""")

    def _assert_rotated(self, before, selection, axis, degrees):
        after = self._positions()
        selected = set(selection["vertices"])
        center = selection["center"]
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        # Right-handed axis rotation, independent of the editor's quaternion code.
        a, b = [(1, 2), (2, 0), (0, 1)][axis]
        for v in range(len(before) // 3):
            expected = before[v * 3:v * 3 + 3]
            if v in selected:
                u, w = expected[a] - center[a], expected[b] - center[b]
                expected[a], expected[b] = center[a] + u*c-w*s, center[b] + u*s+w*c
            for i in range(3):
                self.assertAlmostEqual(after[v*3+i], expected[i], delta=2e-5,
                                       msg=f"axis {axis}, vertex {v}, coordinate {i}")
        return after

    def _shot(self, state):
        folder = Path(ARTIFACTS_DIR) / "part-rotation"
        folder.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(folder / f"{self.kind}-{state}.png"))

    def test_precision_xyz_undo_redo_apply_reload(self):
        self._start()
        self._shot("selected")
        self.editor.click("#part-more > summary")
        self._shot("precision")
        for axis, name in enumerate("xyz"):
            before = self._positions()
            selection = self._selection()
            self.editor.fill(f"#part-turn-{name}", "90")
            self.editor.press(f"#part-turn-{name}", "Enter")
            self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {axis+1}", 5)
            after = self._assert_rotated(before, selection, axis, 90)
            self.assertEqual(self.editor.input_value(f"#part-turn-{name}"), "0")
            self.focus_editor()
            self.page.keyboard.press("Control+z")
            self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {axis}", 5)
            self.assertEqual(self._positions(), before)
            self.page.keyboard.press("Control+y")
            self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {axis+1}", 5)
            self.assertEqual(self._positions(), after)
        self.editor.click("#part-more > summary")
        expected = sorted(zip(after[::3], after[1::3], after[2::3]))
        self._apply()
        self.reload_app()
        self.goto_3d()
        self.wait_mesh_loaded()
        applied = self._positions()
        actual = sorted(zip(applied[::3], applied[1::3], applied[2::3]))
        self.assertEqual(len(actual), len(expected))
        for p, q in zip(actual, expected):
            for a, b in zip(p, q):
                self.assertAlmostEqual(a, b, delta=2e-4)

    def test_xyz_rings_snap_and_keep_pivot(self):
        self._start()
        # Exercise model-space rotation even when the displayed group is turned.
        self.editor_js("currentGroup.rotateY(0.3)")
        for axis, name in enumerate("xyz"):
            before = self._positions()
            selection = self._selection()
            points = self.editor_js("""(axis) => {
              ptTick();
              const g = partTool.gizmo;
              for (let i = 0; i < 64; i++) {
                const t = (i + 0.35) / 64 * Math.PI * 2;
                const start = ptScreen(ptRingPoint(axis, t).applyMatrix4(g.matrixWorld));
                if (ptHandleAt(start.x, start.y) !== `ring-${axis}`) continue;
                const end = ptScreen(ptRingPoint(axis, t + 0.6).applyMatrix4(g.matrixWorld));
                return {start, end};
              }
              return null;
            }""", name)
            self.assertIsNotNone(points, f"{name} ring has a selectable arc")
            self.page.keyboard.down("Shift")
            try:
                self.editor_stroke(points["start"]["x"], points["start"]["y"], points["end"]["x"], points["end"]["y"])
            finally:
                self.page.keyboard.up("Shift")
            self.wait_editor(f"LiteViewer.getUnsavedEditCount().count === {axis+1}", 5)
            self._assert_rotated(before, selection, axis, -30 if axis == 1 else 30)
        self._shot("rotated")
        self.editor_js("LiteViewer.selectToolPart(null, true)")
        self._shot("unselected")

    def test_edge_on_ring_does_not_capture_translation(self):
        self._start()
        self.editor_js("LiteViewer.setCameraView(0, 0)")
        self.wait_editor("!partTool.gizmo.getObjectByName('ring-x').visible && !partTool.gizmo.getObjectByName('ring-y').visible", 5)
        self.assertTrue(self.editor_js("partTool.gizmo.getObjectByName('ring-z').visible"))
        self.assertEqual(self._count(), 0)
