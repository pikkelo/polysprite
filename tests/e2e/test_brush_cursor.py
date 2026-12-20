"""Brush size changes redraw the existing hover cursor without pointer or edit events."""
from pathlib import Path
from harness import ARTIFACTS_DIR
from test_edit_model import EditModelBase


class BrushCursor(EditModelBase):
    viewport = {"width": 1366, "height": 768}

    def cursor(self):
        return self.editor_js("""() => ({ visible: !!brushRing?.visible, radius: brushRing?.scale.x,
          position: brushRing?.position.toArray(), color: brushRing?.material.color.getHexString(),
          size: LiteViewer.getBrushOptions().size, moves: window.__cursorPointerMoves || 0,
          stroke: !!activeStroke })""")

    def test_stationary_size_keys_and_inputs_preserve_tool_and_edits(self):
        self.goto_3d()
        self.editor_js("""() => {
          window.__cursorPointerMoves = 0;
          renderer.domElement.addEventListener("pointermove", () => window.__cursorPointerMoves++);
        }""")
        edits = self._count()
        texture, positions = self._texture_pixel(), self._positions()
        box = self.canvas_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 20
        self.assertTrue(self.editor_js("p => !!getHitInfo(p.x, p.y)", self.editor_point(x, y)),
                        "the torso hover point must hit the fixture, not the gap between its legs")
        for key, tool in (("b", "paint"), ("e", "erase"), ("s", "sculpt_smooth"), ("t", "transparent")):
            with self.subTest(tool=tool):
                self.editor_js("() => { document.body.tabIndex = -1; document.body.focus(); }")
                self.page.keyboard.press(key)
                self.wait_editor(f"uiState.editTool === '{tool}'", 5, tool)
                self.set_editor_slider("#brush-size", 20)
                self.page.mouse.move(x, y)
                self.wait_editor("brushRing.visible", 5, "brush on the model")
                before = self.cursor()
                if tool == "paint":
                    shots = Path(ARTIFACTS_DIR) / "brush-cursor"
                    shots.mkdir(parents=True, exist_ok=True)
                    self.page.screenshot(path=str(shots / "stationary-before.png"))
                self.page.keyboard.press("]")
                self.wait_until(lambda: self.cursor()["radius"] > before["radius"], 5,
                                "stationary cursor grows with the size shortcut")
                grown = self.cursor()
                if tool == "paint":
                    self.page.screenshot(path=str(shots / "stationary-grown.png"))
                self.assertGreater(grown["size"], before["size"])
                self.assertEqual(grown["moves"], before["moves"])
                self.assertEqual(grown["position"], before["position"])
                self.assertEqual(grown["color"], before["color"])
                self.assertFalse(grown["stroke"])
                self.page.keyboard.press("[")
                self.assertAlmostEqual(self.cursor()["radius"], before["radius"], places=7)
                self.set_editor_slider("#brush-size", 40)
                self.wait_until(lambda: self.cursor()["radius"] > grown["radius"], 5,
                                "stationary cursor follows size input")
                resized = self.cursor()
                self.assertEqual(resized["moves"], before["moves"])
                self.assertEqual(resized["color"], before["color"])
                self.assertEqual(resized["position"], before["position"])
                self.assertEqual(self._count(), edits)
        self.assertEqual(self._texture_pixel(), texture)
        self.assertEqual(self._positions(), positions)
        self.page.mouse.move(1, 1)
        self.wait_editor("!brushRing.visible", 5, "cursor hidden outside viewport")
        self.page.keyboard.press("]")
        self.set_editor_slider("#brush-size", 24)
        self.assertFalse(self.cursor()["visible"], "size changes must not resurrect an outside cursor")
        self.assertEqual(self._count(), edits)
