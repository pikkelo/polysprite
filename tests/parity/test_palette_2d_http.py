"""Per-asset palette and My palettes contracts on the concept plugin."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_contracts import ROOT, StudioServer  # noqa: E402

API = "/api/plugins/concept"
PALETTE_API = "/api/plugins/palette"
STRIPS = ROOT / "app" / "assets" / "palettes"


class PaletteHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer()
        cls.addClassCleanup(cls.srv.close)
        cls.srv.reset_workspace("character")

    def call(self, method, route, body=None, status=200, base=API):
        code, _, result = self.srv.json(method, base + route, body)
        self.assertEqual(code, status, result)
        return result

    def test_classic_choices_have_the_strip_colors_and_display_names(self):
        choices = self.call("GET", "/palette/choices")
        classic = {entry["id"]: entry for entry in choices["classic"]}
        self.assertEqual(len(classic), 57)
        self.assertEqual(choices["none"], {"source": "none"})
        self.assertEqual(classic["resurrect-64-1x"]["name"], "Resurrect 64")
        names = [entry["name"] for entry in choices["classic"]]
        self.assertEqual(names, sorted(names, key=str.casefold))
        for path in STRIPS.glob("*.png"):
            with self.subTest(strip=path.stem), Image.open(path) as image:
                data = image.convert("RGB").tobytes()
                colors = { "#" + data[i:i + 3].hex() for i in range(0, len(data), 3) }
                entry = classic[path.stem]
                self.assertEqual(set(entry["colors"]), colors)
                self.assertEqual(entry["colors"], [c for ramp in entry["ramps"] for c in ramp["colors"]])
        self.call("GET", "/palette/choices?n=4", status=400)

    def test_saved_palettes_keep_authored_ramps_through_rename_and_restore(self):
        ramps = [{"name": "Coat", "colors": ["#abcdef", "#123456"], "anchors": ["#abcdef", "#000000"]}]
        created = self.call("POST", "/my-palettes/save", {"name": "Cloth", "ramps": ramps}, base=PALETTE_API)
        pid = created["id"]
        renamed = self.call("POST", "/my-palettes/rename", {"id": pid, "name": "Cloak"}, base=PALETTE_API)
        self.assertEqual(renamed["id"], pid)
        deleted = self.call("POST", "/my-palettes/delete", {"id": pid}, base=PALETTE_API)
        self.assertFalse(any(row["id"] == pid for row in deleted["mine"]))
        self.srv.reset_workspace("character")
        restored = self.call("POST", "/my-palettes/restore", {"token": deleted["undo"]}, base=PALETTE_API)
        self.assertEqual(restored["id"], pid)
        resolved = self.call("POST", "/palette/resolve", {"source": "saved", "origin": {"kind": "mine", "id": pid}})
        self.assertEqual((resolved["name"], resolved["ramps"]), ("Cloak", ramps))


if __name__ == "__main__":
    unittest.main(verbosity=2)
