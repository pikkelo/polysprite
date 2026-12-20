"""What the itch.io model downloads contain; no app, network or models."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".github"))
import runner


class ModelPackages(unittest.TestCase):
    def test_optional_models_stay_out_of_the_main_download(self):
        channels = runner.model_pins(ROOT)
        main, extra = channels["models"], channels["models-extra"]
        for folder in ("anima", "hy3d_shape", "skintokens"):
            self.assertTrue(any(path.startswith(folder + "/") for path in main), folder)
        self.assertIn("anima/adapters/mvpaint.safetensors", main)
        self.assertFalse([path for path in main if path.startswith("hy3d_paint/")])
        self.assertTrue([path for path in extra if path.startswith("hy3d_paint/")])


if __name__ == "__main__":
    unittest.main()
