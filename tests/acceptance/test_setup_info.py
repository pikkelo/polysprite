"""Setup guards through the native models-root route."""
from pathlib import Path
import re
import tomllib

import pytest

from regressions import ExpectedRegression
from test_projects_manage import LITE, api

MODELS_ROOT = "/api/setup/models-root"
ROOT = Path(__file__).resolve().parents[2]


def model_manifest():
    models = {}
    for path in sorted((ROOT / "plugins").glob("*/plugin.toml")):
        with path.open("rb") as manifest:
            models.update(tomllib.load(manifest).get("models", {}))
    return models


def test_shape_model_slots_match_native_worker():
    native = (ROOT / "src-tauri/crates/gpu/src/hy3d.rs").read_text(encoding="utf-8")
    slots = tuple(
        re.search(rf'const {name}: &str = "([^"\n]+)";', native).group(1)
        for name in ("DINO_FILE", "DIT_FILE", "VAE_FILE")
    )
    files = model_manifest()["hy3d_shape"]["files"]
    assert slots == tuple(file["path"] for file in files)
