"""Settings checks."""
import json

import pytest

from regressions import ExpectedRegression
from test_projects_manage import CONCEPT, LITE, api

HEURISTICS = LITE + "/settings/heuristics"


def test_gpu_memory_tier_survives_restart(host):
    path = LITE + "/settings"
    key = "gpu_memory_tier"
    env = {"POLYSPRITE_GPU_MEMORY_TIER": ""}
    studio = host(extra_env=env)
    choices = api(studio, "GET", LITE + "/gpu/memory")["choices"]
    assert choices
    for choice in choices:
        tier = choice["value"]
        api(studio, "POST", path, {key: tier})
        assert api(studio, "GET", path)["settings"][key] == tier
        assert api(studio, "GET", LITE + "/vram")["tier"]["setting"] == tier
        studio.close()
        studio = host(extra_env=env)
        assert api(studio, "GET", path)["settings"][key] == tier
        assert api(studio, "GET", LITE + "/vram")["tier"]["setting"] == tier
    api(studio, "POST", path, {key: "unknown"}, status=400)
    assert api(studio, "GET", path)["settings"][key] == tier
    studio.close()
    override = choices[0]["value"]
    studio = host(extra_env={"POLYSPRITE_GPU_MEMORY_TIER": override})
    assert api(studio, "GET", LITE + "/vram")["tier"]["setting"] == override
    assert api(studio, "GET", path)["settings"][key] == tier


def test_settings_changes_preserve_the_last_apply(studio):
    studio.reset_workspace("character")
    api(studio, "POST", LITE + "/edits/apply", {"edits": [
        {"action": "character.meta", "args": {"character_name": "Applied name"}, "plugin": "concept"},
    ]})
    history = LITE + "/history"
    before = api(studio, "GET", history)
    assert before["can_undo"]
    for path, body in (
        ("/api/settings/engine-log", {"enabled": True}),
        (HEURISTICS, {"id": "uv_layout_prop", "value": "axis"}),
        (LITE + "/plugins/settings", {"name": "lowpoly", "key": "paint_backend", "value": "hunyuan"}),
        (LITE + "/plugins/settings", {"name": "lowpoly", "key": "paint_resolution_hunyuan", "value": 1024}),
    ):
        api(studio, "POST", path, body)
        assert api(studio, "GET", history) == before
    api(studio, "POST", LITE + "/undo", {})
    assert api(studio, "GET", CONCEPT + "/state")["character"]["character_name"] != "Applied name"
