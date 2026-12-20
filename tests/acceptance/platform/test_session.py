"""Session state through native project and Character action contracts."""

import json
import time

import pytest

from regressions import ExpectedRegression
from test_pipeline_state import stage, state
from test_plugin_ctx_gpu import request

LITE = "/api/lite"
CONCEPT = "/api/plugins/concept"
LOWPOLY = "/api/plugins/lowpoly"
PIXELS = f"{CONCEPT}/pixel-config"


def editor(studio):
    return request(studio, "GET", f"{LOWPOLY}/editor/state")


def variant(studio, ident):
    return next(item for item in editor(studio)["variants"] if item["id"] == ident)


def test_tpose_clear_action(plugin_host):
    studio = plugin_host()
    request(studio, "POST", f"{LOWPOLY}/variants/create", {"name": "Cape"})
    studio_path = state(studio)["project"]["path"]
    doc_file = studio.projects_dir / studio_path / "project.json"
    doc = json.loads(doc_file.read_text(encoding="utf-8"))
    doc["data"]["variants"]["cape"].update(tpose_seed=7, tpose_warning="two figures")
    doc_file.write_text(json.dumps(doc), encoding="utf-8")
    stage(studio, "variants/cape/lowpoly/tpose.png", "variants/default/lowpoly/tpose.png")
    first = variant(studio, "cape")
    assert first["has_tpose"] and (first["tpose_seed"], first["tpose_warning"]) == (7, "two figures")
    version = state(studio)["version"]
    route = f"{LOWPOLY}/tpose/clear"
    result = request(studio, "POST", route, {"variant": "cape"})
    assert "variants" in result
    cape = variant(studio, "cape")
    assert not cape["has_tpose"] and cape.get("tpose_seed") is None and cape.get("tpose_warning") is None
    assert not (doc_file.parent / "variants/cape/lowpoly/tpose.png").exists()
    assert state(studio)["version"] == version + 1
    request(studio, "POST", f"{LOWPOLY}/variants/select", {"variant": "default"})
    assert variant(studio, "default")["has_tpose"]
    request(studio, "POST", route, {})
    assert not variant(studio, "default")["has_tpose"]
    assert request(studio, "POST", route, {"variant": "nope"}, status=404)["code"] == "not_found"
    assert request(studio, "POST", route, {"outfit": "cape"}, status=400)["code"] == "bad_request"


def test_new_project_starts_fresh_and_drops_the_previous_undo(plugin_host):
    studio = plugin_host()
    old = state(studio)["project"]["path"]
    marker = studio.projects_dir / old / "variants/default/lowpoly/stale.glb"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(b"old")
    request(studio, "POST", f"{LOWPOLY}/variants/create", {"name": "Cape"})
    request(studio, "POST", PIXELS, {"max_faces": 100})
    assert request(studio, "GET", f"{LITE}/history")["can_undo"]
    # Wait for the host file watcher's async bump from writing stale.glb directly on disk.
    time.sleep(0.6)
    before = state(studio)["version"]

    prop = request(studio, "POST", f"{LITE}/projects/create", {"kind": "prop", "title": "Next prop"})
    assert state(studio)["version"] == before + 1
    assert prop["path"] != old and (studio.projects_dir / prop["path"] / "project.json").is_file()
    assert marker.read_bytes() == b"old"
    fresh = editor(studio)
    assert fresh["kind"] == "prop"
    assert fresh["character"] == {
        "character_name": "", "gender_tag": "none", "appearance_tags": "", "notes": "",
        "category": "other", "view": "auto",
    }
    assert request(studio, "GET", f"{LITE}/variants") == {"active": "default", "variants": ["default"]}
    prop_default = variant(studio, "default")
    assert not request(studio, "GET", f"{LITE}/history")["can_undo"]

    request(studio, "POST", f"{LITE}/projects/create", {"kind": "character", "title": "Next character"})
    assert state(studio)["version"] == before + 2 and editor(studio)["kind"] == "character"
    character_default = variant(studio, "default")
    status, _, result = studio.json("POST", f"{LITE}/projects/create", {"kind": "spaceship"})
    if status == 200:
        assert result["kind"] == "spaceship" and state(studio)["project"]["kind"] == "spaceship"
    else:
        assert status == 400 and result["code"] == "bad_request"
    assert character_default["name"] == "Default Outfit"
    if prop_default["name"] == "Default Outfit" and "max_faces" not in prop_default and "max_faces" not in character_default:
        raise ExpectedRegression("New Prop receives the Character variant label and both kinds omit their default face budget.")
    assert (prop_default["name"], prop_default["max_faces"]) == ("Default Variant", 1500)
    assert character_default["max_faces"] == 3000
    if status == 200:
        raise ExpectedRegression("F2-017: the pinned host still creates an unregistered project kind.")
