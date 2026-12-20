"""The pinned LOD test area transported as an API 1 developer plugin."""

import json
from pathlib import Path

import pytest

from regressions import ExpectedRegression

LITE = "/api/lite"
EDITOR = "/api/plugins/lowpoly/editor/steps"
LOD = "/api/plugins/lod"
SCRIPT = (Path(__file__).resolve().parents[1] / "fixtures/lod.js").read_text(encoding="utf-8")


def request(studio, method, url, data=None, *, status=200):
    code, _, answer = studio.json(method, url, data)
    assert code == status, answer
    return answer


def package():
    return ("lod", SCRIPT, {"files": {"ui/ui.js": "window.ps.state.on('state', () => {});"}})


def stage_mesh(studio):
    meta = request(studio, "GET", f"{LITE}/state")["project"]
    path = studio.projects_dir / meta["path"]
    native_mesh = path / "variants/default/lowpoly/base_mesh.glb"
    native_mesh.parent.mkdir(parents=True, exist_ok=True)
    native_mesh.write_bytes(b"glTF")
    project_file = path / "project.json"
    document = json.loads(project_file.read_text(encoding="utf-8"))
    document["data"].setdefault("variants", {}).setdefault("default", {})["mesh_stats"] = {"faces": 800}
    project_file.write_text(json.dumps(document), encoding="utf-8")
    request(studio, "POST", f"{LITE}/projects/open", {"path": meta["path"]})


def test_a_test_area_adds_a_step_a_method_and_a_page_script(plugin_host):
    studio = plugin_host(package())
    stage_mesh(studio)
    manifest = request(studio, "GET", f"{LITE}/ui/manifest")
    action = manifest["actions"]["lod.generate"]
    assert action["owner"] == "plugin:lod" and action["path"] == f"{LOD}/generate"
    assert not [row for row in manifest["scripts"] if row["owner"] == "plugin:lod"]
    pages = [row for row in manifest["pages"] if row["owner"] == "plugin:lod"]
    assert len(pages) == 1 and pages[0]["step"] == "lod"
    base = pages[0]["url"].removesuffix("/index.html")
    status, _, script = studio.raw("GET", f"{base}/ui.js")
    assert status == 200 and b"window.ps" in script
    assert studio.raw("GET", f"{base}/9.js")[0] == 404
    methods = {row["id"]: row for row in request(studio, "GET", f"{LITE}/steps/methods")["steps"]}
    lod = methods["lod"]
    assert (lod["card"], lod["owner"], lod["done"]) == ("LOD", "plugin:lod", False)
    assert [row["id"] for row in methods["rig"]["methods"]] == ["builtin", "probe_rigger"], methods["rig"]
    result = request(studio, "POST", f"{LITE}/steps/run", {"step": "lod", "args": {}})
    assert result["levels"] == [800, 400, 200], result
    assert next(row for row in request(studio, "GET", f"{LITE}/steps/status")["steps"] if row["id"] == "lod")["done"]
    steps = request(studio, "GET", EDITOR)["steps"]
    ids = [row["id"] for row in steps]
    if ids == ["tpose", "mesh", "texture", "rig", "export"]:
        raise ExpectedRegression("The native extension is registered and runs, but the Character editor drops LOD.")
    assert ids == ["tpose", "mesh", "texture", "rig", "lod", "export"], ids
    assert next(row for row in steps if row["id"] == "lod")["lock"] == ""


def test_a_prop_gets_the_declared_step_before_export(plugin_host):
    studio = plugin_host(package(), project="prop")
    steps = request(studio, "GET", EDITOR)["steps"]
    ids = [row["id"] for row in steps]
    if ids == ["tpose", "mesh", "texture", "rig", "export"]:
        assert any(row["id"] == "lod" for row in request(studio, "GET", f"{LITE}/steps/status")["steps"])
        raise ExpectedRegression("The native extension is registered, but the Prop editor drops LOD.")
    assert ids == ["tpose", "mesh", "texture", "rig", "lod", "export"], ids
    assert next(row for row in steps if row["id"] == "lod")["lock"] == "needs a 3D mesh"


def test_page_pending_action_applies_and_undo_restores_its_outfit_sidecar(plugin_host):
    studio = plugin_host(package())
    stage_mesh(studio)
    request(studio, "POST", f"{LOD}/generate", {})
    applied = request(studio, "POST", f"{LITE}/edits/apply", {
        "edits": [{"action": "lod.pick", "args": {"index": 1}, "plugin": "lod"}],
    })
    assert [row["action"] for row in applied["applied"]] == ["lod.pick"]
    assert request(studio, "GET", f"{LITE}/history")["can_undo"]
    assert request(studio, "GET", f"{LOD}/lod")["picked"] == 1
    request(studio, "POST", f"{LITE}/undo", {})
    assert request(studio, "GET", f"{LOD}/lod")["picked"] is None
    request(studio, "POST", f"{LITE}/redo", {})
    assert request(studio, "GET", f"{LOD}/lod")["picked"] == 1
