"""Apply validation, rollback and ordering exercised through the native coordinator."""
import io
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from bundled_plugins import textured_box_glb
from regressions import ExpectedRegression
from test_backend_contracts import make_png_bytes
from test_history import PLUGIN, faces, history, history_host
from test_mesh_project import sphere
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, stage_project

APPLY = LITE + "/edits/apply"
AUDIT = "/api/plugins/probe-rebuild-audit/texture-post"


@pytest.fixture
def apply_project(history_host):
    marker = open_path(history_host) / "variants/default/lowpoly/marker.txt"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("before", encoding="utf-8")
    return history_host, marker


def apply_edits(server, surface, joints, *, joint_action="joints", status=200):
    return api(server, "POST", LITE + "/edits/apply", {"edits": [
        {"action": "probe_history.surface", "args": surface, "plugin": "probe-history"},
        {"action": f"probe_history.{joint_action}", "args": joints, "plugin": "probe-history"},
    ]}, status=status)


def test_apply_validates_every_payload_before_writing(apply_project):
    server, marker = apply_project
    outcome = apply_edits(server, {}, {"unknown": 1}, status=400)
    assert outcome["code"] == "bad_request"
    assert api(server, "GET", PLUGIN + "/apply-calls")["calls"] == []
    assert marker.read_text(encoding="utf-8") == "before"
    assert not history(server)["can_undo"]


def test_apply_failure_before_rebuild_restores_files_and_state(apply_project):
    server, marker = apply_project
    outcome = apply_edits(server, {}, {}, joint_action="fail_joints", status=400)
    assert outcome["detail"] == "rig failed"
    assert api(server, "GET", PLUGIN + "/apply-calls")["calls"] == ["mesh.save_edits"]
    assert marker.read_text(encoding="utf-8") == "before"
    assert faces(server) == 3000
    assert not history(server)["can_undo"]
    if "rolled_back" not in outcome:
        raise ExpectedRegression("Apply restored both writes but omitted the rollback indicator")
    assert outcome["rolled_back"]


def test_apply_order_and_history_are_shared_with_direct_calls(apply_project):
    server, _ = apply_project
    apply_edits(server, {}, {})
    calls = api(server, "GET", PLUGIN + "/apply-calls")["calls"]
    assert calls == ["mesh.save_edits", "rig.joints.apply"]
    assert history(server)["can_undo"]


def tagged_mark(value, owner="probe-history"):
    edit = {"action": "probe_history.mark", "args": {"v": value}}
    if owner is not None:
        edit["plugin"] = owner
    return edit


def test_apply_runs_a_tagged_edit_of_the_plugin_that_owns_it(apply_project):
    studio, marker = apply_project
    result = api(studio, "POST", APPLY, {"edits": [tagged_mark(2)]})
    assert [entry["action"] for entry in result["applied"]] == ["probe_history.mark"]
    assert api(studio, "GET", PLUGIN + "/apply-calls")["calls"] == [{"v": 2, "variant": "default"}]
    assert marker.read_text(encoding="utf-8") == "before"


@pytest.mark.parametrize(("edit", "detail", "observed", "executions"), [
    (tagged_mark(1, None), "The edit 'probe_history.mark' doesn't say which plugin queued it.", (200, None, None), 2),
    (tagged_mark(1, "other"), "This edit names an action that isn't other's.", (200, None, None), 2),
    ({"action": "rig.accept", "args": {"candidate_id": "x"}, "plugin": "probe-history"},
     "This edit names an action that isn't probe-history's.",
     (409, "stale", "That rig preview is no longer available. Generate it again."), 1),
    ({"action": "texture.bake", "args": {}, "plugin": "probe-history"},
     "This edit names an action that isn't probe-history's.", (400, "bad_request", "No low-poly mesh loaded."), 1),
    ({"action": "nope.none", "args": {}, "plugin": "probe-history"},
     "This edit names an action that isn't probe-history's.", (404, "not_found", "Unknown tool 'nope.none'."), 0),
])
def test_apply_refuses_an_edit_its_plugin_doesnt_own(apply_project, edit, detail, observed, executions):
    studio, marker = apply_project
    status, _, result = studio.json("POST", APPLY, {"edits": [tagged_mark(1), edit]})
    calls = api(studio, "GET", PLUGIN + "/apply-calls")["calls"]
    assert marker.read_text(encoding="utf-8") == "before" and not history(studio)["can_undo"]
    received = (status, result.get("code"), result.get("detail"))
    if received == observed and calls == [{"v": 1, "variant": "default"}] * executions:
        if status == 200:
            assert [entry["action"] for entry in result["applied"]] == ["probe_history.mark", "probe_history.mark"]
        raise ExpectedRegression("Grouped Apply ignores the plugin tag on the individual edit")
    assert received == (403, "forbidden", detail), result
    assert calls == []


@pytest.fixture
def rebuild_project(host):
    def start(*, painted, existing_bake=False):
        def prepare(server):
            fixture = Path(__file__).parent / "fixtures/probe-rebuild-audit"
            shutil.copytree(fixture, server.data_dir / "plugins-dev" / fixture.name)

        studio = host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})
        assert api(studio, "POST", LITE + "/plugins/enable", {"name": "probe-rebuild-audit"})["state"] == "on"
        view = "views/painted/view_0.png"
        before = sphere(8)
        files = {
            MESH: before,
            MESH.with_name("base_mesh.glb"): before,
            MESH.with_name("hp_mesh.glb"): sphere(16),
            MESH.parent / view: painted,
            MESH.with_name("mv_views.json"): json.dumps([{"file": view}]).encode(),
        }
        if existing_bake:
            baked = textured_box_glb()
            files.update({MESH.with_name(name): baked for name in ("baked_raw.glb", "textured_mesh.glb")})
        stage_project(studio.projects_dir, "Rebuild", files=files)
        studio.open_project("Rebuild")
        return studio, open_path(studio) / MESH.parent, before

    return start


def test_clear_paint_layer_untextured_and_textured(rebuild_project):
    studio, directory, low_poly = rebuild_project(painted=make_png_bytes())
    assert api(studio, "GET", LOWPOLY + "/editor/state")["variants"][0]["paint_layer_texels"] == 0
    layer = directory / "paint_layer.npz"
    buf = io.BytesIO()
    np.savez(buf, paint=np.array([[[255, 0, 0, 255], [0, 0, 0, 0]]], dtype=np.uint8))
    layer.write_bytes(buf.getvalue())
    assert api(studio, "GET", LOWPOLY + "/editor/state")["variants"][0]["paint_layer_texels"] > 0
    patch = LOWPOLY + "/texture/patch"
    cleared = api(studio, "POST", patch, {"variant": "default", "reset": True})
    assert not layer.exists() and cleared["variant"] == "default"
    assert cleared["mesh_url"].startswith(LOWPOLY + "/asset/variant/uv_mesh.glb?")
    assert studio.raw("GET", cleared["mesh_url"])[2] == low_poly
    state_after = api(studio, "GET", LOWPOLY + "/editor/state")
    assert state_after["variants"][0]["id"] == "default"
    assert state_after["variants"][0]["paint_layer_texels"] == 0

    raw = textured_box_glb()
    (directory / "baked_raw.glb").write_bytes(raw)
    layer.write_bytes(b"x")
    redrawn = api(studio, "POST", patch, {"reset": True})
    calls = api(studio, "GET", AUDIT)["calls"]
    assert [call["variant"] for call in calls] == ["default"] and not layer.exists()
    assert redrawn["mesh_url"].startswith(LOWPOLY + "/asset/variant/textured_mesh.glb?")
    final = (directory / "textured_mesh.glb").read_bytes()
    assert studio.raw("GET", redrawn["mesh_url"])[2] == final

    layer.write_bytes(b"x")
    marker = studio.data_dir / "plugin-data/probe-rebuild-audit/fail-texture-post.txt"
    marker.touch()
    status, _, failure = studio.json("POST", patch, {"reset": True})
    assert [call["variant"] for call in api(studio, "GET", AUDIT)["calls"]] == ["default", "default"]
    assert layer.read_bytes() == b"x"
    assert (directory / "baked_raw.glb").read_bytes() == raw
    assert (directory / "textured_mesh.glb").read_bytes() == final
    assert status == 500 and "post failed" in failure["detail"], failure


def rebuild_edit():
    return {"action": "mesh.redecimate", "args": {}, "plugin": "lowpoly"}


@pytest.mark.parametrize("through_apply", [False, True])
def test_rebuild_rebake_failure_keeps_mesh_and_can_undo(rebuild_project, through_apply):
    studio, variant_dir, before = rebuild_project(painted=b"existing view")
    if through_apply:
        [ran] = api(studio, "POST", APPLY, {"edits": [rebuild_edit()]})["applied"]
        assert ran["action"] == "mesh.redecimate"
        result = ran["result"]
    else:
        result = api(studio, "POST", LOWPOLY + "/mesh/redecimate", {})
    assert result["partial"] and result["failed_step"] == "re-bake"
    assert (variant_dir / MESH.name).read_bytes() != before
    assert (variant_dir / "views/painted/view_0.png").read_bytes() == b"existing view"
    assert history(studio)["can_undo"]
    api(studio, "POST", LITE + "/undo", {})
    assert (variant_dir / MESH.name).read_bytes() == before
    assert (variant_dir / "base_mesh.glb").read_bytes() == before


def test_apply_rebuild_rebakes_the_views_once(rebuild_project):
    studio, variant_dir, _ = rebuild_project(painted=make_png_bytes())
    [ran] = api(studio, "POST", APPLY, {"edits": [rebuild_edit()]})["applied"]
    assert ran["action"] == "mesh.redecimate"
    assert ran["result"]["ok"] and not ran["result"].get("partial", False), ran
    assert (variant_dir / "baked_raw.glb").is_file() and (variant_dir / "textured_mesh.glb").is_file()
    calls = [{"variant": "default", "tex_size": 512}]
    assert api(studio, "GET", AUDIT)["calls"] == calls
    api(studio, "POST", APPLY, {"bake": {"cos_exp": 3.0}}, status=400)
    assert api(studio, "GET", AUDIT)["calls"] == calls


@pytest.mark.parametrize("rebuild", [False, True])
def test_apply_size_and_shading_is_drawn_once(rebuild_project, rebuild):
    studio, variant_dir, before = rebuild_project(painted=make_png_bytes(), existing_bake=True)
    args = {"tex_cfg": {"tex_size": 64}}
    edits = [{"action": "texture.set_cfg", "args": args, "plugin": "lowpoly"}]
    if rebuild:
        args["redraw"] = False
        edits.append(rebuild_edit())
    code, _, result = studio.json("POST", APPLY, {"edits": edits})
    if rebuild and code == 400 and result["detail"] == "arguments has an unknown property 'redraw'":
        assert (variant_dir / MESH.name).read_bytes() == before
        assert api(studio, "GET", AUDIT)["calls"] == [] and not history(studio)["can_undo"]
        raise ExpectedRegression("Apply refuses redraw=false before writing the requested texture size or rebuilding")
    assert code == 200, result
    assert [item["action"] for item in result["applied"]] == [edit["action"] for edit in edits]
    assert all(not item["result"].get("partial", False) for item in result["applied"])
    variant = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    assert variant["tex_cfg"]["tex_size"] == 64 and variant["atlas_info"]["width"] == 64
    assert api(studio, "GET", AUDIT)["calls"] == [{"variant": "default", "tex_size": 64}]
