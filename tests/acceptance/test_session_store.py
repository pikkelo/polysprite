"""Session storage contracts through the native project and history APIs."""
import base64
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import io
import json
import os
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_backend_contracts import make_png_bytes
from test_history import PLUGIN, faces, history, history_host, hold_project
from test_projects_manage import CONCEPT, LOWPOLY, LITE, api, character_name, open_path, project, stage_project


def project_data(studio):
    return api(studio, "GET", LITE + "/state")["project"]["data"]


_BAD_PLUGIN_DATA = pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="F2-141")


def test_an_untouched_new_project_writes_nothing_and_leaves_nothing(studio):
    studio.reset_workspace("character")
    first = open_path(studio)
    # CONTRACTS section 51 requires the initialized envelope before publication.
    envelope = json.loads((first / "project.json").read_text(encoding="utf-8"))
    assert envelope["untitled"] and envelope["kind"] == "character"
    visible = api(studio, "GET", LITE + "/projects")["entries"]
    exists = api(studio, "GET", CONCEPT + "/state")["project"]["exists"]

    studio.reset_workspace("prop")
    prop = open_path(studio)
    remembered = studio.data_dir / "last_project.txt"
    before_edit = remembered.read_text(encoding="utf-8").strip() if remembered.exists() else ""
    character_name(studio, "Crate")
    prop = open_path(studio)
    prop_envelope = json.loads((prop / "project.json").read_text(encoding="utf-8"))
    assert prop_envelope["kind"] == "prop"
    assert prop_envelope["data"]["character"]["character_name"] == "Crate"
    rows = api(studio, "GET", LITE + "/projects")["entries"]
    names = [row["path"] for row in rows if row["kind"] == "project"]
    assert not first.exists() and before_edit in ("", "Untitled prop")
    assert visible == []
    assert names == ["Crate"]


def test_new_projects_get_free_untitled_names_and_never_reuse_a_folder(studio):
    root = studio.projects_dir
    reserved = root / "First" / "Untitled character"
    reserved.mkdir(parents=True, exist_ok=True)
    create = LITE + "/projects/create"
    first = api(studio, "POST", create, {"kind": "character", "folder": "First"})["path"].split("/")[-1]
    assert first != reserved.name and reserved.is_dir() and not any(reserved.iterdir())

    second_root = root / "Second"
    envelope = second_root / reserved.name / "project.json"
    envelope.parent.mkdir(parents=True)
    envelope.write_bytes(b"{}")
    second_slot = second_root / "Untitled character 2"
    second_slot.mkdir(exist_ok=True)
    notes = second_slot / "notes.txt"
    notes.write_bytes(b"someone's")
    second = api(studio, "POST", create, {"kind": "character", "folder": "Second"})["path"].split("/")[-1]
    assert second not in {reserved.name, second_slot.name}
    assert envelope.read_bytes() == b"{}" and notes.read_bytes() == b"someone's"
    assert (second_root / second / "project.json").is_file()
    dropped = not (root / "First" / first).exists()
    if (first, second) == ("Untitled", "Untitled") or not dropped:
        raise ExpectedRegression(f"Reservation titles were {first!r} and {second!r}; previous reservation removed: {dropped}")
    assert (first, second) == ("Untitled character 2", "Untitled character 3")
    assert dropped


def test_open_refuses_damaged_or_missing_projects_and_keeps_the_open_one(studio):
    stage_project(studio.projects_dir, "Current", files={"variants/default/lowpoly/marker.txt": b""},
                  data={"meta": {"prompt": "alpha"}})
    studio.open_project("Current")
    old = open_path(studio)
    broken = studio.projects_dir / "Broken"
    broken.mkdir()
    (broken / "project.json").write_text("[]", encoding="utf-8")
    damaged = api(studio, "POST", LITE + "/projects/open", {"path": "Broken"}, status=400)
    missing = api(studio, "POST", LITE + "/projects/open", {"path": "Nowhere"}, status=404)
    assert open_path(studio) == old and (old / "project.json").is_file()
    assert "missing or damaged" in damaged["detail"]
    assert "no project called" in missing["detail"]


def test_agents_cannot_switch_projects_under_the_users_pending_edits(studio):
    current, target = "Working", "Other"
    for title in (target, current):
        project(studio, title)
    pending = LITE + "/projects/pending"
    open_project = LITE + "/projects/open"
    agent = {"X-Polysprite-Actor": "agent"}

    def agent_open(path):
        return studio.json("POST", open_project, {"path": path}, headers=agent)

    api(studio, "POST", pending, {"path": current, "count": 3})
    status, _, error = agent_open(target)
    assert status == 409 and error["code"] == "pending_edits" and "3 edits waiting for Apply" in error["detail"]
    assert error["fix"] == {"needs_user_ok": True}
    status, _, other_actor = studio.json("POST", open_project, {"path": target}, headers={"X-Polysprite-Actor": "plugin:sprite"})
    assert status in (403, 409) and other_actor["code"] in ("forbidden", "pending_edits")
    assert open_path(studio).name == current

    api(studio, "POST", pending, {"path": current, "count": 0})
    assert agent_open(target)[0] == 200
    api(studio, "POST", pending, {"path": target, "count": 3})
    assert agent_open(current)[0] == 409
    api(studio, "POST", pending, {"path": target, "count": 0})
    assert agent_open(current)[0] == 200
    api(studio, "POST", pending, {"path": current, "count": 2})
    assert agent_open(target)[0] == 409
    assert api(studio, "POST", open_project, {"path": target})["path"] == target
    assert agent_open(current)[0] == 200


def test_project_names_keep_case_and_spaces(studio):
    for text, expected in (("  My  Knight ", "My Knight"), ("Dr. Kat.", "Dr. Kat")):
        out = project(studio, text)
        assert out["path"] == expected and out["title"] == expected
    api(studio, "POST", LITE + "/projects/create", {"kind": "character", "title": "a:b"}, status=400)


def test_store_state_survives_module_reload(host, tmp_path):
    sandbox = tmp_path / "workspace"
    studio = host(sandbox=sandbox)
    stage_project(studio.projects_dir, "Keep", files={"variants/default/lowpoly/marker.txt": b""},
                  data={"meta": {"prompt": "kept"}})
    studio.open_project("Keep")
    assert project_data(studio)["meta"]["prompt"] == "kept"
    studio.close()

    restarted = host(sandbox=sandbox, skip_ws_prune=False)
    assert open_path(restarted).name == "Keep"
    assert project_data(restarted)["meta"]["prompt"] == "kept"


def test_python_apply_undo_redo_restores_files_and_state(history_host):
    studio = history_host
    file = open_path(studio) / "variants/default/f2-history/model.txt"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"before")
    api(studio, "POST", LITE + "/edits/apply", {
        "edits": [{"action": "f2_history.rewrite_mesh", "args": {"faces": 100, "text": "after"}, "plugin": "f2-history"}],
    })
    assert history(studio)["can_undo"]
    api(studio, "POST", LITE + "/undo", {})
    assert file.read_bytes() == b"before" and faces(studio) == 3000
    api(studio, "POST", LITE + "/redo", {})
    assert file.read_bytes() == b"after" and faces(studio) == 100
    assert not history(studio)["can_redo"]


def test_summary_artifact_revisions_stay_stable_until_files_change(history_host):
    studio = history_host
    mesh = "variants/default/lowpoly/uv_mesh.glb"
    tpose = "variants/default/lowpoly/tpose.png"
    stage_project(studio.projects_dir, "Revisions", files={mesh: b"mesh", tpose: make_png_bytes()})
    studio.open_project("Revisions")
    root = open_path(studio)

    def urls():
        state = api(studio, "GET", LOWPOLY + "/editor/state")
        row = next(variant for variant in state["variants"] if variant["id"] == state["active_variant"])
        mesh_url = row["mesh_assets"]["lp"]
        revision = parse_qs(urlsplit(mesh_url).query)["revision"][0]
        return revision, mesh_url, row["tpose_url"]

    before_revision, before_mesh, before_tpose = urls()
    api(studio, "POST", PLUGIN + "/write-meta", {"meta": {"unrelated": True}})
    assert urls() == (before_revision, before_mesh, before_tpose)

    mesh_file = root / mesh
    info = mesh_file.stat()
    os.utime(mesh_file, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
    revision, mesh_url, tpose_url = urls()
    assert revision != before_revision and mesh_url != before_mesh
    assert tpose_url == before_tpose

    tpose_file = root / tpose
    info = tpose_file.stat()
    os.utime(tpose_file, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
    assert urls()[2] != before_tpose


@pytest.mark.parametrize(("data", "active", "detail"), [
    ({}, None, "Default Outfit is missing"),
    ({"variants": {}}, None, "Default Outfit is missing"),
    ({"variants": {"hero": {}}}, None, "Default Outfit is missing"),
    ({"variants": {"default": {}}}, "gone", "active variant 'gone'"),
])
def test_project_without_default_outfit_fails_to_open(studio, data, active, detail):
    studio.reset_workspace("character")
    before = open_path(studio)
    stage_project(studio.projects_dir, "Missing variant")
    envelope = studio.projects_dir / "Missing variant" / "project.json"
    raw = json.loads(envelope.read_text(encoding="utf-8"))
    envelope.write_text(json.dumps({**raw, "data": data, "active_variant": active}), encoding="utf-8")
    status, _, error = studio.json("POST", LITE + "/projects/open", {"path": "Missing variant"})
    if status == 200 and error.get("path") == "Missing variant":
        assert open_path(studio).name == "Missing variant"
        assert (before / "project.json").is_file()
        raise ExpectedRegression("Opening the invalid variant state replaced the current project")
    assert status == 400, error
    assert error["code"] == "bad_request" and detail in error["detail"]
    assert open_path(studio) == before


def test_apply_undo_puts_back_the_outfit_tex_cfg_it_changed(history_host):
    studio = history_host
    original = {"tex_size": 256, "dither": "none", "dither_amount": 0.1,
                "palette_swap": {"source": "none"},
                "shading": {"ramps": [], "global": {"brightness": 0.0, "contrast": 0.0}}}
    changed = {**original, "tex_size": 512}
    api(studio, "POST", PLUGIN + "/texture-cfg", {"config": original})
    api(studio, "POST", LITE + "/edits/apply", {
        "edits": [{"action": "f2_history.texture_cfg", "args": {"config": changed}, "plugin": "f2-history"}],
    })
    assert not (open_path(studio) / "palettes").exists()
    api(studio, "POST", LITE + "/undo", {})
    assert project_data(studio)["variants"]["default"]["tex_cfg"] == original
    api(studio, "POST", LITE + "/redo", {})
    assert project_data(studio)["variants"]["default"]["tex_cfg"] == changed


def test_restored_result_files_exist_before_state_event(studio):
    item_id = "c_001"
    image_path = f"concepts/{item_id}/image.png"
    png_payload = make_png_bytes()
    entry = {"id": item_id, "seed": 1, "width": 8, "height": 8, "raw_is_1x": False, "cutout_manual": False,
             "meta": {}, "post_cfg": {"enabled": True, "grid_mode": "div4", "target_px": 256}}
    stage_project(studio.projects_dir, "Gallery", files={f"data/concept/{image_path}": png_payload},
                  data={"concepts": [entry], "main_concept_id": item_id})
    studio.open_project("Gallery")
    original = open_path(studio) / "data/concept" / image_path
    path = f"{CONCEPT}/concepts"
    removed = api(studio, "DELETE", f"{path}/{item_id}")
    assert not original.exists()
    version = api(studio, "GET", LITE + "/state")["version"]

    events = HTTPConnection("127.0.0.1", studio.port, timeout=10)
    try:
        events.request("GET", LITE + "/events", headers={"Accept": "text/event-stream"})
        with events.getresponse() as stream:
            assert stream.status == 200
            with ThreadPoolExecutor(max_workers=1) as executor:
                restored = executor.submit(api, studio, "POST", f"{path}/restore", {"token": removed["undo"]})
                deadline = monotonic() + 10
                for line in stream:
                    assert monotonic() < deadline, "The live stream never published the restored result"
                    if line.startswith(b"data:"):
                        event = json.loads(line.removeprefix(b"data:").strip())
                        if event["kind"] == "state" and event["version"] > version:
                            assert original.read_bytes() == png_payload
                            rows = api(studio, "GET", CONCEPT + "/state")["concepts"]
                            assert item_id in {row["id"] for row in rows}
                            break
                else:
                    pytest.fail("The live stream closed without publishing the restored result")
                assert item_id in {row["id"] for row in restored.result()["concepts"]}
    finally:
        events.close()


def test_rename_moves_the_open_project_and_a_taken_name_gets_a_number(studio):
    project(studio)
    original = open_path(studio)
    character_name(studio, "Kat")
    old = open_path(studio)
    if old != original:
        assert old.name == "Kat"
    endpoint = LITE + "/projects/rename"

    renamed = api(studio, "POST", endpoint, {"path": old.name, "name": "  Kat  the Cat "})
    assert renamed["name"] == "Kat the Cat" and not renamed["taken"]
    assert open_path(studio).name == "Kat the Cat" and not old.exists()
    assert (old.parent / "Kat the Cat" / "project.json").is_file()

    stage_project(old.parent, "Taken")
    taken = api(studio, "POST", endpoint, {"path": "Kat the Cat", "name": "taken"})
    assert taken["name"] == "taken 2" and taken["taken"]
    invalid = api(studio, "POST", endpoint, {"path": "taken 2", "name": "a/b"}, status=400)
    assert invalid["field"] == "name"
    case_only = api(studio, "POST", endpoint, {"path": "taken 2", "name": "TAKEN 2"})
    assert case_only["name"] == "TAKEN 2" and not case_only["taken"]
    if old == original:
        raise ExpectedRegression("Saving Kat left the untouched project title intact")


def test_live_schema_growth_initializes_new_fields_without_reset(studio):
    # A project saved before the plugin grew its settings still opens with the new ones at their defaults
    # and keeps everything it saved.
    stage_project(studio.projects_dir, "Older", files={"variants/default/lowpoly/marker.txt": b""},
                  data={"character": {"character_name": "Kept"}})
    studio.open_project("Older")
    assert project_data(studio)["character"]["character_name"] == "Kept"
    default = next(row for row in api(studio, "GET", LOWPOLY + "/editor/state")["variants"] if row["id"] == "default")
    assert default["max_faces"] == 3000
    assert project_data(studio)["character"]["character_name"] == "Kept"


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="F2-165")
def test_abort_restores_pre_apply_state_and_keeps_unrecorded_views(history_host):
    studio = history_host
    view = open_path(studio) / "variants/default/lowpoly/views/painted/view_0.png"
    view.parent.mkdir(parents=True, exist_ok=True)
    view.write_bytes(b"old")
    outcome = api(studio, "POST", LITE + "/edits/apply", {"edits": [
        {"action": "f2_history.paint_fail", "args": {}, "plugin": "f2-history"}]}, status=400)
    assert outcome["detail"] == "Failed after a write."
    assert faces(studio) == 3000
    assert not history(studio)["can_undo"]
    if view.read_bytes() == b"old":
        raise ExpectedRegression("The aborted Apply put the painted view back too")
    assert view.read_bytes() == b"new"


def test_read_modify_write_retries_when_the_project_moves(studio):
    # Something else changes the project while a name is being saved: both writes land, nothing is lost.
    project(studio, "Kat")
    version = api(studio, "GET", LITE + "/state")["version"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        names = [pool.submit(character_name, studio, f"Kat {index}") for index in range(6)]
        faces_set = [pool.submit(api, studio, "POST", CONCEPT + "/pixel-config", {"max_faces": 1000 + index})
                     for index in range(6)]
        for future in names + faces_set:
            assert future.result(timeout=30)
    data = project_data(studio)
    assert data["character"]["character_name"] in {f"Kat {index}" for index in range(6)}
    assert api(studio, "GET", LITE + "/state")["version"] >= version + 12
    default = next(row for row in api(studio, "GET", LOWPOLY + "/editor/state")["variants"] if row["id"] == "default")
    assert default["max_faces"] in {1000 + index for index in range(6)}
