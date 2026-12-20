"""Agent deletion consent and events from the pinned app tests."""

import json
from concurrent.futures import ThreadPoolExecutor
import time

import pytest

from regressions import ExpectedRegression
from test_agent_jobs import submit, wait
from test_plugin_ctx_gpu import request
from test_plugin_authoring import Client
from test_rig import BODY, open_rigged, save_fixes

ASKS = "/api/lite/agent/asks"
SETTINGS = "/api/lite/settings/agents"


def projects(studio):
    app = Client(studio)
    for title in ("Kat", "Wagon"):
        status, body, _ = app.post("/api/lite/projects/create", {"kind": "character", "title": title})
        assert status == 200, body
    status, body, _ = app.post("/api/lite/projects/open", {"path": "Kat"})
    assert status == 200, body
    assert (studio.projects_dir / "Wagon" / "project.json").is_file()
    return app


def ask(app):
    limit = time.monotonic() + 5
    while time.monotonic() < limit:
        status, body, _ = app.get(ASKS)
        assert status == 200, body
        if body["asks"]:
            return body["asks"][0]
        time.sleep(0.02)
    raise AssertionError("nothing was asked")


def event(stream, wanted):
    name = None
    deadline = time.monotonic() + 10
    while line := stream.readline():
        assert time.monotonic() < deadline, f"event stream never published {wanted}"
        if line.startswith(b"event:"):
            name = line.split(b":", 1)[1].strip().decode()
        if name == wanted and line.startswith(b"data:"):
            return json.loads(line.split(b":", 1)[1])["data"]
    raise AssertionError(f"event stream ended before {wanted}")


def delete_wagon(app):
    status, job, _ = submit(app, "delete_project", {"project": "Wagon"}, query="wait=0")
    assert status == 200, job
    return job["job_id"]


def test_a_delete_waits_for_the_window_and_allow_runs_it(studio):
    app = projects(studio)
    with app.events() as stream:
        assert app.get(ASKS)[:2] == (200, {"asks": []})
        jid = delete_wagon(app)
        prompt = ask(app)
        assert prompt["text"] == "The agent wants to delete Wagon" and prompt["timeout_s"] > 100, prompt
        assert event(stream, "agent-ask")["text"] == prompt["text"]
        time.sleep(0.2)
        assert app.get(f"/api/lite/jobs/{jid}", query="wait=0")[1]["status"] == "running"
        assert (studio.projects_dir / "Wagon").is_dir()

        status, body, _ = app.post(f"{ASKS}/answer", {"id": prompt["id"], "allow": True, "dont_ask_again": False})
        assert status == 200 and body == {"id": prompt["id"], "allow": True, "without_asking": False}, body
        done = wait(app, jid)
        assert done["status"] == "succeeded", done
        assert not (studio.projects_dir / "Wagon").exists()
        assert event(stream, "agent-ask-done") == {"id": prompt["id"], "allow": True}
        assert event(stream, "agent-notice") == {"actor": "agent", "text": "deleted Wagon"}
        assert app.get(ASKS)[1]["asks"] == []


def test_dont_ask_again_with_dont_allow_changes_nothing(studio):
    app = projects(studio)
    assert app.get(ASKS)[:2] == (200, {"asks": []})
    jid = delete_wagon(app)
    prompt = ask(app)
    status, body, _ = app.post(f"{ASKS}/answer", {"id": prompt["id"], "allow": False, "dont_ask_again": True})
    assert status == 200 and body["allow"] is False, body
    assert wait(app, jid)["error"]["code"] == "declined"
    assert app.get(SETTINGS)[:2] == (200, {"without_asking": False})


def answer(app, prompt, *, allow, again=False):
    status, result, _ = app.post(f"{ASKS}/answer", {
        "id": prompt["id"], "allow": allow, "dont_ask_again": again,
    })
    assert status == 200 and result["allow"] is allow, result
    return result


def run(app, tool, args):
    status, job, _ = submit(app, tool, args, query="wait=0")
    assert status == 200, (tool, job)
    return wait(app, job["job_id"])


def test_dont_allow_and_no_answer_refuse_as_declined(studio):
    app = projects(studio)
    with app.events() as stream:
        app.get(ASKS)
        jid = delete_wagon(app)
        prompt = ask(app)
        assert prompt["timeout_s"] > 100
        assert event(stream, "agent-ask")["id"] == prompt["id"]
        answer(app, prompt, allow=False)
        declined = wait(app, jid)
        assert declined["status"] == "failed" and declined["error"]["code"] == "declined"
        assert "didn't allow" in declined["error"]["detail"]
        assert event(stream, "agent-ask-done") == {"id": prompt["id"], "allow": False}
        assert (studio.projects_dir / "Wagon").is_dir()
        assert app.get(ASKS)[1]["asks"] == []
        assert app.post(f"{ASKS}/answer", {"id": prompt["id"], "allow": True})[0] == 404


def test_with_no_window_open_it_is_refused_at_once(host):
    studio = host()
    app = projects(studio)
    t0 = time.monotonic()
    done = wait(app, delete_wagon(app))
    assert time.monotonic() - t0 < 3
    assert done["status"] == "failed" and done["error"]["code"] == "no_window", done
    assert "open Polysprite" in done["error"]["detail"] and (studio.projects_dir / "Wagon").is_dir()


def test_without_asking_runs_at_once_and_dont_ask_again_turns_it_on(studio):
    app = projects(studio)
    for title in ("Cart", "Barrel"):
        request(studio, "POST", "/api/lite/projects/create", {"kind": "character", "title": title})
    assert app.get(SETTINGS)[:2] == (200, {"without_asking": False})
    with app.events() as stream:
        app.get(ASKS)
        wagon = delete_wagon(app)
        first = ask(app)
        status, cart, _ = submit(app, "delete_project", {"project": "Cart"}, query="wait=0")
        assert status == 200
        bound = time.monotonic() + 5
        while time.monotonic() < bound:
            asks = app.get(ASKS)[1]["asks"]
            if len(asks) == 2:
                break
            time.sleep(0.02)
        assert len(asks) == 2, asks
        assert answer(app, first, allow=True, again=True)["without_asking"]
        assert wait(app, wagon)["status"] == wait(app, cart["job_id"])["status"] == "succeeded"
        assert all(not (studio.projects_dir / title).exists() for title in ("Wagon", "Cart"))
        assert app.get(SETTINGS)[:2] == (200, {"without_asking": True})
        assert run(app, "delete_project", {"project": "Barrel"})["status"] == "succeeded"
        assert not (studio.projects_dir / "Barrel").exists() and app.get(ASKS)[1]["asks"] == []
        notices = [event(stream, "agent-notice")["text"] for _ in range(3)]
        assert set(notices) == {"deleted Wagon", "deleted Cart", "deleted Barrel"}


@pytest.mark.parametrize(("tool", "args"), [
    ("delete_project", {"project": "Enemies/Kat"}),
    ("restore_version", {"id": "x"}),
    ("delete_folder", {"folder": "Enemies"}),
])
def test_edits_waiting_for_apply_still_refuse_with_without_asking_on(studio, tool, args):
    app = projects(studio)
    (studio.projects_dir / "Enemies").mkdir()
    assert app.post(SETTINGS, {"without_asking": True})[:2] == (200, {"without_asking": True})
    moved = run(app, "move_project", {"project": "Kat", "to": "Enemies"})
    assert moved["status"] == "succeeded", moved
    path = studio.projects_dir / "Enemies/Kat/project.json"
    assert path.is_file()
    request(studio, "POST", "/api/lite/projects/open", {"path": "Enemies/Kat"})
    assert request(studio, "GET", "/api/lite/state")["project"]["path"] == "Enemies/Kat"
    assert app.post("/api/lite/projects/pending", {"path": "Enemies/Kat", "count": 2})[0] == 200
    done = run(app, tool, args)
    if tool in ("delete_project", "delete_folder") and done["status"] == "succeeded" and not path.exists():
        raise ExpectedRegression(f"{tool} deletes the open project while it has pending edits.")
    if tool == "restore_version" and done["status"] == "failed" and done["error"]["code"] == "not_found":
        assert path.is_file()
        raise ExpectedRegression("Restore looks up the requested version before checking pending edits.")
    assert done["status"] == "failed" and done["error"]["code"] == "pending_edits", (tool, done)
    assert path.is_file()
    assert app.post("/api/lite/projects/pending", {"path": "Enemies/Kat", "count": 0})[0] == 200


def test_the_users_own_clicks_are_never_asked(studio):
    app = projects(studio)
    request(studio, "POST", "/api/lite/folders/create", {"name": "Enemies"})
    request(studio, "POST", "/api/lite/projects/create", {"kind": "character", "title": "Knight", "folder": "Enemies"})
    request(studio, "POST", "/api/lite/projects/open", {"path": "Kat"})
    request(studio, "POST", "/api/plugins/lowpoly/variants/create", {"name": "Cape"})
    assert app.post("/api/lite/projects/delete", {"path": "Wagon"})[0] == 200
    assert app.post("/api/lite/folders/delete", {"path": "Enemies"})[0] == 200
    request(studio, "DELETE", "/api/plugins/lowpoly/variants/cape")
    assert app.get(ASKS)[:2] == (200, {"asks": []})
    assert all(not path.exists() for path in (
        studio.projects_dir / "Wagon", studio.projects_dir / "Enemies", studio.projects_dir / "Kat/variants/cape",
    ))


def test_outfit_delete_confirms_only_for_agents(host):
    studio = host()
    app = projects(studio)
    route = "/api/plugins/lowpoly/variants"
    cape = studio.projects_dir / "Kat/variants/cape"
    args = {"name": "outfits_delete", "args": {"variant": "cape"}}
    request(studio, "POST", f"{route}/create", {"name": "Cape"})
    blocked = run(app, "call_action", args)
    assert blocked["status"] == "failed" and blocked["error"]["code"] == "no_window", blocked
    assert cape.is_dir() and app.get(ASKS)[:2] == (200, {"asks": []})

    with app.events() as stream:
        assert app.get(ASKS)[:2] == (200, {"asks": []})
        status, job, _ = submit(app, "call_action", args, query="wait=0")
        assert status == 200, job
        prompt = ask(app)
        try:
            assert prompt["text"] == "The agent wants to delete the outfit Cape with its mesh, texture and rig"
            assert event(stream, "agent-ask")["id"] == prompt["id"]
            assert cape.is_dir()
        finally:
            answer(app, prompt, allow=True)
        assert wait(app, job["job_id"])["status"] == "succeeded" and not cape.exists()

    request(studio, "POST", f"{route}/create", {"name": "Cape"})
    assert app.post(SETTINGS, {"without_asking": True})[0] == 200
    assert run(app, "call_action", args)["status"] == "succeeded" and not cape.exists()
    assert app.post(SETTINGS, {"without_asking": False})[0] == 200
    request(studio, "POST", f"{route}/create", {"name": "Cape"})
    request(studio, "DELETE", f"{route}/cape")
    assert not cape.exists() and app.get(ASKS)[:2] == (200, {"asks": []})


def test_weight_fixes_are_only_discarded_after_consent(host, tmp_path):
    studio = host()
    app = Client(studio)
    variant = open_rigged(studio, tmp_path)
    request(studio, "POST", "/api/plugins/lowpoly/variants/update", {"variant": "default", "name": "Default Outfit"})
    fix = variant / "weight_fixes.npz"
    save_fixes(fix, [2, 3], BODY[[2, 3]], ["mixamorig:Spine"], 4)
    args = {"name": "rig_weights_clear", "args": {"variant": "default"}}
    blocked = run(app, "call_action", args)
    assert blocked["status"] == "failed" and blocked["error"]["code"] == "no_window", blocked
    assert fix.is_file()
    with app.events():
        app.get(ASKS)
        status, job, _ = submit(app, "call_action", args, query="wait=0")
        assert status == 200, job
        prompt = ask(app)
        try:
            assert prompt["text"] == "The agent wants to discard the skin weight fixes of Default Outfit and re-rig it"
            assert fix.is_file()
        finally:
            answer(app, prompt, allow=True)
        done = wait(app, job["job_id"])
        assert done["status"] == "succeeded" and not fix.exists(), done
    done = run(app, "call_action", args)
    assert done["status"] == "succeeded" and app.get(ASKS)[1]["asks"] == [], done
    save_fixes(fix, [2, 3], BODY[[2, 3]], ["mixamorig:Spine"], 4)
    assert app.post(SETTINGS, {"without_asking": True})[0] == 200
    done = run(app, "call_action", args)
    assert done["status"] == "succeeded" and not fix.exists(), done


def test_agent_mesh_replacement_waits_for_consent(studio):
    app = projects(studio)
    final = studio.projects_dir / "Kat/variants/default/lowpoly/textured_mesh.glb"
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(b"glTF recorded mesh")
    with app.events():
        app.get(ASKS)
        status, job, _ = submit(app, "call_action", {"name": "generate_mesh", "args": {}}, query="wait=0")
        assert status == 200, job
        prompt = ask(app)
        try:
            assert prompt["text"].startswith("The agent wants to replace the mesh of Default Outfit, deleting ")
            assert "the texture" in prompt["text"]
        finally:
            answer(app, prompt, allow=False)
        result = wait(app, job["job_id"])
        assert result["status"] == "failed" and result["error"]["code"] == "declined", result
    assert final.read_bytes() == b"glTF recorded mesh"


@pytest.mark.parametrize(("tool", "args"), [
    ("delete_project", {"project": "Wagon", "confirm": True}),
    ("call_action", {"name": "outfits_delete", "args": {"variant": "cape", "confirm": True}}),
])
def test_agents_cannot_submit_a_confirmation_override(studio, tool, args):
    app = projects(studio)
    request(studio, "POST", "/api/plugins/lowpoly/variants/create", {"name": "Cape"})
    status, response, _ = submit(app, tool, args)
    assert (studio.projects_dir / "Wagon/project.json").is_file()
    assert (studio.projects_dir / "Kat/variants/cape").is_dir()
    if status == 200:
        failed = wait(app, response["job_id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "bad_request", failed
        assert "unknown property" in failed["error"]["detail"], failed
        assert (studio.projects_dir / "Kat/variants/cape").is_dir()
        if tool == "call_action":
            raise ExpectedRegression("The nested confirm override is refused when the job runs instead of at submission.")
    assert status == 400 and response["code"] == "bad_request", (tool, status, response)


def test_the_wait_holds_no_write_lock(studio):
    app = projects(studio)
    app.get(ASKS)
    jid = delete_wagon(app)
    prompt = ask(app)
    t0 = time.monotonic()
    updated = request(studio, "POST", "/api/plugins/concept/character/meta", {"character_name": "Kitty"})
    assert updated["character"]["character_name"] == "Kitty" and time.monotonic() - t0 < 2
    assert (studio.projects_dir / "Wagon").is_dir()
    answer(app, prompt, allow=True)
    assert wait(app, jid)["status"] == "succeeded"
