"""Project folder isolation and collision cases."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit

import pytest

from regressions import ExpectedRegression
from test_backend_contracts import make_png_bytes
from test_history import history_host, hold_project
from test_projects_manage import LITE, api, character_name, open_path, project, stage_project

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
LOCK = ".polysprite/lock.json"
TOO_DEEP = "That's too deep for Windows: use shorter names or fewer folders."


def folder(studio, path):
    parent, _, name = path.rpartition("/")
    return api(studio, "POST", LITE + "/folders/create", {"parent": parent, "name": name})


def create(studio, title, parent):
    return api(studio, "POST", LITE + "/projects/create", {
        "kind": "character", "title": title, "folder": parent,
    })


def snapshot(studio):
    return api(studio, "GET", LITE + "/state")


def move(studio, source, destination):
    return api(studio, "POST", LITE + "/projects/move", {"path": source, "dest": destination})


def arrange_undo(studio):
    api(studio, "POST", LITE + "/edits/apply",
        {"edits": [{"action": "character.meta", "args": {"character_name": "Kat"}, "plugin": "concept"}]})
    assert snapshot(studio)["undo"]["can_undo"]


def list_paths(studio, kind):
    listing = api(studio, "GET", LITE + "/projects")
    return [row["path"] for row in listing["entries"] if row["kind"] == kind]


def windows_path_budget(host, tmp_path_factory, limit):
    root = tmp_path_factory.mktemp("p")
    prefix = root / "x" / "projects" / limit
    padding = 140 - len(str(prefix))
    assert padding >= 0, (padding, str(prefix))
    studio = host(sandbox=root / ("x" * (padding + 1)))
    assert len(str(studio.projects_dir / limit)) == 140
    return studio


def test_the_app_never_deletes_a_folder_that_holds_a_project(studio):
    root = studio.projects_dir
    reserved = api(studio, "POST", LITE + "/projects/create", {"kind": "character"})["path"]
    held = root / reserved
    stage_project(held, "Sub/Kat")
    original = (held / "Sub/Kat/project.json").read_bytes()
    project(studio, "Other")
    assert (held / "Sub/Kat/project.json").read_bytes() == original
    assert api(studio, "POST", LITE + "/folders/delete", {"path": ""}, status=400)["code"] == "bad_request"
    assert root.is_dir()

    folder(studio, "Plain")
    empty = api(studio, "POST", LITE + "/projects/create", {"kind": "character", "folder": "Plain"})["path"]
    studio.open_project("Other")
    assert (root / "Plain").is_dir() and (held / "Sub/Kat/project.json").read_bytes() == original
    if (root / empty / "project.json").is_file():
        assert json.loads((root / empty / "project.json").read_text(encoding="utf-8"))["untitled"] is True
        assert not (root / empty / LOCK).exists()
        raise ExpectedRegression("Switching away released the empty reservation's lock and left the reservation on disk")
    assert not (root / empty).exists()


def test_the_walk_stops_at_its_depth(host):
    def prepare(server):
        components = [f"f{i}" for i in range(12)]
        for parent, title in ((components[:-1], "Fits"), (components, "TooDeep")):
            path = server.projects_dir.joinpath(*parent, title)
            path.mkdir(parents=True)
            envelope = {"schema": 1, "kind": "character", "title": title, "untitled": False,
                        "created": "2026-01-01T00:00:00Z", "updated": "2026-01-01T00:00:00Z",
                        "active_variant": None, "data": {}}
            (path / "project.json").write_text(json.dumps(envelope), encoding="utf-8")

    found = list_paths(host(prepare=prepare), "project")
    assert len(found) == 1 and found[0].endswith("/Fits") and found[0].count("/") == 11


def test_the_walk_tells_projects_folders_and_new_projects_apart(studio):
    root = studio.projects_dir
    stage_project(root, "Kat")
    stage_project(root, "Enemies/Knight", files={"data/concept/concept.png": PNG})
    stage_project(root, "Enemies/Undead/Lich", "prop")
    stage_project(root, "Enemies/Knight/Inner")
    (root / "Empty").mkdir()
    (root / ".deleted/x").mkdir(parents=True)
    untouched = "Enemies/Untitled character"
    stage_project(root, untouched, data={"variants": {}})
    envelope = root / untouched / "project.json"
    doc = json.loads(envelope.read_text(encoding="utf-8"))
    envelope.write_text(json.dumps({**doc, "untitled": True}), encoding="utf-8")
    marker = root / untouched / LOCK
    marker.parent.mkdir()
    marker.write_text(json.dumps({"pid": os.getpid(), "started": 1}), encoding="utf-8")
    studio.open_project("Enemies/Knight")
    listing = api(studio, "GET", LITE + "/projects")
    expected = [("Empty", "folder"), ("Enemies", "folder"), ("Enemies/Knight", "project"),
                ("Enemies/Undead", "folder"), ("Enemies/Undead/Lich", "project"), ("Kat", "project")]
    assert [(entry["path"], entry["kind"]) for entry in listing["entries"] if entry["path"] != untouched] == expected
    assert listing["folders"] == ["Empty", "Enemies", "Enemies/Undead"]
    assert [item["path"] for item in listing["entries"] if item["is_open"]] == ["Enemies/Knight"]
    library = {row["path"]: row for row in api(studio, "GET", LITE + "/library/projects")["projects"]}
    assert set(library) - {untouched} == {"Kat", "Enemies/Knight", "Enemies/Undead/Lich"}
    knight = library["Enemies/Knight"]
    assert (knight["name"], knight["folder"], library["Kat"]["folder"]) == ("Knight", "Enemies", "")
    thumb = urlsplit(knight["thumb_url"])
    assert thumb.path == LITE + "/library/asset" and parse_qs(thumb.query)["project"] == ["Enemies/Knight"]
    assert studio.raw("GET", knight["thumb_url"])[2] == PNG
    folders = {entry["path"]: entry for entry in listing["entries"] if entry["kind"] == "folder"}
    enemies = folders["Enemies"]
    missing = {"name", "folder", "folders", "projects", "kinds", "modified"} - set(enemies)
    if (missing == {"name", "folder", "folders", "projects", "kinds", "modified"}
            and any(entry["path"] == untouched and entry.get("untitled") for entry in listing["entries"])):
        raise ExpectedRegression("The walk exposes the untitled project and omits Main's folder summary metadata")
    assert untouched not in library and all(entry["path"] != untouched for entry in listing["entries"])
    assert (enemies["name"], enemies["folder"], enemies["folders"], enemies["projects"]) == ("Enemies", "", 1, 1)
    assert enemies["kinds"] == {"character": 1, "prop": 1}
    summary_by_path = {entry["path"]: entry for entry in listing["entries"]}
    assert enemies["modified"] == max(summary_by_path[path]["modified"] for path in ("Enemies/Knight", "Enemies/Undead/Lich"))
    assert folders["Enemies/Undead"]["folder"] == "Enemies"
    assert folders["Empty"]["modified"] is None and folders["Empty"]["kinds"] == {"character": 0, "prop": 0}


def test_a_new_project_is_reserved_with_a_lock_in_the_folder_asked_for(studio):
    folder(studio, "Enemies")
    created = api(studio, "POST", LITE + "/projects/create", {"kind": "prop", "folder": "Enemies"})
    workspace = open_path(studio)
    assert workspace == studio.projects_dir / created["path"]
    assert workspace.parent == studio.projects_dir / "Enemies" and (workspace / LOCK).is_file()
    # CONTRACTS section 51 makes the initialized envelope durable before publishing it.
    doc = json.loads((workspace / "project.json").read_text(encoding="utf-8"))
    assert doc["kind"] == "prop" and doc["untitled"] is True
    assert snapshot(studio)["project"]["untitled"] and list_paths(studio, "folder") == ["Enemies"]
    for parent, status in (("Nowhere", 404), ("../x", 400), ("Enemies\\x", 400)):
        out = api(studio, "POST", LITE + "/projects/create", {"kind": "character", "folder": parent}, status=status)
        assert out["code"] == ("not_found" if status == 404 else "bad_request")
    assert open_path(studio) == workspace
    character_name(studio, "Crate")
    updated = snapshot(studio)["project"]["path"]
    last = (studio.data_dir / "last_project.txt").read_text(encoding="utf-8").strip()
    assert last == updated
    out = api(studio, "POST", LITE + "/projects/create", {"kind": "character", "folder": updated}, status=400)
    assert "is a new project" in out["detail"] or "is a project" in out["detail"]
    next_project = api(studio, "POST", LITE + "/projects/create", {"kind": "character"})
    if created["path"] == "Enemies/Untitled" or updated == created["path"] or next_project["path"] == "Untitled":
        assert created["path"] in {"Enemies/Untitled", "Enemies/Untitled prop"}
        assert updated in {created["path"], "Enemies/Crate"}
        assert next_project["path"] in {"Untitled", "Untitled character"}
        raise ExpectedRegression(f"Created {created['path']}, named {updated}, next project {next_project['path']}")
    assert created["path"] == "Enemies/Untitled prop" and updated == "Enemies/Crate"
    assert next_project["path"] == "Untitled character"


def test_a_new_project_not_written_yet_moves_without_being_written(studio):
    folder(studio, "Props")
    opened = api(studio, "POST", LITE + "/projects/create", {"kind": "prop"})
    source = studio.projects_dir / opened["path"]
    assert (source / LOCK).is_file()
    before = json.loads((source / "project.json").read_text(encoding="utf-8"))
    assert before["untitled"] and before["kind"] == "prop"

    result = move(studio, opened["path"], "Props")
    workspace = open_path(studio)
    assert workspace == studio.projects_dir / result["new_path"]
    assert (workspace / LOCK).read_bytes() and not source.exists()
    after = json.loads((workspace / "project.json").read_text(encoding="utf-8"))
    # CONTRACTS section 51 persists initialized defaults at creation.
    assert after == before and snapshot(studio)["project"]["untitled"]
    if result["new_path"] == "Props/Untitled":
        raise ExpectedRegression("The move preserves the generic Untitled directory without the Prop kind")
    assert result["new_path"] == "Props/Untitled prop"


def test_leftover_new_projects_of_ended_windows_go_at_start(host, tmp_path):
    live = host(sandbox=tmp_path / "live")
    opened = api(live, "POST", LITE + "/projects/create", {"kind": "prop"})
    live_lock = (live.projects_dir / opened["path"] / LOCK).read_bytes()

    def prepare(server):
        root = server.projects_dir
        dead_lock = json.dumps({"pid": os.getpid(), "started": 1}).encode()
        for name, kind, lock in (("Enemies/Untitled character", "character", dead_lock),
                                 ("Untitled prop", "prop", live_lock),
                                 ("Untitled character", "character", dead_lock)):
            stage_project(root, name, kind, data={"variants": {}})
            path = root / name
            envelope = path / "project.json"
            doc = json.loads(envelope.read_text(encoding="utf-8"))
            doc.update(title=path.name, untitled=True)
            envelope.write_text(json.dumps(doc), encoding="utf-8")
            marker = path / LOCK
            marker.parent.mkdir()
            marker.write_bytes(lock)
        stage_project(root, "Untitled character/Kat")
        (root / "Empty").mkdir()
        foreign = root / "Sketches"
        foreign.mkdir()
        (foreign / ".lock").write_text("held by another program", encoding="utf-8")
        (foreign / "idea.png").write_bytes(b"png")

    studio = host(sandbox=tmp_path / "startup", prepare=prepare, skip_ws_prune=False)
    root = studio.projects_dir
    assert (root / "Enemies").is_dir() and (root / "Empty").is_dir()
    assert (root / "Untitled prop" / LOCK).read_bytes() == live_lock
    assert (root / "Untitled character/Kat/project.json").is_file()
    assert (root / "Sketches/idea.png").read_bytes() == b"png"
    assert "Sketches" in list_paths(studio, "folder")
    dead = root / "Enemies/Untitled character"
    if (dead / "project.json").is_file() and (dead / LOCK).is_file():
        raise ExpectedRegression("Startup leaves the empty untitled project with an expired lock in its folder")
    assert not dead.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Checks the Windows project path budget")
@pytest.mark.parametrize("limit,smaller,overflow,route,args,field", [
    ("Long folder name/Enemies/Knight", "Long folder name/Enemies/Knight", "Long folder name/Enemies/Undead/Lich",
     "/folders/move", {"path": "Enemies", "dest": "Long folder name"}, "to"),
    ("Enemies/Undead/Lichxx", "Enemies 1234/Knight", "Enemies 1234/Undead/Lich",
     "/folders/rename", {"path": "Enemies", "name": "Enemies 1234"}, "name"),
    ("Enemies/Undead/Lichxx", "Enemies/Knight", "Long folder name/Knight",
     "/projects/move", {"path": "Enemies/Knight", "dest": "Long folder name"}, "to"),
    ("Enemies/Undead/Ka", "Kat", "Enemies/Undead/Kat",
     "/projects/move", {"path": "Kat", "dest": "Enemies/Undead"}, "to"),
])
def test_a_move_too_deep_for_windows_is_refused_by_its_deepest_project(host, tmp_path_factory, limit, smaller, overflow,
                                                                    route, args, field):
    studio = windows_path_budget(host, tmp_path_factory, limit)
    root = studio.projects_dir
    assert len(str(root / smaller)) <= 140 < len(str(root / overflow))
    stage_project(root, "Enemies/Undead/Lich")
    stage_project(root, "Enemies/Knight")
    (root / "Long folder name").mkdir()
    project(studio, "Kat")
    out = api(studio, "POST", LITE + route, args, status=400)
    assert out["detail"] == TOO_DEEP and out["field"] == field
    assert (root / "Enemies/Undead/Lich/project.json").is_file() and (root / "Enemies/Knight/project.json").is_file()
    assert open_path(studio) == root / "Kat" and not (root / overflow).exists()
    assert not (root / "Long folder name/Enemies").exists()


def test_a_folder_move_refuses_to_push_a_project_past_the_walk_depth(studio):
    root = studio.projects_dir
    stage_project(root, "Enemies/Undead/Lich")
    stage_project(root, "Enemies/Knight")
    project(studio, "Kat")
    padded = "/".join(f"f{index}" for index in range(11))
    (root / padded).mkdir(parents=True)
    assert move(studio, "Enemies/Knight", padded)["new_path"] == padded + "/Knight"
    out = api(studio, "POST", LITE + "/folders/move", {"path": "f0/f1", "dest": "Enemies/Undead"}, status=400)
    assert out["detail"] == TOO_DEEP
    assert (root / padded / "Knight/project.json").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="Checks the Windows project path budget")
@pytest.mark.parametrize("scenario", ["nested-mutations", "listed-refusal", "top-level"])
def test_a_project_folder_too_deep_for_windows_is_refused(host, tmp_path_factory, scenario):
    if scenario == "listed-refusal":
        studio = windows_path_budget(host, tmp_path_factory, "Enemies/K")
        stage_project(studio.projects_dir, "Enemies/Kn")
        out = api(studio, "POST", LITE + "/projects/open", {"path": "Enemies/Kn"}, status=400)
        assert out["detail"] == TOO_DEEP and "Enemies/Kn" in list_paths(studio, "project")
        return

    if scenario == "top-level":
        studio = windows_path_budget(host, tmp_path_factory, "K")
        project(studio, "Kat")
        renamed = api(studio, "POST", LITE + "/projects/rename", {"path": "Kat", "name": "Kat the Cat"})
        assert renamed["new_path"] == "Kat the Cat"
        api(studio, "POST", LITE + "/projects/create", {"kind": "character"})
        assert snapshot(studio)["project"]["untitled"]
        assert api(studio, "POST", LITE + "/projects/open", {"path": "Kat the Cat"})["path"] == "Kat the Cat"
        return

    studio = windows_path_budget(host, tmp_path_factory, "Enemies/Knightxx")
    root = studio.projects_dir
    stage_project(root, "Enemies/Knight")
    project(studio, "Kat")
    for route, request in (("rename", {"path": "Enemies/Knight", "name": "Knight Long"}),
                           ("duplicate", {"path": "Enemies/Knight"})):
        out = api(studio, "POST", LITE + "/projects/" + route, request, status=400)
        assert out["detail"] == TOO_DEEP
    assert sorted(path.name for path in (root / "Enemies").iterdir()) == ["Knight"]
    assert (root / "Enemies/Knight/project.json").is_file()
    code, _, created = studio.json("POST", LITE + "/projects/create", {"kind": "character", "folder": "Enemies"})
    generic_title = code == 200 and created["path"] == "Enemies/Untitled"
    if generic_title:
        assert len(str(root / created["path"])) == 140 < len(str(root / "Enemies/Untitled character"))
    else:
        assert code == 400 and created["detail"] == TOO_DEEP
        assert sorted(path.name for path in (root / "Enemies").iterdir()) == ["Knight"]
    renamed = api(studio, "POST", LITE + "/projects/rename", {"path": "Enemies/Knight", "name": "Kn"})
    assert renamed["new_path"] == "Enemies/Kn"
    if generic_title:
        raise ExpectedRegression("The generic Untitled basename fits the budget although Untitled character does not")


@pytest.mark.skipif(sys.platform != "win32", reason="Checks case-insensitive project folders")
def test_only_the_users_folders_are_folders(host, tmp_path):
    owner = host(sandbox=tmp_path / "owner")
    opened = api(owner, "POST", LITE + "/projects/create", {"kind": "prop"})
    lock = (owner.projects_dir / opened["path"] / LOCK).read_bytes()
    studio = host(sandbox=tmp_path / "folders")
    project(studio, "Kat")
    workspace = open_path(studio)
    root = studio.projects_dir
    stage_project(root, "A/Knight", files={"sub/x.png": PNG})
    (root / "A/B").mkdir()
    (root / "C").mkdir()
    (root / ".hidden").mkdir()
    stage_project(root, "Untitled prop", kind="prop")
    reserved = root / "Untitled prop"
    envelope = reserved / "project.json"
    doc = json.loads(envelope.read_text(encoding="utf-8"))
    doc["untitled"] = True
    envelope.write_text(json.dumps(doc), encoding="utf-8")
    (reserved / LOCK).parent.mkdir()
    (reserved / LOCK).write_bytes(lock)
    cases = (
        ("/folders/move", {"path": "A", "dest": "A"}, 400, "can't go into itself"),
        ("/folders/move", {"path": "A", "dest": "a/B"}, 400, "can't go into itself"),
        ("/folders/move", {"path": "C", "dest": "A/Knight/sub"}, 400, "is a project"),
        ("/folders/move", {"path": "C", "dest": "Untitled prop"}, 400, "new project"),
        ("/folders/move", {"path": "", "dest": "A"}, 400, "not the projects folder itself"),
        ("/folders/rename", {"path": "Kat", "name": "X"}, 400, "is a project"),
        ("/folders/rename", {"path": "A/Knight", "name": "X"}, 400, "is a project"),
        ("/folders/rename", {"path": "", "name": "X"}, 400, "not the projects folder itself"),
        ("/folders/rename", {"path": "Untitled prop", "name": "X"}, 400, "new project"),
        ("/folders/rename", {"path": "A", "name": ".x"}, 400, "start with a dot"),
        ("/folders/delete", {"path": ""}, 400, "not the projects folder itself"),
        ("/folders/delete", {"path": ".hidden"}, 400, "start with a dot"),
        ("/folders/delete", {"path": ".deleted"}, 400, "start with a dot"),
        ("/folders/delete", {"path": "A/Knight"}, 400, "is a project"),
        ("/folders/delete", {"path": "A/../Kat"}, 400, "Use a name"),
        ("/folders/delete", {"path": "Nowhere"}, 404, "no folder"),
        ("/api/open-folder", {"which": "project-folder", "path": "Kat"}, 400, "is a project"),
    )
    observed = []
    for route, args, status, words in cases:
        path = route if route.startswith("/api/") else LITE + route
        actual, _, result = studio.json("POST", path, args)
        observed.append((route, args, status, words, actual, result))
    assert (root / "A/B").is_dir() and (root / "A/Knight/project.json").is_file() and (root / "C").is_dir()
    assert (root / ".hidden").is_dir() and (reserved / LOCK).read_bytes() == lock and open_path(studio) == workspace
    errors = [(route, args, actual, result) for route, args, status, words, actual, result in observed
              if actual != status or words not in result["detail"]]
    if errors:
        known = {
            ("/folders/move", "A", "a/B"): (409, "busy", "Couldn't move A"),
            ("/folders/move", "C", "Untitled prop"): (400, "bad_request", "Untitled prop is a project, not a folder."),
            ("/folders/move", "", "A"): (400, "bad_request", "Give a place in the projects folder"),
            ("/folders/rename", "", "X"): (400, "bad_request", "Give a place in the projects folder"),
            ("/folders/rename", "Untitled prop", "X"): (400, "bad_request", "Untitled prop is a project, not a folder."),
        }
        for route, args, status, result in errors:
            key = (route, args["path"], args.get("dest", args.get("name")))
            assert key in known, (route, args, status, result)
            expected_status, code, message = known[key]
            assert (status, result["code"]) == (expected_status, code) and message in result["detail"], result
        raise ExpectedRegression("\n".join(f"{route} {args}: {status} {result}" for route, args, status, result in errors))


def test_origin_files_go_with_the_deleted_items_at_start(host):
    studio = host()
    folder(studio, "Enemies")
    create(studio, "Knight", "Enemies")
    project(studio, "Kat")
    removed = api(studio, "POST", LITE + "/projects/delete", {"path": "Enemies/Knight"})
    deleted = studio.projects_dir / ".deleted"
    assert (deleted / f"{removed['token']}.from").read_text(encoding="utf-8") == "Enemies"
    removed = api(studio, "POST", LITE + "/folders/delete", {"path": "Enemies"})
    assert (deleted / f"{removed['token']}.from").read_text(encoding="utf-8") == ""
    studio.close()
    host(skip_ws_prune=False)
    if deleted.is_dir() and list(deleted.glob("*.from")):
        raise ExpectedRegression("Restart left the deleted item origin files in the project trash")
    assert not deleted.exists()


def test_new_folders_and_show(studio):
    project(studio, "Kat")
    assert folder(studio, "  Enemies ") == {"name": "Enemies", "path": "Enemies", "taken": False}
    assert folder(studio, "Kat") == {"name": "Kat 2", "path": "Kat 2", "taken": True}
    bosses = studio.projects_dir / "Enemies/Bosses"
    assert folder(studio, "Enemies/Bosses")["path"] == "Enemies/Bosses" and bosses.is_dir()
    assert list_paths(studio, "folder") == ["Enemies", "Enemies/Bosses", "Kat 2"]
    out = api(studio, "POST", "/api/open-folder", {"which": "project-folder", "path": "Enemies/Bosses"})
    assert out["ok"] and Path(out["file"]).resolve() == bosses.resolve()
    for body, code in (({"parent": "Kat", "name": "X"}, 400), ({"parent": "Nowhere", "name": "X"}, 404),
                       ({"name": ".x"}, 400), ({"name": "a/b"}, 400), ({"name": ""}, 400)):
        api(studio, "POST", LITE + "/folders/create", body, status=code)


def test_copies_and_imports_land_next_to_their_source_or_in_the_folder_asked_for(studio):
    folder(studio, "Enemies")
    create(studio, "Knight", "Enemies")
    project(studio, "Kat")
    character_name(studio, "Kat")
    path = open_path(studio)
    api(studio, "POST", LITE + "/versions/keep", {"label": "Mine", "by_you": True})
    archive = api(studio, "POST", LITE + "/projects/export", {"project": "Kat"})
    zip_path = Path(archive["path"])
    code, _, raw = studio.raw("POST", LITE + "/projects/import/upload?file=Kat.zip&folder=Enemies",
                              zip_path.read_bytes(), {"Content-Type": "application/octet-stream"})
    assert code == 200 and json.loads(raw) == {"name": "Kat", "path": "Enemies/Kat"}, raw
    copied = api(studio, "POST", LITE + "/projects/import", {"path": str(path), "folder": "Enemies"})
    assert copied["path"] == "Enemies/Kat 2"
    api(studio, "POST", LITE + "/projects/import", {"path": str(path), "folder": "Nowhere"}, status=404)
    studio.open_project("Enemies/Kat")
    kept = api(studio, "POST", LITE + "/versions/keep", {"label": "Start", "by_you": False})
    copied = api(studio, "POST", LITE + "/versions/copy", {"id": kept["version"]["id"], "project": "Enemies/Kat"})
    assert copied["path"] == "Enemies/Kat (Start)"
    expected = {"Kat", "Enemies/Knight", "Enemies/Kat", "Enemies/Kat 2", "Enemies/Kat (Start)"}
    assert expected <= set(list_paths(studio, "project"))


def test_the_open_nested_project_follows_its_character_name_in_its_folder(studio):
    root = studio.projects_dir
    folder(studio, "Enemies")
    create(studio, "Knight", "Enemies")
    current = api(studio, "POST", LITE + "/projects/create", {"kind": "character", "folder": "Enemies"})
    character_name(studio, "Knight")
    path = open_path(studio)
    if path == root / current["path"]:
        raise ExpectedRegression("A nested project retained its Untitled path after typing Knight")
    assert path == root / "Enemies/Knight 2" and not (root / "Knight").exists()
    out = api(studio, "POST", LITE + "/projects/rename", {"path": "Enemies/Knight 2", "name": "Sir"})
    assert out["new_path"] == "Enemies/Sir"
    assert (snapshot(studio)["project"]["path"], snapshot(studio)["project"]["title"]) == ("Enemies/Sir", "Sir")
    assert (studio.data_dir / "last_project.txt").read_text(encoding="utf-8").strip() == "Enemies/Sir"


def test_a_project_open_in_another_window_is_never_moved_with_its_folder(host, tmp_path):
    primary = host()
    root = primary.projects_dir
    folder(primary, "Enemies")
    folder(primary, "Enemies/Undead")
    folder(primary, "Town")
    folder(primary, "Props")
    create(primary, "Knight", "Enemies/Undead")
    project(primary, "Kat")
    other = host(sandbox=tmp_path / "other-window", extra_env={"POLYSPRITE_PROJECTS_DIR": str(root)})
    other.open_project("Enemies/Undead/Knight")
    for route, payload in (
        ("/folders/rename", {"path": "Enemies", "name": "X"}),
        ("/folders/move", {"path": "Enemies", "dest": "Town"}),
        ("/folders/delete", {"path": "Enemies"}),
        ("/projects/move", {"path": "Enemies/Undead/Knight", "dest": "Town"}),
    ):
        assert api(primary, "POST", LITE + route, payload, status=409)["code"] == "in_use"
    assert (root / "Enemies/Undead/Knight/project.json").is_file()
    created = api(other, "POST", LITE + "/projects/create", {"kind": "prop", "folder": "Props"})
    assert api(primary, "POST", LITE + "/folders/delete", {"path": "Props"}, status=409)["code"] == "in_use"
    assert (root / created["path"]).is_dir()
    other.close()
    moved = api(primary, "POST", LITE + "/folders/move", {"path": "Enemies", "dest": "Town"})
    assert moved["new_path"] == "Town/Enemies" and (root / "Town/Enemies/Undead/Knight/project.json").is_file()


def test_a_job_refuses_changes_to_the_open_project_only(history_host):
    studio = history_host
    root = studio.projects_dir
    folder(studio, "Enemies")
    folder(studio, "Town")
    create(studio, "Smith", "Town")
    project(studio, "Kat")
    move(studio, "Kat", "Enemies")
    job, release = hold_project(studio)
    try:
        for route, body in (
            ("/projects/move", {"path": "Enemies/Kat", "dest": "Town"}),
            ("/folders/rename", {"path": "Enemies", "name": "X"}),
            ("/folders/move", {"path": "Enemies", "dest": "Town"}),
            ("/folders/delete", {"path": "Enemies"}),
        ):
            err = api(studio, "POST", LITE + route, body, status=409)
            assert err["code"] == "busy" and "Generate 3D Mesh" in err["detail"], err

        folder(studio, "Town/Shops")
        for route, body in (
            ("/projects/move", {"path": "Town/Smith", "dest": "Town/Shops"}),
            ("/projects/rename", {"path": "Town/Shops/Smith", "name": "Baker"}),
            ("/folders/rename", {"path": "Town", "name": "Village"}),
            ("/folders/move", {"path": "Village", "dest": "Enemies"}),
            ("/projects/delete", {"path": "Enemies/Village/Shops/Baker"}),
            ("/folders/delete", {"path": "Enemies/Village"}),
        ):
            code, _, out = studio.json("POST", LITE + route, body)
            if code == 409 and out.get("code") == "busy" and "Generate 3D Mesh" in out.get("detail", ""):
                raise ExpectedRegression(f"The open project's job blocked activity on an unrelated path at {route}")
            assert code == 200, out
        assert not (root / "Enemies/Village").exists()
    finally:
        release.touch()
        api(studio, "GET", LITE + f"/jobs/{job['id']}?wait=15")
    assert open_path(studio) == root / "Enemies/Kat" and (open_path(studio) / "project.json").is_file()


def test_names_are_unique_within_a_folder(studio):
    project(studio, "Knight")
    folder(studio, "Enemies")
    folder(studio, "Townsfolk")
    create(studio, "Knight", "Enemies")
    create(studio, "Knight", "Townsfolk")
    create(studio, "Archer", "Enemies")
    art = open_path(studio) / "data/concept/concept.png"
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_bytes(make_png_bytes())
    out = api(studio, "POST", LITE + "/projects/rename", {"path": "Enemies/Archer", "name": "Knight"})
    assert out["new_path"] == "Enemies/Knight 2" and out["taken"], out
    assert (studio.projects_dir / out["new_path"] / "data/concept/concept.png").is_file()
    out = api(studio, "POST", LITE + "/projects/rename", {"path": out["new_path"], "name": "Archer"})
    assert out["new_path"] == "Enemies/Archer" and not out["taken"]
    before = api(studio, "GET", LITE + "/state")
    out = api(studio, "POST", LITE + "/projects/duplicate", {"path": "Enemies/Archer"})
    assert out == {"name": "Archer copy", "path": "Enemies/Archer copy"}
    after = api(studio, "GET", LITE + "/state")
    assert (after["version"], after["project"]) == (before["version"], before["project"])
    api(studio, "POST", LITE + "/projects/rename", {"path": "Enemies/../Knight", "name": "X"}, status=400)


def test_a_nested_project_opens_by_its_path_and_is_remembered(host):
    studio = host()
    project(studio, "Kat")
    folder(studio, "Enemies")
    folder(studio, "Enemies/Undead")
    create(studio, "Knight", "Enemies/Undead")
    knight = studio.projects_dir / "Enemies/Undead/Knight"
    studio.open_project("Kat")
    opened = api(studio, "POST", LITE + "/projects/open", {"path": "Enemies/Undead/Knight"})
    assert opened["path"] == "Enemies/Undead/Knight" and opened["title"] == "Knight"
    assert open_path(studio).resolve() == knight.resolve()
    studio.close()
    studio = host()
    assert open_path(studio).resolve() == knight.resolve()
    response = api(studio, "GET", LITE + "/projects")
    paths = {row["path"] for row in response["entries"]}
    assert {"Enemies/Undead/Knight", "Kat"} <= paths
    assert response["open"] == "Enemies/Undead/Knight"
    versions = api(studio, "GET", LITE + "/versions?project=Enemies%2FUndead%2FKnight")
    assert (versions["name"], versions["path"], versions["open"]) == ("Knight", "Enemies/Undead/Knight", True)
    api(studio, "POST", LITE + "/projects/open", {"name": "Kat"}, status=400)
    api(studio, "POST", LITE + "/projects/open", {"path": "Kat"})
    assert not (knight / ".polysprite/lock.json").exists()
