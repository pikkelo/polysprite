"""Project management checks."""
from contextlib import closing
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import zipfile

import pytest

from regressions import ExpectedRegression
from test_backend_contracts import make_png_bytes

LITE = "/api/lite"
CONCEPT = "/api/plugins/concept"
LOWPOLY = "/api/plugins/lowpoly"
SPRITE = "/api/plugins/sprite"
MESH = Path("variants/default/lowpoly/uv_mesh.glb")


def request(studio, method, path, payload=None):
    long_ops = {
        LOWPOLY + "/texture/bake",
        LOWPOLY + "/texture/paint-and-bake",
        LOWPOLY + "/texture/refine",
        LOWPOLY + "/mesh/save-edits",
        LOWPOLY + "/mesh/redecimate",
    }
    timeout = 180 if method == "POST" and path in long_ops else 60
    return studio.json(method, path, payload, timeout=timeout)


def api(studio, method, path, payload=None, *, status=200):
    code, _, out = request(studio, method, path, payload)
    assert code == status, out
    return out


def open_path(studio):
    return studio.projects_dir / api(studio, "GET", LITE + "/state")["project"]["path"]


def project(studio, name=None):
    args = {"kind": "character"}
    if name is not None:
        args["title"] = name
    return api(studio, "POST", LITE + "/projects/create", args)


def character_name(studio, name):
    return api(studio, "POST", CONCEPT + "/character/meta", {"character_name": name})


def stage_project(root, title, kind="character", files=None, *, data=None):
    path = root / title
    path.mkdir(parents=True)
    for name, content in (files or {}).items():
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    variants = {child.name: {"id": child.name} for child in (path / "variants").glob("*") if child.is_dir()}
    if "variants" not in (data or {}):
        variants.setdefault("default", {"id": "default"})
    envelope = {"schema": 1, "kind": kind, "title": title, "untitled": False,
                "created": "2026-01-01T00:00:00Z", "updated": "2026-01-01T00:00:00Z",
                "active_variant": "default" if "default" in variants else next(iter(variants), None),
                "data": {"variants": variants, **(data or {})}}
    (path / "project.json").write_text(json.dumps(envelope), encoding="utf-8")


def test_another_projects_folder(studio, tmp_path):
    project(studio, "Kat")
    root = studio.projects_dir
    other = tmp_path / "elsewhere"
    stage_project(other, "House", "prop")
    endpoint = LITE + "/projects/folder"
    out = api(studio, "POST", endpoint, {"path": str(other)})
    assert Path(out["folder"]).resolve() == other.resolve() and out["state"]["project"]["title"] == "House"
    settings = json.loads(studio.settings_path.read_text(encoding="utf-8"))
    assert Path(settings["projects_folder"]).resolve() == other.resolve()
    out = api(studio, "GET", LITE + "/projects")
    assert Path(out["folder"]).resolve() == other.resolve() and [row["path"] for row in out["entries"]] == ["House"]
    assert out["entries"][0]["project_kind"] == "prop"
    rows = api(studio, "GET", LITE + "/library/projects")["projects"]
    assert len(rows) == 1 and rows[0]["path"] == "House" and rows[0]["stage"] == "Empty"

    empty = tmp_path / "empty"
    created = api(studio, "POST", endpoint, {"path": str(empty)})["state"]["project"]
    assert empty.is_dir() and created["kind"] == "character" and created["untitled"]
    out = api(studio, "POST", endpoint, {"path": str(root)})
    assert out["state"]["project"]["title"] == "Kat"
    assert json.loads(studio.settings_path.read_text(encoding="utf-8")).get("projects_folder") is None
    api(studio, "POST", endpoint, {"path": "relative"}, status=400)
    if created["title"] == "Untitled":
        raise ExpectedRegression("Switching to an empty folder lost Character in the default title")
    assert created["title"] == "Untitled character"


def test_tiles_say_how_far_a_project_got(host):
    def prepare(server):
        fixtures = {
            "A": {},
            "B": {"data/concept/concept.png": b"c"},
            "C": {"variants/default/lowpoly/tpose.png": b"t"},
            "D": {"variants/blue/lowpoly/uv_mesh.glb": b"m"},
            "E": {"variants/default/lowpoly/textured_mesh.glb": b"m"},
            "F": {"variants/default/lowpoly/rigged_mesh.glb": b"m"},
            "G": {"variants/default/lowpoly/parts.json": b"{}"},
        }
        for name, files in fixtures.items():
            stage_project(server.projects_dir, name, "prop" if name == "G" else "character", files)

    rows = api(host(prepare=prepare), "GET", LITE + "/library/projects")["projects"]
    stages = {row["path"]: row["stage"] for row in rows}
    expected = {
        "A": "Empty", "B": "Concept", "C": "T-Pose", "D": "Mesh", "E": "Textured", "F": "Rigged", "G": "Parts",
    }
    if stages in ({**expected, "C": "Empty"}, {**expected, "G": "Empty"}, {**expected, "C": "Empty", "G": "Empty"}):
        raise ExpectedRegression("Some T-pose or Parts projects are reported as Empty")
    assert stages == expected


def test_the_project_is_named_after_its_character_until_the_user_renames_it(studio):
    project(studio)
    original = open_path(studio)
    character_name(studio, "Kat")
    ws = open_path(studio)
    if ws == original:
        raise ExpectedRegression(f"Saving Kat left the project at {ws.name!r}")
    assert ws.name == "Kat" and (ws / "project.json").is_file()
    character_name(studio, "Kitty")
    ws = open_path(studio)
    assert ws.name == "Kitty" and not (ws.parent / "Kat").exists()
    project(studio, "Neko")
    studio.open_project("Kitty")
    character_name(studio, "Neko")
    assert open_path(studio).name == "Neko 2"
    character_name(studio, "Neko")
    assert open_path(studio).name == "Neko 2"
    character_name(studio, "a/b?")
    assert open_path(studio).name == "Neko 2"
    out = api(studio, "POST", LITE + "/projects/rename", {"path": "Neko 2", "name": "My Hero"})
    assert out["name"] == "My Hero"
    character_name(studio, "Zed")
    ws = open_path(studio)
    assert ws.name == "My Hero"
    assert json.loads((ws / "project.json").read_text(encoding="utf-8"))["title"] == "My Hero"
    assert api(studio, "GET", CONCEPT + "/state")["character"]["character_name"] == "Zed"


def test_renaming_the_open_project_keeps_apply_undo_and_its_paths(studio):
    studio.reset_workspace("character")
    character_name(studio, "Kat")
    ws = open_path(studio)
    tpose = ws / "variants/default/lowpoly/tpose.png"
    tpose.parent.mkdir(parents=True, exist_ok=True)
    tpose.write_bytes(make_png_bytes((4, 4), (255, 255, 255, 255)))
    # A plugin action inside Apply creates a real transaction before the rename.
    api(studio, "POST", LITE + "/edits/apply",
        {"edits": [{"action": "character.meta", "args": {"character_name": "Kat"}, "plugin": "concept"}]})
    assert api(studio, "GET", LITE + "/history")["can_undo"]
    api(studio, "POST", LITE + "/projects/rename", {"path": ws.name, "name": "Renamed"})
    new = ws.parent / "Renamed"
    assert open_path(studio) == new and not ws.exists()
    assert api(studio, "GET", LITE + "/history")["can_undo"]
    assert str(ws) not in json.dumps(api(studio, "GET", LITE + "/state"))


def test_rename_duplicate_and_delete_a_closed_project(studio):
    project(studio, "Knight")
    root = studio.projects_dir
    art = Path("data/concept/concept.png")
    (root / "Knight" / art.parent).mkdir(parents=True, exist_ok=True)
    (root / "Knight" / art).write_bytes(b"c")
    version = root / "Knight/.polysprite/versions/x.json"
    version.parent.mkdir(parents=True)
    version.write_bytes(b"{}")
    project(studio, "Kat")
    opened = open_path(studio)
    renamed = api(studio, "POST", LITE + "/projects/rename", {"path": "Knight", "name": "Sir Knight"})
    assert (renamed["name"], renamed["new_path"], renamed["taken"]) == ("Sir Knight", "Sir Knight", False)
    assert (root / "Sir Knight" / art).read_bytes() == b"c" and not (root / "Knight").exists()
    assert open_path(studio) == opened
    copied = api(studio, "POST", LITE + "/projects/duplicate", {"path": "Sir Knight"})
    assert copied["name"] == "Sir Knight copy"
    copy = root / copied["path"]
    assert (copy / art).read_bytes() == b"c" and not (copy / ".polysprite/versions").exists()
    assert json.loads((copy / "project.json").read_text(encoding="utf-8"))["title"] == "Sir Knight copy"
    copied = api(studio, "POST", LITE + "/projects/duplicate", {"path": "Sir Knight"})
    assert copied["name"] == "Sir Knight copy 2"
    removed = api(studio, "POST", LITE + "/projects/delete", {"path": "Sir Knight"})
    assert removed["token"].endswith(" Sir Knight") and open_path(studio) == opened
    listed = api(studio, "GET", LITE + "/projects")["entries"]
    assert "Sir Knight" not in {row["path"] for row in listed} and not (root / "Sir Knight").exists()
    project(studio, "Sir Knight")
    studio.open_project("Kat")
    restored = api(studio, "POST", LITE + "/projects/undelete", {"token": removed["token"]})
    assert restored["name"] == "Sir Knight 2" and (root / "Sir Knight 2" / art).read_bytes() == b"c"
    api(studio, "POST", LITE + "/projects/undelete", {"token": removed["token"]}, status=404)
    api(studio, "POST", LITE + "/projects/undelete", {"token": "../../x"}, status=404)


def test_deleting_the_open_project_opens_the_newest_other_one(studio):
    project(studio, "Kat")
    project(studio, "Neko")
    studio.open_project("Kat")
    removed = api(studio, "POST", LITE + "/projects/delete", {"path": "Kat"})
    assert removed["path"] == "Kat"
    opened = api(studio, "GET", LITE + "/state")["project"]
    assert opened["path"] == "Neko"
    api(studio, "POST", LITE + "/projects/delete", {"path": "Neko"})
    assert api(studio, "GET", LITE + "/state")["project"] is None


def test_deleted_projects_go_at_the_next_start(host):
    studio = host()
    project(studio, "Kat")
    removed = api(studio, "POST", LITE + "/projects/delete", {"path": "Kat"})
    trash = studio.projects_dir / ".deleted"
    deleted = trash / removed["token"] / "project.json"
    assert deleted.is_file()
    assert api(studio, "GET", LITE + "/projects")["entries"] == []
    studio.close()
    host(skip_ws_prune=False)
    if deleted.is_file():
        raise ExpectedRegression("The next launch retained the deleted project")
    assert not trash.exists()


def test_a_project_open_in_another_window_is_left_alone(host, tmp_path):
    primary = host()
    project(primary, "Other")
    project(primary, "Kat")
    root = primary.projects_dir
    kat_lock = root / "Kat/.polysprite/lock.json"
    other_lock = root / "Other/.polysprite/lock.json"
    assert json.loads(kat_lock.read_text(encoding="utf-8"))["pid"] == primary.proc.pid
    other = host(sandbox=tmp_path / "other-window", extra_env={"POLYSPRITE_PROJECTS_DIR": str(root)})
    other.open_project("Other")
    for operation, fields in (("open", {}), ("rename", {"name": "X"}), ("delete", {})):
        err = api(primary, "POST", LITE + f"/projects/{operation}", {"path": "Other", **fields}, status=409)
        assert err["code"] == "in_use", err
    assert (root / "Other/project.json").is_file()
    other_lock.write_text(json.dumps({"pid": other.proc.pid, "started": 1}), encoding="utf-8")
    primary.open_project("Other")
    assert json.loads(other_lock.read_text(encoding="utf-8"))["pid"] == primary.proc.pid
    assert not kat_lock.exists()
    copied = api(primary, "POST", LITE + "/projects/duplicate", {"path": "Other"})
    assert not (root / copied["path"] / ".polysprite/lock.json").exists()


def test_agent_tools_name_rename_and_delete_projects(studio):
    jobs = LITE + "/jobs"

    def tool(tool_name, **args):
        submitted = api(studio, "POST", jobs, {"tool": tool_name, "args": args})
        return api(studio, "GET", f"{jobs}/{submitted['id']}?wait=5")

    with closing(HTTPConnection("127.0.0.1", studio.port, timeout=10)) as connection:
        connection.request("GET", LITE + "/events", headers={"Accept": "text/event-stream"})
        with connection.getresponse() as events:
            assert events.status == 200
            done = tool("new_project", kind="prop", name="Cart")
            assert done["status"] == "succeeded", done
            assert done["result"]["state"]["project"]["path"] == "Cart", done

            def next_state():
                for line in events:
                    if line.startswith(b"data:"):
                        item = json.loads(line.removeprefix(b"data:"))
                        if item["kind"] == "state":
                            return item["data"]
                pytest.fail("The state stream ended before the project changed")

            created = next_state()
            status, _, opened = studio.json("POST", LITE + "/projects/open", {"path": "Cart"},
                                           headers={"X-Polysprite-Client": "w1"})
            assert status == 200 and opened["path"] == "Cart"
            change = next_state()
            assert change["path"] == LITE + "/projects/open" and change["client"] == "w1"

    renamed = tool("rename_project", new_name="Wagon")
    assert renamed["status"] == "succeeded", renamed
    assert renamed["result"]["name"] == "Wagon" and renamed["result"]["state"]["project"]["title"] == "Wagon"
    refused = tool("delete_project", project="Wagon")
    assert refused["status"] == "failed" and refused["error"]["code"] == "no_window"
    assert refused["error"]["fix"]["needs_user_ok"] is True
    assert (studio.projects_dir / "Wagon/project.json").is_file()
    api(studio, "POST", LITE + "/settings/agents", {"without_asking": True})
    assert tool("delete_project", project="Wagon")["status"] == "succeeded"
    assert not (studio.projects_dir / "Wagon").exists()
    names = {row["name"] for row in api(studio, "GET", LITE + "/tools")["tools"]}
    assert {"rename_project", "delete_project"} <= names
    found = tool("find_tools", task="duplicate a project")
    assert found["status"] == "succeeded" and "duplicate_project" in json.dumps(found["result"])
    assert "version" in created and created["version"] <= change["version"], created
    if "duplicate_project" in names or set(created) == {"version"}:
        raise ExpectedRegression(f"Curated duplication exposed: {'duplicate_project' in names}; project event: {created}")
    assert created["path"] == LITE + "/projects/create", created
    assert created["actor"] == "agent", created
    assert "duplicate_project" not in names


def test_export_and_import_a_project_zip(studio):
    project(studio, "Kat")
    character_name(studio, "Kat")
    ws = open_path(studio)
    (ws / MESH).parent.mkdir(parents=True, exist_ok=True)
    (ws / MESH).write_bytes(b"mesh")
    api(studio, "POST", LITE + "/versions/keep", {"label": "Mine", "by_you": True})
    out = api(studio, "POST", LITE + "/projects/export", {"project": ws.name})
    assert not out["cancelled"], out
    archive = Path(out["path"])
    assert archive == studio.exports_dir / "Kat.zip"
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
    assert "Kat/project.json" in names and f"Kat/{MESH.as_posix()}" in names
    assert not any("/." in name for name in names)
    picked = api(studio, "POST", LITE + "/projects/export/pick", {"path": ws.name})
    assert Path(picked["path"]) == studio.exports_dir / "Kat.zip"
    out = upload_zip(studio, archive.read_bytes(), "Kat.zip", status=200)
    assert out["name"] == "Kat 2", out
    assert (ws.parent / "Kat 2" / MESH).read_bytes() == b"mesh"
    out = api(studio, "POST", LITE + "/projects/import", {"path": str(ws)})
    assert out["name"] == "Kat 3"
    assert not (ws.parent / "Kat 3" / ".versions").exists()
    assert not any(p.name.startswith(".importing") for p in ws.parent.iterdir())


def zip_bytes(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return buf.getvalue()


def upload_zip(studio, content, filename, *, status):
    code, _, data = studio.raw(
        "POST", f"{LITE}/projects/import/upload?file={filename}", content,
        {"Content-Type": "application/octet-stream"},
    )
    out = json.loads(data)
    assert code == status, out
    return out


@pytest.mark.parametrize(("entries", "why"), [
    ([("Kat/project.json", "{}"), ("Kat/../evil.txt", "x")], "outside the project"),
    ([("Kat/project.json", "{}"), ("C:/evil.txt", "x")], "outside the project"),
    ([("Kat/project.json", "{}"), ("Kat/run.exe", "x")], "program"),
    ([("Kat/concept.png", "x")], "no project.json"),
    ([("Kat/project.json", "not json")], "damaged"),
], ids=["parent", "absolute", "executable", "missing-envelope", "invalid-json"])
def test_import_refuses_unsafe_zips_before_writing_anything(studio, entries, why):
    project(studio, "Kat")
    before = sorted(path.name for path in studio.projects_dir.iterdir())
    out = upload_zip(studio, zip_bytes(entries), "x.zip", status=400)
    assert sorted(path.name for path in studio.projects_dir.iterdir()) == before
    assert why in out["detail"], out


def test_a_zip_link_is_refused(studio):
    link = zipfile.ZipInfo("Kat/link")
    link.external_attr = 0o120777 << 16
    project(studio, "Kat")
    envelope = (open_path(studio) / "project.json").read_bytes()
    content = zip_bytes([("Kat/project.json", envelope), (link, "../../outside")])
    code, _, data = studio.raw("POST", LITE + "/projects/import/upload?file=x.zip", content,
                              {"Content-Type": "application/octet-stream"})
    out = json.loads(data)
    if code == 200 and out.get("name") == "Kat 2":
        raise ExpectedRegression("Import accepted the archive whose entry has symbolic-link mode bits")
    assert code == 400, out
    assert "link" in out["detail"]
