"""Pinned library and permission cases through QuickJS and the native host."""

import json
from pathlib import PurePosixPath, PureWindowsPath

from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_agent_curated import _make_textured_glb

LITE = "/api/lite"
PLUGIN = "/api/plugins/folder-kit"
SCRIPT = """
definePlugin({
  actions: {
    "folder_kit.look": {
      http: "POST /look", effect: "read",
      async run(ctx) {
        const rows = await ctx.library.projects();
        const knight = await ctx.library.info("Enemies/Knight");
        return {rows: rows.map(p => [p.path, p.folder]), path: knight.path, title: knight.title};
      },
    },
    "folder_kit.info": {
      http: "POST /info", effect: "read",
      async run(ctx, {path}) { return await ctx.library.info(path); },
    },
    "folder_kit.rows": {
      http: "GET /rows", effect: "read",
      async run(ctx) { return await ctx.library.projects(); },
    },
    "folder_kit.asset": {
      http: "POST /asset", effect: "read",
      async run(ctx, {path}) { return await ctx.library.readAsset(path, "variant:default/lowpoly/base_mesh.glb"); },
    },
    "folder_kit.make": {
      http: "POST /make", effect: "global",
      async run(ctx, {name, kind = "prop", folder = ""}) {
        const created = await ctx.projects.create(kind, {title: name, folder});
        const path = created.path;
        return {folder: path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "", path};
      },
    },
    "folder_kit.permission": {
      http: "POST /permission", effect: "project", undo: "snapshot",
      async run(ctx, {op}) {
        const calls = {
          "gpu.health": () => ctx.gpu.health(),
          "gpu.call": () => ctx.gpu.call("/anima/generate", {}),
          "onnx.run": () => ctx.onnx.run("a.onnx", {}),
          "onnx.generate": () => ctx.onnx.generate("a.onnx", {}),
          "llm.available": () => ctx.llm.available("writer"),
          "llm.askOnce": () => ctx.llm.ask("writer", []),
          "library.projects": () => ctx.library.projects(),
          "library.glb": () => ctx.library.readAsset("Nothing", "variant:default/lowpoly/base_mesh.glb"),
          "handoff.setConcept": () => ctx.project.setData({concept: "x"}),
          "handoff.createProject": () => ctx.projects.create("character", {title: "Knight"}),
          "exports.list": () => ctx.exports.list(),
          "exports.stat": () => ctx.exports.stat("a.png"),
          "exports.read": () => ctx.exports.read("a.png"),
          "exports.write": () => ctx.exports.write("a.png", Uint8Array.of(120)),
        };
        return await calls[op]();
      },
    },
  },
});
"""


def request(studio, method, route, args=None, *, status=200):
    code, _, body = studio.json(method, route, args)
    assert code == status, body
    return body


def project_fixture(plugin_host, *, sibling=True):
    studio = plugin_host(("folder-kit", SCRIPT, {"permissions": ["library", "projects"]}))
    request(studio, "POST", f"{LITE}/projects/create", {"kind": "character", "title": "Caller"})
    if sibling:
        request(studio, "POST", f"{LITE}/folders/create", {"parent": "", "name": "Enemies"})
        request(studio, "POST", f"{LITE}/projects/create", {
            "kind": "character", "title": "Knight", "folder": "Enemies",
        })
        request(studio, "POST", f"{LITE}/projects/open", {"path": "Caller"})
    return studio


def test_each_permission_refusal_names_it(plugin_host):
    studio = plugin_host(("folder-kit", SCRIPT, {}))
    expected = {
        "gpu.health": "gpu", "gpu.call": "gpu", "onnx.run": "gpu", "onnx.generate": "gpu",
        "llm.available": "llm", "llm.askOnce": "llm", "library.projects": "library", "library.glb": "library",
        "handoff.setConcept": "projects", "handoff.createProject": "projects",
        "exports.list": "exports", "exports.stat": "exports",
        "exports.read": "exports", "exports.write": "exports",
    }
    diagnostics = {}
    for name, permission in expected.items():
        error = request(studio, "POST", f"{PLUGIN}/permission", {"op": name}, status=403)
        assert error["code"] == "forbidden", (name, error)
        diagnostics[name] = (permission, error["detail"])
    if all(detail == f"Plugin 'folder-kit' requires the '{perm}' permission." for perm, detail in diagnostics.values()):
        raise ExpectedRegression("All denied operations name their missing permission but omit the manifest guidance.")
    # Do this after the full set ran so an unintended grant cannot be covered by the xfail.
    for name, (permission, detail) in diagnostics.items():
        assert f'add "{permission}" to permissions' in detail, (name, detail)


def test_library_reads_other_projects_without_paths(plugin_host):
    studio = project_fixture(plugin_host)
    rows = request(studio, "GET", f"{PLUGIN}/rows")
    assert rows and all("workspace" not in str(row.get("thumb_url") or "") for row in rows)
    path = "Enemies/Knight"
    info = request(studio, "POST", f"{PLUGIN}/info", {"path": path})
    assert info["path"] == path and "workspace_dir" not in info
    assert not any(info.get(key) for key in ("path_on_disk", "projects_dir", "workspace_dir"))
    assert request(studio, "POST", f"{PLUGIN}/asset", {"path": path}, status=404)["code"] == "not_found"
    status, _, error = studio.json("POST", f"{PLUGIN}/info", {"path": "../.."})
    assert status in (400, 404) and error["code"] in ("bad_request", "not_found"), error


def test_library_names_projects_in_folders_by_their_path(plugin_host):
    studio = project_fixture(plugin_host)
    rows = {p["path"]: p for p in request(studio, "GET", f"{PLUGIN}/rows")}
    assert rows["Enemies/Knight"]["folder"] == "Enemies" and rows["Enemies/Knight"]["name"] == "Knight"
    assert all(p["folder"] == "" for path, p in rows.items() if path != "Enemies/Knight"), rows
    info = request(studio, "POST", f"{PLUGIN}/info", {"path": "Enemies/Knight"})
    assert (info["path"], info["folder"], info["title"]) == ("Enemies/Knight", "Enemies", "Knight")
    for wrong in ("Knight", "Enemies"):
        assert request(studio, "POST", f"{PLUGIN}/info", {"path": wrong}, status=404)["code"] == "not_found"


def test_create_project_lands_in_the_folder_asked_for(plugin_host):
    studio = project_fixture(plugin_host)
    made = request(studio, "POST", f"{PLUGIN}/make", {"name": "Kat", "kind": "prop", "folder": "Enemies"})
    assert made["folder"] == "Enemies"
    here = studio.projects_dir / made["path"]
    assert here.parent == studio.projects_dir / "Enemies" and (here / "project.json").is_file()
    project = request(studio, "GET", f"{LITE}/state")["project"]
    assert project["kind"] == "prop" and project["title"] == "Kat"
    errors = {}
    for folder, status, code in (
        ("Nowhere", 404, "not_found"), ("Enemies/Knight", 400, "bad_request"), ("../x", 400, "bad_request"),
    ):
        result = request(studio, "POST", f"{PLUGIN}/make", {"name": "Bo", "folder": folder}, status=status)
        assert result["code"] == code, (folder, result)
        assert request(studio, "GET", f"{LITE}/state")["project"]["path"] == made["path"]
        errors[folder] = result
    assert request(studio, "POST", f"{PLUGIN}/make", {"name": "Bo"})["folder"] == ""
    name = project["data"]["character"]["character_name"]
    for folder, wording in (("Nowhere", "There's no folder called 'Nowhere'."),
                            ("Enemies/Knight", "Knight is a project, not a folder.")):
        assert errors[folder]["field"] == "folder" and errors[folder]["detail"] == wording, (folder, errors[folder])
    assert errors["../x"]["field"] == "folder", errors
    if name == "":
        raise ExpectedRegression("The folder and title are correct, but the project's name is empty.")
    assert name == "Kat"


def library_fixtures(plugin_host):
    studio = plugin_host(("folder-kit", SCRIPT, {"permissions": ["library"]}), project=None)
    for name in ("Hero", "Sketch"):
        request(studio, "POST", f"{LITE}/projects/create", {"kind": "character", "title": name})
        project = studio.projects_dir / name
        concept = project / "data/concept/concept.png"
        concept.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4), (20, 30, 40)).save(concept)
        if name == "Hero":
            # The POSITION accessor and its vertices span exactly 1 m on Y.
            _make_textured_glb(project / "variants/default/lowpoly/rigged_mesh.glb")
    return studio


def test_other_projects_reach_plugins_with_the_apps_addresses_but_no_paths(plugin_host):
    studio = library_fixtures(plugin_host)
    assert request(studio, "GET", f"{LITE}/state")["project"]["path"] == "Sketch"
    hero = request(studio, "POST", f"{PLUGIN}/info", {"path": "Hero"})
    assert hero["path"] == "Hero" and hero["folder"] == ""
    summary = json.dumps(hero, ensure_ascii=False).casefold().replace("\\\\", "/")
    assert str(studio.sandbox).replace("\\", "/").casefold() not in summary
    for asset in hero["assets"]:
        assert not PureWindowsPath(asset["rel_path"]).drive
        assert not PurePosixPath(asset["rel_path"]).is_absolute()
        assert asset["url"].startswith("/api/lite/library/asset?")
        status, _, payload = studio.raw("GET", asset["url"])
        assert status == 200
        assert payload.startswith(b"glTF" if asset["type"] == "mesh/glb" else b"\x89PNG\r\n\x1a\n")
