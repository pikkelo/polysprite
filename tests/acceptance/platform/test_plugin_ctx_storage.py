"""The original ctx data and export cases with real QuickJS brokers."""

import base64
from io import BytesIO
import os
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

import pytest

from regressions import ExpectedRegression

PLUGIN = "/api/plugins/ctx-kit"
LITE = "/api/lite"
MOTW = "[ZoneTransfer]\r\nZoneId=3\r\n"
SOURCE = """
function operation(ctx, args) {
  const broker = {
    own: ctx.me.data, variant: ctx.variantData(args.variant ?? "default"), exports: ctx.exports,
  }[args.broker];
  return {value: broker[args.op](...args.values)};
}
definePlugin({
  actions: {
    "ctx_kit.get": {
      title: "Read fixture data", http: "POST /get", effect: "read", run: operation,
    },
    "ctx_kit.put": {
      title: "Write fixture data", http: "POST /put", effect: "project", undo: "snapshot",
      run: operation,
    },
    "ctx_kit.abort": {
      title: "Refuse fixture edit", effect: "project", undo: "snapshot",
      run() { throw new ActionError("Fixture failure.", {code: "bad_request"}); },
    },
    "ctx_kit.archive": {
      http: "POST /archive", effect: "global",
      run(ctx, {entries}) {
        const {blob} = ctx.kernels.zip_create({entries});
        return ctx.exports.writeNewBlob("k.zip", blob);
      },
    },
    "ctx_kit.private": {
      title: "Write the scoped state", effect: "project", undo: "snapshot", http: "POST /private",
      run(ctx, {patch}) { return {ext: ctx.project.setExt(patch), data: ctx.project.data()}; },
    },
    "ctx_kit.peek": {
      title: "Read the scoped state", effect: "read", http: "GET /peek",
      run(ctx) { return {ext: ctx.project.ext(), project: ctx.project.info()}; },
    },
    "ctx_kit.public": {
      title: "Write project data", effect: "project", undo: "snapshot", http: "POST /public",
      run(ctx, {patch}) { return ctx.project.setData(patch); },
    },
  },
});
"""


@pytest.fixture
def brokers(plugin_host):
    return plugin_host(("ctx-kit", SOURCE, {"permissions": ["exports", "projects"]}))


def invoke(studio, broker, op, values=(), variant=None):
    read = op in {"read", "readText", "list", "stat", "exists"}
    args = {"broker": broker, "op": op, "values": values}
    if variant is not None:
        args["variant"] = variant
    status, _, reply = studio.json("POST", PLUGIN + ("/get" if read else "/put"), args)
    return status, reply


def value(studio, broker, op, *values, variant=None):
    status, reply = invoke(studio, broker, op, values, variant)
    assert status == 200, reply
    return reply["value"]


def refused(studio, broker, op, *values, variant=None):
    status, reply = invoke(studio, broker, op, values, variant)
    assert status >= 400, reply
    return reply


def b64(data):
    return {"$b64": base64.b64encode(data).decode("ascii")}


def zip_of(*names):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, "x")
    return buffer.getvalue()


def zone(path):
    try:
        with open(f"{path}:Zone.Identifier", encoding="ascii", newline="") as stream:
            return stream.read()
    except FileNotFoundError:
        return None


def test_me_data_is_the_plugins_own_folder(brokers):
    value(brokers, "own", "write", "cache/x.json", '{"a": 1}')
    assert value(brokers, "own", "readText", "cache/x.json") == '{"a": 1}'
    assert (brokers.data_dir / "plugin-data/ctx-kit/cache/x.json").is_file()


def test_exports_are_flat_typed_and_dont_replace_by_default(brokers):
    name = "pal.gpl"
    assert value(brokers, "exports", "write", name, "GIMP") == {"ok": True, "bytes": 4}
    status, collision = invoke(brokers, "exports", "write", [name, "x"])
    assert status >= 400 and "already a 'pal.gpl'" in collision["detail"], collision
    explicit = value(brokers, "exports", "writeNewText", "pal-2.gpl", "x")
    assert explicit["file"] == "pal-2.gpl"
    assert "already" in refused(brokers, "exports", "writeNewText", "pal-2.gpl", "again")["detail"]
    assert value(brokers, "exports", "write", name, "y", {"replace": True}) == {"ok": True, "bytes": 1}
    runnable = refused(brokers, "exports", "write", "run.exe", "x")
    assert "never write" in runnable["detail"]
    nested = refused(brokers, "exports", "write", "sub/a.png", "x")
    assert "plain file names" in nested["detail"]
    assert sorted(value(brokers, "exports", "list")) == ["pal-2.gpl", "pal.gpl"]
    assert value(brokers, "exports", "read", name) == b64(b"y")
    stats = value(brokers, "exports", "stat", name)
    assert stats["size"] == 1
    assert stats["modified"] == pytest.approx((brokers.exports_dir / name).stat().st_mtime, abs=0.002, rel=0)
    assert "gone.gpl" in refused(brokers, "exports", "stat", "gone.gpl")["detail"]
    write = {"broker": "exports", "op": "write", "values": ["b.png", "x"]}
    code, _, error = brokers.json("POST", f"{PLUGIN}/get", write)
    assert code == 403 and "read-only" in error["detail"] and not (brokers.exports_dir / "b.png").exists()


def test_session_get_withholds_where_the_project_lives(brokers):
    status, _, reply = brokers.json("GET", f"{PLUGIN}/peek")
    assert status == 200, reply
    project = reply["project"]
    assert "workspace_dir" not in project and "paths" not in project
    assert project["kind"] == "character"
    assert project["path"].startswith("Untitled")
    assert project["active_variant"] == "default"
    assert "/" not in project["path"] and "\\" not in project["path"]


def test_project_read_takes_the_open_projects_files_only(brokers):
    # variantData addresses files only in the current project's owner subtree.
    _, _, peek = brokers.json("GET", f"{PLUGIN}/peek")
    root = brokers.projects_dir / peek["project"]["path"] / "variants/default/ctx-kit"
    (root / "views/painted").mkdir(parents=True)
    (root / "views/painted/view_0.png").write_bytes(b"png0")
    (root / "views/cameras.json").write_bytes(b"{}")
    assert value(brokers, "variant", "read", "views/painted/view_0.png") == b64(b"png0")
    assert value(brokers, "variant", "read", "views/cameras.json") == b64(b"{}")
    for relative in ("views/../meta.json", "meta.json", "asset:default/name", "C:/x.glb"):
        assert refused(brokers, "variant", "read", relative)["code"] in ("not_found", "forbidden", "bad_request")
    assert refused(brokers, "variant", "read", "views/cameras.json", variant="../..")["code"] in (
        "forbidden", "bad_request",
    )
    outside = brokers.sandbox / "elsewhere.glb"
    outside.write_bytes(b"secret")
    assert refused(brokers, "variant", "read", str(outside))["code"] in ("forbidden", "bad_request")
    assert brokers.json("POST", f"{LITE}/projects/create", {"kind": "character", "title": "Other"})[0] == 200
    assert refused(brokers, "variant", "read", "views/cameras.json")["code"] == "not_found"
    assert outside.read_bytes() == b"secret"


def test_session_set_writes_only_the_plugins_namespace(plugin_host):
    other = '''
definePlugin({actions: {"other_kit.peek": {
  http: "GET /peek", effect: "read", run(ctx) { return ctx.project.ext(); },
}}});
'''
    studio = plugin_host(
        ("ctx-kit", SOURCE, {"permissions": ["projects"]}), ("other-kit", other, {}),
    )
    status, _, state = studio.json("GET", f"{LITE}/state")
    assert status == 200
    version = state["version"]
    status, _, reply = studio.json("POST", f"{PLUGIN}/private", {"patch": {"n": 1}})
    assert status == 200 and reply["ext"] == {"n": 1}, reply
    assert studio.json("GET", "/api/plugins/other-kit/peek")[2] == {}
    status, _, state = studio.json("GET", f"{LITE}/state")
    assert status == 200 and state["version"] > version, state

    # Decision 9 makes public project data writable with projects permission.
    status, _, public = studio.json("POST", f"{PLUGIN}/public", {"patch": {"prompt": "x"}})
    assert status == 200 and public["prompt"] == "x", public
    status, _, error = studio.json(
        "POST", f"{PLUGIN}/private", {"patch": {"n": 2}}, headers={"If-Match": str(version)},
    )
    assert status == 409 and error["code"] == "stale", error
    status, _, reply = studio.json("POST", f"{PLUGIN}/private", {"patch": {"n": None}})
    assert status == 200 and reply["ext"] == {} and reply["data"]["prompt"] == "x", reply


def test_outfit_data_writes_need_declared_writes_and_apply_undo_covers_them(brokers):
    # The native broker owns the caller's variant subtree. The action's Undo
    # policy governs that subtree even when its public artifact list is empty.
    _, _, peek = brokers.json("GET", f"{PLUGIN}/peek")
    path = brokers.projects_dir / peek["project"]["path"] / "variants/default/ctx-kit"
    value(brokers, "variant", "write", "keep.txt", "before")
    assert (path / "keep.txt").read_text(encoding="utf-8") == "before"
    def put(name, data):
        return {"action": "ctx_kit.put", "args": {"broker": "variant", "op": "write", "values": [name, data]}, "plugin": "ctx-kit"}

    edits = [put("keep.txt", "after"), put("deep/new.bin", b64(b"\x01"))]
    status, _, body = brokers.json("POST", f"{LITE}/edits/apply", {
        "edits": edits + [{"action": "ctx_kit.abort", "args": {}, "plugin": "ctx-kit"}],
    })
    assert status == 400 and body["code"] == "bad_request", body
    assert (path / "keep.txt").read_text(encoding="utf-8") == "before" and not (path / "deep").exists()
    assert value(brokers, "variant", "readText", "keep.txt") == "before"
    status, _, body = brokers.json("POST", f"{LITE}/edits/apply", {"edits": edits})
    assert status == 200, body
    assert value(brokers, "variant", "list") == ["deep/new.bin", "keep.txt"]
    assert brokers.json("POST", f"{LITE}/undo", {})[0] == 200
    assert value(brokers, "variant", "readText", "keep.txt") == "before"
    assert not (path / "deep").exists()
    assert value(brokers, "variant", "remove", "keep.txt") == {"removed": True}
    assert refused(brokers, "variant", "read", "keep.txt", variant="nobody")["code"] == "not_found"


def test_data_goes_anywhere_and_caches_only_in_data_folders(brokers):
    unsupported = {}
    for name in ("sheet.png", "crate.glb", "pal.gpl", "hit.ogg", "font.ttf", "notes.json"):
        for broker in ("own", "exports"):
            status, answer = invoke(brokers, broker, "write", [name, "x"])
            if status == 403:
                unsupported[(name, broker)] = answer["detail"]
                continue
            assert status == 200 and answer["value"] == {"ok": True, "bytes": 1}, answer
            assert value(brokers, broker, "read", name) == b64(b"x")
    assert value(brokers, "own", "write", "cache.dat", "x") == {"ok": True, "bytes": 1}
    assert value(brokers, "own", "read", "cache.dat") == b64(b"x")
    assert "own data folder" in refused(brokers, "exports", "write", "c.dat", "x")["detail"]
    # Undeclared GLB needs a manifest data-type opt-in on this branch.
    assert set(unsupported) == {("crate.glb", "own"), ("crate.glb", "exports")}, unsupported
    assert all("'crate.glb' isn't an allowed file type" in error for error in unsupported.values())


@pytest.mark.skipif(os.name != "nt", reason="The Mark-of-the-Web is an NTFS stream.")
def test_everything_a_plugin_writes_to_exports_is_marked(brokers):
    for name, data in (
        ("pal.gpl", "GIMP"), ("sheet.png", b64(b"x")), ("doc.xml", "<?mso-application?>"),
        ("art.zip", b64(zip_of("a.png"))),
    ):
        value(brokers, "exports", "write", name, data)
        assert zone(brokers.exports_dir / name) == MOTW, name
    value(brokers, "own", "write", "doc.xml", "x")
    assert zone(brokers.data_dir / "plugin-data/ctx-kit/doc.xml") is None


@pytest.mark.parametrize("broker", ["exports", "own", "variant"])
def test_zips_a_plugin_writes_are_written_again_from_their_checked_entries(brokers, broker):
    data = zip_of("run.bat") + zip_of("pic.png")
    status, reply = invoke(brokers, broker, "write", ["cat.zip", b64(data)])
    if status == 403:
        assert "run.bat" in reply["detail"] and "never write" in reply["detail"], reply
        assert "cat.zip" not in value(brokers, broker, "list")
    else:
        assert status == 200 and reply["value"]["ok"], reply
        rebuilt = base64.b64decode(value(brokers, broker, "read", "cat.zip")["$b64"])
        assert b"run.bat" not in rebuilt and rebuilt.count(b"PK\x05\x06") == 1
        with ZipFile(BytesIO(rebuilt)) as archive:
            assert archive.namelist() == ["pic.png"] and archive.read("pic.png") == b"x" and not archive.comment
    bad = zip_of("pic.png").replace(b"pic.png", b"run.bat", 1)
    error = refused(brokers, broker, "write", "hdr.zip", b64(bad))
    assert "hdr.zip" not in value(brokers, broker, "list")
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(ZipInfo("a.json", (2020, 1, 2, 3, 4, 6)), "{}" * 100, ZIP_DEFLATED)
        archive.writestr(ZipInfo("b.png", (2021, 1, 1, 0, 0, 0)), "x" * 100, ZIP_STORED)
        archive.comment = b"PK hidden"
    value(brokers, broker, "write", "kept.zip", b64(output.getvalue()))
    rebuilt = base64.b64decode(value(brokers, broker, "read", "kept.zip")["$b64"])
    with ZipFile(BytesIO(rebuilt)) as archive:
        assert [(row.filename, row.compress_type, row.date_time) for row in archive.infolist()] == [
            ("a.json", ZIP_DEFLATED, (2020, 1, 2, 3, 4, 6)),
            ("b.png", ZIP_STORED, (2021, 1, 1, 0, 0, 0)),
        ]
        assert archive.read("a.json") == b"{}" * 100 and not archive.comment
    assert "reads back" in error["detail"], error


def test_programs_scripts_and_web_files_never_go_loose_in_me_data_or_exports(brokers):
    names = ("run.exe", "go.bat", "page.js", "tool.ps1", "x.lnk", "setup.msi", "a.py",
             "scene.gd", "index.html", "noext", "x.weird")
    unexpected = []
    for name in names:
        errors = set()
        for broker in ("own", "exports", "variant"):
            status, result = invoke(brokers, broker, "write", [name, "fixture"])
            if status == 200:
                assert result["value"] == {"ok": True, "bytes": 7}
                unexpected.append((name, broker))
                continue
            assert result["code"] == "forbidden", (name, broker, result)
            assert any(text in result["detail"] for text in (
                "never write", "inside a .zip", "isn't an allowed file type",
            )), (name, broker, result)
            errors.add(result["detail"])
        assert len(errors) <= 1, (name, errors)
    for broker in ("own", "exports", "variant"):
        assert set(names) & set(value(brokers, broker, "list")) == {
            name for name, written_to in unexpected if written_to == broker
        }
    # The native variant workspace intentionally supports sandboxed playtest
    # source. Keep the loose-file refusals exact in private and export brokers.
    assert unexpected == [("page.js", "variant"), ("index.html", "variant")]


def test_broker_write_rejects_non_byte_arguments(brokers):
    for broker in ("own", "exports", "variant"):
        error = refused(brokers, broker, "write", "e.png", 5)
        assert error["code"] == "bad_request" and "buffer" in error["detail"].lower(), error
        assert "e.png" not in value(brokers, broker, "list")


def test_web_and_engine_files_go_only_inside_zips_and_such_a_zip_is_marked(brokers):
    for name, paths in (("game.zip", ("player.gd", "web/index.html", "a.png")),
                        ("art.zip", ("a.png", "b/c.json"))):
        value(brokers, "exports", "write", name, b64(zip_of(*paths)))
        here = brokers.exports_dir / name
        with ZipFile(here) as archive:
            assert sorted(archive.namelist()) == sorted(paths)
            assert all(archive.read(path) == b"x" for path in paths)
        if os.name == "nt":
            assert zone(here) == MOTW
    for name, diagnostic in (("inner.zip", "zip inside a zip"), ("tool.exe", "never write"),
                             ("../up.png", "safely"), ("C:/x.png", "safely")):
        error = refused(brokers, "exports", "write", "bad.zip", b64(zip_of(name)))
        assert diagnostic in error["detail"], (name, error)
    assert "isn't a zip" in refused(brokers, "exports", "write", "fake.zip", "not a zip")["detail"]
    assert value(brokers, "exports", "list") == ["art.zip", "game.zip"]
    status, _, result = brokers.json("POST", PLUGIN + "/archive", {"entries": {"a.gd": "x", "b.png": "x"}})
    assert status == 200 and result["file"] == "k.zip", result
    path = brokers.exports_dir / "k.zip"
    with ZipFile(path) as archive:
        assert [(name, archive.read(name)) for name in archive.namelist()] == [("a.gd", b"x"), ("b.png", b"x")]
    if os.name == "nt":
        assert zone(path) == MOTW
