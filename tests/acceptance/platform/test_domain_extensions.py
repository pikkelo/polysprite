"""Workbench pages, project handoff and owned clip metadata through real plugins."""
import io
import json
import time
from urllib.parse import quote

from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_plugin_kernels import binary, unpack
from test_projects_manage import LOWPOLY, LITE, api, open_path, project, stage_project
from test_props import PARTS, open_prop
from test_ui_frames import base_of
from bundled_plugins import textured_box_glb

CLIPS = LOWPOLY + "/clips"


def png(color=(200, 30, 30, 255), size=(8, 4)):
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()
UI = LITE + "/ui/manifest"
PLUGINS = LITE + "/plugins"

TOYROOM = """
definePlugin({
  screens: {toyroom: {label: "Toy Room", layout: "workbench"}},
  pages: [{id: "bench", slot: "screen.workbench", screen: "toyroom", scripts: ["bench.js"]}],
});
"""


def toyroom(plugin_host, source=TOYROOM, enabled=True):
    return plugin_host(("toyroom", source, {"files": {"ui/bench.js": "bench(1)"}}), enabled=enabled, project=None)


def test_invalid_screen_layout_is_rejected(plugin_host):
    studio = toyroom(plugin_host, 'definePlugin({screens: {oops: {label: "Oops", layout: "floating"}}});', enabled=False)
    status, _, body = studio.json("POST", PLUGINS + "/enable", {"name": "toyroom"})
    screens = api(studio, "GET", UI)["screens"]
    if status == 200 and body["state"] == "on" and any(item["id"] == "oops" and item["layout"] == "workbench" for item in screens):
        raise ExpectedRegression("The invalid floating layout loads as a workbench")
    assert status == 400, (body, screens)
    assert "layout is one of gallery, workbench" in json.dumps(body), body
    assert not any(item["id"] == "oops" for item in api(studio, "GET", UI)["screens"])


HANDOFF = """
definePlugin({ actions: {
  "lab.run": {http: "POST /handoff", effect: "project", undo: "snapshot",
    run(ctx, {action, args}) {
      for (const key of ["image", "tpose_image", "mesh_glb"]) {
        if (key in args) {
          args[key] = ctx.blobs.create(Uint8Array.from(atob(args[key]), value => value.charCodeAt(0)));
        }
      }
      return ctx.call(action, args);
    }},
  "lab.project": {http: "POST /project", effect: "global",
    run(ctx, {title, kind}) { return ctx.projects.create(kind, {title}); }},
}});
"""


def test_ctx_handoff_updates_identity_concept_outfit_and_guards_new_project(plugin_host):
    studio = plugin_host(("lab", HANDOFF, {"permissions": ["projects"]}))
    route = "/api/plugins/lab/handoff"
    image = binary(png((40, 120, 240, 200), (16, 16)))["$b64"]
    api(studio, "POST", route, {"action": "handoff.identity", "args": {
        "character_name": "Goblin Alchemist", "appearance_tags": "green skin, goggles",
    }})

    def data():
        return api(studio, "GET", LITE + "/state")["project"]["data"]

    assert data()["character"]["character_name"] == "Goblin Alchemist"
    for prompt in ("goblin alchemist", "goblin alchemist 2"):
        api(studio, "POST", route, {"action": "handoff.concept", "args": {"image": image, "prompt": prompt,
                  "width": 1024, "height": 1024, "pixel_art": True}})
    saved = data()
    first, second = saved["concepts"]
    assert first["meta"]["prompt"] == "goblin alchemist"
    # the handed-off picture is final: stored at its own size, with the generation size kept for regenerating
    assert [first["width"], first["height"], first["meta"]["width"]] == [16, 16, 1024]
    assert second["meta"]["prompt"] == "goblin alchemist 2" and saved["main_concept_id"] == second["id"]
    api(studio, "POST", route, {"action": "handoff.outfit", "args": {
        "name": "Lab Coat", "outfit_prompt": "stained coat", "tpose_image": image,
        "mesh_glb": binary(textured_box_glb())["$b64"],
    }})
    ws = open_path(studio)
    assert "lab_coat" in data()["variants"]
    assert (ws / "variants/lab_coat/lowpoly/uv_mesh.glb").read_bytes()[:4] == b"glTF"
    create = "/api/plugins/lab/project"
    api(studio, "POST", create, {"title": "Fresh Prop", "kind": "prop"})
    live = api(studio, "GET", LITE + "/state")["project"]
    assert live["kind"] == "prop" and live["title"] == "Fresh Prop"
    api(studio, "POST", LITE + "/projects/pending", {"path": live["path"], "count": 2})
    refusal = api(studio, "POST", create, {"title": "Other", "kind": "character"}, status=409)
    assert refusal["code"] == "pending_edits" and "waiting for Apply" in refusal["detail"]
    assert api(studio, "GET", LITE + "/state")["project"]["path"] == live["path"]


def clip(name="Test Walk"):
    rotation = [[0.0, 0.0, 0.0, 1.0] for _ in range(16)]
    rotation[8] = [0.0, 0.258819, 0.0, 0.965926]
    return {"name": name, "fps": 30.0, "loop": True, "play": "loop", "in_place": False,
            "joints": {"Hips": {"r": rotation}}, "root": [[0.0, 0.0, i * 0.02] for i in range(16)], "meta": {}}


CLIP_MAKER = """
definePlugin({ actions: {
  "clip_maker.inspect": {http: "GET /inspect", effect: "read", async run(ctx) {
    return {rig: await ctx.call("rig.read", {}), clips: await ctx.call("clips.list", {})};
  }},
  "clip_maker.make": {http: "POST /make", effect: "project", undo: "snapshot", run(ctx, {clip}) {
    return ctx.call("clips.add", {clip});
  }},
  "clip_maker.edit": {http: "POST /edit", effect: "project", undo: "snapshot", async run(ctx, {id, note}) {
    const clip = await ctx.call("clips.get", {clip_id: id});
    return ctx.call("clips.replace", {clip_id: id, clip: {...clip, meta: {"clip-maker": {note}}}});
  }},
}});
"""


def test_plugin_rig_read_and_clips_meta_isolation_and_undo(plugin_host):
    studio = plugin_host(("clip-maker", CLIP_MAKER, {"permissions": ["projects", "library"]}),
                         ("clip-denied", CLIP_MAKER.replace("clip_maker.", "clip_denied."), {"permissions": ["library"]}))
    assert api(studio, "GET", "/api/plugins/clip-maker/inspect")["rig"]["version"] == 2
    test_clip = {**clip("Spin"), "meta": {"clip-maker": {"note": "v1"}, "other-plugin": {"spoof": True}}}
    api(studio, "POST", "/api/plugins/clip-denied/make", {"clip": test_clip}, status=403)
    apply = LITE + "/edits/apply"
    api(studio, "POST", apply, {"edits": [{"action": "clip_maker.make", "args": {"clip": test_clip}, "plugin": "clip-maker"}]})
    spin = next(row for row in api(studio, "GET", CLIPS)["clips"] if row["name"] == "Spin")
    cid = spin["id"]
    assert spin["meta"] == {"clip-maker": {"note": "v1"}}
    api(studio, "POST", apply, {"edits": [{"action": "clip_maker.edit", "args": {"id": cid, "note": "v2"}, "plugin": "clip-maker"}]})
    assert api(studio, "GET", CLIPS + "/" + cid)["meta"] == {"clip-maker": {"note": "v2"}}
    api(studio, "POST", LITE + "/undo", {})
    assert api(studio, "GET", CLIPS + "/" + cid)["meta"] == {"clip-maker": {"note": "v1"}}


def test_clip_format_scale_arbitrary_fps_and_joint_rename(studio):
    open_prop(studio)
    part = api(studio, "POST", PARTS + "/detect", {})["parts_state"]["parts"][0]
    update = {"parts": [{"id": part["id"], "name": "Part_3"}], "bake": False}
    api(studio, "POST", PARTS, update)
    scales = [[1,1,1], [1.2,.8,1.2], [.9,1.1,.9], [1,1,1], [1,1,1], [1,1,1]]
    saved = api(studio, "POST", CLIPS, {"clip": {"name": "Bounce", "space": "local_delta", "fps": 30,
        "stepped_fps": 15, "play": "once", "joints": {"Part_3": {"r": [[0,0,0,1]] * 6, "s": scales}}}})["clip"]
    assert saved["space"] == "local_delta" and saved["stepped_fps"] == 15
    assert saved["play"] == "once" and saved["loop"] is False
    update["parts"][0]["name"] = "Turret"
    api(studio, "POST", PARTS, update)
    renamed = api(studio, "GET", CLIPS + "/" + saved["id"])
    assert "Turret" in renamed["joints"] and "Part_3" not in renamed["joints"]
    assert len(renamed["joints"]["Turret"]["s"]) == 6
    for actual, expected in zip(renamed["joints"]["Turret"]["s"], scales):
        assert actual == pytest.approx(expected)


BOOK = """
definePlugin({ actions: {
  "book.rows": {http: "GET /rows", effect: "read", run(ctx) { return ctx.library.projects(); }},
  "book.asset": {http: "POST /asset", effect: "read", async run(ctx, {path, id}) {
    const info = await ctx.library.info(path);
    return {info, bytes: ctx.blobs.read(await ctx.library.readAssetBlob(path, id))};
  }},
}});
"""
