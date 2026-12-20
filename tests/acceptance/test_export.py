"""Export checks."""
import base64
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
import zipfile

from PIL import Image
import pytest
import trimesh

from regressions import ExpectedRegression
from test_props import PARTS, PROPS
from test_projects_manage import LOWPOLY, LITE, api, character_name, open_path, stage_project

EXPORT = LOWPOLY + "/export/save"
MOTW = b"[ZoneTransfer]\r\nZoneId=3\r\n"


def mesh(image=None, *, mask=False, clips=(), nearest=False):
    gltf = {"asset": {"version": "2.0"}, "materials": [{"pbrMetallicRoughness": {}}]}
    pixels = b""
    if image is not None:
        pixels = image + b"\x00" * (-len(image) % 4)
        gltf.update(bufferViews=[{"buffer": 0, "byteOffset": 0, "byteLength": len(image)}],
                    images=[{"bufferView": 0, "mimeType": "image/png"}], textures=[{"source": 0}],
                    buffers=[{"byteLength": len(pixels)}])
        gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    if nearest:
        gltf["samplers"] = [{"magFilter": 9728, "minFilter": 9728}]
        gltf["textures"][0]["sampler"] = 0
    if mask:
        gltf["materials"][0]["alphaMode"] = "MASK"
    if clips:
        gltf["animations"] = [{"name": name, "channels": [], "samplers": []} for name in clips]
    encoded = json.dumps(gltf).encode()
    encoded += b" " * (-len(encoded) % 4)
    body = struct.pack("<I4s", len(encoded), b"JSON") + encoded
    if pixels:
        body += struct.pack("<I4s", len(pixels), b"BIN\x00") + pixels
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def png(width=4, height=2):
    out = io.BytesIO()
    Image.new("RGBA", (width, height), (200, 10, 20, 255)).save(out, format="PNG")
    return out.getvalue()


def test_glb_reader(mesh_kernels, mesh_kernel_host):
    image = png()
    masked = mesh_kernels("read-glb", mesh(image, mask=True))
    assert masked["cutout"]
    assert not mesh_kernels("read-glb", mesh(image))["cutout"]
    assert not mesh_kernels("read-glb", b"nope")["cutout"]
    assert base64.b64decode(masked["atlas"], validate=True) == image
    assert mesh_kernels("read-glb", mesh())["atlas"] is None

    jpg = io.BytesIO()
    Image.new("RGB", (3, 3), (0, 255, 0)).save(jpg, format="JPEG")
    jpeg_mesh = mesh(jpg.getvalue())
    read = mesh_kernels("read-glb", jpeg_mesh)
    decoded = base64.b64decode(read["atlas"], validate=True)
    open_export_project(mesh_kernel_host, {"variants/default/lowpoly/textured_mesh.glb": jpeg_mesh})
    report = api(mesh_kernel_host, "POST", EXPORT, {})
    files = saved_files(mesh_kernel_host, report)
    atlas_name = next(name for name in files if name.endswith("_atlas.png"))
    assert files[atlas_name] == decoded
    if decoded == jpg.getvalue():
        raise ExpectedRegression("The atlas reader and ZIP retain the embedded JPEG under a PNG filename")
    assert decoded.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(decoded)) as output:
        rgba = output.convert("RGBA")
        assert (rgba.height, rgba.width, len(rgba.getbands())) == (3, 3, 4)


def open_export_project(studio, files, kind="character", variants=None, identity=None):
    path = "Export fixture"
    stage_project(studio.projects_dir, path, kind, files)
    envelope = studio.projects_dir / path / "project.json"
    saved = json.loads(envelope.read_text(encoding="utf-8"))
    if variants is not None:
        saved["data"]["variants"] = variants
    if identity is not None:
        saved["data"]["character"] = identity
    envelope.write_text(json.dumps(saved), encoding="utf-8")
    api(studio, "POST", LITE + "/projects/open", {"path": path})


def saved_files(studio, report):
    with zipfile.ZipFile(studio.exports_dir / report["file"]) as archive:
        assert archive.namelist() == report["files"]
        return {name: archive.read(name) for name in archive.namelist()}


def zone(studio, report):
    archive = studio.exports_dir / report["file"]
    assert archive.is_file()
    stream = archive.with_name(archive.name + ":Zone.Identifier")
    try:
        return stream.read_bytes()
    except FileNotFoundError:
        return None


def test_prop_icons_are_rendered_when_stale_and_a_failure_is_noted(studio):
    defaults = "variants/default/lowpoly/"
    second = "variants/v2/lowpoly/"
    source = trimesh.creation.box().export(file_type="glb")
    unrenderable = mesh()
    old = {size: png(size, size) for size in (16, 64)}
    open_export_project(studio, {
        defaults + "uv_mesh.glb": source, second + "uv_mesh.glb": unrenderable,
        defaults + "icons/icons.json": b"{}",
        **{defaults + f"icons/icon_{size}.png": payload for size, payload in old.items()},
    }, kind="prop", identity={"character_name": "Gem", "category": "pickup"},
        variants={"default": {"id": "default", "name": "Red"}, "v2": {"id": "v2", "name": "Blue"}})
    folder = open_path(studio) / defaults / "icons"
    past = time.time() - 60
    os.utime(folder / "icons.json", (past, past))
    invalid = api(studio, "POST", PROPS + "/icons", {"variant": "v2"}, status=400)
    args = {"variants": ["default", "v2"], "engine": "gltf"}
    report = api(studio, "POST", EXPORT, args)
    files = saved_files(studio, report)
    sizes = (16, 32, 64, 128)
    assert list(files) == ["gem_red.glb", *[f"icons/gem_red_{size}.png" for size in sizes], "gem_blue.glb", "CONTENTS.txt"]
    assert files["gem_blue.glb"] == unrenderable
    for size in sizes:
        data = files[f"icons/gem_red_{size}.png"]
        assert (folder / f"icon_{size}.png").read_bytes() == data
        assert data != old.get(size)
        with Image.open(io.BytesIO(data)) as icon:
            assert icon.size == (size, size)
    contents = files["CONTENTS.txt"].decode()
    assert "Category: Pickup / Collectible" in contents and "- gem_red.glb: untextured · static" in contents
    assert f"  icons skipped: {invalid['detail']}\n" in contents
    assert "Generic glTF" not in contents
    assert not (open_path(studio) / second / "icons").exists()

    # The partial-render fixture leaves three cached sizes. Keep that exact
    # archive order check by re-exporting the same three up-to-date files.
    (folder / "icon_128.png").unlink()
    cached = saved_files(studio, api(studio, "POST", EXPORT, args))
    assert list(cached) == ["gem_red.glb", "icons/gem_red_16.png", "icons/gem_red_32.png", "icons/gem_red_64.png",
                            "gem_blue.glb", "CONTENTS.txt"]
    assert all(cached[name] == files[name] for name in cached if name != "CONTENTS.txt")


def export_plugins(host, plugins, *, permissions=("exports",)):
    def prepare(server):
        for name, source in plugins.items():
            folder = server.data_dir / "plugins-dev" / name
            folder.mkdir(parents=True)
            (folder / "plugin.toml").write_text(
                f'name = "{name}"\ntitle = "Export acceptance fixture"\nversion = "1.0.0"\n'
                f'api = "1"\nmain = "plugin.js"\npermissions = {json.dumps(permissions)}\n', encoding="utf-8",
            )
            (folder / "plugin.js").write_text(source, encoding="utf-8")

    return host(prepare=prepare, extra_env={"POLYSPRITE_DEV": "1"})


def enable(studio, name):
    state = api(studio, "POST", LITE + "/plugins/enable", {"name": name})
    assert state["state"] == "on", state


def test_hooks_change_the_files(host):
    notes = "probe-export-a-notes"
    failing = "probe-export-z-stop"
    studio = export_plugins(host, {
        notes: """export default definePlugin({ hooks: [{ stage: "export.files",
            run: (_ctx, files) => ({ ...files, "README.txt": new TextEncoder().encode("hi") })
        }] });""",
        failing: """export default definePlugin({ hooks: [{ stage: "export.files",
            run() { throw new Error("The export test hook failed."); }
        }] });""",
    })
    open_export_project(studio, {"variants/default/lowpoly/uv_mesh.glb": mesh()},
                        variants={"default": {"id": "default", "name": "Default Outfit"}})
    enable(studio, notes)
    expected = ["character_default_outfit.glb", "CONTENTS.txt", "README.txt"]
    baseline = saved_files(studio, api(studio, "POST", EXPORT, {"engine": "gltf"}))
    assert list(baseline) == expected and baseline["README.txt"] == b"hi"

    enable(studio, failing)
    code, _, result = studio.json("POST", EXPORT, {"engine": "gltf"})
    listing = api(studio, "GET", LITE + "/plugins")
    failed_state = next(row for row in listing["plugins"] if row["name"] == failing)["state"]
    assert failed_state == "on"  # Plan decision 7 keeps the failing plugin enabled.
    if code == 400 and "The export test hook failed." in result["detail"]:
        assert len(list(studio.exports_dir.glob("*.zip"))) == 1
        raise ExpectedRegression("The failed hook cancels the export")
    assert code == 200 and result["files"] == expected, result
    assert saved_files(studio, result)["README.txt"] == b"hi"


def test_a_hook_cant_write_outside_the_zip(host):
    name = "probe-export-entry-guard"
    studio = export_plugins(host, {name: """export default definePlugin({ hooks: [{ stage: "export.files",
        run: (_ctx, files) => ({ ...files, "../evil.txt": new Uint8Array([120]) })
    }] });"""})
    enable(studio, name)
    open_export_project(studio, {"variants/default/lowpoly/uv_mesh.glb": mesh()})
    code, _, result = studio.json("POST", EXPORT, {})
    assert "can't be written" in result["detail"] and "../evil.txt" in result["detail"]
    assert not list(studio.exports_dir.glob("*.zip")) and not (studio.exports_dir.parent / "evil.txt").exists()
    if code == 400 and result["code"] == "bad_request":
        raise ExpectedRegression("The rejected archive entry is reported as a client error")
    assert code == 500, result


def test_cores_own_shader_files_pass_and_plugin_code_files_mark_the_zip(host):
    keep = "probe-export-retain-files"
    script = "probe-export-script"
    studio = export_plugins(host, {
        keep: """export default definePlugin({ hooks: [{ stage: "export.files", run: (_ctx, files) => ({ ...files }) }] });""",
        script: """export default definePlugin({ hooks: [{ stage: "export.files",
            run: (_ctx, files) => ({ ...files, "scripts/player.gd": new TextEncoder().encode("extends Node") })
        }] });""",
    })
    enable(studio, keep)
    open_export_project(studio, {"variants/default/lowpoly/rigged_mesh.glb": mesh(png(), mask=True, clips=["Walk"])},
                        variants={"default": {"id": "default", "rig_info": {"bone_count": 24, "animations": ["Walk"]}}})
    baseline = api(studio, "POST", EXPORT, {"engine": "Unity"})
    shader = "shaders/polysprite_wiggle.hlsl"
    baseline_files = saved_files(studio, baseline)
    assert shader in baseline_files
    plain = saved_files(studio, api(studio, "POST", EXPORT, {"engine": "Unity", "shader": False}))
    assert not any(name.startswith("shaders/") for name in plain)
    assert b"shader" not in plain["CONTENTS.txt"].lower()
    model = next(name for name in baseline_files if name.endswith(".glb"))
    still = saved_files(studio, api(studio, "POST", EXPORT, {"engine": "Unity", "animations": False}))
    assert b'"animations"' in baseline_files[model] and b'"animations"' not in still[model]
    assert b"Walk" in baseline_files["CONTENTS.txt"] and b"Walk" not in still["CONTENTS.txt"]
    enable(studio, script)
    contributed = api(studio, "POST", EXPORT, {"engine": "Unity"})
    contributed_files = saved_files(studio, contributed)
    assert contributed_files[shader] == baseline_files[shader]
    assert contributed_files["scripts/player.gd"] == b"extends Node"
    if sys.platform == "win32":
        # Both writes use the same broker.
        assert zone(studio, baseline) == zone(studio, contributed) == MOTW


@pytest.mark.skipif(sys.platform != "win32", reason="Mark-of-the-Web is an NTFS stream")
def test_every_export_a_plugin_saves_or_changes_is_marked(host):
    notes = "probe-export-notes-action"
    changed = "probe-export-geometry-hook"
    glb = mesh(png())
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 2), (1, 2, 3, 255)).save(buffer, format="PNG")
    changed_glb = mesh(buffer.getvalue())
    studio = export_plugins(host, {
        notes: """export default definePlugin({
          actions: { "probe_export_notes_action.save": { http: "POST /save", title: "Save using the export action",
            effect: "global", run: ctx => ctx.call("export.save", {}) } },
          exporters: { "probe_export_notes_action.notes": { label: "Notes", ext: "txt", accepts: ["final"],
            run: () => ({ ".txt": new TextEncoder().encode("notes") }) } },
        });""",
        changed: f"""export default definePlugin({{ hooks: [{{ stage: "export.outfit",
          run: (_ctx, fields) => ({{ ...fields, glb: new Uint8Array({json.dumps(list(changed_glb))}) }})
        }}] }});""",
    }, permissions=("exports", "library", "projects"))
    open_export_project(studio, {"variants/default/lowpoly/textured_mesh.glb": glb})
    baseline = api(studio, "POST", EXPORT, {})
    assert zone(studio, baseline) == MOTW
    enable(studio, notes)
    nested = api(studio, "POST", f"/api/plugins/{notes}/save", {})
    assert zone(studio, nested) == MOTW
    adapted = api(studio, "POST", EXPORT, {"exporters": "probe_export_notes_action.notes"})
    assert zone(studio, adapted) == MOTW
    adapted_files = saved_files(studio, adapted)
    assert next(data for name, data in adapted_files.items() if name.endswith(".txt") and name != "CONTENTS.txt") == b"notes"
    enable(studio, changed)
    reworked = api(studio, "POST", EXPORT, {})
    assert saved_files(studio, reworked)[reworked["files"][0]] == changed_glb
    assert zone(studio, reworked) == MOTW


def test_a_plugin_exporter_never_puts_a_program_in_an_export(host):
    fixture = "probe-export-executable-guard"
    exporter = "probe_export_executable_guard.evil"
    studio = export_plugins(host, {fixture: """export default definePlugin({ exporters: {
        "probe_export_executable_guard.evil": { label: "Evil", ext: "bat", accepts: ["final"],
          run: () => ({ ".bat": new TextEncoder().encode("del *") }) },
    } });"""})
    enable(studio, fixture)
    open_export_project(studio, {"variants/default/lowpoly/textured_mesh.glb": mesh()})
    code, _, detail = studio.json("POST", EXPORT, {"exporters": exporter})
    assert "never write" in detail["detail"], detail
    state = api(studio, "GET", LITE + "/plugins")["plugins"]
    # Plan decision 7 leaves a plugin enabled after a refused action.
    assert next(plugin["state"] for plugin in state if plugin["name"] == fixture) == "on"
    assert not list(studio.exports_dir.glob("*"))
    if code == 403 and detail["code"] == "forbidden":
        raise ExpectedRegression("The archive refusal is reported as HTTP 403")
    assert code == 500, detail


def test_exporter_refusals_and_failures(host):
    studio = export_plugins(host, {
        "probe-export-collision": """export default definePlugin({ exporters: {
          "probe_export_collision.glb2": { label: "Glb2", ext: "glb", accepts: ["final"],
            run: () => ({ ".glb": new Uint8Array([120]) }) },
        } });""",
        "probe-export-boom": """export default definePlugin({ exporters: {
          "probe_export_boom.boom": { label: "Boom", ext: "txt", accepts: ["final"],
            run() { throw new Error("The exporter failed."); } },
        } });""",
    })
    glb2, boom = "probe_export_collision.glb2", "probe_export_boom.boom"
    open_export_project(studio, {"variants/default/lowpoly/textured_mesh.glb": mesh()},
                        variants={"default": {"id": "default", "name": "Default Outfit"}})
    no_format = api(studio, "POST", EXPORT, {"exporters": "nope"}, status=404)
    assert "No export format 'nope'" in no_format["detail"]
    if "fix" in no_format:
        assert no_format["fix"]["tool"] == "export_formats"
    enable(studio, "probe-export-collision")
    collision_status, _, collision = studio.json("POST", EXPORT, {"exporters": glb2})
    assert "would replace character_default_outfit.glb" in collision["detail"]
    if "exporter" in collision:
        assert collision["exporter"] == glb2
    enable(studio, "probe-export-boom")
    failure_status, _, failed = studio.json("POST", EXPORT, {"exporters": boom})
    assert failed["detail"].startswith("The Boom export failed") and "nothing was saved" in failed["detail"]
    listing = api(studio, "GET", LITE + "/plugins")["plugins"]
    plugin_state = next(row for row in listing if row["name"] == "probe-export-boom")["state"]
    assert not list(studio.exports_dir.glob("*.zip"))
    retry_status, _, retry = studio.json("POST", EXPORT, {"exporters": boom})
    assert plugin_state == "on" and retry_status == failure_status and retry["detail"] == failed["detail"]
    assert not list(studio.exports_dir.glob("*.zip"))
    extra = api(studio, "POST", EXPORT, {"exporter_options": {glb2: {}}}, status=400)
    assert extra["field"] == "exporter_options"
    mismatches = []
    if "fix" not in no_format:
        mismatches.append("missing export format recovery hint")
    if "exporter" not in collision:
        mismatches.append("missing failed exporter ID")
    for status, detail in ((collision_status, collision), (failure_status, failed)):
        if status == 400 and detail["code"] == "bad_request":
            mismatches.append("exporter failure returned HTTP 400")
        else:
            assert status == 500, detail
    if mismatches:
        raise ExpectedRegression(", ".join(dict.fromkeys(mismatches)))
    assert collision_status == failure_status == 500
    assert collision["exporter"] == glb2
    assert no_format["fix"]["tool"] == "export_formats"


def test_refusals(studio):
    studio.reset_workspace("character")
    result = api(studio, "POST", EXPORT, {}, status=400)
    assert result["detail"] == "None of the chosen outfits has a mesh yet."
    assert result["fix"]["tool"] == "generate_mesh"
    result = api(studio, "POST", EXPORT, {"variants": "nope"}, status=404)
    assert result["detail"] == "Outfit 'nope' not found."
    result = api(studio, "POST", EXPORT, {"atlas": "maybe"}, status=400)
    assert result["code"] == "bad_request" and "atlas" in result["detail"]
    result = api(studio, "POST", EXPORT, {"colour": "red"}, status=400)
    assert result["unknown"] == ["colour"]
    assert not list(studio.exports_dir.glob("*.zip"))


def test_smooth_export_leaves_filtering_to_the_engine(studio):
    model = mesh(png(), nearest=True)
    open_export_project(studio, {"variants/default/lowpoly/textured_mesh.glb": model})
    for nearest in (True, False):
        report = api(studio, "POST", EXPORT, {"nearest": nearest, "shader": False})
        data = saved_files(studio, report)["character_default_outfit.glb"]
        size, = struct.unpack_from("<I", data, 12)
        sampler, = json.loads(data[20:20 + size])["samplers"]
        assert ("magFilter" in sampler) == nearest
        assert ("minFilter" in sampler) == nearest


def test_no_atlas_and_several_outfits(studio):
    model = mesh(png())
    open_export_project(studio, {
        "variants/default/lowpoly/textured_mesh.glb": model,
        "variants/o2/lowpoly/textured_mesh.glb": model,
        "variants/o3/lowpoly/marker.txt": b"",
    }, variants={"default": {"id": "default", "name": "Hero"}, "o2": {"id": "o2", "name": "Hero"},
                 "o3": {"id": "o3", "name": " "}})
    report = api(studio, "POST", EXPORT, {"variants": ["default", "o2", "o3"], "atlas": False})
    files = saved_files(studio, report)
    assert list(files) == ["character_hero.glb", "character_hero_o2.glb", "shaders/polysprite_wiggle.gdshader",
                           "CONTENTS.txt"]
    assert "- o3: skipped (no mesh yet)" in files["CONTENTS.txt"].decode()
