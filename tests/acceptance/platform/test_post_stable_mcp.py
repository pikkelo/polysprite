"""Native discovery and shared generation settings from the pinned MCP suite."""

import base64
import io
import json
from pathlib import Path
import subprocess
from threading import Event
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

from aiming_fixture import FACE_COLORS, _build_two_part_skinned_glb, _write_parts_doc
from regressions import ExpectedRegression
from stand_in_worker import StandInWorker
from test_agent_jobs import submit, wait
from test_export import open_export_project
from test_generate_tpose import tpose_factory
from test_plugin_authoring import Client
from test_plugin_ctx_gpu import request
from test_projects_manage import CONCEPT, LITE, SPRITE, api, open_path
from test_setup_platform import touch
from test_tpose_generate import MODELS


def test_post_cfg_deduplication_consistency():
    root = Path(__file__).resolve().parents[3]
    lib = root / "plugins/concept/lib"
    source = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const base = pathToFileURL(process.argv[1] + '/');
const {itemCfg} = await import(new URL('item_cfg.js', base));
const {defaultPortraitPostCfg, defaultScenePostCfg} = await import(new URL('../../shared-2d/presets.js', base));
const portrait = {...defaultPortraitPostCfg(), target_px: 128};
const scene = defaultScenePostCfg();
const override = {extra_colors: 8, outline: 'inner', remove_bg: true, dither: 'bayer-2'};
assert.deepEqual(itemCfg('portrait', portrait, null), portrait);
assert.deepEqual(itemCfg('scene', scene, override), {...scene, extra_colors: 8, dither: 'bayer-2'});
assert.deepEqual(itemCfg('portrait', portrait, override), {...portrait, outline: 'inner', dither: 'bayer-2'});
"""
    run = subprocess.run(
        ["node", "--import", "./tests/plugins/library_paths.mjs", "--input-type=module", "-e", source, str(lib)],
        encoding="utf-8", capture_output=True, cwd=root,
    )
    assert run.returncode == 0, run.stderr


def _run_tool(a, tool: str, args: dict | None = None):
    s, job, _ = a.post(f"/api/lite/tools/{tool}", args or {}, query="wait=15")
    return s, job


def project_mesh(studio, *, with_skin):
    title = "Aiming fixture"
    request(studio, "POST", "/api/lite/projects/create", {"kind": "character", "title": title})
    root = studio.projects_dir / title / "variants/default/lowpoly"
    name = "rigged_mesh.glb" if with_skin else "textured_mesh.glb"
    _build_two_part_skinned_glb(root / name, with_skin=with_skin)
    if with_skin:
        _write_parts_doc(root)
    request(studio, "POST", "/api/lite/projects/open", {"path": title})
    return root


def png_bytes(pixels):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return out.getvalue()


def test_scenes_generate_portrait_reference_and_fallback(host):
    worker = StandInWorker()
    studio = host(worker=worker)
    for rel in MODELS:
        touch(studio, rel)
    studio.reset_workspace("character")
    concept = np.zeros((64, 64, 4), dtype=np.uint8)
    concept[8:56, 8:56] = (220, 20, 20, 255)
    status, _, imported = studio.multipart(CONCEPT + "/concept/upload", "file", "concept.png", png_bytes(concept))
    assert status == 200, imported
    portrait = np.zeros((64, 64, 4), dtype=np.uint8)
    portrait[8:56, 8:56] = (20, 210, 40, 255)
    encoded = base64.b64encode(png_bytes(portrait)).decode("ascii")
    added = request(studio, "POST", SPRITE + "/add", {
        "mode": "portraits", "image_b64": encoded, "expr_id": "happy", "label": "Happy",
    })
    portrait_id = added["id"]
    picture = Image.new("RGB", (160, 96), (50, 80, 140))
    for seed, source_id in ((12, f"sprite:{portrait_id}"), (13, "sprite:missing_expr")):
        worker.queue("/anima/generate", image=picture)
        result = request(studio, "POST", SPRITE + "/generate", {
            "group_id": "scenes", "prompt": "campfire", "source_concept_id": source_id, "seed": seed,
        })
        assert result["interrupted"] is False
    inputs = worker.inputs("/anima/generate")
    assert len(inputs) == 2
    for field, expected in ((inputs[0], "green"), (inputs[1], "red")):
        with Image.open(io.BytesIO(field["ref_slots.0.image_path"])) as ref:
            red, green, _ = ref.convert("RGB").getpixel((ref.width // 2, ref.height // 2))
        if expected == "green":
            assert green > 150 and red < 80, (red, green)
        else:
            assert red > 180 and green < 60, (red, green)
    scenes_group = next(g for g in request(studio, "GET", SPRITE + "/state")["groups"] if g["mode"] == "scenes")
    assert [row["source_concept_id"] for row in scenes_group["items"]] == [
        f"sprite:{portrait_id}", imported["concept_result_id"],
    ]


def test_portraits_batch_holds_single_gpu_turn_against_another_call(tpose_factory):
    studio, worker = tpose_factory()
    app = Client(studio)
    picture = np.full((128, 128, 3), 240, dtype=np.uint8)
    picture[32:96, 32:96] = (90, 120, 200)
    for _ in range(4):
        worker.queue("/anima/generate", image=Image.fromarray(picture))
    first_call = Event()
    release = Event()
    original = worker._post

    def gate(path, raw):
        if path == "/anima/generate" and not first_call.is_set():
            first_call.set()
            assert release.wait(8)
        return original(path, raw)

    worker._post = gate
    initial = {
        "group_id": "portraits",
        "expressions": ["neutral", "happy", "sad"],
        "transparent_mode": "solid_white",
        "seed": 20,
    }
    status, batch, _ = submit(app, "sprite_generate", initial, query="wait=0")
    assert status == 200, batch
    try:
        assert first_call.wait(4)
        competing = {"name": "generate_2d", "args": {"prompt": "wooden chest", "seed": 21}}
        status, opponent, _ = submit(app, "call_action", competing, query="wait=0")
        assert status == 200, opponent
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            jobs = request(studio, "GET", "/api/lite/jobs")["jobs"]
            child = next((row for row in jobs if row["action"] == "generate.2d"), None)
            if child and child["progress"]["stage"] == "generate_anima":
                break
            time.sleep(0.01)
        else:
            pytest.fail(f"The competing generation did not reach its worker stage: {jobs}")
        assert worker.requests("/anima/generate") == []
    finally:
        release.set()
    done = wait(app, batch["job_id"])
    assert done["status"] == "succeeded" and not done["result"]["interrupted"], done
    assert [row["expr"] for row in done["result"]["generated"]] == ["neutral", "happy", "sad"]
    assert wait(app, opponent["job_id"])["status"] == "succeeded"
    order = [body["seed"] for body in worker.requests("/anima/generate")]
    if order == [20, 21, 20, 20]:
        raise ExpectedRegression("The competing generation acquired the GPU between the first and second portraits.")
    assert order == [20, 20, 20, 21]


def test_aiming_and_preview(studio):
    a = Client(studio)
    project_mesh(studio, with_skin=True)
    # Whole-model bbox center is [0.0, 0.75, 0.0], hitting Part 0 ([-0.5..0.5, 0..1, -0.5..0.5]) at y=0.75
    cases = [
        (0.0, 0.0, "front", [0.0, 0.0, 1.0], (2, 0.5), False),
        (90.0, 0.0, "left", [1.0, 0.0, 0.0], (0, 0.5), False),
        (-90.0, 0.0, "right", [-1.0, 0.0, 0.0], (0, -0.5), False),
        (180.0, 0.0, "back", [0.0, 0.0, -1.0], (2, -0.5), False),
        (0.0, 90.0, "cap", [0.0, 1.0, 0.0], (1, 1.5), True),     # top looks down onto cap p1 at y=1.5!
        (0.0, -90.0, "under", [0.0, -1.0, 0.0], (1, 0.0), True),  # under looks up onto base p0 at y=0.0!
    ]
    for yaw, pitch, face_key, exp_nrm, (axis_i, axis_val), exp_unseen in cases:
        s, job = _run_tool(a, "pick_3d", {"yaw": yaw, "pitch": pitch, "x": 0.5, "y": 0.5})
        assert s == 200 and job["status"] == "succeeded", (yaw, pitch, job)
        r = job["result"]
        assert r["hit"] is True, (yaw, pitch, r)
        assert r["normal"] == exp_nrm, (yaw, pitch, r)
        assert abs(r["point"][axis_i] - axis_val) < 1e-3, (yaw, pitch, r)
        rgb = FACE_COLORS[face_key]
        assert r["color_hex"] == f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}", (yaw, pitch, r)
        assert r["uv"] is not None and r["texel"] is not None
        assert r["unseen"] is exp_unseen, (yaw, pitch, r)

    # Part & joint lookup + focus="p1" vs focus="feet"
    s_cap, j_cap = _run_tool(a, "pick_3d", {"yaw": 0.0, "pitch": 0.0, "focus": "p1", "x": 0.5, "y": 0.5})
    assert s_cap == 200 and j_cap["status"] == "succeeded"
    rcap = j_cap["result"]
    assert rcap["hit"] is True and rcap["part_id"] == "p1"
    assert rcap["nearest_joint"] == "Head"
    assert 1.2 <= rcap["point"][1] <= 1.5 and abs(rcap["point"][2] - 0.2) < 1e-3

    s_base, j_base = _run_tool(
        a, "pick_3d", {"yaw": 0.0, "pitch": 0.0, "focus": [0.0, 0.15, 0.0, 0.25], "x": 0.5, "y": 0.5}
    )
    assert s_base == 200 and j_base["status"] == "succeeded"
    rbase = j_base["result"]
    assert rbase["hit"] is True and rbase["part_id"] == "p0"
    assert rbase["nearest_joint"] == "Hips"
    assert abs(rbase["point"][1] - 0.15) < 1e-2

    # Pixel coordinates mode + background miss
    s_px, j_px = _run_tool(a, "pick_3d", {"yaw": 0.0, "pitch": 0.0, "coords": "px", "size": 256, "x": 128, "y": 128})
    assert s_px == 200 and j_px["result"]["hit"] is True and j_px["result"]["part_id"] == "p0"

    s_miss, j_miss = _run_tool(a, "pick_3d", {"yaw": 0.0, "pitch": 0.0, "x": 0.01, "y": 0.01})
    assert s_miss == 200 and j_miss["result"]["hit"] is False and j_miss["result"]["point"] is None

    # view_3d metadata, focus framing, and all 6 diagnostic overlays
    rendered_arrays: dict[str, np.ndarray] = {}
    for ov in ("none", "wireframe", "hidden", "parts", "joints", "uv_grid"):
        sv, jv = _run_tool(a, "view_3d", {"yaw": 30.0, "pitch": 20.0, "size": 192, "overlay": ov})
        assert sv == 200 and jv["status"] == "succeeded", (ov, jv)
        res = jv["result"]
        assert res["variant"] == "default" and res["mesh_kind"] == "rigged"
        assert res["faces"] == 24 and res["textured"] is True
        assert res["parts_in_view"] == ["p0", "p1"]
        assert set(res["joints_in_view"]) == {"Hips", "Spine", "Head"}
        assert res["camera"]["size"] == 192
        assert res["bbox"]["min"] == [-0.5, 0.0, -0.5] and res["bbox"]["max"] == [0.5, 1.5, 0.5]
        assert len(res["images"]) == 1
        st_dl, _, png_raw = studio.raw("GET", res["images"][0]["url"])
        assert st_dl == 200 and png_raw[:8] == b"\x89PNG\r\n\x1a\n"
        rendered_arrays[ov] = np.asarray(Image.open(io.BytesIO(png_raw)).convert("RGB"))
        assert rendered_arrays[ov].shape == (192, 192, 3)

    for ov in ("wireframe", "hidden", "parts", "joints", "uv_grid"):
        assert not np.array_equal(rendered_arrays["none"], rendered_arrays[ov]), ov

    # Focus modes narrow ortho_scale compared to whole-model view
    full_scale = _run_tool(a, "view_3d", {"size": 128})[1]["result"]["camera"]["ortho_scale"]
    for foc in ("head", "torso", "hands", "feet", "p1", [0.0, 0.5, 0.0, 0.25]):
        sf, jf = _run_tool(a, "view_3d", {"focus": foc, "size": 128})
        assert sf == 200 and jf["status"] == "succeeded", (foc, jf)
        assert jf["result"]["camera"]["ortho_scale"] < full_scale, foc

    # Validation errors
    for bad_args in (
        {"pitch": 95.0},
        {"yaw": 200.0},
        {"size": 32},
        {"focus": "no_such_part"},
    ):
        _, jb = _run_tool(a, "view_3d", bad_args)
        assert jb["status"] == "failed" and jb["error"]["code"] == "bad_request", (bad_args, jb)
    s_bad, bad = _run_tool(a, "view_3d", {"overlay": "xray"})  # not one of the schema's values
    assert s_bad == 400 and bad["code"] == "bad_request" and "overlay" in bad["detail"], bad

    # render_preview "top" and "under" views (while default views stays 4 horizontal views)
    sp_def, jp_def = _run_tool(a, "render_preview", {"show": ["model"], "separate": True, "size": 128})
    assert sp_def == 200 and jp_def["status"] == "succeeded"
    assert len(jp_def["result"]["images"]) == 4

    sp_vert, jp_vert = _run_tool(
        a, "render_preview", {"show": ["model"], "views": ["front", "top", "under"], "separate": True, "size": 128}
    )
    assert sp_vert == 200 and jp_vert["status"] == "succeeded", jp_vert
    vimgs = jp_vert["result"]["images"]
    assert [im["label"] for im in vimgs] == ["rigged: front", "rigged: top", "rigged: under"]
    top_png = studio.raw("GET", vimgs[1]["url"])[2]
    under_png = studio.raw("GET", vimgs[2]["url"])[2]
    assert top_png[:8] == b"\x89PNG\r\n\x1a\n" and under_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert top_png != under_png


def test_bake_seen_sidecar_and_vertical_only_preview(studio):
    a = Client(studio)
    odir = project_mesh(studio, with_skin=False)
    # Write a bake_seen.png sidecar marking front tile (x=0..16, y=0..32) UNSEEN=128 and rest SEEN=255
    enc = np.full((64, 64), 255, dtype=np.uint8)
    enc[0:32, 0:16] = 128
    info = PngImagePlugin.PngInfo()
    info.add_text("polysprite_bake_seen", "bake")
    buf = io.BytesIO()
    Image.fromarray(enc, "L").save(buf, format="PNG", pnginfo=info)
    (odir / "bake_seen.png").write_bytes(buf.getvalue())

    # Front +Z is now marked unseen=True by bake_seen.png, while Back -Z is seen (unseen=False)!
    _, j_front = _run_tool(a, "pick_3d", {"yaw": 0.0, "pitch": 0.0, "x": 0.5, "y": 0.5})
    assert j_front["result"]["hit"] is True and j_front["result"]["unseen"] is True

    _, j_back = _run_tool(a, "pick_3d", {"yaw": 180.0, "pitch": 0.0, "x": 0.5, "y": 0.5})
    assert j_back["result"]["hit"] is True and j_back["result"]["unseen"] is False

    # render_preview with ONLY vertical views ["top", "under"] in contact-sheet mode
    sp, jp = _run_tool(a, "render_preview", {"show": ["model"], "views": ["top", "under"], "size": 128})
    assert sp == 200 and jp["status"] == "succeeded", jp
    assert len(jp["result"]["images"]) == 1
    assert "top" in jp["result"]["images"][0]["label"] and "under" in jp["result"]["images"][0]["label"]
