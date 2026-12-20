"""Curated mesh detail regions with the pinned caped character fixture."""

import json

from PIL import Image
import pytest

from detail_regions_fixture import _build_caped_character_glb, _eval_texel_face_weights_py, front_face_uv_area, texture_bake
from regressions import ExpectedRegression
from test_agent_curated import _run_tool
from test_plugin_ctx_gpu import request
from test_plugin_kernels import binary, kernel_probe, png, run, unpack
from test_projects_manage import LOWPOLY, open_path

ROUTE = LOWPOLY + "/mesh/detail-regions"


def stage(studio):
    studio.reset_workspace("character")
    odir = open_path(studio) / "variants/default/lowpoly"
    odir.mkdir(parents=True, exist_ok=True)
    return odir


def test_set_detail_regions_named_cape_skew_and_falloff_coverage(studio):
    odir = stage(studio)
    pos, faces, tags = _build_caped_character_glb(odir / "uv_mesh.glb")
    fc = pos[faces].mean(axis=1)
    front_face = (tags == "head") & (fc[:, 2] > 0.14) & (fc[:, 1] < 1.72)
    back_helmet = (tags == "head") & (fc[:, 2] < -0.10)
    # 1. Named `head`: 100% of front face + >=85% of full head exceed SPLIT_LOG2 (w > 1.414), 0 cape spill
    s, job = _run_tool(studio, "set_detail_regions", {"target": "texture", "named": {"head": 1.0}})
    assert s == 200 and job["status"] == "succeeded", job
    det = job["result"]["detail"]
    assert (det["target"], det["stamps"], det["strokes"], det["more"], det["less"]) == ("texture", 2, 1, 2, 0)
    stamps = json.loads((odir / "texel_stamps.json").read_text(encoding="utf-8"))["stamps"]
    fw_head = _eval_texel_face_weights_py(pos, faces, stamps)
    assert (fw_head[front_face] > 1.414).mean() == 1.0
    assert fw_head[front_face].mean() >= 1.65
    assert (fw_head[tags == "head"] > 1.414).mean() >= 0.85
    assert fw_head.max() <= 2.0001  # single stroke: max-combined, never double-counted to 4x
    assert (fw_head[tags == "cape"] > 1.414).sum() == 0
    chest_and_below = (tags == "torso") & (fc[:, 1] < 1.38)
    assert (fw_head[chest_and_below] > 1.414).sum() == 0
    # 2. Named `face`: targets front face tightly while leaving back of helmet lower
    s_f, j_f = _run_tool(studio, "set_detail_regions", {"target": "texture", "named": {"face": 1.0}})
    assert s_f == 200 and j_f["status"] == "succeeded", j_f
    assert j_f["result"]["detail"]["strokes"] == 1 and j_f["result"]["detail"]["stamps"] == 1
    st_face = json.loads((odir / "texel_stamps.json").read_text(encoding="utf-8"))["stamps"]
    fw_face = _eval_texel_face_weights_py(pos, faces, st_face)
    assert (fw_face[front_face] > 1.414).mean() >= 0.95
    assert fw_face[front_face].mean() > fw_face[back_helmet].mean() + 0.35
    # 3. Named `hands`: hits both A-pose hands cleanly despite wide rear cape at waist/chest
    s_h, j_h = _run_tool(studio, "set_detail_regions", {"target": "mesh", "named": {"hands": 1.0}})
    assert s_h == 200 and j_h["status"] == "succeeded", j_h
    assert (j_h["result"]["detail"]["target"], j_h["result"]["detail"]["strokes"], j_h["result"]["detail"]["stamps"]) == ("mesh", 1, 2)
    st_hands = json.loads((odir / "detail_stamps.json").read_text(encoding="utf-8"))["stamps"]
    fw_hands = _eval_texel_face_weights_py(pos, faces, st_hands)
    for htag in ("hand_l", "hand_r"):
        assert (fw_hands[tags == htag] > 1.414).mean() >= 0.70, htag
        assert fw_hands[tags == htag].mean() >= 1.50, htag
    assert (fw_hands[tags == "cape"] > 1.414).sum() == 0
    assert (fw_hands[tags == "torso"] > 1.414).sum() == 0
    # 4. Named `feet`: hits both wide-stance boots (heel to toe) while ignoring rear cape hem
    s_ft, j_ft = _run_tool(studio, "set_detail_regions", {"target": "texture", "named": {"feet": 1.0}})
    assert s_ft == 200 and j_ft["status"] == "succeeded", j_ft
    assert j_ft["result"]["detail"]["strokes"] == 1 and j_ft["result"]["detail"]["stamps"] == 4
    st_feet = json.loads((odir / "texel_stamps.json").read_text(encoding="utf-8"))["stamps"]
    fw_feet = _eval_texel_face_weights_py(pos, faces, st_feet)
    for ftag in ("foot_l", "foot_r"):
        assert (fw_feet[tags == ftag] > 1.414).mean() >= 0.85, ftag
        assert fw_feet[tags == ftag].mean() >= 1.55, ftag
    rear_cape_hem = (tags == "cape") & (fc[:, 2] < -0.25)
    assert (fw_feet[rear_cape_hem] > 1.414).sum() == 0
    # 5. Negative strength reduces density cleanly without double-counting below 0.5x
    s_neg, j_neg = _run_tool(studio, "set_detail_regions", {"target": "texture", "named": {"head": -1.0}})
    assert s_neg == 200 and j_neg["status"] == "succeeded", j_neg
    assert j_neg["result"]["detail"]["less"] == 2 and j_neg["result"]["detail"]["more"] == 0
    st_neg = json.loads((odir / "texel_stamps.json").read_text(encoding="utf-8"))["stamps"]
    fw_neg = _eval_texel_face_weights_py(pos, faces, st_neg)
    assert (fw_neg[front_face] < 0.707).mean() == 1.0
    assert fw_neg.min() >= 0.4999
    # 6. view_3d(focus="head") frames the head rather than zooming out to full cape/arm wingspan
    sv_all, jv_all = _run_tool(studio, "view_3d", {"size": 128, "shading": "clay"})
    sv_hd, jv_hd = _run_tool(studio, "view_3d", {"focus": "head", "size": 128, "shading": "clay"})
    assert sv_all == 200 and sv_hd == 200
    cam_hd = jv_hd["result"]["camera"]
    assert cam_hd["ortho_scale"] < 0.65 * jv_all["result"]["camera"]["ortho_scale"]
    assert cam_hd["center"][2] > -0.05  # not dragged backward by the cape


def test_set_detail_regions_modes_append_clear_and_validation(studio):
    odir = stage(studio)
    # Missing mesh -> 400
    no_mesh = request(studio, "POST", ROUTE, {"named": {"head": 1.0}}, status=400)
    assert no_mesh["code"] == "bad_request" and "need a mesh" in no_mesh["detail"]
    _build_caped_character_glb(odir / "uv_mesh.glb")
    # Replace with head + hands -> 2 strokes (stroke 0 and stroke 1)
    s1, j1 = _run_tool(studio, "set_detail_regions", {"named": {"head": 0.9, "hands": 0.7}})
    assert s1 == 200 and j1["status"] == "succeeded", j1
    assert (j1["result"]["detail"]["strokes"], j1["result"]["detail"]["stamps"]) == (2, 4)
    # Append feet + an explicit custom region -> strokes increment to 4 without colliding
    s2, j2 = _run_tool(
        studio,
        "set_detail_regions",
        {
            "mode": "append",
            "named": {"feet": 0.8},
            "regions": [{"pos": [0.0, 1.1, 0.1], "radius": 0.15, "strength": -0.5}],
        },
    )
    assert s2 == 200 and j2["status"] == "succeeded", j2
    det2 = j2["result"]["detail"]
    assert (det2["strokes"], det2["stamps"], det2["more"], det2["less"]) == (4, 9, 8, 1)
    # Clear wipes all stamps
    s3, j3 = _run_tool(studio, "set_detail_regions", {"mode": "clear"})
    assert s3 == 200 and j3["status"] == "succeeded", j3
    assert j3["result"]["detail"]["stamps"] == 0 and not (odir / "detail_stamps.json").exists()
    # Validation failures
    for bad in (
        {"mode": "merge", "named": {"head": 1.0}},
        {"target": "rig", "named": {"head": 1.0}},
        {},
        {"named": {"wings": 1.0}},
        {"named": {"head": 0.0}},
        {"named": {"head": True}},
        {"regions": [{"pos": [0.0, 1.0], "radius": 0.1, "strength": 1.0}]},
        {"regions": [{"pos": [0.0, 1.0, 0.0], "radius": 0.0, "strength": 1.0}]},
        {"regions": [{"pos": [0.0, 1.0, 0.0], "radius": 0.1, "strength": 0.0}]},
        {"regions": [{"pos": [True, 1.0, 0.0], "radius": 0.1, "strength": 1.0}]},
    ):
        failure = request(studio, "POST", ROUTE, bad, status=400)
        assert failure["code"] == "bad_request", (bad, failure)
        assert not (odir / "detail_stamps.json").exists()


def test_set_detail_regions_texel_density_apply_boosts_face_texels(kernel_probe):
    studio = kernel_probe
    odir = stage(studio)
    raw = odir / "raw_in.glb"
    _build_caped_character_glb(raw)
    layout = run(studio, "mesh_relayout_uv", {"mesh": binary(raw.read_bytes()), "uv_layout": "axis", "atlas_px": 128})
    low = unpack(layout["body"])
    model = odir / "uv_mesh.glb"
    model.write_bytes(low)
    atlas = png(Image.new("RGB", (128, 128), (150, 130, 110)))
    baked = texture_bake(low, atlas)
    (odir / "baked_raw.glb").write_bytes(baked)
    (odir / "textured_mesh.glb").write_bytes(baked)
    before = front_face_uv_area(low)
    status, job = _run_tool(studio, "set_detail_regions", {"target": "texture", "named": {"head": 1.0}, "apply": True})
    assert status == 200 and job["status"] == "succeeded", job
    result = job["result"]
    assert result["detail"]["applied"] is True
    density = result["density"]
    stats = density.get("texels", density)
    assert stats["more_after"] > 1.35 * stats["more_before"], stats
    after = front_face_uv_area(model.read_bytes())
    assert after > before * 1.40, (before, after)
    if "texels" not in density:
        raise ExpectedRegression("Native density results report before and after counts at the top level of density.")
