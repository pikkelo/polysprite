"""Concept gallery persistence and pixel-preview checks."""
import base64
import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_concept import b64, rgba
from test_generate_concept import decode, generation
from test_projects_manage import CONCEPT, LITE, api

CONCEPTS = CONCEPT + "/concepts"


def generate(studio, worker, color, seed):
    worker.queue("/anima/generate", image=Image.new("RGBA", (32, 32), (*color, 255)))
    return api(studio, "POST", CONCEPT + "/concept/generate", {
        "seed": seed, "lora_file": "", "post_cfg": {"enabled": False, "remove_bg": False},
    })


@pytest.fixture
def gallery(generation):
    return generation()


def state(studio):
    return api(studio, "GET", CONCEPT + "/state")


def edited_blue_cutout():
    edited = np.full((32, 32, 4), (0, 0, 255, 255), np.uint8)
    edited[:, :8, 3] = 0
    stream = io.BytesIO()
    Image.fromarray(edited).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def test_variant_edits_and_reopen_keep_images_and_main(gallery):
    studio, worker = gallery
    first = generate(studio, worker, (255, 0, 0), 1)["concept_result_id"]
    api(studio, "POST", CONCEPTS + "/main", {"result_id": first, "pinned": True})
    second = generate(studio, worker, (0, 0, 255), 2)["concept_result_id"]
    out = api(studio, "POST", CONCEPT + "/concept/postprocess", {"result_id": second, "post_cfg": {"enabled": False}})
    assert out["main_concept_id"] == first
    out = api(studio, "POST", CONCEPT + "/cutout/save", {"target": "concept", "id": second,
                                                          "cutout_b64": edited_blue_cutout()})
    assert out["layer"]["id"] == second and out["main_concept_id"] == first
    api(studio, "POST", CONCEPTS + "/main", {"result_id": second})
    path = api(studio, "GET", LITE + "/state")["project"]["path"]
    studio.reset_workspace("character")
    api(studio, "POST", LITE + "/projects/open", {"path": path})
    out = state(studio)
    assert len(out["concepts"]) == 2 and out["main_concept_id"] == second
    status, _, payload = studio.raw("GET", out["concepts"][0]["url"])
    assert status == 200 and payload[1:4] == b"PNG"
    assert "raw_url" not in out
    main_status, _, main_payload = studio.raw("GET", out["concept_url"])
    assert main_status == 200
    assert tuple(np.array(Image.open(io.BytesIO(main_payload)).convert("RGBA"))[0, 0]) == (0, 0, 255, 0)


def test_apply_results_runs_cutouts_before_pixel_art(gallery):
    studio, worker = gallery
    main = generate(studio, worker, (255, 0, 0), 1)["concept_result_id"]
    api(studio, "POST", CONCEPTS + "/main", {"result_id": main, "pinned": True})
    variant = generate(studio, worker, (0, 0, 255), 2)["concept_result_id"]
    edits = [{"action": "concept.postprocess", "plugin": "concept", "args": {"result_id": variant, "post_cfg": {
        "enabled": True, "remove_bg": True, "grid_mode": "fixed", "target_px": 16,
    }}}, {"action": "cutout.save", "plugin": "concept", "args": {"target": "concept", "id": variant, "cutout_b64": edited_blue_cutout()}}]
    out = api(studio, "POST", LITE + "/edits/apply", {"edits": edits})
    latest = state(studio)
    row = next(row for row in latest["concepts"] if row["id"] == variant)
    assert row["post_cfg"]["target_px"] == 16 and (row["width"], row["height"]) == (16, 16)
    assert latest["main_concept_id"] == main
    code, _, payload = studio.raw("GET", CONCEPTS + f"/{variant}/image?which=image")
    assert code == 200, payload[:300]
    assert np.asarray(Image.open(io.BytesIO(payload)).convert("RGBA"))[8, 0, 3] == 0
    assert not out.get("partial")
    actions = [edit["action"] for edit in out["applied"]]
    if actions == ["concept.postprocess", "cutout.save"]:
        raise ExpectedRegression("Apply processed the pixel-art edit before the cutout")
    assert actions == ["cutout.save", "concept.postprocess"]


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="Gallery Apply rejects mixed batches")
def test_apply_results_refuses_other_edits_and_reports_a_partial_run(gallery):
    studio, worker = gallery
    variant = generate(studio, worker, (0, 0, 255), 2)["concept_result_id"]
    url = LITE + "/edits/apply"
    api(studio, "POST", url, {"edits": [{"action": "mesh.save_edits", "args": {}, "plugin": "lowpoly"}]}, status=400)
    non_result_status, _, non_result = studio.json("POST", url, {"edits": [{
        "action": "cutout.save", "args": {"target": "outfit", "cutout_b64": b64(rgba(2, 2))}, "plugin": "concept",
    }]})
    api(studio, "POST", url, {"edits": [{
        "action": "concept.postprocess", "args": {"result_id": "gone"}, "plugin": "concept",
    }]}, status=404)
    before = state(studio)["concepts"]
    partial_status, _, out = studio.json("POST", url, {"edits": [
        {"action": "concept.postprocess", "args": {"result_id": variant, "post_cfg": {"enabled": False}}, "plugin": "concept"},
        {"action": "concept.postprocess", "args": {"result_id": "gone", "post_cfg": {}}, "plugin": "concept"},
    ]})
    refused_as_missing = non_result_status == 404 and non_result["detail"] == "'Default Outfit' has no T-pose yet."
    if not refused_as_missing:
        assert non_result_status == 400, non_result
    rolled_back = partial_status == 404 and out["code"] == "not_found" and out["state_changed"] is False
    if rolled_back:
        assert state(studio)["concepts"] == before
    else:
        assert partial_status == 200 and out["partial"] is True, out
        assert [edit["action"] for edit in out["applied"]] == ["concept.postprocess"]
        assert out["error"]["code"] == "not_found"
    if refused_as_missing or rolled_back:
        raise ExpectedRegression(f"Gallery Apply refuses the outfit and mixed batch with {non_result_status}, {partial_status}")


def test_apply_results_is_one_undo_step(gallery):
    studio, worker = gallery
    main = generate(studio, worker, (255, 0, 0), 1)["concept_result_id"]
    variant = generate(studio, worker, (0, 0, 255), 2)["concept_result_id"]

    def image(result):
        code, _, payload = studio.raw("GET", CONCEPTS + f"/{result}/image?which=image")
        assert code == 200, payload[:300]
        return payload

    before_variant, before_main = image(variant), image(main)
    out = api(studio, "POST", LITE + "/edits/apply", {"edits": [
        {"action": "concept.postprocess", "plugin": "concept", "args": {"result_id": result, "post_cfg": {
            "enabled": True, "grid_mode": "fixed", "target_px": size,
        }}}
        for result, size in ((variant, 16), (main, 8))
    ]})
    assert len(out["applied"]) == 2
    after_variant = image(variant)
    assert after_variant != before_variant
    assert image(main) != before_main
    third = generate(studio, worker, (0, 255, 0), 3)["concept_result_id"]
    api(studio, "POST", LITE + "/undo", {})
    rows = {row["id"]: row for row in state(studio)["concepts"]}
    assert third not in rows and rows[variant]["post_cfg"]["target_px"] == 16
    assert image(variant) == after_variant
    api(studio, "POST", LITE + "/undo", {})
    assert image(variant) == before_variant and image(main) == before_main
    assert api(studio, "GET", LITE + "/state")["project"]["data"]["post_cfg"].get("target_px") != 8
    api(studio, "POST", LITE + "/redo", {})
    rows = {row["id"]: row for row in state(studio)["concepts"]}
    assert third not in rows and rows[variant]["post_cfg"]["target_px"] == 16
    assert image(variant) == after_variant
    api(studio, "POST", LITE + "/redo", {})
    assert third in {row["id"]: row for row in state(studio)["concepts"]}


def test_pixel_preview_draws_with_a_palette_swap_and_apply_saves_it(gallery):
    studio, worker = gallery
    result = generate(studio, worker, (200, 40, 40), 1)["concept_result_id"]
    greens = {"source": "saved", "origin": {"kind": "mine", "id": "0a1b2c3d"}, "name": "Greens",
              "ramps": [{"name": "Greens", "colors": ["#00ff00"]}]}
    cfg = {"enabled": True, "grid_mode": "fixed", "target_px": 8}
    path = CONCEPTS + f"/{result}/pixel-preview"

    def preview(body):
        code, _, payload = studio.raw("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return code, payload

    code, png = preview({"post_cfg": cfg, "palette": greens})
    assert code == 200, png[:300]
    pixels = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    assert {tuple(color) for color in pixels.reshape(-1, 4)[:, :3]} == {(0, 255, 0)}
    assert preview({"palette": {"source": "lospec"}})[0] == 400
    invalid_fields = (preview({"palette_ramps": []})[0], preview({"post_cfg": {"palette_mode": "auto"}})[0])
    api(studio, "GET", CONCEPT + "/concept/palette-choices", status=404)
    out = api(studio, "POST", LITE + "/edits/apply", {"edits": [{
        "action": "concept.postprocess", "plugin": "concept", "args": {"result_id": result, "post_cfg": {**cfg, "palette_swap": greens}},
    }]})
    assert [edit["action"] for edit in out["applied"]] == ["concept.postprocess"]
    row = next(row for row in state(studio)["concepts"] if row["id"] == result)
    assert row["post_cfg"]["palette_swap"]["name"] == "Greens"
    refusal = api(studio, "POST", LITE + "/edits/apply", {"edits": [{
        "action": "palettes.mine.save", "plugin": "palette", "args": {"name": "mine", "ramps": []},
    }]}, status=400)
    assert "can't be an edit" in refusal["detail"]
    if invalid_fields == (200, 400):
        raise ExpectedRegression(f"Palette preview accepted reserved fields: {invalid_fields}")
    assert invalid_fields == (400, 400)


def test_export_zip(gallery):
    studio, worker = gallery
    api(studio, "GET", CONCEPTS + "/export-zip", status=404)
    generate(studio, worker, (255, 0, 0), 1)
    generate(studio, worker, (0, 0, 255), 2)
    status, headers, payload = studio.raw("GET", CONCEPTS + "/export-zip")
    assert status == 200 and "_concepts.zip" in headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert [name.split("_concept_")[1] for name in archive.namelist()] == ["1.png", "2.png"]
