"""Concept action scheduling and pixel-storage acceptance on a CPU worker stand-in."""
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
from threading import Event

import numpy as np
from PIL import Image
import pytest

from bundled_plugins import png_bytes
from regressions import ExpectedRegression
from test_concept_generate import DiagnosticWorker, _place_models
from test_generate_concept import GENERATE, figure_rgba, generation
from test_projects_manage import CONCEPT, LITE, SPRITE, api, open_path
from test_plugin_authoring import Client
from test_agent_jobs import wait

POSTPROCESS = CONCEPT + "/concept/postprocess"
ANIMA = "/anima/generate"


class HeldConceptWorker(DiagnosticWorker):
    def __init__(self):
        self.entered = Event()
        self.release = Event()
        self.seeds = []
        super().__init__()

    def _answer_inner(self, endpoint, body):
        if endpoint == ANIMA:
            self.seeds.append(body["seed"])
            if body["seed"] == 21:
                self.entered.set()
                if not self.release.wait(10):
                    return 500, {"error": "The test did not release the held worker"}
                if "out_path" not in body:
                    return 200, {"ok": True}
        return super()._answer_inner(endpoint, body)


@pytest.mark.parametrize("headers", [{}, {"x-polysprite-internal-job": "1"}])
def test_generate_waits_for_a_running_job(host, headers):
    worker = HeldConceptWorker()
    studio = host(prepare=_place_models, worker=worker)
    studio.reset_workspace("character")
    app = Client(studio)
    for _ in range(2):
        worker.queue(ANIMA, image=figure_rgba())
    first, _, env = studio.json("POST", LITE + "/jobs?wait=0", {"action": "concept.generate", "args": {"seed": 21}})
    assert first == 200, env
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert worker.entered.wait(4)
            second = pool.submit(studio.json, "POST", GENERATE, {"seed": 5}, headers=headers)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.2)
            assert worker.seeds == [21]
        finally:
            worker.release.set()
        status, _, result = second.result(timeout=15)
    assert status == 200 and result["interrupted"] is False, result
    assert wait(app, env["job_id"])["status"] == "succeeded"
    assert [body["seed"] for body in worker.requests(ANIMA)] == [21, 5]


def test_automatic_tags_changed_by_hand_stay_with_their_concept(generation):
    studio, worker = generation()
    first = api(studio, "POST", GENERATE, {"seed": 1, "negative": "hat", "auto_tags": "ink", "auto_negative": "gradient"})
    body = worker.requests(ANIMA)[-1]
    assert body["negative"] == "hat, gradient" and body["prompt"].startswith("ink, ")
    second = api(studio, "POST", GENERATE, {"seed": 2, "negative": "hat"})
    assert worker.requests(ANIMA)[-1]["negative"] == "hat, drop shadow, cast shadow, sticker border, white outline"
    opaque = api(studio, "POST", GENERATE, {"seed": 3, "negative": "hat", "post_cfg": {"remove_bg": False}})
    assert worker.requests(ANIMA)[-1]["negative"] == "hat", "a picture that keeps its background has no cutout to protect"
    saved = {row["id"]: row["meta"] for row in opaque["concepts"]}
    assert saved[first["concept_result_id"]]["auto_negative"] == "gradient"
    assert not {"auto_tags", "auto_negative"} & saved[second["concept_result_id"]].keys()


def test_concept_style_preview_apply_copy_and_one_file_storage(generation):
    studio, worker = generation()
    sprite = np.zeros((64, 64, 4), np.uint8)
    sprite[16:48, 16:48] = [200, 30, 30, 255]
    worker.queue(ANIMA, image=Image.fromarray(sprite))
    first = api(studio, "POST", GENERATE, {"seed": 42, "style_x": 0.0, "style_y": 0.0,
        "gender_tag": "1girl", "appearance_tags": "fox ears, blue robe",
        "post_cfg": {"outline": "none", "palette_mode": "none"}})
    cid = first["concept_result_id"]
    cdir = open_path(studio) / "data/concept/concepts" / cid
    layouts = [sorted(path.name for path in cdir.iterdir())]
    api(studio, "POST", POSTPROCESS, {"result_id": cid, "post_cfg": {"outline": "outer"}})
    layouts.append(sorted(path.name for path in cdir.iterdir()))
    api(studio, "POST", POSTPROCESS, {"result_id": cid, "post_cfg": {"outline": "none"}})
    layouts.append(sorted(path.name for path in cdir.iterdir()))
    img_before_copy = (cdir / "image.png").read_bytes()

    settings = {"result_id": cid, "style_x": -2.0, "style_y": -1.5}
    worker.queue(ANIMA, image=figure_rgba().convert("RGB"))
    preview = api(studio, "POST", CONCEPT + "/concept/style-preview", settings)
    assert preview["interrupted"] is False and preview["preview_b64"]
    body = worker.requests(ANIMA)[-1]
    assert body["fork_steps"] == 1 and body["alpha_adapter_path"] is not None and body["pixel_tae_path"] is not None
    assert "(game asset look:2.00)" in body["prompt"] and "(simplified rendering:1.50)" in body["prompt"]
    assert "game asset look" not in body["base_prompt"]
    assert all("grey background, simple background, flat background, no shadow" in body[key] for key in ("base_prompt", "prompt"))

    worker.queue(ANIMA, image=figure_rgba())
    copy = api(studio, "POST", CONCEPT + "/concept/style-apply", {**settings, "as_copy": True})
    duplicate = copy["concept_result_id"]
    assert len(copy["concepts"]) == 2 and duplicate != cid and (cdir / "image.png").read_bytes() == img_before_copy
    body = worker.requests(ANIMA)[-1]
    assert body["fork_steps"] == 1 and body["alpha_adapter_path"] is not None
    assert copy["main_concept_id"] == duplicate and copy["main_concept_pinned"] is False
    assert copy["concepts"][-1]["meta"]["gen_style_x"] == pytest.approx(0.0)
    assert copy["concepts"][-1]["meta"]["style_x"] == pytest.approx(-2.0)

    endpoint = CONCEPT + "/concepts/main"
    pin = api(studio, "POST", endpoint, {"result_id": cid, "pinned": True})
    assert pin["main_concept_id"] == cid and pin["main_concept_pinned"] is True
    worker.queue(ANIMA, image=figure_rgba())
    third = api(studio, "POST", GENERATE, {"seed": 99, "appearance_tags": "stone golem"})
    assert third["main_concept_id"] == cid and third["main_concept_pinned"] is True
    assert third["character"]["appearance_tags"] == "fox ears, blue robe"
    unpin = api(studio, "POST", endpoint, {"pinned": False})
    assert unpin["main_concept_pinned"] is False and unpin["main_concept_id"] == third["concept_result_id"]
    unpinned = api(studio, "GET", CONCEPT + "/state")
    assert unpinned["character"]["appearance_tags"] == "stone golem"
    assert layouts == [["image.png"], ["image.png"], ["image.png"]]


def test_postprocess_merges_the_settings_then_renders(generation):
    studio, worker = generation()
    response = api(studio, "POST", POSTPROCESS, {"post_cfg": {"grid_mode": "div4"}}, status=400)
    assert "concept" in response["detail"].lower() and worker.requests(ANIMA) == []
    png = Image.new("RGBA", (8, 8), (200, 30, 30, 255))
    status, _, uploaded = studio.multipart(CONCEPT + "/concept/upload", "file", "concept.png", png_bytes(png),
                                          {"post_cfg": json.dumps({"grid_mode": "none", "dither_band": 2})})
    assert status == 200, uploaded
    result_id = uploaded["concept_result_id"]
    reply = api(studio, "POST", POSTPROCESS, {"result_id": result_id,
        "post_cfg": {"grid_mode": "div4", "target_px": 9999, "outline_hex": "AABBCC"}})
    assert reply["size"] == [2, 2]
    data = api(studio, "GET", LITE + "/state")["project"]["data"]
    row = next(item for item in data["concepts"] if item["id"] == result_id)
    assert row["post_cfg"]["grid_mode"] == "div4" and row["post_cfg"]["dither_band"] == 2
    assert row["post_cfg"]["target_px"] == 512 and row["post_cfg"]["outline_hex"] == "#aabbcc"
    assert row["raw_is_1x"] is True, "a rendered picture is final"
    worker.queue(ANIMA, image=png)
    output = api(studio, "POST", GENERATE, {"seed": 7})
    generated_id = output["concept_result_id"]
    api(studio, "POST", POSTPROCESS, {"result_id": generated_id, "post_cfg": {"grid_mode": "div4"}})
    data = api(studio, "GET", LITE + "/state")["project"]["data"]
    row = next(item for item in data["concepts"] if item["id"] == generated_id)
    assert row["raw_is_1x"] is True



def test_an_upload_keeps_its_size(generation):
    studio, _ = generation()
    png = Image.new("RGBA", (400, 300), (200, 30, 30, 255))
    status, _, uploaded = studio.multipart(CONCEPT + "/concept/upload", "file", "concept.png", png_bytes(png))
    assert status == 200, uploaded
    data = api(studio, "GET", LITE + "/state")["project"]["data"]
    row = next(item for item in data["concepts"] if item["id"] == uploaded["concept_result_id"])
    assert [row["width"], row["height"]] == [400, 300]

WRITER = """
definePlugin({actions: {"race_writer.update": {
  title: "Hold the project before updating the render settings", effect: "project", undo: "snapshot", gpu: true,
  async run(ctx, {kind}) {
    await ctx.gpu.call("/anima/generate", {seed:21});
    const data = ctx.project.data();
    const changed = row => ({...row, post_cfg: {...row.post_cfg, dither_band: 9}});
    if (kind === "concept") {
      ctx.project.setData({concepts: data.concepts.map(changed)});
    } else {
      ctx.project.setExt({moved: true});
    }
    return {ok:true};
  },
}}});
"""


def race_postprocess(plugin_host, kind):
    worker = HeldConceptWorker()
    studio = plugin_host(("race-writer", WRITER, {"permissions":["gpu","projects"]}), worker=worker)
    app = Client(studio)
    png = Image.new("RGBA", (8,8), (200,30,30,255))
    if kind == "concept":
        status, _, uploaded = studio.multipart(CONCEPT + "/concept/upload", "file", "concept.png", png_bytes(png),
                                              {"post_cfg": json.dumps({"grid_mode":"none"})})
        assert status == 200, uploaded
        cid = uploaded["concept_result_id"]
        endpoint, request = POSTPROCESS, {"result_id":cid, "post_cfg":{"outline":"none"}}
    else:
        added = api(studio, "POST", SPRITE + "/add", {
            "mode": "sprites", "image_b64": base64.b64encode(png_bytes(png)).decode("ascii"), "label": "Race",
        })
        endpoint = SPRITE + "/apply-edits"
        request = {"item_id": added["id"], "post_cfg": {"grid_mode": "fixed", "target_px": 4}}
    accepted = api(studio, "POST", LITE + "/jobs?wait=0", {"action":"race_writer.update", "args":{"kind":kind}})
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert worker.entered.wait(4)
            render = pool.submit(studio.json, "POST", endpoint, request)
            with pytest.raises(TimeoutError):
                render.result(timeout=0.2)
        finally:
            worker.release.set()
        status, _, result = render.result(timeout=15)
    assert status == 200 and wait(app, accepted["job_id"])["status"] == "succeeded", result
    data = api(studio, "GET", LITE + "/state")["project"]["data"]
    return data, result


def test_postprocess_write_and_pass_act_as_one(plugin_host):
    data, result = race_postprocess(plugin_host, "concept")
    assert result["size"] == [8,8]
    row, = data["concepts"]
    assert row["post_cfg"]["dither_band"] == 9 and row["post_cfg"]["outline"] == "none"


def test_postprocess_retries_when_the_project_moved(plugin_host):
    _, result = race_postprocess(plugin_host, "sprite")
    assert result["item"]["post_cfg"]["target_px"] == 4
