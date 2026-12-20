"""Per-result palette cases through public character HTTP routes."""
import base64
import io
import json

import numpy as np
from PIL import Image

from test_generate_concept import generation
from test_projects_manage import CONCEPT, LITE, SPRITE, api

PICO = "pico-8-1x"
SWEETIE = "sweetie-16-1x"
ANIMA = "/anima/generate"


def palette_ref(name):
    return {"source": "saved", "origin": {"kind": "classic", "id": name}}


def queue_output(worker, copies=1):
    pixels = np.zeros((64, 64, 4), np.uint8)
    pixels[8:56, 8:56] = (180, 70, 50, 255)
    for _ in range(copies):
        worker.queue(ANIMA, image=Image.fromarray(pixels))


def generate_concept(studio, seed, **options):
    return api(studio, "POST", CONCEPT + "/concept/generate", {
        "prompt": "frog wizard", "lora_file": "loras/pixel_art.safetensors", "width": 64, "height": 64,
        "seed": seed, **options,
    })


def test_concept_generate_papify_and_outline_tag(generation):
    studio, worker = generation()
    queue_output(worker)
    ref = palette_ref(SWEETIE)
    sweetie = api(studio, "POST", CONCEPT + "/palette/resolve", ref)
    out = generate_concept(studio, 123, appearance_tags="green frog, purple robe", outline_tag="black outline", palette=ref)
    call, = worker.requests(ANIMA)
    assert call["flow_shift"] == 8
    assert call["papify"]["block_size"] == 4
    assert call["papify"]["project_steps"] == [3, 5, 6] and call["papify"]["use_potts"] is True
    assert len(call["papify"]["palette_rgb"]) == len({color for ramp in sweetie["ramps"] for color in ramp["colors"]})
    assert "black outline" in call["prompt"] and "limited palette" in call["prompt"]
    row, = out["concepts"]
    assert row["palette"]["name"] == sweetie["name"] and len(row["palette"]["colors"]) == len(call["papify"]["palette_rgb"])
    assert row["meta"]["gen_palette"]["fit"] == "bold"
    assert row["meta"]["gen_palette"]["origin"] == ref["origin"] and row["meta"]["outline_tag"] == "black outline"


def test_concept_style_preview_and_apply_palette_swap_is_isolated(generation):
    studio, worker = generation()
    queue_output(worker, copies=4)
    first = generate_concept(studio, 10)["concept_result_id"]
    second = generate_concept(studio, 20, palette=palette_ref(SWEETIE))["concept_result_id"]
    pico = palette_ref(PICO)
    edit = {"result_id": first, "style_x": 0.5, "style_y": -0.5, "palette_swap": pico}
    result = api(studio, "POST", CONCEPT + "/concept/style-preview", edit)
    assert result["preview_b64"]
    calls = worker.requests(ANIMA)
    assert len(calls) == 3 and calls[-1]["fork_steps"] == 1
    assert len(calls[-1]["papify"]["palette_rgb"]) == 16

    result = api(studio, "POST", CONCEPT + "/concept/style-apply", {**edit, "as_copy": False})
    rows = {row["id"]: row for row in result["concepts"]}
    assert "flow_shift" not in calls[-1]
    assert rows[first]["post_cfg"]["palette_swap"]["fit"] == "subtle"
    assert rows[first]["post_cfg"]["palette_swap"]["origin"] == pico["origin"]
    assert rows[first]["palette"]["name"].lower().startswith("pico")
    assert rows[second]["palette"]["name"].lower().startswith("sweetie")
    assert rows[second]["post_cfg"]["palette_swap"] == {"source": "none"}


def test_portraits_and_scenes_have_independent_per_item_palettes(generation):
    studio, worker = generation()
    queue_output(worker, copies=4)
    sweetie, pico = palette_ref(SWEETIE), palette_ref(PICO)
    generate_concept(studio, 7, palette={**sweetie, "fit": "subtle"})
    first = api(studio, "POST", SPRITE + "/generate", {
        "group_id": "portraits", "expressions": ["happy"], "width": 64, "height": 64, "palette": pico,
    })
    calls = worker.requests(ANIMA)
    assert len(calls) == 2 and len(calls[-1]["papify"]["palette_rgb"]) == 16
    assert calls[-1]["flow_shift"] == 8
    assert first["generated"][0]["palette"]["origin"] == pico["origin"]

    second = api(studio, "POST", SPRITE + "/generate", {
        "group_id": "scenes", "prompt": "moonlit swamp", "width": 64, "height": 64,
    })
    calls = worker.requests(ANIMA)
    assert len(calls) == 3 and len(calls[-1]["papify"]["palette_rgb"]) == 16
    assert "flow_shift" not in calls[-1]
    assert second["generated"][0]["made_with"]["palette"]["fit"] == "subtle"
    assert second["generated"][0]["palette"]["origin"] == sweetie["origin"]

    third = api(studio, "POST", SPRITE + "/generate", {
        "group_id": "scenes", "prompt": "sunny meadow", "width": 64, "height": 64, "palette": {"source": "none"},
    })
    calls = worker.requests(ANIMA)
    assert len(calls) == 4 and "papify" not in calls[-1]
    assert third["generated"][-1]["palette"] == {"source": "none"}


def sprite(seed, size=64):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size, 4), np.uint8)
    disc = (yy - 24) ** 2 + (xx - 24) ** 2 < 18 ** 2
    img[disc] = np.stack([
        np.full(disc.sum(), 230 - seed * 40), (xx[disc] * 3) % 256,
        (yy[disc] * 2) % 80, np.full(disc.sum(), 255),
    ], -1)
    block = (yy > 36) & (yy < 60) & (xx > 30) & (xx < 60)
    img[block] = np.stack([
        (xx[block] * 2) % 60, (yy[block] * 3) % 200,
        np.full(block.sum(), 200 - seed * 30), np.full(block.sum(), 255),
    ], -1)
    png = io.BytesIO()
    Image.fromarray(img).save(png, format="PNG")
    return png.getvalue()


def concept(studio, result_id):
    code, _, data = studio.raw("GET", f"{CONCEPT}/concepts/{result_id}/image")
    assert code == 200, data[:200]
    return data


def test_uploaded_concept_palette_swap_remaps_only_that_concept(studio):
    studio.reset_workspace("character")
    ids = []
    for i, name in enumerate(("c1.png", "c2.png")):
        code, _, result = studio.multipart(
            CONCEPT + "/concept/upload", "file", name, sprite(i),
            {"post_cfg": json.dumps({"grid_mode": "div4"})},
        )
        assert code == 200, result
        ids.append(result["concept_result_id"])
    c1, c2 = ids
    before = concept(studio, c2)
    pico = api(studio, "POST", CONCEPT + "/palette/resolve",
               {"source": "saved", "origin": {"kind": "classic", "id": "pico-8-1x"}})
    result = api(studio, "POST", CONCEPT + "/concept/postprocess", {
        "result_id": c1, "post_cfg": {"enabled": True, "grid_mode": "div4", "palette_swap": pico},
    })
    pixels = np.asarray(Image.open(io.BytesIO(concept(studio, c1))).convert("RGBA"))
    used = {"#%02x%02x%02x" % tuple(rgb) for rgb in pixels[pixels[..., 3] > 127][:, :3]}
    assert used <= {color for ramp in pico["ramps"] for color in ramp["colors"]}
    assert concept(studio, c2) == before
    rows = {row["id"]: row for row in result["concepts"]}
    assert rows[c1]["palette"]["name"] == pico["name"]
    assert rows[c2]["palette"]["source"] == "none"


def test_manual_cutout_preserved_across_palette_swap_and_save_as_copy(generation):
    studio, worker = generation()
    # Initial concept: red square on transparent background.
    red = np.zeros((64, 64, 4), np.uint8)
    red[8:56, 8:56] = (200, 40, 40, 255)
    worker.queue(ANIMA, image=Image.fromarray(red))
    first_out = generate_concept(studio, 33, post_cfg={"outline": "none"})
    cid = first_out["concept_result_id"]

    # Manually erase top-left quadrant of the square via cutout.save.
    erased = red.copy()
    erased[8:28, 8:28, 3] = 0
    buf = io.BytesIO()
    Image.fromarray(erased).save(buf, format="PNG")
    cut_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    api(studio, "POST", CONCEPT + "/cutout/save", {"target": "concept", "id": cid, "cutout_b64": cut_b64})

    # Palette swap preview: worker returns a new green RGB image; preview must stay transparent,
    # preserve the erased pixels, and use the new green/remapped colors (not old red RGB).
    green_rgb = np.full((64, 64, 3), (40, 180, 70), np.uint8)
    pico = palette_ref(PICO)
    worker.queue(ANIMA, image=Image.fromarray(green_rgb))
    prev = api(studio, "POST", CONCEPT + "/concept/style-preview", {
        "result_id": cid, "style_x": 0.0, "style_y": 0.0, "palette_swap": pico,
    })
    assert prev["preview_transparent"] is True
    prev_px = np.asarray(Image.open(io.BytesIO(base64.b64decode(prev["preview_b64"]))).convert("RGBA"))
    assert int(prev_px[16, 16, 3]) == 0, "erased pixel must remain transparent in palette swap preview"
    assert int(prev_px[40, 40, 3]) > 200, "unerased foreground pixel must remain opaque"
    assert int(prev_px[40, 40, 1]) > int(prev_px[40, 40, 0]), "preview must use new green RGB, not old red"

    # Palette swap Save as Copy: preserves manual cutout AND keeps original gen_palette (none) + palette_swap (pico).
    green_rgba = np.zeros((64, 64, 4), np.uint8)
    green_rgba[8:56, 8:56] = (40, 180, 70, 255)
    worker.queue(ANIMA, image=Image.fromarray(green_rgba))
    copy_out = api(studio, "POST", CONCEPT + "/concept/style-apply", {
        "result_id": cid, "style_x": 0.0, "style_y": 0.0, "palette_swap": pico, "as_copy": True,
    })
    copy_id = copy_out["concept_result_id"]
    assert copy_id != cid
    copy_row = next(r for r in copy_out["concepts"] if r["id"] == copy_id)
    assert copy_row["meta"]["gen_palette"] == {"source": "none"}
    assert copy_row["post_cfg"]["palette_swap"]["origin"] == pico["origin"]
    copy_px = np.asarray(Image.open(io.BytesIO(concept(studio, copy_id))).convert("RGBA"))
    assert int(copy_px[16, 16, 3]) == 0, "Save as Copy must preserve manual erased cutout"
    assert int(copy_px[40, 40, 3]) > 200
    assert int(copy_px[40, 40, 1]) > int(copy_px[40, 40, 0])

    # Swapping palette AGAIN on the Save-as-Copy must keep the original generation prompt (no limited-palette flip).
    orig_prompt = worker.requests(ANIMA)[0]["prompt"]
    sweetie = palette_ref(SWEETIE)
    worker.queue(ANIMA, image=Image.fromarray(green_rgb))
    api(studio, "POST", CONCEPT + "/concept/style-preview", {
        "result_id": copy_id, "style_x": 0.0, "style_y": 0.0, "palette_swap": sweetie,
    })
    reswap_call = worker.requests(ANIMA)[-1]
    assert reswap_call["prompt"] == orig_prompt
    assert "limited palette" not in reswap_call["prompt"]

    # In-place Apply on original concept also preserves manual cutout with new RGB.
    worker.queue(ANIMA, image=Image.fromarray(green_rgba))
    api(studio, "POST", CONCEPT + "/concept/style-apply", {
        "result_id": cid, "style_x": 0.0, "style_y": 0.0, "palette_swap": sweetie, "as_copy": False,
    })
    applied_px = np.asarray(Image.open(io.BytesIO(concept(studio, cid))).convert("RGBA"))
    assert int(applied_px[16, 16, 3]) == 0, "in-place palette swap apply must preserve manual erased cutout"
    assert int(applied_px[40, 40, 3]) > 200
    assert int(applied_px[40, 40, 1]) > int(applied_px[40, 40, 0])
