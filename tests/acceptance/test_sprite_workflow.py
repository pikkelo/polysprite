"""Acceptance coverage for the modular `plugins/sprite` 2D studio workflow."""
import base64
import io
import zipfile

import numpy as np
from PIL import Image
import pytest

from test_concept_generate import DiagnosticWorker, MODELS, _place_models
from test_projects_manage import CONCEPT, LITE, SPRITE, api, open_path, stage_project


def rgba_b64(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def solid_rgba(size, color):
    arr = np.zeros((size, size, 4), np.uint8)
    arr[:, :] = color
    return arr


def decode_rgba(raw_bytes):
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return np.asarray(img.convert("RGBA"))


@pytest.fixture
def sprite_studio(_server_registry):
    def start(kind="character", *, title="Sprite Hero", files=None):
        studio, worker = _server_registry.acquire(
            "sprite-workflow",
            kind=None,
            worker_factory=DiagnosticWorker,
        )
        _place_models(studio)
        for rel in MODELS:
            model = studio.models_dir / rel
            if not model.exists():
                model.parent.mkdir(parents=True, exist_ok=True)
                model.write_bytes(b"stand-in")
        stage_project(studio.projects_dir, title, kind, files or {})
        studio.open_project(title)
        return studio, worker

    return start


def test_sprite_groups_across_all_modes_and_source_concept_id(sprite_studio):
    concept_px = np.zeros((16, 16, 4), np.uint8)
    concept_px[2:14, 2:14] = (200, 40, 40, 255)
    buf = io.BytesIO()
    Image.fromarray(concept_px, mode="RGBA").save(buf, format="PNG")
    concept_bytes = buf.getvalue()

    studio, worker = sprite_studio("character", title="Sprite All Modes", files={"data/concept/concept.png": concept_bytes})
    state = api(studio, "GET", SPRITE + "/state")
    assert state["kind"] == "character"
    default_modes = [g["mode"] for g in state["groups"]]
    assert default_modes == ["sprites", "portraits", "layers", "scenes"]

    # Create groups for all four modes, including custom sprite & scene groups.
    sprites_grp = api(studio, "POST", SPRITE + "/groups", {
        "name": "Combat Sprites",
        "mode": "sprites",
        "source_concept_id": "main",
    })["group"]
    portraits_grp = next(g for g in state["groups"] if g["mode"] == "portraits")
    layers_grp = next(g for g in state["groups"] if g["mode"] == "layers")
    scenes_grp = api(studio, "POST", SPRITE + "/groups", {"name": "Town Scenes", "mode": "scenes"})["group"]
    assert {sprites_grp["mode"], portraits_grp["mode"], layers_grp["mode"], scenes_grp["mode"]} == {
        "sprites", "portraits", "layers", "scenes",
    }

    # Upload an independent PNG source and verify source image route + group update.
    upload_px = solid_rgba(16, (30, 120, 220, 255))
    up = api(studio, "POST", SPRITE + "/sources/upload", {
        "image_b64": rgba_b64(upload_px),
        "label": "Blue Base",
        "group_id": layers_grp["id"],
    })
    source_id = up["source"]["id"]
    status, _, src_png = studio.raw("GET", f"{SPRITE}/source/{source_id}/image")
    assert status == 200 and decode_rgba(src_png).shape == (16, 16, 4)

    updated = api(studio, "POST", f"{SPRITE}/groups/{layers_grp['id']}", {
        "name": "Armor Layers",
        "source_concept_id": f"upload:{source_id}",
    })["group"]
    assert updated["name"] == "Armor Layers" and updated["source_concept_id"] == f"upload:{source_id}"
    status, _, base_png = studio.raw("GET", f"{SPRITE}/group/{layers_grp['id']}/base")
    assert status == 200 and tuple(decode_rgba(base_png)[8, 8]) == (30, 120, 220, 255)

    # Generate sprites, portraits (batch expressions), and scenes with source_concept_id tracking.
    spr_out = api(studio, "POST", SPRITE + "/generate", {
        "group_id": sprites_grp["id"],
        "prompt": "idle sword stance",
        "source_concept_id": "main",
        "width": 64,
        "height": 64,
        "steps": 4,
        "seed": 11,
    })
    spr_item = spr_out["generated"][0]
    assert spr_item["source_concept_id"] == "main"
    assert (open_path(studio) / "data/sprite" / spr_item["path"]).is_file()

    # Subsequent generation can target a generated sprite via "sprite:<id>".
    prt_out = api(studio, "POST", SPRITE + "/generate", {
        "group_id": portraits_grp["id"],
        "expressions": ["neutral", "happy"],
        "source_concept_id": f"sprite:{spr_item['id']}",
        "width": 64,
        "height": 64,
        "steps": 4,
        "seed": 22,
    })
    assert [it["expr"] for it in prt_out["generated"]] == ["neutral", "happy"]
    assert all(it["source_concept_id"] == f"sprite:{spr_item['id']}" for it in prt_out["generated"])

    # Crown second portrait try, then generate a scene and verify ZIP export.
    second_prt = prt_out["generated"][1]
    crowned = api(studio, "POST", f"{SPRITE}/items/{second_prt['id']}", {"crown": True, "label": "Happy Portrait"})
    assert crowned["item"]["crowned"] is True and crowned["item"]["label"] == "Happy Portrait"

    scn_out = api(studio, "POST", SPRITE + "/generate", {
        "group_id": scenes_grp["id"],
        "prompt": "cobblestone town square",
        "source_concept_id": f"upload:{source_id}",
        "width": 64,
        "height": 64,
        "steps": 4,
        "seed": 33,
    })
    assert scn_out["generated"][0]["source_concept_id"] == f"upload:{source_id}"

    # Export ZIP succeeds and group delete removes unused extra groups cleanly.
    exp = api(studio, "POST", SPRITE + "/export", {})
    assert exp["ok"] and len(exp["files"]) >= 3 and (studio.exports_dir / exp["file"]).is_file()
    status, _, zbytes = studio.raw("GET", f"{SPRITE}/export-zip")
    assert status == 200
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        assert len(zf.namelist()) >= 3

    temp_grp = api(studio, "POST", SPRITE + "/groups", {"name": "Temp", "mode": "sprites"})["group"]
    after_del = api(studio, "DELETE", f"{SPRITE}/groups/{temp_grp['id']}")
    assert all(g["id"] != temp_grp["id"] for g in after_del["groups"])

    # Concept state still responds cleanly alongside sprite generation.
    concept_state = api(studio, "GET", CONCEPT + "/state")
    assert "character" in concept_state and len(worker.requests("/anima/generate")) >= 4


def test_layers_1x_diff_generation_masked_inpaint_and_cutout(sprite_studio):
    studio, worker = sprite_studio("character", title="Sprite Layers")

    # 16x16 pixel-art base with opaque red center and transparent border.
    base_px = np.zeros((16, 16, 4), np.uint8)
    base_px[2:14, 2:14] = (200, 40, 40, 255)
    up = api(studio, "POST", SPRITE + "/sources/upload", {"image_b64": rgba_b64(base_px), "label": "Red 16x16"})
    src_id = f"upload:{up['source']['id']}"

    layer_grp = api(studio, "POST", SPRITE + "/groups", {
        "name": "Paper Doll",
        "mode": "layers",
        "source_concept_id": src_id,
    })["group"]

    # Queue a 64x64 (4x of 16x16) worker output identical to base except a bright green 4x4 patch at [2:6, 2:6] 1x.
    gen_rgba = np.repeat(np.repeat(base_px, 4, axis=0), 4, axis=1)
    gen_rgba[8:24, 8:24] = (30, 210, 50, 255)
    worker.queue("/anima/generate", image=Image.fromarray(gen_rgba, mode="RGBA"))

    # Mask covering top-left [1:7, 1:7] in 16x16 grid space.
    mask_px = np.zeros((16, 16, 4), np.uint8)
    mask_px[1:7, 1:7] = (255, 255, 255, 255)

    out = api(studio, "POST", SPRITE + "/generate", {
        "group_id": layer_grp["id"],
        "prompt": "green shoulder pauldron",
        "mask_b64": rgba_b64(mask_px),
        "steps": 4,
        "seed": 7,
    })
    layer = out["generated"][0]
    assert (layer["width"], layer["height"]) == (16, 16)
    assert layer["raw_is_1x"] is True
    assert layer["changed_pixels"] > 0
    assert layer["source_concept_id"] == src_id

    _, _, layer_png = studio.raw("GET", f"{SPRITE}/item/{layer['id']}/image")
    layer_arr = decode_rgba(layer_png)
    assert layer_arr.shape == (16, 16, 4)
    # Changed 1x region is opaque; untouched base region [8:14, 8:14] stays transparent (alpha == 0).
    assert np.all(layer_arr[2:6, 2:6, 3] == 255)
    assert np.all(layer_arr[8:14, 8:14, 3] == 0)

    # Masked inpaint on existing layer replaces only masked pixels while keeping unmasked layer pixels.
    inpaint_mask = np.zeros((16, 16, 4), np.uint8)
    inpaint_mask[8:12, 8:12] = (255, 255, 255, 255)
    inpaint_rgba = gen_rgba.copy()
    inpaint_rgba[32:48, 32:48] = (40, 90, 230, 255)
    worker.queue("/anima/generate", image=Image.fromarray(inpaint_rgba, mode="RGBA"))

    inp = api(studio, "POST", SPRITE + "/inpaint", {
        "group_id": layer_grp["id"],
        "item_id": layer["id"],
        "mask_b64": rgba_b64(inpaint_mask),
        "prompt": "blue belt buckle",
        "steps": 4,
        "seed": 8,
    })
    assert inp["item"]["id"] == layer["id"]
    _, _, after_inpaint_png = studio.raw("GET", f"{SPRITE}/item/{layer['id']}/image")
    after_inpaint = decode_rgba(after_inpaint_png)
    assert np.all(after_inpaint[2:6, 2:6, 3] == 255)
    assert np.all(after_inpaint[8:12, 8:12, 3] == 255)

    # Apply cutout edit strictly onto the active layer without modifying the underlying base image.
    cutout_arr = after_inpaint.copy()
    cutout_arr[8:12, 8:12] = (0, 0, 0, 0)
    edited = api(studio, "POST", SPRITE + "/apply-edits", {
        "item_id": layer["id"],
        "cutout_b64": rgba_b64(cutout_arr),
    })
    assert edited["item"]["cutout_manual"] is True
    _, _, edited_png = studio.raw("GET", f"{SPRITE}/item/{layer['id']}/image")
    assert np.all(decode_rgba(edited_png)[8:12, 8:12, 3] == 0)
    _, _, base_after = studio.raw("GET", f"{SPRITE}/group/{layer_grp['id']}/base")
    np.testing.assert_array_equal(decode_rgba(base_after), base_px)


def test_non_layer_inpaint_apply_edits_and_add_handoff(sprite_studio):
    studio, worker = sprite_studio("prop", title="Sprite NonLayer")
    state = api(studio, "GET", SPRITE + "/state")
    assert [g["mode"] for g in state["groups"]] == ["sprites", "layers", "scenes"]

    sprites_grp = api(studio, "POST", SPRITE + "/groups", {"name": "Icons", "mode": "sprites"})["group"]
    worker.queue("/anima/generate", image=Image.fromarray(solid_rgba(64, (180, 140, 40, 255)), mode="RGBA"))
    gen = api(studio, "POST", SPRITE + "/generate", {
        "group_id": sprites_grp["id"],
        "prompt": "brass lantern",
        "width": 64,
        "height": 64,
        "steps": 4,
        "seed": 17,
    })
    item_id = gen["generated"][0]["id"]

    # Non-layer masked inpaint updates item image, and apply-edits cutout persists + deletes cleanly.
    mask_px = np.zeros((16, 16, 4), np.uint8)
    mask_px[4:12, 4:12] = (255, 255, 255, 255)
    worker.queue("/anima/generate", image=Image.fromarray(solid_rgba(64, (20, 220, 180, 255)), mode="RGBA"))
    inpainted = api(studio, "POST", SPRITE + "/inpaint", {
        "group_id": sprites_grp["id"],
        "item_id": item_id,
        "mask_b64": rgba_b64(mask_px),
        "prompt": "glowing cyan core",
        "steps": 4,
        "seed": 19,
    })
    assert inpainted["item"]["id"] == item_id

    cutout_px = solid_rgba(64, (255, 255, 255, 255))
    cutout_px[:32, :] = (0, 0, 0, 0)
    manual = api(studio, "POST", SPRITE + "/apply-edits", {
        "item_id": item_id,
        "cutout_b64": rgba_b64(cutout_px),
    })
    assert manual["item"]["cutout_manual"] is True

    # External handoff via `sprite.add` writes a sprite item and links `source_concept_id`.
    base_px = solid_rgba(512, (180, 140, 40, 255))
    base_px[..., 0] = np.arange(512 * 512).reshape(512, 512) % 251
    added = api(studio, "POST", SPRITE + "/add", {
        "mode": "sprites",
        "group_id": sprites_grp["id"],
        "image_b64": rgba_b64(base_px),
        "label": "Lantern Base",
        "source_concept_id": f"sprite:{item_id}",
    })
    added_id = added["id"]
    assert added["group_id"] == sprites_grp["id"]
    status, _, added_png = studio.raw("GET", f"{SPRITE}/item/{added_id}/image")
    assert status == 200 and decode_rgba(added_png).shape == (512, 512, 4)

    # Inpaint changes only the painted area, on a picture that isn't pixel art too.
    worker.queue("/anima/generate", image=Image.fromarray(solid_rgba(1024, (20, 220, 180, 255)), mode="RGBA"))
    api(studio, "POST", SPRITE + "/inpaint", {
        "group_id": sprites_grp["id"], "item_id": added_id, "mask_b64": rgba_b64(mask_px), "prompt": "cyan core", "seed": 19,
    })
    redrawn = decode_rgba(studio.raw("GET", f"{SPRITE}/item/{added_id}/image")[2])
    painted = np.kron(mask_px[..., 3], np.ones((32, 32))) > 0
    assert (redrawn[~painted] == base_px[~painted]).all() and (redrawn[painted] != base_px[painted]).any()

    # Delete test items and confirm removal.
    deleted = api(studio, "DELETE", f"{SPRITE}/items/{added_id}")
    assert deleted["ok"] and all(it["id"] != added_id for it in deleted["group"]["items"])
