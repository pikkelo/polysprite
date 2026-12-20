"""LoRA discovery and calibration cases through native model and generation actions."""
import json
from pathlib import Path
import struct
from urllib.parse import urlencode

import numpy as np
from PIL import Image
import pytest

from test_generate_concept import model_relative_path
from test_generate_tpose import PIXEL_ALPHA_TAE, PIXEL_TAE, tpose_factory
from test_projects_manage import CONCEPT, LOWPOLY, api

PIXEL_ART = "loras/pixel_art.safetensors"
GAMECG = "loras/gamecg.safetensors"
USER_LORA = "loras/soft_anime_3d_Anima_V1.safetensors"
TRIGGERS = "/api/plugins/anima/settings/lora-triggers"


def write_safetensors(path, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}
    if metadata is not None:
        header["__metadata__"] = metadata
    data = json.dumps(header, ensure_ascii=False).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"\x00" * 16)


def figure():
    size = 256
    image = np.zeros((size, size, 4), np.uint8)
    image[size // 6:size - size // 8, size // 2 - size // 10:size // 2 + size // 10] = (190, 50, 50, 255)
    return Image.fromarray(image)


def test_list_resolves_builtin_sidecars_explicit_headers_and_ignores_tag_frequency(studio):
    loras = studio.models_dir / "anima/loras"
    write_safetensors(loras / "pixel_art.safetensors", {"trigger_words": "pixel art"})
    write_safetensors(loras / "gamecg.safetensors", {"format": "polysprite_anima_style_gamecg"})
    write_safetensors(loras / "alpha_txt.safetensors")
    (loras / "alpha_txt.txt").write_text("alpha_tag, painted_style\n", encoding="utf-8")
    write_safetensors(loras / "beta_json.safetensors")
    (loras / "beta_json.json").write_text(json.dumps({"trainedWords": ["beta_style", "ink lines"]}), encoding="utf-8")
    write_safetensors(loras / "gamma_meta.safetensors", {"ss_trigger_words": "gamma_tag, soft light"})
    write_safetensors(loras / "noisy_only.safetensors", {
        "ss_tag_frequency": json.dumps({"ds": {"1girl": 500, "solo": 450, "blue_eyes": 300}}),
    })
    out = api(studio, "GET", TRIGGERS)
    assert out["folder"] == "models/anima/loras/"
    by_file = {item["file"]: item for item in out["loras"]}
    assert next(iter(by_file)) == GAMECG and PIXEL_ART not in by_file
    game = by_file[GAMECG]
    assert (game["name"], game["triggers"], game["strength"], game["source"], game["customized"]) == (
        "Game CG", "gamecg_style, game cg", 1.0, "builtin", False,
    )
    for name, tags, source in (("alpha_txt", "alpha_tag, painted_style", "sidecar"),
                               ("beta_json", "beta_style, ink lines", "sidecar"),
                               ("gamma_meta", "gamma_tag, soft light", "metadata"), ("noisy_only", "", "none")):
        item = by_file[f"loras/{name}.safetensors"]
        assert (item["triggers"], item["source"]) == (tags, source)


def test_set_override_empty_suppress_reset_and_validation(studio):
    loras = studio.models_dir / "anima/loras"
    sidecar = "loras/sidecar.safetensors"
    for filename in (GAMECG, USER_LORA, sidecar):
        write_safetensors(loras / Path(filename).name)
    (loras / "sidecar.txt").write_text("sidecar_tag", encoding="utf-8")
    settings = studio.data_dir / "plugin-data/anima/lora_triggers.json"

    out = api(studio, "POST", TRIGGERS, {"file": GAMECG, "triggers": "gamecg_style, visual novel", "strength": 0.85})
    assert out["ok"] is True
    item = out["item"]
    assert item["triggers"] == "gamecg_style, visual novel" and item["strength"] == pytest.approx(0.85)
    assert (item["source"], item["customized"]) == ("custom", True)
    assert json.loads(settings.read_text(encoding="utf-8"))[GAMECG] == {
        "triggers": "gamecg_style, visual novel", "strength": 0.85,
    }

    out = api(studio, "POST", TRIGGERS, {"file": sidecar, "triggers": ""})
    assert out["item"]["triggers"] == "" and out["item"]["customized"] is True
    item = api(studio, "POST", TRIGGERS, {"file": GAMECG, "reset": True})["item"]
    assert (item["triggers"], item["strength"], item["source"], item["customized"]) == (
        "gamecg_style, game cg", 1.0, "builtin", False,
    )
    assert GAMECG not in json.loads(settings.read_text(encoding="utf-8"))

    api(studio, "POST", TRIGGERS, {"file": USER_LORA, "triggers": "soft_anime", "strength": 0.7})
    assert USER_LORA in json.loads(settings.read_text(encoding="utf-8"))
    api(studio, "POST", TRIGGERS, {"file": USER_LORA, "triggers": "", "strength": 1.0})
    assert USER_LORA not in json.loads(settings.read_text(encoding="utf-8"))

    for bad in ({"file": "../evil.safetensors", "triggers": "x"},
                {"file": "loras/../evil.safetensors", "triggers": "x"},
                {"file": "adapters/front_tpose.safetensors", "triggers": "x"},
                {"file": "loras/foo.gguf", "triggers": "x"}, {"file": PIXEL_ART, "triggers": "x"},
                {"file": GAMECG, "strength": -0.1}, {"file": GAMECG, "strength": 2.5}):
        status, _, err = studio.json("POST", TRIGGERS, bad)
        assert status in (400, 422), (bad, status, err)


def test_prompt_dedup_swap_tail_zero_strength_and_preview(studio):
    studio.reset_workspace("character")
    write_safetensors(studio.models_dir / "anima" / GAMECG)
    write_safetensors(studio.models_dir / "anima" / PIXEL_ART)
    query = urlencode({"use_identity": "false", "remove_bg": "false", "lora_file": "",
                       "extra_lora_file": GAMECG, "prompt": "1girl, mage"})
    preview = CONCEPT + "/prompt/preview?" + query
    assert api(studio, "GET", preview)["prompt"] == "1girl, mage, gamecg_style, game cg"
    api(studio, "POST", TRIGGERS, {"file": GAMECG, "triggers": ""})
    assert api(studio, "GET", preview)["prompt"] == "1girl, mage"
    api(studio, "POST", TRIGGERS, {"file": GAMECG, "reset": True})
    api(studio, "POST", TRIGGERS, {"file": GAMECG, "strength": 0.0})
    assert api(studio, "GET", preview)["prompt"] == "1girl, mage"


def test_multiplicative_strength_scaling_across_generators(tpose_factory):
    studio, worker = tpose_factory(extra=[PIXEL_TAE, PIXEL_ALPHA_TAE])
    for model in (GAMECG, USER_LORA):
        write_safetensors(studio.models_dir / "anima" / model)
    (studio.models_dir / "anima" / USER_LORA).with_suffix(".txt").write_text("soft_anime", encoding="utf-8")
    api(studio, "POST", TRIGGERS, {"file": GAMECG, "strength": 0.6})
    api(studio, "POST", TRIGGERS, {"file": USER_LORA, "strength": 1.4})

    worker.queue("/anima/generate", image=figure())
    api(studio, "POST", CONCEPT + "/concept/generate", {
        "prompt": "1girl, knight", "seed": 4, "extra_lora_file": GAMECG, "extra_lora_strength": 0.5,
    })
    first = worker.requests("/anima/generate")[-1]
    assert "gamecg_style, game cg" in first["prompt"]
    by_path = {model_relative_path(studio, item["path"]): item["strength"] for item in first["loras"]}
    assert by_path[f"anima/{PIXEL_ART}"] == pytest.approx(1.0)
    assert by_path[f"anima/{GAMECG}"] == pytest.approx(0.3, abs=1e-5)

    api(studio, "POST", TRIGGERS, {"file": USER_LORA, "strength": 0.0})
    worker.queue("/anima/generate", image=figure())
    api(studio, "POST", CONCEPT + "/concept/generate", {
        "prompt": "1girl, rogue", "seed": 5, "lora_file": USER_LORA, "lora_strength": 0.8,
    })
    second = worker.requests("/anima/generate")[-1]
    assert second["loras"] == [] and "soft_anime" not in second["prompt"]

    api(studio, "POST", TRIGGERS, {"file": USER_LORA, "strength": 1.4})
    worker.queue("/anima/generate", image=figure())
    api(studio, "POST", LOWPOLY + "/tpose/generate", {
        "seed": 6, "use_tpose_lora": True, "lora_strength": 0.9, "extra_lora_file": USER_LORA, "use_pixel_lora": False,
    })
    tpose = worker.requests("/anima/generate")[-1]
    assert "soft_anime" in tpose["prompt"]
    by_path = {model_relative_path(studio, item["path"]): item["strength"] for item in tpose["loras"]}
    assert by_path["anima/adapters/front_tpose.safetensors"] == pytest.approx(0.9, abs=1e-5)
    assert by_path[f"anima/{USER_LORA}"] == pytest.approx(1.4, abs=1e-5)


def test_open_folder_loras_creates_and_opens_directory(host):
    studio = host(extra_env={"POLYSPRITE_NO_OPEN": "1"})
    target = studio.models_dir / "anima/loras"
    assert not target.exists()
    out = api(studio, "POST", "/api/open-folder", {"which": "loras"})
    assert out["ok"] is True
    assert Path(out["folder"]) == target and target.is_dir()
