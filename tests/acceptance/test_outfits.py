"""Outfit variant, identity and reference image checks."""
import base64
import io
import json

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_projects_manage import CONCEPT, LOWPOLY, LITE, api, open_path, project, stage_project


def state(studio):
    return api(studio, "GET", CONCEPT + "/state")


def variant(studio, name):
    return next(item for item in state(studio)["variants"] if item["id"] == name)


def create(studio, body):
    return api(studio, "POST", LOWPOLY + "/variants/create", body)


def test_character_meta_sets_the_identity(studio):
    project(studio)
    result = api(studio, "POST", CONCEPT + "/character/meta", {
        "character_name": " Kat ", "gender_tag": " ", "appearance_tags": " cat ears ", "notes": " keep me ",
    })
    for character in (result["character"], state(studio)["character"]):
        assert (character["character_name"], character["gender_tag"], character["appearance_tags"], character["notes"]) == (
            "Kat", "1other", "cat ears", " keep me ",
        )
    api(studio, "POST", CONCEPT + "/character/meta", {"gender_tag": "1girl"})
    character = state(studio)["character"]
    assert (character["character_name"], character["gender_tag"]) == ("Kat", "1girl")


def test_a_props_category_change_resets_its_size(studio):
    stage_project(studio.projects_dir, "Prop", "prop", {"variants/default/lowpoly/marker.txt": b""})
    envelope = studio.projects_dir / "Prop/project.json"

    def seed_size(size_dim, size_m):
        saved = json.loads(envelope.read_text(encoding="utf-8"))
        saved["data"]["prop"] = {"size_dim": size_dim, "size_m": size_m}
        envelope.write_text(json.dumps(saved), encoding="utf-8")
        api(studio, "POST", LITE + "/projects/open", {"path": "Prop"})

    seed_size("height", 2.5)
    path = CONCEPT + "/character/meta"
    api(studio, "POST", path, {"gender_tag": "1girl", "category": " Vehicle ", "view": "SIDE"})
    prop = api(studio, "GET", LITE + "/state")["project"]["data"]
    assert prop["character"]["gender_tag"] == "none"
    assert (prop["character"]["category"], prop["character"]["view"]) == ("vehicle", "side")
    assert prop["prop"] == {"size_dim": "length", "size_m": 4.2}
    project(studio, "Other")
    seed_size("length", 9.0)
    api(studio, "POST", path, {"category": "vehicle"})
    assert state(studio)["prop"]["size_m"] == 9.0


@pytest.mark.parametrize("req, field, expected", [
    ({"category": "boat"}, "category", "vehicle"),
    ({"category": ""}, "category", "weapon"),
    ({"view": "behind"}, "view", "three_quarter"),
])
def test_character_meta_refuses_unknown_categories_and_views(studio, req, field, expected):
    project(studio)
    before = state(studio)["character"]
    result = api(studio, "POST", CONCEPT + "/character/meta", {"character_name": "X", **req}, status=400)
    assert result["field"] == field and "Unknown prop" in result["detail"]
    assert expected in result["detail"]
    assert state(studio)["character"] == before


def png(image):
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    return stream.getvalue()


def upload_reference(studio, fields, content_type=None):
    boundary = "XyZbound"
    parts = []
    for name, (filename, data) in fields.items():
        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                      'Content-Type: application/octet-stream\r\n\r\n').encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    status, _, data = studio.raw("POST", LOWPOLY + "/tpose/upload-ref", b"".join(parts),
                                 {"Content-Type": content_type or f"multipart/form-data; boundary={boundary}"})
    return status, json.loads(data)
