"""Concept trash, restore and file safety contracts on the native actions."""
import io
import json

from PIL import Image
import pytest

from test_projects_manage import CONCEPT, LITE, api, open_path, stage_project

CONCEPTS = CONCEPT + "/concepts"


def png(color=(200, 30, 30, 255), size=(8, 8)):
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def saved(studio):
    return api(studio, "GET", LITE + "/state")["project"]["data"]


def staged_concepts(studio, rows, *, write_image=True):
    files = {"variants/default/lowpoly/marker.txt": b""}
    for row in rows:
        if write_image:
            files[f"data/concept/concepts/{row['id']}/image.png"] = png()
    stage_project(studio.projects_dir, "Gallery safety", files=files,
                  data={"concepts": rows, "main_concept_id": rows[0]["id"] if rows else None})
    studio.open_project("Gallery safety")
    return open_path(studio) / "data/concept"


def concept_row(cid):
    return {"id": cid, "seed": 1, "width": 8, "height": 8, "raw_is_1x": False, "cutout_manual": False,
            "meta": {}, "post_cfg": {"enabled": True, "grid_mode": "div4", "target_px": 256}}


def stored_file(folder, name, contents):
    target = folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)
    return target


@pytest.mark.parametrize("token", ["../x", "", "portraits-1-2", "concepts-nope"])
def test_undo_refuses_bad_or_foreign_tokens(studio, token):
    row = concept_row("c_001")
    folder = staged_concepts(studio, [row])
    api(studio, "DELETE", CONCEPTS + "/c_001")
    stored_file(folder, "trash/portraits-1-2/entry.json", b'{"kind":"portraits","entry":{"id":"x"}}')
    status, _, _ = studio.json("POST", CONCEPTS + "/restore", {"token": token})
    assert status in (400, 404) and saved(studio)["concepts"] == []


def test_the_trash_keeps_the_newest_deletes(studio):
    rows = [concept_row(f"c_{i:03d}") for i in range(1, 33)]
    folder = staged_concepts(studio, rows)
    tokens = [api(studio, "DELETE", CONCEPTS + "/" + row["id"])["undo"] for row in rows]
    kept = {path.parent.name for path in (folder / "trash").glob("*/entry.json")}
    assert kept == set(tokens[-30:])
    api(studio, "POST", CONCEPTS + "/restore", {"token": tokens[0]}, status=404)
    assert api(studio, "POST", CONCEPTS + "/restore", {"token": tokens[-1]})["restored_concept_id"] == rows[-1]["id"]


def test_postprocess_refuses_what_rust_would_skip(studio):
    row = concept_row("c_001")
    folder = staged_concepts(studio, [row], write_image=False)
    endpoint = CONCEPT + "/concept/postprocess"
    assert api(studio, "POST", endpoint, {"result_id": "c_009"}, status=404)["code"] == "not_found"
    assert "missing" in api(studio, "POST", endpoint, {"result_id": "c_001"}, status=404)["detail"].lower()
    stored_file(folder, "concepts/c_001/image.png", b"not a png")
    status, _, error = studio.json("POST", endpoint, {"result_id": "c_001"})
    assert status >= 400 and error["detail"]
