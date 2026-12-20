"""Pinned editor readiness cases using real native project and variant files."""

import json
import time

from PIL import Image
import pytest

from regressions import ExpectedRegression
from stand_in_worker import StandInWorker
from test_plugin_ctx_gpu import request

LITE = "/api/lite"
EDITOR = "/api/plugins/lowpoly/editor/steps"


class RecordingWorker(StandInWorker):
    def __init__(self):
        self.calls = []
        super().__init__()

    def _post(self, path, raw):
        self.calls.append(path)
        return super()._post(path, raw)


def state(studio):
    return request(studio, "GET", f"{LITE}/state")


def model(studio, query=""):
    result = request(studio, "GET", EDITOR + query)
    return result, {row["id"]: row for row in result["steps"]}


def stage(studio, *files, variant_names=None):
    name = state(studio)["project"]["path"]
    project = studio.projects_dir / name
    staged_concept = False
    for rel in files:
        path = project / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".png":
            Image.new("RGBA", (8, 8), (80, 30, 10, 255)).save(path)
            if rel == "data/concept/concept.png":
                staged_concept = True
                entry = project / "data/concept/concepts/c1/image.png"
                entry.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGBA", (8, 8), (80, 30, 10, 255)).save(entry)
        else:
            path.write_bytes(b"glTF")
    if variant_names or staged_concept:
        path = project / "project.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        if staged_concept:
            doc["data"]["concepts"] = [{"id": "c1", "width": 8, "height": 8}]
            doc["data"]["main_concept_id"] = "c1"
        for key, label in (variant_names or {}).items():
            doc["data"].setdefault("variants", {}).setdefault(key, {})["name"] = label
        path.write_text(json.dumps(doc), encoding="utf-8")
    request(studio, "POST", f"{LITE}/projects/open", {"path": name})
    # Wait for the host file watcher's async version bump from staging files directly on disk.
    time.sleep(0.6)


def test_list_projects_omits_assets_and_opens_by_path(plugin_host):
    studio = plugin_host()
    stage(studio, "data/concept/concept.png")
    source = studio.project()["path"]
    for _ in range(12):
        request(studio, "POST", f"{LITE}/projects/duplicate", {"path": source})
    library = request(studio, "GET", f"{LITE}/library/projects")["projects"]
    assert all(row["assets"] for row in library)

    def tool(name, **args):
        job = request(studio, "POST", f"{LITE}/tools/{name}?wait=15", args)
        assert job["status"] == "succeeded", job
        return job["result"]

    rows = tool("list_projects")["projects"]
    assert {row["path"] for row in rows} == {row["path"] for row in library}
    assert all("assets" not in row for row in rows)
    path = next(row["path"] for row in rows if not row["open"])
    opened = tool("open_project", project=path)
    assert opened["state"]["project"]["path"] == path
    overview = tool("get_state")["project"]
    assert "data" not in overview
    assert "project.data.concepts" in overview["details"]
    assert tool("get_state", path="project.data.concepts.0")["id"] == "c1"


def test_empty_character_starts_with_concept_and_has_locked_consumers(plugin_host):
    studio = plugin_host()
    result, steps = model(studio)
    assert result["context"]["variant"] == "default"
    assert result["next"] == "concept"
    assert steps["mesh"]["lock"] == "needs a concept or T-pose"
    assert steps["texture"]["lock"] == "needs a 3D mesh"
    assert not steps["tpose"]["settled"]


def test_source_choice_is_a_read_only_preview(plugin_host):
    studio = plugin_host()
    stage(studio, "data/concept/concept.png")
    before = state(studio)
    _, steps = model(studio, "?mesh_source=concept")
    assert not steps["mesh"]["lock"]
    _, steps = model(studio, "?mesh_source=tpose")
    assert steps["mesh"]["lock"] == "needs a T-pose"
    after = state(studio)
    assert after["version"] == before["version"]
    assert after["project"]["data"] == before["project"]["data"]
    assert after["project"]["data"].get("mesh_source", "auto") == "auto"
    assert not model(studio)[1]["mesh"]["lock"]


def test_only_garments_require_the_base_tpose(plugin_host):
    studio = plugin_host()
    request(studio, "POST", f"{LITE}/variants/create", {"id": "cape"})
    stage(studio, "data/concept/concept.png", variant_names={"cape": "Cape"})
    request(studio, "POST", f"{LITE}/variants/select", {"id": "cape"})
    result, steps = model(studio)
    assert result["context"]["variant"] == "cape"
    assert not steps["tpose"]["lock"]
    assert steps["mesh"]["lock"] == "needs Cape's T-pose"
    _, steps = model(studio, "?mesh_source=concept")
    assert not steps["mesh"]["lock"]
    request(studio, "POST", "/api/plugins/lowpoly/variants/update", {"variant": "cape", "outfit_kind": "garment"})
    assert model(studio)[1]["tpose"]["lock"] == "needs the Default Outfit's T-pose first"


def test_prop_clean_view_is_optional_and_has_a_rig_step(plugin_host):
    studio = plugin_host(project="prop")
    stage(studio, "data/concept/concept.png")
    result, steps = model(studio)
    assert result["next"] == "mesh" and steps["tpose"]["settled"]
    assert steps["rig"]["lock"] == "needs a 3D mesh"
    _, steps = model(studio, "?mesh_source=tpose")
    assert steps["mesh"]["lock"] == "needs a Clean View"


def test_refine_is_optional_and_painted_texture_is_done(plugin_host):
    studio = plugin_host()
    stage(studio, "variants/default/lowpoly/base_mesh.glb", "variants/default/lowpoly/textured_mesh.glb")
    result, steps = model(studio)
    assert steps["texture"]["done"] and steps["texture"]["settled"]
    assert result["next"] == "rig" and not result["context"]["needs_refine"]


def test_done_later_step_settles_optional_earlier_work(plugin_host):
    studio = plugin_host()
    stage(studio, "variants/default/lowpoly/base_mesh.glb")
    result, steps = model(studio)
    assert steps["tpose"]["settled"] and steps["mesh"]["settled"]
    assert result["next"] == "texture"


def test_pipeline_state(plugin_host):
    studio = plugin_host()
    stage(studio, "data/concept/concept.png", "variants/default/lowpoly/tpose.png")
    result, steps = model(studio)
    assert steps["tpose"]["done"] and not steps["mesh"]["done"] and steps["mesh"]["lock"] == ""
    assert steps["texture"]["lock"] == "needs a 3D mesh"
    assert result["next"] == "mesh"


def test_steps_are_ordered_for_both_kinds(plugin_host):
    studio = plugin_host()
    for kind in ("character", "prop"):
        request(studio, "POST", f"{LITE}/projects/create", {"kind": kind})
        result, _ = model(studio)
        assert result["kind"] == kind
        assert [step["id"] for step in result["steps"]] == ["tpose", "mesh", "texture", "rig", "export"]


def test_pipeline_run_uses_source_readiness_and_does_not_call_method(plugin_host):
    worker = RecordingWorker()
    studio = plugin_host(worker=worker)
    stage(studio, "data/concept/concept.png")
    assert model(studio, "?mesh_source=tpose")[1]["mesh"]["lock"] == "needs a T-pose"
    status, _, reply = studio.json("POST", f"{LITE}/steps/run", {"step": "mesh", "args": {"mesh_source": "tpose"}})
    assert worker.calls == [], worker.calls
    if status == 400 and reply.get("code") == "bad_request" and reply.get("detail") == "Generate the T-pose first." and "locked" not in reply:
        raise ExpectedRegression("Execution refuses before calling the worker but omits the readiness reason and lock marker.")
    assert status == 400 and reply.get("locked") and "needs a T-pose" in reply["detail"], (status, reply)
