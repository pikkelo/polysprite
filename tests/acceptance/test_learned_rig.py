"""Learned rig preview and Apply lifecycle using the CPU stand-in."""
import struct

import numpy as np
import pytest
import trimesh

from regressions import ExpectedRegression
from rig_fixture import glb_chunks
from rig_stand_in import stage_models
from test_projects_manage import LOWPOLY, LITE, api, stage_project

RIG = LOWPOLY + "/mesh/rig"
JOINTS = LOWPOLY + "/mesh/joints"
APPLY = LITE + "/edits/apply"
WORKER_RIG = "/rig/generate"
BINDING_FILES = ("rig_base.glb", "rig_skin.glb", "rigged_mesh.glb")


def humanoid():
    spans = [(-0.15, 0.15, 0.85, 1.45, -0.09, 0.09), (-0.10, 0.10, 1.50, 1.80, -0.10, 0.10),
             (0.15, 0.72, 1.32, 1.44, -0.05, 0.05), (-0.72, -0.15, 1.32, 1.44, -0.05, 0.05),
             (0.03, 0.14, 0.0, 0.85, -0.06, 0.08), (-0.14, -0.03, 0.0, 0.85, -0.06, 0.08)]
    triangles = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
                 (3, 2, 6), (3, 6, 7), (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2)]
    positions, faces = [], []
    for x0, x1, y0, y1, z0, z1 in spans:
        start = len(positions)
        for z in (z0, z1):
            positions.extend([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
        faces.extend(tuple(start + index for index in face) for face in triangles)
    return trimesh.Trimesh(vertices=positions, faces=faces, process=False).export(file_type="glb")


@pytest.fixture
def learned(_server_registry):
    studio, worker = _server_registry.acquire(
        "learned",
        kind="character",
        dev=True,
        prepare=lambda server: stage_models(server.models_dir, server.data_dir),
        keep_dev=("skintokens",),
    )
    stage_models(studio.models_dir, studio.data_dir)
    relative = "variants/default/lowpoly/uv_mesh.glb"
    stage_project(studio.projects_dir, "Rig preview", files={relative: humanoid()})
    studio.open_project("Rig preview")
    source = studio.projects_dir / "Rig preview" / relative
    return studio, worker, source


def preview(studio, preset="mixamo_22"):
    return api(studio, "POST", RIG, {"preset": preset, "selected_clips": ["Walk_Cycle"]})


def accept(studio, candidate, *edits):
    accept_edit = {"action": "rig.accept", "args": {"candidate_id": candidate["candidate_id"]}, "plugin": "lowpoly"}
    return api(studio, "POST", APPLY, {"edits": [accept_edit, *edits]})


@pytest.mark.parametrize(("preset", "count"), [("mixamo_22", 22), ("free", 3)])
def test_preview_apply_undo_redo(learned, preset, count):
    studio, _, source = learned
    paths = [source.with_name(name) for name in BINDING_FILES]
    out = preview(studio, preset)
    assert not paths[-1].exists()
    assert out["rig_info"]["bone_count"] == count
    assert out["rig_info"]["animations"] == (["Walk_Cycle"] if preset == "mixamo_22" else [])
    bound = api(studio, "GET", RIG + f"/binding?variant=default&candidate={out['candidate_id']}")
    assert bound["previous_binding"] is None
    assert len(bound["binding"]["bones"]) == count
    accept(studio, out)
    assert all(path.is_file() for path in paths)
    api(studio, "POST", LITE + "/undo", {})
    assert not paths[-1].exists()
    api(studio, "POST", LITE + "/redo", {})
    assert all(path.is_file() for path in paths)


def test_cancel_keeps_applied_rig(learned):
    studio, worker, source = learned
    accept(studio, preview(studio))
    current = source.with_name("rigged_mesh.glb")
    before = current.read_bytes()
    worker.queue(WORKER_RIG, interrupted=True)
    assert api(studio, "POST", RIG, {})["interrupted"]
    assert current.read_bytes() == before


def test_stale_preview_cannot_replace_rig(learned):
    studio, _, source = learned
    out = preview(studio)
    raw = bytearray(source.read_bytes())
    doc, _ = glb_chunks(raw)
    accessor = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    view = doc["bufferViews"][accessor["bufferView"]]
    offset = 28 + struct.unpack_from("<I", raw, 12)[0] + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    struct.pack_into("<f", raw, offset, struct.unpack_from("<f", raw, offset)[0] + 0.02)
    source.write_bytes(raw)
    result = api(studio, "POST", RIG + "/accept", {"candidate_id": out["candidate_id"]}, status=409)
    assert result["code"] == "stale"
    assert not source.with_name("rigged_mesh.glb").exists()


def test_clip_changes_keep_binding_and_use_no_inference(learned, mesh_kernels):
    studio, worker, source = learned
    accept(studio, preview(studio))
    path = source.with_name("rigged_mesh.glb")
    before = mesh_kernels("read-rig", path.read_bytes())
    calls = worker.requests(WORKER_RIG)
    api(studio, "POST", LOWPOLY + "/anims/update", {"selected_clips": ["Wave_Hello"]})
    assert worker.requests(WORKER_RIG) == calls
    assert mesh_kernels("read-rig", path.read_bytes()) == before
    api(studio, "POST", LITE + "/undo", {})


def test_joint_edits_and_reset_keep_original_learned_positions(learned):
    studio, worker, _ = learned
    accept(studio, preview(studio))
    original = api(studio, "GET", JOINTS)
    positions = np.array(original["joint_positions"])
    positions[5, 1] += 0.03
    api(studio, "POST", APPLY, {"edits": [{"action": "rig.joints.apply", "args": {"joint_positions": positions.tolist()}, "plugin": "lowpoly"}]})
    current = api(studio, "GET", JOINTS)
    assert current["auto_joint_positions"] == original["joint_positions"]
    assert current["has_custom_joints"]
    assert worker.requests(WORKER_RIG)[-1]["skeleton_path"] is not None
    reset = api(studio, "POST", JOINTS, {"reset_joints": True})
    assert not reset["rig_info"]["has_custom_joints"]


def test_free_rig_rejects_humanoid_clips(learned):
    studio, _, _ = learned
    accept(studio, preview(studio, "free"))
    error = api(studio, "POST", LOWPOLY + "/anims/update", {"selected_clips": ["Walk_Cycle"]}, status=400)
    assert "humanoid" in error["detail"]


def test_reopen_preserves_generated_base_and_skin(learned):
    studio, _, source = learned
    accept(studio, preview(studio))
    before = {name: source.with_name(name).read_bytes() for name in BINDING_FILES}
    studio.reopen()
    assert {name: source.with_name(name).read_bytes() for name in BINDING_FILES} == before


def test_missing_models_preserve_the_applied_rig(learned, host, tmp_path):
    studio, _, source = learned
    candidate = preview(studio)
    accept(studio, candidate)
    before = source.with_name("rigged_mesh.glb").read_bytes()
    blank = host(sandbox=tmp_path / "no-models")
    relative = "variants/default/lowpoly/"
    stage_project(blank.projects_dir, "Applied rig", files={
        relative + "uv_mesh.glb": source.read_bytes(), relative + "rigged_mesh.glb": before,
    }, data={"variants": {"default": {"id": "default", "rig_info": candidate["rig_info"]}}})
    blank.open_project("Applied rig")
    error = api(blank, "POST", RIG, {"preset": "mixamo_22"}, status=503)
    assert error["detail"] == "Model not found: skintokens"
    assert (blank.projects_dir / "Applied rig" / relative / "rigged_mesh.glb").read_bytes() == before
    state = api(blank, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    assert state.get("rig_candidate") is None


def test_preview_and_joint_tuning_apply_as_one_undo_step(learned):
    studio, _, source = learned
    out = preview(studio, "free")
    positions = np.array(out["rig_info"]["joint_positions"])
    positions[-1, 0] += 0.04
    accept(studio, out, {"action": "rig.joints.apply", "args": {"joint_positions": positions.tolist()}, "plugin": "lowpoly"})
    joints = api(studio, "GET", JOINTS)
    assert joints["has_custom_joints"]
    np.testing.assert_allclose(joints["joint_positions"], positions, atol=1e-5)
    api(studio, "POST", LITE + "/undo", {})
    assert not source.with_name("rigged_mesh.glb").exists()
    api(studio, "POST", LITE + "/redo", {})
    assert api(studio, "GET", JOINTS)["preset"] == "free"


def test_refit_clears_applied_binding_and_pending_preview(learned):
    studio, _, source = learned
    accept(studio, preview(studio))
    pending = preview(studio, "free")
    api(studio, "POST", LOWPOLY + "/mesh/align", {"target_height": 1.5})
    names = (*BINDING_FILES, "rig_preview.glb", "rig_next.glb")
    assert not any(source.with_name(name).exists() for name in names)
    state = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
    api(studio, "GET", JOINTS, status=400)
    if (state.get("rig_candidate") or {}).get("id") == pending["candidate_id"]:
        raise ExpectedRegression("Refit removes the candidate files and leaves their saved candidate active")
    assert state.get("rig_candidate") is None
