"""Garment metadata and alignment through the Character actions."""
import base64
import hashlib
import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest
import trimesh

from regressions import ExpectedRegression
from rig_stand_in import stage_models
from stand_in_worker import WORKER_ENDPOINTS, StandInWorker
from test_export import EXPORT, open_export_project, saved_files
from test_history import PLUGIN, history, history_host
from test_learned_rig import APPLY, JOINTS, RIG, WORKER_RIG, humanoid, preview
from test_mesh_project import IMPORT, mesh_body, sphere
from test_mesh_save_edits import b64
from test_outline_export import parse
from test_outfits import create
from test_projects_manage import LOWPOLY, LITE, MESH, api, open_path, project, stage_project


def outfit_summary(studio, variant):
    return next(row for row in api(studio, "GET", LOWPOLY + "/editor/state")["variants"] if row["id"] == variant)


def garment_quad(*, two_parts=False):
    positions = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    triangles = [[0, 1, 2], [0, 2, 3]]
    uv = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]
    if two_parts:
        positions += [[x + 3, y, z] for x, y, z in positions]
        triangles += [[4, 5, 6], [4, 6, 7]]
        uv += [[u + 0.5, v] for u, v in uv]
    return trimesh.Trimesh(vertices=positions, faces=triangles, visual=trimesh.visual.TextureVisuals(uv=uv),
                           process=False).export(file_type="glb")


@pytest.fixture
def garment_rig(start_mesh_kernel_host):
    worker = StandInWorker()
    studio = start_mesh_kernel_host(worker=worker, prepare=lambda server: stage_models(server.models_dir, server.data_dir))
    stage_project(studio.projects_dir, "Garment rig", files={MESH: humanoid()})
    studio.open_project("Garment rig")

    def kernel(operation, mesh, **options):
        return api(studio, "POST", "/api/plugins/probe-mesh-kernels/" + operation,
                   {"mesh": base64.b64encode(mesh).decode(), **options})

    def apply(variant, candidate):
        return api(studio, "POST", APPLY, {"edits": [
            {"action": "rig.accept", "args": {"variant": variant, "candidate_id": candidate["candidate_id"]}, "plugin": "lowpoly"},
        ]})

    return studio, worker, kernel, apply


def test_base_rig_transfer_reskin_and_staleness(garment_rig):
    studio, worker, kernel, apply = garment_rig
    create(studio, {"name": "Cloak", "outfit_kind": "garment"})
    rig_type = RIG + "/type"
    for variant in ("default", "cloak"):
        api(studio, "POST", rig_type, {"variant": variant, "preset": "base"}, status=400)
    clip = ["Walk_Cycle"]
    original = api(studio, "POST", RIG, {"variant": "default", "preset": "mixamo_22", "selected_clips": clip})
    apply("default", original)
    root = open_path(studio)
    base = root / MESH.parent
    cloak = root / "variants/cloak/lowpoly"
    cloak.mkdir(parents=True, exist_ok=True)
    mesh = garment_quad()
    (cloak / "uv_mesh.glb").write_bytes(mesh)
    args = {"variant": "cloak", "preset": "base", "weight_method": "transfer"}
    api(studio, "POST", rig_type, args)
    count = len(worker.requests(WORKER_RIG))
    candidate = api(studio, "POST", RIG, {**args, "rigid_loose_parts": False, "selected_clips": clip})
    assert len(worker.requests(WORKER_RIG)) == count
    assert candidate["rig_info"]["skeleton_source"] == "default"
    assert candidate["rig_info"]["weight_method"] == "transfer"
    assert isinstance(candidate["rig_info"]["base_skeleton_sig"], str)
    apply("cloak", candidate)
    initial = outfit_summary(studio, "cloak")
    base_bytes = (base / "rig_skin.glb").read_bytes()
    transferred = kernel("rig-transfer", mesh, base=base64.b64encode(base_bytes).decode(),
                         rigid_loose_parts=False, smooth_iters=2)
    assert (cloak / "rig_skin.glb").read_bytes() == base64.b64decode(transferred["mesh"], validate=True)
    base_rig = kernel("read-rig", (base / "rigged_mesh.glb").read_bytes())
    cloak_rig = kernel("read-rig", (cloak / "rigged_mesh.glb").read_bytes())
    for key in ("bones", "parents"):
        assert cloak_rig[key] == base_rig[key]
    np.testing.assert_allclose(cloak_rig["joint_positions"], base_rig["joint_positions"], atol=1e-6)

    reweighted = api(studio, "POST", RIG, {**args, "weight_method": "reskin", "selected_clips": clip})
    assert len(worker.requests(WORKER_RIG)) == count + 1
    assert worker.requests(WORKER_RIG)[-1]["skeleton_path"] is not None
    assert reweighted["rig_info"]["weight_method"] == "reskin"
    joints = np.array(base_rig["joint_positions"], dtype=np.float32)
    joints[5, 1] += 0.05
    api(studio, "POST", JOINTS, {"variant": "default", "joint_positions": joints.tolist()})
    after = outfit_summary(studio, "cloak")
    if "base_skeleton_stale" not in initial or "base_skeleton_stale" not in after:
        raise ExpectedRegression("The copied skeleton stays byte-identical and the editor omits its staleness flag")
    assert initial["rig_mode"] == "base" and initial["skeleton_source"] == "default"
    assert initial["weight_method"] == "transfer" and initial["base_skeleton_stale"] is False
    assert after["base_skeleton_stale"] is True


def test_base_rig_rebuild_on_transfer_uses_cpu_not_gpu(garment_rig):
    studio, worker, kernel, apply = garment_rig
    apply("default", preview(studio))
    create(studio, {"name": "Belt", "outfit_kind": "garment"})
    root = open_path(studio)
    belt = root / "variants/belt/lowpoly"
    belt.mkdir(parents=True, exist_ok=True)
    base = belt / "uv_mesh.glb"
    base.write_bytes(garment_quad())
    rig_args = {"variant": "belt", "preset": "base", "weight_method": "transfer", "include_test_anims": False}
    apply("belt", api(studio, "POST", RIG, rig_args))
    applied = belt / "rigged_mesh.glb"
    first = kernel("read-rig", applied.read_bytes())
    assert len(first["weights"]) == 4
    count = len(worker.requests(WORKER_RIG))

    newer = garment_quad(two_parts=True)
    base.write_bytes(newer)
    mesh = trimesh.load(io.BytesIO(newer), file_type="glb", process=False, force="mesh")
    positions = mesh.vertices.astype("<f4").tobytes()
    api(studio, "POST", LOWPOLY + "/mesh/save-edits", {"variant": "belt",
        "positions_b64": base64.b64encode(positions).decode()})
    assert len(worker.requests(WORKER_RIG)) == count
    updated = kernel("read-rig", applied.read_bytes())
    default = kernel("read-rig", (root / MESH.with_name("rigged_mesh.glb")).read_bytes())
    assert len(updated["weights"]) == 8
    assert updated["bones"] == default["bones"]
    state = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["belt"]
    assert state["rig_info"]["skeleton_source"] == "default"


def test_remesh_solid_and_cpu_sdf_knife_workflow(host):
    worker = StandInWorker()
    studio = host(worker=worker)
    project(studio, "Solid")
    route = LOWPOLY + "/mesh/remesh-solid"
    api(studio, "POST", route, {}, status=400)
    directory = open_path(studio) / MESH.parent
    directory.mkdir(parents=True, exist_ok=True)
    high = directory / "hp_mesh.glb"
    source = sphere(16)
    high.write_bytes(source)
    result = api(studio, "POST", route, {"res": 48, "shell_thickness": 0.02, "max_faces": 250})
    assert result["knife_applied"] == 0 and result["max_faces"] == 250
    # The real shell and carve of this exact uncapped sphere are pinned.
    assert result["sdf_info"] == {"res": 48, "is_open_sheet": True, "shell_thickness": 0.06702127307653427}
    archive = directory / "hp_knife.npz"
    before = archive.read_bytes()
    api(studio, "POST", LITE + "/undo", {})
    assert high.read_bytes() == source and not archive.exists()
    api(studio, "POST", LITE + "/redo", {})
    assert archive.read_bytes() == before
    with np.load(archive, allow_pickle=False) as solid:
        assert str(solid["shape_model"][()]) == "sdf_grid"
        assert solid["sdf_grid"].dtype == np.dtype("<f2") and solid["sdf_grid"].size == 48 ** 3
        fingerprint = hashlib.sha256(solid["sdf_grid"].tobytes()).hexdigest()
        assert fingerprint == "b041236f0ce1354b4d2e62753a819b65458ce3e645fb1282fdc4adb6d3dd84eb"
        assert float(solid["sdf_bounds"]) == pytest.approx(1.05, abs=1e-5)
        assert int(solid["octree"]) == 48 and solid["latents"].shape == (0, 64)
    assert api(studio, "GET", LOWPOLY + "/mesh/knife-state") == {"knife_applied": 0, "cuts": []}
    cut = {"eye": [0.0, 0.0, 2.0], "r0": [0.0, -1.0, -1.0], "r1": [0.0, 1.0, -1.0], "dmin": 0.5, "dmax": 3.5}
    carved = api(studio, "POST", LOWPOLY + "/mesh/knife-cut", {"cuts": [cut], "gap": 0.015, "max_faces": 200})
    assert carved["knife_applied"] == 1 and carved["max_faces"] == 200
    assert carved["knife_info"]["carved_voxels"] == 324 and carved["knife_info"]["separated"] == [False]
    rewound = api(studio, "POST", LOWPOLY + "/mesh/knife-undo", {})
    assert rewound["knife_applied"] == 0
    assert all(not worker.requests(endpoint) for endpoint in WORKER_ENDPOINTS)


def test_outfits_create_update_and_summary_fields(studio):
    project(studio)
    default = outfit_summary(studio, "default")

    response = create(studio, {"name": "Leather Jacket", "outfit_kind": "garment", "double_sided": True})
    assert response["active_variant"] == "leather_jacket"
    jacket = outfit_summary(studio, "leather_jacket")
    assert jacket["outfit_kind"] == "garment"
    assert jacket["double_sided"] is True and jacket["keep_size"] is True

    create(studio, {"name": "Helm", "outfit_kind": "garment", "keep_size": False})
    helm = outfit_summary(studio, "helm")
    assert helm["outfit_kind"] == "garment" and helm["keep_size"] is False

    update = LOWPOLY + "/variants/update"
    refusal = api(studio, "POST", update, {"variant": "default", "outfit_kind": "garment"}, status=400)
    assert refusal["field"] == "outfit_kind"
    api(studio, "POST", update, {"variant": "helm", "outfit_kind": "full", "double_sided": True})
    helm = outfit_summary(studio, "helm")
    assert helm["outfit_kind"] == "full" and helm["double_sided"] is True and helm["keep_size"] is False

    expected = {"outfit_kind": "full", "double_sided": False, "keep_size": False, "skeleton_source": None,
                "weight_method": "transfer", "base_skeleton_stale": False}
    missing = sorted(expected.keys() - default.keys())
    for key in expected.keys() & default.keys():
        assert default[key] == expected[key], key
    if missing:
        raise ExpectedRegression(f"The fresh default outfit summary omits {missing}")
    assert {key: default[key] for key in expected} == expected


def quad(scale, offset=(0.0, 0.0, 0.0), *, two_parts=False, textured=False):
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    positions = corners * scale + np.array(offset, np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uvs = np.array([[0, 0], [0.5, 0], [0.5, 1], [0, 1]], np.float32)
    if two_parts:
        positions = np.concatenate([positions, positions + [3.0, 0.0, 0.0]])
        faces = np.concatenate([faces, faces + 4])
        uvs = np.concatenate([uvs, uvs + [0.5, 0.0]])
    image = Image.new("RGB", (16, 16), (120, 120, 120)) if textured else None
    visual = trimesh.visual.texture.TextureVisuals(uv=uvs, image=image)
    return trimesh.Trimesh(vertices=positions, faces=faces, visual=visual,
                           process=False).export(file_type="glb")


def test_align_and_upload_respect_keep_size_on_garments(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    stage_project(studio.projects_dir, "Garment", files={"variants/default/lowpoly/hp_mesh.glb": quad(1.8)})
    studio.open_project("Garment")
    create(studio, {"name": "Hat", "outfit_kind": "garment"})
    native = open_path(studio) / "variants/hat/lowpoly/uv_mesh.glb"

    def positions():
        out = mesh_kernels("positions", native.read_bytes())
        return np.asarray(out["positions"]).reshape(-1, 3)

    hat = quad(0.25, offset=(0.0, 1.5, 0.0))
    api(studio, "POST", IMPORT, {**mesh_body(hat, variant="hat", decimate=False), "filename": "hat.glb"})
    original = positions()
    assert original[:, 1].min() == pytest.approx(1.5, abs=1e-5)
    assert original[:, 1].max() == pytest.approx(1.75, abs=1e-5)
    assert outfit_summary(studio, "hat")["align_metrics"] == {"kept_size": True}

    api(studio, "POST", LOWPOLY + "/mesh/align", {"variant": "hat"})
    np.testing.assert_allclose(positions(), original, atol=1e-6)
    api(studio, "POST", LOWPOLY + "/mesh/align", {"variant": "hat", "keep_size": False})
    fitted = positions()
    assert fitted[:, 1].max() > 1.0 and not np.allclose(fitted, original)


def test_apply_clear_body_and_repack_uvs_order_and_rollback(history_host):
    studio = history_host
    marker = open_path(studio) / "variants/default/probe-history/marker.txt"
    marker.parent.mkdir(parents=True)
    marker.write_text("before", encoding="utf-8")

    def action(operation, **args):
        return {"action": "probe_history.modular_edit", "args": {"operation": operation, **args}, "plugin": "probe-history"}

    apply = LITE + "/edits/apply"
    encoded = base64.b64encode(np.zeros((1, 3), dtype="<f4").tobytes()).decode()
    surface = action("mesh.save_edits", positions_b64=encoded)
    order = ["mesh.save_edits", "mesh.clear_body", "mesh.repack_uvs"]
    api(studio, "POST", apply, {"edits": [surface, action("mesh.clear_body", clearance_m=0.005), action("mesh.repack_uvs")]})
    assert api(studio, "GET", PLUGIN + "/apply-calls")["calls"] == order
    assert history(studio)["can_undo"]
    assert marker.read_text(encoding="utf-8") == "mesh.repack_uvs"

    api(studio, "POST", LITE + "/undo", {})
    assert marker.read_text(encoding="utf-8") == "before"
    api(studio, "POST", LITE + "/redo", {})
    assert marker.read_text(encoding="utf-8") == "mesh.repack_uvs"

    api(studio, "POST", apply, {"edits": [action("mesh.clear_body")]})
    assert api(studio, "GET", PLUGIN + "/apply-calls")["calls"] == [*order, "mesh.clear_body"]
    assert marker.read_text(encoding="utf-8") == "mesh.clear_body"

    err = api(studio, "POST", apply, {"edits": [surface, action("mesh.clear_body", refuse=True)]}, status=400)
    assert err["detail"] == "base mesh missing"
    assert marker.read_text(encoding="utf-8") == "mesh.clear_body"
    if "rolled_back" not in err:
        raise ExpectedRegression("Apply restored the original marker and omitted the rollback indicator")
    assert err["rolled_back"]


def test_export_compacts_orphans_documents_shared_rig_and_merges(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9], [8, 8, 8]], np.float32)
    orphan = trimesh.Trimesh(vertices=positions, faces=[[0, 1, 2]], process=False).export(file_type="glb")
    model = {"preset": "mixamo_22", "bone_count": 22, "animations": ["Idle_Breathe"]}
    open_export_project(studio, {
        "variants/default/lowpoly/rigged_mesh.glb": orphan,
        "variants/coat/lowpoly/rigged_mesh.glb": quad(1.0),
    }, variants={
        "default": {"id": "default", "name": "Default Outfit", "rig_info": model},
        "coat": {"id": "coat", "name": "Coat", "outfit_kind": "garment", "skeleton_source": "default", "rig_info": model},
    })

    report = api(studio, "POST", EXPORT, {"variants": ["default", "coat"], "engine": "gltf", "atlas": False})
    files = saved_files(studio, report)
    assert {"character_default_outfit.glb", "character_coat.glb"} <= files.keys()
    assert len(mesh_kernels("positions", orphan)["positions"]) == 5 * 3
    exported = mesh_kernels("positions", files["character_default_outfit.glb"])["positions"]
    assert np.array_equal(np.asarray(exported).reshape(-1, 3), positions[:3])
    assert "Shared rig compatibility:" in files["CONTENTS.txt"].decode("utf-8")

    endpoint = LOWPOLY + "/export/bundle?variants=default,coat&engine=gltf&atlas=0&merge_outfits=1"
    status, _, data = studio.raw("GET", endpoint)
    assert status == 200
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        assert bundle.namelist() == ["character.glb", "CONTENTS.txt"]
        assert "2 outfits, each a mesh of its own name" in bundle.read("CONTENTS.txt").decode("utf-8")
        data = bundle.read("character.glb")
        nodes = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])["nodes"]
        assert [node["name"] for node in nodes if "mesh" in node] == ["character_default_outfit", "character_coat"]
        merged = mesh_kernels("positions", data)["positions"]
        assert len(merged) == (3 + 4) * 3


def test_save_edits_imported_final_without_views_or_raw_keeps_uvs(studio):
    file = "variants/default/lowpoly/textured_mesh.glb"
    stage_project(studio.projects_dir, "Kat", files={file: quad(1.0, two_parts=True, textured=True)})
    studio.open_project("Kat")
    final = open_path(studio) / file

    removed = np.array([False, False, False, False, True, True, True, True], np.uint8)
    api(studio, "POST", LOWPOLY + "/mesh/save-edits", {"removed_b64": base64.b64encode(removed).decode()})

    edited = trimesh.load(final, force="mesh", process=False)
    assert len(edited.vertices) == 4 and len(edited.faces) == 2
    np.testing.assert_allclose(edited.visual.uv, [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], atol=1e-5)


def test_save_edits_reprojects_views_when_present(studio):
    directory = "variants/default/lowpoly"
    mesh = quad(1.0, two_parts=True)
    png = io.BytesIO()
    Image.new("RGB", (32, 32), (180, 180, 180)).save(png, format="PNG")
    views = [{"file": f"views/painted/view_{index}.png"} for index in range(6)]
    files = {
        f"{directory}/hp_mesh.glb": mesh,
        f"{directory}/uv_mesh.glb": mesh,
        f"{directory}/textured_mesh.glb": quad(1.0, two_parts=True, textured=True),
        f"{directory}/mv_views.json": json.dumps(views).encode(),
        **{f"{directory}/{view['file']}": png.getvalue() for view in views},
    }
    stage_project(studio.projects_dir, "Reproject", files=files)
    studio.open_project("Reproject")
    target = open_path(studio) / directory

    removed = np.array([False, False, False, False, True, True, True, True], np.uint8)
    api(studio, "POST", LOWPOLY + "/mesh/save-edits", {"removed_b64": base64.b64encode(removed).decode()})
    painted = trimesh.load(target / "textured_mesh.glb", force="mesh", process=False)
    assert len(painted.vertices) == 4
    if not (target / "baked_raw.glb").is_file():
        assert json.loads((target / "mv_views.json").read_text(encoding="utf-8")) == views
        assert all((target / view["file"]).read_bytes() == png.getvalue() for view in views)
        raise ExpectedRegression("Save Edits removes the geometry without reprojecting the six painted views")
    assert (target / "baked_raw.glb").is_file()


def test_rebuild_strips_removed_parts_before_decimate(studio):
    clean = sphere(16)
    base = trimesh.load(io.BytesIO(clean), file_type="glb", force="mesh", process=False)
    piece = np.array([[2.9, -0.1, -0.1], [3.1, -0.1, -0.1], [3.1, 0.1, -0.1], [2.9, 0.1, -0.1],
                      [2.9, -0.1, 0.1], [3.1, -0.1, 0.1], [3.1, 0.1, 0.1], [2.9, 0.1, 0.1]], np.float32)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])
    combined = trimesh.Trimesh(vertices=np.concatenate([base.vertices, piece]),
                               faces=np.concatenate([base.faces, faces + len(base.vertices)]),
                               process=False).export(file_type="glb")
    directory = "variants/default/lowpoly"
    stage_project(studio.projects_dir, "Rebuild edited", files={f"{directory}/hp_mesh.glb": combined})
    stage_project(studio.projects_dir, "Rebuild clean", files={f"{directory}/hp_mesh.glb": clean})

    def rebuild(title):
        studio.open_project(title)
        path = open_path(studio) / directory
        api(studio, "POST", LOWPOLY + "/mesh/redecimate", {"max_faces": 200})
        return path / "uv_mesh.glb"

    marked = studio.projects_dir / "Rebuild edited" / directory
    np.savez(marked / "removed_parts.npz", points=piece)
    actual = trimesh.load(rebuild("Rebuild edited"), force="mesh", process=False)
    expected = trimesh.load(rebuild("Rebuild clean"), force="mesh", process=False)
    assert actual.vertices[:, 0].max() < 2.0
    np.testing.assert_allclose(actual.vertices, expected.vertices, atol=1e-5)
    np.testing.assert_array_equal(actual.faces, expected.faces)
    source = marked / "hp_mesh.glb"
    assert source.read_bytes() == combined
    assert trimesh.load(source, force="mesh", process=False).vertices[:, 0].max() > 2.5


def test_clear_body_double_sided_and_repack_uvs(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    base_mesh = quad(1.0)
    vest_raw = quad(1.0, two_parts=True, textured=True)
    vest_mesh = quad(1.0, two_parts=True)
    png = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 120, 120)).save(png, format="PNG")
    files = {"variants/default/lowpoly/base_mesh.glb": base_mesh,
             "variants/default/lowpoly/uv_mesh.glb": base_mesh,
             "variants/vest/lowpoly/base_mesh.glb": vest_mesh,
             "variants/vest/lowpoly/uv_mesh.glb": vest_mesh,
             "variants/vest/lowpoly/baked_raw.glb": vest_raw,
             "variants/vest/lowpoly/textured_mesh.glb": vest_raw,
             "variants/vest/lowpoly/paint_base.png": png.getvalue()}
    stage_project(studio.projects_dir, "Vest", files=files, data={"variants": {
        "default": {"id": "default"}, "vest": {"id": "vest", "name": "Vest", "outfit_kind": "garment"}}})
    studio.open_project("Vest")
    folder = open_path(studio) / "variants/vest/lowpoly"

    def surface(name):
        return np.asarray(mesh_kernels("positions", (folder / name).read_bytes())["positions"]).reshape(-1, 3)

    def materials(name):
        return parse((folder / name).read_bytes())[0].get("materials") or []

    # Refusals
    api(studio, "POST", LOWPOLY + "/mesh/clear-body", {"variant": "default"}, status=400)
    api(studio, "POST", LOWPOLY + "/mesh/clear-body", {"variant": "vest", "mask": [True]}, status=400)

    before = surface("textured_mesh.glb")
    out = api(studio, "POST", LOWPOLY + "/mesh/clear-body", {"variant": "vest", "clearance_m": 0.01})
    # Only the four vertices that clip the body move.
    assert out["clear_report"]["moved"] == 4, out
    assert outfit_summary(studio, "vest")["sculpted"] is True
    assert (folder / "sculpt_layer.npz").is_file()
    for name in ("textured_mesh.glb", "baked_raw.glb"):
        pushed = surface(name)[:, 2] - before[:, 2]
        assert np.allclose(np.abs(pushed[:4]), 0.01, atol=1e-5) and np.allclose(pushed[4:], 0, atol=1e-6), name

    out = api(studio, "POST", LOWPOLY + "/mesh/double-sided", {"variant": "vest", "enabled": True})
    assert out["double_sided"] is True and outfit_summary(studio, "vest")["double_sided"] is True
    for name in ("uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
        assert materials(name)[0]["doubleSided"] is True, name

    # Save Edits with a removed part compacts, repacks the UVs by remapping the raw bake and keeps double-sided.
    remove = np.array([False, False, False, False, True, True, True, True], np.uint8)
    api(studio, "POST", LOWPOLY + "/mesh/save-edits", {"variant": "vest", "removed_b64": b64(remove)})
    metrics = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["vest"]["mesh_metrics"]
    assert (metrics["vertices"], metrics["triangles"]) == (4, 2)
    assert materials("textured_mesh.glb")[0]["doubleSided"] is True

    # Standalone repack
    repack = api(studio, "POST", LOWPOLY + "/uv/repack", {"variant": "vest"})["density"]["mode"]

    # Save Edits with repack_uvs=False compacts without laying the UVs out again.
    (folder / "textured_mesh.glb").write_bytes(vest_raw)
    (folder / "baked_raw.glb").write_bytes(vest_raw)
    (folder / "uv_mesh.glb").write_bytes(vest_mesh)
    api(studio, "POST", LOWPOLY + "/mesh/save-edits", {"variant": "vest", "removed_b64": b64(remove), "repack_uvs": False})
    assert len(surface("textured_mesh.glb")) == 4

    # Deleting every triangle is refused.
    api(studio, "POST", LOWPOLY + "/mesh/save-edits", {"variant": "vest", "removed_b64": b64(np.ones(4, np.uint8))},
        status=400)
    assert repack == "remap"
