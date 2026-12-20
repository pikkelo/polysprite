"""Outline geometry and export checks against the CPU host."""
import base64
import io
import json
import struct

import numpy as np
from PIL import Image
import pytest

from test_export import EXPORT, open_export_project, saved_files
from test_generate_tpose import TPOSE, sheet, tpose_factory
from test_projects_manage import CONCEPT, LOWPOLY, LITE, api, stage_project


def pack(document, binary):
    data = json.dumps(document).encode()
    data += b" " * (-len(data) % 4)
    body = struct.pack("<I4s", len(data), b"JSON") + data
    body += struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def parse(raw):
    magic, version, length = struct.unpack_from("<4sII", raw)
    assert (magic, version, length) == (b"glTF", 2, len(raw))
    size, chunk = struct.unpack_from("<I4s", raw, 12)
    assert chunk == b"JSON"
    offset = 20 + size
    length, chunk = struct.unpack_from("<I4s", raw, offset)
    assert chunk == b"BIN\x00" and offset + 8 + length == len(raw)
    return json.loads(raw[20:offset]), raw[offset + 8:]


def read_accessor(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[accessor["type"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    array = np.frombuffer(binary, dtype=dtype, count=accessor["count"] * width, offset=offset)
    return array if width == 1 else array.reshape((-1, width))


def test_outfit_from_concept_and_source_concept_id(tpose_factory):
    studio, worker = tpose_factory()
    ids = []
    for seed, color in ((1, (200, 40, 40, 255)), (2, (40, 200, 60, 255))):
        worker.queue("/anima/generate", image=Image.new("RGBA", (64, 64), color))
        row = api(studio, "POST", CONCEPT + "/concept/generate", {
            "seed": seed, "lora_file": "", "post_cfg": {"enabled": False, "remove_bg": False},
        })
        ids.append(row["concept_result_id"])
    red, green = ids
    assert row["main_concept_id"] == green
    created = api(studio, "POST", LOWPOLY + "/variants/create", {
        "name": "Green Variant", "tpose_mode": "from_concept", "source_concept_id": green,
    })
    variant = created["active_variant"]
    part = next(item for item in created["variants"] if item["id"] == variant)
    assert part["tpose_mode"] == "from_concept" and part["source_concept_id"] == green
    updated = api(studio, "POST", LOWPOLY + "/variants/update", {"variant": variant, "source_concept_id": red})
    part = next(item for item in updated["variants"] if item["id"] == variant)
    assert part["source_concept_id"] == red and updated["main_concept_id"] == green

    worker.queue("/anima/generate", image=sheet())
    api(studio, "POST", TPOSE, {"variant": variant, "mode": "from_concept", "concept_id": red})
    inputs = worker.inputs("/anima/generate")[-1]
    with Image.open(io.BytesIO(inputs["ref_slots.0.image_path"])) as reference:
        pixel = np.asarray(reference.convert("RGB"))[32, 32]
    assert int(pixel[0]) > 180 and int(pixel[1]) < 80


def test_refine_use_palette_opt_out(tpose_factory):
    studio, worker = tpose_factory()
    pico = {"source": "saved", "origin": {"kind": "classic", "id": "pico-8-1x"},
            "name": "Pico 8", "ramps": [{"name": "A", "colors": ["#000000", "#ffffff"]}]}
    image = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 120, 120)).save(image, format="PNG")
    directory = "variants/default/lowpoly"
    stage_project(studio.projects_dir, "Refine", files={
        f"{directory}/uv_mesh.glb": _make_textured_skinned_glb(with_skin=False),
        f"{directory}/views/painted/view_0.png": image.getvalue(),
        f"{directory}/mv_views.json": b'[{"file":"views/painted/view_0.png"}]',
    }, data={"variants": {"default": {"id": "default", "name": "Default Outfit", "paint_palette": pico}}})
    studio.open_project("Refine")

    def refine(use_palette):
        worker.queue("/anima/generate", image=Image.new("RGB", (256, 256), (120, 120, 120)))
        api(studio, "POST", LOWPOLY + "/texture/refine", {"use_palette": use_palette, "bake": False,
                                                           "edge_hold": False, "resolution": 256})
        job = worker.requests("/anima/generate")[-1]
        saved = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]["default"]
        return job, saved

    on, selected = refine(True)
    assert on["papify"]["palette_rgb"] == [[0, 0, 0], [255, 255, 255]]
    assert selected["refined_palette_sig"]
    assert selected["paint_palette"]["source"] == pico["source"]
    assert selected["paint_palette"]["ramps"] == [{"name": "A", "colors": ["#000000", "#ffffff"], "anchors": None}]
    off, unselected = refine(False)
    assert "papify" not in off and unselected["refined_palette_sig"] is None
    assert unselected["paint_palette"] == selected["paint_palette"]
    assert unselected.get("tex_cfg") == selected.get("tex_cfg")


def _make_textured_skinned_glb(*, with_skin: bool = True) -> bytes:
    """Minimal valid GLB: a cube with UV seam duplicates, PNG texture, and optional JOINTS_0/WEIGHTS_0."""
    # Two faces sharing a seam edge (x=0.5, z=0.5) with duplicated seam vertices
    pos = np.array([
        [-0.5, 0.0,  0.5], [ 0.5, 0.0,  0.5], [ 0.5, 1.0,  0.5], [-0.5, 1.0,  0.5],  # front
        [ 0.5, 0.0,  0.5], [ 0.5, 0.0, -0.5], [ 0.5, 1.0, -0.5], [ 0.5, 1.0,  0.5],  # right (seam verts 4,7 match 1,2)
    ], dtype="<f4")
    uv = np.array([
        [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
    ], dtype="<f4")
    idx = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], dtype="<u2")
    joints = np.zeros((8, 4), dtype="<u1")
    weights = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4"), (8, 1))

    png_buf = io.BytesIO()
    Image.new("RGB", (4, 4), (40, 180, 60)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    bin_buf = bytearray()
    bvs = []
    accs = []

    def add_bv(raw: bytes, target: int | None = None) -> int:
        pad = (-len(bin_buf)) % 4
        if pad:
            bin_buf.extend(b"\x00" * pad)
        off = len(bin_buf)
        bin_buf.extend(raw)
        end_pad = (-len(bin_buf)) % 4
        if end_pad:
            bin_buf.extend(b"\x00" * end_pad)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bvs.append(bv)
        return len(bvs) - 1

    def add_acc(arr: np.ndarray, ctype: int, atype: str, target: int | None = None, minmax: bool = False) -> int:
        bv_i = add_bv(arr.tobytes(), target)
        a = {"bufferView": bv_i, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(a)
        return len(accs) - 1

    pos_i = add_acc(pos, 5126, "VEC3", 34962, minmax=True)
    uv_i = add_acc(uv, 5126, "VEC2", 34962)
    idx_i = add_acc(idx, 5123, "SCALAR", 34963)
    attrs = {"POSITION": pos_i, "TEXCOORD_0": uv_i}
    if with_skin:
        attrs["JOINTS_0"] = add_acc(joints, 5121, "VEC4", 34962)
        attrs["WEIGHTS_0"] = add_acc(weights, 5126, "VEC4", 34962)
    img_bv = add_bv(png_bytes)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_i, "material": 0, "mode": 4}]}],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            }
        }],
        "textures": [{"source": 0}],
        "images": [{"bufferView": img_bv, "mimeType": "image/png"}],
        "bufferViews": bvs,
        "accessors": accs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    return pack(gltf, bytes(bin_buf))


def test_inverted_hull_outline_builder_welds_seams_flips_winding_and_reuses_skin_and_uvs(mesh_kernels):
    def outline_hull(raw, **options):
        result = mesh_kernels("outline-hull", raw, **options)
        return base64.b64decode(result["mesh"], validate=True)

    raw = _make_textured_skinned_glb(with_skin=True)

    # None mode returns original unchanged
    assert outline_hull(raw, mode="none") == raw

    # Darker mode reuses baseColorTexture + TEXCOORD_0 + JOINTS_0 + WEIGHTS_0
    out_darker = outline_hull(raw, mode="darker", width=0.01)
    doc, bin_ = parse(out_darker)
    assert "KHR_materials_unlit" in doc["extensionsUsed"]
    prims = doc["meshes"][0]["primitives"]
    assert len(prims) == 2
    orig_p, hull_p = prims[0], prims[1]
    assert hull_p["extras"]["polysprite_outline"] is True
    assert hull_p["attributes"]["TEXCOORD_0"] == orig_p["attributes"]["TEXCOORD_0"]
    assert hull_p["attributes"]["JOINTS_0"] == orig_p["attributes"]["JOINTS_0"]
    assert hull_p["attributes"]["WEIGHTS_0"] == orig_p["attributes"]["WEIGHTS_0"]
    mat = doc["materials"][hull_p["material"]]
    assert mat["doubleSided"] is False
    assert mat["pbrMetallicRoughness"]["baseColorTexture"] == {"index": 0}
    assert mat["extensions"]["KHR_materials_unlit"] == {}

    # Flipped winding: (0,1,2) -> (0,2,1)
    orig_idx = read_accessor(doc, bin_, orig_p["indices"])
    hull_idx = read_accessor(doc, bin_, hull_p["indices"])
    assert list(hull_idx[:3]) == [int(orig_idx[0]), int(orig_idx[2]), int(orig_idx[1])]

    # Welded seam vertices (1 and 4 share (0.5, 0.0, 0.5)) must extrude to the exact same position!
    hull_pos = read_accessor(doc, bin_, hull_p["attributes"]["POSITION"])
    np.testing.assert_allclose(hull_pos[1], hull_pos[4], atol=1e-5)
    np.testing.assert_allclose(hull_pos[2], hull_pos[7], atol=1e-5)
    # Extrusion moves outward along +X/+Z at the corner
    assert hull_pos[1, 0] > 0.503 and hull_pos[1, 2] > 0.503

    # Black mode omits TEXCOORD_0 and sets black baseColorFactor
    out_black = outline_hull(raw, mode="black", width=0.008)
    doc_b, _ = parse(out_black)
    hp_b = doc_b["meshes"][0]["primitives"][1]
    assert "TEXCOORD_0" not in hp_b["attributes"]
    assert doc_b["materials"][hp_b["material"]]["pbrMetallicRoughness"]["baseColorFactor"] == [0.0, 0.0, 0.0, 1.0]

    # Color mode converts hex sRGB -> linear
    out_col = outline_hull(raw, mode="color", width=0.008, color="#ffffff")
    doc_c, _ = parse(out_col)
    hp_c = doc_c["meshes"][0]["primitives"][1]
    assert doc_c["materials"][hp_c["material"]]["pbrMetallicRoughness"]["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]


def test_export_and_single_mesh_download_respect_outline_toggle(studio):
    raw = _make_textured_skinned_glb(with_skin=False)
    filename = "textured_mesh.glb"
    open_export_project(studio, {f"variants/default/lowpoly/{filename}": raw}, variants={
        "default": {"id": "default", "tex_cfg": {"outline": "darker", "outline_width": 0.01}},
    })

    report = api(studio, "POST", EXPORT, {"variants": ["default"], "outline": True})
    files = saved_files(studio, report)
    glb_name = next(name for name in files if name.endswith(".glb"))
    assert len(parse(files[glb_name])[0]["meshes"][0]["primitives"]) == 2
    assert "3D outline (darker, inverted hull)" in files["CONTENTS.txt"].decode("utf-8")

    report = api(studio, "POST", EXPORT, {"variants": ["default"], "outline": False})
    files = saved_files(studio, report)
    glb_name = next(name for name in files if name.endswith(".glb"))
    assert len(parse(files[glb_name])[0]["meshes"][0]["primitives"]) == 1

    endpoint = LOWPOLY + f"/asset/variant/{filename}?variant=default"
    status, _, plain = studio.raw("GET", endpoint)
    assert status == 200
    assert len(parse(plain)[0]["meshes"][0]["primitives"]) == 1

    status, _, outlined = studio.raw("GET", endpoint + "&outline=1")
    assert status == 200
    assert len(parse(outlined)[0]["meshes"][0]["primitives"]) == 2
