"""Pinned render-preview job file and job path guards on the native host."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from detail_regions_fixture import glb_chunks, surface_glb, texture_bake
from regressions import ExpectedRegression
from test_plugin_authoring import Client


READ_TOOLS = {
    "get_state", "get_status", "gpu_memory", "list_projects", "list_options", "get_palette",
    "get_texture_shading", "preview_prompt", "suggest_cuts", "get_parts", "render_preview",
}
ACTION_TOOLS = {
    "new_project", "open_project", "set_identity", "create_outfit", "select_outfit", "generate_concept",
    "upload_concept", "generate_tpose", "generate_mesh", "import_mesh", "redecimate_mesh", "set_detail_regions",
    "prop_front_size", "apply_suggested_cuts", "apply_cuts", "undo_cut", "reset_cuts", "texture_model",
    "refine_texture", "rebake_texture", "set_texture_shading", "recolor_hidden_areas", "auto_rig", "apply_rig",
    "set_clips", "smooth_weights", "assign_weights", "detect_parts", "edit_parts", "merge_parts", "split_part",
    "bake_part_clips", "render_icons", "export_bundle", "set_gpu_memory", "free_gpu_memory",
}


def _make_textured_glb(path: Path, color=(180, 120, 90), size: int = 16) -> bytes:
    """Build a minimal valid textured GLB with a 16x16 embedded PNG texture."""
    import struct

    tex_im = Image.new("RGB", (size, size), color)
    buf = io.BytesIO()
    tex_im.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    while len(png_bytes) % 4:
        png_bytes += b"\x00"

    pos = np.array(
        [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype="<f4",
    ).tobytes()
    uv = np.array([[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]], dtype="<f4").tobytes()
    idx = np.array([0, 1, 2, 0], dtype="<u2").tobytes()  # padded to 8 bytes

    off_pos = 0
    off_uv = len(pos)
    off_idx = off_uv + len(uv)
    off_png = off_idx + len(idx)
    bin_blob = pos + uv + idx + png_bytes

    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": off_uv, "byteLength": len(uv)},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": 6},
            {"buffer": 0, "byteOffset": off_png, "byteLength": len(png_bytes)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [-0.5, 0.0, 0.0],
                "max": [0.5, 1.0, 0.0],
            },
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4:
        jbytes += b" "

    total = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(jbytes), 0x4E4F534A)
        + jbytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(glb)
    return glb


def _run_tool(studio, tool, args):
    status, _, job = studio.json("POST", f"/api/lite/tools/{tool}?wait=15", args)
    return status, job


def get(studio, path):
    status, headers, raw = studio.raw("GET", path)
    return status, raw, headers


def test_bug1_recolor_hidden_areas_recolours_0_255_mask(studio):
    studio.reset_workspace("character")
    status, _, state = studio.json("GET", "/api/lite/state")
    assert status == 200, state
    variant = studio.projects_dir / state["project"]["path"] / "variants/default/lowpoly"
    variant.mkdir(parents=True, exist_ok=True)
    final = variant / "textured_mesh.glb"
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], dtype=np.float32)
    positions = np.column_stack((xy, np.zeros(4)))
    mesh = surface_glb(positions, np.array([[0, 1, 2], [0, 2, 3]]), uvs=xy)
    atlas = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 200, 200)).save(atlas, format="PNG")
    model = texture_bake(mesh, atlas.getvalue())
    final.write_bytes(model)
    (variant / "baked_raw.glb").write_bytes(model)
    status, shading = _run_tool(studio, "get_texture_shading", {})
    assert status == 200 and shading["status"] == "succeeded", shading
    assert "tex_cfg" in shading["result"] and "data:image" not in json.dumps(shading["result"])
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[:6, :8] = 255
    # The broker selects the texels from the bake sidecar, where 192 is mirrored and 255 is seen.
    sidecar = np.where(mask == 255, 192, 255).astype(np.uint8)
    Image.fromarray(sidecar).save(variant / "bake_seen.png", format="PNG")
    status, job = _run_tool(studio, "recolor_hidden_areas", {"color": "#3a2f2a", "include_mirrored": True})
    assert status == 200 and job["status"] == "succeeded", job.get("error", job)
    result = job["result"]
    document, body = glb_chunks(final.read_bytes())
    image = document["images"][0]["bufferView"]
    view = document["bufferViews"][image]
    start = view.get("byteOffset", 0)
    with Image.open(io.BytesIO(body[start:start + view["byteLength"]])) as atlas:
        edited = np.asarray(atlas.convert("RGBA"))
    assert result["texels_recoloured"] == result["texels_changed"] == 48, result
    assert tuple(edited[0, 0]) == (0x3A, 0x2F, 0x2A, 255)
    assert tuple(edited[15, 15]) == (200, 200, 200, 255)
    assert np.array_equal(np.all(edited[:, :, :3] == (0x3A, 0x2F, 0x2A), axis=2), mask == 255)
