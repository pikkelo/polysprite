"""Pinned two-part skinned GLB, colored atlas, and parts document."""

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


FACE_COLORS = {
    "front": (0xE0, 0x20, 0x20),   # +Z (tile 0: u in 0.00..0.25, v in 0.0..0.5)
    "back": (0x20, 0x40, 0xE0),    # -Z (tile 1: u in 0.25..0.50, v in 0.0..0.5)
    "left": (0x20, 0xC0, 0x40),    # +X (tile 2: u in 0.50..0.75, v in 0.0..0.5)
    "right": (0xE0, 0xC0, 0x20),   # -X (tile 3: u in 0.75..1.00, v in 0.0..0.5)
    "top": (0x20, 0xD0, 0xE0),     # +Y (tile 4: u in 0.00..0.25, v in 0.5..1.0)
    "under": (0x90, 0x30, 0xD0),   # -Y (tile 5: u in 0.25..0.50, v in 0.5..1.0)
    "cap": (0xF0, 0x80, 0x20),     # second part p1 (tile 6: u in 0.50..0.75, v in 0.5..1.0)
}


def _build_two_part_skinned_glb(
    path: Path,
    *,
    with_skin: bool = True,
    gradient_tex: bool = False,
) -> bytes:
    """Build a valid textured GLB with two disconnected axis-aligned boxes:
    - Part 0 (body): [-0.5, 0.5] x [0.0, 1.0] x [-0.5, 0.5]
    - Part 1 (cap):  [-0.2, 0.2] x [1.2, 1.5] x [-0.2, 0.2]
    Each face maps to a distinct colour tile in a 64x64 PNG atlas (or a >256-colour gradient when
    `gradient_tex=True`). Optionally embeds a 3-joint skin (`Hips`, `Spine`, `Head`).
    """
    atlas = np.full((64, 64, 4), (128, 128, 128, 255), dtype=np.uint8)
    if gradient_tex:
        ys, xs = np.mgrid[0:64, 0:64]
        atlas[..., 0] = (xs * 4).clip(0, 255).astype(np.uint8)
        atlas[..., 1] = (ys * 4).clip(0, 255).astype(np.uint8)
        atlas[..., 2] = ((xs + ys) * 2).clip(0, 255).astype(np.uint8)
    else:
        tiles = [
            (0, 0, FACE_COLORS["front"]),
            (16, 0, FACE_COLORS["back"]),
            (32, 0, FACE_COLORS["left"]),
            (48, 0, FACE_COLORS["right"]),
            (0, 32, FACE_COLORS["top"]),
            (16, 32, FACE_COLORS["under"]),
            (32, 32, FACE_COLORS["cap"]),
            (48, 32, FACE_COLORS["cap"]),
        ]
        for x0, y0, rgb in tiles:
            atlas[y0 : y0 + 32, x0 : x0 + 16, :3] = rgb

    png_buf = io.BytesIO()
    Image.fromarray(atlas, "RGBA").save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    while len(png_bytes) % 4:
        png_bytes += b"\x00"

    pos_list: list[list[float]] = []
    uv_list: list[list[float]] = []
    idx_list: list[int] = []

    def add_quad(v0, v1, v2, v3, tx0: float, ty0: float, tx1: float, ty1: float):
        base = len(pos_list)
        pos_list.extend([v0, v1, v2, v3])
        uv_list.extend([[tx0, ty1], [tx1, ty1], [tx1, ty0], [tx0, ty0]])
        idx_list.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_box(x0, x1, y0, y1, z0, z1, tile_map):
        # Front +Z (normal +Z)
        add_quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], *tile_map["front"])
        # Back -Z (normal -Z)
        add_quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], *tile_map["back"])
        # Left +X (normal +X)
        add_quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], *tile_map["left"])
        # Right -X (normal -X)
        add_quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], *tile_map["right"])
        # Top +Y (normal +Y)
        add_quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], *tile_map["top"])
        # Under -Y (normal -Y)
        add_quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], *tile_map["under"])

    body_tiles = {
        "front": (0.02, 0.02, 0.23, 0.48),
        "back": (0.27, 0.02, 0.48, 0.48),
        "left": (0.52, 0.02, 0.73, 0.48),
        "right": (0.77, 0.02, 0.98, 0.48),
        "top": (0.02, 0.52, 0.23, 0.98),
        "under": (0.27, 0.52, 0.48, 0.98),
    }
    add_box(-0.5, 0.5, 0.0, 1.0, -0.5, 0.5, body_tiles)

    cap_side = (0.52, 0.52, 0.73, 0.98)
    cap_top_bot = (0.77, 0.52, 0.98, 0.98)
    cap_tiles = {k: (cap_top_bot if k in ("top", "under") else cap_side) for k in body_tiles}
    add_box(-0.2, 0.2, 1.2, 1.5, -0.2, 0.2, cap_tiles)

    pos_arr = np.asarray(pos_list, dtype="<f4")
    uv_arr = np.asarray(uv_list, dtype="<f4")
    idx_arr = np.asarray(idx_list, dtype="<u2")
    n_verts = len(pos_arr)
    n_idx = len(idx_arr)

    pos_b = pos_arr.tobytes()
    uv_b = uv_arr.tobytes()
    idx_b = idx_arr.tobytes()
    while len(idx_b) % 4:
        idx_b += b"\x00"

    chunks = [pos_b, uv_b, idx_b]
    bviews = []
    accessors = []

    def push_bv(raw: bytes, byte_len: int | None = None) -> int:
        off = sum(len(c) for c in chunks[:-1]) if False else 0
        return off

    offsets = []
    cur_off = 0
    for c in chunks:
        offsets.append(cur_off)
        cur_off += len(c)

    bviews = [
        {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_b)},
        {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(uv_b)},
        {"buffer": 0, "byteOffset": offsets[2], "byteLength": n_idx * 2},
    ]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": n_verts,
            "type": "VEC3",
            "min": pos_arr.min(axis=0).astype(float).tolist(),
            "max": pos_arr.max(axis=0).astype(float).tolist(),
        },
        {"bufferView": 1, "componentType": 5126, "count": n_verts, "type": "VEC2"},
        {"bufferView": 2, "componentType": 5123, "count": n_idx, "type": "SCALAR"},
    ]
    attrs = {"POSITION": 0, "TEXCOORD_0": 1}

    nodes = [{"name": "MeshRoot", "mesh": 0}]
    skins = None
    if with_skin:
        joints_0 = np.zeros((n_verts, 4), dtype="<u2")
        weights_0 = np.zeros((n_verts, 4), dtype="<f4")
        weights_0[:, 0] = 1.0  # bound to joint 0 at rest with identity skinning
        jb = joints_0.tobytes()
        wb = weights_0.tobytes()
        # Joint world positions: Hips (0, 0.1, 0), Spine (0, 0.7, 0), Head (0, 1.35, 0)
        ibm = np.zeros((3, 4, 4), dtype="<f4")
        for ji, jpos in enumerate([(0.0, 0.1, 0.0), (0.0, 0.7, 0.0), (0.0, 1.35, 0.0)]):
            m = np.eye(4, dtype="<f4")
            m[0, 3], m[1, 3], m[2, 3] = -jpos[0], -jpos[1], -jpos[2]
            ibm[ji] = m.T  # glTF column-major
        ibmb = ibm.tobytes()

        for extra_b in (jb, wb, ibmb):
            bviews.append({"buffer": 0, "byteOffset": cur_off, "byteLength": len(extra_b)})
            chunks.append(extra_b)
            cur_off += len(extra_b)

        accessors.extend(
            [
                {"bufferView": 3, "componentType": 5123, "count": n_verts, "type": "VEC4"},
                {"bufferView": 4, "componentType": 5126, "count": n_verts, "type": "VEC4"},
                {"bufferView": 5, "componentType": 5126, "count": 3, "type": "MAT4"},
            ]
        )
        attrs["JOINTS_0"] = 3
        attrs["WEIGHTS_0"] = 4
        nodes = [
            {"name": "MeshRoot", "mesh": 0, "skin": 0},
            {"name": "mixamorig:Hips", "translation": [0.0, 0.1, 0.0], "children": [2]},
            {"name": "mixamorig:Spine", "translation": [0.0, 0.6, 0.0], "children": [3]},
            {"name": "mixamorig:Head", "translation": [0.0, 0.65, 0.0]},
        ]
        skins = [{"joints": [1, 2, 3], "inverseBindMatrices": 5}]

    png_bv_idx = len(bviews)
    bviews.append({"buffer": 0, "byteOffset": cur_off, "byteLength": len(png_buf.getvalue())})
    chunks.append(png_bytes)
    bin_blob = b"".join(chunks)

    gltf: dict = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": bviews,
        "accessors": accessors,
        "images": [{"bufferView": png_bv_idx, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 2, "material": 0}]}],
        "nodes": nodes,
        "scenes": [{"nodes": [0, 1] if with_skin else [0]}],
        "scene": 0,
    }
    if skins is not None:
        gltf["skins"] = skins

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


def _write_parts_doc(odir: Path) -> None:
    doc = {
        "version": 1,
        "mesh_sig": {"verts": 48, "faces": 24, "components": 2, "bbox": [[-0.5, 0.0, -0.5], [0.5, 1.5, 0.5]]},
        "parts": [
            {
                "id": "p0",
                "name": "Body",
                "role": "root",
                "parent": None,
                "pivot": [0.0, 0.0, 0.0],
                "axis": [0.0, 1.0, 0.0],
                "axis_preset": "yaw",
                "limits": {"min": 0.0, "max": 0.0, "rpm": 30.0},
                "chain": 1,
                "anchors": [[0.0, 0.5, 0.0]],
                "stats": {
                    "faces": 12,
                    "verts": 24,
                    "components": 1,
                    "bbox": [[-0.5, 0.0, -0.5], [0.5, 1.0, 0.5]],
                    "center": [0.0, 0.5, 0.0],
                },
            },
            {
                "id": "p1",
                "name": "Lid",
                "role": "lid",
                "parent": "p0",
                "pivot": [0.0, 1.2, -0.2],
                "axis": [1.0, 0.0, 0.0],
                "axis_preset": "hinge_auto",
                "limits": {"min": 0.0, "max": 105.0, "rpm": 0.0},
                "chain": 1,
                "anchors": [[0.0, 1.35, 0.0]],
                "stats": {
                    "faces": 12,
                    "verts": 24,
                    "components": 1,
                    "bbox": [[-0.2, 1.2, -0.2], [0.2, 1.5, 0.2]],
                    "center": [0.0, 1.35, 0.0],
                },
            },
        ],
        "root": "p0",
        "clips": ["idle", "open_close"],
        "toon": True,
        "export_mode": "skinned",
    }
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "parts.json").write_text(json.dumps(doc), encoding="utf-8")
