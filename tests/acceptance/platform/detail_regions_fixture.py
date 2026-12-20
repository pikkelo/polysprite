"""The pinned caped character geometry and reference density falloff."""

import json
from pathlib import Path
import struct

import numpy as np


def surface_glb(positions, faces, uvs=None):
    pos = positions.astype("<f4", copy=False).tobytes()
    idx = faces.astype("<u4", copy=False).tobytes()
    document = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(pos) + len(idx)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(pos)},
                        {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3",
             "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": faces.size, "type": "SCALAR"},
        ],
    }
    payload = pos + idx
    if uvs is not None:
        texture_coordinates = uvs.astype("<f4", copy=False).tobytes()
        document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = 2
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(payload), "byteLength": len(texture_coordinates)})
        document["accessors"].append({"bufferView": 2, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        payload += texture_coordinates
        document["buffers"][0]["byteLength"] = len(payload)
    return pack_glb(document, payload)


def pack_glb(document, payload):
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    payload += b"\0" * (-len(payload) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(body) + len(payload), len(body), b"JSON")
            + body + struct.pack("<I4s", len(payload), b"BIN\0") + payload)


def glb_chunks(glb):
    length = struct.unpack_from("<I", glb, 12)[0]
    return json.loads(glb[20:20 + length]), glb[28 + length:]


def texture_bake(glb, png):
    document, binary = glb_chunks(glb)
    index = len(document["bufferViews"])
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(png)})
    document["images"] = [{"bufferView": index, "mimeType": "image/png"}]
    document["textures"] = [{"source": 0}]
    document["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    document["meshes"][0]["primitives"][0]["material"] = 0
    document["buffers"][0]["byteLength"] = len(binary) + len(png)
    return pack_glb(document, binary + png)


def front_face_uv_area(glb):
    document, binary = glb_chunks(glb)
    primitive = document["meshes"][0]["primitives"][0]

    def values(accessor, columns):
        info = document["accessors"][accessor]
        view = document["bufferViews"][info["bufferView"]]
        dtype = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[info["componentType"]])
        offset = view.get("byteOffset", 0) + info.get("byteOffset", 0)
        return np.ndarray((info["count"], columns), dtype=dtype, buffer=binary, offset=offset,
                          strides=(view.get("byteStride", columns * dtype.itemsize), dtype.itemsize))

    positions = values(primitive["attributes"]["POSITION"], 3)
    uvs = values(primitive["attributes"]["TEXCOORD_0"], 2).astype(np.float64)
    faces = values(primitive["indices"], 1).reshape(-1, 3)
    centers = positions[faces].mean(axis=1)
    front = (centers[:, 1] >= 1.48) & (centers[:, 1] <= 1.72) & (centers[:, 2] > 0.14) & (np.abs(centers[:, 0]) <= 0.14)
    assert front.any()
    u0, u1, u2 = (uvs[faces[front, index]] for index in range(3))
    return float(0.5 * np.abs((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1])
                              - (u2[:, 0] - u0[:, 0]) * (u1[:, 1] - u0[:, 1])).sum())


def _make_box_grid(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, nx=6, ny=6, nz=6):
    verts: list[list[float]] = []
    tris: list[list[int]] = []

    def add_grid(u_vals, v_vals, fn, flip=False):
        base = len(verts)
        nu, nv = len(u_vals), len(v_vals)
        for u in u_vals:
            for v in v_vals:
                verts.append(fn(float(u), float(v)))
        for i in range(nu - 1):
            for j in range(nv - 1):
                a_i = base + i * nv + j
                b_i = a_i + 1
                c_i = base + (i + 1) * nv + j
                d_i = c_i + 1
                if flip:
                    tris.extend([[a_i, b_i, d_i], [a_i, d_i, c_i]])
                else:
                    tris.extend([[a_i, d_i, b_i], [a_i, c_i, d_i]])

    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    zs = np.linspace(z0, z1, nz)
    add_grid(xs, ys, lambda x, y: [x, y, z1], flip=False)
    add_grid(xs, ys, lambda x, y: [x, y, z0], flip=True)
    add_grid(zs, ys, lambda z, y: [x1, y, z], flip=True)
    add_grid(zs, ys, lambda z, y: [x0, y, z], flip=False)
    add_grid(xs, zs, lambda x, z: [x, y1, z], flip=True)
    add_grid(xs, zs, lambda x, z: [x, y0, z], flip=False)
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.uint32)


def _build_caped_character_glb(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 1.80 m humanoid ('Golden Knight') with a heavy rear cape, A-pose hands, and boots."""
    parts = [
        ("head", _make_box_grid(-0.13, 0.13, 1.48, 1.80, -0.12, 0.16, 8, 8, 8)),
        ("torso", _make_box_grid(-0.19, 0.19, 0.86, 1.48, -0.10, 0.13, 8, 10, 6)),
        ("arm_l", _make_box_grid(0.19, 0.45, 1.12, 1.42, -0.05, 0.07, 7, 5, 4)),
        ("arm_r", _make_box_grid(-0.45, -0.19, 1.12, 1.42, -0.05, 0.07, 7, 5, 4)),
        ("hand_l", _make_box_grid(0.45, 0.62, 1.00, 1.16, -0.02, 0.10, 6, 5, 5)),
        ("hand_r", _make_box_grid(-0.62, -0.45, 1.00, 1.16, -0.02, 0.10, 6, 5, 5)),
        ("leg_l", _make_box_grid(0.08, 0.24, 0.16, 0.86, -0.07, 0.09, 5, 10, 5)),
        ("leg_r", _make_box_grid(-0.24, -0.08, 0.16, 0.86, -0.07, 0.09, 5, 10, 5)),
        ("foot_l", _make_box_grid(0.08, 0.25, 0.00, 0.16, -0.08, 0.21, 5, 5, 7)),
        ("foot_r", _make_box_grid(-0.25, -0.08, 0.00, 0.16, -0.08, 0.21, 5, 5, 7)),
        ("cape", _make_box_grid(-0.46, 0.46, 0.04, 1.46, -0.48, -0.13, 10, 14, 4)),
    ]
    v_all, f_all, tags = [], [], []
    off = 0
    for tag, (v, f) in parts:
        v_all.append(v)
        f_all.append(f + off)
        tags.extend([tag] * len(f))
        off += len(v)
    pos = np.concatenate(v_all, axis=0)
    faces = np.concatenate(f_all, axis=0)
    glb = surface_glb(pos, faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(glb)
    return pos, faces, np.asarray(tags)


def _eval_texel_face_weights_py(pos: np.ndarray, faces: np.ndarray, stamps: list[list[float]]) -> np.ndarray:
    """Exact pure-Python mirror of `detail_texel.rs::texel_face_weights` (`(1 - d^2/r^2)^2` falloff)."""
    nv = len(pos)
    lg = np.zeros(nv, dtype=np.float64)
    p64 = pos.astype(np.float64)
    by_stroke: dict[int, list[list[float]]] = {}
    for s in stamps:
        by_stroke.setdefault(int(s[5]), []).append(s)
    for sid in sorted(by_stroke):
        scratch = np.zeros(nv, dtype=np.float64)
        for sx, sy, sz, r, strength, _ in by_stroke[sid]:
            r2 = float(r) * float(r)
            d2 = (p64[:, 0] - sx) ** 2 + (p64[:, 1] - sy) ** 2 + (p64[:, 2] - sz) ** 2
            hit = d2 < r2
            if np.any(hit):
                t = np.clip(1.0 - d2[hit] / r2, 0.0, 1.0)
                f = (t * t) * float(strength)
                cur = scratch[hit]
                scratch[hit] = np.where(np.abs(f) > np.abs(cur), f, cur)
        lg += scratch
    lg = np.clip(lg, -3.0, 3.0)
    f_lg = (lg[faces[:, 0]] + lg[faces[:, 1]] + lg[faces[:, 2]]) / 3.0
    return np.exp2(f_lg).astype(np.float32)
