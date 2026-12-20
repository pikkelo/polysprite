"""Shared HTTP helpers for plugin tests with a stand-in worker."""

from __future__ import annotations

import io
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stand_in_worker import StandInWorker  # noqa: E402
from test_backend_contracts import StudioServer  # noqa: E402


class PluginServer:
    """A sandboxed studio server whose GPU worker is a `StandInWorker`. `prepare(server)` runs before the
    server starts (e.g. to place model files under `server.models_dir`)."""

    def __init__(self, prepare=None, extra_env=None):
        self.worker = StandInWorker()
        env = {"POLYSPRITE_INFER_URL": self.worker.url}
        env.update(extra_env or {})
        try:
            self.server = StudioServer(build_fixtures=False, extra_env=env, prepare=prepare)
        except Exception:
            self.worker.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self.server.close()
        finally:
            self.worker.close()

    # -- HTTP --------------------------------------------------------------------------------------------

    def get(self, path, timeout=120.0):
        st, _, body = self.server.json("GET", path, timeout=timeout)
        return st, body

    def post(self, path, body=None, timeout=300.0, headers=None):
        st, _, out = self.server.json("POST", path, body if body is not None else {}, headers=headers,
                                      timeout=timeout)
        return st, out

    def raw(self, method, path, timeout=120.0):
        st, hdrs, data = self.server.raw(method, path, timeout=timeout)
        return st, hdrs, data

    def ok(self, method, path, body=None):
        st, out = self.post(path, body) if method == "POST" else self.get(path)
        assert st == 200, (method, path, st, out)
        return out

    # -- the app -----------------------------------------------------------------------------------------

    def enable(self, name):
        """Turn a plugin on (CONTRACTS §15: POST /api/lite/plugins/enable {name}). The base exe of the wave
        starts every plugin on and has no such route yet: a 404 there is accepted when the plugin is on."""
        st, out = self.post("/api/lite/plugins/enable", {"name": name})
        if st == 404:
            plugins = self.ok("GET", "/api/lite/plugins")["plugins"]
            assert any(p["name"] == name and p["enabled"] for p in plugins), plugins
            return
        assert st == 200, (st, out)

    def disable(self, name):
        st, out = self.post("/api/lite/plugins/disable", {"name": name})
        assert st == 200, (st, out)
        return out

    def plugin_info(self, name):
        return next(p for p in self.ok("GET", "/api/lite/plugins")["plugins"] if p["name"] == name)

    def new_project(self, kind="character", title=None):
        body = {"kind": kind}
        if title:
            body["title"] = title
        return self.ok("POST", "/api/lite/projects/create", body)

    def project_info(self):
        return self.ok("GET", "/api/lite/project/info")

    def project_dir(self):
        """The open project's folder in the sandbox."""
        info = self.project_info()
        rel = info.get("path") or (info.get("project") or {}).get("path")
        assert rel, info
        return self.server.projects_dir / Path(rel)

    def project_data(self):
        return self.project_info()["doc"]["data"]

    def variant_dir(self, vid="default", owner="lowpoly"):
        d = self.project_dir() / "variants" / vid / owner
        d.mkdir(parents=True, exist_ok=True)
        return d

    def plugin_data_dir(self, name):
        return self.server.data_dir / "plugin-data" / name

    def history(self):
        return self.ok("GET", "/api/lite/history")

    def clean_sandbox(self, *, kind="character", disable_plugins=()):
        """Reset per-test state on a module-scoped PluginServer without restarting the engine."""
        self.worker.reset()
        for name in disable_plugins:
            self.post("/api/lite/plugins/disable", {"name": name})
        self.new_project(kind)
        keep = self.project_info().get("path", "").split("/")[0]
        for child in list(self.server.projects_dir.iterdir()):
            if keep and child.name == keep:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        for folder in (self.server.exports_dir, self.server.data_dir / "plugin-data"):
            if folder.is_dir():
                for child in list(folder.iterdir()):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)


# -- fixtures -------------------------------------------------------------------------------------------

def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def figure_rgba(size=64, rgb=(60, 175, 130)) -> Image.Image:
    img = np.zeros((size, size, 4), np.uint8)
    img[size // 5: size - size // 5, size // 4: size - size // 4] = (*rgb, 255)
    return Image.fromarray(img, "RGBA")


def textured_box_glb(size=64, extents=(0.4, 1.8, 0.3), colors=None, *, face_detail=False) -> bytes:
    """A textured box GLB (POSITION, TEXCOORD_0, indices, an embedded PNG base color) built by hand, so the
    suites need no trimesh. `colors` paints the texture in horizontal bands."""
    hx, hy, hz = (e / 2 for e in extents)
    faces = [  # (normal axis corners) per side: 4 corners, CCW from outside
        [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
        [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)],
        [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)],
        [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)],
        [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)],
        [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
    ]
    pos, uv, idx = [], [], []
    for f, quad in enumerate(faces):
        u0, u1 = (f % 3) / 3, (f % 3 + 1) / 3
        v0, v1 = (f // 3) / 2, (f // 3 + 1) / 2
        base = len(pos)
        if f == 0 and face_detail:
            # The face guess samples the central eye-height band. Give that band a few triangles.
            xs = (0, 0.35, 0.5, 0.65, 1)
            ys = (0, 0.80, 0.845, 0.86, 0.875, 0.90, 1)
            for y in ys:
                for x in xs:
                    pos.append(((2 * x - 1) * hx, (2 * y - 1) * hy, hz))
                    uv.append((x / 3, (1 - y) / 2))
            for y in range(len(ys) - 1):
                for x in range(len(xs) - 1):
                    k = base + y * len(xs) + x
                    idx.extend((k, k + 1, k + len(xs) + 1, k, k + len(xs) + 1, k + len(xs)))
            continue
        pos.extend(quad)
        uv.extend([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    colors = colors or [(190, 48, 72), (60, 120, 200), (230, 200, 90)]
    tex = np.zeros((size, size, 4), np.uint8)
    band = max(1, size // len(colors))
    for i, c in enumerate(colors):
        tex[i * band:(i + 1) * band if i < len(colors) - 1 else size] = (*c, 255)
    png = png_bytes(Image.fromarray(tex, "RGBA"))

    pos_b = np.asarray(pos, "<f4").tobytes()
    uv_b = np.asarray(uv, "<f4").tobytes()
    idx_b = np.asarray(idx, "<u2").tobytes()

    def pad(b, fill=b"\x00"):
        return b + fill * ((4 - len(b) % 4) % 4)

    chunks = [pad(pos_b), pad(uv_b), pad(idx_b), pad(png)]
    offsets, at = [], 0
    for c in chunks:
        offsets.append(at)
        at += len(c)
    bin_chunk = b"".join(chunks)
    p = np.asarray(pos, "f4")
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2,
                                    "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728}],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": p.min(0).tolist(), "max": p.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_b), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(uv_b), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(idx_b), "target": 34963},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(png)},
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
    }
    js = pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(bin_chunk)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(bin_chunk), b"BIN\x00") + bin_chunk)
