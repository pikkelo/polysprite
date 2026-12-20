"""A stand-in for the GPU worker (`polysprite.exe --infer-worker`), for CPU tests of the Generate routes.

The engine reaches it through `POLYSPRITE_INFER_URL`. It answers the worker's HTTP API at once and without
models: each generate request takes the next answer a test queued for that endpoint (an image to write, a
mesh to write, "stopped", or an error), else the next answer of a loaded recording, else a default. Every
request body is kept, so a test can check what the engine asked for.

    worker = StandInWorker()                        # listens on 127.0.0.1:<free port>
    worker.queue("/anima/generate", image=img)      # writes img to the request's out_path
    worker.queue("/anima/generate", interrupted=True)
    worker.queue("/hy3d/generate", glb=glb_bytes, latents=None)
    ... drive the studio server ...
    worker.requests("/anima/generate")              # the bodies the engine sent
    worker.inputs("/anima/generate")                # the input files they named ({key: bytes}), as sent
    worker.queue("/anima/generate", delay=1.0)      # answers after a second (to overlap two steps)
    worker.timings("/anima/generate")               # (arrived, answered) per request, time.monotonic()

Recorded real worker outputs (tests/fixtures/worker_recordings/<kind>/, made by
`gpu_golden_path.py --record`) replay the GPU steps on the CPU:

    worker = StandInWorker(recording=Recording(path))  # each call gets the next recorded answer
    ... run the pipeline ...
    worker.recording.left()                            # recorded calls the engine didn't make

Recording: `RecordingProxy(upstream_url, Recorder(out_dir, redact))` sits between the engine and a real
worker, passes everything through, and saves each generate call: the request (paths redacted), the
answer, and the files the worker wrote. Images larger than `max_side` are stored downscaled (replay
scales them back to the size the worker wrote); other files (meshes, latents) are stored xz-compressed.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import lzma
import os
import re
import shutil
import socket
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from sandbox_ports import allowed_port, candidate_ports

GENERATE_ENDPOINTS = ("/anima/generate", "/anima/alpha", "/hy3d/generate")
ONNX_ENDPOINTS = ("/onnx/run", "/onnx/generate")
LLM_ENDPOINTS = ("/llm/generate", "/llm/load")
# Every worker endpoint the studio calls (src-tauri/src/studio/*.rs, `post_json("/...")`).
WORKER_ENDPOINTS = (GENERATE_ENDPOINTS + ("/hy3d/remesh", "/anima/mvpaint", "/paint/hunyuan", "/rig/generate")
                    + ONNX_ENDPOINTS + LLM_ENDPOINTS)
PAINT_ENDPOINTS = ("/anima/mvpaint", "/paint/hunyuan")

RECORDING_FORMAT = 1
MAX_SIDE = 512  # recorded images are stored at most this large (long side)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
SIZE_KEYS = ("width", "height", "res", "out_res")


def one_figure(size=(1024, 1024)) -> Image.Image:
    """An opaque sheet with one dark figure on white: what a clean T-pose looks like to the figure guard."""
    w, h = size
    img = Image.new("RGB", size, (255, 255, 255))
    _figure(img, w // 2, h // 2, h)
    return img


def two_figures(size=(1024, 1024)) -> Image.Image:
    """An opaque sheet with two figures side by side: a T-pose that gets the extra-figure warning."""
    w, h = size
    img = Image.new("RGB", size, (255, 255, 255))
    _figure(img, w // 4, h // 2, h)
    _figure(img, 3 * w // 4, h // 2, h)
    return img


def painted_view(size: int, index: int) -> Image.Image:
    """A stand-in painted view: a gradient with its own hue per view, so a baked texture isn't one colour."""
    import numpy as np

    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / max(1, size - 1)
    hue = (index * 53) % 255
    rgb = np.stack([x * 200 + 30, y * 200 + 30, np.full_like(x, hue)], axis=-1)
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"), "RGB")


def _figure(img: Image.Image, cx: int, cy: int, sheet_h: int) -> None:
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    fh = int(sheet_h * 0.7)
    fw = max(8, fh // 5)
    top = cy - fh // 2
    d.rectangle([cx - fw // 2, top, cx + fw // 2, top + fh], fill=(60, 40, 90))
    d.ellipse([cx - fw // 2, top - fw, cx + fw // 2, top], fill=(60, 40, 90))


# ---------------------------------------------------------------------------------------------
# HTTP plumbing shared by the stand-in and the recording proxy


def _handler(outer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:  # quiet
            pass

        def _send(self, code: int, body, ctype: str = "application/json") -> None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._send(*outer._get(self.path))

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            self._send(*outer._post(self.path, raw))

    return Handler


class _ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self) -> None:
        flag = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if flag is not None:
            self.socket.setsockopt(socket.SOL_SOCKET, flag, 1)
        super().server_bind()


class _Server:
    def _serve(self) -> None:
        handler = _handler(self)
        for candidate in candidate_ports():
            try:
                server = _ExclusiveHTTPServer(("127.0.0.1", candidate), handler)
            except OSError:
                continue
            if allowed_port(server.server_address[1], candidate):
                self._server = server
                break
            server.server_close()
        else:
            raise RuntimeError("No free TCP port for the stand-in in the test allocation")
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _json_body(raw: bytes) -> dict:
    try:
        return json.loads(raw) if raw else {}
    except ValueError:
        return {"_raw": raw.decode("utf-8", "replace")}


# ---------------------------------------------------------------------------------------------
# the stand-in


def _read_pb_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("truncated protobuf varint")


def _iter_pb_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_pb_varint(buf, pos)
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            v, pos = _read_pb_varint(buf, pos)
            yield fnum, wtype, v
        elif wtype == 1:
            yield fnum, wtype, buf[pos : pos + 8]
            pos += 8
        elif wtype == 2:
            ln, pos = _read_pb_varint(buf, pos)
            yield fnum, wtype, buf[pos : pos + ln]
            pos += ln
        elif wtype == 5:
            yield fnum, wtype, buf[pos : pos + 4]
            pos += 4
        else:
            break


def _parse_onnx_table(raw: bytes):
    """Extract float32 `table` initializer (shape `[R, V]`) from a synthetic opset-13 ONNX model."""
    import numpy as np

    graph_bytes = None
    for fnum, wtype, val in _iter_pb_fields(raw):
        if fnum == 7 and wtype == 2:
            graph_bytes = val
            break
    if not graph_bytes:
        return None
    for fnum, wtype, val in _iter_pb_fields(graph_bytes):
        if fnum != 5 or wtype != 2:
            continue
        dims: list[int] = []
        dtype = 0
        name = ""
        raw_data = b""
        for tf, tw, tv in _iter_pb_fields(val):
            if tf == 1 and tw == 0:
                dims.append(int(tv))
            elif tf == 1 and tw == 2:
                p = 0
                while p < len(tv):
                    d, p = _read_pb_varint(tv, p)
                    dims.append(int(d))
            elif tf == 2 and tw == 0:
                dtype = int(tv)
            elif tf == 8 and tw == 2:
                name = tv.decode("utf-8", "replace")
            elif tf == 9 and tw == 2:
                raw_data = tv
        if name == "table" and dtype == 1 and len(dims) == 2 and raw_data:
            return np.frombuffer(raw_data, dtype="<f4").reshape(dims[0], dims[1]).copy()
    return None


class StandInWorker(_Server):
    def __init__(
        self,
        recording: "Recording | None" = None,
        *,
        models_dir: str | os.PathLike | None = None,
        plugin_models_dir: str | os.PathLike | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._answers: dict[str, deque] = defaultdict(deque)
        self._requests: dict[str, list] = defaultdict(list)
        self._times: dict[str, list] = defaultdict(list)
        self._inputs: dict[str, list] = defaultdict(list)
        self.unknown: list[str] = []
        self.default_image = one_figure
        self.default_glb: bytes | None = None
        self.llm_reply = lambda body: '{"done": "OK."}'
        self.recording = recording
        self.models_dir: Path | None = Path(models_dir) if models_dir else None
        self.plugin_models_dir: Path | None = Path(plugin_models_dir) if plugin_models_dir else None
        self._serve()

    # -- what tests use -------------------------------------------------------------------------------------

    def queue(self, endpoint: str, **answer) -> None:
        """The next request to `endpoint` gets this answer: `image=` (anima), `glb=` / `latents=` (hy3d),
        `carved=` (remesh), `text=` (llm), `interrupted=True`, or `error="..."` (a 500); `delay=` seconds to wait before
        answering. Unqueued `/llm/generate` requests get `llm_reply(body)`."""
        assert endpoint in WORKER_ENDPOINTS, endpoint
        with self._lock:
            self._answers[endpoint].append(answer)

    def requests(self, endpoint: str) -> list[dict]:
        with self._lock:
            return list(self._requests[endpoint])

    def inputs(self, endpoint: str) -> list[dict[str, bytes]]:
        """Per request to `endpoint`, the files its inputs named (init image, noise mask, latent data),
        read when it arrived: the engine deletes them once the worker answers."""
        with self._lock:
            return list(self._inputs[endpoint])

    def timings(self, endpoint: str) -> list[tuple[float, float]]:
        """(arrived, answered) of each request to `endpoint`, in time.monotonic() seconds."""
        with self._lock:
            return list(self._times[endpoint])

    def reset(self) -> None:
        with self._lock:
            self._answers.clear()
            self._requests.clear()
            self._times.clear()
            self._inputs.clear()
            self.unknown.clear()

    # -- internals ------------------------------------------------------------------------------------------

    def _get(self, path: str):
        if path == "/health":
            return 200, {"ok": True, "backend": "stand-in", "devices": [], "sd_loaded": False}
        if path == "/progress":
            return 200, {"running": False, "active": False, "stage": "", "detail": "",
                         "step": 0, "total": 0, "fraction": 0.0, "elapsed": 0.0}
        if path == "/progress/preview":
            return 200, {"step": 0, "image_b64": None}
        self._note_unknown("GET " + path)
        return 404, {"ok": False, "error": f"stand-in worker has no GET {path}"}

    def _post(self, path: str, raw: bytes):
        body = _json_body(raw)
        if path in ("/cancel", "/unload"):
            t0 = time.monotonic()
            with self._lock:
                self._requests[path].append(body)
                self._times[path].append((t0, time.monotonic()))
            return 200, {"ok": True, "freed": []}
        if path not in WORKER_ENDPOINTS:
            self._note_unknown("POST " + path)
            return 404, {"ok": False, "error": f"stand-in worker has no POST {path}"}
        return self._answer(path, body)

    def _note_unknown(self, what: str) -> None:
        with self._lock:
            self.unknown.append(what)

    def _answer(self, endpoint: str, body: dict) -> tuple[int, dict]:
        t0 = time.monotonic()
        try:
            return self._answer_inner(endpoint, body)
        finally:
            with self._lock:
                self._times[endpoint].append((t0, time.monotonic()))

    def _answer_inner(self, endpoint: str, body: dict) -> tuple[int, dict]:
        files = {k: Path(v).read_bytes() for k, v in body.items()
                 if (k.endswith("_path") or k == "latent_bin") and k != "out_path"
                 and isinstance(v, str) and Path(v).is_file()}
        # SnapRef references come as ref_slots: [{image_path, ...}]; each is kept as "ref_slots.<i>.image_path".
        for i, slot in enumerate(body.get("ref_slots") or []):
            path = slot.get("image_path") if isinstance(slot, dict) else None
            if isinstance(path, str) and Path(path).is_file():
                files[f"ref_slots.{i}.image_path"] = Path(path).read_bytes()
        with self._lock:
            self._requests[endpoint].append(body)
            self._inputs[endpoint].append(files)
            answer = self._answers[endpoint].popleft() if self._answers[endpoint] else None
        if answer and answer.get("delay"):
            time.sleep(float(answer["delay"]))
        if answer is None and self.recording is not None:
            return self.recording.answer(endpoint, body)
        answer = answer or {}
        if answer.get("error"):
            return 500, {"ok": False, "error": answer["error"]}
        if answer.get("interrupted"):
            return 200, {"ok": True, "interrupted": True, "elapsed_s": 0.0}
        if endpoint == "/rig/generate":
            import sys
            root = Path(__file__).resolve().parents[2]
            sys.path[:0] = [str(root / "tests"), str(root / "app")]
            from rig_fixture import worker_reply
            return 200, worker_reply(body)
        if endpoint in ("/anima/generate", "/anima/alpha"):
            img = answer.get("image")
            if img is None:
                img = self.default_image((int(body.get("width", 1024)), int(body.get("height", 1024))))
            out = Path(body["out_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out, format="PNG")
            return 200, {"ok": True, "width": img.width, "height": img.height,
                         "channels": len(img.getbands()), "elapsed_s": 0.0}
        if endpoint in ONNX_ENDPOINTS:
            return self._answer_onnx(endpoint, body, answer)
        if endpoint == "/llm/load":
            return 200, {"ok": True, "elapsed_s": 0.0}
        if endpoint == "/llm/generate":
            text = answer.get("text")
            if text is None:
                text = self.llm_reply(body)
            return 200, {"ok": True, "text": text, "prompt_tokens": len(body.get("prompt", "")) // 4,
                         "reused_tokens": 0, "generated_tokens": max(1, len(text) // 4), "finished": True,
                         "load_s": 0.0, "elapsed_s": 0.0}
        if endpoint in PAINT_ENDPOINTS:
            size = int(body.get("out_res") or body.get("res") or 512)
            for i, p in enumerate(body.get("out_paths") or []):
                Path(p).parent.mkdir(parents=True, exist_ok=True)
                painted_view(size, i).save(p, format="PNG")
            return 200, {"ok": True, "res": size, "elapsed_s": 0.0}
        # /hy3d/generate, /hy3d/remesh
        glb = answer.get("glb", self.default_glb)
        if glb is None:
            return 500, {"ok": False, "error": "stand-in worker: no mesh queued and no default_glb"}
        Path(body["out_glb"]).write_bytes(glb)
        latents = answer.get("latents")
        if latents is not None and body.get("out_latent_bin"):
            Path(body["out_latent_bin"]).write_bytes(latents)
        result = {"ok": True, "elapsed_s": 0.0}
        if endpoint == "/hy3d/remesh" and "carved" in answer:
            result["carved"] = answer["carved"]
        return 200, result

    def _resolve_onnx_path(self, model_path: str) -> Path:
        s = str(model_path or "").strip()
        if s.startswith("@models/plugins/"):
            rel = s[len("@models/plugins/") :]
            if self.plugin_models_dir is not None:
                return self.plugin_models_dir / Path(rel)
            env_pm = os.environ.get("POLYSPRITE_PLUGIN_MODELS_DIR", "").strip()
            if env_pm:
                return Path(env_pm) / Path(rel)
            if self.models_dir is not None:
                return self.models_dir / "plugins" / Path(rel)
            env_mr = os.environ.get("POLYSPRITE_MODELS_ROOT", "").strip()
            if env_mr:
                return Path(env_mr) / "plugins" / Path(rel)
            return Path(rel)
        if s.startswith("@models/"):
            rel = s[len("@models/") :]
            if self.models_dir is not None:
                return self.models_dir / Path(rel)
            env_mr = os.environ.get("POLYSPRITE_MODELS_ROOT", "").strip()
            if env_mr:
                return Path(env_mr) / Path(rel)
            return Path(rel)
        return Path(s)

    def _answer_onnx(self, endpoint: str, body: dict, answer: dict) -> tuple[int, dict]:
        import numpy as np

        if "response" in answer:
            return 200, answer["response"]
        model_path = str(body.get("model_path") or "")
        p = self._resolve_onnx_path(model_path)
        if not p.is_file():
            return 400, {"ok": False, "error": f"stand-in worker: ONNX model not found: {model_path} ({p})"}
        table = _parse_onnx_table(p.read_bytes())
        if table is None:
            return 400, {"ok": False, "error": f"stand-in worker: unsupported ONNX model: {model_path}"}

        if endpoint == "/onnx/run":
            inputs = body.get("inputs") or {}
            in_spec = inputs.get("input_ids")
            if not isinstance(in_spec, dict):
                return 400, {"ok": False, "error": "Missing 'input_ids' tensor"}
            shape = tuple(int(d) for d in (in_spec.get("shape") or ()))
            raw = base64.b64decode(str(in_spec.get("data_b64") or ""))
            ids = np.frombuffer(raw, dtype="<i8").reshape(shape)
            last_tok = int(ids.reshape(-1)[-1]) if ids.size else 0
            row = table[last_tok % table.shape[0]].reshape(1, 1, table.shape[1]).astype("<f4")
            return 200, {
                "outputs": {
                    "logits": {
                        "dtype": "float32",
                        "shape": [1, 1, int(table.shape[1])],
                        "data_b64": base64.b64encode(row.tobytes()).decode("ascii"),
                    }
                }
            }

        # /onnx/generate
        seq = [int(t) for t in (body.get("prompt_ids") or [])]
        eos_ids = {int(t) for t in (body.get("eos_token_ids") or [])}
        max_tokens = max(1, int(body.get("max_tokens") or 64))
        temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.75)
        top_p = float(body.get("top_p") if body.get("top_p") is not None else 0.9)
        rep_penalty = float(body.get("rep_penalty") if body.get("rep_penalty") is not None else 1.0)
        seed = int(body.get("seed") if body.get("seed") is not None else -1)
        rng = np.random.default_rng(seed if seed >= 0 else 42)
        generated: list[int] = []
        num_rows, vocab = table.shape
        for _ in range(max_tokens):
            last_tok = seq[-1] % num_rows if seq else 0
            logits = table[last_tok].astype(np.float64).copy()
            if rep_penalty > 1.0:
                for seen in set(seq):
                    if 0 <= seen < vocab:
                        logits[seen] = logits[seen] / rep_penalty if logits[seen] > 0 else logits[seen] * rep_penalty
            if temperature <= 1e-6:
                nxt = int(np.argmax(logits))
            else:
                scaled = logits / temperature
                scaled -= float(np.max(scaled))
                probs = np.exp(scaled)
                probs /= float(np.sum(probs))
                order = np.argsort(-probs)
                cdf = np.cumsum(probs[order])
                keep = int(np.searchsorted(cdf, min(1.0, max(1e-6, top_p)))) + 1
                top_idx = order[:keep]
                top_probs = probs[top_idx]
                top_probs /= float(np.sum(top_probs))
                nxt = int(rng.choice(top_idx, p=top_probs))
            if nxt in eos_ids:
                break
            generated.append(nxt)
            seq.append(nxt)
        return 200, {"token_ids": generated, "steps": len(generated), "interrupted": False}


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------
# recording


def path_values(value, at=()):
    """(json path, string) for every string in a request that looks like an absolute file path."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from path_values(v, at + (k,))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from path_values(v, at + (i,))
    elif isinstance(value, str) and (re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith("/")):
        yield at, value


def get_at(value, at):
    for k in at:
        try:
            value = value[k]
        except (KeyError, IndexError, TypeError):
            return None
    return value


class Redactor:
    """Replaces machine folders in recorded values with placeholders (`<sandbox>/data/...`), so a recording
    holds no user name or local path and replays anywhere."""

    def __init__(self, places: dict[str, str | os.PathLike]):
        rows = []
        for name, p in places.items():
            if p:
                s = str(Path(p)).replace("\\", "/").removeprefix("//?/").rstrip("/")
                rows.append((s.lower(), s, name))
        self.rows = sorted(rows, key=lambda r: -len(r[0]))

    def __call__(self, value):
        if isinstance(value, dict):
            return {k: self(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self(v) for v in value]
        if isinstance(value, str):
            s = value.replace("\\", "/").removeprefix("//?/")
            low = s.lower()
            for key, _, name in self.rows:
                if low == key or low.startswith(key + "/"):
                    return name + s[len(key):]
            return value
        return value


def store_file(src: Path, dest_dir: Path, stem: str, max_side: int = MAX_SIDE) -> dict:
    """Copy one worker output into the recording; returns how to put it back."""
    suffix = src.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        with Image.open(src) as im:
            im.load()
            info = {"kind": "image", "size": list(im.size), "mode": im.mode}
            if im.mode in ("RGB", "RGBA", "L", "LA"):
                if max(im.size) > max_side:
                    scale = max_side / max(im.size)
                    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                                   Image.LANCZOS)
                    info["scaled"] = True
                name = stem + ".png"
                im.save(dest_dir / name, format="PNG")
                info["file"] = name
                return info
    name = stem + suffix + ".xz"
    data = src.read_bytes()
    (dest_dir / name).write_bytes(lzma.compress(data, preset=6))
    return {"kind": "file", "file": name, "bytes": len(data)}


def restore_file(info: dict, rec_dir: Path, dest: Path, scale: tuple[float, float] = (1.0, 1.0)) -> None:
    """Write a recorded output to `dest`, at the size the worker wrote it (times `scale`)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = rec_dir / info["file"]
    if info["kind"] == "image" and src.suffix == ".png":
        with Image.open(src) as im:
            im.load()
            w, h = info["size"]
            size = (max(1, round(w * scale[0])), max(1, round(h * scale[1])))
            if im.mode != info["mode"]:
                im = im.convert(info["mode"])
            if im.size != size:
                im = im.resize(size, Image.BICUBIC)
            fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}.get(dest.suffix.lower(), "PNG")
            im.save(dest, format=fmt)
        return
    dest.write_bytes(lzma.decompress(src.read_bytes()))


def _slug(endpoint: str) -> str:
    return endpoint.strip("/").replace("/", "-")


def _at_name(at) -> str:
    return "-".join(str(k) for k in at)


class Recorder:
    """Collects the worker calls of one golden-path run into a recording folder."""

    def __init__(self, out_dir: str | Path, redact: Redactor, max_side: int = MAX_SIDE):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.redact = redact
        self.max_side = max_side
        self.calls: list[dict] = []
        self.tool = ""  # the golden-path tool running now, kept with each call
        self._lock = threading.Lock()

    @staticmethod
    def snapshot(body: dict) -> dict:
        """What each path in a request is before the call: (size, mtime) or None when there's no file."""
        out = {}
        for at, p in path_values(body):
            try:
                st = os.stat(p)
                out[at] = (st.st_size, st.st_mtime_ns) if os.path.isfile(p) else "dir"
            except OSError:
                out[at] = None
        return out

    def record(self, endpoint: str, body: dict, status: int, answer, before: dict) -> None:
        """Save one call. Outputs are the request's paths the worker created or changed during the call
        (compared with `snapshot()` from before it: file times are too coarse to compare with a clock)."""
        with self._lock:
            seq = len(self.calls)
            outputs = []
            for at, p in path_values(body):
                fp = Path(p)
                try:
                    now = (fp.stat().st_size, fp.stat().st_mtime_ns) if fp.is_file() else None
                except OSError:
                    now = None
                if now is not None and now != before.get(at):
                    info = store_file(fp, self.dir, f"{seq:03d}-{_slug(endpoint)}-{_at_name(at)}", self.max_side)
                    info["at"] = list(at)
                    outputs.append(info)
            self.calls.append({
                "endpoint": endpoint, "tool": self.tool, "status": status,
                "request": self.redact(body), "response": self.redact(answer), "outputs": outputs,
            })

    def save(self, **meta) -> Path:
        manifest = {"format": RECORDING_FORMAT, "max_side": self.max_side, **meta, "calls": self.calls}
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        return path

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.iterdir() if p.is_file())


class RecordingProxy(_Server):
    """Passes every request through to a real worker and records the generate calls."""

    def __init__(self, upstream: str, recorder: Recorder | None = None, timeout: float = 1800.0):
        u = urlsplit(upstream)
        self.host, self.port_up = u.hostname, u.port
        self.recorder = recorder
        self.timeout = timeout
        self._serve()

    def _forward(self, method: str, path: str, raw: bytes | None):
        conn = http.client.HTTPConnection(self.host, self.port_up, timeout=self.timeout)
        try:
            headers = {"Content-Type": "application/json"} if raw is not None else {}
            conn.request(method, path, body=raw, headers=headers)
            r = conn.getresponse()
            return r.status, r.read(), r.getheader("Content-Type") or "application/json"
        except OSError as exc:
            return 502, json.dumps({"ok": False, "error": f"recording proxy: worker unreachable ({exc})"}).encode(), \
                "application/json"
        finally:
            conn.close()

    def _get(self, path: str):
        return self._forward("GET", path, None)

    def _post(self, path: str, raw: bytes):
        rec = self.recorder if path in WORKER_ENDPOINTS else None
        body = _json_body(raw) if rec is not None else None
        before = rec.snapshot(body) if rec is not None else None
        status, data, ctype = self._forward("POST", path, raw)
        if rec is not None:
            rec.record(path, body, status, _json_body(data), before)
        return status, data, ctype


# ---------------------------------------------------------------------------------------------
# replay


class Recording:
    """A recording folder, answering each endpoint's calls in the order they were recorded."""

    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("format") != RECORDING_FORMAT:
            raise ValueError(f"{self.dir}: recording format {self.manifest.get('format')}, "
                             f"this stand-in reads {RECORDING_FORMAT}; record again")
        self._calls: dict[str, deque] = defaultdict(deque)
        for c in self.manifest["calls"]:
            self._calls[c["endpoint"]].append(c)
        self._lock = threading.Lock()
        self.served: list[str] = []
        self.missing: list[str] = []  # calls the engine made that the recording has no answer for
        self.notes: list[str] = []  # differences from the recorded requests that replay worked around

    @property
    def meta(self) -> dict:
        return {k: v for k, v in self.manifest.items() if k != "calls"}

    def left(self) -> dict[str, int]:
        with self._lock:
            return {e: len(q) for e, q in self._calls.items() if q}

    def model_files(self) -> list[tuple[str, bool]]:
        """(path relative to the models folder, is a folder) for every model path the recorded requests
        named; a key ending in `_dir` names a folder. Replay puts placeholders there, so the engine
        finds the same models installed and makes the same calls."""
        out = set()
        for c in self.manifest["calls"]:
            for at, s in _strings(c["request"]):
                if s.startswith("<models>/"):
                    key = next((k for k in reversed(at) if isinstance(k, str)), "")
                    out.add((s[len("<models>/"):], key.endswith("_dir")))
        return sorted(out)

    def answer(self, endpoint: str, body: dict) -> tuple[int, dict]:
        with self._lock:
            if not self._calls[endpoint]:
                self.missing.append(endpoint)
                return 500, {"ok": False, "error": f"replay: no recorded {endpoint} call left "
                                                  f"(the recording has {len(self.served)} calls served)"}
            call = self._calls[endpoint].popleft()
            n = len(self.served)
            self.served.append(endpoint)
        rec = call["request"]
        scale = (1.0, 1.0)
        # The key that sets the output size, most specific first (a painter writes at out_res when given).
        for kw, kh in (("out_res", "out_res"), ("res", "res"), ("width", "height")):
            if not all(k in rec and k in body for k in (kw, kh)):
                continue
            if (rec[kw], rec[kh]) != (body[kw], body[kh]):
                try:
                    scale = (float(body[kw]) / float(rec[kw]), float(body[kh]) / float(rec[kh]))
                    self.notes.append(f"call {n} {endpoint}: {kw} {rec[kw]} -> {body[kw]}; outputs scaled")
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
            break
        for key in SIZE_KEYS:
            if (key in rec) != (key in body):
                self.notes.append(f"call {n} {endpoint}: {key} {'dropped' if key in rec else 'added'}")
        for out in call["outputs"]:
            dest = get_at(body, out["at"])
            if not isinstance(dest, str):
                self.missing.append(endpoint)
                return 500, {"ok": False, "error": f"replay: call {n} {endpoint} wrote {_at_name(out['at'])}, "
                                                  "which this request doesn't have"}
            restore_file(out, self.dir, Path(dest), scale)
        return call["status"], call["response"]


def _strings(value, at=()):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, at + (k,))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _strings(v, at + (i,))
    elif isinstance(value, str):
        yield at, value


def recording_dirs(base: str | Path) -> dict[str, Path]:
    """{kind: folder} of the recordings under `base` (folders with a manifest.json)."""
    base = Path(base)
    if not base.is_dir():
        return {}
    return {p.name: p for p in sorted(base.iterdir()) if (p / "manifest.json").is_file()}


def replace_dir(new: Path, final: Path) -> None:
    """Move a finished recording into place, replacing the previous one."""
    old = final.with_name(final.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        os.replace(final, old)
    os.replace(new, final)
    shutil.rmtree(old, ignore_errors=True)
