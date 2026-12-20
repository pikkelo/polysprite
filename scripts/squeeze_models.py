"""Offline model pack squeezer for Polysprite (`scripts/squeeze_models.py`).

Reads stock upstream checkpoints from `--src` (default `<repo>/models_raw`, strictly read-only)
and writes the squeezed pack into `--out` (default `<repo>/data`):

  1. `anima_unet`:       `anima-turbo-v1.1-q8_0.gguf`          (GGUF Q8_0, ~2.24 GB vs 4.18 GB)
  2. `anima_vace_depth`: `anima-vace-depth-q8_0.gguf`          (GGUF Q8_0, ~0.32 GB vs 0.60 GB)
  3. `hy3d_shape`:       `hy3d_shape/*.gguf` from the ONNX release (Q8_0 linear layers, ~2.07 GB vs 2.75 GB)
  4. `hy3d_paint`:       `hy3d_paint/unet/*-q8_0.gguf` + `vae/*.fp16.safetensors` (~3.18 GB vs 7.66 GB)

Runs on the test venv's Python (`numpy` + Python 3.12 stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import shutil
import struct
import sys
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np

# ---------------------------------------------------------------------------
# GGUF v3 constants (`gguf.h` / `ggml.h`)
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
Q8_0_BLOCK = 32
Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (Q8_0_BLOCK,))])

# ONNX TensorProto.DataType & AttributeProto.AttributeType
ONNX_FLOAT = 1
ONNX_UINT8 = 2
ONNX_FLOAT16 = 10
ONNX_ATTR_INT = 2


# ---------------------------------------------------------------------------
# SafeTensors + PyTorch Zip `.bin` streaming readers & SafeTensors writer
# ---------------------------------------------------------------------------


def _raw_to_f32(raw: bytes | memoryview, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << 16).view("<f4")
    elif dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
    else:
        raise ValueError(f"Unsupported tensor dtype: {dtype}")
    return arr.reshape(shape) if shape else arr.reshape((1,))


def iter_safetensors(path: Path) -> tuple[dict[str, str], list[tuple[str, str, tuple[int, ...]]], Iterator[tuple[str, np.ndarray]]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    specs: list[tuple[str, str, tuple[int, ...], int, int]] = []
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        s, e = info["data_offsets"]
        specs.append((k, info["dtype"], tuple(int(d) for d in info["shape"]), int(s), int(e)))
    base = 8 + hdr_len

    def _gen() -> Iterator[tuple[str, np.ndarray]]:
        with open(path, "rb") as f:
            for name, dt, shape, s, e in specs:
                f.seek(base + s)
                raw = f.read(e - s)
                yield name, _raw_to_f32(raw, dt, shape)

    return meta, [(n, dt, sh) for n, dt, sh, _, _ in specs], _gen()


class _TorchStorageRef:
    def __init__(self, dtype: str, key: str, nbytes: int):
        self.dtype = dtype
        self.key = key
        self.nbytes = nbytes


def _rebuild_tensor_v2(storage: _TorchStorageRef, offset: int, size: tuple, stride: tuple, *_rest):
    return (storage, int(offset), tuple(int(x) for x in size), tuple(int(x) for x in stride))


def _rebuild_parameter(data, *_rest):
    return data


class _TorchZipUnpickler(pickle.Unpickler):
    _STORAGE_DTYPES = {
        "FloatStorage": ("F32", 4),
        "HalfStorage": ("F16", 2),
        "BFloat16Storage": ("BF16", 2),
        "DoubleStorage": ("F64", 8),
    }

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict

            return OrderedDict
        if name in self._STORAGE_DTYPES:
            dt, elem = self._STORAGE_DTYPES[name]
            return (dt, elem)
        raise pickle.UnpicklingError(f"Disallowed class in torch archive: {module}.{name}")

    def persistent_load(self, saved_id):
        assert isinstance(saved_id, tuple) and saved_id[0] == "storage", f"Unexpected persistent id: {saved_id!r}"
        _, (dt, elem), key, _loc, numel = saved_id
        return _TorchStorageRef(dt, str(key), int(numel) * elem)


def iter_torch_bin(path: Path) -> tuple[dict[str, str], list[tuple[str, str, tuple[int, ...]]], Iterator[tuple[str, np.ndarray]]]:
    with zipfile.ZipFile(path, "r") as zf:
        pkl_names = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_names:
            raise ValueError(f"No data.pkl inside {path}")
        pkl_entry = pkl_names[0]
        prefix = pkl_entry[: -len("data.pkl")]
        state = _TorchZipUnpickler(io.BytesIO(zf.read(pkl_entry))).load()

    entries: list[tuple[str, _TorchStorageRef, int, tuple[int, ...], tuple[int, ...]]] = []
    for name, val in state.items():
        storage, offset, shape, stride = val
        entries.append((str(name), storage, offset, shape, stride))

    def _gen() -> Iterator[tuple[str, np.ndarray]]:
        with zipfile.ZipFile(path, "r") as zf:
            for name, st, offset, shape, stride in entries:
                elem = 4 if st.dtype == "F32" else (8 if st.dtype == "F64" else 2)
                numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
                expected = tuple(int(x) for x in np.cumprod((1,) + shape[:0:-1])[::-1]) if shape else ()
                raw = zf.read(f"{prefix}data/{st.key}")
                if stride == expected or numel <= 1:
                    sl = memoryview(raw)[offset * elem : (offset + numel) * elem]
                    yield name, _raw_to_f32(sl, st.dtype, shape)
                else:
                    full = _raw_to_f32(raw, st.dtype, (len(raw) // elem,))
                    view = np.lib.stride_tricks.as_strided(
                        full[offset:], shape=shape, strides=tuple(s * 4 for s in stride)
                    )
                    yield name, np.ascontiguousarray(view, dtype=np.float32)

    return {}, [(n, st.dtype, sh) for n, st, _, sh, _ in entries], _gen()


def iter_checkpoint(path: Path):
    if path.suffix.lower() == ".safetensors":
        return iter_safetensors(path)
    return iter_torch_bin(path)


def write_fp16_safetensors(src_path: Path, dst_path: Path) -> None:
    meta, specs, tensors = iter_checkpoint(src_path)
    header: dict[str, object] = {}
    if meta:
        header["__metadata__"] = meta
    offset = 0
    out_dtypes: list[str] = []
    for name, _dt, shape in specs:
        numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
        keep_f32 = len(shape) <= 1
        dt_out = "F32" if keep_f32 else "F16"
        nbytes = numel * (4 if keep_f32 else 2)
        header[name] = {"dtype": dt_out, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        out_dtypes.append(dt_out)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".part")
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(hdr_bytes)))
        out.write(hdr_bytes)
        for (name, arr_f32), dt_out in zip(tensors, out_dtypes):
            if dt_out == "F32":
                out.write(np.ascontiguousarray(arr_f32, dtype="<f4").tobytes())
            else:
                out.write(np.ascontiguousarray(arr_f32.astype(np.float16), dtype="<f2").tobytes())
    os.replace(tmp, dst_path)


# ---------------------------------------------------------------------------
# GGUF v3 Q8_0 streaming writer
# ---------------------------------------------------------------------------


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def quantize_q8_0_bytes(arr_f32: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, Q8_0_BLOCK)
    amax = np.max(np.abs(flat), axis=1)
    d_f16 = (amax / np.float32(127.0)).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv = np.divide(np.float32(1.0), d_f32, out=np.zeros_like(d_f32), where=d_f32 > 0.0)
    qs = np.clip(np.rint(flat * inv[:, None]), -127.0, 127.0).astype(np.int8)
    blocks = np.empty(flat.shape[0], dtype=Q8_0_DTYPE)
    blocks["d"] = d_f16
    blocks["qs"] = qs
    return blocks.tobytes()


def _ggml_shape_and_nbytes(shape: tuple[int, ...], gtype: int) -> tuple[tuple[int, ...], int]:
    ne = tuple(reversed(shape)) if shape else (1,)
    numel = int(np.prod(ne, dtype=np.int64))
    if gtype == GGML_TYPE_F32:
        return ne, numel * 4
    if gtype == GGML_TYPE_F16:
        return ne, numel * 2
    if gtype == GGML_TYPE_Q8_0:
        assert ne[0] % Q8_0_BLOCK == 0, f"Q8_0 requires ne[0] % 32 == 0, got {ne}"
        return ne, (numel // Q8_0_BLOCK) * 34
    raise ValueError(f"Unsupported ggml type {gtype}")


def write_gguf_q8_0(
    src_path: Path,
    dst_path: Path,
    arch: str,
    choose_type,
    include_src_meta: bool = False,
) -> dict[str, int]:
    src_meta, specs, tensors = iter_checkpoint(src_path)
    kv: dict[str, str] = {"general.architecture": arch}
    if include_src_meta:
        for k, v in src_meta.items():
            kv[k] = v

    plan: list[tuple[str, tuple[int, ...], int, int, int]] = []
    cur_off = 0
    counts = {"Q8_0": 0, "F16": 0, "F32": 0}
    for name, _dt, shape in specs:
        gtype = choose_type(name, shape)
        ne, nbytes = _ggml_shape_and_nbytes(shape, gtype)
        plan.append((name, ne, gtype, cur_off, nbytes))
        cur_off += nbytes + ((GGUF_ALIGN - (nbytes % GGUF_ALIGN)) % GGUF_ALIGN)
        counts["Q8_0" if gtype == GGML_TYPE_Q8_0 else ("F16" if gtype == GGML_TYPE_F16 else "F32")] += 1

    hdr = io.BytesIO()
    hdr.write(GGUF_MAGIC)
    hdr.write(struct.pack("<IQQ", GGUF_VERSION, len(plan), len(kv)))
    for k, v in kv.items():
        hdr.write(_gguf_str(k))
        hdr.write(struct.pack("<I", GGUF_TYPE_STRING))
        hdr.write(_gguf_str(v))
    for name, ne, gtype, off, _nbytes in plan:
        hdr.write(_gguf_str(name))
        hdr.write(struct.pack("<I", len(ne)))
        for dim in ne:
            hdr.write(struct.pack("<Q", int(dim)))
        hdr.write(struct.pack("<IQ", gtype, off))
    pad = (GGUF_ALIGN - (hdr.tell() % GGUF_ALIGN)) % GGUF_ALIGN
    if pad:
        hdr.write(b"\x00" * pad)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".part")
    with open(tmp, "wb") as out:
        out.write(hdr.getvalue())
        for (name, arr_f32), (pname, _ne, gtype, _off, nbytes) in zip(tensors, plan):
            assert name == pname
            if gtype == GGML_TYPE_Q8_0:
                raw = quantize_q8_0_bytes(arr_f32)
            elif gtype == GGML_TYPE_F16:
                raw = np.ascontiguousarray(arr_f32.astype(np.float16), dtype="<f2").tobytes()
            else:
                raw = np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
            assert len(raw) == nbytes, f"{name}: {len(raw)} != {nbytes}"
            out.write(raw)
            tpad = (GGUF_ALIGN - (nbytes % GGUF_ALIGN)) % GGUF_ALIGN
            if tpad:
                out.write(b"\x00" * tpad)
    os.replace(tmp, dst_path)
    return counts


def _anima_unet_type(name: str, shape: tuple[int, ...]) -> int:
    if len(shape) <= 1 or name.endswith((".bias", ".scale")):
        return GGML_TYPE_F32
    skip = ("x_embedder.", "t_embedder.", "pos_embed", "final_layer.", "scale_shift_table")
    numel = int(np.prod(shape, dtype=np.int64))
    if len(shape) == 2 and shape[-1] % Q8_0_BLOCK == 0 and numel >= 4096 and not any(s in name for s in skip):
        return GGML_TYPE_Q8_0
    return GGML_TYPE_F16


def _vace_depth_type(name: str, shape: tuple[int, ...]) -> int:
    if len(shape) <= 1 or name.endswith(".bias") or "norm" in name:
        return GGML_TYPE_F32
    if "control_embedder." in name:
        return GGML_TYPE_F16
    if len(shape) == 2 and shape[-1] % Q8_0_BLOCK == 0:
        return GGML_TYPE_Q8_0
    return GGML_TYPE_F16


def _hy3d_paint_unet_type(name: str, shape: tuple[int, ...]) -> int:
    if len(shape) <= 1 or name.endswith(".bias") or "class_embedding" in name or "learned_text_clip" in name:
        return GGML_TYPE_F32
    if len(shape) == 2 and shape[-1] % Q8_0_BLOCK == 0 and "time_embedding." not in name:
        return GGML_TYPE_Q8_0
    return GGML_TYPE_F16


# ---------------------------------------------------------------------------
# Pure-Python ONNX `MatMul` / `Gemm` -> `com.microsoft.MatMulNBits` (int8, block=32)
# ---------------------------------------------------------------------------


def _pb_varint(v: int) -> bytes:
    if v < 0:
        v += 1 << 64
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_field_varint(fn: int, v: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(v)


def _pb_field_bytes(fn: int, payload: bytes | memoryview) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(payload)) + bytes(payload)


def _iter_pb(buf: memoryview, start: int = 0, end: int | None = None):
    pos = start
    stop = len(buf) if end is None else end
    while pos < stop:
        tag_start = pos
        tag, shift = 0, 0
        while True:
            b = buf[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val, shift = 0, 0
            while True:
                b = buf[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield fn, wt, val, (tag_start, pos)
        elif wt == 2:
            ln, shift = 0, 0
            while True:
                b = buf[pos]
                pos += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            val_end = pos + ln
            yield fn, wt, (pos, val_end), (tag_start, val_end)
            pos = val_end
        elif wt == 5:
            yield fn, wt, bytes(buf[pos : pos + 4]), (tag_start, pos + 4)
            pos += 4
        elif wt == 1:
            yield fn, wt, bytes(buf[pos : pos + 8]), (tag_start, pos + 8)
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _encode_onnx_attr_int(name: str, val: int) -> bytes:
    return (
        _pb_field_bytes(1, name.encode("utf-8"))
        + _pb_field_varint(3, val)
        + _pb_field_varint(20, ONNX_ATTR_INT)
    )


def _encode_onnx_node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    name: str = "",
    domain: str = "",
    int_attrs: list[tuple[str, int]] | None = None,
) -> bytes:
    parts = [_pb_field_bytes(1, s.encode("utf-8")) for s in inputs]
    parts += [_pb_field_bytes(2, s.encode("utf-8")) for s in outputs]
    if name:
        parts.append(_pb_field_bytes(3, name.encode("utf-8")))
    parts.append(_pb_field_bytes(4, op_type.encode("utf-8")))
    for aname, aval in int_attrs or []:
        parts.append(_pb_field_bytes(5, _encode_onnx_attr_int(aname, aval)))
    if domain:
        parts.append(_pb_field_bytes(7, domain.encode("utf-8")))
    return b"".join(parts)


def _encode_onnx_tensor(name: str, data_type: int, dims: list[int], raw_bytes: bytes) -> bytes:
    parts = [_pb_field_varint(1, d) for d in dims]
    parts.append(_pb_field_varint(2, data_type))
    parts.append(_pb_field_bytes(8, name.encode("utf-8")))
    parts.append(_pb_field_bytes(9, raw_bytes))
    return b"".join(parts)


def _parse_onnx_tensor(buf: memoryview, s: int, e: int) -> tuple[str, int, list[int], memoryview | None]:
    name = ""
    dt = 0
    dims: list[int] = []
    raw: memoryview | None = None
    for fn, wt, val, _ in _iter_pb(buf, s, e):
        if fn == 1 and wt == 0:
            dims.append(int(val))
        elif fn == 1 and wt == 2:
            p, pe = val
            while p < pe:
                dv, sh = 0, 0
                while True:
                    b = buf[p]
                    p += 1
                    dv |= (b & 0x7F) << sh
                    if not (b & 0x80):
                        break
                    sh += 7
                dims.append(int(dv))
        elif fn == 2 and wt == 0:
            dt = int(val)
        elif fn == 8 and wt == 2:
            name = bytes(buf[val[0] : val[1]]).decode("utf-8")
        elif fn == 9 and wt == 2:
            raw = buf[val[0] : val[1]]
    return name, dt, dims, raw


# ---------------------------------------------------------------------------
# Hunyuan3D-2mini Turbo ONNX -> GGUF for the worker's ggml port (DINOv2-giant, turbo DiT, ShapeVAE decoder)
# ---------------------------------------------------------------------------

ONNX_NP_DTYPES = {1: "<f4", 2: "u1", 3: "i1", 7: "<i8", 10: "<f2", 11: "<f8"}


def _onnx_array(buf: memoryview, s: int, e: int) -> tuple[str, np.ndarray]:
    name, dt, dims, raw = _parse_onnx_tensor(buf, s, e)
    if dt not in ONNX_NP_DTYPES:
        raise ValueError(f"ONNX tensor {name}: unsupported data type {dt}")
    if raw is None:  # small constants may use the typed `float_data` field instead of `raw_data`
        vals = []
        for fn, wt, val, _ in _iter_pb(buf, s, e):
            if fn == 4 and wt == 2:
                vals += struct.unpack(f"<{(val[1] - val[0]) // 4}f", bytes(buf[val[0] : val[1]]))
            elif fn == 4 and wt == 5:
                vals.append(struct.unpack("<f", val)[0])
        return name, np.asarray(vals, dtype=np.float32).reshape(dims)
    return name, np.frombuffer(raw, dtype=ONNX_NP_DTYPES[dt]).reshape(dims)


class OnnxGraph:
    """The initializers, nodes (by name) and Constant outputs of one ONNX model, read with the protobuf walker."""

    def __init__(self, path: Path):
        self.buf = memoryview(path.read_bytes())
        graphs = [val for fn, wt, val, _ in _iter_pb(self.buf) if fn == 7 and wt == 2]
        if len(graphs) != 1:
            raise ValueError(f"Expected 1 GraphProto in {path}, got {len(graphs)}")
        self.inits: dict[str, np.ndarray] = {}
        self.nodes: dict[str, tuple[str, list[str]]] = {}
        self.consts: dict[str, np.ndarray] = {}
        for fn, wt, val, _ in _iter_pb(self.buf, *graphs[0]):
            if fn == 5 and wt == 2:
                name, arr = _onnx_array(self.buf, *val)
                self.inits[name] = arr
            elif fn == 1 and wt == 2:
                inputs, outputs, name, op, value = [], [], "", "", None
                for f2, w2, v2, _ in _iter_pb(self.buf, *val):
                    if w2 != 2:
                        continue
                    text = lambda: bytes(self.buf[v2[0] : v2[1]]).decode("utf-8")
                    if f2 == 1:
                        inputs.append(text())
                    elif f2 == 2:
                        outputs.append(text())
                    elif f2 == 3:
                        name = text()
                    elif f2 == 4:
                        op = text()
                    elif f2 == 5:
                        for f3, w3, v3, _ in _iter_pb(self.buf, *v2):
                            if f3 == 5 and w3 == 2:  # AttributeProto.t
                                value = _onnx_array(self.buf, *v3)[1]
                if op == "Constant" and value is not None:
                    self.consts[outputs[0]] = value
                self.nodes[name] = (op, inputs)

    def value(self, name: str) -> np.ndarray:
        return self.inits[name] if name in self.inits else self.consts[name]

    def node_input(self, node: str, i: int) -> np.ndarray:
        return self.value(self.nodes[node][1][i])

    def has(self, node: str) -> bool:
        return node in self.nodes or node + "_Q8" in self.nodes

    def q8_weight(self, node: str) -> tuple[tuple[int, ...], bytes]:
        """Q8_0 rows [N, K] of a linear layer: an int8 `MatMulNBits` (block 32, zero point 128) maps bit-exactly;
        a float `MatMul` ([K, N]) or `Gemm` with transB ([N, K]) is quantized the way the int8 conversion does."""
        if node + "_Q8" in self.nodes:
            node += "_Q8"
        op, inputs = self.nodes[node]
        if op == "MatMulNBits":
            q, s = self.value(inputs[1]), self.value(inputs[2]).astype("<f2")
            n, nb, bs = q.shape
            if bs != 32 or len(inputs) > 3:
                raise ValueError(f"{node}: expected 8-bit blocks of 32 with the default zero point")
            blocks = np.empty(n * nb, dtype=Q8_0_DTYPE)
            blocks["d"] = s.reshape(-1)
            blocks["qs"] = (q.astype(np.int16) - 128).astype(np.int8).reshape(-1, 32)
            return (nb * 32, n), blocks.tobytes()
        w = self.value(inputs[1]).astype(np.float32)
        w = w if op == "Gemm" else w.T
        return (w.shape[1], w.shape[0]), quantize_q8_0_bytes(w)


class GgufTensors:
    """Tensors for `write_gguf`: name -> (ggml type, ne, bytes)."""

    def __init__(self):
        self.items: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def f32(self, name: str, a) -> None:
        a = np.ascontiguousarray(np.asarray(a, dtype="<f4"))
        self.items.append((name, GGML_TYPE_F32, tuple(reversed(a.shape)) or (1,), a.tobytes()))

    def f16(self, name: str, a) -> None:
        a = np.ascontiguousarray(np.asarray(a, dtype="<f2"))
        self.items.append((name, GGML_TYPE_F16, tuple(reversed(a.shape)) or (1,), a.tobytes()))

    def q8(self, name: str, ne_raw: tuple[tuple[int, ...], bytes]) -> None:
        self.items.append((name, GGML_TYPE_Q8_0, ne_raw[0], ne_raw[1]))


def write_gguf(dst_path: Path, arch: str, tensors: GgufTensors) -> None:
    hdr = io.BytesIO()
    hdr.write(GGUF_MAGIC)
    hdr.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors.items), 1))
    hdr.write(_gguf_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(arch))
    off = 0
    for name, gtype, ne, raw in tensors.items:
        hdr.write(_gguf_str(name) + struct.pack("<I", len(ne)))
        for dim in ne:
            hdr.write(struct.pack("<Q", int(dim)))
        hdr.write(struct.pack("<IQ", gtype, off))
        off += len(raw) + (-len(raw)) % GGUF_ALIGN
    hdr.write(b"\x00" * ((-hdr.tell()) % GGUF_ALIGN))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".part")
    with open(tmp, "wb") as out:
        out.write(hdr.getvalue())
        for _name, _gtype, _ne, raw in tensors.items:
            out.write(raw)
            out.write(b"\x00" * ((-len(raw)) % GGUF_ALIGN))
    os.replace(tmp, dst_path)


def _count(g: OnnxGraph, fmt: str) -> int:
    n = 0
    while g.has(fmt.format(n)):
        n += 1
    return n


def hy3d_dino_to_gguf(src: Path, dst: Path) -> None:
    g, t = OnnxGraph(src), GgufTensors()
    t.f32("mean", g.value("mean").reshape(3))
    t.f32("std", g.value("std").reshape(3))
    t.f16("embeddings.patch.weight", g.value("model.embeddings.patch_embeddings.projection.weight"))
    t.f32("embeddings.patch.bias", g.value("model.embeddings.patch_embeddings.projection.bias"))
    t.f32("embeddings.cls_token", g.value("model.embeddings.cls_token").reshape(-1))
    t.f32("embeddings.pos", g.value("model.embeddings.baked_pos")[0])
    parts = {"attn.q": ("attention/attention/query", "attention.attention.query"),
             "attn.k": ("attention/attention/key", "attention.attention.key"),
             "attn.v": ("attention/attention/value", "attention.attention.value"),
             "attn.o": ("attention/output/dense", "attention.output.dense"),
             "mlp.fc1": ("mlp/weights_in", "mlp.weights_in"),
             "mlp.fc2": ("mlp/weights_out", "mlp.weights_out")}
    for i in range(_count(g, "/model/encoder/layer.{}/attention/attention/query/MatMul")):
        p, hp = f"layers.{i}.", f"model.encoder.layer.{i}."
        for short, (node, param) in parts.items():
            t.q8(p + short + ".weight", g.q8_weight(f"/model/encoder/layer.{i}/{node}/MatMul"))
            t.f32(p + short + ".bias", g.value(hp + param + ".bias"))
        for nrm in ("norm1", "norm2"):
            t.f32(p + nrm + ".weight", g.value(hp + nrm + ".weight"))
            t.f32(p + nrm + ".bias", g.value(hp + nrm + ".bias"))
        t.f32(p + "ls1", g.value(hp + "layer_scale1.lambda1"))
        t.f32(p + "ls2", g.value(hp + "layer_scale2.lambda1"))
    t.f32("norm.weight", g.value("model.layernorm.weight"))
    t.f32("norm.bias", g.value("model.layernorm.bias"))
    write_gguf(dst, "hy3d-dinov2", t)


def hy3d_dit_to_gguf(src: Path, dst: Path) -> None:
    g, t, m = OnnxGraph(src), GgufTensors(), "model."
    t.f32("time_freqs", g.node_input("/model/Mul_1", 1).reshape(-1))
    t.f32("latent_in.weight", g.node_input("/model/latent_in/MatMul", 1).astype(np.float32).T)
    t.f32("latent_in.bias", g.value(m + "latent_in.bias"))
    t.q8("cond_in.weight", g.q8_weight("/model/cond_in/MatMul"))
    t.f32("cond_in.bias", g.value(m + "cond_in.bias"))
    for e in ("time_in", "guidance_in"):
        for layer in ("in_layer", "out_layer"):
            t.f32(f"{e}.{layer}.weight", g.value(f"{m}{e}.{layer}.weight"))
            t.f32(f"{e}.{layer}.bias", g.value(f"{m}{e}.{layer}.bias"))
    for i in range(_count(g, "/model/double_blocks.{}/img_mod/lin/Gemm")):
        p, n = f"double_blocks.{i}.", f"/model/double_blocks.{i}/"
        for s, sfx in (("img", ""), ("txt", "_1")):
            t.q8(p + s + "_mod.weight", g.q8_weight(f"{n}{s}_mod/lin/Gemm"))
            t.f32(p + s + "_mod.bias", g.value(f"{m}{p}{s}_mod.lin.bias"))
            t.q8(p + s + "_qkv.weight", g.q8_weight(f"{n}qkv{sfx}/MatMul"))
            t.f32(p + s + "_qkv.bias", g.value(f"{m}{p}{s}_attn.qkv.bias"))
            t.q8(p + s + "_proj.weight", g.q8_weight(f"{n}proj{sfx}/MatMul"))
            t.f32(p + s + "_proj.bias", g.value(f"{m}{p}{s}_attn.proj.bias"))
            t.f32(p + s + "_qnorm", g.value(f"{m}{p}{s}_attn.norm.query_norm.scale"))
            t.f32(p + s + "_knorm", g.value(f"{m}{p}{s}_attn.norm.key_norm.scale"))
            t.q8(p + s + "_mlp0.weight", g.q8_weight(f"{n}{s}_mlp/{s}_mlp.0/MatMul"))
            t.f32(p + s + "_mlp0.bias", g.value(f"{m}{p}{s}_mlp.0.bias"))
            t.q8(p + s + "_mlp2.weight", g.q8_weight(f"{n}{s}_mlp/{s}_mlp.2/MatMul"))
            t.f32(p + s + "_mlp2.bias", g.value(f"{m}{p}{s}_mlp.2.bias"))
    for i in range(_count(g, "/model/single_blocks.{}/linear1/MatMul")):
        p, n = f"single_blocks.{i}.", f"/model/single_blocks.{i}/"
        t.q8(p + "mod.weight", g.q8_weight(n + "modulation/lin/Gemm"))
        t.f32(p + "mod.bias", g.value(f"{m}{p}modulation.lin.bias"))
        for lin in ("linear1", "linear2"):
            t.q8(f"{p}{lin}.weight", g.q8_weight(f"{n}{lin}/MatMul"))
            t.f32(f"{p}{lin}.bias", g.value(f"{m}{p}{lin}.bias"))
        t.f32(p + "qnorm", g.value(f"{m}{p}norm.query_norm.scale"))
        t.f32(p + "knorm", g.value(f"{m}{p}norm.key_norm.scale"))
    t.f32("final.mod.weight", g.value(m + "final_layer.adaLN_modulation.1.weight"))
    t.f32("final.mod.bias", g.value(m + "final_layer.adaLN_modulation.1.bias"))
    t.f32("final.linear.weight", g.node_input("/model/final_layer/linear/MatMul", 1).astype(np.float32).T)
    t.f32("final.linear.bias", g.value(m + "final_layer.linear.bias"))
    write_gguf(dst, "hy3d-dit", t)


def hy3d_vae_to_gguf(kv_src: Path, query_src: Path, dst: Path) -> None:
    g, t, v = OnnxGraph(kv_src), GgufTensors(), "vae."
    t.f32("scale_factor", g.node_input("/Div", 1).reshape(1))
    t.f16("post_kl.weight", g.node_input("/post_kl/MatMul", 1).T)
    t.f32("post_kl.bias", g.value(v + "post_kl.bias"))
    for i in range(_count(g, "/transformer/resblocks.{}/attn/c_qkv/MatMul")):
        p, n, h = f"blocks.{i}.", f"/transformer/resblocks.{i}/", f"{v}transformer.resblocks.{i}."
        for ln in ("ln_1", "ln_2"):
            t.f32(p + ln + ".weight", g.value(h + ln + ".weight"))
            t.f32(p + ln + ".bias", g.value(h + ln + ".bias"))
        t.q8(p + "qkv.weight", g.q8_weight(n + "attn/c_qkv/MatMul"))
        for nm in ("q_norm", "k_norm"):
            t.f32(p + nm + ".weight", g.value(h + "attn.attention." + nm + ".weight"))
            t.f32(p + nm + ".bias", g.value(h + "attn.attention." + nm + ".bias"))
        for short, node, param in (("proj", "attn/c_proj", "attn.c_proj"), ("fc", "mlp/c_fc", "mlp.c_fc"),
                                   ("fc2", "mlp/c_proj", "mlp.c_proj")):
            t.q8(p + short + ".weight", g.q8_weight(n + node + "/MatMul"))
            t.f32(p + short + ".bias", g.value(h + param + ".bias"))
    d = v + "geo_decoder."
    t.q8("latents_proj.weight", g.q8_weight("/latents_proj/MatMul"))
    t.f32("latents_proj.bias", g.value(d + "latents_proj.bias"))
    t.f32("kv_norm.weight", g.value(d + "cross_attn_decoder.ln_2.weight"))
    t.f32("kv_norm.bias", g.value(d + "cross_attn_decoder.ln_2.bias"))
    t.q8("c_kv.weight", g.q8_weight("/c_kv/MatMul"))
    q = OnnxGraph(query_src)
    t.f32("fourier_freqs", q.node_input("/fourier_embedder/Mul", 1).reshape(-1))
    for name, node, bias in (("query_proj", "/query_proj/MatMul", "query_proj.bias"), ("c_q", "/c_q/MatMul", None),
                             ("q_proj", "/c_proj/MatMul", "cross_attn_decoder.attn.c_proj.bias"),
                             ("q_fc", "/mlp/c_fc/MatMul", "cross_attn_decoder.mlp.c_fc.bias"),
                             ("q_fc2", "/mlp/c_proj/MatMul", "cross_attn_decoder.mlp.c_proj.bias"),
                             ("output_proj", "/output_proj/MatMul", "output_proj.bias")):
        t.f16(name + ".weight", q.node_input(node, 1).T)
        if bias:
            t.f32(name + ".bias", q.value(d + bias))
        if name == "query_proj":
            t.f32("q_ln.weight", q.value(d + "cross_attn_decoder.ln_1.weight"))
            t.f32("q_ln.bias", q.value(d + "cross_attn_decoder.ln_1.bias"))
        if name == "q_proj":
            t.f32("q_mlp_ln.weight", q.value(d + "cross_attn_decoder.ln_3.weight"))
            t.f32("q_mlp_ln.bias", q.value(d + "cross_attn_decoder.ln_3.bias"))
    write_gguf(dst, "hy3d-vae", t)


HY3D_SHAPE_GGUFS = ("dinov2_giant_1022_q8_0.gguf", "dit_turbo_q8_0.gguf", "shape_vae_q8_0.gguf")


def hy3d_shape_to_gguf(onnx_dir: Path, out_dir: Path, force: bool = False) -> tuple[int, int] | None:
    """The upstream ONNX release (or its int8 squeeze) -> the three GGUFs the worker loads. Returns (src, dst) bytes."""
    dino = _find_first([onnx_dir / "dinov2_giant_1022_int8.onnx", onnx_dir / "dinov2_giant_int8.onnx"])
    dit = _find_first([onnx_dir / "dit_turbo.onnx", onnx_dir / "dit_turbo_int8.onnx"])
    kv = _find_first([onnx_dir / "vae_kv.onnx", onnx_dir / "vae_kv_int8.onnx"])
    query = _find_first([onnx_dir / "vae_query.onnx"])
    if not (dino and dit and kv and query):
        return None
    dsts = [out_dir / name for name in HY3D_SHAPE_GGUFS]
    for dst, convert in zip(dsts, (lambda d: hy3d_dino_to_gguf(dino, d), lambda d: hy3d_dit_to_gguf(dit, d),
                                   lambda d: hy3d_vae_to_gguf(kv, query, d))):
        if force or not dst.is_file():
            print(f"[squeeze] hy3d_shape: -> {dst.name} ...", flush=True)
            convert(dst)
    return sum(p.stat().st_size for p in (dino, dit, kv, query)), sum(p.stat().st_size for p in dsts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _find_first(cands: list[Path]) -> Path | None:
    for c in cands:
        if c.is_file() and c.stat().st_size > 0:
            return c
    return None


def _find_hy3d_paint_src(models: Path, hf: Path) -> Path | None:
    sub = "hunyuan3d-paint-v2-0-turbo"
    for base in (models, hf, hf / "hub"):
        d = base / "tencent" / "Hunyuan3D-2" / sub
        if (d / "unet").is_dir() and (d / "vae").is_dir():
            return d
        snaps = base / "models--tencent--Hunyuan3D-2" / "snapshots"
        if snaps.is_dir():
            for rev in sorted(snaps.iterdir()):
                cand = rev / sub
                if (cand / "unet").is_dir() and (cand / "vae").is_dir():
                    return cand
    return None


PASSTHROUGH_RELPATHS = (
    "anima/vae/qwen_image_vae.safetensors",
    "anima/vae/pixel_tae.safetensors",
    "anima/vae/pixel_alpha_tae.safetensors",
    "anima/vae/alpha_tae.safetensors",
    "hy3d_paint/preview_tae.safetensors",
    "anima/adapters/anima_ref_adapter_v2_r64.safetensors",
    "anima/adapters/alpha.safetensors",
    "anima/adapters/front_tpose.safetensors",
    "anima/adapters/mvpaint.safetensors",
    "anima/loras/pixel_art.safetensors",
    "anima/loras/gamecg.safetensors",
    "anima/loras/pixel_painterly.safetensors",
    "anima/loras/pixel_retro.safetensors",
)


def _resolve_models_dir(raw: Path) -> tuple[Path, Path]:
    """Normalize either `<root>` or `<root>/models` into `(root, models_dir)`."""
    p = raw.resolve()
    if p.name.lower() == "models":
        return p.parent, p
    if (p / "anima").is_dir() and not (p / "models" / "anima").is_dir():
        return p, p
    return p, p / "models"


def squeeze_pack(
    src_models: Path,
    out_models: Path,
    hf_cache: Path | None = None,
    only: set[str] | None = None,
    copy_unchanged: bool = False,
    force: bool = False,
) -> list[tuple[str, int, int]]:
    src_root, src_models = _resolve_models_dir(src_models)
    _out_root, out_models = _resolve_models_dir(out_models)
    hf = hf_cache.resolve() if hf_cache is not None else src_root
    if src_models == out_models or _out_root == src_root:
        raise ValueError("--out must be a separate folder from --src")

    repo_raw_root = (Path(__file__).resolve().parents[1] / "models_raw").resolve()
    if _out_root == repo_raw_root or out_models == (repo_raw_root / "models").resolve():
        raise ValueError(f"Refusing to overwrite raw weights staging folder: {repo_raw_root}")

    out_models.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, int, int]] = []

    def want(slot: str) -> bool:
        return only is None or slot in only

    # 1. Anima Turbo 1.1 -> GGUF Q8_0
    if want("anima_unet"):
        src = _find_first([
            src_models / "anima" / "anima-turbo-v1.1.safetensors",
            src_models / "anima" / "anima_turboV11_fp16.safetensors",
        ])
        if src is not None:
            dst = out_models / "anima" / "anima-turbo-v1.1-q8_0.gguf"
            if force or not dst.is_file():
                print(f"[squeeze] anima_unet: {src.name} -> {dst.name} ...", flush=True)
                write_gguf_q8_0(src, dst, "anima", _anima_unet_type)
            results.append(("anima_unet", src.stat().st_size, dst.stat().st_size))

    # 2. Anima VACE Depth ControlNet -> GGUF Q8_0
    if want("anima_vace_depth"):
        src = _find_first([src_models / "anima" / "anima-vace-depth.safetensors"])
        if src is not None:
            dst = out_models / "anima" / "anima-vace-depth-q8_0.gguf"
            if force or not dst.is_file():
                print(f"[squeeze] anima_vace_depth: {src.name} -> {dst.name} ...", flush=True)
                write_gguf_q8_0(src, dst, "anima_vace", _vace_depth_type, include_src_meta=True)
            results.append(("anima_vace_depth", src.stat().st_size, dst.stat().st_size))

    # 3. Hunyuan3D-2mini Turbo ONNX -> GGUF (Q8_0 linear layers) for the worker's ggml port
    if want("hy3d_shape"):
        onnx_src = next((d for d in (src_models / "hy3d_onnx", hf / "hy3d_onnx") if d.is_dir()), None)
        if onnx_src is not None:
            sizes = hy3d_shape_to_gguf(onnx_src, out_models / "hy3d_shape", force=force)
            if sizes is not None:
                results.append(("hy3d_shape", *sizes))

    # 4. Hunyuan3D-2 Paint Turbo -> GGUF Q8_0 UNet + FP16 SafeTensors VAE
    if want("hy3d_paint"):
        paint_src = _find_hy3d_paint_src(src_models, hf)
        if paint_src is not None:
            # The upstream SafeTensors UNet is an older non-Turbo model.
            unet_src = _find_first([paint_src / "unet" / "diffusion_pytorch_model.bin"])
            if unet_src is None:
                raise ValueError("Hunyuan Paint Turbo UNet missing: provide unet/diffusion_pytorch_model.bin")
            vae_src = _find_first([
                paint_src / "vae" / "diffusion_pytorch_model.safetensors",
                paint_src / "vae" / "diffusion_pytorch_model.fp16.safetensors",
                paint_src / "vae" / "diffusion_pytorch_model.bin",
            ])
            if unet_src and vae_src:
                paint_dst = out_models / "hy3d_paint"
                for cfg_rel in ("model_index.json", "scheduler/scheduler_config.json", "unet/config.json", "vae/config.json"):
                    csrc = paint_src / cfg_rel
                    if csrc.is_file() and (force or not (paint_dst / cfg_rel).is_file()):
                        _copy_atomic(csrc, paint_dst / cfg_rel)
                vae_dst = paint_dst / "vae" / "diffusion_pytorch_model.fp16.safetensors"
                unet_dst = paint_dst / "unet" / "diffusion_pytorch_model-q8_0.gguf"
                if force or not vae_dst.is_file():
                    print(f"[squeeze] hy3d_paint vae: {vae_src.name} -> {vae_dst.name} ...", flush=True)
                    write_fp16_safetensors(vae_src, vae_dst)
                if force or not unet_dst.is_file():
                    print(f"[squeeze] hy3d_paint unet: {unet_src.name} -> {unet_dst.name} ...", flush=True)
                    write_gguf_q8_0(unet_src, unet_dst, "mv_sd21", _hy3d_paint_unet_type)
                results.append((
                    "hy3d_paint",
                    unet_src.stat().st_size + vae_src.stat().st_size,
                    unet_dst.stat().st_size + vae_dst.stat().st_size,
                ))

    # 5. Optional passthrough of small BF16/FP16 VAEs, TAEs, and LoRAs
    if copy_unchanged:
        copied_bytes = 0
        for rel in PASSTHROUGH_RELPATHS:
            sp = src_models / rel
            dp = out_models / rel
            if sp.is_file():
                if force or not dp.is_file():
                    _copy_atomic(sp, dp)
                copied_bytes += dp.stat().st_size
        if copied_bytes:
            results.append(("passthrough_small", copied_bytes, copied_bytes))

    # 6. Write SHA256SUMS.txt
    sums_lines: list[str] = []
    for p in sorted(out_models.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".part"):
            rel_posix = p.relative_to(out_models).as_posix()
            sums_lines.append(f"{_sha256_file(p)}  {rel_posix}")
    (out_models / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + ("\n" if sums_lines else ""), encoding="utf-8")

    return results


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Build squeezed Polysprite model pack from raw upstream weights.")
    ap.add_argument("--src", default=repo_root / "models_raw", type=Path, help="Read-only raw models folder (default: <repo>/models_raw)")
    ap.add_argument("--out", default=repo_root / "data", type=Path, help="Output models folder (default: <repo>/data)")
    ap.add_argument("--hf", default=None, type=Path, help="Optional source HF cache folder (defaults to --src root)")
    ap.add_argument("--only", default="", help="Comma-separated subset of slots (e.g. anima_vace_depth,hy3d_shape)")
    ap.add_argument("--copy-unchanged", action="store_true", help="Also copy small BF16/FP16 VAEs, TAEs, and LoRAs")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output files")
    args = ap.parse_args(argv)

    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    rows = squeeze_pack(args.src, args.out, hf_cache=args.hf, only=only, copy_unchanged=args.copy_unchanged, force=args.force)
    tot_in = sum(a for _, a, _ in rows)
    tot_out = sum(b for _, _, b in rows)
    print("\nSlot                 Stock (MB)   Squeezed (MB)   Saved (MB)")
    print("-" * 60)
    for slot, bin_sz, bout_sz in rows:
        print(f"{slot:18s}   {bin_sz / 1e6:10.1f}   {bout_sz / 1e6:13.1f}   {(bin_sz - bout_sz) / 1e6:10.1f}")
    print("-" * 60)
    print(f"{'TOTAL':18s}   {tot_in / 1e6:10.1f}   {tot_out / 1e6:13.1f}   {(tot_in - tot_out) / 1e6:10.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
