"""Zero-dependency synthetic ONNX causal-LM builder for offline tests of the worker's ONNX endpoints.

Builds a valid opset-13 `onnx/model_q4.onnx` + HuggingFace `tokenizer.json` + `config.json` using
only the Python standard library (`json`, `struct`, `hashlib`), so both the plugin tests (
`ctx.onnx` over the fake worker) and the parity runs (`tests/parity`: the real `--infer-worker`'s
`/onnx/run` and `/onnx/generate`) can seed a plugin model folder under `<models_dir>/plugins/`.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

DEFAULT_CHARACTERS = [
    {
        "name": "Bramble",
        "role": "Frog Apothecary",
        "gender_tag": "1other",
        "appearance_tags": "frog folk, round spectacles, brass lantern, mossy warts",
        "outfit_prompt": "patched moss cloak, potion bandolier",
        "bio": "Trades swamp tonics for town rumors.",
    },
    {
        "name": "Pip",
        "role": "Lantern Courier",
        "gender_tag": "1boy",
        "appearance_tags": "messy ginger hair, freckles, long wool scarf",
        "outfit_prompt": "navy mail coat, buckled satchel",
        "bio": "Runs night deliveries across misty bridges.",
    },
    {
        "name": "Vesper",
        "role": "Clockwork Duelist",
        "gender_tag": "1girl",
        "appearance_tags": "silver bob hair, amber eyes, brass prosthetic arm",
        "outfit_prompt": "crimson fencing coat, ivory cravat, tall boots",
        "bio": "Duels sky-pirates at dawn to reclaim her stolen clockwork heart.",
    },
]

DEFAULT_REWRITE = {
    "name": "Elder Bramble",
    "role": "Veteran Alchemist",
    "gender_tag": "1other",
    "appearance_tags": "aged frog folk, cracked spectacles, rain lantern",
    "outfit_prompt": "heavy rain cloak, vial belt",
    "bio": "Retired alchemist who knows every bog secret.",
}


def _varint(n: int) -> bytes:
    out = bytearray()
    n &= (1 << 64) - 1
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _bytes_f(fnum: int, b: bytes) -> bytes:
    return _tag(fnum, 2) + _varint(len(b)) + b


def _str_f(fnum: int, s: str) -> bytes:
    return _bytes_f(fnum, s.encode("utf-8"))


def _int_f(fnum: int, v: int) -> bytes:
    return _tag(fnum, 0) + _varint(v)


def _tensor_proto(name: str, data_type: int, dims: list[int], raw_bytes: bytes) -> bytes:
    # TensorProto: dims=1, data_type=2 (1=FLOAT, 7=INT64), name=8, raw_data=9
    msg = b"".join(_int_f(1, d) for d in dims)
    msg += _int_f(2, data_type)
    msg += _str_f(8, name)
    msg += _bytes_f(9, raw_bytes)
    return msg


def _value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    dim_msgs = []
    for d in dims:
        dm = _int_f(1, d) if isinstance(d, int) else _str_f(2, d)
        dim_msgs.append(_bytes_f(1, dm))
    tensor_type = _int_f(1, elem_type) + _bytes_f(2, b"".join(dim_msgs))
    return _str_f(1, name) + _bytes_f(2, _bytes_f(1, tensor_type))


def _node(op_type: str, inputs: list[str], outputs: list[str], attrs: bytes = b"") -> bytes:
    msg = b"".join(_str_f(1, x) for x in inputs)
    msg += b"".join(_str_f(2, x) for x in outputs)
    msg += _str_f(4, op_type)
    msg += attrs
    return msg


def _attr_int(name: str, val: int) -> bytes:
    a = _str_f(1, name) + _int_f(3, val) + _int_f(20, 2)
    return _bytes_f(5, a)


def build_last_token_table_onnx(table_rows: list[list[float]]) -> bytes:
    """Build an opset-13 ONNX causal LM (`input_ids: int64[B, S] -> logits: float32[1, 1, V]`)
    that looks up `table[input_ids[0, -1]]` via `Gather`."""
    num_rows = len(table_rows)
    vocab_size = len(table_rows[0])
    flat = [x for row in table_rows for x in row]
    inits = [
        _tensor_proto("table", 1, [num_rows, vocab_size], struct.pack(f"<{len(flat)}f", *flat)),
        _tensor_proto("last_col", 7, [1], struct.pack("<q", -1)),
        _tensor_proto("idx_shape", 7, [1], struct.pack("<q", 1)),
        _tensor_proto("out_shape", 7, [3], struct.pack("<3q", 1, 1, vocab_size)),
    ]
    nodes = [
        _node("Gather", ["input_ids", "last_col"], ["last_2d"], _attr_int("axis", 1)),
        _node("Reshape", ["last_2d", "idx_shape"], ["last_1d"]),
        _node("Gather", ["table", "last_1d"], ["row"], _attr_int("axis", 0)),
        _node("Reshape", ["row", "out_shape"], ["logits"]),
    ]
    graph = b"".join(_bytes_f(1, n) for n in nodes)
    graph += _str_f(2, "tiny_test_lm")
    graph += b"".join(_bytes_f(5, t) for t in inits)
    graph += _bytes_f(11, _value_info("input_ids", 7, ["batch", "seq"]))
    graph += _bytes_f(12, _value_info("logits", 1, [1, 1, vocab_size]))
    opset = _str_f(1, "") + _int_f(2, 13)
    return _int_f(1, 7) + _bytes_f(7, graph) + _bytes_f(8, opset)


def write_tiny_onnx_lm(
    target_dir: str | Path,
    *,
    characters: list[dict] | None = None,
    rewrite: dict | None = None,
) -> dict[str, dict[str, int | str]]:
    """Write `config.json`, `tokenizer.json`, and `onnx/model_q4.onnx` into `target_dir`.

    The model maps the last token to the next: prompt `[.., 3]` ('{"characters":[{') emits token 5 (the
    `characters` JSON tail), `[.., 4]` ('{"name":"') emits token 6 (the `rewrite` JSON tail), and every
    other token emits 2 (`<|im_end|>`, EOS).

    Returns `{rel_path: {"size": int, "sha256": str}}` so `[models]` download tests can also pin hashes.
    """
    out_dir = Path(target_dir)
    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)

    chars_json = json.dumps({"characters": characters or DEFAULT_CHARACTERS}, separators=(",", ":"))
    assert chars_json.startswith('{"characters":[{')
    draft_tail = chars_json[len('{"characters":[{') :]

    rw_json = json.dumps(rewrite or DEFAULT_REWRITE, separators=(",", ":"))
    assert rw_json.startswith('{"name":"')
    rewrite_tail = rw_json[len('{"name":"') :]

    pieces = [
        "<unk>",              # 0
        "<|im_start|>",       # 1
        "<|im_end|>",         # 2 (EOS)
        '{"characters":[{',   # 3 (draft prefix)
        '{"name":"',          # 4 (rewrite prefix)
        draft_tail,           # 5 (draft body)
        rewrite_tail,         # 6 (rewrite body)
    ]
    vocab = {tok: idx for idx, tok in enumerate(pieces)}
    tok_payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 1, "content": "<|im_start|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "<|im_end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>",
        },
    }
    cfg_payload = {"eos_token_id": 2, "num_hidden_layers": 0}

    v = len(pieces)
    rows = [[-80.0] * v for _ in range(v)]
    for r in range(v):
        rows[r][2] = 80.0  # default -> EOS
    rows[3] = [-80.0] * v
    rows[3][5] = 80.0      # '{"characters":[{' -> draft_tail
    rows[4] = [-80.0] * v
    rows[4][6] = 80.0      # '{"name":"' -> rewrite_tail

    files_written: dict[str, dict[str, int | str]] = {}
    raw_files = {
        "config.json": json.dumps(cfg_payload, indent=2).encode("utf-8"),
        "tokenizer.json": json.dumps(tok_payload, indent=2).encode("utf-8"),
        "onnx/model_q4.onnx": build_last_token_table_onnx(rows),
    }
    for rel, raw in raw_files.items():
        p = out_dir / Path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        files_written[rel] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return files_written
