import shutil
import struct
from pathlib import Path

APP_MODEL = ("llm", "gemma-4-E2B-it", "gemma-4-E2B-it-Q4_K_M.gguf")
GEMMA_META = {"general.architecture": "gemma4", "general.name": "Gemma-4-E2B-It", "tokenizer.chat_template": "<|turn>"}


def fake_gguf(path: Path, meta: dict[str, str] | None = None) -> Path:
    """A GGUF file holding only string metadata (Gemma 4's by default), so the language model scan lists it."""

    def text(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    meta = GEMMA_META if meta is None else meta
    body = b"".join(text(k) + struct.pack("<I", 8) + text(v) for k, v in meta.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) + body)
    return path


def install_language(server):
    source = Path(__file__).resolve().parents[1] / "fixtures/language"
    shutil.copytree(source, server.data_dir / "plugins/language", dirs_exist_ok=True)
    for action, args in (("reload", {}), ("enable", {"name": "language"})):
        code, _, result = server.json("POST", "/api/lite/plugins/" + action, args)
        assert code == 200, result
