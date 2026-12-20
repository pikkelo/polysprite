"""Explicit CPU worker and model probe for rig contract tests, outside the application."""
import hashlib
import re
import shutil
import sys
import tomllib
from pathlib import Path

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

ROOT = Path(__file__).resolve().parents[1]

def stage_binary(path, size, prefix=b"CPU worker fixture"):
    """Stage a size-checked weight for the stand-in without allocating the actual model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # One open file throughout: the app or a virus scanner can open a closed one and block the next change.
    with path.open("wb") as file:
        file.write(prefix)
        file.flush()
        if sys.platform == "win32":
            _grow_sparse(file, size)
        else:
            file.truncate(size)


def _grow_sparse(file, size):
    """Python's Windows truncate can write zero blocks and allocate the whole range."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(file.fileno()))
    set_sparse = 0x900C4  # FSCTL_SET_SPARSE
    if not (kernel32.DeviceIoControl(handle, set_sparse, None, 0, None, 0, ctypes.byref(wintypes.DWORD()), None)
            and kernel32.SetFilePointerEx(handle, ctypes.c_longlong(size), None, 0)
            and kernel32.SetEndOfFile(handle)):
        raise ctypes.WinError(ctypes.get_last_error())


class RigStandIn:
    def __init__(self, env=None):
        sys.path.insert(0, str(ROOT / "tests/parity"))
        from stand_in_worker import StandInWorker
        self.env = {"POLYSPRITE_DEV": "1", **(env or {})}
        self.worker = None
        if not self.env.get("POLYSPRITE_INFER_URL"):
            self.worker = StandInWorker()
            self.env["POLYSPRITE_INFER_URL"] = self.worker.url
    def close(self):
        if self.worker is not None:
            self.worker.close()


def _all_plugin_models(served=ROOT):
    models = {}
    for manifest_path in sorted((served / "plugins").glob("*/plugin.toml")):
        plugin = manifest_path.parent.name
        with manifest_path.open("rb") as manifest:
            for model_id, spec in tomllib.load(manifest).get("models", {}).items():
                models[model_id] = (plugin, spec)
    return models


def stage_character_models(models_dir, *ids):
    models = _all_plugin_models()
    for model_id in ids:
        plugin, model = models[model_id]
        root = models_dir / model.get("dir", f"plugins/{plugin}/{model_id}")
        for file in model["files"]:
            stage_binary(root / file["path"], file["size_bytes"])


def stage_sandbox_character_models(data_dir, models_dir, *ids, served=ROOT):
    """Supply small weights and matching pins for a CPU stand-in's developer copy."""
    all_models = _all_plugin_models(served)
    by_plugin = {}
    for model_id in ids:
        plugin, _ = all_models[model_id]
        by_plugin.setdefault(plugin, []).append(model_id)
    paths = []
    for plugin_name, model_ids in by_plugin.items():
        plugin = served / "plugins" / plugin_name
        target = data_dir / "plugins-dev" / plugin_name
        if not target.exists():
            shutil.copytree(plugin, target)
        manifest = target / "plugin.toml"
        text = manifest.read_text(encoding="utf-8")
        models = tomllib.loads(text)["models"]
        for model_id in model_ids:
            model = models[model_id]
            root = models_dir / model.get("dir", f"plugins/{plugin_name}/{model_id}")
            for file in model["files"]:
                path = root / file["path"]
                paths.append(path)
                if not file.get("pin_sha256"):
                    stage_binary(path, file["size_bytes"])
                    continue
                payload = f"CPU worker fixture for {file['path']}".encode()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                pin = hashlib.sha256(payload).hexdigest()
                text, matches = re.subn(rf'size_bytes\s*=\s*\d+,\s*sha256\s*=\s*"{file["sha256"]}"',
                                         f'size_bytes = {len(payload)}, sha256 = "{pin}"', text)
                assert matches == 1, file
        manifest.write_text(text, encoding="utf-8")
    return paths


def stage_models(models_dir, data_dir):
    stage_sandbox_character_models(data_dir, models_dir, "skintokens")


def apply_preview(server, result):
    code, _, applied = server.json("POST", "/api/plugins/character/mesh/rig/accept", {"candidate_id": result["candidate_id"]})
    assert code == 200, applied
    return applied
