"""Fetch ONNX Runtime 1.32.0 + WebGPU Plugin EP 0.6.0 shared libraries into `<runtime>/ort/`.

    python scripts/fetch_ort_webgpu.py [<ort folder>]      default: runtime/ort of this checkout

The wheels come through uv (cached in .work/cache/uv) with `--require-hashes` against
`app/requirements-ort.lock` (made by `cargo xtask setup-python --lock`), unpacked into a temp folder; only
the native C shared libraries (plus `D3D12/` on Windows) are kept. No Python runtime is needed to use them.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PINS = ["onnxruntime==1.32.0", "onnxruntime-ep-webgpu==0.6.0"]
LOCK = ROOT / "app" / "requirements-ort.lock"


def fetch(out: pathlib.Path, uv: str, env: dict, python: str, *, lock: pathlib.Path | None = None) -> None:
    lock_path = pathlib.Path(lock) if lock is not None else LOCK
    if not lock_path.is_file():
        raise SystemExit(f"[ORT] Lockfile missing: {lock_path}. Run `cargo xtask setup-python --lock`.")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ps_ort_") as td:
        subprocess.check_call([
            uv, "pip", "install", "--no-deps", "--no-build", "--require-hashes", "--quiet",
            "--python", python, "--target", td, "-r", str(lock_path),
        ], env=env)
        for member in sorted(pathlib.Path(td).rglob("*")):
            low = member.name.lower()
            if not member.is_file() or not (low.endswith(".dll") or ".so" in low or low.endswith(".dylib")):
                continue
            if low.startswith("onnxruntime_pybind11_state"):  # the Python binding; the app loads the C library
                continue
            # Preserve `D3D12/` subfolder for Windows Direct3D 12 Agility SDK
            rel = pathlib.Path("D3D12", member.name) if "D3D12" in member.parts else pathlib.Path(member.name)
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(member, dst)
            print(f"  -> {dst} ({dst.stat().st_size // 1024} KB)")
    print(f"[ORT] Ready in {out}")


if __name__ == "__main__":
    import setup_python
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runtime" / "ort"
    fetch(target, setup_python.find_uv(), setup_python.uv_env(), str(setup_python.base_python()))
