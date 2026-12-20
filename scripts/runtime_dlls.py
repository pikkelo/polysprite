r"""The MSVC runtime DLLs that polysprite.exe loads from `runtime\` and the side-by-side manifest that names them.

    python scripts/runtime_dlls.py stage <folder with polysprite.exe>

Windows resolves the MSVC CRT and OpenMP runtime before `main`. A private assembly, `runtime\runtime.manifest`,
plus the dependency that src-tauri/build.rs puts in the exe's manifest, makes the loader look in `<exe folder>\runtime\`.
So every folder an exe runs from needs a `runtime\` with these files (`stage` copies them from the installed Visual C++
redistributable). This module is the one place that lists them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

CRT_DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll",
            "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll")
OPENMP_DLLS = ("vcomp140.dll",)
NAMES = CRT_DLLS + OPENMP_DLLS
STALE_DLLS = ("python312.dll", "python3.dll")
MANIFEST = "runtime.manifest"
ASSEMBLY = '<assemblyIdentity type="win32" name="runtime" version="1.0.0.0" processorArchitecture="amd64"/>'


def manifest_text() -> str:
    files = "".join(f'  <file name="{name}"/>\n' for name in NAMES)
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">\n'
            f'  {ASSEMBLY}\n{files}</assembly>\n')


def find_redist() -> Path:
    """The Visual C++ redistributable folder (VC/Redist/MSVC/<version>/x64) of the newest Visual Studio."""
    candidates = []
    env = os.environ.get("VCToolsRedistDir", "").strip().rstrip("/\\")
    if env:
        candidates += [Path(env) / "x64", Path(env)]
    for pf in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if not pf:
            continue
        vswhere = Path(pf) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if vswhere.is_file():
            r = subprocess.run([str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                               capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                found = sorted(Path(r.stdout.strip().splitlines()[0]).glob("VC/Redist/MSVC/*/x64"), reverse=True)
                candidates += found
    for pf in ("C:/Program Files", "C:/Program Files (x86)"):
        candidates += sorted(Path(pf).glob("Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64"), reverse=True)
    for folder in candidates:
        if folder.is_dir() and any(folder.glob("Microsoft.VC14*.CRT")):
            return folder
    raise SystemExit("[runtime] the Visual C++ redistributable (Microsoft.VC14*.CRT) isn't installed: "
                     "install the Visual Studio C++ build tools")


def collect() -> dict[str, Path]:
    """{name: file} for NAMES from the Visual C++ redistributable."""
    redist = find_redist()
    crt = sorted(redist.glob("Microsoft.VC14*.CRT"), reverse=True)[0]
    omp = sorted(redist.glob("Microsoft.VC14*.OpenMP"), reverse=True)
    folders = [crt, *omp[:1]]
    found = {}
    for name in NAMES:
        for folder in folders:
            if (folder / name).is_file():
                found[name] = folder / name
                break
    missing = [n for n in NAMES if n not in found]
    if missing:
        raise SystemExit(f"[runtime] DLLs not found: {', '.join(missing)}")
    return found


def write(dest: Path, files: dict[str, Path]) -> None:
    """Copy the MSVC DLLs into `dest`, remove stale DLLs, and write runtime.manifest there."""
    dest.mkdir(parents=True, exist_ok=True)
    for stale in STALE_DLLS:
        p = dest / stale
        if p.is_file():
            p.unlink()
    for name, src in files.items():
        shutil.copy2(src, dest / name)
    (dest / MANIFEST).write_text(manifest_text(), encoding="utf-8", newline="\n")


def host_files() -> list[str]:
    """The files beside polysprite.exe that make up a host, relative to its folder (none on Linux)."""
    return [f"runtime/{name}" for name in (*NAMES, MANIFEST)] if os.name == "nt" else []


def stage(exe_dir: Path) -> None:
    """Make `<exe_dir>/runtime/` hold the MSVC runtime DLLs and runtime.manifest."""
    if os.name != "nt":
        return
    write(Path(exe_dir) / "runtime", collect())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "stage":
        stage(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
