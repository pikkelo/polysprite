"""Makes the shared test venv from one pinned, hash-checked CPython and hashed lockfiles.

    cargo xtask setup-python                    make or refresh the test venv (quick when nothing changed)
    cargo xtask setup-python --force            remake it although it looks up to date
    cargo xtask setup-python --lock             remake app\\requirements-tests.lock and -ort.lock (needs the internet)
    python scripts/setup_python.py --print-base  print the base CPython's python.exe (making it if needed)

polysprite.exe needs no Python. This Python runs only the dev and CI tools: pytest, the HTTP and browser
runners, and the build and check scripts.
- The base CPython (python-build-standalone, URL and SHA-256 pinned below) is unpacked once into
  <main checkout>\\.work\\cache\\python\\, shared by every checkout. It is never shipped.
- The test venv <main checkout>\\.work\\venv\\tests is made from it with uv and gets exactly
  app\\requirements-tests.lock (`--require-hashes`, no source builds).
- app\\requirements-ort.lock pins the ONNX Runtime wheels scripts/fetch_ort_webgpu.py unpacks for runtime\\ort.

Downloads are cached in <main checkout>\\.work\\cache\\uv. Runs on any Python 3.9+ (stdlib only).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_ort_webgpu

ROOT = Path(__file__).resolve().parents[1]
TESTS_LOCK = ROOT / "app" / "requirements-tests.lock"
ORT_LOCK = fetch_ort_webgpu.LOCK
STAMP_NAME = ".polysprite-runtime.json"  # the name existing venvs carry, so they are re-synced, not remade


def main_checkout() -> Path:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                       capture_output=True, text=True)
    return Path(r.stdout.strip()).resolve().parent if r.returncode == 0 and r.stdout.strip() else ROOT


MAIN = main_checkout()
CACHE = MAIN / ".work" / "cache" / "uv"
VENV = MAIN / ".work" / "venv" / "tests"

# The pinned interpreter. To move to a new one: change the version, the release date and the SHA-256s
# (from the release's SHA256SUMS), run --lock, run the tests.
VERSION = "3.12.11"
RELEASE = "20250818"
TARGETS = {  # sys.platform: (python-build-standalone target, SHA-256)
    "win32": ("x86_64-pc-windows-msvc", "9624883ba5ad269282028e17db800f7ddfa8f57007742a868c2acab0eb3c91c2"),
    "linux": ("x86_64-unknown-linux-gnu", "b5a4f189f25cbacba0f76c9bd6f3ea8c35d2064068aa74ccbb6863068caababd"),
}
WINDOWS = sys.platform == "win32"
_target, _sha256 = TARGETS.get(sys.platform, (None, None))  # None: no interpreter pinned for this system
INTERPRETER = {
    "version": VERSION,
    "url": f"https://github.com/astral-sh/python-build-standalone/releases/download/{RELEASE}/"
           f"cpython-{VERSION}%2B{RELEASE}-{_target}-install_only_stripped.tar.gz",
    "sha256": _sha256,
}
BASE = MAIN / ".work" / "cache" / "python" / f"{VERSION}-{RELEASE}"
EXE = "python.exe" if WINDOWS else "bin/python3"
VENV_EXE = "Scripts/python.exe" if WINDOWS else "bin/python"
STDLIB = "Lib" if WINDOWS else f"lib/python{VERSION.rsplit('.', 1)[0]}"
# What the test venv holds (exact versions; the lock adds what they pull in): the pytest runner and its parallel
# workers (the acceptance suites run with -n), the image and mesh checks the suites make, and the browser harness.
HARNESS = ["pytest==9.2.0", "pytest-xdist==3.8.0", "numpy==2.4.4", "pillow==13.0.0", "playwright==1.65.2",
           "trimesh==4.12.2"]


def log(msg: str) -> None:
    print(f"[python] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_uv() -> str:
    for cand in (os.environ.get("POLYSPRITE_UV"), shutil.which("uv")):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("[python] uv not found. Install it once (https://docs.astral.sh/uv/) or set POLYSPRITE_UV.")


def uv_env() -> dict:
    env = dict(os.environ, UV_CACHE_DIR=str(CACHE / "uv"), UV_PYTHON_DOWNLOADS="never", UV_NO_CONFIG="1")
    env.pop("VIRTUAL_ENV", None)
    return env


# ---------------------------------------------------------------------------------------------
# lockfiles


def locked(*paths: Path) -> dict[str, str]:
    """{normalised name: version} of lockfiles (markers ignored)."""
    out = {}
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)", line)
            if m:
                out[norm(m.group(1))] = m.group(2)
    return out


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def make_locks() -> int:
    uv = find_uv()
    tmp = CACHE / "lock-in"
    tmp.mkdir(parents=True, exist_ok=True)
    common = ["--universal", "--python-version", VERSION.rsplit(".", 1)[0],
              "--generate-hashes", "--no-header", "--quiet", "--no-build"]
    for specs, out, extra, title in (
        (HARNESS, TESTS_LOCK, [], "the dev and CI test venv, never shipped"),
        (fetch_ort_webgpu.PINS, ORT_LOCK, ["--no-deps"], "ONNX Runtime native libraries"),
    ):
        src = tmp / (out.stem + ".in")
        src.write_text("\n".join(specs) + "\n", encoding="utf-8")
        body = tmp / (out.stem + ".out")
        # relative names, so the "# via -r ..." comments carry no machine path
        r = subprocess.run([uv, "pip", "compile", src.name, "-o", body.name, *common, *extra], cwd=tmp, env=uv_env())
        if r.returncode:
            return r.returncode
        head = (f"# {title[0].upper() + title[1:]}: exact versions and hashes for every platform.\n"
                f"# Made by `cargo xtask setup-python --lock` from {', '.join(specs)}; don't edit by hand.\n")
        out.write_text(head + body.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        log(f"{out.relative_to(ROOT)}: " + ", ".join(f"{k} {v}" for k, v in locked(out).items()))
    return 0


# ---------------------------------------------------------------------------------------------
# the base CPython


def fetch_interpreter() -> Path:
    name = INTERPRETER["url"].rsplit("/", 1)[1].replace("%2B", "+")
    dest = CACHE / "python-builds" / name
    if dest.is_file() and sha256_file(dest) == INTERPRETER["sha256"]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {name}")
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(INTERPRETER["url"], timeout=120) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256_file(part)
    if got != INTERPRETER["sha256"]:
        part.unlink()
        raise SystemExit(f"[python] {name}: SHA-256 {got} isn't the pinned {INTERPRETER['sha256']}; not used")
    os.replace(part, dest)
    return dest


def unpack(archive: Path, into: Path) -> None:
    """Unpack the archive's python/ folder as `into`."""
    work = into.with_name(into.name + f".unpack-{os.getpid()}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(work, filter="data")
    into.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(work / "python", into)
    except OSError:
        if not (into / EXE).is_file():  # another run made it first, or something holds the folder
            raise
    shutil.rmtree(work, ignore_errors=True)


def base_python() -> Path:
    """The base CPython's interpreter, unpacked on first use (shared by every checkout of the repository)."""
    if INTERPRETER["sha256"] is None:
        raise SystemExit(f"[python] no interpreter is pinned for {sys.platform} (TARGETS)")
    if not (BASE / EXE).is_file():
        log(f"unpacking CPython {VERSION} into {BASE}")
        unpack(fetch_interpreter(), BASE)
    return BASE / EXE


# ---------------------------------------------------------------------------------------------
# the test venv


def want_stamp() -> dict:
    return {"interpreter": INTERPRETER["sha256"], "lock": sha256_file(TESTS_LOCK)}


def read_stamp(target: Path) -> dict:
    try:
        return json.loads((target / STAMP_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def installed(site_packages: Path) -> dict[str, str]:
    """{normalised name: version} from a site-packages folder (dist-info folder names)."""
    out = {}
    if site_packages.is_dir():
        for p in site_packages.iterdir():
            if p.name.endswith(".dist-info") and "-" in p.name:
                name, ver = p.name[: -len(".dist-info")].rsplit("-", 1)
                out[norm(name)] = ver
    return out


def wanted_packages() -> dict[str, str]:
    want = locked(TESTS_LOCK)
    if not WINDOWS:
        want.pop("colorama", None)  # pytest's, Windows only
    return want


def make_venv(force: bool) -> None:
    t0 = time.perf_counter()
    if not TESTS_LOCK.is_file():
        raise SystemExit(f"[python] {TESTS_LOCK} is missing; run `cargo xtask setup-python --lock`")
    want, packages = want_stamp(), wanted_packages()
    site = VENV / STDLIB / "site-packages"
    if not force and read_stamp(VENV) == want and (VENV / VENV_EXE).is_file() and installed(site) == packages:
        log(f"{VENV} is up to date ({time.perf_counter() - t0:.2f} s)")
        return
    if force or read_stamp(VENV).get("interpreter") != want["interpreter"] or not (VENV / VENV_EXE).is_file():
        shutil.rmtree(VENV, ignore_errors=True)
        VENV.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([find_uv(), "venv", "--python", str(base_python()), "--quiet", str(VENV)], env=uv_env())
        if r.returncode:
            raise SystemExit(f"[python] making the test venv failed (uv exit {r.returncode})")
    (VENV / STAMP_NAME).unlink(missing_ok=True)  # until the packages are in
    r = subprocess.run([find_uv(), "pip", "sync", "--python", str(VENV / VENV_EXE), "--require-hashes", "--no-build",
                        "--link-mode", "copy", "--compile-bytecode", "--quiet", str(TESTS_LOCK)], env=uv_env())
    if r.returncode:
        raise SystemExit(f"[python] installing the locked packages failed (uv exit {r.returncode})")
    got = installed(site)
    if got != packages:
        raise SystemExit(f"[python] the test venv doesn't match the lockfile "
                         f"(missing {sorted(k for k in packages if got.get(k) != packages[k])}, "
                         f"extra {sorted(set(got) - set(packages))})")
    (VENV / STAMP_NAME).write_text(json.dumps(want, indent=1) + "\n", encoding="utf-8")
    log(f"{VENV} ready in {time.perf_counter() - t0:.1f} s: "
        + ", ".join(f"{k} {v}" for k, v in sorted(packages.items())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="remake the venv although it looks up to date")
    ap.add_argument("--lock", action="store_true", help="remake the lockfiles from HARNESS and the ORT pins, then stop")
    ap.add_argument("--print-base", action="store_true", help="print the base CPython's python.exe and stop")
    args = ap.parse_args(argv)
    if args.lock:
        return make_locks()
    if args.print_base:
        with contextlib.redirect_stdout(sys.stderr):  # the path is the only thing on stdout
            exe = base_python()
        print(exe)
        return 0
    make_venv(args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
