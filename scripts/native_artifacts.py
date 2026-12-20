"""The native build inputs, a checkout's native fingerprint and the store of built hosts.

A host is the app binary with the runtime files beside it. `cargo xtask build` (scripts/build_host.py) publishes
each build once to `.work/host/<fingerprint>/` in the main checkout, which every worktree shares, and a published
folder never changes. Finding a host never compiles: a checkout's fingerprint names its folder.

    python scripts/native_artifacts.py fingerprint | host | clean
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

LINUX = sys.platform.startswith("linux")
# Every tracked or new file under these goes into a host (or decides how it is built).
NATIVE_INPUTS = ("src-tauri", "third_party/patches", "third_party/sd.cpp", "third_party/skintokens",
                 "scripts/build_host.py", "scripts/launch_steamos.sh", "scripts/build_skintokens.py", "scripts/native_cache.py",
                 "scripts/build_sdcpp.py", "scripts/runtime_dlls.py",
                 "tests/gpu", "app/ui/boot.html", "app/ui/css/startup.css", "app/ui/js/boot.js",
                 "app/ui/js/startup_screen.js", "app/ui/vendor/fonts", "plugins/studio/docs/api.json",
                 "rust-toolchain.toml")
# Not part of a host, but a change to them reruns the Rust tests.
RUST_TEST_RUNNERS = ("scripts/run_rust_tests.py", "scripts/run_tests.py")
LINUX_SHELL = "src-tauri/cef/"
EXE = "polysprite.exe" if os.name == "nt" else "polysprite.bin"
MANIFEST = "host.json"


def git(root, *args, stdin=None):
    return subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, text=True,
                          check=True).stdout


def main_checkout(root):
    common = git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    return Path(common).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def not_native(path, linux=LINUX):
    """Docs, the crates' own integration tests and, for the Windows app, the Linux shell never enter a host."""
    return (path.endswith(".md") or bool(re.match(r"src-tauri/crates/[^/]+/tests/", path))
            or (not linux and path.startswith(LINUX_SHELL)))


def native_blobs(root, linux=LINUX):
    """{path: blob} of the native inputs as on disk: tracked, new or deleted ('-'). A pinned dependency
    (a gitlink) counts by its revision; the patches applied to it are inputs of their own."""
    blobs, links = {}, set()
    for line in git(root, "ls-files", "-s", "--", *NATIVE_INPUTS).splitlines():
        meta, _, path = line.partition("\t")
        if not not_native(path, linux):
            mode, blob = meta.split()[:2]
            blobs[path] = blob
            if mode == "160000":
                links.add(path)
    for path in git(root, "ls-files", "--others", "--exclude-standard", "--", *NATIVE_INPUTS).splitlines():
        if not not_native(path, linux):
            blobs[path] = "-"
    files = sorted(p for p in blobs if p not in links)
    present = [p for p in files if (Path(root) / p).is_file()]
    for path in files:
        blobs[path] = "-"
    if present:
        hashes = git(root, "hash-object", "--stdin-paths", stdin="\n".join(present) + "\n").split()
        blobs.update(zip(present, hashes))
    return blobs


def runtime(linux=LINUX):
    return {"abi": "rust-studio-kernel", "platform": sys.platform, "shell": "cef" if linux else "tauri"}


def fingerprint(root, linux=LINUX, *, llm=False):
    """(fingerprint, inputs, runtime) of this checkout's native sources on this platform."""
    inputs, rt = native_blobs(root, linux), runtime(linux)
    rt["llm"] = llm
    text = json.dumps({"inputs": inputs, "runtime": rt}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:20], inputs, rt


def store(root):
    return main_checkout(root) / ".work" / "host"


def verify(folder, fp):
    """The host binary in `folder` when its manifest names `fp` and every file is there and whole, else None."""
    folder = Path(folder)
    meta = read_manifest(folder / MANIFEST)
    files = meta.get("files") if meta.get("fingerprint") == fp else None
    if not files or EXE not in files:
        return None
    for name, info in files.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != info["size"]:
            return None
    exe = folder / EXE
    return exe if digest(exe) == files[EXE]["sha256"] else None


def resolve_host(root, env):
    """POLYSPRITE_RUST_EXE as given when set, else the published build of this checkout's native sources."""
    if env.get("POLYSPRITE_RUST_EXE"):
        return Path(env["POLYSPRITE_RUST_EXE"])
    fp = fingerprint(root)[0]
    host = verify(store(root) / fp, fp)
    if host is None:
        raise RuntimeError(f"No build of this checkout's native sources ({fp}). Run `cargo xtask build`, or set "
                           f"POLYSPRITE_RUST_EXE to a polysprite.exe (published builds are in {store(root)}).")
    return host


def publish(root, fp, inputs, rt, files, previous=None):
    """Publish `files` ({name: source path}) as the host for `fp`, once; returns its binary. A file the same as
    in the `previous` host folder is hard-linked instead of copied (Chromium's runtime is half a gigabyte)."""
    folder = store(root) / fp
    if verify(folder, fp):
        return folder / EXE
    if folder.exists():
        raise SystemExit(f"[build] {folder} is incomplete or damaged: delete it and build again.")
    staging = folder.with_name(f"{fp}.part-{os.getpid()}")
    shutil.rmtree(staging, ignore_errors=True)
    listed = {}
    for name, source in files.items():
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        sha = digest(source)
        old = Path(previous) / name if previous else None
        if old and old.is_file() and old.stat().st_size == Path(source).stat().st_size and digest(old) == sha:
            os.link(old, target)
        else:
            shutil.copy2(source, target)
        listed[name] = {"size": target.stat().st_size, "sha256": sha}
    meta = {"fingerprint": fp, "runtime": rt, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "files": listed,
            "inputs": inputs}
    (staging / MANIFEST).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    try:
        staging.rename(folder)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if not verify(folder, fp):  # else another build published the same sources at the same moment
            raise
    return folder / EXE


def clean(root):
    """Removes the published builds but the newest, the one this checkout uses and Linux's `current`
    (`cargo xtask clean-builds`; nothing is removed on its own). A build a running app uses is kept."""
    folder = store(root)
    if not folder.is_dir():
        return []
    builds = [p for p in folder.iterdir() if p.is_dir() and not p.is_symlink() and (p / MANIFEST).is_file()]
    keep = {folder / fingerprint(root)[0]}
    if builds:
        keep.add(max(builds, key=lambda p: (p / MANIFEST).stat().st_mtime))
    if (folder / "current").is_symlink():
        keep.add(folder / os.readlink(folder / "current"))
    removed = []
    for path in builds + [p for p in folder.glob("*.part-*") if p.is_dir()]:
        if path in keep:
            continue
        doomed = path.with_name(path.name + ".removing")
        try:
            path.rename(doomed)  # fails on Windows while a program in it runs: then it stays whole
        except OSError:
            print(f"[clean] {path.name} is in use; kept")
            continue
        shutil.rmtree(doomed, ignore_errors=True)
        removed.append(path.name)
    return removed


def native_test_changes(root, base="main"):
    """Native inputs and Rust test runners changed since `base`: branch, staged, unstaged, deleted, untracked."""
    from run_affected_tests import changed_files
    changed = changed_files(root, base)
    return [p for p in changed if p in RUST_TEST_RUNNERS or (
        any(p == d or p.startswith(d + "/") for d in NATIVE_INPUTS) and not not_native(p, linux=True))]


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "fingerprint":
        print(fingerprint(here)[0])
    elif command == "clean":
        removed = clean(here)
        print(f"[clean] removed {len(removed)} build(s)" + (": " + ", ".join(removed) if removed else ""))
    elif command == "host":
        try:
            print(resolve_host(here, os.environ))
        except RuntimeError as error:
            raise SystemExit(str(error))
    else:
        raise SystemExit(__doc__)
