"""Builds this checkout's app and publishes it to the host store (`cargo xtask build`).

    python scripts/build_host.py [--debug] [--sdcpp] [--no-sync] [--package [folder]]

Windows builds src-tauri: polysprite.exe with the MSVC runtime DLLs beside it. Linux builds the CEF app in
src-tauri/cef: polysprite.bin with Chromium's runtime and a `polysprite` launcher beside it. The build goes to
`.work/host/<native fingerprint>/` in the main checkout (scripts/native_artifacts.py), where the test runners and
the GPU check find it. Built in the main checkout, it is also the app you start: polysprite.exe and runtime/ are
copied to the root on Windows, and `.work/host/current` (run_polysprite.sh) points at it on Linux; --no-sync skips
that. A worktree uses the main checkout's sd.cpp and SkinTokens builds while its native build inputs match main's.

Cargo compiles in one of the shared target folders in the main checkout (`.work/cache/build/<n>`), so the
dependencies compile once per slot rather than once per worktree; a build waits for a free slot, so no more
builds run at once on the machine than there are slots (POLYSPRITE_BUILD_SLOTS, default 2; Cargo's own
CARGO_BUILD_JOBS caps the cores each build uses). CARGO_TARGET_DIR, when set, is used instead.

--sdcpp rebuilds sd.cpp first (Windows; Linux always brings it up to date). --debug builds a debug binary in the
Cargo target folder without publishing it. --package (Linux) then makes the release folder from the published
build (scripts/package_steamos.sh, default dist/polysprite-steamos).
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import native_artifacts as store  # noqa: E402
import machine_slots  # noqa: E402
import native_cache  # noqa: E402
import runtime_dlls  # noqa: E402
from run_rust_tests import native_directory  # noqa: E402

WINDOWS = os.name == "nt"
LINUX = store.LINUX
SD_BUILD = "build-win-vk" if WINDOWS else "build-macos-metal" if sys.platform == "darwin" else "build-linux-vk"
SD_LIBRARY = "stable-diffusion.lib" if WINDOWS else "libstable-diffusion.a"
# MSVC misses these wrappers' locale dependency, so --sdcpp touches them before rebuilding.
SD_WRAPPERS = ("src/model/integrations/polysprite_paint.cpp", "src/model/integrations/anima.cpp")
# Chromium's runtime beside the Linux app; its SwiftShader and libvulkan.so.1 stay out, so the system's
# Vulkan driver (RADV on a Steam Deck) is the one used.
CEF_FILES = ("libcef.so", "icudtl.dat", "resources.pak", "chrome_100_percent.pak", "chrome_200_percent.pak",
             "v8_context_snapshot.bin", "chrome-sandbox")
LAUNCHER = """#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${GAMESCOPE_WAYLAND_DISPLAY:-}" ]; then
  export GTK_IM_MODULE=simple
fi
export XMODIFIERS=""
exec "$DIR/polysprite.bin" --ozone-platform=x11 "$@"
"""


def log(message):
    print(f"[build] {message}", flush=True)


def run(command, **kwargs):
    if subprocess.run([str(c) for c in command], **kwargs).returncode:
        raise SystemExit(f"[build] failed: {' '.join(str(c) for c in command)}")


def cargo_env(env):
    """bindgen's clang settings, the same for every Cargo command here: its build script reruns when they
    change, and that rebuilds bindgen, xatlas and polysprite (scripts/run_rust_tests.py uses this too)."""
    out = {}
    if not WINDOWS:
        return out
    if not env.get("LIBCLANG_PATH"):
        for folder in (r"C:\Program Files\LLVM\bin",
                       r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\x64\bin"):
            if Path(folder, "libclang.dll").is_file():
                out["LIBCLANG_PATH"] = folder
                break
    if not env.get("BINDGEN_EXTRA_CLANG_ARGS"):
        out["BINDGEN_EXTRA_CLANG_ARGS"] = "--target=x86_64-pc-windows-msvc"
    return out


def short_path(path):
    buffer = ctypes.create_unicode_buffer(1024)
    return buffer.value if ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, 1024) else str(path)


def remap_env(env, main_root):
    """Keeps this machine's folder names out of the binaries: rustc remaps the user, Cargo and main checkout
    folders (rustc uses the last match, so the most specific is last) and MSVC trims them from the C/C++ parts.
    The main checkout holds every worktree and build slot, and its folder is the same for all of them: Cargo
    rebuilds every dependency when these flags change, so they never name the worktree.
    A CARGO_ENCODED_RUSTFLAGS already set is kept."""
    home = Path.home()
    cargo_home = Path(env.get("CARGO_HOME") or home / ".cargo")
    out = {}
    if "CARGO_ENCODED_RUSTFLAGS" not in env:
        out["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
            f"--remap-path-prefix={folder}={name}"
            for folder, name in ((home, "user"), (cargo_home, "cargo"), (main_root, "polysprite")))
    if LINUX:
        maps = f"-ffile-prefix-map={home}=user -ffile-prefix-map={main_root}=polysprite"
        for key in ("CFLAGS", "CXXFLAGS"):
            out[key] = f"{env.get(key, '')} {maps}".strip()
    if WINDOWS:
        trims = dict.fromkeys([str(home), short_path(home), str(main_root)])
        out["CL"] = " ".join(["/Brepro", *(f'"/d1trimfile:{folder}\\\\"' for folder in trims)])
    return out


@contextlib.contextmanager
def build_slot(main_root):
    """The target folder of a free build slot, held until the build is published."""
    folder = main_root / ".work" / "cache" / "build"
    with machine_slots.slot(folder, "POLYSPRITE_BUILD_SLOTS", log) as n:
        yield folder / str(n)


def forget_local_crates(manifest, target, env):
    """Cargo judges the crates of this repository fresh by file times, and names them the same in every checkout:
    a slot that last built another checkout could keep that checkout's code. Their build output goes when the
    checkout changes; the dependencies stay."""
    last = target.with_suffix(".checkout")
    if last.is_file() and last.read_text(encoding="utf-8") == str(ROOT):
        return
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(manifest)], cwd=ROOT, env=env))
    local = sorted({package["name"] for package in meta["packages"] if package["source"] is None})
    if target.is_dir():
        run(["cargo", "clean", "--release", "--manifest-path", manifest, "--target-dir", target,
             *(arg for name in local for arg in ("-p", name))], cwd=ROOT, env=env)
        run(["cargo", "clean", "--manifest-path", manifest, "--target-dir", target,
             *(arg for name in local for arg in ("-p", name))], cwd=ROOT, env=env)
    last.write_text(str(ROOT), encoding="utf-8")


def sdcpp(main, env, rebuild):
    """The sd.cpp build folder this checkout links (its own, else main's while the inputs match), built when
    it has no library yet or --sdcpp asks; Linux always brings it up to date (scripts/build_sdcpp.py)."""
    try:
        folder = Path(native_directory(ROOT, main, env, "POLYSPRITE_SDCPP_BUILD_DIR",
                                       Path("third_party/sd.cpp") / SD_BUILD, SD_LIBRARY))
    except ValueError as error:
        raise SystemExit(f"[build] {error}")
    owner = folder.parents[2]
    if "POLYSPRITE_SDCPP_BUILD_DIR" in env:
        return folder
    if WINDOWS:
        if rebuild or not (folder / SD_LIBRARY).is_file():
            for wrapper in SD_WRAPPERS:
                if (folder.parent / wrapper).is_file():
                    os.utime(folder.parent / wrapper)
            log(f"sd.cpp ({owner})")
            run([sys.executable, ROOT / "scripts/build_sdcpp.py", owner], cwd=owner)
            os.utime(ROOT / "src-tauri/crates/gpu/build.rs")
    else:
        log(f"sd.cpp ({owner})")
        run([sys.executable, ROOT / "scripts/build_sdcpp.py", owner], cwd=owner)
    return folder


def cef_runtime(out):
    """{name: file} of Chromium's runtime from the CEF crate's build output (libcef.so without debug symbols)."""
    cef = out  # cef-dll-sys copies the runtime beside the binary, including when CEF_PATH is set.
    if not (cef / "libcef.so").is_file():
        found = sorted((out / "build").rglob("libcef.so"), key=lambda p: len(p.parts))
        if not found:
            raise SystemExit(f"[build] libcef.so not found under {out / 'build'}")
        cef = found[0].parent
    stripped = out / "libcef.stripped.so"
    if not stripped.is_file() or stripped.stat().st_mtime < (cef / "libcef.so").stat().st_mtime:
        if shutil.which("strip"):
            run(["strip", "--strip-debug", "-o", stripped, cef / "libcef.so"])
        else:
            shutil.copy2(cef / "libcef.so", stripped)
    files = {name: cef / name for name in CEF_FILES[1:] if (cef / name).is_file()}
    files["libcef.so"] = stripped
    files.update({f"locales/{p.name}": p for p in sorted((cef / "locales").glob("*"))})
    return files


def sync_windows(main, host):
    """polysprite.exe and runtime/ in the main checkout's root: the app you start. A running app locks them."""
    for name in [store.EXE, *runtime_dlls.host_files()]:
        source, target = host.parent / name, main / name
        if target.is_file() and store.digest(target) == store.digest(source):
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        except PermissionError:
            log(f"{target} is in use: close Polysprite and run `cargo xtask build` again to update it.")
            return


def point_current(main, fp):
    """.work/host/current -> this build: what run_polysprite.sh starts."""
    folder = store.store(main)
    link = folder / f".current-{os.getpid()}"
    link.unlink(missing_ok=True)
    link.symlink_to(fp)
    os.replace(link, folder / "current")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--debug", action="store_true", help="debug build in the Cargo target folder, not published")
    parser.add_argument("--sdcpp", action="store_true", help="rebuild sd.cpp first")
    parser.add_argument("--no-sync", action="store_true", help="don't update the app the main checkout starts")
    parser.add_argument("--package", nargs="?", const="", metavar="FOLDER", help="Linux: then the release folder")
    parser.add_argument("--llm", action="store_true", help="include the experimental built-in language engine")
    args = parser.parse_args(argv)
    if args.package is not None and args.llm:
        parser.error("Packages use the default build")
    if args.package is not None and not LINUX:
        parser.error("--package is the Linux release; Windows uses scripts\\package_release.ps1")
    if not shutil.which("cargo"):
        raise SystemExit("[build] Rust's cargo isn't on PATH: install Rust (https://rustup.rs), see docs/SETUP.md.")
    main_root = store.main_checkout(ROOT)
    env = dict(os.environ)
    env.update(cargo_env(env))
    if LINUX:
        log("ONNX Runtime")
        run([sys.executable, main_root / "scripts/fetch_ort_webgpu.py", main_root / "runtime/ort"], cwd=main_root)
    env["POLYSPRITE_SDCPP_BUILD_DIR"] = str(sdcpp(main_root, env, args.sdcpp))
    log("SkinTokens")
    run([sys.executable, ROOT / "scripts/build_skintokens.py", *(["--llm"] if args.llm else [])], cwd=ROOT, env=env)
    env["POLYSPRITE_SKINTOKENS_BUILD_DIR"] = str(native_cache.resolve(ROOT, env, args.llm))

    fp, inputs, rt = store.fingerprint(ROOT, llm=args.llm)
    manifest = ROOT / "src-tauri" / ("cef/Cargo.toml" if LINUX else "Cargo.toml")
    own = env.get("CARGO_TARGET_DIR")
    with contextlib.nullcontext(Path(own)) if own else build_slot(main_root) as target:
        if not own:
            forget_local_crates(manifest, target, env)
        out = target / ("debug" if args.debug else "release")
        log(f"app ({'debug' if args.debug else 'release'}, {target})")
        run(["cargo", "build", "--locked", "--manifest-path", manifest, "--target-dir", target,
             *(["--features", "llm"] if args.llm else []),
             *([] if args.debug else ["--release"]), *([] if LINUX else ["--bin", "polysprite"])],
            cwd=ROOT, env={**env, **remap_env(env, main_root)})
        if WINDOWS:
            runtime_dlls.stage(out)
        if store.fingerprint(ROOT, llm=args.llm)[0] != fp:
            raise SystemExit("[build] native sources changed during the build; build again.")
        if args.debug:
            print(out / ("polysprite.exe" if WINDOWS else "polysprite"))
            return 0

        if WINDOWS:
            files = {store.EXE: out / "polysprite.exe", **{name: out / name for name in runtime_dlls.host_files()}}
        else:
            launcher = out / "polysprite.launcher"
            launcher.write_text(LAUNCHER, encoding="utf-8", newline="\n")
            launcher.chmod(0o755)
            files = {store.EXE: out / "polysprite", "polysprite": launcher, **cef_runtime(out)}
        previous = store.store(ROOT) / "current"
        host = store.publish(ROOT, fp, inputs, rt, files, previous if previous.is_dir() else None)
    log(f"published {host.parent}")
    if ROOT == main_root and not args.no_sync:
        if WINDOWS:
            sync_windows(main_root, host)
        else:
            point_current(main_root, fp)
    if args.package is not None:
        log("package")
        package_env = dict(env, POLYSPRITE_CEF_BIN=str(host), CEF_PATH=str(host.parent),
                           POLYSPRITE_ORT_DIR=str(main_root / "runtime/ort"))
        run(["bash", ROOT / "scripts/package_steamos.sh", *([args.package] if args.package else [])],
            cwd=ROOT, env=package_env)
    print(host)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
