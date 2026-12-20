"""Run CPU-safe Rust library and integration tests using a persistent, exclusively locked Cargo cache."""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import checkout_env
from worker_processes import WorkerJob

# Workspace paths and temporary directories deliberately do not partition the dependency cache.
BUILD_ENV = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER",
             "CARGO_BUILD_TARGET", "CARGO_BUILD_RUSTC", "LIBCLANG_PATH", "BINDGEN_EXTRA_CLANG_ARGS",
             "CC", "CXX", "AR", "CFLAGS", "CXXFLAGS", "INCLUDE", "LIB")


def main_checkout(root):
    value = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                    text=True).strip()
    return Path(value).resolve().parent


def native_inputs_match(root, main, sd_only=False):
    # An automatic fallback must not hide a task's changed native build inputs.
    paths = set()
    if sd_only:
        pins = [subprocess.check_output(["git", "-C", str(checkout), "ls-files", "-s", "--", "third_party/sd.cpp"])
                for checkout in (root, main)]
        if pins[0] != pins[1]:
            return False
    for checkout in (root, main):
        patterns = (("scripts/build_sdcpp*", "third_party/patches/sd_cpp*.patch") if sd_only else
                    ("scripts/build_skintokens.py", "scripts/build_sdcpp*", "src-tauri/crates/gpu/src/*.cpp",
                     "third_party/patches/*", "tests/gpu/*.cpp"))
        for pattern in patterns:
            paths.update(p.relative_to(checkout) for p in checkout.glob(pattern) if p.is_file())
    return all((root / p).is_file() and (main / p).is_file() and
               (root / p).read_bytes().replace(b"\r\n", b"\n") == (main / p).read_bytes().replace(b"\r\n", b"\n")
               for p in paths)


def native_directory(root, main, env, key, relative, artifact):
    if env.get(key):
        return str((root / env[key]).resolve())
    if (root / relative / artifact).is_file():
        return str((root / relative).resolve())
    if root != main and not native_inputs_match(root, main, key == "POLYSPRITE_SDCPP_BUILD_DIR"):
        raise ValueError(f"Native inputs differ from main. Build matching libraries and set {key} before testing.")
    return str((main / relative).resolve())


def prepare_env(root, main, supplied):
    env = dict(supplied)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    # The same bindgen settings as the app build, so switching between them rebuilds nothing.
    from build_host import cargo_env
    env.update(cargo_env(env))
    suffix = "build-win-vk" if os.name == "nt" else "build-macos-metal" if sys.platform == "darwin" else "build-linux-vk"
    env["POLYSPRITE_SDCPP_BUILD_DIR"] = native_directory(root, main, env, "POLYSPRITE_SDCPP_BUILD_DIR",
        Path("third_party/sd.cpp") / suffix, "stable-diffusion.lib" if os.name == "nt" else "libstable-diffusion.a")
    from native_cache import resolve
    env["POLYSPRITE_SKINTOKENS_BUILD_DIR"] = str(resolve(root, env))
    return env


def identity_for(main, env, rustc, cargo, extra=None):
    keys = set(BUILD_ENV)
    keys.update(k for k in env if k.startswith("CARGO_PROFILE_"))
    keys.update(k for k in env if k.startswith("CARGO_TARGET_") and k != "CARGO_TARGET_DIR")
    # Link-only directories/SDK selection are tracked by gpu/build.rs. Cargo can relink that
    # crate without discarding every compiled dependency when a native artifact changes.
    out = {"version": 3, "repository": str(main.resolve()), "rustc": rustc.strip(), "cargo": cargo.strip(),
           "profile": "release", "features": "workspace defaults; lib",
           "environment": {k: env[k] for k in sorted(keys) if k in env}}
    if extra is not None:
        out["extra"] = extra
    return out


def cache_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]


def registered_checkouts(main):
    output = subprocess.check_output(["git", "-C", str(main), "worktree", "list", "--porcelain", "-z"])
    return [Path(os.fsdecode(field[len(b"worktree "):])).resolve() for field in output.split(b"\0")
            if field.startswith(b"worktree ")]


def cache_location(root, main, env, checkouts=()):
    cache = Path(env.get("POLYSPRITE_RUST_TEST_CACHE_ROOT") or main / ".work/cache/rust-test").resolve()
    shared = cache.is_relative_to((main / ".work/cache").resolve())
    if not shared and any(cache.is_relative_to(path.resolve()) for path in (root, main, *checkouts)):
        raise ValueError("Keep the persistent Rust test cache in <repo>/.work/cache or outside every checkout.")
    if os.name == "nt" and cache.drive.casefold() != main.drive.casefold():
        raise ValueError("Keep the Rust test cache on the repository's drive.")
    return cache


@contextlib.contextmanager
def cache_lock(path, timeout=900):
    """An OS-owned lock: released on normal exit, exceptions, or death; never unlink the lock file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        started, announced = time.monotonic(), False
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if not announced:
                    print(f"[rust-tests] Waiting for cache lock: {path}", flush=True)
                    announced = True
                if time.monotonic() - started >= timeout:
                    raise TimeoutError(f"Rust test cache is busy: {path}") from exc
                time.sleep(0.1)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_UN)


def _cargo_entry(gate, command, root, env):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if os.name != "nt":
        os.setsid()
    gate.wait()  # parent assigns ownership before Cargo can spawn rustc or test executables
    raise SystemExit(subprocess.call(command, cwd=root, env=env))


def run_command(command, root, env):
    ctx = multiprocessing.get_context("spawn")
    gate, job = ctx.Event(), WorkerJob()
    process = ctx.Process(target=_cargo_entry, args=(gate, command, str(root), env), name="rust-test-cargo")
    code = 1
    try:
        process.start()
        job.assign(process)
        gate.set()
        while process.is_alive():
            process.join(0.2)
        code = process.exitcode
    except KeyboardInterrupt:
        print("\n[rust-tests] Interrupted; stopping owned build/test processes.", flush=True)
        code = 130
    finally:
        job.close()
        if process.pid is not None:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.is_alive():
                process.kill()
            process.join(10)
    return code


def source_hashes(root):
    """Content hash of every file Cargo watches by mtime. Path dependencies get the same unit hash in every
    checkout, so one bucket's fingerprints are shared by all of them."""
    if not (root / "src-tauri").is_dir():
        return {}
    files = subprocess.check_output(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z",
                                     "--", "src-tauri"]).split(b"\0")
    hashes = {}
    for name in map(os.fsdecode, filter(None, files)):
        path = root / name
        if path.is_file():
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def refresh_changed_sources(root, bucket):
    """Cargo calls a source fresh when it is older than the last build, whichever checkout made that build.
    Touch the files whose content differs from that build so they recompile; identical files stay untouched."""
    record = bucket / "sources.json"
    built = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    current = source_hashes(root)
    for name in [n for n, h in current.items() if built.get(n) != h]:
        os.utime(root / name)
    record.write_text(json.dumps(current), encoding="utf-8")


def run_cached(command, root, env, cache, identity, timeout=900):
    bucket = cache / cache_key(identity)
    started = time.monotonic()
    with cache_lock(bucket / "cache.lock", timeout):
        (bucket / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
        env = {**env, "CARGO_TARGET_DIR": str(bucket / "target"),
               "CARGO_BUILD_BUILD_DIR": str(bucket / "target")}
        refresh_changed_sources(root, bucket)
        # Cargo still checks its fingerprints on every invocation; no prebuilt-test shortcut or pass stamp.
        print(f"[rust-tests] Persistent target: {env['CARGO_TARGET_DIR']}", flush=True)
        code = run_command(command, root, env)
        result = {"exit_code": code, "seconds": round(time.monotonic() - started, 3),
                  "workspace": str(root), "command": command}
        (bucket / "last-run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[rust-tests] total {result['seconds']:.1f}s (including lock wait)", flush=True)
    return code


def msvc_env(env):
    """CEF's native part builds with CMake and Ninja, which need the Visual Studio tools on PATH."""
    if os.name != "nt":
        return env
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
    vcvars = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    output = subprocess.check_output(f'call "{vcvars}" >nul && set', shell=True, env=env, text=True,
                                     errors="replace")
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line[1:])


def package_dirs(root=ROOT):
    """{Cargo package name: its folder} for the workspace's packages."""
    manifests = [root / "src-tauri/Cargo.toml", *sorted((root / "src-tauri/crates").glob("*/Cargo.toml"))]
    out = {}
    for manifest in manifests:
        name = tomllib.loads(manifest.read_text(encoding="utf-8")).get("package", {}).get("name")
        if name:
            out[name] = manifest.parent
    return out


def test_command(name_filter="", packages=(), root=ROOT):
    """Library unit tests and every crate's integration tests (`tests/*.rs`) of the workspace or of `packages`,
    CPU-only: `sd_ffi` loads the native GPU libraries and stays in the approved GPU gate. Cargo refuses
    `--test '*'` when no package in scope has an integration test, so it is added only when one has."""
    scope = [arg for name in packages for arg in ("-p", name)] or ["--workspace"]
    dirs = package_dirs(root)
    in_scope = [dirs[name] for name in packages if name in dirs] if packages else dirs.values()
    integration = ["--test", "*"] if any(any((d / "tests").glob("*.rs")) for d in in_scope) else []
    command = ["cargo", "test", "--release", "--locked", "--manifest-path", "src-tauri/Cargo.toml", *scope,
               *(["--no-default-features"] if sys.platform == "linux" else []),
               "--lib", *integration, "--no-fail-fast", "--", "--skip", "sd_ffi"]
    return command + [name_filter] if name_filter else command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filter", nargs="?", default="", help="Rust test name filter, as in cargo xtask test -k")
    parser.add_argument("-p", "--package", action="append", default=[],
                        help="test only this Cargo package (repeatable; default: the whole workspace)")
    parser.add_argument("--show-cache", action="store_true", help="show resolved cache/settings without compiling")
    args = parser.parse_args(argv)
    try:
        main_repo = main_checkout(ROOT)
        env = prepare_env(ROOT, main_repo, os.environ)
        rustc = subprocess.check_output([env.get("RUSTC") or env.get("CARGO_BUILD_RUSTC") or "rustc", "-vV"],
                                        cwd=ROOT, env=env, text=True)
        cargo = subprocess.check_output(["cargo", "--version"], cwd=ROOT, env=env, text=True)
        identity = identity_for(main_repo, env, rustc, cargo)
        cache = cache_location(ROOT, main_repo, env, registered_checkouts(main_repo))
        if args.show_cache:
            print(json.dumps({"cache": str(cache), "bucket": cache_key(identity), "identity": identity}, indent=2))
            return 0
        with checkout_env.test_slot(os.cpu_count() or 2, "[rust-tests]"):  # Cargo uses every core
            code = run_cached(test_command(args.filter, args.package), ROOT, env, cache, identity)
            if code or args.filter or (args.package and "polysprite" not in args.package):
                return code
            # The SteamOS shell shares the desktop app's startup and window code: it must keep compiling.
            print("[rust-tests] Checking the SteamOS shell (src-tauri/cef)", flush=True)
            check = ["cargo", "check", "--release", "--locked", "--manifest-path", "src-tauri/cef/Cargo.toml"]
            return run_cached(check, ROOT, msvc_env(env), cache, identity)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"[rust-tests] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
