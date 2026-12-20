"""CPU gate with automatic worktree setup and change-aware Rust validation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import machine_slots
from native_artifacts import main_checkout, native_test_changes, resolve_host

ROOT = Path(__file__).resolve().parents[1]


def prepare_environment(root, supplied):
    env = dict(supplied)
    main = main_checkout(root)
    env.update(CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", POLYSPRITE_ROOT=str(root))
    ort = Path(root) / "runtime/ort" if (Path(root) / "runtime/ort").is_dir() else main / "runtime/ort"
    if ort.is_dir():
        env.setdefault("POLYSPRITE_ORT_DIR", str(ort))
    # Shared test venv for pytest / Playwright / HTTP contract runners.
    venv = main / ".work/venv/tests"
    env.setdefault("POLYSPRITE_TEST_PYTHON", str(venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")))
    return main, env


def rust_required(root, main, base, force=False):
    if force or Path(root).resolve() == Path(main).resolve():
        return True, ["explicit native validation" if force else "main checkout"]
    changes = native_test_changes(root, base)
    return bool(changes), changes


def finish(failed, timings, started):
    report(timings, started)
    if failed:
        print("[tests] failed: " + ", ".join(failed), file=sys.stderr, flush=True)
        return 1
    print("[tests] all passed", flush=True)
    return 0


def report(timings, started):
    for label, seconds in timings:
        print(f"[tests] {label}: {seconds:.1f}s", flush=True)
    print(f"[tests] total: {time.monotonic() - started:.1f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", action="store_true", help="run boundary, kernel guard, dev security gate and JS plugin unit tests")
    parser.add_argument("--e2e", action="store_true")
    parser.add_argument("--rust", action="store_true", help="run the Rust unit and integration tests too, with every other suite (--rust-only: Rust alone)")
    parser.add_argument("--rust-only", action="store_true", help="run Rust unit and integration tests without HTTP/browser setup")
    parser.add_argument("--base", default="main", help="validated branch baseline for native inputs")
    parser.add_argument("-k", default="", help="run only matching Rust tests")
    args = parser.parse_args(argv)
    if args.app and (args.rust_only or args.k or args.rust):
        parser.error("--app cannot be combined with native test options")
    machine_slots.lower_priority()
    started, timings, failed = time.monotonic(), [], []
    try:
        main_repo, env = prepare_environment(ROOT, os.environ)
        native_only = args.rust_only or bool(args.k)
        required, reasons = (False, []) if args.app else rust_required(ROOT, main_repo, args.base, args.rust or native_only)
        scratch = main_repo / ".work/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        # A test server that still holds a log must not hide which suites failed.
        with tempfile.TemporaryDirectory(prefix="g-", dir=scratch, ignore_cleanup_errors=True) as tmp:
            env.update(TEMP=tmp, TMP=tmp)
            python = env["POLYSPRITE_TEST_PYTHON"]

            # A failing suite doesn't stop the rest: one run shows every failure, so no suite goes
            # unchecked behind an earlier one.
            def run(label, command):
                print(f"[tests] {label}", flush=True)
                phase = time.monotonic()
                result = subprocess.run(command, cwd=ROOT, env=env)
                timings.append((label, time.monotonic() - phase))
                if result.returncode:
                    print(f"[tests] {label} failed (exit {result.returncode})", flush=True)
                    failed.append(label)

            if native_only:
                run("Rust unit and integration tests", [python, "scripts/run_rust_tests.py", args.k])
                return finish(failed, timings, started)
            if not args.app:
                env["POLYSPRITE_RUST_EXE"] = str(resolve_host(ROOT, env))
                print(f"[tests] Verified host: {env['POLYSPRITE_RUST_EXE']}", flush=True)
            run("Studio Kernel boundary", [python, "scripts/check_boundary.py"])
            run("Kernel contract guards and dev security gates",
                [python, "-m", "pytest", "tests/kernel", "tests/dev", "-q", "-p", "no:cacheprovider"])
            plugin_tests = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests/plugins").glob("*.test.mjs"))
            if plugin_tests:
                run("JS plugin tests", ["node", "--import", "./tests/plugins/library_paths.mjs", "--test", *plugin_tests])
            if args.app:
                return finish(failed, timings, started)
            with machine_slots.test_slot(main_repo, 8, lambda message: print(f"[tests] {message}", flush=True), env):
                if required:
                    print("[tests] Native validation: " + ", ".join(reasons), flush=True)
                    run("Rust unit and integration tests", [python, "scripts/run_rust_tests.py", args.k])
                else:
                    print(f"[tests] Native inputs unchanged from {args.base}; inheriting its Rust validation.", flush=True)
                # Run browser contracts before the high-churn HTTP/acceptance suites so Windows'
                # ephemeral TIME_WAIT pool starts empty when headless Edge opens ~150 assets/test.
                if args.e2e:
                    run("Browser contracts", [python, "-u", "tests/e2e/run.py"])
                run("HTTP parity contracts", [python, "-u", "scripts/run_http_tests.py"])
                run("Acceptance contracts",
                    [python, "-m", "pytest", "tests/acceptance", "-n", "8", "--dist", "worksteal", "-q",
                     "-p", "no:cacheprovider", f"--basetemp={Path(tmp) / 'a'}"])
        return finish(failed, timings, started)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        report(timings, started)
        print(f"[tests] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
