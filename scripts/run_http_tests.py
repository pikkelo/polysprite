"""Run CPU HTTP contract suites on isolated workers; use -j 1 for a sequential run.

Like scripts/run_tests.py, it fills in what isn't set (this checkout as POLYSPRITE_ROOT, main's ORT
and test venv, verified host, TEMP under <main>/.work/tmp), and every StudioServer refuses to
start when it serves another checkout's ui/ and plugins/."""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import checkout_env
from worker_processes import WorkerJob


def _suite_entry(gate, suite, sandbox, folder):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if os.name != "nt":
        os.setsid()
    gate.wait()  # acquire ownership before starting servers or stand-in workers
    tmp = Path(sandbox) / "tmp"
    tmp.mkdir()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
        TEMP=str(tmp), TMP=str(tmp), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1", POLYSPRITE_HTTP_ARTIFACTS_DIR=str(folder))
    tempfile.tempdir = str(tmp)
    # Also protect direct server probes, before their more specific sandbox overrides are applied.
    for key, sub in (("DATA_DIR", "data"), ("PROJECTS_DIR", "projects"), ("LOGS_DIR", "logs"),
                     ("EXPORTS_DIR", "exports"), ("SETTINGS_PATH", "settings.json"),
                     ("MODELS_ROOT", "models")):
        os.environ["POLYSPRITE_" + key] = str(Path(sandbox) / sub)
    # StudioServer chooses plugin models beneath its own fixture models root.
    os.environ.pop("POLYSPRITE_PLUGIN_MODELS_DIR", None)
    if os.environ.get("POLYSPRITE_E2E_SHOT_DIR"):
        os.environ["POLYSPRITE_E2E_SHOT_DIR"] = str(Path(folder) / "screenshots")
    code = 0
    started = time.monotonic()
    with open(Path(folder) / "suite.log", "w", encoding="utf-8", errors="replace", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            sys.argv = [str(suite), "--durations", "10"]
            sys.path.insert(0, str(Path(suite).parent))
            try:
                runpy.run_path(str(suite), run_name="__main__")
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                if isinstance(exc.code, str):
                    print(exc.code)
            except BaseException:
                traceback.print_exc()
                code = 1
    result = {"suite": Path(suite).name, "return_code": code,
              "seconds": round(time.monotonic() - started, 3)}
    Path(folder, "suite.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    raise SystemExit(code)


def _close_task(task):
    # Close the job even if its worker crashed, taking any orphaned servers with it.
    if task.get("closed"):
        return
    task["closed"] = True
    task["job"].close()
    process = task["process"]
    if process.pid is None:
        return
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.is_alive():
        process.kill()
    process.join(5)


SLOW_FIRST = {
    "test_paint_bake_generate.py": 0,
    "test_golden_replay.py": 1,
    "test_texture_refine_generate.py": 2,
    "test_knife_generate.py": 3,
    "test_plugin_authoring.py": 4,
}


def run_suites(suites, workers, run_dir, keep=False, target=_suite_entry, suite_timeout=600):
    ctx = multiprocessing.get_context("spawn")
    workers = min(workers, len(suites))
    # Start known slow suites and larger files first; then give each free slot the next suite.
    pending = iter(sorted(suites, key=lambda p: (SLOW_FIRST.get(p.name, 99), -p.stat().st_size, p.name)))
    active = {}
    tasks = []
    report = {"selected": [p.name for p in suites], "workers": workers, "tasks": [], "results": [], "errors": []}
    started = time.monotonic()
    code = 1

    def start(worker):
        suite = next(pending, None)
        if suite is None:
            return
        sandbox = Path(tempfile.mkdtemp(prefix=f"polysprite_http_w{worker}_"))
        folder = Path(run_dir) / f"worker-{worker}" / suite.stem
        folder.mkdir(parents=True)
        task = {"suite": suite.name, "worker": worker, "sandbox": str(sandbox), "started": time.monotonic(),
                "artifacts": str(folder), "job": WorkerJob()}
        tasks.append(task)
        gate = ctx.Event()
        process = ctx.Process(target=target, args=(gate, suite, sandbox, folder),
                              name=f"http-worker-{worker}")
        task["process"] = process
        task["gate"] = gate  # Linux reopens it by name in the child, so it must outlive start()
        process.start()
        report["tasks"].append({"suite": suite.name, "worker": worker, "pid": process.pid,
                                "sandbox": str(sandbox), "artifacts": str(folder)})
        task["job"].assign(process)
        active[worker] = task
        gate.set()
        print(f"[http w{worker}] START {suite.name}", flush=True)

    try:
        print(f"[tests] HTTP {len(suites)} suites; {workers} isolated worker(s); artifacts: {run_dir}", flush=True)
        for worker in range(1, workers + 1):
            start(worker)
        while active:
            for worker, task in list(active.items()):
                process = task["process"]
                if process.exitcode is None:
                    if time.monotonic() - task["started"] < suite_timeout:
                        continue
                    task["timed_out"] = True
                    _close_task(task)
                process.join()
                path = Path(task["artifacts"]) / "suite.json"
                try:
                    result = json.loads(path.read_text(encoding="utf-8"))
                    if result["return_code"] != process.exitcode:
                        raise ValueError("suite result disagrees with worker exit code")
                except (OSError, ValueError, KeyError):
                    result = {"suite": task["suite"], "return_code": process.exitcode or 1,
                              "seconds": None, "error": "Worker exited without a valid suite result"}
                if task.get("timed_out"):
                    result.update(return_code=1, seconds=round(time.monotonic() - task["started"], 3),
                                  error=f"Suite exceeded {suite_timeout:g}s deadline; owned processes stopped")
                result.update(worker=worker, pid=process.pid, sandbox=task["sandbox"], artifacts=task["artifacts"])
                report["results"].append(result)
                _close_task(task)
                del active[worker]
                status = "PASS" if result["return_code"] == 0 else "FAIL"
                elapsed = f"{result['seconds']:.1f}s" if result["seconds"] is not None else "worker error"
                print(f"[http w{worker}] {status} {task['suite']} ({elapsed})", flush=True)
                if result["return_code"]:
                    if result.get("error"):
                        print(f"[http w{worker}] {result['error']}", flush=True)
                    log = Path(task["artifacts"]) / "suite.log"
                    if log.exists():
                        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-45:]), flush=True)
                start(worker)
            time.sleep(0.05)
        code = 0 if len(report["results"]) == len(suites) and all(
            r["return_code"] == 0 for r in report["results"]) else 1
    except KeyboardInterrupt:
        print("\n[tests] HTTP interrupted", flush=True)
        report["errors"].append("Interrupted")
        code = 130
    except Exception:
        report["errors"].append(traceback.format_exc())
    finally:
        for task in tasks:
            if "process" in task:
                _close_task(task)
            else:
                task["job"].close()
        for task in tasks:
            sandbox = Path(task["sandbox"])
            if keep:
                print(f"[tests] HTTP sandbox kept: {sandbox}", flush=True)
                continue
            # Preserve logs from startup failures or deliberately crashed probes before removing their sandbox.
            try:
                for source in sandbox.rglob("*.log"):
                    dest = Path(task["artifacts"]) / "remaining-logs" / source.relative_to(sandbox)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, dest)
            except OSError as exc:
                report["errors"].append(f"Could not preserve logs for {task['suite']}: {exc}")
            for _ in range(5):
                shutil.rmtree(sandbox, ignore_errors=True)
                if not sandbox.exists():
                    break
                time.sleep(0.2)
            if sandbox.exists():
                report["errors"].append(f"Could not remove sandbox: {sandbox}")
        if report["errors"] and code == 0:
            code = 1
        report.update(seconds=round(time.monotonic() - started, 3), exit_code=code)
        Path(run_dir, "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        failed = [r["suite"] for r in report["results"] if r["return_code"]]
        for error in report["errors"]:
            print(f"[tests] HTTP {error}", flush=True)
        if failed:
            print(f"[tests] HTTP suites failed: {', '.join(failed)}", flush=True)
        if code == 0:
            print(f"[tests] {len(suites)} HTTP contract suites passed", flush=True)
        print(f"[tests] HTTP total {report['seconds']:.0f}s; results: {run_dir}", flush=True)
    return code


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--workers", type=_positive, default=min(8, max(4, (os.cpu_count() or 4) // 2)))
    parser.add_argument("-k", action="append", default=[], help="only suite filenames containing this text")
    parser.add_argument("--test-file", action="append", default=[], help="exact suite filename (repeatable)")
    parser.add_argument("--keep", action="store_true", help="keep private suite sandboxes")
    parser.add_argument("--suite-timeout", type=_positive, default=600, help="deadline per CPU suite in seconds")
    parser.add_argument("--list", action="store_true", help="list selected suite filenames")
    args = parser.parse_args(argv)
    suites = sorted((ROOT / "tests/parity").glob("test_*.py"))
    if args.test_file:
        unknown = set(args.test_file) - {p.name for p in suites}
        if unknown:
            parser.error("unknown HTTP test files: " + ", ".join(sorted(unknown)))
        suites = [p for p in suites if p.name in args.test_file]
    if args.k:
        suites = [p for p in suites if any(text in p.name for text in args.k)]
    if not suites:
        print("[tests] No HTTP contract suites selected.")
        return 1
    if args.list:
        print("\n".join(p.name for p in suites))
        return 0
    # This checkout's root, main's runtimes, and verified host, as scripts/run_tests.py sets them.
    checkout_env.prepare_environment()
    os.environ.setdefault("POLYSPRITE_RUST_EXE", str(checkout_env.find_host()))
    artifacts = ROOT / "tests/e2e/_artifacts/http"
    artifacts.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=artifacts))
    with checkout_env.test_slot(min(args.workers, len(suites)), "[tests]"):
        return run_suites(suites, args.workers, run_dir, args.keep, suite_timeout=args.suite_timeout)


if __name__ == "__main__":
    sys.exit(main())
