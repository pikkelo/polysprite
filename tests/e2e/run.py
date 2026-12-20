"""Run the Polysprite browser suite in isolated CPU workers (no network).

    cargo xtask e2e [options]
    <test python> tests/e2e/run.py [options]

Options:
    -k TEXT            only tests whose id contains TEXT (repeatable)
    -j N, --workers N  parallel workers (default: up to 4; headed defaults to 1)
    --repeat N         run the selection N times (flakiness check)
    --headed           show the browser
    --gpu-draw         let the browser draw on the GPU: faster and much less CPU, but pixels can differ between machines
    --keep             keep the sandbox folder (engine log, projects, exports) for a look afterwards
    --rust-exe P       the polysprite.exe to test (default: POLYSPRITE_RUST_EXE, then a verified published host)
    --list             list the tests and exit

The tests drive the real UI with Playwright (installed Microsoft Edge, channel "msedge") against a
sandbox `polysprite.exe --studio-server`: a free port (never 7865), temp data / projects / logs / exports / settings, no GPU
(CUDA_VISIBLE_DEVICES=-1), models folder read-only. The engine is always stopped and the sandbox
removed at the end, also on failure or Ctrl+C. Failure screenshots and console logs go to
a unique tests/e2e/_artifacts/run-*/worker-N/ folder (gitignored).

Like cargo xtask test, it fills in what isn't set: this checkout as POLYSPRITE_ROOT, main's Python, ORT
and test venv, verified kernels and host, and TEMP under <main>/.work/tmp. Every engine refuses to start
when it serves another checkout's ui/ and app/.

Playwright and the fixture tools live in the shared test venv, .work/venv/tests in the main checkout
(cargo xtask setup-python makes it); POLYSPRITE_TEST_PYTHON points at another Python that has them.
"""

import argparse
import json
import multiprocessing
from multiprocessing.connection import wait
import os
import queue
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

E2E_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(E2E_DIR))


def _test_python_candidates():
    env = os.environ.get("POLYSPRITE_TEST_PYTHON", "").strip()
    if env:
        yield env


def _ensure_playwright():
    try:
        import playwright  # noqa: F401

        return
    except ImportError:
        pass
    me = os.path.normcase(os.path.abspath(sys.executable))
    for cand in _test_python_candidates():
        if os.path.isfile(cand) and os.path.normcase(os.path.abspath(cand)) != me:
            sys.exit(subprocess.call([cand, os.path.abspath(__file__)] + sys.argv[1:]))
    print("[e2e] Playwright is not installed for this Python. Run cargo xtask setup-python once (needs the internet),\n"
          "      or set POLYSPRITE_TEST_PYTHON to a Python that has it.")
    sys.exit(2)


class _Result(unittest.TextTestResult):
    def __init__(self, stream, stop_event):
        super().__init__(stream, descriptions=False, verbosity=0)
        self.stop_event = stop_event
        self.records = []

    def stopTest(self, test):
        super().stopTest(test)
        if self.stop_event.is_set():
            self.stop()

    def startTest(self, test):
        self._t0 = time.time()
        super().startTest(test)

    def _line(self, status, test, extra=""):
        dt = time.time() - getattr(self, "_t0", time.time())
        self.records.append({"id": test.id(), "status": status, "seconds": round(dt, 3)})
        self.stream.writeln(f"  {status:<6} {dt:5.1f}s  {test.id().split('.', 1)[-1]}{extra}")
        self.stream.flush()

    def addSuccess(self, test):
        unittest.TestResult.addSuccess(self, test)
        self._line("ok", test)

    def addFailure(self, test, err):
        unittest.TestResult.addFailure(self, test, err)
        self._line("FAIL", test)

    def addError(self, test, err):
        unittest.TestResult.addError(self, test, err)
        self._line("ERROR", test)

    def addSkip(self, test, reason):
        unittest.TestResult.addSkip(self, test, reason)
        self._line("skip", test, f"  ({reason})")

    def addExpectedFailure(self, test, err):
        unittest.TestResult.addExpectedFailure(self, test, err)
        reason = getattr(getattr(test, test._testMethodName, None), "__known_bug__", "")
        self._line("xfail", test, f"  (known bug: {reason})" if reason else "")

    def addUnexpectedSuccess(self, test):
        unittest.TestResult.addUnexpectedSuccess(self, test)
        self._line("XPASS", test, "  (known-bug test passed: the bug looks fixed, drop @known_bug)")


def _iter_tests(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from _iter_tests(t)
        else:
            yield t


class _WorkerMessages:
    def __init__(self, connection):
        self.connection = connection

    def put(self, message):
        # A dedicated pipe cannot strand other workers behind a dead Queue writer's lock.
        self.connection.send(message)


def _message(receivers, timeout=0.2):
    ready = wait(list(receivers), timeout) if receivers else []
    if not ready:
        raise queue.Empty
    connection = ready[0]
    try:
        return connection.recv()
    except (EOFError, OSError):
        worker = receivers.pop(connection)
        connection.close()
        return "closed", worker, None


class _WorkerStream:
    def __init__(self, messages, worker):
        self.messages, self.worker = messages, worker

    def writeln(self, line=""):
        self.messages.put(("line", self.worker, line))

    def flush(self):
        pass


def _class_jobs(tests):
    # Group engine modes (`cpu_rig` first, then `dev`, then plain) to minimize server restarts,
    # and split large non-rig classes across workers to avoid single-worker long tails.
    groups = {}
    modes = {}
    for test in tests:
        cls_id = test.id().rsplit(".", 1)[0]
        groups.setdefault(cls_id, []).append(test.id())
        if cls_id not in modes:
            if getattr(test.__class__, "cpu_rig", False):
                modes[cls_id] = 0
            elif getattr(test.__class__, "dev", False):
                modes[cls_id] = 1
            else:
                modes[cls_id] = 2

    jobs = []
    for cls_id, ids in sorted(groups.items(), key=lambda kv: (modes[kv[0]], -len(kv[1]), kv[0])):
        if modes[cls_id] != 0 and len(ids) > 4:
            for i in range(0, len(ids), 4):
                jobs.append((modes[cls_id], ids[i:i + 4]))
        else:
            jobs.append((modes[cls_id], ids))
    jobs.sort(key=lambda item: (item[0], -len(item[1]), item[1][0]))
    return [ids for _mode, ids in jobs]


def _worker_entry(gate, target, args):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if os.name != "nt":
        os.setsid()
    gate.wait()  # the parent assigns the process job before any children are launched
    target(*args)


def _worker_main(worker, jobs, messages, stop, sandbox, artifacts, rust_exe, headed):
    # The parent handles Ctrl+C and gives every worker time to close its own resources.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TEMP"] = os.environ["TMP"] = tempfile.tempdir = os.path.join(sandbox, "tmp")
    os.makedirs(tempfile.tempdir, exist_ok=True)
    # Optional review screenshots must not collide between workers/repetitions either.
    for key in ("POLYSPRITE_E2E_SHOT_DIR", "POLYSPRITE_STAGE3D_SCREENSHOT"):
        if os.environ.get(key):
            original = os.environ[key]
            if key.endswith("SCREENSHOT"):
                folder, name = os.path.split(original)
                os.environ[key] = os.path.join(folder, os.path.basename(os.path.dirname(artifacts)), os.path.basename(artifacts), name)
                os.makedirs(os.path.dirname(os.environ[key]), exist_ok=True)
            else:
                os.environ[key] = os.path.join(original, os.path.basename(os.path.dirname(artifacts)), os.path.basename(artifacts))
    import harness as H
    H.ARTIFACTS_DIR = artifacts  # set before test modules import this constant
    rig_worker = None
    try:
        fixtures = os.path.join(sandbox, "fixtures")
        subprocess.run([sys.executable, os.path.join(E2E_DIR, "make_fixtures.py"), fixtures],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        models_root, models_note = H.choose_models_root(sandbox)
        port = H.free_port()
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        from rig_stand_in import RigStandIn
        rig_worker = RigStandIn()
        H.Suite.rig_worker_env = rig_worker.env
        H.Suite.engine = H.Engine(sandbox, port, models_root, rust_exe=rust_exe)
        H.Suite.sandbox, H.Suite.fixtures, H.Suite.headed = sandbox, fixtures, headed
        dt = H.Suite.engine.start()
        messages.put(("ready", worker, {"port": port, "sandbox": sandbox, "artifacts": artifacts,
            "pid": os.getpid(), "engine_pid": H.Suite.engine.proc.pid}))
        messages.put(("line", worker, f"engine up in {dt:.1f}s on port {port}; {models_note}"))
        loader = unittest.TestLoader()
        while not stop.is_set():
            job = jobs.get()
            if job is None or stop.is_set():
                break
            rep, ids, failfast = job
            result = _Result(_WorkerStream(messages, worker), stop)
            result.failfast = failfast
            unittest.TestSuite(loader.loadTestsFromName(name) for name in ids).run(result)
            # Fixture errors also appear here even if no test body ran.
            details = [(kind, test.id(), tb) for kind, items in
                       (("FAIL", result.failures), ("ERROR", result.errors)) for test, tb in items]
            messages.put(("result", worker, {"repeat": rep, "ids": ids, "tests": result.testsRun,
                "failed": len(result.failures), "errors": len(result.errors),
                "xfail": len(result.expectedFailures), "skipped": len(result.skipped),
                "xpass": len(result.unexpectedSuccesses), "ok": result.wasSuccessful(),
                "records": result.records, "details": details}))
            if failfast and not result.wasSuccessful():
                stop.set()
    except BaseException:
        messages.put(("fatal", worker, traceback.format_exc()))
        stop.set()
    finally:
        try:
            H.Suite.close_browser()
            if H.Suite.engine is not None:
                H.Suite.engine.stop()
            if rig_worker is not None:
                rig_worker.close()
            for source, name in ((os.path.join(sandbox, "engine.log"), "host.log"),
                                 (os.path.join(sandbox, "logs", "engine.log"), "engine.log")):
                if os.path.isfile(source):
                    shutil.copyfile(source, os.path.join(artifacts, name))
        except BaseException:
            messages.put(("fatal", worker, "Worker cleanup failed:\n" + traceback.format_exc()))
            stop.set()


def _stop_workers(processes, jobs, stop, process_job, receivers):
    stop.set()
    for _ in processes:
        jobs.put(None)
    # Give in-flight tests a chance to finish and run their tearDown; bound cancellation time.
    deadline = time.monotonic() + 10
    errors = []
    while any(p.is_alive() for p in processes) and time.monotonic() < deadline:
        try:
            kind, worker, data = _message(receivers)
        except queue.Empty:
            continue
        if kind == "fatal":
            errors.append(f"Worker {worker}: {data}")
    # Closing the Windows job also removes descendants of workers that already crashed.
    process_job.close()
    for process in processes:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.is_alive():
            process.kill()  # also covers a launch failure before assignment to the job
        process.join(5)
    # Pipes close when their worker exits, so even a partial write from a crashed worker ends in EOF.
    while receivers:
        try:
            kind, worker, data = _message(receivers)
        except queue.Empty:
            break
        if kind == "fatal":
            errors.append(f"Worker {worker}: {data}")
    for connection in receivers:
        connection.close()
    return errors


def _parallel_runs(tests, count, repeat, rust_exe, headed, failfast, run_dir, keep,
                   worker_target=_worker_main):
    from worker_processes import WorkerJob
    ctx = multiprocessing.get_context("spawn")
    jobs, stop = ctx.Queue(), ctx.Event()
    receivers = {}
    groups = _class_jobs(tests)
    count = min(count, len(groups))
    processes, sandboxes = [], []
    report = {"selected": [t.id() for t in tests], "workers": {}, "results": [], "errors": []}
    started = time.monotonic()
    rc = 1
    process_job = WorkerJob()
    try:
        for worker in range(1, count + 1):
            sandbox = tempfile.mkdtemp(prefix=f"polysprite_e2e_w{worker}_")
            sandboxes.append(sandbox)
            artifacts = os.path.join(run_dir, f"worker-{worker}")
            os.makedirs(artifacts)
            report["workers"][str(worker)] = {"sandbox": sandbox, "artifacts": artifacts}
            gate = ctx.Event()
            reader, writer = ctx.Pipe(duplex=False)
            receivers[reader] = worker
            process = ctx.Process(target=_worker_entry, args=(gate, worker_target,
                (worker, jobs, _WorkerMessages(writer), stop, sandbox, artifacts, rust_exe, headed)),
                name=f"e2e-worker-{worker}")
            process.start()
            processes.append(process)
            writer.close()
            process_job.assign(process)
            gate.set()
        print(f"[e2e] {len(tests)} tests x {repeat}; {count} isolated worker(s); artifacts: {run_dir}", flush=True)
        ok_all = True
        for rep in range(1, repeat + 1):
            print(f"[e2e] --- run {rep}/{repeat} ---", flush=True)
            for ids in groups:
                jobs.put((rep, ids, failfast))
            pending, results = len(groups), []
            t0 = time.monotonic()
            while pending:
                try:
                    kind, worker, data = _message(receivers)
                except queue.Empty:
                    exited = [p for p in processes if p.exitcode is not None]
                    if exited:
                        if not stop.is_set():
                            report["errors"].append("Worker exited before completing the run: " +
                                ", ".join(f"{p.name} ({p.exitcode})" for p in exited))
                        break
                    continue
                if kind == "line":
                    print(f"[w{worker}] {data}", flush=True)
                elif kind == "ready":
                    report["workers"][str(worker)].update(data)
                elif kind == "closed":
                    if not stop.is_set():
                        report["errors"].append(f"Worker {worker} closed before completing the run")
                    break
                elif kind == "fatal":
                    report["errors"].append(f"Worker {worker}: {data}")
                    stop.set()
                    break
                elif kind == "result":
                    pending -= 1
                    data["worker"] = worker
                    results.append(data)
                    report["results"].append(data)
                    for label, name, tb in data["details"]:
                        print(f"\n===== {label} [w{worker}]: {name}\n{tb}", flush=True)
                    if failfast and not data["ok"]:
                        stop.set()
            totals = {key: sum(r[key] for r in results) for key in
                      ("tests", "failed", "errors", "xfail", "skipped", "xpass")}
            complete = pending == 0
            ok = complete and all(r["ok"] for r in results) and not report["errors"]
            print(f"[e2e] run {rep}: {totals['tests']} tests in {time.monotonic() - t0:.0f}s: "
                  f"{totals['failed']} failed, {totals['errors']} errors, {totals['xfail']} known bugs, "
                  f"{totals['skipped']} skipped, {totals['xpass']} unexpected passes"
                  + ("" if complete else " (stopped before completion)"), flush=True)
            ok_all = ok_all and ok
            if not complete or (failfast and not ok):
                break
        rc = 0 if ok_all else 1
    except KeyboardInterrupt:
        print("\n[e2e] interrupted", flush=True)
        report["errors"].append("Interrupted")
        rc = 130
    except Exception:
        report["errors"].append(traceback.format_exc())
    finally:
        report["errors"].extend(_stop_workers(processes, jobs, stop, process_job, receivers))
        if report["errors"] and rc == 0:
            rc = 1
        for sandbox in sandboxes:
            if keep:
                print(f"[e2e] sandbox kept: {sandbox}")
                continue
            for _ in range(5):
                shutil.rmtree(sandbox, ignore_errors=True)
                if not os.path.exists(sandbox):
                    break
                time.sleep(0.2)
            if os.path.exists(sandbox):
                report["errors"].append(f"Could not remove sandbox: {sandbox}")
                if rc == 0:
                    rc = 1
        report.update(seconds=round(time.monotonic() - started, 3), exit_code=rc)
        with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        for error in report["errors"]:
            print(f"[e2e] {error}", flush=True)
        print(f"[e2e] total {report['seconds']:.0f}s; results: {run_dir}", flush=True)
        jobs.cancel_join_thread()
        jobs.close()
    return rc


def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Polysprite isolated browser workers")
    ap.add_argument("-k", action="append", default=[], help="only tests whose id contains this text")
    ap.add_argument("--test-file", action="append", default=[], help="exact test module filename (repeatable)")
    ap.add_argument("-j", "--workers", type=_positive, help="parallel workers (default: up to 4; headed: 1)")
    ap.add_argument("--repeat", type=_positive, default=1)
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--gpu-draw", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--rust", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rust-exe", default=None, help="explicit path to polysprite.exe")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--failfast", action="store_true")
    args = ap.parse_args(argv)
    if args.gpu_draw:
        os.environ["POLYSPRITE_E2E_GPU_DRAW"] = "1"  # the workers inherit it
    sys.path.insert(0, E2E_DIR)
    import harness as H
    H.checkout_env.prepare_environment()  # this checkout, main's runtimes and test venv, unless already set (as the gate does)
    _ensure_playwright()
    tests = list(_iter_tests(unittest.TestLoader().discover(E2E_DIR, pattern="test_*.py", top_level_dir=E2E_DIR)))
    # Broken discovery must fail even when a -k filter would otherwise hide it.
    broken = [t for t in tests if t.__class__.__name__ == "_FailedTest"]
    if broken:
        for t in broken:
            print(f"[e2e] could not import {t.id()}:\n{t._exception}")
        return 1
    if args.test_file:
        available = {t.id().split(".", 1)[0] + ".py" for t in tests}
        unknown = set(args.test_file) - available
        if unknown:
            ap.error("unknown browser test files: " + ", ".join(sorted(unknown)))
        tests = [t for t in tests if t.id().split(".", 1)[0] + ".py" in args.test_file]
    if args.k:
        tests = [t for t in tests if any(k in t.id() for k in args.k)]
    if args.list:
        for t in tests:
            print(t.id())
        return 0
    if not tests:
        print("[e2e] no tests selected")
        return 1
    rust_exe = args.rust_exe or H.find_rust_exe()
    if not rust_exe or not os.path.isfile(rust_exe):
        print("[e2e] no polysprite.exe found (set POLYSPRITE_RUST_EXE or pass --rust-exe)")
        return 2
    os.makedirs(H.ARTIFACTS_DIR, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix="run-", dir=H.ARTIFACTS_DIR)
    # Cap default headless Edge concurrency at 3 on Windows: 4+ browsers churning ~150
    # uncached requests/context across 200+ tests exceeds the 16k ephemeral TIME_WAIT pool.
    workers = args.workers or (1 if args.headed else min(3, os.cpu_count() or 1))
    with H.checkout_env.test_slot(min(workers, len(_class_jobs(tests))), "[e2e]"):
        return _parallel_runs(tests, workers, args.repeat, rust_exe, args.headed, args.failfast, run_dir, args.keep)


if __name__ == "__main__":
    sys.exit(main())
