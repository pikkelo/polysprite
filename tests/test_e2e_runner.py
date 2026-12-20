"""Runner scheduling and lifecycle checks, without loading models or launching a browser."""
import _thread
import contextlib
import io
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

E2E = Path(__file__).resolve().parent / "e2e"
sys.path.insert(0, str(E2E))
import run as runner


class CaseId:
    def __init__(self, name):
        self.name = name

    def id(self):
        return self.name


def fake_worker(worker, jobs, messages, stop, sandbox, artifacts, mode, headed):
    messages.put(("ready", worker, {"port": 19000 + worker, "sandbox": sandbox}))
    if mode == "crash":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        Path(artifacts, "child.pid").write_text(str(child.pid))
        os._exit(7)
    if mode == "interrupt":
        stop.wait(30)
        return
    while not stop.is_set():
        job = jobs.get()
        if job is None or stop.is_set():
            if mode == "cleanup-error":
                messages.put(("fatal", worker, "simulated cleanup failure"))
            return
        rep, ids, failfast = job
        time.sleep(0.02)
        failed = int(mode == "fail" and ids[0].startswith("sample.B."))
        error = int(mode == "error" and ids[0].startswith("sample.B."))
        xpass = int(mode == "xpass" and ids[0].startswith("sample.B."))
        messages.put(("result", worker, {"repeat": rep, "ids": ids, "tests": len(ids),
            "failed": failed, "errors": error, "xfail": 0, "skipped": 0, "xpass": xpass,
            "ok": not (failed or error or xpass), "records": [], "details": []}))
        if failfast and (failed or error or xpass):
            stop.set()
    if mode == "cleanup-error":
        messages.put(("fatal", worker, "simulated cleanup failure"))


class E2ERunnerTests(unittest.TestCase):
    def run_workers(self, mode="ok", repeat=1, workers=3, failfast=False, keep=False):
        folder = tempfile.TemporaryDirectory(prefix="e2e_runner_check_")
        self.addCleanup(folder.cleanup)
        run_dir = Path(folder.name)
        # A separate invocation must never delete pre-existing artifacts.
        sentinel = run_dir / "older-run.txt"
        sentinel.write_text("keep")
        ids = [CaseId(f"sample.{cls}.test_{n}") for cls in "ABCD" for n in range(2)]
        with contextlib.redirect_stdout(io.StringIO()):
            code = runner._parallel_runs(ids, workers, repeat, mode, False, failfast,
                                        str(run_dir), keep, worker_target=fake_worker)
        self.assertEqual(sentinel.read_text(), "keep")
        report = json.loads((run_dir / "results.json").read_text())
        self.assertEqual(report["exit_code"], code)
        if not keep:
            self.assertTrue(all(not Path(w["sandbox"]).exists() for w in report["workers"].values()))
        else:
            import shutil
            for worker in report["workers"].values():
                self.assertTrue(Path(worker["sandbox"]).is_dir())
                self.addCleanup(shutil.rmtree, worker["sandbox"], True)
        return code, report, run_dir

    def test_class_fixtures_stay_together_and_every_repeat_runs_exactly_once(self):
        code, report, _ = self.run_workers(repeat=2)
        self.assertEqual(code, 0)
        self.assertEqual(len({w["sandbox"] for w in report["workers"].values()}), 3)
        self.assertEqual(len({w["artifacts"] for w in report["workers"].values()}), 3)
        for repeat in (1, 2):
            actual = [name for r in report["results"] if r["repeat"] == repeat for name in r["ids"]]
            self.assertCountEqual(actual, report["selected"])
            for result in report["results"]:
                self.assertEqual(len({n.rsplit(".", 1)[0] for n in result["ids"]}), 1)

    def test_failures_errors_and_unexpected_passes_make_the_run_fail(self):
        for mode in ("fail", "error", "xpass"):
            with self.subTest(mode=mode):
                code, report, _ = self.run_workers(mode)
                self.assertEqual(code, 1)
                self.assertEqual(sum(r["tests"] for r in report["results"]), 8)

    def test_failfast_stops_repetitions_and_still_cleans_workers(self):
        code, report, _ = self.run_workers("fail", repeat=3, workers=1, failfast=True)
        self.assertEqual(code, 1)
        self.assertTrue(all(r["repeat"] == 1 for r in report["results"]))
        self.assertLess(sum(r["tests"] for r in report["results"]), 8)

    def test_cleanup_failure_turns_a_green_run_red(self):
        code, report, _ = self.run_workers("cleanup-error", workers=1)
        self.assertEqual(code, 1)
        self.assertTrue(any("simulated cleanup failure" in error for error in report["errors"]))

    def test_keep_preserves_each_private_sandbox(self):
        code, _, _ = self.run_workers(workers=2, keep=True)
        self.assertEqual(code, 0)

    def test_interrupt_returns_130_and_removes_sandboxes(self):
        timer = threading.Timer(1, _thread.interrupt_main)
        timer.start()
        try:
            code, report, _ = self.run_workers("interrupt", workers=2)
        finally:
            timer.cancel()
        self.assertEqual(code, 130)
        self.assertIn("Interrupted", report["errors"])

    @unittest.skipUnless(os.name == "nt", "Windows job object ownership")
    def test_crashed_worker_cannot_leave_a_child_process_running(self):
        code, report, run_dir = self.run_workers("crash", workers=1)
        self.assertEqual(code, 1)
        self.assertTrue(report["errors"])
        pid = int((run_dir / "worker-1" / "child.pid").read_text())
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        api.OpenProcess.restype = ctypes.c_void_p
        api.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        api.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = api.OpenProcess(0x100000, False, pid)
        if handle:
            try:
                self.assertEqual(api.WaitForSingleObject(handle, 0), 0, "worker child survived cleanup")
            finally:
                api.CloseHandle(handle)


if __name__ == "__main__":
    unittest.main()
