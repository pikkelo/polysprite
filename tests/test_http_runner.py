"""HTTP scheduling and process ownership checks using small synthetic suites."""
import _thread
import contextlib
import io
import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_http_tests as runner

PROBE = """
import json, os, tempfile, time
from pathlib import Path
folder = Path(os.environ['POLYSPRITE_HTTP_ARTIFACTS_DIR'])
started = time.time()
assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
assert 'POLYSPRITE_PLUGIN_MODELS_DIR' not in os.environ
root = Path(tempfile.gettempdir())
assert root.parent / 'data' == Path(os.environ['POLYSPRITE_DATA_DIR'])
(root / 'private.txt').write_text(__file__)
time.sleep(0.2)
(folder / 'probe.json').write_text(json.dumps({'start':started, 'end':time.time(), 'temp':str(root)}))
print('Synthetic suite completed')
"""


class HTTPRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="http_runner_check_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.artifacts = self.root / "results"
        self.artifacts.mkdir()
        (self.artifacts / "older-run.txt").write_text("keep")

    def suite(self, name, source=PROBE):
        path = self.root / (name + ".py")
        path.write_text(source, encoding="utf-8")
        return path

    def run_suites(self, suites, workers=2, keep=False, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            code = runner.run_suites(suites, workers, self.artifacts, keep, **kwargs)
        report = json.loads((self.artifacts / "results.json").read_text())
        self.assertEqual(report['exit_code'], code)
        self.assertEqual((self.artifacts / "older-run.txt").read_text(), "keep")
        for result in report['tasks']:
            if keep:
                import shutil
                self.addCleanup(shutil.rmtree, result['sandbox'], True)
                self.assertTrue(Path(result['sandbox']).is_dir())
            else:
                self.assertFalse(Path(result['sandbox']).exists())
        return code, report

    def test_hung_suite_has_a_deadline_and_does_not_skip_following_suites(self):
        hung = self.suite("hung", "import time; time.sleep(60)")
        good = self.suite("good", "print('finished')")
        code, report = self.run_suites([hung, good], workers=1, suite_timeout=2)
        self.assertEqual(code, 1)
        results = {r['suite']: r for r in report['results']}
        self.assertIn('deadline', results['hung.py']['error'])
        self.assertEqual(results['good.py']['return_code'], 0)

    def test_suites_overlap_in_private_temp_roots_and_each_runs_once(self):
        paths = [self.suite(f"suite_{i}") for i in range(4)]
        code, report = self.run_suites(paths)
        self.assertEqual(code, 0)
        self.assertCountEqual([r['suite'] for r in report['results']], [p.name for p in paths])
        self.assertEqual({r['worker'] for r in report['results']}, {1, 2})
        probes = [json.loads((Path(r['artifacts']) / 'probe.json').read_text()) for r in report['results']]
        self.assertEqual(len({p['temp'] for p in probes}), 4)
        self.assertTrue(any(a['start'] < b['end'] and b['start'] < a['end']
                            for i, a in enumerate(probes) for b in probes[i+1:]))

    def test_failure_and_exception_are_reported_without_skipping_other_suites(self):
        paths = [self.suite('good'), self.suite('failure', 'raise SystemExit(1)'),
                 self.suite('exception', 'raise RuntimeError("deliberate runner check")')]
        code, report = self.run_suites(paths)
        self.assertEqual(code, 1)
        self.assertEqual(len(report['results']), 3)
        self.assertEqual(sum(r['return_code'] != 0 for r in report['results']), 2)
        self.assertTrue(any('deliberate runner check' in (Path(r['artifacts'])/'suite.log').read_text()
                            for r in report['results']))

    def test_sequential_mode_and_keep(self):
        code, report = self.run_suites([self.suite('one'), self.suite('two')], workers=1, keep=True)
        self.assertEqual(code, 0)
        self.assertEqual({r['worker'] for r in report['results']}, {1})
        probes = [json.loads((Path(r['artifacts'])/'probe.json').read_text()) for r in report['results']]
        self.assertTrue(probes[0]['end'] <= probes[1]['start'])

    def test_interrupt_stops_active_workers_and_returns_130(self):
        paths = [self.suite('waiting', 'import time; time.sleep(60)')]
        timer = threading.Timer(1, _thread.interrupt_main)
        timer.start()
        try:
            code, report = self.run_suites(paths)
        finally:
            timer.cancel()
        self.assertEqual(code, 130)
        self.assertIn('Interrupted', report['errors'])
        self.assertEqual(len(report['tasks']), 1)

    @unittest.skipUnless(os.name == 'nt', 'Windows process tree ownership')
    def test_worker_crash_removes_its_child_and_fails_the_run(self):
        source = """
import os, subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
Path(os.environ['POLYSPRITE_HTTP_ARTIFACTS_DIR'], 'child.pid').write_text(str(child.pid))
os._exit(7)
"""
        code, report = self.run_suites([self.suite('crash', source)])
        self.assertEqual(code, 1)
        result = report['results'][0]
        self.assertEqual(result['return_code'], 7)
        self.assertIn('valid suite result', result['error'])
        pid = int((Path(result['artifacts'])/'child.pid').read_text())
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        api.OpenProcess.restype = ctypes.c_void_p
        api.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        api.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = api.OpenProcess(0x100000, False, pid)
        if handle:
            try:
                self.assertEqual(api.WaitForSingleObject(handle, 0), 0)
            finally:
                api.CloseHandle(handle)


if __name__ == '__main__':
    unittest.main()
