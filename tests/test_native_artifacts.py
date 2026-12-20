"""Artifact discovery, corruption rejection and change-aware gate regression checks."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import native_artifacts as artifacts
import native_cache
import run_tests


class LauncherTests(unittest.TestCase):
    def test_chromium_handles_text_in_both_steam_modes(self):
        script = Path(__file__).resolve().parents[1] / "scripts/launch_steamos.sh"
        lines = script.read_text().splitlines()
        self.assertIn("export GTK_IM_MODULE=simple", lines)
        self.assertIn('export XMODIFIERS=""', lines)
        self.assertNotIn("GAMESCOPE", script.read_text())


class NativeArtifactsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        subprocess.run(["git", "init", "-qb", "main", str(self.root)], check=True, capture_output=True)
        self.write("plugins/demo/plugin.js", "// baseline")
        self.write("src-tauri/src/lib.rs", "baseline")
        self.git("add", ".")
        self.git("-c", "user.name=Polysprite contributors", "-c", "user.email=contributors@example.invalid",
                 "commit", "-qm", "baseline")
        self.git("checkout", "-qb", "task")

    def test_official_vulkan_sdk_layout(self):
        config = self.write("Lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake", "")
        self.assertEqual(native_cache.spirv_headers_dir(self.root), config.parent)

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
        return path

    def test_application_change_inherits_native_validation_but_all_native_diff_states_trigger_it(self):
        self.write("plugins/demo/plugin.js", "// changed")
        self.assertFalse(run_tests.rust_required(self.root, self.root / "main", "main")[0])
        build_script = self.write("scripts/build_host.py", "changed native flags")
        self.assertIn("scripts/build_host.py", artifacts.native_test_changes(self.root))
        build_script.unlink()
        for embedded in ("app/ui/boot.html", "plugins/studio/docs/api.json"):
            path = self.write(embedded, "changed")
            self.assertIn(embedded, artifacts.native_test_changes(self.root))
            path.unlink()
        self.write("src-tauri/src/lib.rs", "changed")
        self.git("add", "src-tauri")
        self.git("-c", "user.name=Polysprite contributors", "-c", "user.email=contributors@example.invalid",
                 "commit", "-qm", "native change")
        self.assertEqual(artifacts.native_test_changes(self.root), ["src-tauri/src/lib.rs"])
        self.write("src-tauri/src/new.rs", "untracked")
        self.assertIn("src-tauri/src/new.rs", artifacts.native_test_changes(self.root))
        (self.root / "src-tauri/src/lib.rs").unlink()
        self.assertIn("src-tauri/src/lib.rs", artifacts.native_test_changes(self.root))
        self.assertTrue(run_tests.rust_required(self.root, self.root, "main")[0])
        with self.assertRaises(subprocess.CalledProcessError):
            artifacts.native_test_changes(self.root, "missing-baseline")

    def test_a_build_is_published_once_and_found_by_its_native_fingerprint(self):
        with self.assertRaises(RuntimeError):
            artifacts.resolve_host(self.root, {})
        fp, inputs, rt = artifacts.fingerprint(self.root)
        files = {artifacts.EXE: self.write("build/app", "compiled"), "runtime/lib": self.write("build/lib", "runtime")}
        host = artifacts.publish(self.root, fp, inputs, rt, files)
        self.assertEqual(host, self.root / ".work/host" / fp / artifacts.EXE)
        self.assertEqual(artifacts.resolve_host(self.root, {}), host)
        self.assertEqual(artifacts.publish(self.root, fp, inputs, rt, files), host)
        self.assertEqual(artifacts.resolve_host(self.root, {"POLYSPRITE_RUST_EXE": "given.exe"}), Path("given.exe"))
        again = artifacts.publish(self.root, "other", inputs, rt, files, previous=host.parent)
        self.assertEqual((again.parent / "runtime/lib").stat().st_ino, (host.parent / "runtime/lib").stat().st_ino)
        self.write("plugins/demo/plugin.js", "// not native")
        self.assertEqual(artifacts.resolve_host(self.root, {}), host)
        self.write("src-tauri/src/lib.rs", "changed")
        with self.assertRaisesRegex(RuntimeError, "cargo xtask build"):
            artifacts.resolve_host(self.root, {})

    def test_application_only_full_gate_keeps_http_and_browser_coverage_without_cargo(self):
        self.write("tests/plugins/sample.test.mjs", "// plugin test\n")
        env = {"POLYSPRITE_TEST_PYTHON": sys.executable}
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            self.assertEqual(kwargs["env"]["TEMP"], kwargs["env"]["TMP"])
            return SimpleNamespace(returncode=0)

        with patch.object(run_tests, "ROOT", self.root), \
                patch.object(run_tests, "prepare_environment", return_value=(self.root / "main", env)), \
                patch.object(run_tests, "rust_required", return_value=(False, [])), \
                patch.object(run_tests, "resolve_host", return_value=self.root / "verified.exe"), \
                patch.object(run_tests.subprocess, "run", side_effect=run), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_tests.main(["--e2e"]), 0)
        self.assertTrue(any("scripts/run_http_tests.py" in c for c in commands))
        self.assertTrue(any("tests/e2e/run.py" in c for c in commands))
        self.assertTrue(any("tests/kernel" in c for c in commands))
        self.assertTrue(any("node" == c[0] for c in commands))
        self.assertFalse(any("scripts/run_rust_tests.py" in c or "cargo" in c for c in commands))

    def test_native_only_validation_needs_no_installed_host(self):
        env = {"POLYSPRITE_TEST_PYTHON": sys.executable}
        with patch.object(run_tests, "ROOT", self.root), \
                patch.object(run_tests, "prepare_environment", return_value=(self.root / "main", env)), \
                patch.object(run_tests, "resolve_host", side_effect=AssertionError("No host is needed")), \
                patch.object(run_tests.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_tests.main(["--rust-only"]), 0)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][1:], ["scripts/run_rust_tests.py", ""])

    def test_native_manifest_requires_every_library_and_rejects_corruption(self):
        folder = self.root / "native"
        prefix, suffix = ("", ".lib") if os.name == "nt" else ("lib", ".a")
        backend = "ggml-metal" if sys.platform == "darwin" else "ggml-vulkan"
        names = ["revision.txt", "native/" + prefix + "skintokens" + suffix, "native/" + prefix + "llama" + suffix,
                 "native/" + ("skintokens-precision-check.exe" if os.name == "nt" else "skintokens-precision-check")]
        names += ["native/ggml/src/" + prefix + n + suffix for n in ("ggml", "ggml-base", "ggml-cpu")]
        names += ["native/ggml/src/" + backend + "/" + prefix + backend + suffix]
        paths = []
        for name in names:
            p = folder / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fixture")
            paths.append(p)
        identity = {"sources": {"bridge.cpp": "one"}, "sdk": "installed"}
        native_cache.record(folder, identity, paths)
        self.assertTrue(native_cache.verify(folder, identity["sources"], identity))
        self.assertFalse(native_cache.verify(folder, {"bridge.cpp": "changed"}))
        meta = json.loads((folder / "artifact.json").read_text())
        del meta["sha256"][names[-1]]
        (folder / "artifact.json").write_text(json.dumps(meta))
        self.assertFalse(native_cache.verify(folder, identity["sources"]))
        native_cache.record(folder, identity, paths)
        paths[-1].write_bytes(b"damaged")
        self.assertFalse(native_cache.verify(folder, identity["sources"]))

    def test_clean_keeps_the_newest_build_and_the_one_this_checkout_uses(self):
        fp, inputs, rt = artifacts.fingerprint(self.root)
        files = {artifacts.EXE: self.write("build/app", "compiled")}
        mine = artifacts.publish(self.root, fp, inputs, rt, files).parent
        old = artifacts.publish(self.root, "old", inputs, rt, files).parent
        newest = artifacts.publish(self.root, "newest", inputs, rt, files).parent
        os.utime(old / artifacts.MANIFEST, (1, 1))
        os.utime(mine / artifacts.MANIFEST, (2, 2))
        (mine.parent / "x.part-1").mkdir()
        self.assertEqual(sorted(artifacts.clean(self.root)), ["old", "x.part-1"])
        self.assertTrue(mine.is_dir() and newest.is_dir() and not old.exists())

    def test_a_damaged_or_partial_host_is_never_used(self):
        fp, inputs, rt = artifacts.fingerprint(self.root)
        host = artifacts.publish(self.root, fp, inputs, rt, {artifacts.EXE: self.write("build/app", "compiled")})
        host.write_bytes(b"replaced")
        with self.assertRaises(RuntimeError):
            artifacts.resolve_host(self.root, {})
        with self.assertRaises(SystemExit):
            artifacts.publish(self.root, fp, inputs, rt, {artifacts.EXE: self.root / "build/app"})


if __name__ == "__main__":
    unittest.main()
