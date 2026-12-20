"""Test selection, Git change discovery and execution contracts; no app imports or models."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_affected_tests as affected


class AffectedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="affected_check_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (
            "tests/kernel/test_contract_guards.py",
            "tests/plugins/test_feature.test.mjs",
            "tests/plugins/test_other.test.mjs",
            "tests/parity/test_feature_http.py",
            "tests/e2e/test_feature_ui.py",
            "tests/acceptance/test_feature_flow.py",
            "tests/dev/test_gates.py",
            "tests/test_runner.py",
        ):
            self.write(name, "# test fixture\n")
        self.write("src-tauri/Cargo.toml", '[workspace]\nmembers = ["crates/k"]\n\n[package]\nname = "app"\n')
        self.write("src-tauri/crates/k/Cargo.toml", '[package]\nname = "k"\n')
        self.write("src-tauri/crates/k/src/lib.rs", "// kernel fixture\n")
        self.write("plugins/feature/plugin.js", "// plugin fixture\n")
        self.write("ui/feature.js", "// isolated UI fixture\n")
        self.config = {
            "version": 1,
            "rules": [
                {
                    "name": "feature plugin",
                    "paths": ["plugins/feature/*"],
                    "tests": {"plugins": ["tests/plugins/test_feature.test.mjs"]},
                },
                {
                    "name": "other plugin",
                    "paths": ["plugins/other/*"],
                    "tests": {"plugins": ["tests/plugins/test_other.test.mjs"]},
                },
                {"name": "UI", "paths": ["ui/*"], "tests": {"browser": ["tests/e2e/test_feature_ui.py"]}},
                {"name": "docs", "paths": ["docs/*"], "tests": {}},
                {"name": "crate k", "paths": ["src-tauri/crates/k/**"], "tests": {"rust": ["k", "app"]}},
            ],
        }
        self.save_config()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def save_config(self):
        self.write("tests/affected_tests.json", json.dumps(self.config))

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.root), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def commit(self):
        self.git("add", ".")
        self.git(
            "-c", "core.hooksPath=.git/no-hooks",
            "-c", "commit.gpgsign=false",
            "-c", "user.name=Test fixture",
            "-c", "user.email=fixture@example.invalid",
            "commit", "-m", "fixture",
        )

    def test_changed_test_selects_test_modules_that_import_its_helpers(self):
        self.write("tests/e2e/test_importer.py", "from test_feature_ui import helper\n")
        plan = affected.select_tests(self.root, ["tests/e2e/test_feature_ui.py"])
        self.assertEqual(plan["tests"]["browser"], ["tests/e2e/test_feature_ui.py", "tests/e2e/test_importer.py"])
        self.assertFalse(plan["tests"]["plugins"])
        self.assertFalse(plan["uncovered"])

    def test_unmapped_files_get_the_fast_checks_and_are_named(self):
        for path in ("src-tauri/crates/studio-kernel/src/lib.rs", "src-tauri/src/main.rs", "new_feature.py"):
            with self.subTest(path=path):
                self.write(path, "// shared source")
                plan = affected.select_tests(self.root, [path])
                self.assertIn(path, plan["uncovered"][0])
                commands = affected.commands_for(plan, self.root, "test-python", "test-python")
                self.assertEqual([c["kind"] for c in commands], ["boundary", "kernel", "dev", "plugins"])

    def test_deleted_files_and_renamed_sources_cannot_silently_disappear(self):
        for path in ("plugins/feature/deleted.js", "tests/plugins/test_deleted.test.mjs"):
            plan = affected.select_tests(self.root, [path])
            self.assertIn(path, plan["uncovered"][0])

    def test_missing_stale_invalid_mapping_and_syntax_errors_are_reported(self):
        for mode in ("missing", "stale", "invalid", "syntax"):
            with self.subTest(mode=mode):
                self.save_config()
                if mode == "missing":
                    (self.root / "tests/affected_tests.json").unlink()
                elif mode == "stale":
                    self.config["rules"][0]["tests"]["plugins"] = ["tests/plugins/test_missing.test.mjs"]
                    self.save_config()
                elif mode == "invalid":
                    self.write("tests/affected_tests.json", "{broken")
                else:
                    self.write("tests/kernel/test_contract_guards.py", "def broken(:")
                plan = affected.select_tests(self.root, ["plugins/feature/plugin.js"])
                self.assertTrue(plan["uncovered"])
                self.assertEqual(len(plan["tests"]["plugins"]), 2)
                self.config["rules"][0]["tests"]["plugins"] = ["tests/plugins/test_feature.test.mjs"]

    def test_docs_and_no_changes_select_no_tests(self):
        self.assertFalse(any(affected.select_tests(self.root, [])["tests"].values()))
        self.write("docs/notes.md", "Documentation")
        plan = affected.select_tests(self.root, ["docs/notes.md"])
        self.assertFalse(plan["uncovered"])
        self.assertFalse(any(plan["tests"].values()))

    def test_escape_paths_are_rejected_and_windows_paths_normalize(self):
        with self.assertRaises(ValueError):
            affected.select_tests(self.root, ["../outside.py"])
        plan = affected.select_tests(self.root, ["ui\\feature.js"])
        self.assertEqual(plan["changed"], ["ui/feature.js"])

    def test_first_matching_rule_wins_and_union_has_no_duplicate_test_files(self):
        self.config["rules"].append({"name": "broad UI", "paths": ["ui/*"], "tests": {}, "uncovered": "pick some"})
        self.save_config()
        self.write("ui/other.js", "")
        plan = affected.select_tests(self.root, ["ui/feature.js", "ui/feature.js", "ui/other.js"])
        self.assertFalse(plan["uncovered"])
        self.assertEqual(plan["tests"]["browser"], ["tests/e2e/test_feature_ui.py"])
        self.assertTrue(plan["reasons"]["tests/e2e/test_feature_ui.py"])

    def test_git_includes_branch_index_working_untracked_rename_and_deletion(self):
        self.git("init", "-b", "main")
        self.write(".gitignore", "ignored.txt\n")
        self.write("base.py", "base")
        self.write("rename.py", "rename")
        self.commit()
        self.git("checkout", "-b", "feature")
        self.write("committed.py", "branch")
        self.commit()
        self.write("base.py", "staged")
        self.git("add", "base.py")
        self.write("base.py", "base")  # index change remains even though working content equals baseline
        self.git("mv", "rename.py", "renamed.py")
        self.write("untracked.py", "new")
        self.write("ignored.txt", "ignored")
        (self.root / "ui/feature.js").unlink()
        paths = affected.changed_files(self.root)
        for expected in ("base.py", "committed.py", "rename.py", "renamed.py", "untracked.py", "ui/feature.js"):
            self.assertIn(expected, paths)
        self.assertNotIn("ignored.txt", paths)
        with self.assertRaises(subprocess.CalledProcessError):
            affected.changed_files(self.root, "missing-base")

    def test_commands_use_exact_module_filters(self):
        plan = affected.select_tests(self.root, ["plugins/feature/plugin.js", "ui/feature.js"])
        commands = affected.commands_for(plan, self.root, "test-python", "test-python")
        plugins = next(c for c in commands if c["kind"] == "plugins")
        self.assertEqual(plugins["argv"], ["node", "--import", "./tests/plugins/library_paths.mjs", "--test", "tests/plugins/test_feature.test.mjs"])
        browser = next(c for c in commands if c["kind"] == "browser")
        self.assertEqual(browser["argv"][-2:], ["--test-file", "test_feature_ui.py"])

    def test_rust_rules_name_packages(self):
        plan = affected.select_tests(self.root, ["src-tauri/crates/k/src/lib.rs"])
        self.assertFalse(plan["uncovered"])
        self.assertEqual(plan["tests"]["rust"], ["app", "k"])
        commands = affected.commands_for(plan, self.root, "test-python", "test-python")
        self.assertEqual(commands, [{"kind": "rust", "argv": [
            "test-python", "scripts/run_rust_tests.py", "--package", "app", "--package", "k"]}])
        self.config["rules"][-1]["tests"]["rust"] = ["missing-package"]
        self.save_config()
        self.assertTrue(affected.select_tests(self.root, ["src-tauri/crates/k/src/lib.rs"])["uncovered"])

    def test_dev_gate_tests_run_under_pytest(self):
        plan = affected.select_tests(self.root, ["tests/dev/test_gates.py"])
        commands = affected.commands_for(plan, self.root, "test-python", "test-python")
        self.assertEqual(commands, [{"kind": "dev", "argv": [
            "test-python", "-m", "pytest", "tests/dev/test_gates.py", "-q", "-p", "no:cacheprovider"]}])

    def test_repository_mapping_points_at_suites_that_exist(self):
        root = Path(affected.ROOT)
        config = json.loads((root / "tests/affected_tests.json").read_text(encoding="utf-8"))
        inventory = affected._inventory(root)
        for rule in config["rules"]:
            for group, patterns in rule["tests"].items():
                for pattern in patterns:
                    with self.subTest(rule=rule["name"], pattern=pattern):
                        self.assertTrue([p for p in inventory[group] if affected.fnmatch.fnmatchcase(p, pattern)])
            for pattern in rule["paths"]:
                with self.subTest(rule=rule["name"], path=pattern):
                    self.assertTrue(any(root.glob(pattern.replace("**", "**/*") if pattern.endswith("**") else pattern)),
                                    f"{pattern} names no file")
        for path, group in (("src-tauri/crates/studio-kernel/src/undo.rs", "rust"),
                            ("plugins/lowpoly/lib/rig.js", "plugins"),
                            ("app/ui/js/frame/ps_frame.js", "kernel"),
                            ("scripts/check_security_diff.py", "dev")):
            with self.subTest(path=path):
                plan = affected.select_tests(root, [path])
                self.assertFalse(plan["uncovered"])
                self.assertTrue(plan["tests"][group])
        plan = affected.select_tests(root, ["plugins/anima/lib/models.js"])
        self.assertIn("tests/acceptance/platform/test_setup_platform.py", plan["tests"]["acceptance"])

    def test_execution_propagates_failures(self):
        commands = [{"kind": "plugins", "argv": ["node", "a"]}, {"kind": "kernel", "argv": ["python", "b"]}]
        for codes, expected in (([0, 0], 0), ([0, 2], 2), ([1], 1)):
            with self.subTest(codes=codes), patch.object(affected.subprocess, "run") as run:
                run.side_effect = [subprocess.CompletedProcess([], code) for code in codes]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(affected.execute(commands, self.root, {}), expected)

    def test_plugin_changes_include_common_contracts(self):
        self.config["common_plugins"] = {"kernel": ["tests/kernel/test_contract_guards.py"]}
        self.save_config()
        plan = affected.select_tests(self.root, ["plugins/feature/plugin.js"])
        self.assertIn("tests/kernel/test_contract_guards.py", plan["tests"]["kernel"])
        self.assertFalse(plan["uncovered"])
        self.write("src-tauri/crates/k/tests/run.rs", 'include_str!("../../../../plugins/feature/plugin.js")')
        plan = affected.select_tests(self.root, ["plugins/feature/plugin.js"])
        self.assertIn("src-tauri/crates/k/tests/run.rs", plan["uncovered"][0])

    def test_cli_executes_git_selection_and_saves_an_explained_plan(self):
        self.git("init", "-b", "main")
        self.write("scripts/run_affected_tests.py", Path(affected.__file__).read_text(encoding="utf-8"))
        driver = "import json, sys; from pathlib import Path; Path(__file__).with_suffix('.invocation.json').write_text(json.dumps(sys.argv[1:]))"
        self.write("scripts/check_boundary.py", driver)
        self.write("tests/e2e/run.py", driver)
        self.write("tests/checkout_env.py", "def prepare_environment(): pass\n")
        self.commit()
        self.write("ui/feature.js", "// changed UI")
        env = {**os.environ, "POLYSPRITE_TEST_PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": "-1"}
        result = subprocess.run(
            [sys.executable, "scripts/run_affected_tests.py"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            json.loads((self.root / "tests/e2e/run.invocation.json").read_text()),
            ["--test-file", "test_feature_ui.py"],
        )
        plans = list(self.root.glob("tests/e2e/_artifacts/affected/run-*/plan.json"))
        self.assertEqual(len(plans), 1)
        plan = json.loads(plans[0].read_text())
        self.assertEqual(plan["changed"], ["ui/feature.js"])
        self.assertFalse(plan["uncovered"])
        self.assertTrue(plan["reasons"]["tests/e2e/test_feature_ui.py"])
        self.assertIn("Passed the selected tests", result.stdout)

    def test_json_is_a_preview_and_manual_files_cannot_override_execution(self):
        with patch.object(affected, "ROOT", self.root), patch.object(affected, "execute") as execute:
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(affected.main(["--json", "--files", "ui/feature.js"]), 0)
            self.assertFalse(json.loads(stream.getvalue())["uncovered"])
            execute.assert_not_called()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                affected.main(["--files", "ui/feature.js"])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
