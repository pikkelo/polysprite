"""The CPU tests for what a branch changed. Code no rule maps gets the fast checks and is named, never the full gate."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import fnmatch
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "kernel": "tests/kernel/test_*.py",
    "dev": "tests/dev/test_*.py",
    "plugins": "tests/plugins/*.test.mjs",
    "rust": "src-tauri/**/Cargo.toml",  # the workspace's packages, by name (scripts/run_rust_tests.py -p)
    "http": "tests/parity/test_*.py",
    "browser": "tests/e2e/test_*.py",
    "acceptance": "tests/acceptance/**/test_*.py",
    "unit": "tests/test_*.py",
}
FAST = ("kernel", "dev", "plugins")  # seconds each, no app needed
RUST_MANIFESTS = ("src-tauri/Cargo.toml", "src-tauri/crates/*/Cargo.toml")


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True)
    return result.stdout


def changed_files(root, base="main"):
    commit = _git(root, "rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
    baseline = _git(root, "merge-base", commit, "HEAD").decode().strip()
    paths = set()
    # Include branch commits, index-only changes, working edits, both sides of renames, and new files.
    for args in (("diff", "--name-only", "--no-renames", "-z", baseline, "--"),
                 ("diff", "--cached", "--name-only", "--no-renames", "-z", baseline, "--"),
                 ("diff", "--name-only", "--no-renames", "-z", "--"),
                 ("ls-files", "--others", "--exclude-standard", "-z")):
        paths.update(os.fsdecode(p).replace("\\", "/") for p in _git(root, *args).split(b"\0") if p)
    return sorted(paths)


def _normal_path(root, value):
    path = (root / value.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside the repository: {value}")
    return path.relative_to(root.resolve()).as_posix()


def _rust_packages(root):
    names = []
    for pattern in RUST_MANIFESTS:
        for manifest in root.glob(pattern):
            m = re.search(r'^\[package\][^\[]*?^name\s*=\s*"([^"]+)"', manifest.read_text(encoding="utf-8"), re.M | re.S)
            if m:
                names.append(m.group(1))
    return sorted(names)


def _inventory(root):
    return {group: _rust_packages(root) if group == "rust" else
            sorted(p.relative_to(root).as_posix() for p in root.glob(pattern))
            for group, pattern in GROUPS.items()}


def reverse_dependencies(root, changed):
    """Read Python test imports without executing test modules."""
    paths = set()
    for directory in ("tests/kernel", "tests/dev", "tests/parity", "tests/e2e"):
        paths.update(root.glob(directory + "/**/*.py"))
    paths.update(root.glob("tests/*.py"))
    modules, trees, names = defaultdict(set), {}, {}
    for path in sorted(paths):
        rel = path.relative_to(root).as_posix()
        module = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        names[rel] = module
        modules[module].add(rel)
        modules[path.stem].add(rel)  # tests put their own folders on sys.path
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), rel)
        trees[rel] = tree
    reverse = defaultdict(set)
    for rel, tree in trees.items():
        package = names[rel] if rel.endswith("/__init__.py") else names[rel].rpartition(".")[0]
        imports, dependencies = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                imports.add(base)
                imports.update(base + "." + a.name for a in node.names if a.name != "*")
            elif isinstance(node, ast.Call) and (
                    (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module") or
                    (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    name = node.args[0].value
                    if name.startswith("."):
                        target_package = package
                        if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                            target_package = node.args[1].value
                        name = importlib.util.resolve_name(name, target_package)
                    imports.add(name)
        for name in imports:
            dependencies.update(modules.get(name, ()))
            parts = name.split(".")
            for i in range(1, len(parts)):
                for parent in modules.get(".".join(parts[:i]), ()):
                    if parent.endswith("/__init__.py"):
                        dependencies.add(parent)
        for dependency in dependencies - {rel}:
            reverse[dependency].add(rel)
    reasons = {path: "changed file" for path in changed}
    todo = deque(changed)
    while todo:
        source = todo.popleft()
        for dependent in sorted(reverse[source]):
            if dependent not in reasons:
                reasons[dependent] = "imports " + source
                todo.append(dependent)
    return reasons


def rust_embeds(root):
    """{plugin file: the Rust sources that compile it in with include_str!}"""
    embeds = defaultdict(set)
    for source in root.glob("src-tauri/crates/*/tests/*.rs"):
        for path in re.findall(r'include_str!\(\s*"(?:\.\./)+(plugins/[^"]+)"', source.read_text(encoding="utf-8")):
            embeds[path].add(source.relative_to(root).as_posix())
    return embeds


def select_tests(root, files):
    root = Path(root)
    files = sorted({_normal_path(root, value) for value in files})
    inventory = _inventory(root)
    plan = {"changed": files, "affected": {}, "tests": {g: [] for g in GROUPS},
            "reasons": {}, "uncovered": []}
    selected = {g: set() for g in GROUPS}

    def add(group, paths, reason):
        selected[group].update(paths)
        for path in paths:
            plan["reasons"].setdefault(path, []).append(reason)

    if not files:
        return plan
    try:
        config = json.loads((root / "tests/affected_tests.json").read_text(encoding="utf-8"))
        if config["version"] != 1 or not isinstance(config["rules"], list):
            raise ValueError("Unsupported affected-test mapping")
        affected = reverse_dependencies(root, files)
        plan["affected"] = affected
        embeds = rust_embeds(root)
        if any(path.startswith("plugins/") for path in affected):
            for group, patterns in config.get("common_plugins", {}).items():
                for pattern in patterns:
                    matches = [p for p in inventory[group] if fnmatch.fnmatchcase(p, pattern)]
                    if not matches:
                        raise ValueError(f"Common plugin mapping matches no tests: {pattern}")
                    add(group, matches, "plugin change: shared kernel and contract checks")
        for path, why in affected.items():
            if not (root / path).exists():
                plan["uncovered"].append(f"{path}: removed file; whatever used it")
                continue
            group = next((g for g, paths in inventory.items() if path in paths), None)
            if group:
                add(group, [path], f"{path}: {why}")
                continue
            if embeds[path] and not any(p.startswith("src-tauri/") for p in affected):
                plan["uncovered"].append(f"{path}: {', '.join(sorted(embeds[path]))} runs it; scripts/run_rust_tests.py -p <its crate>")
            rule = next((r for r in config["rules"] if any(fnmatch.fnmatchcase(path, p) for p in r["paths"])), None)
            if rule is None:
                plan["uncovered"].append(f"{path}: no rule in tests/affected_tests.json ({why})")
                continue
            if rule.get("uncovered"):
                plan["uncovered"].append(f"{path}: {rule['name']}; {rule['uncovered']}")
            for group, patterns in rule["tests"].items():
                for pattern in patterns:
                    matches = [p for p in inventory[group] if fnmatch.fnmatchcase(p, pattern)]
                    if not matches:
                        raise ValueError(f"Mapping {rule['name']} matches no tests: {pattern}")
                    add(group, matches, f"{path}: {rule['name']} ({why})")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, ImportError) as exc:
        plan["uncovered"].append(f"every changed file: the mapping or a test file can't be read: {exc}")
    if plan["uncovered"]:
        for group in FAST:
            add(group, inventory[group], "fast checks: some changes have no mapped tests")
    plan["tests"] = {group: sorted(paths) for group, paths in selected.items()}
    return plan


def commands_for(plan, root, test_python, e2e_python=None):
    e2e_python = e2e_python or test_python
    tests, commands = plan["tests"], []
    if any(tests[g] for g in ("kernel", "plugins", "http", "browser", "acceptance")):
        commands.append({"kind": "boundary", "argv": [test_python, "scripts/check_boundary.py"]})
    for group in ("kernel", "dev"):
        if tests[group]:
            commands.append({"kind": group, "argv": [test_python, "-m", "pytest", *tests[group], "-q", "-p", "no:cacheprovider"]})
    if tests["plugins"]:
        commands.append({"kind": "plugins", "argv": ["node", "--import", "./tests/plugins/library_paths.mjs", "--test", *tests["plugins"]]})
    if tests["rust"]:
        argv = [test_python, "scripts/run_rust_tests.py"]
        for package in tests["rust"]:
            argv += ["--package", package]
        commands.append({"kind": "rust", "argv": argv})
    for path in tests["unit"]:
        commands.append({"kind": "unit", "argv": [test_python, "-m", "unittest", "discover", "-s", "tests", "-p", Path(path).name]})
    for group, script in (("http", "scripts/run_http_tests.py"), ("browser", "tests/e2e/run.py")):
        if tests[group]:
            argv = [e2e_python, script]
            for path in tests[group]:
                argv += ["--test-file", Path(path).name]
            commands.append({"kind": group, "argv": argv})
    if tests["acceptance"]:
        commands.append({"kind": "acceptance", "argv": [test_python, "-m", "pytest", *tests["acceptance"], "-n", "4",
                                                        "-q", "-p", "no:cacheprovider"]})
    return commands


def execute(commands, root, env):
    for command in commands:
        print("[affected] " + subprocess.list2cmdline(command["argv"]), flush=True)
        code = subprocess.run(command["argv"], cwd=root, env=env).returncode
        if code:
            return code
    return 0


def print_uncovered(plan):
    if plan["uncovered"]:
        print("[affected] NOT COVERED by these tests. Pick targeted ones for them (cargo xtask e2e -k <Area>, one HTTP or "
              "acceptance file), not the full gate:")
        for reason in plan["uncovered"]:
            print("  " + reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="main", help="compare branch and local edits against this Git merge-base")
    parser.add_argument("--list", action="store_true", help="preview without running tests")
    parser.add_argument("--json", action="store_true", help="print a JSON preview without running tests")
    parser.add_argument("--files", nargs="+", help="preview these paths instead of Git changes (requires --list or --json)")
    args = parser.parse_args(argv)
    if args.files and not (args.list or args.json):
        parser.error("--files is for previews only; use --list or --json")
    try:
        files = args.files if args.files is not None else changed_files(ROOT, args.base)
        plan = select_tests(ROOT, files)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.decode(errors="replace").strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f"[affected] Could not determine changed files: {detail}", file=sys.stderr)
        return 2
    if not (args.json or args.list):
        sys.path.insert(0, str(ROOT / "tests"))
        import checkout_env
        checkout_env.prepare_environment()
    test_python = os.environ.get("POLYSPRITE_TEST_PYTHON", "").strip() or sys.executable
    plan["commands"] = commands_for(plan, ROOT, test_python, test_python)
    if args.json:
        print(json.dumps(plan, indent=2))
        return 0
    print(f"[affected] {len(plan['changed'])} changed files")
    if not args.list:
        for reason in sorted({r for rows in plan["reasons"].values() for r in rows}):
            print("[affected] " + reason)
    for group, paths in plan["tests"].items():
        print(f"[affected] {group}: {len(paths)} selected")
        if args.list:
            for path in paths:
                print("  " + path)
                for reason in sorted(set(plan["reasons"][path])):
                    print("    " + reason)
    if args.list:
        print_uncovered(plan)
        return 0
    if not plan["commands"]:
        print("[affected] No tests selected; " + ("no changes." if not files else "documentation-only changes."))
        return 0
    folder = ROOT / "tests/e2e/_artifacts/affected"
    folder.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=folder))
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}
    print(f"[affected] Plan: {run_dir / 'plan.json'}", flush=True)
    code = execute(plan["commands"], ROOT, env)
    print(f"[affected] {'Passed' if code == 0 else 'Failed'} the selected tests.")
    print_uncovered(plan)
    return code


if __name__ == "__main__":
    sys.exit(main())
