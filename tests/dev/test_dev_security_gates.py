"""Dev security gates: pre_commit_check, check_security_diff, the hashed ORT and test locks, portable build scripts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import check_security_diff  # noqa: E402
import fetch_ort_webgpu  # noqa: E402
import pre_commit_check  # noqa: E402
import setup_python  # noqa: E402


# ---------------------------------------------------------------------------------------------
# pre_commit_check.py


def test_forbidden_staged_filenames():
    bad = [
        "data/secrets.json",
        "dev.local",
        ".env",
        ".env.production",
        "keys/signing.pem",
        "id_ed25519",
    ]
    issues = pre_commit_check.check_staged_filenames(bad)
    assert len(issues) == len(bad), issues

    ok = [".env.example", "src-tauri/crates/studio-kernel/src/settings.rs", "docs/API.md"]
    assert pre_commit_check.check_staged_filenames(ok) == []


def test_scan_added_lines_catches_paths_and_secrets():
    # Construct fake secret tokens dynamically so this test file itself stays clean.
    fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1"
    fake_hf = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    fake_ant = "sk-ant-" + "api03-1234567890abcdef123456"
    fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    diff = "\n".join([
        "+++ b/app/example.py",
        "@@ -1,0 +1,10 @@",
        r'+safe_placeholder = r"C:\Users\alice\model.glb"',
        '+safe_short_test_key = "sk-secret-98765432"',
        r'+bad_profile = r"C:\Users\jdoe_local\model.glb"',  # scan-ok
        "+bad_home = '/home/devbox/work/file.txt'",  # scan-ok
        f"+bad_gh = '{fake_gh}'",
        f"+bad_hf = '{fake_hf}'",
        f"+bad_ant = '{fake_ant}'",
        f"+bad_pem = '{fake_pem}'",
        r'+suppressed = r"C:\Users\jdoe_local\fixture.glb"  # scan-ok',
        "+clean_line = 'hello polysprite'",
    ])
    issues = pre_commit_check.scan_added_lines(
        diff,
        path_needles=[("/home/devbox/work", "home dir")],  # scan-ok
        home_username="devbox",
    )
    assert len(issues) == 6, issues
    joined = "\n".join(issues)
    assert "Windows profile path" in joined
    assert "home dir" in joined
    assert "GitHub token" in joined
    assert "HuggingFace token" in joined
    assert "Anthropic API key" in joined
    assert "private key block" in joined
    assert "alice" not in joined
    assert "suppressed" not in joined


def test_pre_commit_check_end_to_end_git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "-C", str(repo), "init", "-q"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "Contributor"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.email", "contrib@example.invalid"])

    (repo / "hello.txt").write_text("clean content\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "hello.txt"])
    assert pre_commit_check.run(repo) == 0

    (repo / "hello.txt").write_text(f"path = {repo}\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "hello.txt"])
    assert pre_commit_check.run(repo) == 1

    (repo / "hello.txt").write_text("clean again\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "hello.txt"])
    assert pre_commit_check.run(repo) == 0


# ---------------------------------------------------------------------------------------------
# check_security_diff.py


def test_check_security_diff_classification_and_cli(tmp_path, capsys):
    grouped = check_security_diff.classify([
        "src-tauri/Cargo.toml",
        "app/requirements-ort.lock",
        "app/ui/vendor/three.min.js",
        "third_party/patches/sd_cpp_anima.patch",
        "src-tauri/src/studio/webguard.rs",
        "src-tauri/crates/plugin-engine/src/engine.rs",
        "src-tauri/crates/studio-kernel/src/settings.rs",
        "src-tauri/crates/studio-kernel/src/plugins/manifest.rs",
        "src-tauri/crates/studio-kernel/src/undo.rs",
        "app/ui/js/plugin_frames.js",
        "plugins/concept/plugin.js",
        "docs/API.md",
    ])
    assert grouped["dependencies"] == [
        "app/requirements-ort.lock",
        "app/ui/vendor/three.min.js",
        "src-tauri/Cargo.toml",
        "third_party/patches/sd_cpp_anima.patch",
    ]
    assert grouped["security_boundaries"] == [
        "app/ui/js/plugin_frames.js",
        "src-tauri/crates/plugin-engine/src/engine.rs",
        "src-tauri/crates/studio-kernel/src/plugins/manifest.rs",
        "src-tauri/crates/studio-kernel/src/settings.rs",
        "src-tauri/src/studio/webguard.rs",
    ]

    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.check_call(["git", "-C", str(repo), "init", "-q"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "Contributor"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.email", "contrib@example.invalid"])
    (repo / "docs").mkdir()
    (repo / "docs" / "note.md").write_text("hi\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "docs/note.md"])
    assert check_security_diff.main(["--root", str(repo), "--staged", "--strict"]) == 0
    assert "OK:" in capsys.readouterr().out

    guard = "src-tauri/src/studio/webguard.rs"
    (repo / guard).parent.mkdir(parents=True)
    (repo / guard).write_text("// edit\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", guard])
    assert check_security_diff.main(["--root", str(repo), "--staged", "--strict", "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["flagged"] is True
    assert [x["path"] for x in data["security_boundaries"]] == [guard]


@pytest.mark.parametrize("path", [
    "src-tauri/crates/studio-kernel/src/project.rs",   # project folders and file paths
    "src-tauri/crates/studio-kernel/src/library.rs",   # files read from the library on disk
    "src-tauri/crates/studio-kernel/src/llm.rs",       # endpoints and keys of LLM calls
    "src-tauri/crates/gpu/src/worker.rs",              # what the worker accepts from the host
    "src-tauri/src/studio/infer_client.rs",            # the worker client: environment, secrets, calls
])
def test_check_security_diff_flags_files_that_guard_paths_secrets_or_the_worker(path):
    assert check_security_diff.classify([path])["security_boundaries"] == [path]


@pytest.mark.parametrize("path", [
    "src-tauri/crates/studio-kernel/src/llm.rs",          # the LLM requests the worker runs
    "src-tauri/crates/studio-kernel/src/settings.rs",     # the LLM settings the worker is given
    "src-tauri/crates/studio-kernel/src/http.rs",         # openai_tool_specs: the tools the LLM is offered
    "src-tauri/crates/studio-kernel/src/plugins/host.rs", # builds plugins' ctx.gpu / ctx.llm calls
])
def test_gpu_check_covers_kernel_files_that_change_what_the_worker_receives(path):
    import gpu_check
    assert (ROOT / path).is_file()
    assert gpu_check.in_src_scope(path)
    assert not gpu_check.in_src_scope("src-tauri/crates/studio-kernel/src/undo.rs")


def test_gpu_check_covers_worker_plugins():
    import gpu_check
    files = gpu_check.plugin_files()
    assert "plugins/anima/plugin.js" in files
    assert not any("/ui/" in f for f in files)


def test_check_security_diff_lists_only_files_that_exist():
    missing = [rule for rule in (*check_security_diff.DEPENDENCY_FILES, *check_security_diff.SECURITY_BOUNDARY_FILES)
               if not (ROOT / rule.rstrip("/")).exists()]
    assert not missing, f"check_security_diff.py names paths that don't exist: {missing}"


# ---------------------------------------------------------------------------------------------
# hashed locks & portable build scripts


def test_ort_lockfile_has_sha256_hashes_for_every_pin():
    lock = ROOT / "app" / "requirements-ort.lock"
    assert lock.is_file()
    text = lock.read_text(encoding="utf-8")
    for pin in fetch_ort_webgpu.PINS:
        assert pin in text, f"missing pin {pin} in requirements-ort.lock"
    assert text.count("--hash=sha256:") >= len(fetch_ort_webgpu.PINS)


def test_fetch_ort_webgpu_enforces_require_hashes(tmp_path, monkeypatch):
    seen = {}

    def fake_check_call(cmd, env=None):
        seen["cmd"] = cmd
        target = Path(cmd[cmd.index("--target") + 1])
        (target / "onnxruntime.dll").write_bytes(b"dll")
        return 0

    monkeypatch.setattr(subprocess, "check_call", fake_check_call)
    out = tmp_path / "ort"
    fetch_ort_webgpu.fetch(out, "uv", {}, "python.exe")
    assert "--require-hashes" in seen["cmd"]
    assert "-r" in seen["cmd"]
    assert str(fetch_ort_webgpu.LOCK) in seen["cmd"]
    assert (out / "onnxruntime.dll").is_file()

    with pytest.raises(SystemExit):
        fetch_ort_webgpu.fetch(tmp_path / "ort2", "uv", {}, "python.exe", lock=tmp_path / "missing.lock")


def test_test_venv_lock_is_hashed_and_holds_what_the_suites_import():
    lock = ROOT / "app" / "requirements-tests.lock"
    text = lock.read_text(encoding="utf-8")
    pins = setup_python.locked(lock)
    for name in ("pytest", "numpy", "pillow", "playwright", "trimesh"):
        assert name in pins, f"{name} missing from app/requirements-tests.lock"
    for spec in setup_python.HARNESS:
        name, version = spec.split("==")
        assert pins[setup_python.norm(name)] == version, spec
    requirement_lines = [line for line in text.splitlines() if re.match(r"^[A-Za-z0-9]", line)]
    assert text.count("--hash=sha256:") >= len(requirement_lines)


def test_setup_python_installs_with_require_hashes(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, env=None, **kwargs):
        calls.append(cmd)
        if cmd[1] == "venv":
            exe = Path(cmd[-1]) / setup_python.VENV_EXE
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_bytes(b"")
        return subprocess.CompletedProcess(cmd, 0)

    venv = tmp_path / "venv"
    monkeypatch.setattr(setup_python, "VENV", venv)
    monkeypatch.setattr(setup_python, "find_uv", lambda: "uv")
    monkeypatch.setattr(setup_python, "base_python", lambda: tmp_path / "python.exe")
    monkeypatch.setattr(setup_python, "installed", lambda site: setup_python.wanted_packages())
    monkeypatch.setattr(subprocess, "run", fake_run)
    setup_python.make_venv(force=False)
    sync = next(cmd for cmd in calls if cmd[1:3] == ["pip", "sync"])
    assert "--require-hashes" in sync and "--no-build" in sync
    assert sync[-1] == str(setup_python.TESTS_LOCK)
    assert json.loads((venv / setup_python.STAMP_NAME).read_text(encoding="utf-8")) == setup_python.want_stamp()
    calls.clear()
    setup_python.make_venv(force=False)
    assert calls == [], "an up-to-date venv is left alone"


def test_cef_runtime_uses_chromium_beside_the_executable(tmp_path, monkeypatch):
    import build_host

    monkeypatch.setattr(build_host.shutil, "which", lambda name: None)
    (tmp_path / "libcef.so").write_bytes(b"chromium")
    (tmp_path / "locales").mkdir()
    locale = tmp_path / "locales/en-US.pak"
    locale.touch()
    files = build_host.cef_runtime(tmp_path)
    assert files["libcef.so"].read_bytes() == b"chromium"
    assert files["locales/en-US.pak"] == locale


def test_build_scripts_have_no_hardcoded_local_tool_paths():
    for rel in ("scripts/build_sdcpp.py", "scripts/run_rust_tests.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "DevLibs" not in text, f"machine-specific path left in {rel}"
