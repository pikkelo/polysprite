"""Compact diff check for dependency manifests and core security-boundary files.

    python scripts/check_security_diff.py                  # main...HEAD + working tree
    python scripts/check_security_diff.py --staged         # staged changes only
    python scripts/check_security_diff.py --base origin/main --strict
    python scripts/check_security_diff.py --json           # structured output for PR review

Kept intentionally short so review stays manageable instead of causing alert fatigue.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Exact paths or directory prefixes (ending with "/").
DEPENDENCY_FILES: tuple[str, ...] = (
    "src-tauri/Cargo.toml",
    "src-tauri/Cargo.lock",
    "src-tauri/cef/Cargo.toml",
    "src-tauri/cef/Cargo.lock",
    "app/requirements-tests.lock",
    "app/requirements-ort.lock",
    "scripts/setup_python.py",
    "scripts/fetch_ort_webgpu.py",
    "app/ui/vendor/",
    "third_party/",
)

SECURITY_BOUNDARY_FILES: tuple[str, ...] = (
    # Host: what reaches the studio server, the MCP transport and the window.
    "src-tauri/src/studio/webguard.rs",
    "src-tauri/src/studio/server.rs",
    "src-tauri/src/studio/mcp.rs",
    "src-tauri/src/studio/kernel_host.rs",
    "src-tauri/src/studio/infer_client.rs",
    "src-tauri/src/window.rs",
    # Studio Kernel: routes, stored settings and secrets, sandboxed frames, files on disk (storage, project
    # folders, the library), the GPU turn and LLM calls, model downloads, and the plugin host, manifests
    # (permissions) and loader.
    "src-tauri/crates/studio-kernel/src/http.rs",
    "src-tauri/crates/studio-kernel/src/settings.rs",
    "src-tauri/crates/studio-kernel/src/frames.rs",
    "src-tauri/crates/studio-kernel/src/storage.rs",
    "src-tauri/crates/studio-kernel/src/project.rs",
    "src-tauri/crates/studio-kernel/src/library.rs",
    "src-tauri/crates/studio-kernel/src/gpu.rs",
    "src-tauri/crates/studio-kernel/src/llm.rs",
    "src-tauri/crates/studio-kernel/src/models.rs",
    "src-tauri/crates/studio-kernel/src/plugins/host.rs",
    "src-tauri/crates/studio-kernel/src/plugins/manifest.rs",
    "src-tauri/crates/studio-kernel/src/plugins/loader.rs",
    "src-tauri/crates/studio-kernel/src/plugins/runtime.js",
    # The QuickJS/Wasmtime sandbox plugins run in.
    "src-tauri/crates/plugin-engine/",
    # The GPU worker: what it accepts from the host, and the model files it checks.
    "src-tauri/crates/gpu/src/worker.rs",
    "src-tauri/crates/gpu/src/model_check.rs",
    # Plugin pages: the sandboxed frames and their `ps` shim.
    "app/ui/js/plugin_frames.js",
    "app/ui/js/frame/ps_frame.js",
)


def _matches(path: str, rules: tuple[str, ...]) -> bool:
    norm = path.replace("\\", "/").lstrip("./")
    for rule in rules:
        if rule.endswith("/"):
            if norm.startswith(rule):
                return True
        elif norm == rule:
            return True
    return False


def classify(paths: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
    """Group `paths` into `dependencies` and `security_boundaries`."""
    deps: list[str] = []
    bounds: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        p = raw.replace("\\", "/").lstrip("./")
        if not p or p in seen:
            continue
        seen.add(p)
        if _matches(p, DEPENDENCY_FILES):
            deps.append(p)
        elif _matches(p, SECURITY_BOUNDARY_FILES):
            bounds.append(p)
    return {"dependencies": sorted(deps), "security_boundaries": sorted(bounds)}


def _git_numstat(root: Path, args: list[str]) -> dict[str, tuple[int | None, int | None]]:
    out = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--numstat", *args],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    stats: dict[str, tuple[int | None, int | None]] = {}
    for line in out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        add_s, del_s, path = parts
        add = None if add_s == "-" else int(add_s)
        rem = None if del_s == "-" else int(del_s)
        stats[path.replace("\\", "/")] = (add, rem)
    return stats


def collect_changes(root: Path, *, staged: bool = False, base: str | None = None) -> dict[str, tuple[int | None, int | None]]:
    if staged:
        return _git_numstat(root, ["--cached"])
    ref = base or "main"
    try:
        merge_base = subprocess.check_output(
            ["git", "-C", str(root), "merge-base", ref, "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        merge_base = "HEAD"
    stats = _git_numstat(root, [merge_base])
    # Also pick up untracked files matching rules (e.g. a new vendored file).
    untracked = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    for rel in untracked.splitlines():
        p = rel.replace("\\", "/")
        if p and p not in stats:
            stats[p] = (None, None)
    return stats


def _fmt_stat(stat: tuple[int | None, int | None] | None) -> str:
    if not stat or stat == (None, None):
        return "(binary/new)"
    return f"(+{stat[0]}/-{stat[1]})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check diffs touching dependencies or core security boundaries.")
    ap.add_argument("--staged", action="store_true", help="Inspect only staged changes.")
    ap.add_argument("--base", default="main", help="Base ref for branch diff (default: main).")
    ap.add_argument("--strict", action="store_true", help="Exit 2 when any dependency or security-boundary file changed.")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON summary.")
    ap.add_argument("--root", type=Path, default=ROOT, help="Git checkout root.")
    args = ap.parse_args(argv)

    stats = collect_changes(args.root, staged=args.staged, base=args.base)
    grouped = classify(list(stats))
    flagged = bool(grouped["dependencies"] or grouped["security_boundaries"])

    if args.as_json:
        payload = {
            "flagged": flagged,
            "dependencies": [{"path": p, "added": stats[p][0], "deleted": stats[p][1]} for p in grouped["dependencies"]],
            "security_boundaries": [
                {"path": p, "added": stats[p][0], "deleted": stats[p][1]} for p in grouped["security_boundaries"]
            ],
        }
        print(json.dumps(payload, indent=2))
    elif not flagged:
        print("OK: no dependency or security-boundary changes.")
    else:
        if grouped["dependencies"]:
            print("Dependencies / shipped binaries (verify provenance & hashes):")
            for p in grouped["dependencies"]:
                print(f"  - {p} {_fmt_stat(stats.get(p))}")
        if grouped["security_boundaries"]:
            print("Security boundaries (review diff before merging):")
            for p in grouped["security_boundaries"]:
                print(f"  - {p} {_fmt_stat(stats.get(p))}")

    return 2 if (args.strict and flagged) else 0


if __name__ == "__main__":
    sys.exit(main())
