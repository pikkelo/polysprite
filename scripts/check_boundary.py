"""Check the pure-Rust Studio Kernel & plugin architecture boundaries.

Run `<test python> scripts/check_boundary.py` before the CPU gate. Verifies:
1. Only transport/platform routes live in `src-tauri/src/studio/*.rs`; feature routes live in
   `polysprite-studio-kernel` and JS plugins.
2. `docs/KERNEL_CONTRACTS.md` exists and `frames.rs` preserves Frame CSP invariants.
3. Every bundled plugin under `plugins/*/` declares `api = "1"` and ships `plugin.js`, unless it is a library.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]

HOST_ROUTES = frozenset({
    ("GET", "/"),
    ("GET", "/lite"),
    ("GET", "/favicon.ico"),
    ("GET", "/static/{*path}"),
    ("GET", "/apps/chargen_lite/static/{*path}"),
    ("GET", "/api/health"),
    ("POST", "/api/setup/pick-folder"),
    ("POST", "/api/setup/models-root"),
    ("POST", "/api/setup/edit-model-sources"),
    ("GET", "/api/settings/engine-log"),
    ("POST", "/api/settings/engine-log"),
    ("GET", "/api/lite/gpu/memory"),
    ("POST", "/api/lite/gpu/memory"),
    ("GET", "/api/lite/progress/preview"),
    ("POST", "/api/lite/projects/folder"),
    ("POST", "/api/lite/projects/folder/pick"),
    ("POST", "/api/lite/projects/export/pick"),
    ("POST", "/api/open-folder"),
    ("POST", "/api/open-url"),
    ("GET", "/api/about/licenses"),
})
METHOD = r"(?:get|post|put|patch|delete|head|options|trace)"
ROUTE = re.compile(
    r'\.route\(\s*"([^"\n]+)"\s*,\s*(' + METHOD +
    r'\([^)]*\)(?:\s*\.\s*' + METHOD + r'\([^)]*\))*)\s*\)',
    re.S,
)


def route_inventory(source: str) -> list[tuple[str, str]]:
    return [
        (method.upper(), match.group(1))
        for match in ROUTE.finditer(source)
        for method in re.findall(r"\b(" + METHOD + r")\(", match.group(2))
    ]


def check(root: Path = ROOT) -> list[str]:
    issues: list[str] = []

    # 1. Host transport routes in src-tauri/src/studio/*.rs
    studio = root / "src-tauri/src/studio"
    routes: list[tuple[str, str]] = []
    for path in sorted(studio.glob("*.rs")):
        source = path.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        got = route_inventory(source)
        if source.count(".route(") != len(list(ROUTE.finditer(source))):
            issues.append(f"{path.relative_to(root)}: route syntax is not covered by the boundary inventory")
        routes.extend(got)
    for route, count in Counter(routes).items():
        if count != 1:
            issues.append(f"Native route declared {count} times: {route}")
    if set(routes) != HOST_ROUTES:
        issues.append(
            f"Native transport routes changed: extra={sorted(set(routes) - HOST_ROUTES)}, "
            f"missing={sorted(HOST_ROUTES - set(routes))}"
        )

    # 2. Frozen kernel contracts & Frame CSP invariants
    contracts = root / "docs/KERNEL_CONTRACTS.md"
    if not contracts.is_file():
        issues.append("Missing docs/KERNEL_CONTRACTS.md")
    kernel_dir = root / "src-tauri/crates/studio-kernel"
    frames_rs = kernel_dir / "src/frames.rs"
    if frames_rs.is_file():
        frames_prod = frames_rs.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        if "'unsafe-eval'" in frames_prod:
            issues.append("src-tauri/crates/studio-kernel/src/frames.rs: forbidden 'unsafe-eval' in CSP")
        if "connect-src 'none'" not in frames_prod or "frame-src 'none'" not in frames_prod:
            issues.append("src-tauri/crates/studio-kernel/src/frames.rs: missing Frame CSP directives")
    else:
        issues.append("Missing src-tauri/crates/studio-kernel/src/frames.rs")

    # 3. Bundled JS plugins manifest integrity
    plugins_dir = root / "plugins"
    if not plugins_dir.is_dir():
        issues.append("Missing plugins/ directory")
    else:
        for manifest_path in sorted(plugins_dir.glob("*/plugin.toml")):
            rel = manifest_path.relative_to(root)
            try:
                data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                issues.append(f"{rel}: invalid TOML ({exc})")
                continue
            if str(data.get("api")) != "1":
                issues.append(f"{rel}: expected api = \"1\", got {data.get('api')!r}")
            if not data.get("library") and not (manifest_path.parent / "plugin.js").is_file():
                issues.append(f"{rel.parent}: missing plugin.js")

    return issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    issues = check()
    for issue in issues:
        print(issue)
    if not issues:
        print("Studio Kernel boundary passed")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
