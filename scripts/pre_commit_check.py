"""Pre-commit check for local paths, secrets, and forbidden files.

Called by `scripts/hooks/pre-commit` on staged changes. Blocks commits that stage:
- local config or credential files (`secrets.json`, `dev.local`, `.env`, private keys);
- local machine/checkout/home paths or Windows user profile paths;
- high-confidence secret tokens or private key blocks.

Also prints a single non-blocking notice when dependency/vendored files are staged.
Inline suppression for an intentional test literal: end the line with `# scan-ok` or `// scan-ok`.
Override: `POLYSPRITE_SKIP_PRECOMMIT_SCAN=1`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_security_diff  # noqa: E402

FORBIDDEN_FILENAMES = frozenset({
    "secrets.json",
    "dev.local",
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
})
FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".kdbx")

# Common doc/test placeholder usernames allowed after `C:\Users\` or `C:/Users/`.
PLACEHOLDER_USERS = frozenset({
    "alice", "bob", "charlie", "user", "username", "yourname", "your-name", "you", "name",
    "example", "test", "tester", "admin", "dev", "developer", "public", "default", "me",
})

WINDOWS_USER_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)([A-Za-z0-9._-]+)", re.I)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OpenAI API key", re.compile(r"\bsk-(?:proj|svcacct|live)-[A-Za-z0-9_-]{20,}\b")),
    ("API secret key (sk-...)", re.compile(r"\bsk-[A-Za-z0-9]{32,}\b")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
)

SKIP_MARKER_RE = re.compile(r"(?:#|//)\s*scan-ok\b")


def git_out(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""


def main_checkout(root: Path) -> Path:
    common = git_out(root, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    if common:
        return Path(common).resolve().parent
    return root.resolve()


def local_path_needles(root: Path) -> list[tuple[str, str]]:
    """(lowercase needle, label) for machine-local paths that must never be committed."""
    raw_paths: list[tuple[str, Path]] = [
        ("repo path", root.resolve()),
        ("repo path", main_checkout(root)),
        ("home dir", Path.home().resolve()),
    ]
    for env_key in ("POLYSPRITE_MODELS_ROOT", "POLYSPRITE_SDCPP_BUILD_DIR", "CARGO_TARGET_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            raw_paths.append((env_key, Path(val).resolve()))

    needles: dict[str, str] = {}
    for label, p in raw_paths:
        s = str(p)
        if not s or s == p.anchor:
            continue
        base = s.replace("\\", "/").rstrip("/")
        for sep in ("/", "\\", "\\\\"):
            variant = base.replace("/", sep)
            needles[variant.lower()] = label
    return list(needles.items())


def check_staged_filenames(paths: list[str]) -> list[str]:
    issues: list[str] = []
    for rel in paths:
        norm = rel.replace("\\", "/")
        name = norm.rsplit("/", 1)[-1].lower()
        if name in FORBIDDEN_FILENAMES or (name.startswith(".env.") and name != ".env.example"):
            issues.append(f"{norm}: local secret/config file")
            continue
        if any(name.endswith(ext) for ext in FORBIDDEN_SUFFIXES):
            issues.append(f"{norm}: private key/certificate file")
            continue
    return issues


def scan_added_lines(
    diff_text: str,
    *,
    path_needles: list[tuple[str, str]],
    home_username: str | None = None,
) -> list[str]:
    """Scan unified diff output (`git diff --cached -U0`) and return human-readable violations."""
    issues: list[str] = []
    home_low = (home_username or "").casefold()
    cur_file = ""
    cur_line = 0

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            continue
        if line.startswith("@@ "):
            m = re.search(r"\+(\d+)", line)
            cur_line = int(m.group(1)) if m else 0
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue

        text = line[1:]
        lineno = cur_line
        cur_line += 1

        if SKIP_MARKER_RE.search(text):
            continue

        low = text.lower()
        found = False
        for needle, label in path_needles:
            if needle in low:
                issues.append(f"{cur_file}:{lineno}: contains local {label}")
                found = True
                break
        if found:
            continue

        for m in WINDOWS_USER_RE.finditer(text):
            user = m.group(1).casefold()
            if user not in PLACEHOLDER_USERS or (home_low and user == home_low):
                issues.append(f"{cur_file}:{lineno}: contains Windows profile path")
                found = True
                break
        if found:
            continue

        for label, rx in SECRET_PATTERNS:
            if rx.search(text):
                issues.append(f"{cur_file}:{lineno}: looks like a {label}")
                break

    return issues


def run(root: Path = ROOT) -> int:
    if os.environ.get("POLYSPRITE_SKIP_PRECOMMIT_SCAN", "").strip() == "1":
        print("[pre-commit] WARNING: path/secret scan skipped (POLYSPRITE_SKIP_PRECOMMIT_SCAN=1).", file=sys.stderr)
        return 0

    staged_raw = git_out(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR")
    staged = [p.strip() for p in staged_raw.splitlines() if p.strip()]
    if not staged:
        return 0

    # 1-line heads-up (non-blocking) when dependencies/vendored files are staged.
    deps = check_security_diff.classify(staged)["dependencies"]
    if deps:
        shown = ", ".join(deps[:5]) + (f" (+{len(deps) - 5} more)" if len(deps) > 5 else "")
        print(f"[pre-commit] Note: dependency/vendored files staged: {shown} (verify before merging).", file=sys.stderr)

    issues = check_staged_filenames(staged)
    diff_text = git_out(root, "diff", "--cached", "-U0", "--no-color", "--", ".")
    issues.extend(
        scan_added_lines(
            diff_text,
            path_needles=local_path_needles(root),
            home_username=Path.home().name,
        )
    )

    if issues:
        print("[pre-commit] Not committed: path/secret check failed:", file=sys.stderr)
        for item in issues[:20]:
            print(f"    {item}", file=sys.stderr)
        if len(issues) > 20:
            print(f"    ... and {len(issues) - 20} more.", file=sys.stderr)
        print(
            "  Remove local paths/secrets, mark intentional test fixtures with '# scan-ok', "
            "or override with POLYSPRITE_SKIP_PRECOMMIT_SCAN=1.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(run())
