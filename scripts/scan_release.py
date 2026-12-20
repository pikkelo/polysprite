"""Check release filenames and file contents for build-machine paths and identity strings."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tarfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def git_value(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def patterns():
    paths = [("repo path", str(ROOT)), ("home dir", str(Path.home()))]
    common = git_value("rev-parse", "--path-format=absolute", "--git-common-dir")
    if common:
        paths.append(("repo path", str(Path(common).parent)))
    for key in ("POLYSPRITE_MODELS_ROOT", "POLYSPRITE_SDCPP_BUILD_DIR", "CARGO_TARGET_DIR"):
        if os.environ.get(key):
            paths.append((key, str(Path(os.environ[key]).resolve())))
    values = {}
    for label, path in paths:
        if path == Path(path).anchor:
            continue
        # A trailing separator distinguishes this checkout from another sharing a name prefix.
        for sep in ("/", "\\", "\\\\"):
            values[path.replace("\\", "/").rstrip("/").replace("/", sep) + sep] = label
    # Private names stay on the maintainer's machine: one per line in a file Git ignores.
    names = Path(common or ROOT / ".git").parent / ".work" / "scan_names.txt"
    for value in names.read_text(encoding="utf-8").splitlines() if names.is_file() else ():
        if value.strip():
            values[value.strip()] = "private name"
    needles = {}
    for value, label in values.items():
        for encoding in ("utf-8", "utf-16le"):
            needles[value.lower().encode(encoding)] = label
    return needles


def scan(target, source=False):
    needles = patterns()
    profile = re.compile(r"(?<![\w.])(?:[a-z]:[\\/]+users[\\/]+|/(?:home|users)/)([\w.-]+)[\\/]")
    if source:
        import pre_commit_check as hook
    # Look up individual matches so a general profile prefix cannot hide an actual home path.
    overlap = max(map(len, needles)) - 1
    found = {}
    unexpected = {}

    def check(name, stream):
        labels = set()
        tail = b""
        encoded_name = name.lower().encode()
        for needle, label in needles.items():
            if needle in encoded_name:
                labels.add(label)
        while block := stream.read(1024 * 1024):
            data = tail + block.lower()
            for needle, label in needles.items():
                if label not in labels and needle in data:
                    labels.add(label)
            if any(marker in data for marker in (b"users", b"/home/", b"u\0s\0e\0r\0s", b"/\0h\0o\0m\0e\0/")):
                for line in data.replace(b"\0", b"").decode("latin-1").splitlines():
                    if source and hook.SKIP_MARKER_RE.search(line):
                        continue
                    if any(not source or m[1] not in hook.PLACEHOLDER_USERS for m in profile.finditer(line)):
                        labels.add("profile path")
                        break
            tail = data[-overlap:]
        for label in labels:
            found.setdefault(label, []).append(name)
            unexpected.setdefault(label, []).append(name)

    if source:
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
        for name in filter(None, files):
            with (ROOT / name).open("rb") as stream:
                check(name, stream)
    elif target.is_dir():
        target = target.resolve()
        for path in sorted(target.rglob("*")):
            if path.is_symlink() and (os.path.isabs(os.readlink(path)) or not path.resolve().is_relative_to(target)):
                raise ValueError(f"nonportable link in package: {path.relative_to(target)}")
            if path.is_file():
                with path.open("rb") as stream:
                    check(path.relative_to(target).as_posix(), stream)
    elif target.name.endswith(".tar.gz"):
        with tarfile.open(target, "r|gz") as archive:
            for entry in archive:
                if entry.isfile():
                    with archive.extractfile(entry) as stream:
                        check(entry.name, stream)
                elif not entry.isdir():
                    raise ValueError("unexpected link or device in package")
    else:
        with ZipFile(target) as archive:
            for entry in archive.infolist():
                with archive.open(entry) as stream:
                    check(entry.filename.removeprefix("Polysprite/"), stream)
    return {"scan_hits": found, "unexpected_hits": unexpected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?")
    parser.add_argument("--source", action="store_true", help="scan tracked files, including binaries")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if bool(args.package) == args.source:
        parser.error("specify a package or --source")
    result = scan(args.package, args.source)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for label, names in result["unexpected_hits"].items():
        print(f"Release scan found {label}: {', '.join(names[:10])}", file=sys.stderr)
    sys.exit(bool(result["unexpected_hits"]))
