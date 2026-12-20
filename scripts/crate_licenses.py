"""Write the licence texts of the Rust crates compiled into the app to one text file.

    python scripts/crate_licenses.py OUT.txt [--manifest src-tauri/Cargo.toml] [--target x86_64-pc-windows-msvc]

The crates are the normal (not build or dev) dependencies of the app for the target, read from
`cargo metadata --locked --offline`; crates that are only proc macros are left out, and so are
Polysprite's own crates. Each crate's LICENSE / LICENCE / COPYING / NOTICE / COPYRIGHT files and its
manifest's license-file are copied from its source; identical texts appear once above the crates that
use them. A crate whose SPDX expression allows Apache-2.0 alone (or MPL-2.0 alone) is used under that
licence and only listed, referring to LICENSES/<licence>.txt, which the package already holds; only its
NOTICE files are copied. A crate without any licence file gets a section with its manifest data, and its
name is printed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ("license", "licence", "copying", "notice", "copyright")
RULE = "=" * 78


def metadata(manifest, target):
    out = subprocess.run(
        ["cargo", "metadata", "--locked", "--offline", "--format-version", "1",
         "--manifest-path", str(manifest), "--filter-platform", target],
        check=True, capture_output=True, cwd=manifest.parent).stdout
    return json.loads(out.decode("utf-8"))


def linked_crates(meta):
    """Registry and git crates reachable from the app through normal dependencies, proc macros left out."""
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen, stack = set(), [root]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for dep in nodes[pid]["deps"]:
            if any(kind["kind"] is None for kind in dep["dep_kinds"]):
                stack.append(dep["pkg"])
    found = []
    for pid in seen:
        pkg = packages[pid]
        if pkg["source"] is None:
            continue
        if all("proc-macro" in target["kind"] for target in pkg["targets"]):
            continue
        found.append(pkg)
    return sorted(found, key=lambda p: (p["name"], p["version"]))


def read_text(path):
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip("\n")


def options(expression):
    """The ways an SPDX expression can be satisfied: a list of sets of licence terms (OR chooses, AND needs all).
    The old "/" separator counts as OR."""
    tokens = re.findall(r"\(|\)|[^\s()]+", (expression or "").replace("/", " OR "))
    pos = 0

    def parse_or():
        nonlocal pos
        result = parse_and()
        while pos < len(tokens) and tokens[pos].upper() == "OR":
            pos += 1
            result = result + parse_and()
        return result

    def parse_and():
        nonlocal pos
        result = parse_term()
        while pos < len(tokens) and tokens[pos].upper() == "AND":
            pos += 1
            right = parse_term()
            result = [a | b for a in result for b in right]
        return result

    def parse_term():
        nonlocal pos
        if tokens[pos] == "(":
            pos += 1
            result = parse_or()
            pos += 1  # ")"
            return result
        term = tokens[pos]
        pos += 1
        if pos < len(tokens) and tokens[pos].upper() == "WITH":
            term += " WITH " + tokens[pos + 1]
            pos += 2
        return [frozenset([term])]

    return parse_or() if tokens else []


# Licences the package already holds as LICENSES/<name>.txt, in the order a crate is given the choice.
REFERENCED = ("Apache-2.0", "MPL-2.0")


def used_under(pkg):
    """The referenced licence a crate can be used under on its own terms, or None."""
    ways = options(pkg.get("license"))
    for name in REFERENCED:
        if any(way <= {name} for way in ways):
            return name
    return None


def licence_files(pkg):
    folder = Path(pkg["manifest_path"]).parent
    files = {p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith(PREFIXES)}
    if pkg.get("license_file"):
        declared = folder / pkg["license_file"]
        if declared.is_file():
            files.add(declared)
    return sorted(files, key=lambda p: p.name)


def group(files_of, crates):
    """{text: crates using it} over the files `files_of(pkg)` returns."""
    groups = {}
    for pkg in crates:
        for text in {read_text(path) for path in files_of(pkg)} - {""}:
            groups.setdefault(text, []).append(pkg)
    return groups


def render(groups):
    parts = []
    for text, users in sorted(groups.items(), key=lambda item: (item[1][0]["name"], item[1][0]["version"], item[0])):
        names = "\n".join(f"{p['name']} {p['version']} ({p.get('license') or 'no SPDX id'})" for p in users)
        parts.append(f"{RULE}\n{names}\n{RULE}\n\n{text}\n")
    return parts


def is_notice(path):
    return path.name.lower().startswith("notice")


def build(crates):
    referenced = {name: [p for p in crates if used_under(p) == name] for name in REFERENCED}
    own = [p for p in crates if used_under(p) is None]
    parts = []
    for name, users in referenced.items():
        if not users:
            continue
        lines = [f"{p['name']} {p['version']} ({p.get('license')})"
                 + (f" source: {p['repository']}" if name == "MPL-2.0" and p.get("repository") else "")
                 for p in users]
        parts.append(f"{RULE}\nUsed under {name}; the licence text is LICENSES/{name}.txt\n{RULE}\n\n"
                     + "\n".join(lines) + "\n")
        parts += render(group(lambda p: [f for f in licence_files(p) if is_notice(f)], users))
    groups = group(licence_files, own)
    parts += render(groups)
    bare = [p for p in own if not any(read_text(f) for f in licence_files(p))]
    for pkg in bare:
        authors = ", ".join(pkg.get("authors") or []) or "not given"
        parts.append(f"{RULE}\n{pkg['name']} {pkg['version']}: no licence file in the crate\n{RULE}\n\n"
                     f"Licence: {pkg.get('license') or 'not given'}\nAuthors: {authors}\n"
                     f"Repository: {pkg.get('repository') or 'not given'}\n")
    header = "Licences of the Rust crates compiled into Polysprite\n\n"
    stats = {"referenced": {name: len(users) for name, users in referenced.items()}, "texts": len(groups)}
    return header + "\n".join(parts), bare, stats


def default_manifest():
    return ROOT / ("src-tauri/Cargo.toml" if os.name == "nt" else "src-tauri/cef/Cargo.toml")


def default_target():
    return "x86_64-pc-windows-msvc" if os.name == "nt" else "x86_64-unknown-linux-gnu"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=default_manifest())
    parser.add_argument("--target", default=default_target())
    args = parser.parse_args()
    crates = linked_crates(metadata(args.manifest.resolve(), args.target))
    text, bare, stats = build(crates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    for pkg in bare:
        print(f"[crate_licenses] no licence file: {pkg['name']} {pkg['version']}", file=sys.stderr)
    used = ", ".join(f"{n} under {name}" for name, n in stats["referenced"].items())
    print(f"[crate_licenses] {len(crates)} crates ({used}), {stats['texts']} separate texts, "
          f"{len(bare)} without a licence file, {args.out.stat().st_size} bytes")
