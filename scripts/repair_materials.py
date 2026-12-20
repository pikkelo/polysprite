"""Repair painted GLB material defaults in explicitly selected project/workspace folders.

Dry run by default. --apply requires a separate --backup-dir; original files are kept
there before atomically replacing each GLB. No geometry or image data is rewritten.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time


RETRY_MS = (50, 100, 200, 300, 500, 500, 750, 1000)


def nonmetallic_atlas(data: bytes) -> bytes:
    """Set painted materials to nonmetallic without decoding the binary chunks."""
    if len(data) < 20 or data[:4] != b"glTF" or struct.unpack_from("<I", data, 4)[0] != 2:
        raise ValueError("Not a GLB 2 file.")
    if struct.unpack_from("<I", data, 8)[0] != len(data) or data[16:20] != b"JSON":
        raise ValueError("Invalid GLB length or JSON chunk.")
    length = struct.unpack_from("<I", data, 12)[0]
    end = 20 + length
    if length % 4 or end > len(data):
        raise ValueError("Invalid GLB JSON length.")
    doc = json.loads(data[20:end])
    changed = False
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr and pbr.get("metallicFactor") != 0:
            pbr["metallicFactor"] = 0.0
            changed = True
    if not changed:
        return data
    encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    tail = data[end:]
    return b"glTF" + struct.pack("<III", 2, 20 + len(encoded) + len(tail), len(encoded)) + b"JSON" + encoded + tail


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Flush a unique sibling file and rename it over the original."""
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for delay in RETRY_MS:
            try:
                os.replace(temp, path)
                return
            except FileNotFoundError:
                raise
            except OSError:
                time.sleep(delay / 1000)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def repair(roots: list[Path], backup: Path | None = None) -> list[Path]:
    roots = [root.resolve(strict=True) for root in roots]
    if any(not root.is_dir() for root in roots):
        raise ValueError("Each root must be a project or workspace directory.")
    if len({root.name for root in roots}) != len(roots):
        raise ValueError("Root folder names must be unique for separate backups.")
    if backup is not None:
        backup = backup.resolve()
        if any(backup.is_relative_to(root) or root.is_relative_to(backup) for root in roots):
            raise ValueError("Backups must be outside the selected roots.")
    planned = []
    for root in roots:
        for path in sorted(root.rglob("*.glb")):
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"GLB leaves the selected root: {path}")
            original = path.read_bytes()
            fixed = nonmetallic_atlas(original)
            if fixed != original:
                destination = backup / root.name / path.relative_to(root) if backup else None
                if destination and destination.exists():
                    raise ValueError(f"Backup already exists: {destination}")
                planned.append((path, original, fixed, destination))
    for path, original, fixed, destination in planned:
        if destination is not None:
            if path.read_bytes() != original:
                raise ValueError(f"File changed during repair: {path}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as handle:
                handle.write(original)
            shutil.copystat(path, destination)
            atomic_write_bytes(path, fixed)
    return [path for path, *_ in planned]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()
    if args.apply and args.backup_dir is None:
        parser.error("--apply requires --backup-dir")
    changed = repair(args.roots, args.backup_dir if args.apply else None)
    for path in changed:
        print(path)
    print(f"{'Repaired' if args.apply else 'Would repair'} {len(changed)} GLB files.")


if __name__ == "__main__":
    main()
