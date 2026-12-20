"""Moves ui/ and assets/ under app/ with `git mv`, and does nothing else.

    python scripts/move_layout.py

Safe to run again (a folder that is already moved is skipped), also on a newer main: the paths that name the
old places are fixed in separate commits, so this commit holds the moves alone.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for name in ("ui", "assets"):
    if (ROOT / name).is_dir() and not (ROOT / "app" / name).exists():
        subprocess.run(["git", "mv", name, f"app/{name}"], cwd=ROOT, check=True)
        print(f"[move_layout] {name}/ -> app/{name}/")
    else:
        print(f"[move_layout] {name}/ is already moved")
sys.exit(0)
