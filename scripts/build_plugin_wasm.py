"""Builds a plugin's WebAssembly module from its Rust source (`cargo xtask plugin-wasm <plugin> <file>`).

    python scripts/build_plugin_wasm.py <plugin> <file in plugins/<plugin>>

The source is plugins/<plugin>/wasm-src, a cdylib for wasm32-unknown-unknown; the module is copied to the
given file in the plugin. Cargo's build folder stays in .work/build/plugin-wasm/<plugin>, and this computer's
folders are mapped out of panic locations as in the app build (scripts/build_host.py).
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_host import remap_env  # noqa: E402
import native_artifacts  # noqa: E402


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    plugin, file = args
    source = ROOT / "plugins" / plugin / "wasm-src"
    if not (source / "Cargo.toml").is_file():
        raise SystemExit(f"[plugin-wasm] {source} has no Cargo.toml")
    target = ROOT / ".work" / "build" / "plugin-wasm" / plugin
    env = {**os.environ, **remap_env(os.environ, native_artifacts.main_checkout(ROOT))}
    if subprocess.run(["cargo", "build", "--locked", "--release", "--target", "wasm32-unknown-unknown", "--manifest-path",
                       str(source / "Cargo.toml"), "--target-dir", str(target)], env=env).returncode:
        raise SystemExit("[plugin-wasm] the build failed")
    built = sorted((target / "wasm32-unknown-unknown" / "release").glob("*.wasm"))
    if not built:
        raise SystemExit("[plugin-wasm] cargo made no .wasm; is the crate a cdylib?")
    destination = ROOT / "plugins" / plugin / file
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built[0], destination)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
