"""GPU check for commits that change generation code.

    cargo xtask gpu-check [--kind character|prop|both] [--full] [--vram auto|8|12|16|24] [--force]
        reuse this checkout's published build (or build one), run the GPU golden path (quick texture unless --full), record a pass
    <test python> scripts/gpu_check.py status
        (the pre-commit hook) exit 0 when the commit is fine
    <test python> scripts/gpu_check.py scope
        list the plugin/build files the check covers besides src-tauri

The default run is the golden path's --quick (a smaller, faster texture step; every step still runs).
--full paints at the normal size and steps: use it for changes to painting, refine or bake, and before
a release. Either one records a pass.

The run uses the app memory mode that fits in the VRAM free when it starts (--vram picks one), and
waits for that much free VRAM rather than spill into shared memory (--wait-min, default 30).

What counts as generation code (what can change what inference makes): the inference-relevant part of
src-tauri (SRC_SCOPE: the GPU crate and what it links, the CPU kernels, the studio kernel, the plugin
engine, the Cargo inputs, and the host files that start, feed and size the worker; the window, shell
start-up, webguard, mcp and logging are outside), the build/check scripts, the sd.cpp and
SkinTokens patches, and the built-in JS plugins that hold the `gpu` or `llm` permission.

The pre-commit hook (scripts/hooks/pre-commit, installed by `cargo xtask install-hooks`) refuses a
commit that changes generation code unless that exact code passed this check. A pass is recorded in
.git/polysprite-gpu-check as one hash of those src-tauri files and plugin/support files, so it holds
until any of them changes again.
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCOPE = "src-tauri"
# Built-in plugins reach the worker only through ctx.gpu / ctx.onnx / ctx.generate2d / ctx.llm, which
# the manifest's `permissions` gate: the plugins that hold `gpu` or `llm` count (engine JavaScript and plugin.toml).
PLUGIN_SCOPE = "plugins"
PLUGIN_WORKER_PERMISSION = re.compile(r"^\s*permissions\s*=\s*\[[^\]]*\"(gpu|llm)\"", re.M)

# The part of src-tauri that can change what inference makes (relative to src-tauri/; a folder ends in /):
# the GPU worker crate and what it links (sd.cpp/ggml, ONNX, SkinTokens, the CPU kernels, the plugin
# engine), the studio kernel files that marshal worker calls, find models, talk to the LLM, build the
# tool specs it is sent, hold the settings it is given, build the ctx.gpu / ctx.llm calls of
# plugins and run the kernel ops plugins call around generation, the Cargo inputs that pick their versions
# and features, and the host files that start, feed, serialize or size the worker. The rest of the studio
# kernel (frames, undo, storage, projects) changes no inference.
SRC_SCOPE = (
    "crates/gpu/", "crates/kernels/", "crates/plugin-engine/",
    "crates/studio-kernel/src/gpu.rs", "crates/studio-kernel/src/models.rs", "crates/studio-kernel/src/llm.rs",
    "crates/studio-kernel/src/settings.rs",      # the LLM settings (max tokens, context, temperature)
    "crates/studio-kernel/src/http.rs",          # openai_tool_specs: the tools the LLM is offered
    "crates/studio-kernel/src/plugins/host.rs",  # builds plugins' ctx.gpu / ctx.llm calls
    "crates/studio-kernel/src/plugins/kernels_bridge.rs",
    "Cargo.toml", "Cargo.lock", ".cargo/", "rust-toolchain.toml",
    "src/lib.rs", "src/infer/",
    "src/shell/mod.rs",             # spawns --infer-worker and runs its entry point
    "src/studio/mod.rs",            # host modules
    "src/studio/infer_client.rs",   # the worker client: calls, retries, environment, lifecycle
    "src/studio/kernel_host.rs",    # studio kernel host adapter bridging worker calls and GPU turns
    "src/studio/jobs.rs",           # the GPU lock and cancellation
    "src/studio/vram.rs",           # memory tier and out-of-memory step-down
    "src/studio/settings.rs",       # model folder resolution and the settings the worker is given
    "src/studio/server.rs",         # builds the worker client and memory policy
)
# The SteamOS / Linux shell (src-tauri/cef) is neither in the Windows host nor in generation.
LINUX_SHELL = "src-tauri/cef/"
SUPPORT_FILES = (
    "scripts/gpu_check.py", "scripts/build_host.py",
    "scripts/build_skintokens.py", "scripts/build_sdcpp.py",
    "tests/e2e/gpu_golden_path.py", "tests/fixtures/language/plugin.js", "tests/fixtures/language/plugin.toml",
    "third_party/patches/sd_cpp_anima.patch", "third_party/patches/skintokens_humanoid22.patch",
    "third_party/patches/skintokens_inprocess.patch", "src-tauri/crates/gpu/src/skintokens.cpp",
    "third_party/patches/skintokens_shared_ggml.patch", "third_party/patches/ggml_skintokens_precision.patch",
    "third_party/patches/skintokens_decode_fastpath.patch", "third_party/patches/llama_qwen4_tokenizer.patch",
    "third_party/sd_accel/accel.cpp", "third_party/sd_accel/accel.h", "third_party/sd_accel/accel_internal.hpp",
    "third_party/sd_accel/registry.cpp", "third_party/sd_accel/unimate_v3.cpp",
    "tests/gpu/skintokens_precision.cpp", "scripts/native_artifacts.py", "scripts/native_cache.py",
    "rust-toolchain.toml",
)
# Character-only plugin areas may use the character gate; shared native/state/model changes
# need both paths. Paths outside these areas are conservatively shared. The lowpoly plugin's
# T-pose code shares generate2d.js with props, so it stays shared.
CHARACTER_ONLY_FILES = ("plugins/lowpoly/lib/rig.js",)


def git(*args, env=None, check=True):
    r = subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def stamp_path():
    return os.path.join(ROOT, git("rev-parse", "--git-dir"), "polysprite-gpu-check")


def plugin_files():
    """The engine JavaScript and manifest of the built-in plugins that may reach the worker (their
    plugin.toml permissions name `gpu` or `llm`: ctx.gpu, ctx.onnx, ctx.generate2d and ctx.llm check them),
    tracked or new, not ignored. A plugin's pages (under its ui/ folder) run in the window, never generation."""
    files = git("ls-files", "-co", "--exclude-standard", "--", PLUGIN_SCOPE).splitlines()
    files = [f for f in files if Path(ROOT, f).is_file()]
    reaching = set()
    for f in files:
        parts = f.split("/")
        if len(parts) == 3 and parts[2] == "plugin.toml" and PLUGIN_WORKER_PERMISSION.search(
                Path(ROOT, f).read_text(encoding="utf-8", errors="replace")):
            reaching.add(parts[1])
    return [f for f in files if f.split("/")[1:2] and f.split("/")[1] in reaching
            and (f.endswith((".js", "/plugin.toml"))) and "/ui/" not in f]


def py_scope():
    """(repo-relative plugin & support files the check covers, info)."""
    return sorted(set(SUPPORT_FILES) | set(plugin_files())), {}


def index_blobs(files):
    """{path: blob} of these files as the commit will record them ('-' when not in it)."""
    out = {f: "-" for f in files}
    if files:
        for line in git("ls-files", "-s", "--", *files).splitlines():
            meta, _, path = line.partition("\t")
            if path in out:
                out[path] = meta.split()[1]
    return out


def worktree_blobs(files):
    """{path: blob} of these files on disk ('-' when missing)."""
    out = {f: "-" for f in files}
    present = [f for f in files if os.path.isfile(os.path.join(ROOT, f))]
    if present:
        for f, h in zip(present, git("hash-object", "--", *present).splitlines()):
            out[f] = h
    return out


def fingerprint(tree, blobs):
    """One hash for the in-scope src-tauri files and the covered plugin/support files."""
    if not blobs:
        return tree
    h = hashlib.sha1(f"{SCOPE} {tree}\n".encode())
    for path in sorted(blobs):
        h.update(f"{path} {blobs[path]}\n".encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- what changed


def in_src_scope(path):
    """True for a src-tauri file that can change what inference makes (SRC_SCOPE)."""
    if not path.startswith(SCOPE + "/") or path.endswith(".md") or path.startswith(LINUX_SHELL):
        return False
    rel = path[len(SCOPE) + 1:]
    return any(rel.startswith(s) if s.endswith("/") else rel == s for s in SRC_SCOPE)


def is_generation_path(path, covered_files=()):
    return path in covered_files or path in SUPPORT_FILES or in_src_scope(path)


def needed_kind(paths, covered_files=()):
    gen = [p for p in paths if is_generation_path(p, covered_files)]
    if not gen:
        return None, gen
    if all(p in CHARACTER_ONLY_FILES for p in gen):
        return "character", gen
    return "both", gen


def _tree_hash(blobs):
    h = hashlib.sha1()
    for path in sorted(blobs):
        h.update(f"{path} {blobs[path]}\n".encode())
    return h.hexdigest()


def index_tree():
    """One hash of the in-scope src-tauri files as the commit will record them."""
    blobs = {}
    for line in git("ls-files", "-s", "--", SCOPE).splitlines():
        meta, _, path = line.partition("\t")
        if in_src_scope(path):
            blobs[path] = meta.split()[1]
    return _tree_hash(blobs)


def worktree_tree():
    """One hash of the in-scope src-tauri files as they are on disk (tracked and new files, .gitignore respected)."""
    paths = [p for p in git("ls-files", "-co", "--exclude-standard", "--", SCOPE).splitlines()
             if in_src_scope(p) and os.path.isfile(os.path.join(ROOT, p))]
    return _tree_hash(worktree_blobs(paths))


def passed(tree, kind):
    """True when this code (fingerprint) passed a run that covers `kind`."""
    try:
        with open(stamp_path(), encoding="utf-8") as f:
            rows = [ln.split() for ln in f if ln.strip()]
    except OSError:
        return False
    return any(r[0] == tree and (r[1] == "both" or r[1] == kind) for r in rows if len(r) >= 2)


def record_pass(tree, kind, mode="quick"):
    path = stamp_path()
    try:
        with open(path, encoding="utf-8") as f:
            rows = [ln for ln in f if ln.strip()]
    except OSError:
        rows = []
    rows.append(f"{tree} {kind} {time.strftime('%Y-%m-%d %H:%M')} {mode}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(rows[-20:])


def _short(p):
    return p[len(SCOPE) + 1:] if p.startswith(SCOPE + "/") else p


def cmd_status():
    staged = git("diff", "--cached", "--name-only", "--diff-filter=ACMRD").splitlines()
    if not any(p.startswith((SCOPE + "/", PLUGIN_SCOPE + "/")) or p in SUPPORT_FILES for p in staged):
        return 0
    covered, _info = py_scope()
    kind, gen = needed_kind(staged, set(covered))
    if kind is None:
        return 0
    if passed(fingerprint(index_tree(), index_blobs(covered)), kind):
        print("[gpu-check] this generation code already passed the GPU check")
        return 0
    shown = ", ".join(_short(p) for p in gen[:6]) + (" ..." if len(gen) > 6 else "")
    print(f"[gpu-check] this commit changes generation code ({shown}); it needs the GPU check"
          f" ({'a character and a prop, a few minutes each' if kind == 'both' else 'a character, a few minutes'})")
    return 1


def cmd_scope():
    t0 = time.perf_counter()
    files, info = py_scope()
    dt = time.perf_counter() - t0
    if info.get("note"):
        print(f"[gpu-check] {info['note']}")
    print(f"[gpu-check] {len(files)} plugin/build files covered ({dt:.2f} s), besides {SCOPE}:")
    for f in files:
        print(f"  {f}")
    return 0


def ensure_host():
    """This checkout's published host (scripts/native_artifacts.py), built first with `cargo xtask build`
    (scripts/build_host.py) when there is none."""
    from native_artifacts import resolve_host
    try:
        host = resolve_host(ROOT, os.environ)
        print(f"[gpu-check] reusing matching host: {host}", flush=True)
        return str(host)
    except RuntimeError:
        print("[gpu-check] building host (no published build matches these native sources)", flush=True)
    if subprocess.run([sys.executable, "-u", os.path.join(ROOT, "scripts/build_host.py"), "--no-sync"],
                      cwd=ROOT).returncode:
        return None
    try:
        return str(resolve_host(ROOT, os.environ))
    except RuntimeError:
        return None


def cmd_run(kind, force, vram="auto", wait_min=30.0, full=False):
    changed = git("diff", "HEAD", "--name-only").splitlines() + \
        git("ls-files", "--others", "--exclude-standard", "--", SCOPE, PLUGIN_SCOPE, *SUPPORT_FILES).splitlines()
    covered, info = py_scope()
    if info.get("note"):
        print(f"[gpu-check] {info['note']}")
    auto, _ = needed_kind(changed, set(covered))
    kind = kind or auto or "both"
    tree = fingerprint(worktree_tree(), worktree_blobs(covered))
    if passed(tree, kind) and not force:
        print(f"[gpu-check] this code already passed ({kind}); --force runs it again")
        return 0
    t0 = time.time()
    if subprocess.run([sys.executable, "-I", os.path.join(ROOT, "scripts/check_boundary.py")], cwd=ROOT).returncode != 0:
        print("[gpu-check] FAIL: studio boundary check failed")
        return 1
    exe = ensure_host()
    if exe is None:
        print("[gpu-check] FAIL: the host build failed")
        return 1
    if fingerprint(worktree_tree(), worktree_blobs(covered)) != tree:
        print("[gpu-check] FAIL: the code changed during artifact preparation; run the check again")
        return 1
    mode = "full" if full else "quick"
    print(f"[gpu-check] GPU golden path: {kind}, {mode}", flush=True)
    rc = subprocess.run([sys.executable, "-u", os.path.join(ROOT, "tests", "e2e", "gpu_golden_path.py"),
                         "--kind", kind, "--rust-exe", exe, "--vram", vram,
                         "--wait-min", str(wait_min)] + ([] if full else ["--quick"]), cwd=ROOT).returncode
    if rc == 3:
        print("[gpu-check] not run: free VRAM could not be verified at a usable tier; nothing recorded")
        return 1
    if rc != 0:
        print("[gpu-check] FAIL: the GPU golden path failed (see above)")
        return 1
    if fingerprint(worktree_tree(), worktree_blobs(covered)) != tree:
        print("[gpu-check] FAIL: the code changed during the GPU run; nothing recorded")
        return 1
    record_pass(tree, kind, mode)
    print(f"[gpu-check] PASS in {time.time() - t0:.0f} s; recorded for this code")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    run = sub.add_parser("run", help="reuse matching native artifacts or build, run the GPU golden path, record a pass")
    run.add_argument("--kind", choices=("character", "prop", "both"), default=None,
                     help="default: both for shared generation code, character for character-only areas")
    run.add_argument("--force", action="store_true", help="run even if this code already passed")
    run.add_argument("--full", action="store_true",
                     help="normal paint size and steps (for painting changes and releases); default quick")
    run.add_argument("--vram", choices=("auto", "8", "12", "16", "24"), default="auto",
                     help="app memory mode in GB (default auto: the largest that fits in free VRAM)")
    run.add_argument("--wait-min", type=float, default=30.0,
                     help="how long to wait for enough free VRAM (default 30)")
    sub.add_parser("status", help="exit 0 when the staged commit needs no check or already passed")
    sub.add_parser("scope", help="list the plugin/build files the check covers")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        return cmd_status()
    if args.cmd == "scope":
        return cmd_scope()
    return cmd_run(getattr(args, "kind", None), getattr(args, "force", False),
                   getattr(args, "vram", "auto"), getattr(args, "wait_min", 30.0),
                   getattr(args, "full", False))


if __name__ == "__main__":
    sys.exit(main())
