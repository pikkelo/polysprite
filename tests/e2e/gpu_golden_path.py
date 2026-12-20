"""The full GPU pipeline on a sandbox engine, end to end. Never part of run.py; cargo xtask gpu-check
runs it before commits that change generation code. `--cpu` runs the shared generation checks
against a synthetic worker without querying or using a GPU.

    <e2e python> tests/e2e/gpu_golden_path.py [--kind character|prop|both] [--quick] [--keep] [--gpu-lock PATH] [--ui]

concept -> T-pose -> mesh -> texture (paint + refine + bake) -> auto-rig ->
export, through the engine's agent jobs API (the same tools the MCP server uses), on a sandbox
engine: a free port (never 7865), temp data / projects / logs / exports / settings, the real
models folder read-only (the app's data folder in developer mode, or POLYSPRITE_MODELS_ROOT). Takes 3-8 minutes
and needs the models and a GPU. Props skip the T-pose and rig steps and add
Front & Size, parts and icons instead.

--gpu-lock PATH   wait for / hold a lock file while the GPU runs (created with open(path, 'x'); a
                  lock older than 45 min is treated as stale), so two GPU jobs never overlap.
                  Also POLYSPRITE_GPU_LOCK.
--ui              afterwards open the finished project in Edge (Playwright) and check it loads
                  with no console errors (needs the test venv's Python to run this script).
--keep            keep the sandbox (the saved project and the export zip) for a look afterwards.

--record [DIR]    also save what the GPU worker was asked and wrote, per kind, into DIR/<kind>/ (default
                  tests/fixtures/worker_recordings): the CPU golden path (tests/parity/test_golden_replay.py)
                  replays it through the stand-in worker. Images are stored at most 512 px, meshes and
                  latents xz-compressed; a kind's recording is replaced only when its run passed.

--kind both       a character, then a prop, on the same engine.

On a host built with --llm, every run (except --record) then checks the built-in language model on the same worker, right after
the generation steps. It needs the fixture's local model and image reader in the models folder.
--quick           select the Fast MV-Paint preset and use four steps for refinement.
                  Every generation step still runs. Full uses the Standard MV-Paint preset.
--cpu             use synthetic stand-in replies for the generation workflow.
                  The standalone language model performance checks run only with the real worker.
--vram GB         the app's memory mode (8 | 12 | 16 | 24; default auto: the largest that fits in
                  the VRAM free right now). The run waits up to --wait-min minutes (default 30) for
                  that much free VRAM rather than spill into shared memory, and prints its own peak.
                  Exit code 3 when the GPU stayed too busy.

Exit code 0 when every step succeeded, each export zip holds a usable GLB (triangles within the
budget, a texture that isn't one flat colour, a skin and clips on characters), and the engine log
has no failed request, failed job or panic.
"""

import argparse
import base64
import contextlib
import io
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import time
import zipfile

MAX_FACES = 3000
# Exercise the selected MV-Paint preset, including its scheduler and inference steps.
QUICK_TEXTURE = {"paint_backend": "anima_mvpaint", "paint_quality": "fast"}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402

RECORDINGS = os.path.join(H.ROOT, "tests", "fixtures", "worker_recordings")
RECORDING_LIMIT_MB = 20  # all kinds together; the recorder warns above this


@contextlib.contextmanager
def gpu_lock(path, stale_s=45 * 60, poll_s=10.0):
    if not path:
        yield
        return
    while True:
        try:
            fd = open(path, "x")
            fd.write(f"polysprite gpu_golden_path pid {os.getpid()} {time.ctime()}\n")
            fd.close()
            break
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(path)
            except OSError:
                continue
            if age > stale_s:
                print(f"[golden] removing stale GPU lock ({age / 60:.0f} min old)")
                with contextlib.suppress(OSError):
                    os.remove(path)
                continue
            print(f"[golden] GPU busy (lock {age / 60:.1f} min old), waiting…", flush=True)
            time.sleep(poll_s)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


# ----------------------------------------------------------------------------- GPU memory
# The run shares the GPU with other work. Rather than spill into shared system memory, it picks an
# app memory mode that fits in the VRAM that is free now (or the one asked for), waits until that
# much is free, and reports the sandbox app's own peak, dedicated and shared, from the Windows
# per-process GPU counters (the card-wide figure would include the other work).

TIER_NEED_GB = {"8": 8.0, "12": 12.0, "16": 16.0, "24": 20.5}  # free VRAM each app mode needs


def gpu_memory_mb():
    """(total, free) VRAM of GPU 0 in MiB from nvidia-smi, else Linux sysfs (AMD), or None."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        total, free = (float(x) for x in out.stdout.strip().splitlines()[0].split(","))
        return total, free
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return sysfs_gpu_memory_mb()


def sysfs_gpu_memory_mb():
    """(total, free) MiB of the first amdgpu device. An integrated GPU (Steam Deck) has a small VRAM
    carve-out and works mostly from GTT (shared system memory), so GTT counts there."""
    from pathlib import Path
    for device in sorted(Path("/sys/class/drm").glob("card*/device")):
        try:
            read = lambda name: int((device / name).read_text()) / 1048576
            total, used = read("mem_info_vram_total"), read("mem_info_vram_used")
            if total < 4096:
                total, used = total + read("mem_info_gtt_total"), used + read("mem_info_gtt_used")
            return total, total - used
        except (OSError, ValueError):
            continue
    return None


def wait_for_vram(tier, wait_min):
    """Choose the app memory mode and wait until it fits. Returns the tier, or None on timeout."""
    t0, last_note = time.time(), 0.0
    while True:
        mem = gpu_memory_mb()
        if mem is None:
            print("[golden] cannot verify free VRAM (nvidia-smi, or amdgpu sysfs on Linux)", flush=True)
            return None
        free_gb = mem[1] / 1024.0
        if tier == "auto":
            fits = [t for t in ("24", "16", "12", "8") if TIER_NEED_GB[t] <= free_gb]
            if fits:
                print(f"[golden] {free_gb:.1f} GB VRAM free: app memory mode {fits[0]} GB", flush=True)
                return fits[0]
            need = TIER_NEED_GB["8"]
        else:
            need = TIER_NEED_GB[tier]
            if free_gb >= need:
                print(f"[golden] {free_gb:.1f} GB VRAM free: app memory mode {tier} GB", flush=True)
                return tier
        waited = time.time() - t0
        if waited >= wait_min * 60:
            print(f"[golden] still only {free_gb:.1f} GB VRAM free after {wait_min} min "
                  f"(needs {need:g} GB); giving up", flush=True)
            return None
        if waited - last_note >= 60 or last_note == 0.0:
            print(f"[golden] {free_gb:.1f} GB VRAM free, needs {need:g} GB; waiting "
                  f"(up to {wait_min} min)", flush=True)
            last_note = max(waited, 1.0)
        time.sleep(15)


_SAMPLER_PS = r"""
$root = [int]$args[0]
while ($true) {
  $all = Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId
  $ids = New-Object 'System.Collections.Generic.HashSet[int]'
  [void]$ids.Add($root)
  do {
    $n = $ids.Count
    foreach ($p in $all) { if ($ids.Contains([int]$p.ParentProcessId)) { [void]$ids.Add([int]$p.ProcessId) } }
  } while ($ids.Count -ne $n)
  $d = 0; $s = 0
  $cs = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples
  foreach ($c in $cs) {
    if ($c.InstanceName -match '^pid_(\d+)_' -and $ids.Contains([int]$Matches[1])) {
      if ($c.Path -like '*dedicated usage') { $d += $c.CookedValue } else { $s += $c.CookedValue }
    }
  }
  $free = -1
  try { $free = [double]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1) } catch {}
  [Console]::Out.WriteLine("$d $s $free")
  [Console]::Out.Flush()
  Start-Sleep -Seconds 2
}
"""


class VramSampler:
    """Peak dedicated and shared GPU memory of a process tree (Windows only; a no-op elsewhere)."""

    def __init__(self):
        self.proc, self.thread = None, None
        self.peak_dedicated = self.peak_shared = self.min_free_mb = None

    def start(self, pid):
        if os.name != "nt":
            return
        import subprocess
        import threading
        self.proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             "& {" + _SAMPLER_PS + "}", str(pid)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                d, s, free = (float(x) for x in line.split())
            except ValueError:
                continue
            self.peak_dedicated = max(self.peak_dedicated or 0.0, d)
            self.peak_shared = max(self.peak_shared or 0.0, s)
            if free >= 0:
                self.min_free_mb = free if self.min_free_mb is None else min(self.min_free_mb, free)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        self.proc = None

    def report(self, tier):
        if self.peak_dedicated is None:
            return "[golden] VRAM: no reading (needs the Windows GPU counters)"
        gb = 1024.0 ** 3
        msg = (f"[golden] VRAM (this run only, memory mode {tier} GB): peak {self.peak_dedicated / gb:.1f} GB"
               f" on the GPU, {(self.peak_shared or 0.0) / gb:.1f} GB in system memory")
        if self.min_free_mb is not None:
            msg += f"; the card never had less than {self.min_free_mb / 1024.0:.1f} GB free"
            if self.min_free_mb < 512:
                msg += "  <-- VRAM FULL: the driver may have moved memory into system RAM"
        return msg


ON_TOOL = None  # called with each tool's name before it runs (the recorder tags worker calls with it)


def run_tool(base, tool, args, timeout=900, *, plugin=None):
    if ON_TOOL is not None:
        ON_TOOL(tool)
    t0 = time.time()
    field = "action" if plugin else "tool"
    headers = {"X-Polysprite-Actor": f"plugin:{plugin}"} if plugin else None
    r = H.http(base, "/api/lite/jobs", body={field: tool, "args": args}, headers=headers)
    if r.status != 200:
        raise RuntimeError(f"{tool}: HTTP {r.status} {r.body[:400]!r}")
    job = r.json()
    while job.get("status") not in ("succeeded", "failed", "cancelled", "interrupted"):
        if time.time() - t0 > timeout:
            H.http(base, f"/api/lite/jobs/{job['job_id']}/cancel", body={})
            raise RuntimeError(f"{tool}: timed out after {timeout} s")
        job = H.http(base, f"/api/lite/jobs/{job['job_id']}?wait=20", timeout=60).json()
    dt = time.time() - t0
    if job["status"] != "succeeded":
        raise RuntimeError(f"{tool} {job['status']}: {(job.get('error') or {}).get('detail')}")
    print(f"  ok  {dt:6.1f}s  {tool}", flush=True)
    return job.get("result") or {}


LLM_FIRST_S = 240  # the first answer includes loading the model (and compiling its shaders once)
LLM_PICTURE_S = 30


def llm_check(base):
    if not H.api("/settings/llm")["has_builtin"]:
        return
    source = pathlib.Path(H.ROOT, "tests/fixtures/language")
    shutil.copytree(source, H.Suite.path("data", "plugins", "language"))
    H.api("/plugins/reload", {})
    H.api("/plugins/enable", {"name": "language"})
    cfg = H.api("/settings/llm")
    model = next((m for m in cfg["models"] if m["key"] == cfg["app_key"]), None)
    if not model or not model["vision"] or cfg["default"] != model["key"]:
        raise RuntimeError("Install the language fixture's model and image reader in models/llm.")

    def ask(content, limit):
        start = time.time()
        reply = run_tool(base, "language.ask", {"key": model["key"], "content": content},
                         timeout=limit, plugin="language")
        if not reply.get("text", "").strip() or time.time() - start > limit:
            raise RuntimeError(f"Expected a built-in model answer within {limit} s")

    ask("Name a colour.", LLM_FIRST_S)
    warm = H.api("/llm/warm", {"task": "language.writer"}, timeout=LLM_FIRST_S + 60)
    if not warm.get("warmed"):
        raise RuntimeError(f"Language model warm-up failed: {warm}")
    preview = run_tool(base, "render_preview", {"views": ["front"], "size": 256})
    png = base64.b64encode(H.http(base, preview["images"][0]["url"]).body).decode("ascii")
    ask([{"type": "text", "text": "Name a colour in the picture."},
         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}], LLM_PICTURE_S)


def pipeline(base, kind, quick=False, sandbox=None):
    def concept(action, args):
        return run_tool(base, action, args, plugin="concept")

    def lowpoly(action, args):
        return run_tool(base, action, args, plugin="lowpoly")

    if kind == "prop":
        identity = {"character_name": "Golden Cart", "category": "vehicle",
                    "appearance_tags": "wooden cart, two wheels, simple"}
    else:
        identity = {"character_name": "Golden Knight", "gender_tag": "1boy",
                    "appearance_tags": "knight, silver armour, blue cape, short brown hair"}
    run_tool(base, "new_project", {"kind": kind, "name": f"golden_{kind}"})
    concept("character.meta", identity)
    concept("concept.generate", {"seed": 1234})
    if kind == "character":
        lowpoly("tpose.generate", {"seed": 1234})
    lowpoly("mesh.generate", {"max_faces": MAX_FACES, "shape_model": "hy3d", "seed": 1234})
    if kind == "prop":
        lowpoly("prop.align", {})
    lowpoly("texture.paint", QUICK_TEXTURE if quick else {
        "paint_backend": "anima_mvpaint", "paint_quality": "standard",
    })
    lowpoly("texture.refine", {"steps": 4, "resolution": 512} if quick else {})
    if kind == "character":
        rig = lowpoly("rig.auto", {})
        lowpoly("rig.accept", {"candidate_id": rig["candidate_id"]})
    else:
        lowpoly("prop.parts_detect", {})
        lowpoly("prop.icons_render", {})
    preview = run_tool(base, "render_preview", {"views": ["front", "three_quarter"], "size": 256})
    if not preview.get("images"):
        raise RuntimeError("The preview tool did not return an image.")
    return lowpoly("export.save", {})


def read_glb(data):
    """(gltf json, bin chunk) of a GLB."""
    magic, _version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("not a GLB")
    gltf, binary, off = None, b"", 12
    while off + 8 <= len(data):
        n, ctype = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8: off + 8 + n]
        if ctype == b"JSON":
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == b"BIN\x00":
            binary = chunk
        off += 8 + n
    if gltf is None:
        raise ValueError("GLB without a JSON chunk")
    return gltf, binary


def glb_triangles(gltf):
    tris = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            acc = prim.get("indices")
            if acc is None:
                acc = prim.get("attributes", {}).get("POSITION")
            if acc is not None:
                tris += gltf["accessors"][acc]["count"] // 3
    return tris


def glb_image_spread(gltf, binary, files=None):
    """Largest per-channel standard deviation over the opaque pixels of any embedded image."""
    import numpy as np
    from PIL import Image

    best = 0.0
    for img in gltf.get("images", []):
        view = img.get("bufferView")
        if view is not None:
            bv = gltf["bufferViews"][view]
            start = bv.get("byteOffset", 0)
            raw = binary[start: start + bv["byteLength"]]
        else:  # an image file next to the GLB in the zip
            uri = img.get("uri", "")
            raw = next((d for n, d in (files or {}).items() if uri and n.endswith(uri)), None)
            if raw is None:
                continue
        px = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"), dtype=np.float32)
        opaque = px[..., 3] > 127
        if opaque.sum() < 16:
            continue
        best = max(best, float(px[opaque][:, :3].std(axis=0).max()))
    return best


def check_export(zip_path, kind):
    """The export holds a GLB a game could use: triangles within budget, a real texture and, on a
    character, a skin and clips. Returns a one-line summary; raises on a problem."""
    with zipfile.ZipFile(zip_path) as z:
        files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    glbs = {n: d for n, d in files.items() if n.lower().endswith(".glb")}
    if not glbs:
        raise RuntimeError(f"{os.path.basename(zip_path)} has no .glb")
    problems, notes = [], []
    textured = skinned = animated = False
    for name, data in glbs.items():
        try:
            gltf, binary = read_glb(data)
        except (ValueError, struct.error, UnicodeDecodeError) as exc:
            problems.append(f"{name}: {exc}")
            continue
        tris = glb_triangles(gltf)
        if tris == 0:
            problems.append(f"{name}: no triangles")
        elif tris > MAX_FACES * 1.25:
            problems.append(f"{name}: {tris} triangles for a {MAX_FACES} budget")
        spread = glb_image_spread(gltf, binary, files)
        textured |= spread > 6.0
        joints = max((len(s.get("joints", [])) for s in gltf.get("skins", [])), default=0)
        skinned |= joints >= 10
        animated |= bool(gltf.get("animations"))
        notes.append(f"{name}: {tris} tris, texture spread {spread:.1f}, {joints} joints, "
                     f"{len(gltf.get('animations', []))} clips")
    if not textured:
        problems.append("no GLB has a texture with more than one flat colour")
    if kind == "character" and not skinned:
        problems.append("the character GLB has no skin (10+ joints)")
    if kind == "character" and not animated:
        problems.append("the character GLB has no animation clips")
    for n in notes:
        print(f"[golden]   {n}")
    if problems:
        raise RuntimeError("; ".join(problems))


class WorkerRecorderRun:
    """--record: our own GPU worker behind a recording proxy (tests/parity/stand_in_worker.py), which the
    engine reaches through POLYSPRITE_INFER_URL. Each kind records into DIR/.<kind>.new/ and replaces
    DIR/<kind>/ once the whole run passed."""

    def __init__(self, out_base, places):
        sys.path.insert(0, os.path.join(H.ROOT, "tests", "parity"))
        import stand_in_worker as siw

        self.siw = siw
        self.out_base = os.path.abspath(out_base)
        self.port = H.free_port()
        self.proxy = siw.RecordingProxy(f"http://127.0.0.1:{self.port}")
        self.redact = siw.Redactor(places)
        self.models_dir = pathlib.Path(places["<models>"])
        self.proc = None
        self.begun = []  # every kind's recorder, for clean-up
        self.done = []  # (kind, recorder, meta) waiting for the run to pass

    def start(self, rust_exe, env, log_path, timeout=60.0):
        import subprocess
        import urllib.request

        env = {k: v for k, v in env.items() if k != "POLYSPRITE_INFER_URL"}
        log = open(log_path, "ab")
        self.proc = subprocess.Popen(
            [rust_exe, "--infer-worker", "--port", str(self.port), "--parent-pid", str(os.getpid())],
            cwd=H.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log.close()
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the GPU worker exited with {self.proc.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError(f"the GPU worker didn't answer within {timeout:.0f} s; see {log_path}")

    def begin(self, kind):
        global ON_TOOL
        tmp = os.path.join(self.out_base, f".{kind}.new")
        shutil.rmtree(tmp, ignore_errors=True)
        rec = self.siw.Recorder(tmp, self.redact)
        self.begun.append(rec)
        self.proxy.recorder = rec
        ON_TOOL = lambda tool: setattr(rec, "tool", tool)  # noqa: E731
        return rec

    def end(self, kind, **meta):
        global ON_TOOL
        rec, self.proxy.recorder, ON_TOOL = self.proxy.recorder, None, None
        self.done.append((kind, rec, meta))

    def publish(self):
        total = 0
        for kind, rec, meta in self.done:
            rec.save(kind=kind, **meta)
            final = os.path.join(self.out_base, kind)
            self.siw.replace_dir(rec.dir, pathlib.Path(final))
            size = sum(os.path.getsize(os.path.join(final, f)) for f in os.listdir(final))
            total += size
            print(f"[golden] recorded {len(rec.calls)} worker calls for the {kind}: {final} ({size / 1e6:.1f} MB)")
        if total > RECORDING_LIMIT_MB * 1e6:
            print(f"[golden] WARNING: the recordings are {total / 1e6:.1f} MB, over {RECORDING_LIMIT_MB} MB")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=20)
        self.proc = None
        self.proxy.close()
        for rec in self.begun:
            shutil.rmtree(rec.dir, ignore_errors=True)  # gone already when published


def engine_log_errors(sandbox):
    """Failed requests, failed jobs and panics the sandbox engine logged."""
    path = os.path.join(sandbox, "logs", "engine.log")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [ln.rstrip() for ln in f
                if " err " in ln and ("[HTTP]" in ln or "[JOB]" in ln or "[PANIC]" in ln)]


def run_kind(base, sandbox, kind, quick):
    exports = pathlib.Path(sandbox) / "exports"
    before = {path.name for path in exports.glob("*.zip")}
    saved = pipeline(base, kind, quick=quick, sandbox=sandbox)
    archive = exports / saved["file"]
    if not archive.is_file() or archive.name in before or archive.suffix.lower() != ".zip":
        raise RuntimeError(f"{kind}: the export did not return a new sandbox ZIP")
    check_export(archive, kind)
    return archive


def cpu_engine(sandbox, exe, worker, *, files=(), dirs=(), tier="16", worker_url=None):
    """Prepare the real studio with sparse stand-in weights and isolated model and app data."""
    from make_fixtures import humanoid_glb
    from golden_stand_in import stage_golden_models

    sandbox = pathlib.Path(sandbox)
    models = sandbox / "models"
    stage_golden_models(models, sandbox / "data", files, dirs)
    fixture = sandbox / "humanoid.glb"
    humanoid_glb(str(fixture))
    worker.default_glb = fixture.read_bytes()
    no_vulkan = str(sandbox / "no-vulkan-driver.json")
    return H.Engine(str(sandbox), H.free_port(), str(sandbox), rust_exe=exe, extra_env={
        "POLYSPRITE_INFER_URL": worker_url or worker.url, "POLYSPRITE_DEV": "1",
        "POLYSPRITE_GPU_MEMORY_TIER": str(tier), "POLYSPRITE_PLUGIN_MODELS_DIR": str(models / "plugins"),
        "CUDA_VISIBLE_DEVICES": "-1", "VK_ICD_FILENAMES": no_vulkan, "VK_DRIVER_FILES": no_vulkan,
        "VK_LOADER_DRIVERS_DISABLE": "*",
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kind", choices=("character", "prop", "both"), default="character")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smaller, faster texture step (QUICK_TEXTURE)")
    ap.add_argument("--ui", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="run the generation pipeline with a synthetic CPU worker")
    ap.add_argument("--gpu-lock", default=os.environ.get("POLYSPRITE_GPU_LOCK", ""))
    ap.add_argument("--rust", action="store_true", help=argparse.SUPPRESS)  # always on now
    ap.add_argument("--rust-exe", default=None, help="explicit path to polysprite.exe")
    ap.add_argument("--vram", choices=("auto", "8", "12", "16", "24"), default="auto",
                    help="app memory mode in GB; auto: the largest that fits in the VRAM free now")
    ap.add_argument("--wait-min", type=float, default=30.0,
                    help="how long to wait for enough free VRAM (default 30 min)")
    ap.add_argument("--record", nargs="?", const=RECORDINGS, default=None, metavar="DIR",
                    help="save the worker's requests and outputs per kind for the CPU golden path "
                         "(default tests/fixtures/worker_recordings)")
    args = ap.parse_args(argv)
    if args.cpu and args.record:
        ap.error("Use test_golden_replay.py to record and replay a synthetic run.")

    rust_exe = os.path.abspath(args.rust_exe) if args.rust_exe else H.find_rust_exe()
    if not rust_exe or not os.path.isfile(rust_exe):
        print("[golden] no build of this checkout (run `cargo xtask build` or pass --rust-exe)")
        return 2
    sandbox = tempfile.mkdtemp(prefix="polysprite_golden_")
    if args.cpu:
        return cpu_main(args, sandbox, rust_exe)
    models_root, note = H.choose_models_root(sandbox)
    if "sandbox" in note and not os.environ.get("POLYSPRITE_MODELS_ROOT"):
        print("[golden] needs the real models: set POLYSPRITE_MODELS_ROOT=<repo>\\data and"
              " POLYSPRITE_ORT_DIR=<repo>\\runtime\\ort (tests/README.md, landing step 2),"
              " or run from a checkout in developer mode (dev.local)")
        shutil.rmtree(sandbox, ignore_errors=True)
        return 2
    models_root = os.environ.get("POLYSPRITE_MODELS_ROOT") or models_root
    with gpu_lock(args.gpu_lock):
        return gpu_main(args, sandbox, rust_exe, models_root)


def gpu_main(args, sandbox, rust_exe, models_root):
    tier = wait_for_vram(args.vram, args.wait_min)
    if tier is None:
        shutil.rmtree(sandbox, ignore_errors=True)
        return 3
    extra_env = {"POLYSPRITE_GPU_MEMORY_TIER": tier,
                 "POLYSPRITE_PLUGIN_MODELS_DIR": os.path.join(models_root, "models", "plugins")}
    recorder = None
    if args.record:
        recorder = WorkerRecorderRun(args.record, {
            "<sandbox>": sandbox, "<models>": os.path.join(models_root, "models"), "<root>": H.ROOT,
            "<tmp>": tempfile.gettempdir(), "<home>": os.path.expanduser("~")})
        extra_env["POLYSPRITE_INFER_URL"] = recorder.proxy.url
    engine = H.Engine(sandbox, H.free_port(), models_root, gpu=True, rust_exe=rust_exe, extra_env=extra_env)
    sampler = VramSampler()
    H.Suite.engine, H.Suite.sandbox = engine, sandbox
    rc = 1
    t0 = time.time()
    try:
        print(f"[golden] sandbox {sandbox}; models {models_root}"
              + ("; quick texture " + json.dumps(QUICK_TEXTURE) if args.quick else "")
              + (f"; recording into {recorder.out_base}" if recorder else ""))
        if recorder:
            recorder.start(rust_exe, engine.env(), os.path.join(sandbox, "worker.log"))
        engine.start()
        # the recorder's worker is this script's child, not the engine's: sample the whole tree
        sampler.start(os.getpid() if recorder else engine.proc.pid)
        kinds = ["character", "prop"] if args.kind == "both" else [args.kind]
        for kind in kinds:
            print(f"[golden] {kind}", flush=True)
            if recorder:
                recorder.begin(kind)
            run_kind(engine.base, sandbox, kind, args.quick)
            if recorder:
                recorder.end(kind, quick=bool(args.quick), max_faces=MAX_FACES, vram_tier=tier,
                             recorded=time.strftime("%Y-%m-%d"))
        if not recorder:
            llm_check(engine.base)
        H.http(engine.base, "/api/lite/unload", body={})  # free the VRAM before the lock goes
        errors = engine_log_errors(sandbox)
        if errors:
            raise RuntimeError("the engine logged errors:\n  " + "\n  ".join(errors[:10]))
        if args.ui:
            ui_check(f"golden_{kinds[-1]}")
        if recorder:
            recorder.publish()
        rc = 0
        print(f"[golden] PASS in {time.time() - t0:.0f} s")
    except Exception as exc:
        print(f"[golden] FAIL: {exc}\n[golden] engine log: {os.path.join(sandbox, 'logs', 'engine.log')}"
              f" (console: {engine.log_path})")
    finally:
        engine.stop()
        if recorder:
            recorder.stop()
        sampler.stop()
        print(sampler.report(tier), flush=True)
        H.Suite.close_browser()
        if args.keep or rc:
            print(f"[golden] sandbox kept: {sandbox}")
        else:
            shutil.rmtree(sandbox, ignore_errors=True)
    return rc


def cpu_main(args, sandbox, exe):
    sys.path.insert(0, os.path.join(H.ROOT, "tests", "parity"))
    from stand_in_worker import StandInWorker
    from sandbox_cleanup import remove_owned_tree

    worker = StandInWorker()
    engine = None
    rc = 1
    try:
        engine = cpu_engine(sandbox, exe, worker)
        H.Suite.engine, H.Suite.sandbox = engine, sandbox
        engine.start()
        kinds = ["character", "prop"] if args.kind == "both" else [args.kind]
        for kind in kinds:
            run_kind(engine.base, sandbox, kind, args.quick)
        errors = engine_log_errors(sandbox)
        if errors or worker.unknown:
            raise RuntimeError(f"Engine errors: {errors[:10]}; unexpected worker requests: {worker.unknown}")
        if args.ui:
            ui_check(f"golden_{kinds[-1]}")
        rc = 0
        print("[golden] CPU stand-in PASS", flush=True)
    except Exception as exc:
        print(f"[golden] CPU stand-in FAIL: {exc}", flush=True)
    finally:
        H.Suite.close_browser()
        if engine is not None:
            engine.stop()
        worker.close()
        if args.keep or rc:
            print(f"[golden] sandbox kept: {sandbox}")
        else:
            path = pathlib.Path(sandbox)
            remove_owned_tree(path, path.parent)
    return rc


def ui_check(project):
    """Open the finished project in the UI: it loads, the mesh shows, no console errors."""
    import unittest

    class GoldenUi(H.E2ETest):
        def setUp(self):  # keep the finished workspace (no reset)
            self.console, self._allowed, self.requests = [], [], []
            self.page = self.context = None
            self.open_app()

        def test_loads(self):
            self.goto_3d()
            self.assertGreater(self.page.evaluate("() => inspectGltfScene(currentGroup).tris"), 0)
            self.assertEqual(self.status_text(), f"{project} · saved")

    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GoldenUi))
    if not res.wasSuccessful():
        raise RuntimeError("UI check failed")


if __name__ == "__main__":
    sys.exit(main())
