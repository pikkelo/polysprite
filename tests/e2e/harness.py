"""E2E smoke-suite harness: sandbox engine, HTTP helpers, Playwright browser, test base class.

No pytest: plain `unittest` + Playwright (sync API). `tests/e2e/run.py` starts isolated workers, each with its own sandbox,
engine, fixtures and browser, to run the `test_*.py` modules in this folder; see README.md "Tests".

Rules the harness enforces:
  * the engine runs on a free port (never 7865) with its own temp data / projects / logs / exports /
    settings (POLYSPRITE_* env vars), no GPU (CUDA_VISIBLE_DEVICES=-1) and no network (HF offline);
  * the models folder is only read: in developer mode the app's own data folder is used when the bundled
    add-ons are already in it (so the engine's start-up copy is a no-op), otherwise an empty
    sandbox models folder;
  * every test gets a fresh browser context and a new empty project (POST /projects/create);
  * any console.error / pageerror fails the test unless the test allowed it (`allow_console`);
  * a failing test leaves its screenshot and console log in its run/worker artifact directory.

The engine's CSP forbids eval, so `page.wait_for_function("...")` is not used: `wait_js` polls
`page.evaluate` instead.
"""

import base64
import functools
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path

E2E_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(E2E_DIR))
if os.path.join(ROOT, "tests") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tests"))
import checkout_env  # noqa: E402

ARTIFACTS_DIR = os.path.join(E2E_DIR, "_artifacts")
APP_PORT = 7865  # the desktop app's port: never used by the suite

# ----------------------------------------------------------------------------- dev mode


def read_dev_local():
    out = {}
    try:
        with open(os.path.join(ROOT, "dev.local"), encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip().lower()] = v.strip().strip('"')
    except OSError:
        pass
    return out


def dev_mode():
    env = os.environ.get("POLYSPRITE_DEV", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return os.path.isfile(os.path.join(ROOT, "dev.local"))


def find_rust_exe():
    return str(checkout_env.find_host())


def free_port():
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port != APP_PORT:
            return port
    raise RuntimeError("no free port")


def choose_models_root(sandbox_dir):
    """(env override or None, description). Read-only use of the app's own models, else a sandbox one."""
    if dev_mode():
        root = os.path.join(ROOT, "data")
        if os.path.isdir(os.path.join(root, "models")):
            return root, f"app models folder (read-only): {root}"
    sb = os.path.join(sandbox_dir, "library")  # its models are in library/models, as data/models in the app
    os.makedirs(sb, exist_ok=True)
    return sb, "empty sandbox models folder"


# ----------------------------------------------------------------------------- engine


class Engine:
    def __init__(self, sandbox, port, models_root, gpu=False, rust_exe=None, extra_env=None):
        self.sandbox, self.port, self.models_root = sandbox, port, models_root
        self.gpu = gpu  # only gpu_golden_path.py turns this on
        self.extra_env = dict(extra_env or {})  # set after the POLYSPRITE_* filter
        self.rust_exe = rust_exe
        self.proc = None
        self.log_path = os.path.join(sandbox, "engine.log")
        self.base = f"http://127.0.0.1:{port}"
        assert port != APP_PORT

    def env(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("POLYSPRITE_", "CHARGEN_"))}
        # which app folder, Python, and ORT runtime the exe uses (a shared prebuilt exe serving a worktree's ui/ and app/)
        for keep in ("POLYSPRITE_DEV", "POLYSPRITE_ORT_DIR", "POLYSPRITE_PLUGIN_MODELS"):
            if keep in os.environ:
                env[keep] = os.environ[keep]
        # the tests' own checkout unless set; checkout_env.check_root refuses any other
        env["POLYSPRITE_ROOT"] = os.environ.get("POLYSPRITE_ROOT") or ROOT
        env["POLYSPRITE_PORT"] = str(self.port)
        for key, sub in (("POLYSPRITE_DATA_DIR", "data"), ("POLYSPRITE_PROJECTS_DIR", "projects"),
                         ("POLYSPRITE_LOGS_DIR", "logs"), ("POLYSPRITE_SETTINGS_PATH", "settings.json"),
                         ("POLYSPRITE_EXPORTS_DIR", "exports"), ("POLYSPRITE_PLUGIN_MODELS_DIR", "plugin-models")):
            env[key] = os.path.join(self.sandbox, sub)
        env.update({
            "POLYSPRITE_MODELS_ROOT": self.models_root,
            "POLYSPRITE_NO_OPEN": "1",          # Show in Folder answers ok without opening Explorer
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        })
        if not self.gpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # the smoke suite never touches the GPU
            env.update(checkout_env.NO_GPU_MACHINE)
        elif env.get("CUDA_VISIBLE_DEVICES") == "-1":
            del env["CUDA_VISIBLE_DEVICES"]  # the tests' CPU setting: plugin models would run on the CPU without a word
        env.update(self.extra_env)
        env["POLYSPRITE_PORT"] = str(self.port)
        return env

    def start(self, timeout=120.0):
        os.makedirs(self.sandbox, exist_ok=True)
        log = open(self.log_path, "ab")
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if not self.rust_exe:
            raise RuntimeError("no polysprite.exe to test")
        cmd = [self.rust_exe, "--studio-server", "--port", str(self.port)]
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT, env=self.env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags)
        log.close()
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited with {self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(self.base + "/api/health", timeout=2) as r:
                    ready = r.status == 200
            except (urllib.error.URLError, OSError):
                ready = False
            if ready:
                try:
                    checkout_env.check_root(self.base)  # never test another checkout's ui/ and app/
                except RuntimeError:
                    self.stop()
                    raise
                return time.time() - t0
            time.sleep(0.15)
        raise RuntimeError(f"engine did not answer within {timeout:.0f} s; see {self.log_path}")

    def stop(self):
        p, self.proc = self.proc, None
        if not p or p.poll() is not None:
            return
        if os.name == "nt":  # the whole tree (decimation workers too)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=10)
        # wait until the port is free again (a restart reuses it)
        for _ in range(100):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", self.port)) != 0:
                    return
            time.sleep(0.05)

    def restart(self):
        self.stop()
        return self.start()


# ----------------------------------------------------------------------------- HTTP helpers


class HttpResult:
    def __init__(self, status, body, headers):
        self.status, self.body, self.headers = status, body, headers

    def json(self):
        return json.loads(self.body.decode("utf-8")) if self.body else None


def http(base, path, body=None, method=None, headers=None, raw_body=None, timeout=120.0):
    h = dict(headers or {})
    data = raw_body
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        h.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(base + path, data=data, headers=h,
                                 method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return HttpResult(r.status, r.read(), dict(r.headers))
    except urllib.error.HTTPError as e:
        return HttpResult(e.code, e.read(), dict(e.headers or {}))


def multipart(fields, file_field, file_path):
    bnd = uuid.uuid4().hex
    parts = []
    for k, v in (fields or {}).items():
        parts.append(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    with open(file_path, "rb") as f:
        data = f.read()
    parts.append(f'--{bnd}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{os.path.basename(file_path)}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{bnd}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={bnd}"


# ----------------------------------------------------------------------------- suite context


class Suite:
    """Worker-local state set up by run.py: sandbox, engine, fixtures, browser."""

    engine = None
    sandbox = None
    fixtures = None
    headed = False
    _pw = None
    _browser = None

    @classmethod
    def base(cls):
        return cls.engine.base

    @classmethod
    def path(cls, *parts):
        return os.path.join(cls.sandbox, *parts)

    @classmethod
    def browser(cls):
        if cls._browser is None:
            from playwright.sync_api import sync_playwright

            cls._pw = sync_playwright().start()
            # Installed Microsoft Edge (no browser download). WebGL runs on WARP, Windows' software
            # rasteriser ("Microsoft Basic Render Driver"): CPU only, same pixels on every machine.
            # POLYSPRITE_E2E_GPU_DRAW lets Edge use the GPU instead, for quicker runs while working.
            # (Edge ships no SwiftShader, so --use-angle=swiftshader gives no WebGL at all.)
            # The window's own switches (WebView2's additionalBrowserArgs) too, so the WebRTC block is tested.
            with open(os.path.join(ROOT, "src-tauri", "tauri.conf.json"), encoding="utf-8") as f:
                window_args = json.load(f)["app"]["windows"][0]["additionalBrowserArgs"].split()
            drawing = [] if os.environ.get("POLYSPRITE_E2E_GPU_DRAW") else ["--use-angle=d3d11-warp"]
            cls._browser = cls._pw.chromium.launch(
                channel="msedge", headless=not cls.headed,
                args=[*drawing, "--no-first-run", "--no-default-browser-check", *window_args])
        return cls._browser

    @classmethod
    def close_browser(cls):
        try:
            if cls._browser is not None:
                cls._browser.close()
        except Exception:
            pass
        try:
            if cls._pw is not None:
                cls._pw.stop()
        except Exception:
            pass
        cls._browser = cls._pw = None


def api(path, body=None, method=None, expect=200, **kw):
    """Engine API call, using /api/lite for relative route names."""
    route = path if path.startswith("/api/") else "/api/lite" + path
    r = http(Suite.base(), route, body=body, method=method, **kw)
    if expect is not None and r.status != expect:
        raise AssertionError(f"{method or ('POST' if body is not None else 'GET')} {path} -> HTTP {r.status} "
                             f"(wanted {expect}): {r.body[:500]!r}")
    try:
        return r.json()
    except ValueError:
        return r.body


def upload(path, file_path, fields=None, expect=200):
    data, ctype = multipart(fields, "file", file_path)
    r = http(Suite.base(), "/api/lite" + path, raw_body=data, headers={"Content-Type": ctype}, method="POST",
             timeout=300.0)
    if expect is not None and r.status != expect:
        raise AssertionError(f"upload {path} -> HTTP {r.status}: {r.body[:500]!r}")
    return r.json()


def fixture(name):
    return os.path.join(Suite.fixtures, name)


# workspace presets (server side, before the page opens)


def ws_plugin_action(action, body, *, timeout=300.0):
    """Run a plugin fixture action at the route advertised by the Studio manifest."""
    route = api("/ui/manifest")["actions"][action]
    r = http(Suite.base(), route["path"], body=body, method=route["method"], timeout=timeout)
    assert r.status == 200, (action, r.status, r.body[:500])
    return r.json()


def ws_new(kind="character"):
    """A new, empty project of `kind`, open (the kernel writes it to the projects folder at once)."""
    return api("/projects/create", {"kind": kind})


def open_project_path():
    """The open project's path in the projects folder, or None."""
    project = api("/state").get("project")
    return project["path"] if project else None


def stop_running_jobs(timeout=30.0):
    """A test that ended while a job (an Apply, a generation) still ran must not make the next test on the
    same server wait for it: stop it through the app's own Stop and wait until the studio is idle."""
    jobs = api("/jobs?status=active")["jobs"]
    if not jobs:
        return
    api("/jobs/stop", {})
    t0 = time.time()
    while jobs:
        if time.time() - t0 > timeout:
            names = ", ".join(f"{j['action']} ({j['id']})" for j in jobs)
            raise AssertionError(f"still running {timeout:.0f} s after Stop: {names}")
        time.sleep(0.1)
        jobs = api("/jobs?status=active")["jobs"]


def reset_plugins():
    """Put the plugins back as this worker's server first had them."""
    states = {p["name"]: p.get("state") for p in api("/plugins").get("plugins", [])}
    first = getattr(Suite, "plugin_states", None)
    if first is None:
        Suite.plugin_states = states
        return
    for name, state in first.items():
        if state in ("on", "off") and states.get(name) in ("on", "off") and states[name] != state:
            api("/plugins/enable" if state == "on" else "/plugins/disable", {"name": name})


def clear_saved():
    """Delete every saved project but the open one, and every export zip, in the sandbox: each test starts
    with only the project ws_new made, also on --repeat."""
    keep = open_project_path()
    for sub in ("projects", "exports"):
        d = Suite.path(sub)
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if sub == "projects" and keep and name == keep.split("/")[0]:
                continue
            p = os.path.join(d, name)
            for _ in range(5):
                try:
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
                    break
                except FileNotFoundError:
                    break
                except OSError:  # a file still held open for a moment on Windows
                    time.sleep(0.2)


def _b64_file(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def stand_in_engine(test, *models):
    """Give `test` a server of its own whose GPU worker is the stand-in, which it returns, with these models staged."""
    sys.path.insert(0, os.path.join(ROOT, "tests", "parity"))
    import stand_in_worker
    from rig_stand_in import stage_character_models

    sandbox = tempfile.mkdtemp(prefix="e2e_worker_", dir=Suite.sandbox)
    test.addCleanup(shutil.rmtree, sandbox, ignore_errors=True)
    worker = stand_in_worker.StandInWorker()
    test.addCleanup(worker.close)
    stage_character_models(Path(sandbox) / "models", *models)
    engine = Engine(os.path.join(sandbox, "engine"), free_port(), os.path.join(sandbox, "models"), rust_exe=Suite.engine.rust_exe,
                    extra_env={"POLYSPRITE_INFER_URL": worker.url})
    test.addCleanup(engine.stop)
    test.addCleanup(setattr, Suite, "engine", Suite.engine)
    engine.start()
    Suite.engine = engine
    return worker


def ws_concept():
    data, content_type = multipart({}, "file", fixture("concept.png"))
    return api("/api/plugins/concept/concept/upload", method="POST", raw_body=data,
               headers={"Content-Type": content_type})


def ws_import(name="humanoid.glb", decimate=False):
    return api("/api/plugins/lowpoly/mesh/import",
               {"data": _b64_file(fixture(name)), "filename": name, "decimate": decimate}, timeout=300.0)


def ws_rig():
    preview = api("/api/plugins/lowpoly/mesh/rig", {}, timeout=300.0)
    return api("/api/plugins/lowpoly/mesh/rig/accept", {"candidate_id": preview["candidate_id"]})


def ws_save(name, overwrite=True):
    """Name the open project `name` (its folder is renamed; projects save as they change). With overwrite,
    another project already called that is deleted first (sandbox only)."""
    current = open_project_path()
    if overwrite and current != name:
        p = os.path.join(Suite.path("projects"), name)
        if os.path.isdir(p):
            shutil.rmtree(p)
    if current == name:
        return api("/state")["project"]
    return api("/projects/rename", {"path": current, "name": name})


def ws_open(name):
    return api("/projects/open", {"path": name})


# ----------------------------------------------------------------------------- tests


def known_bug(reason):
    """Mark a test that exposes a real app bug (not fixed here): an expected failure with a reason."""

    def deco(fn):
        fn.__known_bug__ = reason
        return unittest.expectedFailure(fn)

    return deco


def _slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:120]


ENGINE_ERROR_TAGS = ("[HTTP]", "[JOB]", "[PANIC]", "[WORKER]")


class EngineLogWatch:
    """The `err` lines (failed requests, failed jobs, panics, worker crashes) an engine logged
    since `mark()`. Lets a suite fail the test whose requests made the engine fail, even when the
    test itself only looked at the UI."""

    def __init__(self, path):
        self.path, self.offset = path, 0

    def mark(self):
        try:
            self.offset = os.path.getsize(self.path)
        except OSError:
            self.offset = 0

    def new_errors(self, allowed=()):
        try:
            if os.path.getsize(self.path) < self.offset:  # rotated
                self.offset = 0
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return []
        return [ln.split(" err ", 1)[1] for ln in text.splitlines()
                if " err " in ln and any(t in ln for t in ENGINE_ERROR_TAGS)
                and not any(a.search(ln) for a in allowed)]


def console_text(message):
    """A console line with where it came from: "Failed to load resource" alone doesn't say which URL failed."""
    url = (message.location or {}).get("url", "") if message.type == "error" else ""
    return f"{message.text} ({url})" if url else message.text


class E2ETest(unittest.TestCase):
    """One fresh browser context per test on a reset workspace.

    Override `prepare()` to build server-side state (concept, mesh, rig, saved projects) before the
    page opens. `first_run = True` opens the page like a first start (no Guide-seen flag)."""

    kind = "character"
    first_run = False
    # False: the test opens the app itself (open_app/reload_app). A page left open while a test rebuilds its
    # project through the API loads files the next call replaces, and the 404 fails tearDown.
    open_page = True
    keep_startup_note = False  # True: leave the start-up toasts (restore note) on screen
    dev = False  # True: the studio runs in developer mode (fixture plugins in data/plugins-dev)
    viewport = {"width": 1600, "height": 1000}

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        for name, fn in list(vars(cls).items()):
            if name.startswith("test") and callable(fn) and not getattr(fn, "__e2e_wrapped__", False):
                setattr(cls, name, cls._wrap(fn))

    @staticmethod
    def _wrap(fn):
        @functools.wraps(fn)
        def run(self, *a, **kw):
            try:
                return fn(self, *a, **kw)
            except BaseException:
                self._save_failure_artifacts(traceback.format_exc())
                raise

        run.__e2e_wrapped__ = True
        return run

    # ---- lifecycle

    def prepare(self):
        """Server-side state for this test (runs after the workspace reset, before the page opens)."""

    def setUp(self):
        # `cpu_rig` and `dev` tests stay in their engine mode across consecutive tests on the
        # same worker instead of restarting the server around every test class.
        from rig_stand_in import stage_models

        engine = Suite.engine
        rig_env = getattr(Suite, "rig_worker_env", None)
        want_rig = rig_env is not None and getattr(self, "cpu_rig", False)
        if want_rig and not getattr(engine, "rig_active", False):
            sandbox = Path(engine.sandbox)
            stage_models(sandbox / "models", sandbox / "data")
            engine._non_rig_env = dict(engine.extra_env)
            engine.extra_env = {**engine._non_rig_env, **rig_env, "POLYSPRITE_MODELS_ROOT": str(sandbox)}
            engine.rig_active = True
            engine.dev_added = False
            engine.restart()
        elif not want_rig and getattr(engine, "rig_active", False):
            engine.extra_env = dict(getattr(engine, "_non_rig_env", {}))
            engine.rig_active = False
            if self.dev and "POLYSPRITE_DEV" not in engine.extra_env:
                engine.extra_env["POLYSPRITE_DEV"] = "1"
                engine.dev_added = True
            else:
                engine.dev_added = False
            engine.stop()
            # The stand-in's developer copy has its own model sizes: the next tests get the real plugin.
            shutil.rmtree(Path(engine.sandbox) / "data" / "plugins-dev" / "skintokens")
            engine.start()
        else:
            added = getattr(engine, "dev_added", False)
            if self.dev and "POLYSPRITE_DEV" not in engine.extra_env:
                engine.stop()
                engine.extra_env["POLYSPRITE_DEV"] = "1"
                engine.dev_added = True
                engine.start()
            elif added and not self.dev and not want_rig:
                engine.stop()
                engine.extra_env.pop("POLYSPRITE_DEV", None)
                engine.dev_added = False
                engine.start()
        self._engine_log = EngineLogWatch(os.path.join(Suite.engine.sandbox, "logs", "engine.log"))
        self._engine_log.mark()
        self._allowed_engine = []
        self.console = []          # (type, text)
        self._allowed = [re.compile(r"Download the React DevTools")]
        self.requests = []         # (method, url) of /api requests
        self.page = None
        self.context = None
        stop_running_jobs()
        ws_new(self.kind)
        clear_saved()
        reset_plugins()
        self.prepare()
        if self.open_page:
            try:
                self.open_app()
            except BaseException:
                self._save_failure_artifacts(traceback.format_exc())
                raise

    def tearDown(self):
        bad = []
        if self.page is not None:
            bad = [t for (k, t) in self.console if k in ("error", "pageerror") and not any(a.search(t) for a in self._allowed)]
        if self.context is not None:
            try:
                self.context.close()
            except Exception:
                pass
        self.page = self.context = None
        self.after_page()
        if bad:
            self._save_failure_artifacts("console errors:\n" + "\n".join(bad), shot=False)
            self.fail("console errors / page errors:\n  " + "\n  ".join(t[:400] for t in bad))
        engine_bad = self._engine_log.new_errors(self._allowed_engine)
        if engine_bad:
            self._save_failure_artifacts("engine errors:\n" + "\n".join(engine_bad), shot=False)
            self.fail("the engine logged errors during this test:\n  " + "\n  ".join(t[:400] for t in engine_bad))

    def after_page(self):
        """Undo what prepare() turned on (a plugin, a setting). Runs once the page is closed, so no frame
        still asks a plugin that is going away, and before the engine log is read."""

    def allow_engine_error(self, pattern):
        """Let engine `err` lines matching `pattern` pass (a failure the test causes on purpose)."""
        self._allowed_engine.append(re.compile(pattern))

    def _save_failure_artifacts(self, text, shot=True):
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        base = os.path.join(ARTIFACTS_DIR, _slug(self.id()))
        if shot and self.page is not None:
            try:
                self.page.screenshot(path=base + ".png")
            except Exception:
                pass
        try:
            with open(base + ".txt", "w", encoding="utf-8") as f:
                f.write(text + "\n\n--- console ---\n")
                f.write("\n".join(f"[{k}] {t}" for k, t in self.console))
                f.write("\n\n--- api requests ---\n" + "\n".join(f"{m} {u}" for m, u in self.requests))
        except Exception:
            pass

    def allow_console(self, pattern):
        """Let console errors matching `pattern` pass (e.g. a request the test makes fail on purpose)."""
        self._allowed.append(re.compile(pattern))

    # ---- page

    def new_context(self, first_run=None):
        first_run = self.first_run if first_run is None else first_run
        ctx = Suite.browser().new_context(viewport=self.viewport)
        if not first_run:
            ctx.add_init_script("try { localStorage.setItem('polysprite.guideSeen', '1'); } catch (e) {}")
        return ctx

    def open_app(self, first_run=None, before_goto=None, wait=True, path="/"):
        if self.context is not None:
            self.context.close()
        self.context = self.new_context(first_run)
        self.context.set_default_timeout(20000)
        page = self.context.new_page()
        page.on("console", lambda m: self.console.append((m.type, console_text(m))))
        page.on("pageerror", lambda e: self.console.append(("pageerror", str(e))))
        page.on("dialog", lambda d: (self.console.append(("dialog", d.message)), d.dismiss()))
        page.on("request", lambda r: self.requests.append((r.method, r.url)) if "/api/" in r.url else None)
        self.page = page
        if before_goto:
            before_goto(page)
        page.goto(Suite.base() + path, wait_until="domcontentloaded")
        if wait:
            self.wait_ready(close_models=not first_run)
        return page

    def reload_app(self):
        """Reopen the app in a fresh context (server state kept)."""
        return self.open_app()

    def wait_ready(self, timeout=60.0, close_models=True):
        self.wait_js("typeof uiState === 'object' && !!document.getElementById('btn-open-projects')", timeout)
        # the body is marked loading until the open project is shown
        try:
            self.wait_js("!document.body.classList.contains('session-loading') && "
                         "!uiState.busy && uiState.setupStatus !== null && "
                         "document.getElementById('startup-restore').hidden",
                         timeout, "app start-up")
        except AssertionError as e:
            try:  # name what is still unmet, so a hung start-up says where
                state = self.page.evaluate("""() => ({
                    'session-loading': document.body.classList.contains('session-loading'),
                    busy: uiState.busy, 'setupStatus unset': uiState.setupStatus === null,
                    'startup-restore shown': !document.getElementById('startup-restore').hidden,
                    'launch screen': document.getElementById('startup-restore').innerText })""")
            except Exception as err:
                state = f"unreadable: {err}"
            raise AssertionError(f"{e}; state: {state}") from None
        if not self.keep_startup_note:  # start-up toasts cover the outfit deck
            self.js("() => { document.querySelectorAll('#toast-stack .toast').forEach(t => t.remove()); return 0; }")
        if close_models and self.overlay_open("#models-modal-overlay"):
            # first start without models (no dev models root): its own close button
            self.page.click("#btn-close-models")
            self.wait_js("document.getElementById('models-modal-overlay').hidden", 10)

    # ---- js helpers

    def js(self, expr, arg=None):
        return self.page.evaluate(expr, arg) if arg is not None else self.page.evaluate(expr)

    def screen_frame(self, screen):
        iframe = self.page.locator(f"#panel-{screen} iframe").element_handle()
        return iframe.content_frame()

    def gallery_frame(self, screen=None):
        screen = screen or self.js("uiState.activeMode")
        frame = self.screen_frame(screen)
        frame.locator(f"#{screen}-grid").wait_for(state="attached")
        self.wait_until(lambda: frame.evaluate("Boolean(uiState.lastSnapshot)"), 20, f"{screen} state loaded")
        return frame

    def wait_gallery(self, expr, timeout=20.0, what=None):
        frame = self.gallery_frame()
        return self.wait_until(lambda: frame.evaluate(expr), timeout, what or expr)

    def wait_js(self, expr, timeout=20.0, what=None, interval=0.05):
        """Poll a JS expression (string or function source) until it is truthy; returns its value."""
        t0 = time.time()
        last_err = None
        while True:
            try:
                v = self.page.evaluate(expr)
                if v:
                    return v
            except Exception as e:  # page navigating, or the expression throwing
                last_err = e
            if time.time() - t0 > timeout:
                raise AssertionError(f"timed out after {timeout:.0f} s waiting for {what or expr}"
                                     + (f" (last error: {last_err})" if last_err else ""))
            time.sleep(interval)

    def wait_until(self, fn, timeout=20.0, what="condition", interval=0.05):
        t0 = time.time()
        while True:
            v = fn()
            if v:
                return v
            if time.time() - t0 > timeout:
                raise AssertionError(f"timed out after {timeout:.0f} s waiting for {what}")
            self.page.wait_for_timeout(interval * 1000) if self.page else time.sleep(interval)

    def wait_idle(self, timeout=60.0):
        self.wait_js("!uiState.busy", timeout, "the UI to leave busy")

    def overlay_open(self, sel):
        return self.js("(s) => { const e = document.querySelector(s); return !!e && !e.hidden && getComputedStyle(e).display !== 'none'; }", sel)

    def wait_overlay(self, sel, open_=True, timeout=10.0):
        self.wait_until(lambda: self.overlay_open(sel) == open_, timeout, f"{sel} {'open' if open_ else 'closed'}")

    # choice dialog (askChoice)
    def choice_open(self):
        return self.overlay_open("#choice-modal-overlay")

    def wait_choice(self, title=None, timeout=10.0):
        self.wait_overlay("#choice-modal-overlay", True, timeout)
        t = self.page.locator("#choice-modal-title").text_content()
        if title is not None:
            self.assertRegex(t, title)
        return t

    def choose(self, label):
        """Click a choice button; returns once that dialog is gone (closed, or replaced by the next one)."""
        btn = self.page.locator("#choice-modal-actions button", has_text=label).first.element_handle()
        btn.click()
        self.wait_until(lambda: self.page.evaluate(
            "(b) => !b.isConnected || document.getElementById('choice-modal-overlay').hidden", btn), 10,
            f"the '{label}' dialog to close")

    # toasts
    def toasts(self):
        return self.js("Array.from(document.querySelectorAll('#toast-stack .toast .toast-msg')).map(e => e.textContent)")

    def error_toasts(self):
        return self.js("Array.from(document.querySelectorAll('#toast-stack .toast.error .toast-msg')).map(e => e.textContent)")

    def wait_toast(self, pattern, timeout=20.0, error=None):
        rx = re.compile(pattern)
        get = self.error_toasts if error else self.toasts
        return self.wait_until(lambda: next((t for t in get() if rx.search(t)), None), timeout, f"toast /{pattern}/")

    def status_text(self):
        """The header's project status in words: '<project> · saved' once the project is on disk (it saves
        itself from its first change), '<project> · new' before that. Read from what the header shows: the
        name chip and the ✓ Saved mark."""
        st = self.js("""() => {
            const chip = document.getElementById('project-chip'), saved = document.getElementById('project-saved');
            return { name: chip.hidden ? '' : document.getElementById('project-chip-name').textContent.trim(), saved: !saved.hidden,
                     text: saved.textContent.trim() };
        }""")
        if st["saved"]:
            self.assertEqual(st["text"], "✓ Saved")
        return f"{st['name']} · {'saved' if st['saved'] else 'new'}"

    def pick_project(self, name, wait=True):
        """Open the project called `name` from the Projects dialog (double-click its tile); with wait, until
        it's open and the window idle."""
        if self.js("() => document.getElementById('projects-modal-overlay').hidden"):
            self.page.click("#btn-open-projects")
        tile = self.page.locator("#projects-grid .project-tile[data-name=%s]" % json.dumps(name))
        tile.wait_for(timeout=10000)
        tile.dblclick()
        if wait:
            self.wait_until(lambda: self.js("() => document.getElementById('projects-modal-overlay').hidden && !uiState.busy")
                            and self.js("() => document.getElementById('project-chip-name').textContent.trim()") == name,
                            20, f"project {name} open")

    def edit_pending_text(self):
        """The 3D edit bar's pending marker: 'No changes', '3 changes', … (touch-ups not applied yet)."""
        return self.editor.locator("#edit-pending").text_content().strip()

    def project_requests(self, fragment, method=None):
        return [u for (m, u) in self.requests if fragment in u and (method is None or m == method)]

    def click_mode(self, mode):
        """Select an open tab, or open an extra screen from More."""
        tab = self.page.locator(f"#mode-tab-{mode}")
        if tab.count():
            tab.click()
        else:
            self.page.click("#mode-tab-more")
            self.page.click(f'#xs-more-pop button[data-mode="{mode}"]')

    # 3D view
    @property
    def editor(self):
        return self.page.locator("#panel-3d iframe[data-page='editor3d']").element_handle().content_frame()

    def editor_js(self, expr, arg=None):
        return self.editor.evaluate(expr, arg)

    def focus_editor(self):
        self.editor_js("""() => {
            document.activeElement?.blur();
            document.body.tabIndex = -1;
            document.body.focus();
        }""")

    def wait_editor(self, expr, timeout=20.0, what=None):
        return self.wait_until(lambda: self.editor_js(expr), timeout, what or expr)

    def editor_point(self, x, y):
        box = self.page.locator("#panel-3d iframe[data-page='editor3d']").bounding_box()
        return {"x": x - box["x"], "y": y - box["y"]}

    def editor_stroke(self, x0, y0, x1, y1):
        box = self.page.locator("#panel-3d iframe[data-page='editor3d']").bounding_box()
        self.stroke(x0 + box["x"], y0 + box["y"], x1 + box["x"], y1 + box["y"])

    def goto_3d(self, wait_mesh=True):
        self.page.click("#mode-tab-3d")
        self.editor.locator("#panel-3d").wait_for(state="visible")
        self.wait_editor("typeof uiState !== 'undefined' && Boolean(uiState.autoFoldKey)", 30, "the 3D workspace")
        if wait_mesh:
            self.wait_mesh_loaded()

    def open_stage_card(self, card_id):
        """Open a 3D step card by its header: only a card the user toggled stays open when plugins' cards join the list."""
        self.wait_editor(f"!!document.getElementById('{card_id}')", 10, card_id)
        self.editor_js("""(id) => {
            const card = document.getElementById(id), head = card.querySelector('.stage-head');
            head.click();
            if (card.classList.contains('is-collapsed')) head.click();
            card.scrollIntoView({ block: 'nearest' });
        }""", card_id)

    def wait_mesh_loaded(self, timeout=30.0):
        self.wait_editor("!!editModel && !!uiState.loadedMeshUrl && "
                     "!document.getElementById('touchup-bar').hidden && !uiState.busy", timeout, "mesh in the viewer")

    def set_slider(self, sel, value):
        """Set a range input like a user drag would (value + input / change events)."""
        self.page.eval_on_selector(sel, """(el, v) => { el.value = String(v);
            el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); }""", value)

    def set_editor_slider(self, selector, value):
        self.editor.eval_on_selector(selector, """(el, v) => {
            el.value = String(v);
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""", value)

    def no_decimate(self):
        """Untick Import's "decimate" (in a closed panel): keeps the fixture's triangles, fast."""
        self.js("() => { document.getElementById('import-decimate').checked = false; return 0; }")

    def canvas_box(self):
        return self.editor.locator("#viewport canvas").first.bounding_box()

    def stroke(self, x0, y0, x1, y1, steps=12):
        """A brush drag in client px (pointer events through the real canvas)."""
        m = self.page.mouse
        m.move(x0, y0)
        m.down()
        for i in range(1, steps + 1):
            m.move(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps)
        m.up()

    def center_stroke(self, dx=40, dy=0, oy=0):
        b = self.canvas_box()
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2 + oy
        self.stroke(cx - dx, cy - dy, cx + dx, cy + dy)

    def tile_menu(self, screen, label):
        """The picked result's ··· menu on a results screen: choose `label`."""
        frame = self.gallery_frame(screen) if screen in ("concept",) else self.page
        frame.click(f"#{screen}-grid .xs-tile.sel .xs-tb-menu")
        frame.click(f".xs-tmenu .xs-tmenu-item:has-text('{label}')")

    def tool(self, screen, tool_id):
        """Turn a results screen's tool (pixel, cut) on or off from the rail."""
        self.gallery_frame(screen).click(f"#panel-{screen} .xs-rail [data-tool='{tool_id}']")

    def blur(self):
        self.js("document.activeElement && document.activeElement.blur && document.activeElement.blur()")
