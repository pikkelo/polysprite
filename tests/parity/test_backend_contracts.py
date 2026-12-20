"""CPU-only HTTP backend contract & safety regression suite for the native Rust studio server.

Covers:
  - security (LocalOriginGuard, CSP, path traversal, crafted meta.json)
  - safe operations (atomic save + .bak, overwrite 409, listing hygiene, agent guards, dropped meshes)
  - data safety (sculpt layer persistence across save/load)
  - backend input handling (malformed inputs, outfit ID caps & delete guards, export_save non-overwrite)
  - agent jobs (/api/lite/tools, /api/lite/jobs submit/poll/cancel, internal header isolation)
  - props and parts (props align/parts detect/merge/bake/txt, knife state, removed_b64 triangle drop)
  - weight painting (CPU auto-rig, /mesh/weights read/edit/reapply/clear)
  - engine log (/api/settings/engine-log toggle & log redaction)

Run (100% CPU-only), from the repo root:
    cargo xtask test    (Rust unit tests first)
    .work\\venv\\tests\\Scripts\\python.exe -u tests/parity/test_backend_contracts.py
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "e2e"))


import checkout_env  # noqa: E402
import make_fixtures  # noqa: E402
from rig_stand_in import stage_models  # noqa: E402
from sandbox_ports import free_port, make_sandbox  # noqa: E402


def resolve_rust_exe() -> Path:
    """The verified host, after setting up this checkout's root and runtimes as the gate does
    (a direct run needs no POLYSPRITE_* variables)."""
    checkout_env.prepare_environment()
    return checkout_env.find_host()


def make_tuner_glb(path: Path) -> None:
    """Create a simple textured box GLB with 3 distinct color-gradient bands for palette tuner tests."""
    size = 96
    band = size // 4
    img = np.zeros((size, size, 3), dtype=np.float64)
    bands = [
        ((92, 50, 34), (236, 186, 150)),
        ((14, 20, 62), (120, 160, 230)),
        ((30, 30, 32), (225, 225, 228)),
    ]
    t = np.linspace(0.0, 1.0, size)[None, :, None]
    for idx, (lo, hi) in enumerate(bands):
        img[idx * band : (idx + 1) * band] = np.asarray(lo) + (np.asarray(hi) - np.asarray(lo)) * t
    img[3 * band :] = np.asarray((128, 128, 130))
    tex = Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8), "RGB")

    box = trimesh.creation.box(extents=[0.8, 1.6, 0.4]).subdivide()
    v = box.vertices
    lo, hi = v.min(0), v.max(0)
    span = np.maximum(hi - lo, 1e-6)
    uv = np.stack([(v[:, 0] - lo[0]) / span[0], (v[:, 1] - lo[1]) / span[1]], 1)
    mat = trimesh.visual.material.SimpleMaterial(image=tex)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex, material=mat)
    path.write_bytes(box.export(file_type="glb"))


def make_png_bytes(size=(16, 16), color=(200, 50, 50, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def glb_mesh_stats(glb_bytes: bytes) -> tuple[np.ndarray, int]:
    """Return (concatenated vertex positions Nx3 float64, total face count) from a GLB."""
    scene = trimesh.load(io.BytesIO(glb_bytes), file_type="glb", force="scene", process=False)
    verts = []
    faces = 0
    for g in scene.geometry.values():
        verts.append(np.asarray(g.vertices, dtype=np.float64))
        faces += len(g.faces)
    if not verts:
        return np.zeros((0, 3), dtype=np.float64), 0
    return np.vstack(verts), faces


class PortTaken(RuntimeError):
    """Another process bound the server's port between choosing it and starting the server."""


class StudioServer:
    """Isolated CPU-only Rust studio server for contract testing."""

    def __init__(
        self,
        *,
        sandbox: Path | None = None,
        skip_ws_prune: bool = True,
        build_fixtures: bool = True,
        extra_env: dict[str, str] | None = None,
        prepare=None,
        rigging=False,
    ) -> None:
        """`extra_env` is added to the server's environment; `prepare(server)` runs once the sandbox
        folders exist, before the server starts (e.g. to place stand-in model files)."""
        self.exe = resolve_rust_exe()
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self._owns_sandbox = sandbox is None
        self.sandbox = sandbox if sandbox is not None else make_sandbox("ps_contracts_")
        self.data_dir = self.sandbox / "data"
        self.projects_dir = self.sandbox / "projects"
        self.logs_dir = self.sandbox / "logs"
        self.exports_dir = self.sandbox / "exports"
        self.models_dir = self.sandbox / "models"
        self.fixtures_dir = self.sandbox / "fixtures"
        self.settings_path = self.sandbox / "settings.json"
        for d in (
            self.data_dir,
            self.projects_dir,
            self.logs_dir,
            self.exports_dir,
            self.models_dir,
            self.fixtures_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        if not self.settings_path.is_file():
            self.settings_path.write_text(
                json.dumps({"models_root": str(self.sandbox), "engine_log": True}),
                encoding="utf-8",
            )

        # Generate synthetic CPU-only fixtures
        if build_fixtures:
            make_fixtures.main(str(self.fixtures_dir))
            make_tuner_glb(self.fixtures_dir / "tuner_baked.glb")

        env = os.environ.copy()
        env["POLYSPRITE_PORT"] = str(self.port)
        env["POLYSPRITE_DATA_DIR"] = str(self.data_dir)
        env["POLYSPRITE_PROJECTS_DIR"] = str(self.projects_dir)
        env["POLYSPRITE_LOGS_DIR"] = str(self.logs_dir)
        env["POLYSPRITE_EXPORTS_DIR"] = str(self.exports_dir)
        env["POLYSPRITE_SETTINGS_PATH"] = str(self.settings_path)
        env["POLYSPRITE_MODELS_ROOT"] = str(self.sandbox)
        env["POLYSPRITE_NO_OPEN"] = "1"
        env["POLYSPRITE_DEV"] = "0"
        if skip_ws_prune:
            env["POLYSPRITE_SKIP_WS_PRUNE"] = "1"
        else:
            env.pop("POLYSPRITE_SKIP_WS_PRUNE", None)
            env.pop("CHARGEN_SKIP_WS_PRUNE", None)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        for key, value in checkout_env.NO_GPU_MACHINE.items():
            env.setdefault(key, value)  # a test that sets one keeps it
        env["HF_HUB_OFFLINE"] = "1"
        self.rig_stand_in = None
        if rigging:
            from rig_stand_in import RigStandIn
            self.rig_stand_in = RigStandIn(extra_env)
            extra_env = self.rig_stand_in.env
        env.update(extra_env or {})
        env["POLYSPRITE_PORT"] = str(self.port)
        if prepare is not None:
            prepare(self)

        self.stdout_path = self.sandbox / "server_stdout.log"
        self._stdout_f = open(self.stdout_path, "w", encoding="utf-8", errors="replace")
        # Other test runs take ports from the same range, so a free port can be gone by the time the
        # server binds it.
        for attempt in range(3):
            self._stdout_f.seek(0)
            self._stdout_f.truncate()
            self.proc = subprocess.Popen(
                [str(self.exe), "--studio-server", "--port", str(self.port)],
                cwd=str(ROOT),
                env=env,
                stdout=self._stdout_f,
                stderr=subprocess.STDOUT,
            )
            try:
                self._wait_ready(timeout=25.0)
                return
            except PortTaken:
                if attempt == 2:
                    self.close()
                    raise
                self.port = free_port()
                self.base = f"http://127.0.0.1:{self.port}"
                env["POLYSPRITE_PORT"] = str(self.port)

    def _lost_port(self) -> bool:
        """Whether the server exited because its port was taken."""
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return False
        self._stdout_f.flush()
        return "Failed to bind" in self.stdout_path.read_text(encoding="utf-8", errors="replace")

    def _wait_ready(self, timeout: float = 25.0) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                self._stdout_f.flush()
                log = self.stdout_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                if "Failed to bind" in log:
                    raise PortTaken(f"Port {self.port} was taken before the server bound it.")
                raise RuntimeError(f"Server exited early ({self.proc.returncode}):\n{log}")
            try:
                status, _, _ = self.raw("GET", "/api/health", timeout=2.0)
            except Exception:
                status = None
            if status == 200:
                try:
                    checkout_env.check_root(self.base)  # never test another checkout's ui/ and app/
                except RuntimeError:
                    if self._lost_port():
                        raise PortTaken(f"Port {self.port} answers for another test run.") from None
                    self.close()
                    raise
                return
            time.sleep(0.15)
        raise RuntimeError(f"Server not ready on port {self.port} after {timeout}s")

    def close(self) -> None:
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            try:
                self._stdout_f.close()
            except Exception:
                pass
            if self.rig_stand_in is not None:
                self.rig_stand_in.close()
            artifacts = os.environ.get("POLYSPRITE_HTTP_ARTIFACTS_DIR")
            if artifacts:
                folder = Path(artifacts) / "servers" / f"{self.sandbox.name}-{self.port}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "server.json").write_text(json.dumps({"port": self.port,
                    "pid": self.proc.pid, "sandbox": str(self.sandbox)}), encoding="utf-8")
                for source in (self.stdout_path, self.logs_dir / "engine.log", self.logs_dir / "crash.log"):
                    if source.is_file():
                        shutil.copyfile(source, folder / source.name)
            if self._owns_sandbox:
                shutil.rmtree(self.sandbox, ignore_errors=True)

    def raw(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> tuple[int, dict[str, str], bytes]:
        """Low-level HTTP request preserving exact Host / Origin / Sec-Fetch headers and raw paths."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        hdrs = dict(headers or {})
        has_host = any(k.lower() == "host" for k in hdrs)
        try:
            conn.putrequest(method, path, skip_host=has_host, skip_accept_encoding=True)
            if body is not None and not any(k.lower() == "content-length" for k in hdrs):
                hdrs["Content-Length"] = str(len(body))
            for k, v in hdrs.items():
                conn.putheader(k, v)
            conn.endheaders(body)
            resp = conn.getresponse()
            data = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, data
        finally:
            conn.close()

    def json(
        self,
        method: str,
        path: str,
        body=None,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> tuple[int, dict[str, str], object]:
        hdrs = dict(headers or {})
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        status, resp_hdrs, data = self.raw(method, path, raw_body, hdrs, timeout=timeout)
        text = data.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text) if text else {}
        except Exception:
            parsed = {"_raw": text}
        return status, resp_hdrs, parsed

    def multipart(
        self,
        path: str,
        field_name: str,
        filename: str,
        content: bytes,
        extra_fields: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> tuple[int, dict[str, str], object]:
        boundary = "----PolyspriteContractBoundary7721"
        parts: list[bytes] = []
        for k, v in (extra_fields or {}).items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8")
            + content
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        hdrs = dict(headers or {})
        hdrs["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        status, resp_hdrs, data = self.raw("POST", path, b"".join(parts), hdrs, timeout=timeout)
        text = data.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text) if text else {}
        except Exception:
            parsed = {"_raw": text}
        return status, resp_hdrs, parsed

    def reset_workspace(self, kind: str = "character") -> dict:
        """A new, empty project of `kind`, open (written to the projects folder at once)."""
        code, _, data = self.json("POST", "/api/lite/projects/create", {"kind": kind})
        assert code == 200, f"projects/create failed: {code} {data}"
        return data

    def open_project(self, name: str) -> dict:
        code, _, data = self.json("POST", "/api/lite/projects/open", {"path": name})
        assert code == 200, f"projects/open {name!r} failed: {code} {data}"
        return data

    def project(self) -> dict:
        """The open project as /state gives it ({path, kind, title, ...}), plus `name`: its folder's name."""
        code, _, st = self.json("GET", "/api/lite/state")
        assert code == 200, st
        p = st["project"]
        if p:
            p["name"] = p["path"].rsplit("/", 1)[-1]
        return p

    def reopen(self) -> dict:
        """Open another (new) project, then the open one again from disk (projects save as they change)."""
        p = self.project()
        assert p, "no project is open"
        self.reset_workspace(p["kind"])
        return self.open_project(p["path"])

    def clean_projects(self) -> None:
        """Delete every project folder but the open one."""
        code, _, st = self.json("GET", "/api/lite/state")
        keep = (st.get("project") or {}).get("path", "").split("/")[0] if code == 200 else ""
        for child in list(self.projects_dir.iterdir()):
            if keep and child.name == keep:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)


_SERVER: StudioServer | None = None


def setUpModule() -> None:
    global _SERVER
    _SERVER = StudioServer(
        rigging=True,
        prepare=lambda srv: stage_models(srv.models_dir, srv.data_dir),
    )


def tearDownModule() -> None:
    global _SERVER
    if _SERVER is not None:
        _SERVER.close()
        _SERVER = None


ENGINE_ERROR_TAGS = ("[HTTP]", "[JOB]", "[PANIC]", "[WORKER]")


class ContractTestBase(unittest.TestCase):
    """Each test also fails when the engine logged an `err` line (a failed request, a failed job, a
    panic, a worker crash) while it ran. A test that makes the engine fail on purpose says so with
    `allow_engine_error(pattern)`."""

    srv: StudioServer

    def server(self) -> StudioServer:
        """The studio server this test drives; a suite with its own server overrides this."""
        assert _SERVER is not None
        return _SERVER

    def setUp(self) -> None:
        self.srv = self.server()
        self._allowed_engine: list = []
        log = self.srv.logs_dir / "engine.log"
        self._log_offset = log.stat().st_size if log.exists() else 0
        self.addCleanup(self._check_engine_log)
        self.srv.reset_workspace("character")
        self.srv.clean_projects()

    def allow_engine_error(self, pattern: str) -> None:
        self._allowed_engine.append(re.compile(pattern))

    def _check_engine_log(self) -> None:
        log = self.srv.logs_dir / "engine.log"
        try:
            size = log.stat().st_size
            with open(log, "rb") as f:
                f.seek(self._log_offset if size >= self._log_offset else 0)
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return
        bad = [
            ln.split(" err ", 1)[1]
            for ln in text.splitlines()
            if " err " in ln
            and any(t in ln for t in ENGINE_ERROR_TAGS)
            and not any(a.search(ln) for a in self._allowed_engine)
        ]
        if bad:
            self.fail("the engine logged errors during this test:\n  " + "\n  ".join(b[:400] for b in bad))

    def upload_concept(self) -> dict:
        png = (self.srv.fixtures_dir / "concept.png").read_bytes()
        code, _, data = self.srv.multipart("/api/plugins/concept/concept/upload", "file", "concept.png", png)
        self.assertEqual(code, 200, f"concept/upload failed: {code} {data}")
        return data

    def upload_mesh(self, fixture_name: str = "humanoid.glb", decimate: str = "false", align: str = "false") -> dict:
        glb = (self.srv.fixtures_dir / fixture_name).read_bytes()
        code, _, data = self.srv.json("POST", "/api/plugins/lowpoly/mesh/import", {
            "filename": fixture_name, "data": base64.b64encode(glb).decode("ascii"),
            "decimate": decimate == "true", "keep_size": align == "false",
        })
        self.assertEqual(code, 200, f"mesh/upload {fixture_name} failed: {code} {data}")
        return data

    def state(self) -> dict:
        code, _, data = self.srv.json("GET", "/api/plugins/lowpoly/editor/state")
        self.assertEqual(code, 200, data)
        return data

    def editor_state(self) -> dict:
        code, _, data = self.srv.json("GET", "/api/plugins/lowpoly/editor/state")
        self.assertEqual(code, 200, data)
        return data


# ==============================================================================
# 1. Security, LocalOriginGuard, CSP, Path Traversal & Crafted Projects
# ==============================================================================


class SecurityAndOriginGuardTests(ContractTestBase):
    def test_health_and_csp_headers(self):
        code, hdrs, data = self.srv.json("GET", "/api/health")
        self.assertEqual(code, 200)
        self.assertTrue(data.get("ok"))
        self.assertEqual(data.get("app"), "polysprite")
        csp = hdrs.get("content-security-policy", "")
        self.assertIn("script-src 'self'", csp)
        self.assertIn("object-src 'none'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertNotIn("unsafe-eval", csp)
        script_dir = csp.split("script-src", 1)[1].split(";", 1)[0]
        self.assertNotIn("'unsafe-inline'", script_dir)

        code_root, root_hdrs, _ = self.srv.raw("GET", "/")
        self.assertEqual(code_root, 200)
        self.assertIn("script-src 'self'", root_hdrs.get("content-security-policy", ""))

    def test_local_origin_guard_forged_host_and_origin(self):
        port = self.srv.port
        # Valid Host variants and no-Origin (MCP / curl) clients pass
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"LOCALHOST:{port}", f"[::1]:{port}"):
            code, _, _ = self.srv.raw("GET", "/api/health", headers={"Host": host})
            self.assertEqual(code, 200, f"valid Host rejected: {host}")

        # Forged Host headers must be rejected with 403
        for bad_host in (
            "evil.example",
            f"evil.example:{port}",
            f"127.0.0.1.evil.example:{port}",
            "127.0.0.1:7865",
            f"127.0.0.2:{port}",
            f"0.0.0.0:{port}",
        ):
            code, _, body = self.srv.raw("GET", "/api/health", headers={"Host": bad_host})
            self.assertEqual(code, 403, f"forged Host allowed: {bad_host} -> {code}")
            self.assertIn(b"Forbidden", body)

        # Cross-site / forged Origin headers rejected on both GET and POST
        for bad_origin in (
            "http://evil.example",
            f"http://localhost:{port}",
            "null",
            f"https://127.0.0.1:{port}",
            "http://127.0.0.1:7865",
            "http://127.0.0.1",
        ):
            c_get, _, _ = self.srv.raw("GET", "/api/lite/state", headers={"Origin": bad_origin})
            self.assertEqual(c_get, 403, f"GET Origin allowed: {bad_origin}")
            c_post, _, _ = self.srv.raw(
                "POST", "/api/lite/projects/create", headers={"Origin": bad_origin}
            )
            self.assertEqual(c_post, 403, f"POST Origin allowed: {bad_origin}")

        # Own origin allowed
        c_ok, _, _ = self.srv.json(
            "POST",
            "/api/lite/projects/create",
            {"kind": "character"},
            headers={"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(c_ok, 200)

    def test_sec_fetch_site_rules(self):
        # Cross-site no-cors blocked for GET and POST
        c1, _, _ = self.srv.raw(
            "GET", "/api/lite/state", headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"}
        )
        self.assertEqual(c1, 403)
        c2, _, _ = self.srv.json(
            "POST",
            "/api/lite/projects/create",
            {"kind": "character"},
            headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
        )
        self.assertEqual(c2, 403)
        # Cross-site POST navigate blocked, but GET navigate (Tauri boot window) allowed
        c3, _, _ = self.srv.json(
            "POST",
            "/api/lite/projects/create",
            {"kind": "character"},
            headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"},
        )
        self.assertEqual(c3, 403)
        c4, _, _ = self.srv.raw(
            "GET", "/", headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
        )
        self.assertEqual(c4, 200)
        for site in ("cross-site", "same-site"):
            status, _, _ = self.srv.raw("GET", "/api/lite/state", headers={
                "Sec-Fetch-Site": site, "Sec-Fetch-Mode": "navigate",
            })
            self.assertEqual(status, 403)

    def test_static_traversal_and_system_route_guards(self):
        # Static traversal
        for bad_path in ("/static/../../settings.json", "/static/%2e%2e/%2e%2e/settings.json"):
            c, _, _ = self.srv.raw("GET", bad_path)
            self.assertIn(c, (400, 403, 404), f"static traversal not blocked: {bad_path} -> {c}")

        # /api/open-url rejects non-http(s), control chars, whitespace, >500 chars
        for bad_url in (
            "javascript:alert(1)",
            "file:///C:/Windows/win.ini",
            "https://example.com/a b",
            "https://example.com/" + "a" * 500,
            "",
        ):
            c, _, _ = self.srv.json("POST", "/api/open-url", {"url": bad_url})
            self.assertEqual(c, 400, f"bad open-url not rejected: {bad_url!r} -> {c}")
        c_url_ok, _, d_url = self.srv.json("POST", "/api/open-url", {"url": "https://example.com"})
        self.assertEqual(c_url_ok, 200, d_url)
        self.assertTrue(d_url.get("ok"))
        # never through a shell: `&` is part of the link (opened as one argument), `|` isn't a link character
        amp = "https://example.com/search?q=a&b=c&calc"
        c_amp, _, d_amp = self.srv.json("POST", "/api/open-url", {"url": amp})
        self.assertEqual((c_amp, d_amp.get("url")), (200, amp), d_amp)
        for piped in ("https://example.com/?a=1&b=2|calc.exe", "https://example.com/a|b", 'https://example.com/"&calc'):
            c, _, _ = self.srv.json("POST", "/api/open-url", {"url": piped})
            self.assertEqual(c, 400, f"open-url took {piped!r}")

        # /api/open-folder rejects unknown/traversal `which`, allows `logs`
        for bad_which in ("../etc", "system", "projects", ""):
            c, _, _ = self.srv.json("POST", "/api/open-folder", {"which": bad_which})
            self.assertEqual(c, 400, f"bad open-folder which allowed: {bad_which!r} -> {c}")
        c_fld_ok, _, d_fld = self.srv.json("POST", "/api/open-folder", {"which": "logs"})
        self.assertEqual(c_fld_ok, 200, d_fld)
        self.assertTrue(d_fld.get("ok"))

        # /api/setup/models-root rejects empty path
        c_empty, _, _ = self.srv.json("POST", "/api/setup/models-root", {"models_root": "   "})
        self.assertEqual(c_empty, 400)

    def _stage_crafted_project(self) -> tuple[Path, Path]:
        outside = self.srv.sandbox / "outside_sec"
        victim = self.srv.sandbox / "victim_sec"
        outside.mkdir(exist_ok=True)
        victim.mkdir(exist_ok=True)
        secret_png = outside / "secret.png"
        secret_png.write_bytes(make_png_bytes((8, 8), (1, 2, 3, 255)))
        keep_txt = victim / "keep.txt"
        keep_txt.write_text("keep", encoding="utf-8")

        pdir = self.srv.projects_dir / "crafted"
        sdir = pdir / "data" / "sprite"
        (sdir / "items").mkdir(parents=True, exist_ok=True)
        (pdir / "variants" / "default" / "lowpoly").mkdir(parents=True, exist_ok=True)
        (sdir / "items" / "happy.png").write_bytes(make_png_bytes((8, 8), (200, 30, 30, 255)))
        (sdir / "items" / "scene_001.png").write_bytes(make_png_bytes((8, 8), (200, 30, 30, 255)))
        (pdir / "variants" / "default" / "lowpoly" / "tpose.png").write_bytes(make_png_bytes((8, 8), (200, 30, 30, 255)))

        data = {
            "palette": {"source": "legacy"},
            "tex_post_cfg": {"legacy": 1},
            "post_cfg": {"enabled": True, "evil_key": "<script>"},
            "meta": {"prompt": "hero", "palette": {"source": "invalid_source"}},
            "variants": {"default": {"id": "default", "name": "Default Outfit"}},
            "active_variant": "default",
        }
        ext = {
            "sprite": {
                "groups": [
                    {
                        "id": "portraits",
                        "name": "Portraits",
                        "mode": "portraits",
                        "items": [
                            {
                                "id": "happy",
                                "label": "Happy",
                                "expr": "happy",
                                "framing": "bust",
                                "seed": "<img src=x onerror=alert(1)>",
                                "width": "<b>",
                                "height": 8,
                                "evil": "<script>",
                                "path": "items/happy.png",
                                "raw_path": "../../outside_sec/secret.png",
                                "cutout_path": str(secret_png),
                            },
                        ],
                    },
                    {
                        "id": "scenes",
                        "name": "Scenes",
                        "mode": "scenes",
                        "items": [
                            {
                                "id": "scene_001",
                                "label": "T",
                                "width": "<svg onload=alert(1)>",
                                "height": 1e308,
                                "seed": [1],
                                "path": "items/scene_001.png",
                                "raw_path": str(secret_png),
                            },
                        ],
                    },
                    "not-an-object",
                ],
                "next_seq": 2,
            }
        }
        (pdir / "project.json").write_text(
            json.dumps({"schema": 1, "kind": "character", "title": "crafted", "data": data, "ext": ext}),
            encoding="utf-8",
        )
        return outside, keep_txt

    def test_crafted_project_load_blocks_file_traversal_and_unsafe_ids(self):
        """BUGBASH-S2/S7: hostile image paths in a crafted project.json (a `..` path, an absolute path)
        never read a file outside the project: the slot is left empty and the project still opens."""
        outside, keep_txt = self._stage_crafted_project()
        code, _, res = self.srv.json("POST", "/api/lite/projects/open", {"path": "crafted"})
        self.assertEqual(code, 200, f"crafted project load failed: {code} {res}")
        code, _, st = self.srv.json("GET", "/api/plugins/sprite/state")
        self.assertEqual(code, 200, st)

        # Portraits & scenes: outside secret PNG was never copied
        by_mode = {g["mode"]: g for g in st["groups"]}
        self.assertEqual([p["id"] for p in by_mode["portraits"]["items"]], ["happy"])
        self.assertEqual([sc["id"] for sc in by_mode["scenes"]["items"]], ["scene_001"])
        c_img, _, img_bytes = self.srv.raw("GET", "/api/plugins/sprite/item/happy/image")
        self.assertEqual(c_img, 200)
        with Image.open(io.BytesIO(img_bytes)) as im:
            self.assertNotEqual(im.convert("RGB").getpixel((0, 0)), (1, 2, 3), "outside secret leaked!")
        c_raw, _, raw_bytes = self.srv.raw("GET", "/api/plugins/sprite/item/happy/image?raw=true")
        self.assertIn(c_raw, (200, 400, 404))
        self.assertNotEqual(raw_bytes, (outside / "secret.png").read_bytes(), "outside secret leaked via raw!")
        self.assertEqual(sorted(f.name for f in outside.iterdir()), ["secret.png"])
        self.assertTrue(keep_txt.is_file(), "victim folder was modified!")

    def test_crafted_project_with_unsafe_ids_or_bad_fields_fails_to_open(self):
        """BUGBASH-S2/S7: a project.json with bad envelope/schema fields doesn't open (a plain 400),
        and nothing outside the project is written."""
        _, keep_txt = self._stage_crafted_project()
        meta_file = self.srv.projects_dir / "crafted" / "project.json"
        good = json.loads(meta_file.read_text(encoding="utf-8"))
        victim = str(keep_txt.parent)
        for name, top_patch, data_patch in (
            ("title type", {"title": 5}, {}),
            ("schema invalid", {"schema": 99}, {}),
            ("kind empty", {"kind": ""}, {}),
            ("palette source", {}, {"variants": {"default": {"paint_palette": {"source": "lospec"}}}}),
            ("active variant type", {"active_variant": 5}, {}),
        ):
            with self.subTest(name):
                patched = {**good, **top_patch, "data": {**good["data"], **data_patch}}
                meta_file.write_text(json.dumps(patched), encoding="utf-8")
                code, _, res = self.srv.json("POST", "/api/lite/projects/open", {"path": "crafted"})
                self.assertEqual(code, 400, f"{name}: {code} {res}")
                self.assertEqual([f.name for f in keep_txt.parent.iterdir()], ["keep.txt"], "victim folder was modified!")
                self.assertEqual(keep_txt.read_text(encoding="utf-8"), "keep")
        # A path-like active_variant opens cleanly without touching the outside target folder
        patched = {**good, "active_variant": victim}
        meta_file.write_text(json.dumps(patched), encoding="utf-8")
        self.srv.json("POST", "/api/lite/projects/open", {"path": "crafted"})
        self.assertEqual([f.name for f in keep_txt.parent.iterdir()], ["keep.txt"], "victim folder was modified!")
        self.assertEqual(keep_txt.read_text(encoding="utf-8"), "keep")

    def test_crafted_project_load_sanitizes_meta_fields_and_types(self):
        """BUGBASH-S1: hydrateConceptData strips unknown pixel keys & invalid palettes; sprite filters invalid entries."""
        self._stage_crafted_project()
        code, _, res = self.srv.json("POST", "/api/lite/projects/open", {"path": "crafted"})
        self.assertEqual(code, 200, res)
        code, _, cst = self.srv.json("GET", "/api/plugins/concept/state")
        self.assertEqual(code, 200, cst)
        self.assertNotIn("evil_key", cst["post_cfg"])
        self.assertEqual(cst["meta"]["palette"], {"source": "none"})
        code, _, sst = self.srv.json("GET", "/api/plugins/sprite/state")
        self.assertEqual(code, 200, sst)
        self.assertEqual([g["id"] for g in sst["groups"]], ["portraits", "scenes"])


# ==============================================================================
# 2. Safe Ops & Data Safety (Atomic Save + .bak, Null Mesh Slots, Outfits, Sculpt)
# ==============================================================================


class SafeOpsAndDataSafetyTests(ContractTestBase):
    def test_working_copy_saves_itself_and_listing_hygiene(self):
        """PROJECTS: the project folder is the working copy; leftover folders without project.json aren't projects."""
        self.srv.reset_workspace("character")
        self.srv.clean_projects()
        self.assertFalse(self.srv.project()["exists"], "an untouched project isn't written")
        self.upload_concept()
        self.upload_mesh("humanoid.glb")
        self.srv.json("POST", "/api/plugins/concept/character/meta", {"character_name": "Knight_v1"})
        p = self.srv.project()
        self.assertTrue(p["exists"], p)
        self.assertEqual(p["path"], "Knight_v1", "named after the character")
        meta_path = self.srv.projects_dir / p["path"] / "project.json"
        self.assertEqual(json.loads(meta_path.read_text(encoding="utf-8"))["data"]["character"]["character_name"], "Knight_v1")
        self.srv.json("POST", "/api/plugins/concept/character/meta", {"character_name": "Knight_v2"})
        p = self.srv.project()
        self.assertEqual(p["path"], "Knight_v2", "the folder follows the name")
        self.assertFalse(meta_path.exists())

        for stray in ("beta.saving", "beta.bak", "gamma.bak.del"):
            (self.srv.projects_dir / stray / "variants").mkdir(parents=True, exist_ok=True)
        cl, _, dl = self.srv.json("GET", "/api/lite/projects")
        self.assertEqual(cl, 200)
        listed = [r["path"] for r in dl["entries"] if r["kind"] == "project"]
        self.assertEqual(listed, [p["path"]])
        c_bak, _, _ = self.srv.json("POST", "/api/lite/projects/open", {"path": "beta.bak"})
        self.assertIn(c_bak, (400, 404))

    def test_open_rejects_bad_and_escaping_names(self):
        for bad in ("..", ".", "///", r"\\..", "   ", "", "../escape", r"C:\x", "CON"):
            code, _, _ = self.srv.json("POST", "/api/lite/projects/open", {"path": bad})
            self.assertIn(code, (400, 404), f"bad project name not rejected on open: {bad!r} -> {code}")
        self.assertFalse((self.srv.sandbox / "escape").exists(), "open escaped projects_dir!")

    def test_folders_move_the_open_project_and_come_back_with_undo(self):
        """PROJECT_FOLDERS: folders over HTTP; the open project moves into one (or is refused as too deep for
        Windows: these sandboxes are deep); deleting a folder opens a project outside it; Undo puts it back."""
        self.srv.reset_workspace("character")
        self.srv.clean_projects()
        self.srv.json("POST", "/api/plugins/concept/character/meta", {"character_name": "Outside"})
        self.srv.reset_workspace("character")
        self.srv.json("POST", "/api/plugins/concept/character/meta", {"character_name": "Kat"})
        code, _, out = self.srv.json("POST", "/api/lite/folders/create", {"name": "G"})
        self.assertEqual((code, out.get("path")), (200, "G"), out)
        code, _, out = self.srv.json("POST", "/api/lite/folders/create", {"parent": "G", "name": "E"})
        self.assertEqual((code, out.get("path")), (200, "G/E"), out)
        code, _, out = self.srv.json("POST", "/api/lite/folders/rename", {"path": "G", "name": "M"})
        self.assertEqual((code, out.get("new_path")), (200, "M"), out)
        code, _, err = self.srv.json("POST", "/api/lite/folders/move", {"path": "M", "dest": "M/E"})
        self.assertEqual((code, err.get("field")), (400, "to"), err)
        code, _, out = self.srv.json("POST", "/api/lite/folders/move", {"path": "M/E", "dest": ""})
        self.assertEqual((code, out.get("new_path")), (200, "E"), out)
        code, _, out = self.srv.json("POST", "/api/lite/projects/move", {"path": self.srv.project()["path"], "dest": "M"})
        # refused only where Windows holds the app to 260-character paths and this sandbox is that deep
        fits = code == 200 or len(str(self.srv.projects_dir.resolve() / "M" / "Kat")) <= 140
        if fits:
            self.assertEqual((code, out.get("new_path")), (200, "M/Kat"), out)
        else:
            self.assertEqual((code, out.get("field")), (400, "to"), out)
            self.assertIn("too deep", out["detail"])
            self.assertEqual(self.srv.project()["path"], "Kat")
        knight = self.srv.projects_dir / "M" / "Knight"
        knight.mkdir()
        (knight / "project.json").write_text(json.dumps({"schema": 1, "kind": "character", "title": "Knight",
                                                          "data": {"variants": {"default": {}}}}),
                                             encoding="utf-8")
        code, _, out = self.srv.json("POST", "/api/lite/folders/delete", {"path": "M"})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["projects_count"], 2 if fits else 1, out)
        if fits:
            self.assertFalse(self.srv.project()["path"].startswith("M/"), "a project outside the folder opens")
        self.assertFalse((self.srv.projects_dir / "M").exists())
        code, _, out = self.srv.json("POST", "/api/lite/projects/undelete", {"token": out["token"]})
        self.assertEqual((code, out.get("path"), out.get("kind")), (200, "M", "folder"), out)
        self.assertTrue((knight / "project.json").is_file())

    def test_runtime_mesh_replace_drops_stale_baked_and_final_files(self):
        """Replacing mesh clears baked_raw/final slots and removes stale files."""
        pdir = self.srv.projects_dir / "baked_before_replace"
        odir = pdir / "variants" / "default" / "lowpoly"
        odir.mkdir(parents=True, exist_ok=True)
        glb = (self.srv.fixtures_dir / "humanoid.glb").read_bytes()
        for fname in ("hp_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
            (odir / fname).write_bytes(glb)
        data = {
            "active_variant": "default",
            "variants": {"default": {"id": "default", "name": "Default Outfit"}},
        }
        (pdir / "project.json").write_text(json.dumps({"schema": 1, "kind": "character", "title": "baked_before_replace", "data": data}), encoding="utf-8")
        self.srv.open_project("baked_before_replace")
        self.assertTrue(self.editor_state()["variants"][0]["has_final_mesh"])

        # Upload a replacement mesh -> must drop baked_raw & textured_mesh slots and remove stale files
        self.upload_mesh("humanoid.glb")
        o = self.editor_state()["variants"][0]
        self.assertTrue(o.get("has_lp_mesh"))
        self.assertFalse(o.get("has_final_mesh"), f"stale textured_mesh.glb not dropped: {o}")
        self.assertFalse(o.get("has_baked_mesh"), f"stale baked_raw.glb not dropped: {o}")

        ct, _, dt = self.srv.json("POST", "/api/plugins/lowpoly/texture/preview", {})
        self.assertIn(ct, (400, 404), f"texture/preview used dropped raw: {ct} {dt}")

    def test_startup_restore_preserves_explicit_null_mesh_slots(self):
        """Reopening the last project keeps dropped mesh slots clean even when stale GLBs stay on disk."""
        sb = make_sandbox("ps_restore_m1_")
        try:
            ws_dir = sb / "projects" / "Kept"
            odir = ws_dir / "variants" / "default" / "lowpoly"
            odir.mkdir(parents=True, exist_ok=True)
            glb = (self.srv.fixtures_dir / "humanoid.glb").read_bytes()
            for fname in ("hp_mesh.glb", "uv_mesh.glb"):
                (odir / fname).write_bytes(glb)
            (ws_dir / "project.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "kind": "character",
                        "title": "Kept",
                        "data": {
                            "active_variant": "default",
                            "variants": {
                                "default": {
                                    "id": "default",
                                    "name": "Default Outfit",
                                }
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            (sb / "data").mkdir(parents=True, exist_ok=True)
            (sb / "data" / "last_project.txt").write_text("Kept", encoding="utf-8")
            (sb / "settings.json").write_text(
                json.dumps({"models_root": str(sb / "models"), "engine_log": True}),
                encoding="utf-8",
            )
            srv2 = StudioServer(sandbox=sb, skip_ws_prune=False, build_fixtures=False)
            try:
                c, _, st = srv2.json("GET", "/api/plugins/lowpoly/editor/state")
                self.assertEqual(c, 200, st)
                self.assertEqual(st["project"]["path"], "Kept", "the last project opens at start")
                o = st["variants"][0]
                self.assertTrue(o.get("has_lp_mesh"), o)
                self.assertFalse(o.get("has_final_mesh"), o)
                self.assertFalse(o.get("has_baked_mesh"), o)
                cp, _, dp = srv2.json("POST", "/api/plugins/lowpoly/texture/preview", {})
                self.assertEqual(cp, 400, f"texture/preview without bake: {cp} {dp}")
                # saving Size & Shading only saves: it doesn't draw a texture when none is baked
                cp, _, dp = srv2.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}})
                self.assertEqual(cp, 200, dp)
                _, _, st = srv2.json("GET", "/api/plugins/lowpoly/editor/state")
                o = st["variants"][0]
                self.assertFalse(o.get("has_final_mesh"), o)
                self.assertFalse(o.get("has_baked_mesh"), o)
            finally:
                srv2.close()
        finally:
            shutil.rmtree(sb, ignore_errors=True)

    def test_outfit_delete_guards_and_long_names(self):
        # Cannot delete the sole remaining outfit
        c_last, _, _ = self.srv.json("DELETE", "/api/plugins/lowpoly/variants/default")
        self.assertEqual(c_last, 400)

        # Traversal outfit delete never touches outside folders
        victim = self.srv.sandbox / "outfit_victim"
        victim.mkdir(exist_ok=True)
        keep = victim / "keep.txt"
        keep.write_text("safe", encoding="utf-8")
        for bad in ("..%2F..%2Foutfit_victim", "..%5Coutfit_victim", "..", "Default"):
            c_bad, _, _ = self.srv.raw("DELETE", f"/api/plugins/lowpoly/variants/{bad}")
            self.assertIn(c_bad, (400, 404), f"unsafe outfit id refused before anything: {bad} -> {c_bad}")
        c_missing, _, _ = self.srv.raw("DELETE", "/api/plugins/lowpoly/variants/nonexistent_outfit")
        self.assertEqual(c_missing, 404)
        self.assertTrue(keep.is_file())

        # Long outfit name (>64 chars) gets capped ID and survives save/load/delete
        long_name = "A very long outfit name for the knight with a red cape and silver boots"
        c_mk, _, d_mk = self.srv.json(
            "POST",
            "/api/plugins/lowpoly/variants/create",
            {"name": long_name, "outfit_prompt": "red cape", "outfit_negative": ""},
        )
        self.assertEqual(c_mk, 200, d_mk)
        oid = self.state()["active_variant"]
        self.assertNotEqual(oid, "default")
        self.assertLessEqual(len(oid), 64)

        self.srv.reopen()
        outfits_by_id = {o["id"]: o for o in self.state()["variants"]}
        self.assertIn(oid, outfits_by_id)
        self.assertEqual(outfits_by_id[oid]["name"], long_name)

        c_del, _, _ = self.srv.json("DELETE", f"/api/plugins/lowpoly/variants/{oid}")
        self.assertEqual(c_del, 200)
        self.assertNotIn(oid, [o["id"] for o in self.state()["variants"]])

    def test_sculpt_edits_saved_and_loaded_with_project(self):
        self.upload_mesh("humanoid.glb")
        c_glb, _, glb_bytes = self.srv.raw("GET", "/api/plugins/lowpoly/asset/variant/uv_mesh.glb?variant=default")
        self.assertEqual(c_glb, 200)
        verts, _ = glb_mesh_stats(glb_bytes)
        self.assertGreater(len(verts), 10)

        # Displace top vertices slightly along +Y
        bumped = verts.copy()
        bumped[bumped[:, 1] > 1.4, 1] += 0.08
        pos_b64 = base64.b64encode(bumped.astype("<f4").tobytes()).decode("ascii")
        c_ed, _, d_ed = self.srv.json("POST", "/api/plugins/lowpoly/mesh/save-edits", {"positions_b64": pos_b64})
        self.assertEqual(c_ed, 200, d_ed)
        o_after = self.state()["variants"][0]
        self.assertTrue(o_after.get("sculpted") or o_after.get("sculpt_layer"), o_after)

        # Close and reopen: sculpt_layer.npz & sculpted flag must survive
        name = self.srv.project()["path"]
        self.assertTrue((self.srv.projects_dir / name / "variants" / "default" / "lowpoly" / "sculpt_layer.npz").is_file())
        self.srv.reopen()
        o_reloaded = self.state()["variants"][0]
        self.assertTrue(o_reloaded.get("sculpted") or o_reloaded.get("sculpt_layer"), o_reloaded)


# ==============================================================================
# 3. Malformed Inputs & Clean HTTP 4xx (Never 500)
# ==============================================================================


class MalformedInputResilienceTests(ContractTestBase):
    def test_invalid_json_bodies_return_4xx_not_500(self):
        endpoints = [
            "/api/lite/projects/create",
            "/api/plugins/concept/character/meta",
            "/api/lite/projects/open",
            "/api/lite/jobs",
        ]
        for ep in endpoints:
            c, _, _ = self.srv.raw("POST", ep, b"{not valid json", {"Content-Type": "application/json"})
            self.assertIn(c, (400, 415, 422), f"bad JSON on {ep} gave {c}")
        self.assertEqual(self.srv.raw("GET", "/api/health")[0], 200)

    def test_invalid_mesh_kind_project_kind_and_backends_return_4xx(self):
        for bad_kind in ("nonexistent.glb", "..%2Fsecret"):
            c, _, _ = self.srv.raw("GET", f"/api/plugins/lowpoly/asset/variant/{bad_kind}")
            self.assertIn(c, (400, 403, 404), f"bad mesh kind {bad_kind} -> {c}")

        c_pk, _, d_pk = self.srv.json("POST", "/api/lite/projects/create", {"kind": " "})
        self.assertEqual(c_pk, 400, d_pk)

        self.upload_concept()
        c_bk, _, d_bk = self.srv.json("POST", "/api/plugins/lowpoly/mesh/generate", {
            "shape_model": "nonexistent_backend_xyz", "mesh_source": "concept",
        })
        self.assertEqual(c_bk, 400, d_bk)
        self.assertIn("Unsupported shape model", d_bk["detail"])

    def test_invalid_save_edits_payloads_return_4xx(self):
        self.upload_mesh("humanoid.glb")
        route = "/api/plugins/lowpoly/mesh/save-edits"
        # Empty payload
        c0, _, _ = self.srv.json("POST", route, {})
        self.assertEqual(c0, 400)
        # Corrupt base64
        c1, _, _ = self.srv.json("POST", route, {"positions_b64": "!!!not-base64!!!"})
        self.assertEqual(c1, 400)
        # Wrong vertex count (1 vertex instead of N)
        tiny = base64.b64encode(np.zeros((1, 3), dtype="<f4").tobytes()).decode("ascii")
        c2, _, _ = self.srv.json("POST", route, {"positions_b64": tiny})
        self.assertEqual(c2, 400)


# ==============================================================================
# 4. Agent / MCP Jobs, Tool Catalogue & Guards
# ==============================================================================


class AgentJobsAndToolGuardsTests(ContractTestBase):
    def test_jobs_submit_poll_list_cancel_and_file_traversal(self):
        c_sub, _, job = self.srv.json("POST", "/api/lite/jobs", {"tool": "list_options", "args": {}})
        self.assertEqual(c_sub, 200, job)
        jid = job["job_id"]

        c_poll, _, done = self.srv.json("GET", f"/api/lite/jobs/{jid}?wait=10")
        self.assertEqual(c_poll, 200, done)
        self.assertEqual(done.get("status"), "succeeded", done)

        c_list, _, listing = self.srv.json("GET", "/api/lite/jobs?limit=20")
        self.assertEqual(c_list, 200)
        self.assertIn(jid, [j["job_id"] for j in listing.get("jobs", [])])

        c_act, _, active = self.srv.json("GET", "/api/lite/jobs?active=1")
        self.assertEqual(c_act, 200)
        self.assertIsInstance(active.get("jobs"), list)

        # Unknown job ID -> 404
        self.assertEqual(self.srv.json("GET", "/api/lite/jobs/no_such_job_999")[0], 404)
        self.assertEqual(self.srv.json("POST", "/api/lite/jobs/no_such_job_999/cancel", {})[0], 404)

        # Job artefact file path traversal -> 400/404
        for bad in (
            "/api/lite/jobs/..%2Fevil/files/a.png",
            f"/api/lite/jobs/{jid}/files/.hidden",
            f"/api/lite/jobs/{jid}/files/..%2Fsecret.png",
        ):
            c_bad, _, _ = self.srv.raw(
                "GET", bad
            )
            self.assertIn(c_bad, (400, 404), f"job file traversal not blocked: {bad} -> {c_bad}")

    def test_agent_path_guards_and_cpu_render_preview(self):
        # BUGBASH-S6: UNC/network/device paths must be refused for agent input & export tools
        for bad_in in (r"\\server\share\evil.glb", "//server/share/evil.glb", r"\\?\C:\evil.glb", r"\\.\pipe\x"):
            c_unc, _, r_unc = self.srv.json(
                "POST", "/api/lite/tools/import_mesh?wait=10", {"path": bad_in}
            )
            if c_unc == 200:
                self.assertEqual(r_unc.get("status"), "failed", (bad_in, r_unc))
                self.assertEqual((r_unc.get("error") or {}).get("status_code"), 400, (bad_in, r_unc))
            else:
                self.assertEqual(c_unc, 400, (bad_in, r_unc))

        # CPU render_preview produces downloadable PNG artefact
        self.upload_mesh("humanoid.glb")
        # export_bundle refuses UNC/device dest and non-zip .txt targets
        txt_file = self.srv.sandbox / "keep_notes.txt"
        txt_file.write_text("keep", encoding="utf-8")
        for bad_dest in (r"\\server\share\out.zip", "//server/share/out.zip", str(txt_file)):
            c_ex, _, r_ex = self.srv.json(
                "POST", "/api/lite/tools/export_bundle?wait=10", {"dest_path": bad_dest}
            )
            if c_ex == 200:
                self.assertEqual(r_ex.get("status"), "failed", (bad_dest, r_ex))
                self.assertEqual((r_ex.get("error") or {}).get("status_code"), 400, (bad_dest, r_ex))
            else:
                self.assertEqual(c_ex, 400, (bad_dest, r_ex))
        self.assertEqual(txt_file.read_text(encoding="utf-8"), "keep")

        c_pv, _, r_pv = self.srv.json(
            "POST",
            "/api/lite/tools/render_preview?wait=30",
            {"views": ["front"], "size": 128, "shading": "clay"},
        )
        self.assertEqual(c_pv, 200, r_pv)
        self.assertEqual(r_pv.get("status"), "succeeded", r_pv)
        res = r_pv.get("result") or {}
        files = res.get("files") or res.get("images") or []
        self.assertGreaterEqual(len(files), 1, res)
        first = files[0]
        url = first.get("url") if isinstance(first, dict) else None
        if not url:
            name = first.get("name") or first.get("file") if isinstance(first, dict) else str(first)
            jid = r_pv.get("job_id") or r_pv.get("id")
            url = f"/api/lite/jobs/{jid}/files/{name}"
        c_dl, hdrs, png_bytes = self.srv.raw("GET", url)
        self.assertEqual(c_dl, 200, f"preview artefact download failed: {url} -> {c_dl}")
        self.assertEqual(png_bytes[:8], b"\x89PNG\r\n\x1a\n")
        self.assertIn("image/png", hdrs.get("content-type", ""))

    def test_internal_job_header_isolation(self):
        """Requests carrying X-Polysprite-Internal-Job: 1 must not deadlock or pollute UI busy state."""
        c1, _, d1 = self.srv.json(
            "POST",
            "/api/plugins/concept/character/meta",
            {"character_name": "InternalCheck"},
            headers={"X-Polysprite-Internal-Job": "1"},
        )
        self.assertEqual(c1, 200, d1)
        c2, _, st = self.srv.json("GET", "/api/lite/state")
        self.assertEqual(c2, 200, st)
        c3, _, j = self.srv.json("POST", "/api/lite/tools/get_state?wait=10", {})
        self.assertEqual(c3, 200, j)
        self.assertEqual(j.get("status"), "succeeded")


# ==============================================================================
# 5. Domain Contracts: Engine Log, Expressions, Parts/Knife, Weight Paint, Palettes
# ==============================================================================


class DomainContractsTests(ContractTestBase):
    def test_engine_log_toggle_and_redaction(self):
        c0, _, s0 = self.srv.json("GET", "/api/settings/engine-log")
        self.assertEqual(c0, 200, s0)
        self.assertIn("enabled", s0)

        # Toggle off -> on
        c_off, _, s_off = self.srv.json("POST", "/api/settings/engine-log", {"enabled": False})
        self.assertEqual(c_off, 200, s_off)
        self.assertFalse(s_off.get("enabled"))
        c_on, _, s_on = self.srv.json("POST", "/api/settings/engine-log", {"enabled": True})
        self.assertEqual(c_on, 200, s_on)
        self.assertTrue(s_on.get("enabled"))

        # Send secret character name + secret query string, verify neither leaks to engine.log
        secret_name = "ZorblaxSecretName99"
        secret_query = "super_secret_wombat_query"
        self.srv.json("POST", "/api/plugins/concept/character/meta", {"character_name": secret_name})
        self.srv.raw("GET", f"/api/lite/state?note={secret_query}")
        zdir = self.srv.projects_dir / "ZorblaxSaga99"
        zdir.mkdir(parents=True, exist_ok=True)
        (zdir / "project.json").write_text(json.dumps({
            "schema": 1, "kind": "character", "title": "ZorblaxSaga99",
            "data": {"character": {"character_name": secret_name},
                     "variants": {"default": {"id": "default", "name": "Default Outfit"}}},
        }), encoding="utf-8")
        self.srv.open_project("ZorblaxSaga99")

        # A name in the URL: the log keeps the route template, never the outfit's slug
        c_mk, _, d_mk = self.srv.json(
            "POST", "/api/plugins/lowpoly/variants/create",
            {"name": "Quxwomble Cloak", "outfit_prompt": "", "outfit_negative": ""})
        self.assertEqual(c_mk, 200, d_mk)
        oid = self.state()["active_variant"]
        self.assertIn("quxwomble", oid)
        self.assertEqual(self.srv.json("DELETE", f"/api/plugins/lowpoly/variants/{oid}")[0], 200)

        log_file = self.srv.logs_dir / "engine.log"
        deadline = time.time() + 5
        content = ""
        while time.time() < deadline:
            if log_file.is_file():
                content = log_file.read_text(encoding="utf-8", errors="replace")
                if "/api/plugins/lowpoly/variants/{variant}" in content:
                    break
            time.sleep(0.1)
        self.assertIn("DELETE /api/plugins/lowpoly/variants/{variant} 200", content, "the route template is logged")
        self.assertNotIn("quxwomble", content.lower(), "outfit name leaked to engine.log!")
        self.assertNotIn(secret_name.lower(), content.lower(), "character name leaked to engine.log!")
        self.assertNotIn(secret_query.lower(), content.lower(), "query string leaked to engine.log!")
        self.assertNotIn("zorblaxsaga99", content.lower(), "project name leaked to engine.log!")

    def test_knife_state_and_grab_part_triangle_removal(self):
        self.srv.reset_workspace("prop")
        self.upload_mesh("prop.glb")

        # Knife state & error guards
        ck, _, dk = self.srv.json("GET", "/api/plugins/lowpoly/mesh/knife-state")
        self.assertEqual(ck, 200, dk)
        self.assertEqual(self.srv.json("POST", "/api/plugins/lowpoly/mesh/knife-cut", {"cuts": []})[0], 400)
        self.assertEqual(self.srv.json("POST", "/api/plugins/lowpoly/mesh/knife-undo", {})[0], 400)

        # Grab-part triangle removal via removed_b64 (drop the lowest wheel cluster)
        c_g0, _, glb0 = self.srv.raw("GET", "/api/plugins/lowpoly/asset/variant/uv_mesh.glb?variant=default")
        self.assertEqual(c_g0, 200)
        verts0, faces0 = glb_mesh_stats(glb0)
        # Select vertices of one corner wheel (x > 0.25 and z > 0.2)
        mask = (verts0[:, 0] > 0.25) & (verts0[:, 2] > 0.2)
        self.assertGreater(int(mask.sum()), 4)
        rem_b64 = base64.b64encode(mask.astype(np.uint8).tobytes()).decode("ascii")
        c_rm, _, d_rm = self.srv.json("POST", "/api/plugins/lowpoly/mesh/save-edits", {"removed_b64": rem_b64})
        self.assertEqual(c_rm, 200, d_rm)

        c_g1, _, glb1 = self.srv.raw("GET", "/api/plugins/lowpoly/asset/variant/uv_mesh.glb?variant=default")
        self.assertEqual(c_g1, 200)
        verts1, faces1 = glb_mesh_stats(glb1)
        self.assertLess(faces1, faces0, "removed_b64 did not drop triangles!")
        self.assertGreater(len(verts1), 0)
        self.assertLess(len(verts1), len(verts0), "orphan vertices should be compacted after triangle drop")

    def _stage_baked_project(self, name: str, kind: str, fixture: str) -> None:
        pdir = self.srv.projects_dir / name
        odir = pdir / "variants" / "default" / "lowpoly"
        odir.mkdir(parents=True, exist_ok=True)
        glb = (self.srv.fixtures_dir / fixture).read_bytes()
        for fname in ("hp_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
            (odir / fname).write_bytes(glb)
        data = {
            "active_variant": "default",
            "variants": {"default": {"id": "default", "name": "Default Outfit"}},
        }
        (pdir / "project.json").write_text(json.dumps({"schema": 1, "kind": kind, "title": name, "data": data}), encoding="utf-8")
        self.srv.open_project(name)

    def _final_atlas(self) -> np.ndarray:
        code, _, glb = self.srv.raw("GET", "/api/plugins/lowpoly/asset/variant/textured_mesh.glb?variant=default")
        self.assertEqual(code, 200)
        scene = trimesh.load(io.BytesIO(glb), file_type="glb", force="scene")
        geom = next(iter(scene.geometry.values()))
        return np.asarray(geom.visual.material.baseColorTexture.convert("RGB"))

    def _paint_all_magenta(self) -> int:
        h, w = self._final_atlas().shape[:2]
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (255, 0, 255)).save(buf, "PNG")
        c_ed, _, d_ed = self.srv.json(
            "POST", "/api/plugins/lowpoly/mesh/save-edits", {"texture_png_b64": base64.b64encode(buf.getvalue()).decode()}
        )
        self.assertEqual(c_ed, 200, d_ed)
        return self._magenta(self._final_atlas())

    @staticmethod
    def _magenta(a: np.ndarray) -> int:
        return int(((a[..., 0] > 240) & (a[..., 1] < 15) & (a[..., 2] > 240)).sum())

    def test_concept_colours_reach_the_texture(self):
        """RB-16: with the project palette taken from the concept, the 3D texture is drawn with its colours."""
        self._stage_baked_project("sync_tex", "character", "humanoid.glb")
        self.upload_concept()
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c, 200, d)
        before = len(np.unique(self._final_atlas().reshape(-1, 3), axis=0))
        c, _, pal = self.srv.json("POST", "/api/plugins/concept/palette/resolve", {"source": "concept", "colors": 8}, timeout=90.0)
        self.assertEqual(c, 200, pal)
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {"palette_swap": pal}}, timeout=90.0)
        self.assertEqual(c, 200, d)
        after = len(np.unique(self._final_atlas().reshape(-1, 3), axis=0))
        self.assertLess(after, before, "the 3D texture didn't follow the concept's colours")
        self.assertLessEqual(after, 8)

    def test_a_rig_that_cant_follow_an_edit_waits_instead_of_going_stale(self):
        """RB-26: when Save Edits can't re-rig, the old rig is dropped, not exported on the new mesh."""
        self._stage_baked_project("rig_wait", "character", "humanoid.glb")
        pdir = self.srv.projects_dir / "rig_wait"
        odir = pdir / "variants" / "default" / "lowpoly"
        (odir / "rigged_mesh.glb").write_bytes((self.srv.fixtures_dir / "humanoid.glb").read_bytes())
        doc = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
        doc["data"]["variants"]["default"]["rig_info"] = {"preset": "mixamo_22", "animations": []}
        (pdir / "project.json").write_text(json.dumps(doc), encoding="utf-8")
        self.srv.open_project("rig_wait")
        self.assertTrue(self.editor_state()["variants"][0]["has_rigged_mesh"])
        self.allow_engine_error("re-rig|Generate a rig first")
        code, _, glb = self.srv.raw("GET", "/api/plugins/lowpoly/asset/variant/textured_mesh.glb?variant=default")
        atlas = trimesh.load(io.BytesIO(glb), file_type="glb", force="scene")
        size = next(iter(atlas.geometry.values())).visual.material.baseColorTexture.size
        buf = io.BytesIO()
        Image.new("RGB", size, (255, 0, 255)).save(buf, "PNG")
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/mesh/save-edits",
                                {"texture_png_b64": base64.b64encode(buf.getvalue()).decode()})
        self.assertEqual(c, 200, d)
        o = self.editor_state()["variants"][0]
        self.assertFalse(o["has_rigged_mesh"], "the old rig is still used on the edited mesh")
        self.assertTrue(o["rerig_pending"])

    def test_touch_ups_that_cant_go_back_are_reported(self):
        """RB-27: a texture run that can't put the touch-ups back says so on the outfit."""
        self._stage_baked_project("tex_warn", "character", "humanoid.glb")
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c, 200, d)
        self.assertIsNone(self.state()["variants"][0].get("texture_warning"))
        self.assertGreater(self._paint_all_magenta(), 0)
        layer = sorted(self.srv.projects_dir.glob("*/variants/default/lowpoly/paint_layer.npz"),
                       key=lambda p: p.stat().st_mtime)[-1]
        layer.write_bytes(b"not a paint layer")
        self.allow_engine_error("touch-ups not put back")
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c, 200, d)
        self.assertTrue(self.state()["variants"][0].get("texture_warning"), self.state()["variants"][0])

    def test_a_failed_import_leaves_the_mesh_as_it_was(self):
        """RB-34: an import that fails while building the low-poly mesh keeps the old hp/lp."""
        self.upload_mesh("humanoid.glb")
        hp = next(self.srv.projects_dir.glob("*/variants/default/lowpoly/hp_mesh.glb"))
        before = hp.read_bytes()
        # a mesh whose triangles all have zero area: it aligns, then the decimate has nothing left
        flat = trimesh.Trimesh(vertices=[[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]],
                               faces=[[0, 1, 2], [1, 2, 3]], process=False)
        glb = flat.export(file_type="glb")
        code, _, data = self.srv.json("POST", "/api/plugins/lowpoly/mesh/import", {
            "filename": "flat.glb", "data": base64.b64encode(glb).decode("ascii"),
            "decimate": True, "keep_size": True,
        })
        if code == 200:
            self.skipTest("this mesh imports; no CPU input fails after alignment")
        self.assertEqual(hp.read_bytes(), before, "the failed import replaced hp_mesh.glb")
        self.assertFalse(list(hp.parent.glob("*.import.glb")), "staging files left behind")

    def test_static_prop_export_ships_the_mesh_as_it_is(self):
        """RB-22: a static prop export is the textured mesh, without PARTS.txt or a parts rewrite."""
        self.srv.reset_workspace("prop")
        self._stage_baked_project("static_exp", "prop", "prop.glb")
        final = (self.srv.fixtures_dir / "prop.glb").read_bytes()
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/export/save?rig=static", {})
        self.assertEqual(c, 200, d)
        with zipfile.ZipFile(self.srv.exports_dir / d["file"], "r") as zf:
            names = zf.namelist()
            glbs = [n for n in names if n.endswith(".glb")]
            self.assertEqual(len(glbs), 1, names)
            self.assertEqual(zf.read(glbs[0]), final)
            self.assertFalse([n for n in names if n.endswith("PARTS.txt")], names)
        parts = list(self.srv.projects_dir.glob("*/variants/default/lowpoly/parts.json"))
        self.assertEqual(parts, [], "a static export wrote a parts list")

    def test_prop_turn_moves_the_touch_ups_with_the_mesh(self):
        """RB-9: Front & Size moves the paint layer with the mesh, so a texture re-run keeps it."""
        self.srv.reset_workspace("prop")
        self._stage_baked_project("turn_touch", "prop", "prop.glb")
        c_tp, _, d_tp = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c_tp, 200, d_tp)
        self.assertGreater(self._paint_all_magenta(), 0)
        layer_files = sorted(self.srv.projects_dir.glob("*/variants/default/lowpoly/paint_layer.npz"),
                             key=lambda p: p.stat().st_mtime)
        self.assertTrue(layer_files, "no paint layer written")
        layer = layer_files[-1]
        c_sz, _, d_sz = self.srv.json(
            "POST", "/api/plugins/lowpoly/props/align", {"rotate_quarter": 1, "size_dim": "height", "size_m": 2.0}
        )
        self.assertEqual(c_sz, 200, d_sz)
        pos = np.load(layer)["pos"]
        height = float(pos[:, 1].max() - pos[:, 1].min())
        self.assertAlmostEqual(height, 2.0, delta=0.1, msg=f"the touch-ups stayed where the mesh was (height {height:.2f})")
        c_tp, _, d_tp = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c_tp, 200, d_tp)
        self.assertGreater(self._magenta(self._final_atlas()), 0)

    def test_heuristic_switches_list_set_and_reset(self):
        """docs/API.md (heuristics): each tuned heuristic can be read, set and put back to its default."""
        c, _, d = self.srv.json("GET", "/api/lite/settings/heuristics")
        self.assertEqual(c, 200, d)
        by_id = {h["id"]: h for h in d["heuristics"]}
        self.assertEqual(by_id["decimate_planar_prop"]["value"], 0.002)
        self.assertEqual(by_id["decimate_planar_prop"]["from"], "default")
        bad = self.srv.json("POST", "/api/lite/settings/heuristics", {"id": "uv_layout_prop", "value": "cubes"})
        self.assertEqual(bad[0], 400, bad)
        self.assertEqual(self.srv.json("POST", "/api/lite/settings/heuristics", {"id": "nope", "value": 1})[0], 400)
        c, _, d = self.srv.json("POST", "/api/lite/settings/heuristics", {"id": "uv_layout_prop", "value": "axis"})
        self.assertEqual(c, 200, d)
        h = {x["id"]: x for x in d["heuristics"]}["uv_layout_prop"]
        self.assertEqual((h["value"], h["from"]), ("axis", "settings"))
        c, _, d = self.srv.json("POST", "/api/lite/settings/heuristics", {"id": "uv_layout_prop", "value": None})
        h = {x["id"]: x for x in d["heuristics"]}["uv_layout_prop"]
        self.assertEqual((h["value"], h["from"]), (h["default"], "default"))
        # an import still builds the low-poly mesh with the switches in place
        self.srv.json("POST", "/api/lite/settings/heuristics", {"id": "decimate_planar_character", "value": 0})
        self.upload_mesh("humanoid.glb", decimate="true")
        self.srv.json("POST", "/api/lite/settings/heuristics", {"id": "decimate_planar_character", "value": None})

    def test_cloth_swap_without_a_base_tpose_is_refused(self):
        """RB-31: a swap needs the Default Outfit's T-pose; it must not quietly redraw the concept."""
        self.upload_concept()
        c_new, _, d_new = self.srv.json("POST", "/api/plugins/lowpoly/variants/create", {"name": "Armour"})
        self.assertEqual(c_new, 200, d_new)
        oid = next(o["id"] for o in self.state()["variants"] if o["id"] != "default")
        c_tp, _, d_tp = self.srv.json("POST", "/api/plugins/lowpoly/tpose/generate", {"variant": oid, "mode": "cloth_swap"})
        self.assertEqual(c_tp, 400, d_tp)
        self.assertIn("Default Outfit's T-pose", json.dumps(d_tp))

    def test_texture_rerun_keeps_the_outfits_rig(self):
        """RB-7: a texture re-run re-rigs with the outfit's own rig, not a default humanoid one."""
        # A character rigged with no clips (bind pose only) keeps no clips
        self._stage_baked_project("rerig_char", "character", "humanoid.glb")
        c_rig, _, d_rig = self.srv.json(
            "POST", "/api/plugins/lowpoly/mesh/rig", {"preset": "mixamo_22", "include_test_anims": False}, timeout=90.0
        )
        self.assertEqual(c_rig, 200, d_rig)
        c_acc, _, d_acc = self.srv.json(
            "POST", "/api/plugins/lowpoly/mesh/rig/accept", {"candidate_id": d_rig["candidate_id"]}
        )
        self.assertEqual(c_acc, 200, d_acc)
        before = self.state()["variants"][0].get("rig_info") or {}
        self.assertEqual(before.get("animations"), [], before)
        c_tp, _, d_tp = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c_tp, 200, d_tp)
        after = self.state()["variants"][0].get("rig_info") or {}
        self.assertEqual(after.get("preset"), "mixamo_22", after)
        self.assertEqual(after.get("animations"), [], f"the re-rig added clips back: {after.get('animations')}")

        # A prop rigged with Parts keeps its part rig
        self.srv.reset_workspace("prop")
        self._stage_baked_project("rerig_prop", "prop", "prop.glb")
        self.assertEqual(self.srv.json("POST", "/api/plugins/lowpoly/props/parts/detect", {})[0], 200)
        c_bk, _, d_bk = self.srv.json("POST", "/api/plugins/lowpoly/props/parts/bake", {}, timeout=90.0)
        self.assertEqual(c_bk, 200, d_bk)
        self.assertEqual((self.state()["variants"][0].get("rig_info") or {}).get("preset"), "prop_parts")
        c_tp, _, d_tp = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {}}, timeout=90.0)
        self.assertEqual(c_tp, 200, d_tp)
        after = self.state()["variants"][0].get("rig_info") or {}
        self.assertEqual(after.get("preset"), "prop_parts", f"the prop got another rig: {after.get('preset')}")

    def test_texture_preview_and_size_and_shading(self):
        """The Tune card's preview (texture.preview) and Apply of it (texture.set_cfg) on a baked
        project, under a saved palette_swap."""
        self._stage_baked_project("shading_proj", "character", "tuner_baked.glb")
        c, _, pico = self.srv.json("POST", "/api/plugins/concept/palette/resolve", {"source": "saved",
                                                                                      "origin": {"kind": "classic", "id": "pico-8-1x"}})
        self.assertEqual(c, 200, pico)
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/preview", {"tex_cfg": {"palette_swap": pico}})
        self.assertEqual(c, 200, d)
        self.assertEqual(set(d), {"outfit_id", "tex_cfg", "limited", "materials", "choices", "labels", "atlas", "size", "ramps"})
        self.assertGreaterEqual(len(d["materials"]), 2, d)
        self.assertTrue(d["limited"])
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {"tex_size": 64, "palette_swap": pico}}, timeout=90.0)
        self.assertEqual(c, 200, d)
        self.assertEqual(self._final_atlas().shape[:2], (64, 64))
        c, _, d = self.srv.json("POST", "/api/plugins/lowpoly/texture/cfg", {"tex_cfg": {"palette_mode": "auto"}})
        self.assertEqual(c, 400, d)

    def workspace(self) -> Path:
        return self.srv.projects_dir / self.srv.project()["path"]

    def test_results_go_with_the_project(self):
        """An extra screen's pictures live in the project folder, so they're there when it opens again."""
        self.srv.json("POST", "/api/plugins/concept/character/meta", {"character_name": "Results Kept"})
        ws = self.workspace()
        self.assertEqual(ws, self.srv.projects_dir / self.srv.project()["path"])
        pic = ws / "results" / "example" / "sheets" / "r1.png"
        pic.parent.mkdir(parents=True, exist_ok=True)
        pic.write_bytes(make_png_bytes())
        self.srv.reopen()
        self.assertEqual(self.workspace(), ws)
        self.assertTrue(pic.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
