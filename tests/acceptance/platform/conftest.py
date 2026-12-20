"""Keep the platform package's native host and stand-in inside its port allocation."""

import json
import os
from pathlib import Path
import sys

import pytest

ACC_DIR = Path(__file__).resolve().parents[1]
if str(ACC_DIR) not in sys.path:
    sys.path.insert(0, str(ACC_DIR))

from pool_helpers import clear_dir  # noqa: E402
from sandbox_ports import free_port  # noqa: E402
import test_backend_contracts  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def platform_ports(request):
    had_range = "POLYSPRITE_TEST_PORT_RANGE" in os.environ
    old_range = os.environ.get("POLYSPRITE_TEST_PORT_RANGE")
    if not had_range:
        os.environ["POLYSPRITE_TEST_PORT_RANGE"] = "7960-7999"

    wait_ready = test_backend_contracts.StudioServer._wait_ready

    def wait_or_close(server, timeout):
        try:
            wait_ready(server, timeout=max(timeout, 45))
        except test_backend_contracts.PortTaken:
            raise  # the server starts again on another port
        except Exception:
            server.close()
            raise

    test_backend_contracts.StudioServer._wait_ready = wait_or_close

    def restore():
        test_backend_contracts.StudioServer._wait_ready = wait_ready
        if not had_range:
            os.environ.pop("POLYSPRITE_TEST_PORT_RANGE", None)
        else:
            os.environ["POLYSPRITE_TEST_PORT_RANGE"] = old_range

    request.addfinalizer(restore)
    return free_port


def _write_packages(server, packages):
    for name, script, options in packages:
        target = server.data_dir / "plugins-dev" / name
        target.mkdir(parents=True, exist_ok=True)
        permissions = json.dumps(options.get("permissions", []))
        manifest = (
            f'name = "{name}"\nversion = "1.0.0"\napi = "1"\nmain = "plugin.js"\n'
            f'permissions = {permissions}\n{options.get("manifest", "")}'
        )
        for relative, content in {
            "plugin.toml": manifest,
            "plugin.js": script,
            **options.get("files", {}),
        }.items():
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf-8")


@pytest.fixture
def plugin_host(host, _server_registry):
    """Stage real API 1 plugins before boot and optionally enable them through HTTP."""
    pooled_used = False

    def start(*packages, enabled=True, project="character", dev=True, **host_options):
        nonlocal pooled_used
        # A server remembers which plugins were turned on or off, so a test that starts with its own off needs a new one.
        if not enabled or not dev or host_options or pooled_used:
            server = host(
                prepare=lambda srv: _write_packages(srv, packages),
                extra_env={"POLYSPRITE_DEV": str(int(dev)), **host_options.pop("extra_env", {})},
                **host_options,
            )
            if enabled:
                for name, _, _ in packages:
                    status, _, body = server.json("POST", "/api/lite/plugins/enable", {"name": name})
                    assert status == 200 and body["state"] == "on", body
            if project:
                status, _, body = server.json("POST", "/api/lite/projects/create", {"kind": project})
                assert status == 200, body
            return server

        pooled_used = True
        pool = _server_registry.get("plugin", dev=True)
        server, _worker = pool.acquire(kind=None, force_reload=False)
        clear_dir(server.data_dir / "plugins-dev")
        _write_packages(server, packages)
        code, _, listing = server.json("POST", "/api/lite/plugins/reload", {})
        if code != 200:
            pool.start_fresh()
            server = pool.server
            _write_packages(server, packages)
            code, _, listing = server.json("POST", "/api/lite/plugins/reload", {})
            assert code == 200, listing
        if enabled:
            for name, _, _ in packages:
                status, _, body = server.json("POST", "/api/lite/plugins/enable", {"name": name})
                assert status == 200 and body["state"] == "on", body
        if project:
            server.reset_workspace(project)
            server.clean_projects()
            server.json("POST", "/api/lite/history/clear", {})
        return server

    return start
