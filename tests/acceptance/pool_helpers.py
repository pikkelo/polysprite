"""Shared module-scoped server pooling helpers for tests/acceptance and tests/acceptance/platform."""
from pathlib import Path
import shutil
import sys

TESTS = Path(__file__).resolve().parents[1]
if str(TESTS / "parity") not in sys.path:
    sys.path.insert(0, str(TESTS / "parity"))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from stand_in_worker import StandInWorker, one_figure  # noqa: E402
from sandbox_cleanup import remove_owned_tree  # noqa: E402
from test_backend_contracts import StudioServer  # noqa: E402


def clear_dir(path: Path, *, keep=()) -> bool:
    changed = False
    if not path.is_dir():
        return changed
    keep_set = set(keep)
    for child in list(path.iterdir()):
        if child.name in keep_set:
            continue
        changed = True
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
    return changed


def initial_plugin_states(server: StudioServer) -> dict[str, str]:
    code, _, listing = server.json("GET", "/api/lite/plugins")
    assert code == 200, listing
    return {row["name"]: row["state"] for row in listing.get("plugins", [])}


def reset_worker(worker: StandInWorker) -> None:
    worker.reset()
    worker.default_image = one_figure
    worker.default_glb = None
    worker.recording = None
    worker.llm_reply = lambda body: '{"done": "OK."}'


def reset_pooled_server(
    server: StudioServer,
    worker: StandInWorker,
    initial_plugins: dict[str, str],
    *,
    kind: str | None = "character",
    keep_dev: tuple[str, ...] = (),
    force_reload: bool = False,
) -> bool:
    if server.proc is None or server.proc.poll() is not None:
        return False
    try:
        code, _, _ = server.raw("GET", "/api/health", timeout=2.0)
        if code != 200:
            return False
    except Exception:
        return False

    reset_worker(worker)
    server.json("POST", "/api/lite/jobs/stop", {})

    dev_changed = clear_dir(server.data_dir / "plugins-dev", keep=keep_dev)
    user_changed = clear_dir(server.data_dir / "plugins")
    clear_dir(server.data_dir / "plugin-data")
    clear_dir(server.exports_dir)
    clear_dir(server.models_dir)
    clear_dir(server.data_dir / "models")
    for hidden in (".trash", ".deleted"):
        hidden_dir = server.projects_dir / hidden
        if hidden_dir.exists():
            shutil.rmtree(hidden_dir, ignore_errors=True)

    code, _, listing = server.json("GET", "/api/lite/plugins")
    if code != 200:
        return False
    if listing.get("safe_mode", {}).get("chosen"):
        server.json("POST", "/api/lite/plugins/safe-mode", {"on": False})

    keep_set = set(keep_dev)
    for row in listing.get("plugins", []):
        name, state = row["name"], row["state"]
        if name in keep_set:
            continue
        target = initial_plugins.get(name, "off")
        if state == "on" and target != "on":
            server.json("POST", "/api/lite/plugins/disable", {"name": name})
        elif state != "on" and target == "on":
            server.json("POST", "/api/lite/plugins/enable", {"name": name})

    for name in initial_plugins:
        code_s, _, psettings = server.json("GET", f"/api/lite/plugins/settings?name={name}")
        if code_s == 200:
            for row in psettings.get("settings", []):
                if "default" in row and row.get("value") != row["default"]:
                    server.json("POST", "/api/lite/plugins/settings",
                                {"name": name, "key": row["key"], "value": row["default"]})

    if force_reload or dev_changed or user_changed:
        code, _, _body = server.json("POST", "/api/lite/plugins/reload", {})
        if code != 200:
            return False

    server.json("POST", "/api/lite/settings/agents", {"without_asking": False})
    server.json("POST", "/api/lite/settings", {"engine_log": True})
    code, _, cur_settings = server.json("GET", "/api/lite/settings")
    if code == 200 and cur_settings.get("models_root") not in (None, str(server.sandbox)):
        server.json("POST", "/api/lite/settings/models-root", {"path": str(server.sandbox)})
    code, _, listing = server.json("GET", "/api/lite/projects")
    if code == 200 and Path(listing["folder"]).resolve() != server.projects_dir.resolve():
        server.json("POST", "/api/lite/projects/folder", {"path": str(server.projects_dir)})
    code, _, llm = server.json("GET", "/api/lite/settings/llm")
    if code == 200:
        tasks = llm.get("tasks") or {}
        ep = llm.get("endpoint") or {}
        at_default = (ep.get("endpoint"), ep.get("endpoint_type"), ep.get("local_llm_evict")) == ("", "llama_cpp", "auto")
        if llm.get("default") != (llm["app_key"] or "off") or not at_default or tasks:
            server.json(
                "POST",
                "/api/lite/settings/llm",
                {
                    "default": (llm["app_key"] or "off"),
                    "endpoint": "",
                    "endpoint_type": "llama_cpp",
                    "local_llm_evict": "auto",
                    "api_key": "",
                    "tasks": {k: "default" for k in tasks},
                },
            )

    if kind:
        server.reset_workspace(kind)
    server.clean_projects()
    server.json("POST", "/api/lite/history/clear", {})
    return True


def stage_mesh_kernels(server: StudioServer, prepare=None) -> None:
    fixture = TESTS / "acceptance/fixtures/probe-mesh-kernels"
    plugin = server.data_dir / "plugins-dev" / fixture.name
    shutil.copytree(fixture, plugin)
    (plugin / "lib").mkdir()
    library = TESTS.parent / "plugins/lowpoly/lib"
    for name in (
        "common.js",
        "removed_layer.js",
        "knife_archive.js",
        "bake_mask.js",
        "sculpt_layers.js",
        "view_colors.js",
        "weight_archive.js",
        "layer_transform.js",
        "texture_atlas.js",
        "wiggle.js",
        "rig_fixes.js",
        "parts_metadata.js",
        "part_transform.js",
        "parts_text.js",
    ):
        shutil.copyfile(library / name, plugin / "lib" / name)
    if prepare is not None:
        prepare(server)


class ModuleServerPool:
    def __init__(
        self,
        root: Path,
        *,
        dev: bool = False,
        prepare=None,
        keep_dev: tuple[str, ...] = (),
        worker_factory=StandInWorker,
        extra_env: dict[str, str] | None = None,
    ):
        self.root = root
        self.dev = dev
        self.prepare = prepare
        self.keep_dev = keep_dev
        self.worker_factory = worker_factory
        self.extra_env = extra_env or {}
        self.seq = 0
        self.server: StudioServer | None = None
        self.worker: StandInWorker | None = None
        self.initial_plugins: dict[str, str] = {}

    def start_fresh(self, *, kind: str | None = None) -> None:
        self.close_current()
        self.seq += 1
        sandbox = self.root / f"s{self.seq}"
        sandbox.mkdir(parents=True, exist_ok=True)
        worker = self.worker_factory()
        extra_env = {"POLYSPRITE_INFER_URL": worker.url, **self.extra_env}
        if self.dev:
            extra_env["POLYSPRITE_DEV"] = "1"
        server = None
        try:
            server = StudioServer(
                sandbox=sandbox,
                build_fixtures=False,
                extra_env=extra_env,
                prepare=self.prepare,
            )
            if self.keep_dev:
                for name in self.keep_dev:
                    code, _, enabled = server.json("POST", "/api/lite/plugins/enable", {"name": name})
                    assert code == 200 and enabled["state"] == "on", enabled
            self.initial_plugins = initial_plugin_states(server)
            if kind:
                server.reset_workspace(kind)
            self.server = server
            self.worker = worker
        except Exception:
            # Nothing else holds this server, and Windows keeps it running after pytest exits.
            if server is not None:
                server.close()
            worker.close()
            raise

    def acquire(self, *, kind: str | None = "character", force_reload: bool = False) -> tuple[StudioServer, StandInWorker]:
        if self.server is None or not reset_pooled_server(
            self.server,
            self.worker,
            self.initial_plugins,
            kind=kind,
            keep_dev=self.keep_dev,
            force_reload=force_reload,
        ):
            self.start_fresh(kind=kind)
        return self.server, self.worker

    def close_current(self) -> None:
        if self.server is not None:
            try:
                self.server.close()
            finally:
                self.server = None
        if self.worker is not None:
            try:
                self.worker.close()
            finally:
                self.worker = None

    def close(self) -> None:
        try:
            self.close_current()
        finally:
            remove_owned_tree(self.root, self.root.parent)


class PoolRegistry:
    """Keep at most `max_live` pooled servers open per worker so port slices never overflow."""

    def __init__(self, root: Path, *, max_live: int = 2):
        self.root = root
        self.max_live = max_live
        self.pools: dict[str, ModuleServerPool] = {}
        self.next_id = 0

    def get(self, key: str, **pool_kwargs) -> ModuleServerPool:
        pool = self.pools.pop(key, None)
        if pool is None:
            while len(self.pools) >= self.max_live:
                _old_key, old_pool = next(iter(self.pools.items()))
                del self.pools[_old_key]
                old_pool.close()
            self.next_id += 1
            pool = ModuleServerPool(self.root / f"p{self.next_id}", **pool_kwargs)
        self.pools[key] = pool
        return pool

    def acquire(self, key: str, *, kind: str | None = "character", force_reload: bool = False, **pool_kwargs) -> tuple[StudioServer, StandInWorker]:
        return self.get(key, **pool_kwargs).acquire(kind=kind, force_reload=force_reload)

    def close(self) -> None:
        try:
            for pool in list(self.pools.values()):
                pool.close()
            self.pools.clear()
        finally:
            remove_owned_tree(self.root, self.root.parent)
