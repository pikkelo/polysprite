"""Real Studio Kernel hosts for the app acceptance tests."""
import base64
import os
from pathlib import Path
import sys

import pytest

ACC_DIR = Path(__file__).resolve().parent
TESTS = ACC_DIR.parent
for p in (str(ACC_DIR), str(TESTS / "parity"), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import checkout_env  # noqa: E402
from pool_helpers import PoolRegistry, stage_mesh_kernels  # noqa: E402
from sandbox_cleanup import remove_owned_tree  # noqa: E402
from stand_in_worker import StandInWorker  # noqa: E402
from test_backend_contracts import StudioServer  # noqa: E402

SANDBOX = pytest.StashKey[Path]()
PASSED = pytest.StashKey[bool]()


_SLOW_FILE_PRIORITY = {
    "test_paint_bake.py": 0,
    "test_mesh_save_edits.py": 1,
    "test_modular_outfits.py": 2,
    "test_texture_refine_density.py": 3,
    "test_edit_workflows.py": 4,
    "test_gallery_domain.py": 5,
    "test_learned_rig.py": 6,
    "test_kernels_rig.py": 7,
}


def pytest_configure(config):
    if config.getoption("collectonly"):
        return
    # xdist starts its workers after this, so they inherit the slot.
    slot = checkout_env.test_slot(config.getoption("numprocesses", None) or 1, "[acceptance]")
    with config.pluginmanager.getplugin("capturemanager").global_and_fixture_disabled():
        slot.__enter__()
    config.add_cleanup(lambda: slot.__exit__(None, None, None))


def pytest_collection_modifyitems(items):
    # Interleave the heaviest CPU-bake/redecimate tests round-robin across 8 slices so xdist
    # workers each get an even share at the start instead of piling onto one worker.
    buckets = [[] for _ in range(8)]
    slow, fast = [], []
    for item in items:
        name = Path(str(item.fspath)).name
        if name in _SLOW_FILE_PRIORITY:
            slow.append((_SLOW_FILE_PRIORITY[name], name, item))
        else:
            fast.append(item)
    slow.sort(key=lambda row: (row[0], row[1]))
    for idx, (_prio, _name, item) in enumerate(slow):
        buckets[idx % len(buckets)].append(item)
    for idx, item in enumerate(fast):
        buckets[idx % len(buckets)].append(item)
    items[:] = [item for bucket in buckets for item in bucket]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call":
        item.stash[PASSED] = report.passed
    if report.when == "teardown" and report.passed and item.stash.get(PASSED, False):
        sandbox = item.stash.get(SANDBOX, None)
        if sandbox is not None:
            remove_owned_tree(sandbox, sandbox.parent)
    return report


def _restore_env(saved):
    for key, val in saved.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


def _worker_port_slice(port_range: str) -> str | None:
    wid = os.environ.get("PYTEST_XDIST_WORKER", "")
    wcount = os.environ.get("PYTEST_XDIST_WORKER_COUNT", "")
    if not (wid.startswith("gw") and wcount.isdigit()):
        return None
    try:
        idx = int(wid[2:])
        total = max(1, int(wcount))
        lo_s, hi_s = port_range.split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
    except ValueError:
        return None
    span = hi - lo + 1
    if span < total * 2:
        return None
    step = span // total
    w_lo = lo + idx * step
    w_hi = hi if idx == total - 1 else (w_lo + step - 1)
    return f"{w_lo}-{w_hi}"


@pytest.fixture(scope="session", autouse=True)
def _acceptance_env(tmp_path_factory, request):
    env_dir = tmp_path_factory.mktemp("acc_env")
    no_driver = str(env_dir / "no-vulkan-driver.json")
    updates = {
        "CUDA_VISIBLE_DEVICES": "-1",
        "VK_ICD_FILENAMES": no_driver,
        "VK_DRIVER_FILES": no_driver,
        "VK_LOADER_DRIVERS_DISABLE": "*",
        "HF_HUB_OFFLINE": "1",
        **checkout_env.NO_GPU_MACHINE,
    }
    raw_range = os.environ.get("POLYSPRITE_TEST_PORT_RANGE", "8100-8299")
    sliced = _worker_port_slice(raw_range)
    if sliced:
        updates["POLYSPRITE_TEST_PORT_RANGE"] = sliced
    elif "POLYSPRITE_TEST_PORT_RANGE" not in os.environ:
        updates["POLYSPRITE_TEST_PORT_RANGE"] = raw_range
    saved = {k: os.environ.get(k) for k in updates}
    os.environ.update(updates)
    request.addfinalizer(lambda: (_restore_env(saved), remove_owned_tree(env_dir, env_dir.parent)))


@pytest.fixture
def host(tmp_path, tmp_path_factory, request):
    request.node.stash[SANDBOX] = tmp_path
    base = tmp_path_factory.getbasetemp().resolve()

    def start(*, prepare=None, worker=None, sandbox=None, **options):
        sandbox = sandbox or tmp_path
        if not sandbox.resolve().is_relative_to(base):
            raise ValueError("Acceptance hosts require a sandbox inside their own pytest case")
        worker = worker or StandInWorker()
        request.addfinalizer(worker.close)
        env = {"POLYSPRITE_INFER_URL": worker.url, **options.pop("extra_env", {})}
        server = StudioServer(sandbox=sandbox, build_fixtures=False, extra_env=env, prepare=prepare, **options)
        request.addfinalizer(server.close)
        return server

    return start


@pytest.fixture(scope="session")
def _server_registry(tmp_path_factory, request):
    reg = PoolRegistry(tmp_path_factory.mktemp("p"), max_live=2)
    request.addfinalizer(reg.close)
    return reg


@pytest.fixture
def studio(_server_registry):
    server, _worker = _server_registry.acquire("studio", kind="character")
    return server


@pytest.fixture
def start_mesh_kernel_host(host):
    def start(*, worker=None, prepare=None):
        server = host(
            sandbox=None,
            worker=worker,
            prepare=lambda srv: stage_mesh_kernels(srv, prepare),
            extra_env={"POLYSPRITE_DEV": "1"},
        )
        code, _, enabled = server.json("POST", "/api/lite/plugins/enable", {"name": "probe-mesh-kernels"})
        assert code == 200 and enabled["state"] == "on", enabled
        return server

    return start


@pytest.fixture
def mesh_kernel_host(_server_registry):
    server, _worker = _server_registry.acquire(
        "mesh_kernels",
        kind="character",
        dev=True,
        prepare=stage_mesh_kernels,
        keep_dev=("probe-mesh-kernels",),
    )
    return server


@pytest.fixture
def mesh_kernels(mesh_kernel_host):
    def invoke(operation, mesh, **options):
        code, _, result = mesh_kernel_host.json(
            "POST",
            f"/api/plugins/probe-mesh-kernels/{operation}",
            {"mesh": base64.b64encode(mesh).decode(), **options},
        )
        assert code == 200, result
        return result

    return invoke
