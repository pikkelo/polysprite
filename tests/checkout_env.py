"""The checkout the tests come from, the runtimes it runs on, and a check that a studio serves it.

Shared by the browser runner and harness (tests/e2e), the HTTP runner and its StudioServer (tests/parity)
and scripts/run_affected_tests.py, so a single run sets itself up the way scripts/run_tests.py does for the
gate. Nothing here compiles.
"""

import atexit
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
_done = set()


# What a test server sees as its machine: no Steam Deck defaults and the largest memory mode, whatever GPU
# this computer has (Linux reads VRAM from sysfs, and the Deck changes image sizes and presets). Tests that
# care set these themselves.
NO_GPU_MACHINE = {"POLYSPRITE_STEAM_DECK": "0", "POLYSPRITE_GPU_MEMORY_TIER": "24"}


def _scripts():
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))


def prepare_environment():
    """Fill os.environ the way scripts/run_tests.py does, keeping most of what is already set: this checkout as
    POLYSPRITE_ROOT, main's ORT and test venv, always CPU only, and TEMP/TMP in a folder under <main>/.work/tmp
    (removed at exit). An explicit POLYSPRITE_ROOT is kept, so check_root can refuse a root that isn't
    this checkout. Once per process."""
    if "env" in _done:
        return
    _done.add("env")
    _scripts()
    import run_tests
    supplied = dict(os.environ)
    main, env = run_tests.prepare_environment(ROOT, supplied)
    env["POLYSPRITE_ROOT"] = supplied.get("POLYSPRITE_ROOT") or str(ROOT)
    scratch = main / ".work" / "tmp"
    if not Path(env.get("TEMP") or tempfile.gettempdir()).resolve().is_relative_to(scratch.resolve()):
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="tests-", dir=scratch)
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        env.update(TEMP=tmp, TMP=tmp)
        tempfile.tempdir = tmp
    # On Windows, assigning an inherited empty value deletes it from child processes.
    # Git configuration can legitimately include an empty GIT_CONFIG_VALUE_n.
    os.environ.update({key: value for key, value in env.items() if supplied.get(key) != value})


def test_slot(workers, label):
    """The machine's test slot for a run with this many workers (scripts/machine_slots.py)."""
    _scripts()
    import machine_slots
    from native_artifacts import main_checkout
    return machine_slots.test_slot(main_checkout(ROOT), workers, lambda message: print(f"{label} {message}", flush=True))


def find_host():
    """The verified polysprite.exe for this checkout (POLYSPRITE_RUST_EXE is authoritative)."""
    _scripts()
    from native_artifacts import resolve_host
    return resolve_host(ROOT, os.environ)


def check_root(base):
    """Raise unless the studio at `base` serves this checkout's ui/ and plugins/: tests would otherwise pass or
    fail on code they don't come from. The host answers the licenses folder, <app root>/LICENSES, without
    opening it when POLYSPRITE_NO_OPEN is set (every test server sets it)."""
    request = urllib.request.Request(base + "/api/open-folder", data=json.dumps({"which": "licenses"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            folder = json.loads(r.read().decode("utf-8")).get("folder")
            status = r.status
    except urllib.error.HTTPError as e:
        folder, status = None, e.code
    except (urllib.error.URLError, OSError, ValueError) as e:
        folder, status = None, str(e)
    served = os.path.dirname(os.path.realpath(folder)) if folder else None
    if served is None or os.path.normcase(served) != os.path.normcase(os.path.realpath(ROOT)):
        raise RuntimeError(f"the engine serves {served or f'an unknown app folder ({status})'}, but these tests "
                           f"come from {ROOT}. Unset POLYSPRITE_ROOT or set it to this checkout.")
