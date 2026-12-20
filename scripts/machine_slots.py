"""Machine-wide slots: at most N jobs of one kind run at once across every checkout of this repository.

Builds and parallel test runs share one machine; past N they slow each other down instead of finishing sooner,
and tests time out without a bug. They also run below normal priority, so the desktop stays usable.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import sys
import time

HELD = "POLYSPRITE_TEST_SLOT_HELD"  # set for the suites a run starts while it holds the slot


def try_lock(handle):
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def lower_priority():
    """Below normal priority for this process and every process it starts."""
    if os.name == "nt":
        import ctypes
        below_normal = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), below_normal)  # -1: this process
    else:
        os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))


def _holders(folder):
    found = []
    for path in sorted(folder.glob("*.holder")):
        with contextlib.suppress(OSError):
            found.append(path.read_text(encoding="utf-8"))
    return "; ".join(found) or "another run"


@contextlib.contextmanager
def slot(folder: Path, count_variable: str, log, default=2):
    """The number of a free slot under `folder`, held until the block ends. `count_variable` names the
    environment variable with the number of slots. The lock belongs to the process, so a job that dies
    frees its slot."""
    lower_priority()
    slots = int(os.environ.get(count_variable) or default)
    if slots < 1:
        raise SystemExit(f"{count_variable} must be 1 or more.")
    folder.mkdir(parents=True, exist_ok=True)
    handles = []
    for n in range(1, slots + 1):
        handle = (folder / f"{n}.lock").open("a+b")
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handles.append(handle)
    try:
        announced = False
        while True:
            free = next((n for n, handle in enumerate(handles, 1) if try_lock(handle)), None)
            if free:
                break
            if not announced:
                log(f"waiting for {_holders(folder)} to finish ({count_variable}={slots})")
                announced = True
            time.sleep(2)
        holder = folder / f"{free}.holder"
        command = " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])[:120]
        holder.write_text(f"{Path.cwd().name}: {command} (since {time.strftime('%H:%M')})", encoding="utf-8")
        try:
            yield free
        finally:
            with contextlib.suppress(OSError):
                holder.unlink()
    finally:
        for handle in handles:
            handle.close()


@contextlib.contextmanager
def test_slot(main: Path, workers: int, log, env=os.environ):
    """Holds the machine's test slot for a run with more than one worker. A single-worker run doesn't wait,
    and neither does a suite started by a run that holds the slot (`env` is what that run gives its suites)."""
    lower_priority()
    if workers < 2 or env.get(HELD):
        yield
        return
    with slot(main / ".work/cache/test-slots", "POLYSPRITE_TEST_SLOTS", log, default=1):
        env[HELD] = "1"
        try:
            yield
        finally:
            del env[HELD]
