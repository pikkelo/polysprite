"""Allocate loopback test services without using the desktop port."""
import os
from pathlib import Path
import socket
import tempfile
import threading

DESKTOP_PORT = 7865
PLATFORM_TEST_PORTS = range(7960, 8000)
_THREAD_LOCK = threading.Lock()


def _lock_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        work = parent / ".work"
        if work.is_dir():
            tmp = work / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            return tmp
    return Path(tempfile.gettempdir())


def _next_offset(span: int) -> int:
    if span <= 1:
        return 0
    cursor_path = _lock_dir() / "polysprite_port_cursor.txt"
    with _THREAD_LOCK:
        try:
            with open(cursor_path, "a+b") as f:
                if os.name == "nt":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    f.seek(0)
                    raw = f.read().decode("ascii", "ignore").strip()
                    idx = int(raw) if raw.isdigit() else 0
                    f.seek(0)
                    f.truncate()
                    f.write(str((idx + 1) % span).encode("ascii"))
                    f.flush()
                    return idx % span
                finally:
                    if os.name == "nt":
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError:
            return os.getpid() % span


def _exclusive(sock: socket.socket) -> None:
    flag = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
    if flag is not None:
        sock.setsockopt(socket.SOL_SOCKET, flag, 1)


def candidate_ports():
    configured = os.environ.get("POLYSPRITE_TEST_PORT_RANGE")
    if not configured:
        return (0,) * 50
    ports = list(parse_port_range(configured))
    offset = _next_offset(len(ports))
    return ports[offset:] + ports[:offset]


def parse_port_range(configured):
    start, separator, stop = configured.partition("-")
    if not separator or not start.isdecimal() or not stop.isdecimal():
        raise ValueError("POLYSPRITE_TEST_PORT_RANGE must be an inclusive start-end range")
    first, last = int(start), int(stop)
    if not 1 <= first <= last <= 65535 or first <= DESKTOP_PORT <= last:
        raise ValueError("Invalid test TCP port range or overlap with the live desktop port")
    return range(first, last + 1)


def allowed_port(port, candidate):
    return port != DESKTOP_PORT and (candidate != 0 or port not in PLATFORM_TEST_PORTS)


def free_port():
    for candidate in candidate_ports():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            _exclusive(probe)
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            port = probe.getsockname()[1]
        if allowed_port(port, candidate):
            return port
    raise RuntimeError("No free TCP port in the test allocation")


def make_sandbox(prefix):
    scratch = os.environ.get("POLYSPRITE_TEST_SCRATCH")
    return Path(tempfile.mkdtemp(prefix=prefix, dir=scratch))
