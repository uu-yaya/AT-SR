"""单进程 Verify 的 Python 审计。工作线程共用同一只读范围。"""

from contextlib import contextmanager
from threading import Lock
import os
from pathlib import Path
import sys

from utils.io import need

_lock = Lock()
_active: tuple[frozenset[Path], list[str]] | None = None


def _audit(event, args):
    scope = _active
    if scope is None:
        return
    allowed, blocked = scope
    if event == "open":
        if (
            isinstance(args[0], (str, bytes, os.PathLike))
            and Path(os.fsdecode(args[0])).absolute() in allowed
            and not (
                args[2]
                & (os.O_CREAT | os.O_TRUNC | os.O_RDWR | os.O_WRONLY | os.O_APPEND)
            )
        ):
            return
    elif event not in {
        "os.listdir",
        "os.scandir",
        "os.system",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.posix_spawn",
        "subprocess.Popen",
        "sys.settrace",
        "sys._current_frames",
        "socket.connect",
        "socket.sendto",
        "os.spawn",
        "pty.spawn",
        "builtins.breakpoint",
    }:
        return
    blocked.append(event)
    raise PermissionError(f"Blind Verify denied {event}")


sys.addaudithook(_audit)


@contextmanager
def restricted(*paths):
    global _active
    need(
        _lock.acquire(blocking=False),
        "Concurrent blind jobs require independent processes",
    )
    violations: list[str] = []
    try:
        allowed = frozenset(p.absolute() for p in paths)
        need(all(p.resolve() == p for p in allowed), "Unexpected observable location")
        _active = (allowed, violations)
        yield
    finally:
        _active = None
        _lock.release()
        if violations:
            raise PermissionError(f"Blind Verify denied {violations[0]}")
