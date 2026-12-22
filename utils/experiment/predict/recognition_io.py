"""合成预测的进程级 I/O 范围。读件仍使用原有只读检查，写件仅允许当前目标。"""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from threading import Lock
from utils.io import need
from . import recognition_guard

_serial = Lock()
_active = False
_reading = False
_current: Path | None = None
_errors: list[str] = []


def _audit(event, args):
    if not _active:
        return
    if event == "open":
        if isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).absolute()
            if _current is not None and p == _current and not p.is_symlink():
                return
            # 已进入单次读件范围。旧钩子仍负责对照只读许可与实际打开标志。
            if _reading:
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
    _errors.append(event)
    raise PermissionError(f"Blind Verify denied {event}")


sys.addaudithook(_audit)


@contextmanager
def session():
    global _active
    need(
        _serial.acquire(blocking=False),
        "Separate processes required for concurrent inference",
    )
    try:
        _errors.clear()
        _active = True
        yield
    finally:
        _active = False
        blocked = bool(_errors)
        _serial.release()
        if blocked:
            raise PermissionError("Blind Verify denied access during prediction")


@contextmanager
def restricted(*paths):
    global _reading
    with recognition_guard.restricted(*paths):
        try:
            _reading = True
            yield
        finally:
            _reading = False


@contextmanager
def output(path):
    global _current
    path = path.absolute()
    need(
        _active
        and not _reading
        and _current is None
        and path.resolve() == path
        and not path.exists(),
        "Expected fresh output file in prediction scope",
    )
    try:
        if _errors:
            raise PermissionError("Earlier I/O violation")
        _current = path
        yield
    finally:
        _current = None
        if _errors:
            raise PermissionError("Blind Verify denied access during publication")
