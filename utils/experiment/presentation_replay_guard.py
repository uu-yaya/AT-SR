"""离线联合重放的运行检查。记录 Python 路径上的被阻止请求，不声称系统级隔离。"""

from contextlib import contextmanager, ExitStack
from pathlib import Path
import os
import sys
from unittest.mock import patch

from utils.io import need

_ACTIVE = None
_INSTALLED = False
WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
CATEGORIES = (
    "model_load",
    "forward",
    "training",
    "repair",
    "prediction",
    "upstream_score",
    "outside_write",
    "network",
    "external_process",
)


def audit(event, args):
    current = _ACTIVE
    if current is None:
        return
    if event == "open" and isinstance(args[0], (str, bytes)):
        if args[2] & WRITES:
            current.check_path(args[0])
        else:
            current.reads += 1
    elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime", "os.truncate"):
        current.check_path(args[0])
    elif event in ("os.rename", "os.link", "os.symlink"):
        current.check_path(args[0])
        current.check_path(args[1])
    elif event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        current.stop("network", event)
    elif event.startswith(
        ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn")
    ):
        current.stop("external_process", event)


class Guard:
    def __init__(self, out):
        self.out = out.resolve()
        self.reads = 0
        self.attempts = dict.fromkeys(CATEGORIES, 0)
        self.items = 0

    def stop(self, category, where):
        self.attempts[category] += 1
        raise RuntimeError(f"联合重放拒绝 {category} {where}")

    def check_path(self, path):
        if isinstance(path, (str, bytes)) and not Path(os.fsdecode(path)).resolve().is_relative_to(
            self.out
        ):
            self.stop("outside_write", path)

    def find_spec(self, fullname, *args):
        if fullname.startswith(("utils.experiment.predict.", "models.mpgcn", "mpgcn.")):
            self.stop("prediction", fullname)
        if fullname.startswith("utils.experiment.scoring."):
            leaf = fullname.rsplit(".", 1)[-1]
            if not leaf.startswith("presentation") and leaf != "recognition":
                self.stop("upstream_score", fullname)

    def report(self):
        return dict(
            item_requests=self.items,
            python_read_opens=self.reads,
            blocked=self.attempts,
            scope="Python export and cross-check calls only",
            outside_writes_permitted=False,
        )


@contextmanager
def guarded(out):
    import torch
    import atsr.pipeline

    global _INSTALLED, _ACTIVE
    need(_ACTIVE is None, "不支持重入重放")
    guard = Guard(out)
    if not _INSTALLED:
        sys.addaudithook(audit)
        _INSTALLED = True
    with ExitStack() as stack:
        for obj, name, category in (
            (torch, "load", "model_load"),
            (torch.jit, "load", "model_load"),
            (torch.nn.Module, "_call_impl", "forward"),
            (torch.nn.Module, "train", "training"),
            (atsr, "repair_window", "repair"),
            (atsr.pipeline, "repair_window", "repair"),
            (atsr, "recognition_features", "repair"),
            (atsr.pipeline, "recognition_features", "repair"),
        ):

            def deny(*args, category=category, name=name, **kwargs):
                guard.stop(category, name)

            stack.enter_context(patch.object(obj, name, deny))
        stack.enter_context(patch.object(sys, "dont_write_bytecode", True))
        sys.meta_path.insert(0, guard)
        _ACTIVE = guard
        try:
            yield guard
        finally:
            _ACTIVE = None
            sys.meta_path.remove(guard)
