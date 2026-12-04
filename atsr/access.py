"""Keep scoring-only files out of inference. Install once in a prediction worker."""
import os
from pathlib import Path
import sys


def install_blind_guard(*protected):
    denied = tuple(Path(p).resolve() for p in protected)
    def check(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if (any(path.is_relative_to(root) for root in denied) or
                any(part in {"evaluation_only", "scores"} for part in path.parts) or
                path.name.endswith(("_label.pkl", "_labels.npy")) or
                path.name in {"annotations.txt", "true_labels.npy", "scored_roster.csv"}):
            raise PermissionError(f"无标签预测不能读取评分专用文件 {path}")
    sys.addaudithook(check)
