"""WS-41 识别使用的独立划分、原始坐标及有条件的类别读取。"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from utils.io import need, sha
from utils.readers.volleyball_inventory import EXPECTED, TEST
from utils.readers.volleyball_roster import CLASSES, VIDEOS
from ..archive import DATA, EXPERIMENT, ROOT
from ..native import read_clip
from ..roster import checked, register


BATCH = 16
EPOCHS = 65
STREAM_SHAPE = (4, 4, 41, 216, 1)
CONFIG = ROOT / "config/volleyball-weak/mpgcn.yaml"
CONFIG_SHA = "568b48abfa433c43e93cb4634dd9eb796d099185e2a32574142d34e0d069a166"
IMPORT = EXPERIMENT / "workdir/ws-verify-20261226/import"
SPLITS = {"train": ("train", "validation"), "predict": ("test",), "score": ("test",)}


def config():
    need(sha(CONFIG) == CONFIG_SHA, "WS-41 upstream configuration changed")
    return yaml.safe_load(CONFIG.read_bytes())


def sources():
    files = [
        Path(__file__),
        Path(__file__).with_name("training.py"),
        ROOT / "utils/experiment/volleyball_weak/native.py",
        ROOT / "utils/experiment/volleyball_weak/roster.py",
        ROOT / "utils/readers/volleyball_roster.py",
        ROOT / "utils/readers/volleyball_inventory.py",
        ROOT / "models/mpgcn/reader/pose_reassign.py",
        ROOT / "models/mpgcn/dataset/graphs.py",
        ROOT / "models/mpgcn/dataset/utils.py",
        ROOT / "models/mpgcn/dataset/atsr_feeders/volleyball.py",
        ROOT / "models/mpgcn/dataset/atsr_feeders/volleyball_weak.py",
        ROOT / "models/mpgcn/scheduler/lr_schedulers.py",
        *sorted((ROOT / "models/mpgcn/model/MPGCN").glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def authorize(verification, stage, enabled):
    """先检查本阶段独立开关与冻结凭据，再接触任何片段、标签及输出目录。"""
    need(
        enabled is True and stage in SPLITS,
        f"Explicit WS-41 {stage} authorization required",
    )
    need(
        verification is not None and Path(verification).is_file(),
        "Missing WS-41 verification",
    )
    from .protocol import require_frozen

    path = Path(verification)
    stamp = sha(path)
    require_frozen(path, stage)
    need(sha(path) == stamp, "WS-41 verification changed")
    return stamp


def _parse_labels(keys, content):
    """逐视频按片段编号连接八类群体活动，忽略个人动作字段。"""
    labels = {}
    for video, lines in content.items():
        for line in lines.splitlines():
            fields = line.split()
            need(
                len(fields) >= 2 and fields[0].endswith(".jpg"),
                "Invalid Volleyball annotation",
            )
            key = video + "-" + fields[0][:-4]
            label = fields[1].replace("-", "_")
            need(
                key not in labels and label in CLASSES,
                "Duplicate clip or unknown class",
            )
            labels[key] = CLASSES.index(label)
    need(
        len(keys) == len(labels)
        and set(keys) == set(labels)
        and set(labels.values()) == set(range(8)),
        "Incomplete WS-41 annotations",
    )
    return np.array([labels[k] for k in keys], dtype=np.int64)


class Inputs:
    """训练端只读前两组。预测端不提供类别，评分端不提供坐标。"""

    def __init__(self, verification, stage, enabled):
        self.stamp = authorize(verification, stage, enabled)
        self.stage = stage
        groups, self._hashes = register(IMPORT)
        self.keys = {}
        for split in SPLITS[stage]:
            names = tuple(groups[split])
            video_ids = {int(k.split("-")[0]) for k in names}
            need(
                video_ids == (TEST if split == "test" else VIDEOS[split])
                and (len(video_ids), len(names)) == EXPECTED[split]
                and len(set(names)) == len(names),
                "Invalid WS-41 split",
            )
            self.keys[split] = names

    def reader(self, split):
        need(
            self.stage != "score" and split in self.keys,
            "No access to this coordinate split",
        )
        allowed = frozenset(self.keys[split])

        @lru_cache(maxsize=BATCH)
        def get(key):
            need(key in allowed, "Out-of-split WS-41 clip")
            clip = read_clip(DATA, *key.split("-"), hashes=self._hashes)
            xy = np.ascontiguousarray(clip.pose[..., :2], dtype=np.float64)
            xy.flags.writeable = clip.ball.flags.writeable = False
            return xy, clip.ball

        return get

    def labels(self, split):
        need(
            self.stage != "predict" and split in self.keys,
            "No access to this label split",
        )
        keys = self.keys[split]
        videos = {k.split("-")[0] for k in keys}
        lines = {
            v: checked(DATA, f"videos/{v}/annotations.txt", self._hashes).decode(
                "utf-8"
            )
            for v in videos
        }
        return _parse_labels(keys, lines)
