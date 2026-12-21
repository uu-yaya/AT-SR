"""Volleyball 的表 21 分区登记。这里只解析内存中的元数据，不访问原包。"""

from utils.io import need
from .volleyball_inventory import SAMPLE, TEST, VALIDATION

CLASSES = (
    "r_set",
    "l_set",
    "r_spike",
    "l_spike",
    "r_pass",
    "l_pass",
    "r_winpoint",
    "l_winpoint",
)
VIDEOS = {"train": set(range(55)) - TEST - VALIDATION, "validation": VALIDATION}


def classes(names):
    need(tuple(names) == CLASSES, "Group activity class order mismatch")


def activity(split, video, anchor, line):
    """按已限定的成员键解析单行群体活动，后面的个人动作不参与。"""
    need(
        split in VIDEOS
        and type(video) is int
        and video in VIDEOS[split]
        and type(anchor) is int,
        "Unauthorized label key",
    )
    parts = line.split()
    need(
        len(line.splitlines()) == 1 and len(parts) >= 2 and parts[0] == f"{anchor}.jpg",
        f"{video}-{anchor}: label key mismatch",
    )
    label = parts[1].replace("-", "_")
    need(label in CLASSES, f"{video}-{anchor}: invalid group activity")
    return CLASSES.index(label)


def index(split, records, labels, videos):
    need(
        split in VIDEOS and videos and videos <= VIDEOS[split],
        f"{split}: unauthorized videos",
    )
    need(set(labels) == set(map(str, videos)), f"{split}: annotation video set differs")
    found = {}
    for item in records:
        name = item["sample"]
        need(SAMPLE.fullmatch(name), f"Invalid key {name}")
        v, a = map(int, name.split("-"))
        need(
            v in videos
            and item["split"] == split
            and item["video"] == v
            and type(item["video"]) is int
            and name not in found,
            f"{split}/{name}: duplicate or wrong video/split",
        )
        need(
            item["label_key"] == name
            and item["frames"] == list(range(a - 10, a + 10))
            and all(type(f) is int for f in item["frames"]),
            f"{name}: frame or annotation mismatch",
        )
        need(
            item["complete"] is True
            and not item["errors"]
            and item["ready"] == dict(human=True, ball=True, labels=True, paired=True)
            and item["alignment"] == dict(human=True, ball=True),
            f"{name}: incomplete source",
        )
        paths = dict(
            human=f"joints/{v}/{a}.pickle",
            ball=f"volleyball_ball_annotation/{v}/{a}.txt",
            labels=f"videos/{v}/annotations.txt",
        )
        need(
            set(item["sources"]) == {"human", "ball"},
            f"{name}: unexpected source fields",
        )
        hashes = {}
        for role, entry in dict(**item["sources"], labels=labels[str(v)]).items():
            h = entry["sha256"]
            need(
                entry["path"] == paths[role]
                and entry["status"] == "read"
                and h == entry["expected"]
                and isinstance(h, str)
                and len(h) == 64
                and all(c in "0123456789abcdef" for c in h),
                f"{name}: {role} registration mismatch",
            )
            hashes[role] = h
        found[name] = dict(split=split, video=v, anchor=a, hashes=hashes)
    need(
        {r["video"] for r in found.values()} == videos,
        f"{split}: video roster incomplete",
    )
    return sorted(found.values(), key=lambda r: (r["video"], r["anchor"]))


def compare(expected, received):
    """跨阶段检查成员及来源，报告首个不同组件。"""
    need(
        len(expected) == len(received),
        f"Roster size {len(received)}, expected {len(expected)}",
    )
    for i, (a, b) in enumerate(zip(expected, received, strict=True)):
        fields = ("split", "video", "anchor", "hashes")
        need(set(a) == set(b) == set(fields), f"Member {i}: unexpected fields")
        for key in fields:
            need(
                type(a[key]) is type(b[key]) and a[key] == b[key],
                f"Member {i} {a['video']}-{a['anchor']}: changed {key}",
            )
