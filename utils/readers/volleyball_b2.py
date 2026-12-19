"""核对冻结涉及的人体文件集合。不访问球、活动标签或其他划分的坐标。"""

from pathlib import Path
from .volleyball_inventory import SAMPLE, difference


def check_inventory(source, split):
    roster = source.registry["roster"]
    videos: dict[int, str] = {}
    for part, names in roster.items():
        for name in names:
            match = SAMPLE.fullmatch(name)
            if match is None:
                raise ValueError(f"Invalid registered sample {name}")
            video = int(match[1])
            if videos.setdefault(video, part) != part:
                raise ValueError(f"Source video overlap at {video}")
    expected = set(roster[split])
    assigned = {str(video) for video, part in videos.items() if part == split}
    paths = [
        f"{v}-{p.stem}"
        for v in sorted(assigned)
        for p in (source.root / "joints" / v).glob("*.pickle")
    ]
    declared = [
        f"{p.parent.name}-{p.stem}"
        for name in source.registry["hashes"]
        if (p := Path(name)).parts[0] == "joints" and p.parent.name in assigned
    ]
    for kind, members in [
        ("roster", roster[split]),
        ("human", paths),
        ("human_registry", declared),
    ]:
        if delta := difference(expected, members):
            raise ValueError(f"B2 {split}.{kind}: {delta}")
