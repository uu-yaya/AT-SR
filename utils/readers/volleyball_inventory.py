"""研究划分与原包的绑定。只核对标注的关联键，不向预测端交付标签。"""

from collections import Counter
from importlib.resources import files
import json
from pathlib import Path
import re

from atsr.recognizers.profiles import artifact, verify
from utils.io import read, sha

VERSION = "volleyball-raw-v1"
VALIDATION = {2, 3, 6, 30, 32, 40, 52, 54}
TEST = {4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47}
EXPECTED = {"train": (31, 2720), "validation": (8, 773), "test": (16, 1337)}
SAMPLE = re.compile(r"(0|[1-9][0-9]*)-(0|[1-9][0-9]*)")


def registration(cfg, root, directory, options):
    if "fixture" in options:
        data = read(directory / options["fixture"])
        if data["reader"] != VERSION or not data["version"]:
            raise ValueError("Unrecognized fixture or reader version")
        return (directory / data["raw_root"]).resolve(), data, True
    inventory = root / "docs/migration/volleyball-sha256.json"
    verify(inventory, "61adef344ca08dc286615b13148109aa0d1b8daa1e74b2066591d48213b8fc10")
    clips = json.loads(files("utils.readers").joinpath("volleyball_clips.json").read_bytes())
    videos = cfg["splits"]
    if (
        sorted(videos["official_test"]) != sorted(TEST)
        or sorted(videos["official_train"]) != sorted(set(range(55)) - TEST)
        or set(clips) != set(map(str, range(55)))
    ):
        raise ValueError("Official video membership differs")
    roster = {
        key: [f"{v}-{a}" for v in sorted(group) for a in sorted(clips[str(v)])]
        for key, group in [
            ("train", set(range(55)) - TEST - VALIDATION),
            ("validation", VALIDATION),
            ("test", TEST),
        ]
    }
    return (
        artifact(root, cfg, "raw_root"),
        dict(version=sha(inventory), reader=VERSION, roster=roster, hashes=read(inventory)),
        False,
    )


def file_status(root: Path, name: str, hashes: dict):
    path = root / name
    target = hashes.get(name)
    record = dict(path=name, expected=target, status="unread")
    try:
        if not path.resolve().is_relative_to(root):
            raise ValueError("external source")
        actual = sha(path)
        record.update(sha256=actual, status="read" if actual == target else "changed")
    except FileNotFoundError:
        record.update(status="missing")
    except (OSError, ValueError, RuntimeError) as exc:
        record.update(status="failed", error=str(exc))
    return record


def difference(expected, members):
    counts = Counter(members)
    result = dict(
        duplicate=sorted(k for k, n in counts.items() if n > 1),
        missing=sorted(expected - counts.keys()),
        extra=sorted(counts.keys() - expected),
    )
    return {k: v for k, v in result.items() if v}


def inventory(root, registry, splits, synthetic, classes):
    roster = registry["roster"]
    if not splits or len(set(splits)) != len(splits) or not set(splits) <= roster.keys():
        raise ValueError("Expected unique registered splits")
    videos = {}
    for split, names in roster.items():
        if not names or any(not SAMPLE.fullmatch(n) for n in names):
            raise ValueError("Expected canonical nonempty video-anchor roster")
        videos[split] = {int(n.split("-")[0]) for n in names}
    assigned = set(map(str, set().union(*videos.values())))
    unassigned = {}
    for key, folder, pattern in [
        ("human", "joints", "*/*.pickle"),
        ("ball", "volleyball_ball_annotation", "*/*.txt"),
        ("labels", "videos", "*/annotations.txt"),
    ]:
        extras = sorted(
            f"{p.parent.name}-{p.stem}"
            for p in (root / folder).glob(pattern)
            if p.parent.name not in assigned
        )
        if extras:
            unassigned[key] = extras
    issues, label_files = {}, {}
    hashes = registry["hashes"]
    for split in splits:
        expected = set(roster[split])
        group = videos[split]
        problems = difference(expected, roster[split])
        overlap = group & set().union(*(v for k, v in videos.items() if k != split))
        if overlap:
            problems["cross_video"] = sorted(overlap)
        if not synthetic and (len(group), len(expected)) != EXPECTED[split]:
            problems["size"] = list(EXPECTED[split])
        keys = set(map(str, group))
        for role, folder, suffix in [
            ("human", "joints", ".pickle"),
            ("ball", "volleyball_ball_annotation", ".txt"),
        ]:
            actual = [f"{v}-{p.stem}" for v in group for p in (root / folder / str(v)).glob("*" + suffix)]
            declared = [
                f"{p.parent.name}-{p.stem}"
                for name in hashes
                if (p := Path(name)).parts[0] == folder and p.parent.name in keys
            ]
            for key, members in [(role, actual), (role + "_registry", declared)]:
                if delta := difference(expected, members):
                    problems[key] = delta
        labels = []
        for v in sorted(group):
            path = f"videos/{v}/annotations.txt"
            source = file_status(root, path, hashes)
            label_files[str(v)] = source
            if source["status"] != "read":
                problems.setdefault("label_sources", []).append(v)
            try:
                if source["status"] in ("failed", "missing"):
                    continue
                for row, line in enumerate((root / path).read_text().splitlines(), 1):
                    parts = line.split()
                    if (
                        len(parts) < 2
                        or not re.fullmatch("[0-9]+[.]jpg", parts[0])
                        or parts[1].replace("-", "_") not in classes
                    ):
                        problems.setdefault("label_rows", []).append([v, row])
                        continue
                    labels.append(f"{v}-{parts[0][:-4]}")
            except (OSError, UnicodeError) as exc:
                source.update(status="failed", error=str(exc))
                problems.setdefault("label_sources", []).append(v)
        if delta := difference(expected, labels):
            problems["labels"] = delta
        issues[split] = problems
    return issues, label_files, unassigned
