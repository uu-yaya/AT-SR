"""WS-41 云端原件。训练与验证单独部署，预测只增补无活动标签的测试观测。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.experiment.volleyball_weak import freeze, roster
from utils.experiment.volleyball_weak.archive import ROOT, EXPERIMENT, DATA
from utils.experiment.volleyball_weak.runner.model_support import IMPORT
from utils.io import need, read, sha

STAGE = EXPERIMENT / "workdir/ws41-a10-v1/stage"
RAW = DATA.relative_to(ROOT).as_posix()
META = IMPORT.relative_to(ROOT).as_posix()
ARCHIVE = EXPERIMENT / "results/ws-verify-20261226/archive.json"
STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"


def _entries(groups, hashes, splits):
    for split in splits:
        keys = groups[split]
        for key in keys:
            video, anchor = key.split("-")
            for member in roster.frames(video, anchor):
                yield f"{RAW}/{member}", hashes[member]
            ball = f"volleyball_ball_annotation/{video}/{anchor}.txt"
            yield f"{RAW}/{ball}", hashes[ball]
        if split in ("train", "validation"):
            for video in sorted({k.split("-")[0] for k in keys}):
                member = f"videos/{video}/annotations.txt"
                yield f"{RAW}/{member}", hashes[member]


def inventory(base):
    need(
        freeze.check(installed=True)["verification"] == STAMP,
        "Unexpected WS-41 release",
    )
    folder = base / META
    need(folder.resolve() == folder, "Import directory alias")
    for name in ("archive.json", "members.sha256"):
        need(not (folder / name).is_symlink(), "Import file alias")
    groups, hashes = roster.register(folder)
    parts = read(EXPERIMENT / "frozen/split.json")["parts"]
    need(
        {s: freeze.partition(keys) for s, keys in groups.items()} == parts,
        "WS-41 split changed",
    )
    train = dict(_entries(groups, hashes, ("train", "validation")))
    predict = dict(_entries(groups, hashes, ("test",)))
    train[f"{META}/archive.json"] = sha(ARCHIVE)
    train[f"{META}/members.sha256"] = roster.MEMBERS_SHA
    need(
        len(train) == 3493 * 42 + 39 + 2
        and len(predict) == 1337 * 42
        and not train.keys() & predict.keys(),
        "Unexpected split inventory",
    )
    return {"train": train, "predict": predict}


def copy_members(source, dest, files):
    """只读经冻结名册授权的成员。禁止复制整个数据目录、压缩包或外部链接。"""
    folders = set()
    for name, digest in files.items():
        src, out = source / name, dest / name
        if src.parent not in folders:
            need(
                src.parent.resolve() == src.parent
                and src.parent.is_relative_to(source)
                and ".." not in Path(name).parts,
                "Aliased input directory",
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            folders.add(src.parent)
        need(not src.is_symlink() and src.is_file(), f"Invalid input {name}")
        content = src.read_bytes()
        need(hashlib.sha256(content).hexdigest() == digest, f"Changed source {name}")
        with out.open("xb") as fp:
            fp.write(content)


def _walk(path):
    """拒绝软链、特殊文件与访问失败，核验前只列文件名。"""
    need(path.resolve() == path and path.is_dir(), f"Invalid directory {path}")
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _walk(Path(entry.path))
            else:
                need(entry.is_file(follow_symlinks=False), "Non-regular cloud file")
                yield entry.path


def verify(base, files, *, staged=False):
    # 比较白名单后才打开授权文件。未知文件（包含意外的测试标注）不读内容。
    roots = (base,) if staged else (base / "data", base / META)
    actual = {str(Path(p).relative_to(base)) for folder in roots for p in _walk(folder)}
    extra = actual - files.keys()
    missing = files.keys() - actual
    need(
        not extra and not missing,
        f"Unexpected members {sorted(extra)[:2]}, absent {sorted(missing)[:2]}",
    )
    total = 0
    h = hashlib.sha256()
    for name in sorted(files):
        raw = (base / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        need(digest == files[name], f"Cloud data changed {name}")
        total += len(raw)
        h.update(f"{digest}  {name}\n".encode())
    return dict(
        files=len(files),
        bytes=total,
        inventory_sha256=h.hexdigest(),
        verification=STAMP,
        test_labels=False,
    )


def export():
    parts = inventory(ROOT)
    STAGE.mkdir(mode=0o700, parents=True, exist_ok=True)
    for stage, files in parts.items():
        target = STAGE / stage
        need(not target.is_symlink(), "Stage alias")
        if target.exists():
            result = verify(target, files, staged=True)
        else:
            with TemporaryDirectory(dir=STAGE) as temp:
                payload = Path(temp) / stage
                copy_members(ROOT, payload, files)
                result = verify(payload, files, staged=True)
                payload.rename(target)
        print(json.dumps({"stage": stage, **result}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("export")
    check = sub.add_parser("verify")
    check.add_argument("phase", choices=("train", "predict"))
    args = p.parse_args()
    if args.action == "export":
        export()
    else:
        parts = inventory(ROOT)
        files = parts["train"]
        if args.phase == "predict":
            files.update(parts["predict"])
        print(json.dumps({"phase": args.phase, **verify(ROOT, files)}))


if __name__ == "__main__":
    main()
