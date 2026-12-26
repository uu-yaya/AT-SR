"""依据正式排球名册核实弱监督包的片段、帧清单和排球轨迹。全程不取活动标签。"""

from hashlib import sha256
from pathlib import Path

from utils.io import need, read, sha
from utils.readers.volleyball_inventory import EXPECTED, TEST, VALIDATION
from utils.readers.volleyball_roster import VIDEOS
from .archive import ROOT

CLIPS = ROOT / "utils/readers/volleyball_clips.json"
FS_HASHES = ROOT / "docs/migration/volleyball-sha256.json"
REFERENCE = ROOT / "data/volleyball"
ARCHIVE_SHA = "e22c7537348dc0fd541e7f0c9978d579d43187859d1b284c0c2983be0ebe3aac"
MEMBERS_SHA = "5bad6194d2601750c15560e1e9ba3821ece5793308d5ac827ff438dbd869215f"


def roster():
    need(
        sha(CLIPS)
        == "d3928ab0fa7b075dc08589248148a8a412ed79af6a13a98eed633384823100c4",
        "Registered Volleyball clips have changed",
    )
    clips = read(CLIPS)
    videos = {**VIDEOS, "test": TEST}
    need(
        not (VALIDATION & TEST) and set(clips) == set(map(str, range(55))), "Bad split"
    )
    result = {}
    seen = set()
    for split, group in videos.items():
        keys = [f"{v}-{a}" for v in sorted(group) for a in sorted(clips[str(v)])]
        need(
            (len(group), len(keys)) == EXPECTED[split]
            and len(set(keys)) == len(keys)
            and not seen.intersection(keys),
            f"Unexpected {split} partition",
        )
        result[split] = keys
        seen.update(keys)
    return result


def reference():
    need(
        sha(FS_HASHES)
        == "61adef344ca08dc286615b13148109aa0d1b8daa1e74b2066591d48213b8fc10",
        "Volleyball reference manifest changed",
    )
    return read(FS_HASHES)


def frames(video, anchor):
    return [f"joints/{video}/{anchor}/{i:06d}" for i in range(41)]


def validate_members(groups, members, ref):
    """仅比较文件名和字节摘要，不依赖两种姿态的槽位顺序。"""
    unused = set(members)
    for keys in groups.values():
        for key in keys:
            v, a = key.split("-")
            ball = f"volleyball_ball_annotation/{v}/{a}.txt"
            need(ball in unused and members[ball] == ref[ball], f"{key}: changed ball")
            unused.remove(ball)
            for name in frames(v, a):
                need(name in unused, f"{key}: missing or duplicate frame {name}")
                unused.remove(name)
    for video in {k.split("-")[0] for keys in groups.values() for k in keys}:
        name = f"videos/{video}/annotations.txt"
        need(
            name in unused and members[name] == ref[name], f"Metadata mismatch: {name}"
        )
        unused.remove(name)
    need(
        unused == {"README.txt", "volleyball_ball_annotation/README.txt"},
        f"Unexpected inventory: {sorted(unused)[:3]}",
    )


def register(import_dir: Path):
    receipt = read(import_dir / "archive.json")
    manifest = import_dir / "members.sha256"
    need(
        receipt["archive_sha256"] == ARCHIVE_SHA
        and receipt["crc_and_readback"]
        and sha(manifest) == receipt["members_sha256"] == MEMBERS_SHA,
        "Unexpected distribution or archive receipt",
    )
    members = {}
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            digest, name = line.rstrip("\n").split("  ", 1)
            members[name] = digest
    groups = roster()
    validate_members(groups, members, reference())
    return groups, members


def checked(root, name, hashes):
    path = root / name
    need(
        not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
        f"Unexpected input alias: {name}",
    )
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == hashes[name], f"Registered file differs: {name}")
    return raw
