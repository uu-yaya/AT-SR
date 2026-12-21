"""V05 从受信训练登记选择固定成员。监督材料仅保留在受控输出内。"""

from utils.io import need
from utils.readers import volleyball_supervision as labels
from utils.readers.volleyball_roster import VIDEOS
from ..pad_contract import checked_bytes, key
from ..predict.handoff import only
from . import mpgcn_fixed, mpgcn_roster


def registration(root, rows):
    mpgcn_fixed.validate("train", rows)
    training = mpgcn_roster.read_split(root.absolute(), "train")
    selected = mpgcn_fixed.select({"partitions": {"train": training}}, "train")
    need(rows == selected, "Training roster differs from fixed input")
    hashes = {
        (m["video"], m["anchor"]): m["hashes"]["labels"] for m in training["rows"]
    }
    members = [(r["video"], r["anchor"], hashes[r["video"], r["anchor"]]) for r in rows]
    return members, dict(
        registration=training["p0"],
        order_sha256=training["order_sha256"],
        artifact_sha256=training["artifact_sha256"],
    )


def collect(root, members):
    root = root.absolute()
    need(root.resolve() == root, "Use canonical annotation root")
    groups: dict[int, list[int]] = {}
    sources: dict[int, str] = {}
    for v, a, digest in members:
        need(
            type(v) is int
            and v in VIDEOS["train"]
            and type(a) is int
            and a >= 0
            and sources.setdefault(v, key(digest)) == digest
            and a not in groups.get(v, []),
            "Invalid training labels registration",
        )
        groups.setdefault(v, []).append(a)
    found = {}
    audit = []
    for v, anchors in groups.items():
        path = root / str(v) / "annotations.txt"
        with only(path):
            data = checked_bytes(path, sources[v])
            found[v] = labels.fields(data, v, anchors)
        audit.append(
            dict(video=v, sha256=sources[v], bytes=len(data), decoded=len(anchors))
        )
    return dict(sources=audit, targets=[found[v][a] for v, a, _ in members])
