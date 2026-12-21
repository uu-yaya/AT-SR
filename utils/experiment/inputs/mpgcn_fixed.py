"""V04。先核完两份登记，再仅快照指定的两批人体与球文件。"""

import json
import yaml
from utils.io import need, save
from utils.readers.volleyball_roster import VIDEOS
from ..mpgcn_verify import ROOT, version
from ..pad_contract import checked_bytes, key
from ..predict.handoff import only
from . import mpgcn_roster
from .build import fingerprint

# #86 已核两批的有序 (split,video,anchor,human,ball) 摘要。预测时不必打开原名册或任何标签登记。
IDS = {
    "train": "68bab4668d1285e9f0235d7446519b5addb0b47dbeea6dc9bb49045dfa10a29b",
    "validation": "44f236c2ca866bdd829f9cdbf5c51552c708ba61c5c2470c12161f65a61a83c3",
}


MEMBERS = "config/volleyball/mpgcn-fixed.yaml"


def commitments(split):
    return yaml.safe_load(
        checked_bytes(
            ROOT / MEMBERS,
            "7b96418b22e891c35a654f029f1c52d0ce978ce63c64e9c9801bc2a5b493d514",
        )
    )[split]


def validate(split, rows):
    need(split in IDS and type(rows) is list and len(rows) == 16, "Invalid fixed batch")
    expected = commitments(split)
    seen = set()
    for i, row in enumerate(rows, 1):
        need(
            type(row) is dict
            and set(row) == {"split", "video", "anchor", "human", "ball"}
            and row["split"] == split
            and type(row["video"]) is int
            and row["video"] in VIDEOS[split]
            and type(row["anchor"]) is int,
            f"{split} member {i}: wrong fields or key",
        )
        need(
            fingerprint(row) == expected[i - 1],
            f"{split} member {i} (index {i - 1}) {row['video']}-{row['anchor']}: unexpected identity, order or source",
        )
        pair = row["video"], row["anchor"]
        need(pair not in seen, f"{split} member {i}: duplicate")
        seen.add(pair)
        for role in ("human", "ball"):
            key(row[role])
    need(fingerprint(rows) == IDS[split], f"{split}: fixed order or sources differ")


def select(roster, split):
    part = roster["partitions"][split]
    rows = []
    for i in mpgcn_roster.order(split, len(part["rows"]))[:16]:
        m = part["rows"][i]
        rows.append(
            dict(
                split=split,
                video=m["video"],
                anchor=m["anchor"],
                human=m["hashes"]["human"],
                ball=m["hashes"]["ball"],
            )
        )
    validate(split, rows)
    need(
        fingerprint([[split, r["video"], r["anchor"]] for r in rows])
        == fingerprint(part["fixed_keys"]),
        f"{split}: inconsistent registered keys",
    )
    return rows


def document(split, rows):
    validate(split, rows)
    return dict(
        schema="atsr.mpgcn.fixed.v1",
        mode="Verify",
        split=split,
        members=rows,
        version=version(
            MEMBERS,
            mpgcn_roster.LOCK,
            mpgcn_roster.DATASET,
            "utils/experiment/inputs/mpgcn_roster.py",
            "utils/experiment/inputs/mpgcn_fixed.py",
            "utils/readers/volleyball_roster.py",
            "utils/readers/volleyball_batch.py",
            "utils/readers/volleyball_audit.py",
            "utils/experiment/predict/handoff.py",
        ),
    )


def issue(out, split, rows):
    data = document(split, rows)
    path = out / (split + ".json")
    save(path, data)
    return path


def open_ticket(source, split):
    path = source.absolute()
    need(
        split in IDS and path.name == split + ".json" and path.resolve() == path,
        "Wrong fixed batch location",
    )
    with only(path):
        doc = json.loads(path.read_bytes())
    rows = doc["members"]
    expected = document(split, rows)
    need(
        fingerprint(doc) == fingerprint(expected),
        "Wrong ticket schema or reader version",
    )
    return rows


def paths(root, row):
    v, a = str(row["video"]), str(row["anchor"])
    return dict(
        human=root / "joints" / v / (a + ".pickle"),
        ball=root / "volleyball_ball_annotation" / v / (a + ".txt"),
    )


def get(root, row):
    name = f"{row['split']}/{row['video']}-{row['anchor']}"
    data = []
    for role, path in paths(root, row).items():
        try:
            with only(path):
                data.append(checked_bytes(path, row[role]))
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"{name} {role}: expected registered file {row[role]}, got {type(exc).__name__} or digest mismatch"
            ) from exc
    return tuple(data)


def prepare(source, *, raw_root=None, snapshots=None, out):
    need((raw_root is None) != (snapshots is None), "Provide one input source")
    roster = mpgcn_roster.verify(source)
    groups = {s: select(roster, s) for s in IDS}
    out.chmod(0o700)
    root = (raw_root if snapshots is None else snapshots).absolute()
    need(root.resolve() == root, "Use the canonical raw root")
    access = []
    for split, rows in groups.items():
        for row in rows:
            pair = get(root if snapshots is None else root / split, row)
            for (role, path), data in zip(
                paths(out / split, row).items(), pair, strict=True
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(data)
                access.append([split, row["video"], row["anchor"], role, row[role]])
    return dict(
        tickets={s: str(issue(out, s, rows)) for s, rows in groups.items()},
        ids=IDS,
        registration={s: roster["partitions"][s]["p0"]["identity"] for s in groups},
        accessed=access,
        source_kind="registered-original" if snapshots is None else "controlled-copy",
        labels_read=0,
        version=roster["version"],
    )
