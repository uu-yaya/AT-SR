"""读取两份固定、单划分表 21。绝不跟随回执内的原包及历史目录。"""

import json
from pathlib import Path
import torch
import yaml
from utils.io import need, sha
from utils.readers import volleyball_roster as vb
from utils.readers.volleyball_inventory import VERSION, EXPECTED
from ..mpgcn_verify import ROOT, config, version
from ..pad_contract import checked_bytes, key
from ..predict.handoff import only
from .build import fingerprint

LOCK = "config/volleyball/mpgcn-roster.yaml"
DATASET = "config/datasets/volleyball_group.yaml"


def order(split, n):
    need(split in vb.VIDEOS, "Forbidden split")
    if split == "validation":
        return list(range(n))
    rng = torch.Generator(device="cpu").manual_seed(config()["seed"])
    return torch.randperm(n, generator=rng, device="cpu").tolist()


def read_split(root, split):
    need(split in vb.VIDEOS, "Forbidden split")
    spec = yaml.safe_load(
        checked_bytes(
            ROOT / LOCK,
            "72d3ff12d577d0ad1f5f2af90aed47c461ab1373a46a7f94d1146a43c816848f",
        )
    )[split]
    rid = key(spec["receipt"])
    aid = key(spec["artifact"])
    receipt = root / "workdir/inputs/table21" / (rid + ".json")
    artifact = root / "store/Verify/table21" / (aid + ".json")
    with only(receipt):
        need(receipt.resolve() == receipt, "Unexpected receipt location")
        r = json.loads(receipt.read_bytes())
    need(fingerprint(r) == rid and r["ok"] is True, f"{split}: P0 receipt mismatch")
    opts = r["experiment"]["p0"]
    need(
        opts["splits"] == [split]
        and opts["mode"] == "Verify"
        and Path(r["artifact"])
        == Path(opts["artifacts"]) / "Verify/table21" / artifact.name,
        "Not an isolated P0 Verify partition",
    )
    with only(artifact):
        d = json.loads(checked_bytes(artifact, r["sha256"]))
    need(
        fingerprint(d) == aid
        and d["mode"] == "Verify"
        and d["synthetic"] is False
        and d["formal"] is False
        and d["ok"] is True
        and not d["unassigned"]
        and d["issues"] == {split: {}}
        and {k: v for k, v in d["table21"].items() if k != split}
        == {k: {"state": "not_run"} for k in EXPECTED if k != split},
        f"{split}: untrusted table 21",
    )
    ds = yaml.safe_load(checked_bytes(ROOT / DATASET, d["dataset_sha256"]))
    vb.classes(ds["classes"])
    need(
        ds == r["dataset"]
        and d["reader_version"] == VERSION
        and d["reader"]["adapter"] == ds["adapter"],
        f"{split}: dataset differs",
    )
    for name, digest in d["audit_code"].items():
        file = name.replace(".", "/") + ".py"
        need(
            sha(ROOT / ("models" if name.startswith("mpgcn.") else "") / file)
            == digest,
            f"Changed reader {file}",
        )
    v, n = EXPECTED[split]
    table = d["table21"][split]
    need(
        d["coverage"] == {split: dict(videos=v, clips=n, requested=n, aligned=n)}
        and d["status"]
        == {split: dict(ball=True, human=True, paired=True, labels=True)}
        and table["state"] == "passed"
        and all(i["state"] == "passed" for i in table["checks"].values()),
        f"{split}: incomplete P0",
    )
    rows = vb.index(split, d["records"], d["labels"], vb.VIDEOS[split])
    keys = [[split, m["video"], m["anchor"]] for m in rows]
    hashes = [
        k + [m["hashes"][role] for role in ("human", "ball", "labels")]
        for k, m in zip(keys, rows, strict=True)
    ]
    need(
        len(rows) == n
        and fingerprint(keys) == spec["identity"]
        and fingerprint(hashes) == spec["sources"],
        f"{split}: identity or source commitment changed",
    )
    positions = order(split, n)
    batch_size = config()["dataset_args"][
        "train_batch_size" if split == "train" else "eval_batch_size"
    ]
    return dict(
        p0=spec,
        artifact_sha256=r["sha256"],
        reader=d["audit_code"],
        registry=d["registry_version"],
        videos=v,
        clips=n,
        metadata=[str(receipt), str(artifact)],
        rows=rows,
        order_sha256=fingerprint(positions),
        fixed_keys=[keys[i] for i in positions[:batch_size]],
    )


def verify(source, *, out=None):
    train, val = (read_split(source.absolute(), s) for s in ["train", "validation"])
    need(
        train["registry"] == val["registry"] and train["reader"] == val["reader"],
        "Incompatible P0 registrations",
    )
    need(
        not {r["video"] for r in train["rows"]}.intersection(
            r["video"] for r in val["rows"]
        ),
        "Video overlap",
    )
    return dict(
        version=version(
            LOCK,
            DATASET,
            "utils/readers/volleyball_roster.py",
            "utils/experiment/inputs/mpgcn_roster.py",
        ),
        classes=list(vb.CLASSES),
        partitions=dict(train=train, validation=val),
        seed=config()["seed"],
        sampling="numeric video,anchor; CPU randperm training, ordered validation",
        raw_reads=[],
        label_reads=[],
        class_counts=None,
    )
