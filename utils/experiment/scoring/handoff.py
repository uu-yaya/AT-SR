"""先检查合成探针封存，再按回放基准关联评价内容和活动标签。"""

from pathlib import Path
import numpy as np

from utils.io import need, read, save, sha
from ..inputs.acceptance import compare, read_seal, handoff_identity
from ..inputs.build import fingerprint
from ..inputs.manifests import content


def sealed(run):
    seal = read(run / "predictions_frozen.json")
    pred = run / "predictions.json"
    need(
        seal["scope"] == "synthetic-Verify"
        and seal["method"] == "observation-probe"
        and sha(pred) == seal["sha256"],
        "Invalid prediction seal",
    )
    rows = read(pred)
    index = {r["token"]: r for r in rows}
    need(
        rows and len(index) == len(rows) == seal["count"], "Incomplete prediction seal"
    )
    return seal, index


def join(run, report, labels):
    seal, rows = sealed(run)
    batch = read(report)
    need(
        fingerprint(batch) == report.stem
        and batch["ok"]
        and batch["scope"] == seal["scope"]
        and batch["public_sha256"] == seal["public_sha256"] == sha(batch["public"]),
        "Public binding differs",
    )
    prior = read_seal(batch["acceptance"])
    compare("classes", batch["classes"], prior["classes"])
    expected = {}
    for item in prior["inputs"]:
        if batch.get("uniform_only") and item["condition"]!="C13":
            continue
        if item["state"] == "awaiting_offset":
            continue
        identity = handoff_identity(item, prior["sources"][item["source_id"]]["sample"])
        expected[fingerprint(identity)] = identity
    incoming = {r["token"]: r for r in batch["inputs"]}
    need(
        len(incoming) == len(batch["inputs"])
        and rows.keys() == incoming.keys() == expected.keys(),
        "Incomplete identity binding",
    )
    keys = {v["label_key"] for v in expected.values()}
    for token, row in incoming.items():
        compare("identity", row["identity"], expected[token])
        compare(
            "observable", rows[token]["observable_sha256"], row["observable_sha256"]
        )
        compare(
            "observable_id",
            rows[token]["observable_id"],
            expected[token]["observable_id"],
        )
        truth = Path(row["evaluation_only"])
        need(sha(truth) == row["truth_sha256"], "Evaluation binding differs")
        with np.load(truth, allow_pickle=False) as f:
            compare(
                "truth_id",
                fingerprint({k: content(f[k]) for k in f.files}),
                expected[token]["truth_id"],
            )
    roster = read(labels)
    need(
        set(roster) == keys
        and all(
            type(i) is int and 0 <= i < len(batch["classes"]) for i in roster.values()
        ),
        "Invalid or incomplete labels",
    )
    joined = [
        dict(
            identity=identity,
            token=k,
            label=roster[identity["label_key"]],
            prediction=rows[k]["prediction"],
        )
        for k, identity in expected.items()
    ]
    path = run / "scores" / "handoff.json"
    path.parent.mkdir(exist_ok=False)
    save(
        path,
        dict(
            formal=False,
            scope=seal["scope"],
            method=seal["method"],
            receipt=report.stem,
            seal=seal,
            labels_sha256=sha(labels),
            joined=joined,
        ),
    )
    return path
