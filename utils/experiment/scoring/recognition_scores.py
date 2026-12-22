"""复评分只读完整封存。全部成员、窗口与实际入网值核对后才允许关联真值。"""

from hashlib import sha256
import math
import numpy as np

from utils.io import need, save, sha
from .. import recognition_windows as spec
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from ..pad_contract import checked_bytes, key
from ..predict.mpgcn_frozen import wire
from ..predict.mpgcn_direct import check as check_components


def assess(scores, label):
    need(
        type(label) is int
        and 0 <= label < 8
        and len(scores) == 8
        and all(type(x) is float and math.isfinite(x) for x in scores),
        "Invalid class or scores",
    )
    predicted = max(range(8), key=scores.__getitem__)
    competitor = max((k for k in range(8) if k != label), key=scores.__getitem__)
    return dict(
        label=label,
        correct=predicted == label,
        competitor=competitor,
        true_score=scores[label],
        competitor_score=scores[competitor],
        margin=scores[label] - scores[competitor],
    )


def verify(source, seal_sha256, grant_sha256):
    path = source.absolute()
    need(path.name == "seal.json", "Unexpected seal name")
    doc = spec.document(path, seal_sha256)
    need(
        set(doc)
        == {
            "schema",
            "grant",
            "ticket",
            "version",
            "forward_sha256",
            "batches",
            "before",
            "after",
            "eval",
            "grad",
            "rows",
        }
        and doc["schema"] == spec.SCOPE
        and doc["eval"] is True
        and doc["grad"] is False,
        "Invalid seal",
    )
    grant = doc["grant"]
    need(
        sha256(wire(grant)).hexdigest() == key(grant_sha256),
        "Different controlled grant",
    )
    need(
        grant["preparation_sha256"] == spec.preparation_version(),
        "Preparation version differs",
    )
    ticket = doc["ticket"]
    need(
        fingerprint(doc["version"]) == fingerprint(spec.predictor_version()),
        "Predictor version differs",
    )
    raw = checked_bytes(path.with_name("windows.npz"), ticket["windows_sha256"])
    batch = spec.check_grant(grant, ticket, raw)
    need(doc["before"] == ticket["model"] == doc["after"], "Model state changed")
    plan = spec.batches(len(batch), ticket["protocol"]["batch_size"])
    need(
        fingerprint(doc["batches"]) == fingerprint(plan), "Invalid coverage or padding"
    )
    data = spec.unpack(
        checked_bytes(path.with_name("forward.npz"), doc["forward_sha256"]),
        {"features", "logits"},
    )
    expected = spec.records(ticket, **data)
    need(type(doc["rows"]) is list and len(doc["rows"]) == len(batch), "Member count")
    for i, (row, true_row, window, x) in enumerate(
        zip(doc["rows"], expected, batch, data["features"], strict=True)
    ):
        need(
            fingerprint(row) == fingerprint(true_row),
            f"Invalid sealed prediction at {i}",
        )
        # 仅按帧号与观测逐标量复算。此处禁止调用网络、直接特征构建或修复。
        need(check_components(window, x) == row["tensor"], f"Feature mismatch at {i}")
    return doc, batch


def join(binding, doc, batch):
    grant = doc["grant"]
    private = spec.document(binding, grant["binding_sha256"])
    method = doc["ticket"]["protocol"]["method"]
    need(
        set(private) == {"schema", "nonce", "ticket_sha256", "method", "rows"}
        and private["schema"] == spec.SCOPE
        and private["ticket_sha256"] == grant["ticket_sha256"]
        and private["method"] == method
        and len(private["rows"]) == len(batch),
        "Wrong evaluation binding",
    )
    by_key = {r["member"]: r for r in private["rows"]}
    need(len(by_key) == len(batch), "Duplicate evaluation member")
    result = []
    for m, row, window in zip(spec.members(), doc["rows"], batch, strict=True):
        truth = by_key[row["member"]]
        need(
            set(truth) == {"member", "key", "label", "artificial"}
            and fingerprint(truth["key"]) == row["member"] == fingerprint(m),
            "Evaluation identity differs",
        )
        points = truth["artificial"]
        need(
            isinstance(points, list) and len(points) == int(method == "Unrepaired"),
            "Invalid synthetic truth",
        )
        for event in points:
            pos = event["point"]
            need(
                set(event) == {"point", "original"}
                and len(pos) == 3
                and all(
                    type(i) is int and 0 <= i < n
                    for i, n in zip(pos, (20, 12, 17), strict=True)
                )
                and not window["observed"][tuple(pos)]
                and len(event["original"]) == 2
                and np.isfinite(event["original"]).all(),
                "Invalid synthetic missing point",
            )
        result.append(
            dict(
                **row, **assess(row["scores"], truth["label"]), key=m, artificial=points
            )
        )
    return result


def score(source, *, seal_sha256, grant_sha256, binding, out):
    doc, batch = verify(source, seal_sha256, grant_sha256)
    rows = join(binding, doc, batch)
    correct = sum(r["correct"] for r in rows)
    target = out / "scored.json"
    method = doc["ticket"]["protocol"]["method"]
    save(
        target,
        dict(
            schema=spec.SCOPE,
            grant_sha256=grant_sha256,
            seal_sha256=seal_sha256,
            binding_sha256=doc["grant"]["binding_sha256"],
            method=method,
            rows=rows,
            correct=correct,
            version=version("utils/experiment/scoring/recognition_scores.py"),
        ),
    )
    return dict(
        report=str(target),
        report_sha256=sha(target),
        seal_sha256=seal_sha256,
        grant_sha256=grant_sha256,
        members=len(rows),
        correct=correct,
        forward_calls=0,
        formal_eligible=False,
    )
