"""V08 只读复评分。全轮验封结束以后按成员键连接合成绑定。"""

from hashlib import sha256
import json
import math
import numpy as np
from utils.io import need
from ..mpgcn_validation import metadata, ticket
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from ..pad_contract import checked_json


def verify(doc, model, epoch):
    meta = metadata(model, epoch)
    need(
        set(doc) == {"meta", "rows", "padded_tail"}
        and fingerprint(doc["meta"]) == fingerprint(meta),
        "Prediction metadata mismatch",
    )
    verify_rows(doc, meta, ticket()["members"])


def verify_rows(doc, meta, keys):
    rows = doc["rows"]
    need(
        len(rows) == len(keys) == sum(meta["sizes"]),
        "Expected a complete validation round",
    )
    for k, r in zip(keys, rows, strict=True):
        need(
            set(r) == {"member", "scores", "prediction"} and r["member"] == k,
            f"{k}: invalid member or fields",
        )
        scores = r["scores"]
        need(
            isinstance(scores, list)
            and len(scores) == len(meta["classes"])
            and all(
                type(s) is float
                and math.isfinite(s)
                and abs(s) <= float(np.finfo(np.float32).max)
                and float(np.float32(s)) == s
                for s in scores
            ),
            f"{k}: invalid float32 scores",
        )
        need(
            type(r["prediction"]) is int
            and r["prediction"] == scores.index(max(scores)),
            f"{k}: wrong prediction",
        )
    need(
        fingerprint(doc["padded_tail"]) == fingerprint(rows[-meta["sizes"][-1] :]),
        "Final batch changed after padding",
    )


def join(binding, rows):
    from ..inputs.mpgcn_validation import synthetic_binding

    path = binding.absolute()
    need(
        path.name == "private.json" and path.resolve() == path,
        "Invalid binding location",
    )
    raw = path.read_bytes()
    labels = json.loads(raw)
    need(
        fingerprint(labels) == fingerprint(synthetic_binding()),
        "Wrong synthetic label binding",
    )
    by_key = {r["member"]: r["label"] for r in labels["rows"]}
    return [by_key[r["member"]] for r in rows], sha256(raw).hexdigest()


def score(source, *, binding, seal_sha256, model, epoch, out=None):
    need(source.name == "round.json", "Invalid seal location")
    doc = checked_json(source.absolute(), seal_sha256)
    verify(doc, model, epoch)
    rows = doc["rows"]
    truth, digest = join(binding, rows)
    sizes = doc["meta"]["sizes"]
    counts = count(rows, truth, sizes)
    return dict(
        seal_sha256=seal_sha256,
        binding_sha256=digest,
        metadata=doc["meta"],
        version=version(
            "utils/experiment/scoring/mpgcn_validation.py",
            "utils/experiment/inputs/mpgcn_validation.py",
        ),
        **counts,
    )


def count(rows, truth, sizes):
    hits = [int(t == r["prediction"]) for t, r in zip(truth, rows, strict=True)]
    batch_correct = []
    start = 0
    for n in sizes:
        batch_correct.append(sum(hits[start : start + n]))
        start += n
    matrix = np.zeros((8, 8), dtype=np.int64)
    np.add.at(matrix, (truth, [r["prediction"] for r in rows]), 1)
    correct = sum(hits)
    need(
        correct == sum(batch_correct) == int(matrix.trace())
        and int(matrix.sum()) == len(rows),
        "Count or diagonal mismatch",
    )
    return dict(
        correct=correct,
        denominator=len(rows),
        sizes=sizes,
        batch_correct=batch_correct,
        matrix=matrix.tolist(),
    )
