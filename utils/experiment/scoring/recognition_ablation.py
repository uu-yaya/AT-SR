"""表 62(a/b) 的同轮核对。五列各自保留在全体成员里的位置。"""

import numpy as np
from utils.io import need
from .. import (
    recognition_contract as rc,
    recognition_evidence as ev,
    ofmr_contract as p4,
)
from ..inputs.paired_checks import equal
from .recognition_59a import aggregate
from .rmfm import TOL


def distance(a, b):
    need(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "Nonfinite coordinates",
    )
    return np.linalg.norm(a - b, axis=-1) > TOL


def changed(a, b):
    need(
        a.dtype == b.dtype == np.float32 and a.shape == b.shape,
        "Expected received float32 features",
    )
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.all():
        raise ValueError(f"Nonfinite input at {np.argwhere(~mask).tolist()}")
    return np.abs(a.astype(np.float64) - b.astype(np.float64)) > TOL


def local(module, a, b):
    for k in p4.PADS:
        ev.same(k, a["pad_" + k], b["trace_pad_" + k])
    equal("fixed alarms", a["alarm"], b["trace_alarm"])
    if module == "ITRC":
        u, v = a["sor_available"], b["trace_sor_available"]
        equal("candidate positions", a["sor_idx"], b["trace_sor_idx"])
        common = u & v
        diff = u ^ v
        diff[common] = distance(
            a["sor_candidate_xy"][common], b["trace_sor_candidate_xy"][common]
        )
        return a["sor_idx"][diff, 1:].tolist()
    need(module == "SCG", "Unknown local ablation")
    for k in p4.SOR_FIELDS:
        x, y = a["sor_" + k], b["trace_sor_" + k]
        need(
            x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"),
            f"Changed shared evidence {k}",
        )
    return np.argwhere(distance(a["xoff"], b["trace_xoff"])).tolist()


def locations(module, rows, assignment, left, right, labels):
    pos = {k: [] for k in ("local", "input", "prediction", "pf", "nf")}
    for j, (i, a, b, y) in enumerate(zip(assignment, left, right, labels, strict=True)):
        r = rows[i]
        if a != b and not r["input"]:
            raise ValueError(f"Prediction changed without an input exceedance at {j}")
        for k, flag in zip(
            pos, (r["local"], r["input"], a != b, a != y == b, a == y != b), strict=True
        ):
            if flag:
                pos[k].append(j)
    return dict(indices=pos, counts={k: len(v) for k, v in pos.items()}, templates=rows)


def evaluate(cfg, values, assignment, predictions, labels, paired, summarize):
    table = []
    for module, conditions in cfg["table61"].items():
        method = "w/o " + module
        for c in conditions:
            if rc.name(method, c, 1) not in values:
                continue
            rounds = []
            for draw in cfg["draws"]:
                a, b = rc.name(method, c, draw), rc.name(rc.FULL, c, draw)
                rows = []
                for x, y in zip(values[a], values[b], strict=True):
                    diff = changed(x["features"], y["features"])
                    indices = local(module, x, y)
                    rows.append(
                        dict(
                            local=bool(indices),
                            positions=indices,
                            input=bool(diff.any()),
                            components=int(diff.sum()),
                        )
                    )
                detail = locations(
                    module, rows, assignment, predictions[a], predictions[b], labels
                )
                pair = paired(a, b)
                for k, field in [("prediction", "changed"), ("pf", "pf"), ("nf", "nf")]:
                    need(
                        detail["counts"][k] == pair[field],
                        "Different classification counts",
                    )
                rounds.append(dict(draw=draw, **pair, **detail))
            counts = {
                k: aggregate([r["counts"][k] for r in rounds])
                for k in rounds[0]["counts"]
            }
            table.append(
                dict(module=module, condition=c, counts=counts, **summarize(rounds))
            )
    return table
