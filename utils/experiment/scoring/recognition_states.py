"""从表 59(a) 的已验封预测独立重建表 60 和图 17。"""

from collections import Counter
import numpy as np
from utils.io import need, save, sha
from .. import (
    recognition_contract as rc,
    recognition_table as spec,
    recognition_evidence as ev,
)
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from . import recognition_59a as base


def fraction(a, b):
    return dict(
        numerator=a,
        denominator=b,
        rate=a / b if b else None,
        reason=None if b else "empty group",
    )


def count(original, raw, full, labels):
    codes = [
        "".join(str(int(v == y)) for v in (a, b, c))
        for a, b, c, y in zip(original, raw, full, labels, strict=True)
    ]
    freq = Counter(codes)
    n = {format(i, "03b"): freq[format(i, "03b")] for i in range(8)}
    totals = [sum(v for k, v in n.items() if k[j] == "1") for j in range(3)]
    pair = base.compare(raw, full, labels)
    pf = n["101"] + n["001"]
    nf = n["110"] + n["010"]
    need(
        sum(n.values()) == len(labels)
        and totals
        == [
            sum(int(a == y) for a, y in zip(pred, labels, strict=True))
            for pred in (original, raw, full)
        ]
        and (pf, nf) == (pair["pf"], pair["nf"]),
        "Eight-state conservation",
    )
    return dict(
        codes=codes,
        counts=n,
        n=len(labels),
        correct=totals,
        pf=pf,
        nf=nf,
        recovered=fraction(n["101"], n["101"] + n["100"]),
        introduced=fraction(n["110"], n["110"] + n["111"]),
    )


def panel(rounds):
    support = np.array(rounds[0]["support"])
    rows = []
    for m in rounds:
        x = np.asarray(m["matrix"])
        need(
            x.shape == (8, 8)
            and x.dtype.kind in "iu"
            and (x >= 0).all()
            and np.array_equal(x.sum(1), support)
            and x.sum() == m["n"]
            and x.trace() == m["correct"],
            "Inconsistent confusion matrix",
        )
        norm = x / np.maximum(1, support[:, None])
        need(
            x.trace() / x.sum() == m["mca"]
            and (norm.trace() / 8 == m["mpca"] if support.all() else m["mpca"] is None),
            "Matrix accuracy differs",
        )
        rows.append(norm)
    return dict(
        rounds=rounds,
        support=support.tolist(),
        rows=[
            r.tolist() if n else None
            for r, n in zip(np.mean(rows, axis=0), support, strict=True)
        ],
        **{k: base.aggregate([m[k] for m in rounds]) for k in ("mca", "mpca")},
    )


def score(source, *, seal_sha256, grant_sha256, binding, out):
    from .. import recognition_comparison as cc, recognition_windows as windows

    if windows.document(source, seal_sha256)["grant"]["schema"] == cc.SCHEMA:
        from . import recognition_comparison as extension

        doc, arrays = extension.verify(source, seal_sha256, grant_sha256)
        plan, d, labels, _, _ = extension.join(doc, arrays, binding)
        need(
            "101" in d["request"] and spec.pieces(None).keys() <= plan.keys(),
            "Missing full baseline",
        )
        cs = d["base"]["conditions"]
        members = d["members"]
    else:
        doc, samples = base.verify(source, seal_sha256, grant_sha256)
        cs, members, labels, _ = base.join(doc, samples, binding)
    need(
        set(cs) >= (set(spec.conditions(None)) - {"C0"}),
        "Table 60 requires all disturbed conditions",
    )
    ticket = doc["ticket"]

    def predictions(method, c, draw):
        job = ticket["jobs"][fingerprint(rc.name(method, c, draw))]
        ids = ev.task_ids(job)
        return [doc["cases"][ids[i]]["prediction"] for i in ticket["assignment"]]

    clean = predictions(rc.CLEAN, "C0", None)
    c5 = {"clean": [base.measures(labels, clean)], "raw": [], "full": []}
    table = []
    for c in cs:
        if c == "C0":
            continue
        for draw in rc.config()["draws"]:
            raw = predictions(rc.RAW, c, draw)
            full = predictions(rc.FULL, c, draw)
            table.append(
                dict(condition=c, draw=draw, **count(clean, raw, full, labels))
            )
            if c == "C5":
                c5["raw"].append(base.measures(labels, raw))
                c5["full"].append(base.measures(labels, full))
    need(
        len(table) == 24 and all(r["n"] == len(rc.tokens()) for r in table),
        "Incomplete state rows",
    )
    figure = dict(
        classes=list(rc.CLASSES),
        condition="C5",
        scale_percent=[0, 100],
        **{k: panel(v) for k, v in c5.items()},
    )
    path = out / "states.json"
    save(
        path,
        dict(
            mode="synthetic-Verify",
            formal_eligible=False,
            members=ticket["members"],
            table60=table,
            figure17=figure,
            seal_sha256=seal_sha256,
            grant_sha256=grant_sha256,
            version=version(
                "utils/experiment/scoring/recognition_states.py",
                "utils/experiment/scoring/recognition_59a.py",
                "utils/experiment/recognition_evidence.py",
            ),
        ),
    )
    return dict(
        report=str(path),
        report_sha256=sha(path),
        rows=len(table),
        members=len(members),
        forward_calls=0,
        formal_eligible=False,
    )
