"""D1(a)(b)。各轮先合计原始计数，跨轮按有效轮次等权。"""

from collections import Counter
from fractions import Fraction
from statistics import mean, stdev

import numpy as np

from utils.io import need


def clip(member, a, b, truth):
    domain = a["detection_domain"][a["frames"]]
    both = a["can"] & b["can"]
    neither = domain & ~(a["can"] | b["can"])
    reasons = {}
    for side, z in (("A", a), ("B", b)):
        need(
            np.isfinite(z["score"][z["can"]]).all(), "Invalid score on decidable centre"
        )
        reject = int(z["reject"])
        if reject:
            need(not z["can"].any(), "Skipped window has decidable centres")
        else:
            need(
                (z["primary_reason"][neither] > 0).all()
                and (z["reason"][neither] > 0).all(),
                "Missing reason on undecidable centre",
            )
        reasons[side] = dict(
            Counter(
                f"reject:{reject}" if reject else f"primary:{int(v)}"
                for v in z["primary_reason"][neither]
            )
        )
    changed = {
        k: int(np.count_nonzero(a[k][both] != b[k][both]))
        for k in ("score", "peak", "alarm")
    }
    return dict(changed=changed, neither_reasons=reasons)


def round_data(condition, batch, rates):
    neither, only_a, only_b, both = map(
        int, np.sum([m["counts"] for m in batch], axis=0)
    )
    groups = dict(neither=neither, A_only=only_a, B_only=only_b, both=both)
    net = only_b - only_a
    reasons = {}
    skipped = {}
    for side, only in (("A", only_a), ("B", only_b)):
        cov = rates[side]["cov"]
        need(
            cov["denominator"] == sum(groups.values())
            and cov["numerator"] == both + only,
            "Eligibility does not partition the detection domain",
        )
        counts: Counter = Counter()
        for m in batch:
            counts.update(m["analysis"]["metrics"]["neither_reasons"][side])
        need(sum(counts.values()) == neither, "Missing skip reasons")
        reasons[side] = dict(counts)
        skipped[side] = sum(m["reject_" + side.lower()] != 0 for m in batch)
    need(
        net == rates["B"]["cov"]["numerator"] - rates["A"]["cov"]["numerator"],
        "Eligibility difference does not balance",
    )
    changes = {
        k: sum(m["analysis"]["metrics"]["changed"][k] for m in batch)
        for k in ("score", "peak", "alarm")
    }
    return dict(
        eligibility=groups,
        net=net,
        skipped=skipped,
        changed_on_both=changes,
        neither_reasons=reasons,
    )


def percent(cell):
    n, d = cell["numerator"], cell["denominator"]
    return Fraction(100 * n, d) if d else None


def series(values):
    defined = [v for v in values if v is not None]
    n = len(defined)
    return dict(
        valid=n,
        mean=float(mean(defined)) if n else None,
        sd=stdev(defined) if n > 1 else None,
        state="undefined" if not n else "single" if n == 1 else "mean",
        reason=None if n else "zero_denominator",
    )


def summarize(rows, metric):
    sides = {k: [percent(row[k][metric]) for row in rows] for k in ("A", "B")}
    delta = [
        y - x if x is not None and y is not None else None
        for x, y in zip(sides["A"], sides["B"], strict=True)
    ]
    return dict(A=series(sides["A"]), B=series(sides["B"]), delta_pp=series(delta))


def export(rounds):
    for row in rounds:
        row["paired"] = {}
        for k in row["rates"]["A"]:
            x, y = (percent(row["rates"][side][k]) for side in ("A", "B"))
            invalid = [side for side, v in (("A", x), ("B", y)) if v is None]
            row["paired"][k] = dict(
                delta_pp=None if invalid else float(y - x), zero_denominator=invalid
            )

    def table(conditions, metrics):
        result = []
        for c in conditions:
            sources = [r["rates"] for r in rounds if r["condition"] == c]
            row = dict(condition=c, state="measured" if sources else "not_run")
            if sources:
                row.update({k: summarize(sources, k) for k in metrics})
            result.append(row)
        return result

    return dict(
        rounds=rounds,
        unit="%",
        difference="B-A (pp)",
        axis=[0, 100],
        errors="sample_sd",
        table_a=table(("C0", "C1", "C2"), ("cov", "uar")),
        table_b=table(("C4", "C5", "C6"), ("cov", "rec", "prec", "uar")),
        figure_a=table(("C0", "C4", "C1", "C2", "C5", "C6"), ("cov",)),
        figure_b=table(("C4", "C5", "C6"), ("rec",)),
    )
