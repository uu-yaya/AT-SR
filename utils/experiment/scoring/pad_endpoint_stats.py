"""实验 1.4 B。逐点比较中心分数和实际检出，按轮计算比例后等权汇总。"""

from collections import Counter
from fractions import Fraction
from math import isfinite
from statistics import median

from utils.io import need
from .pad_metrics import series

GROUPS = ("endpoint", "nonendpoint")
RATIOS = ("base_rec", "compound_rec", "decrease", "crossing", "loss")


def transition(base, compound, gate):
    missing = []
    for label, p in (("C4", base), ("compound", compound)):
        x = p["score"]
        if x is None or not isfinite(x) or p["reasons"][1]:
            missing.append(f"{label}:{p['reasons'][1] or 'nonfinite'}")
    left = base["score"]
    right = compound["score"]
    valid = not missing
    delta = right - left if valid else None
    above = valid and left > gate
    hit = base["state"] == 3
    state = compound["state"]
    lost = hit and state != 3
    down = valid and right < left
    return dict(
        score_delta=delta,
        unpaired=missing,
        above=above,
        crossed=above and right <= gate,
        decreased=down,
        base_hit=hit,
        destination=state,
        lost=lost,
        gained=not hit and state == 3,
        intersection=down and lost,
    )


def pct(pair):
    n, d = pair
    return Fraction(100 * n, d) if d else None


def number(value):
    return float(value) if value is not None else None


def ratio_series(pairs):
    return dict(
        **series([pct(p) for p in pairs]),
        rounds=len(pairs),
        check_sum=[sum(x) for x in zip(*pairs, strict=True)],
    )


def summarize(rows):
    dest = [0] * 4
    n = len(rows)
    differences = []
    reasons: Counter = Counter()
    lost_reasons: Counter = Counter()
    above = crossed = gained = down = both = lost_paired = 0
    for r in rows:
        if r["base_hit"]:
            dest[r["destination"]] += 1
        if r["unpaired"]:
            reason = " + ".join(r["unpaired"])
            reasons[reason] += 1
            if r["lost"]:
                lost_reasons[reason] += 1
        else:
            differences.append(r["score_delta"])
            lost_paired += int(r["lost"])
        above += int(r["above"])
        crossed += int(r["crossed"])
        gained += int(r["gained"])
        down += int(r["decreased"])
        both += int(r["intersection"])
    lost = sum(dest[:3])
    hit = dest[3] + gained
    need(
        lost == lost_paired + sum(lost_reasons.values())
        and both <= lost_paired
        and hit == sum(r["destination"] == 3 for r in rows),
        "Inconsistent paired transitions",
    )
    ratios = dict(
        base_rec=[sum(dest), n],
        compound_rec=[hit, n],
        decrease=[down, len(differences)],
        crossing=[crossed, above],
        loss=[lost, sum(dest)],
    )
    delta = pct((gained - lost, n))
    if n:
        need(
            delta == Fraction(100 * hit, n) - Fraction(100 * sum(dest), n),
            "Net hit difference",
        )
    return dict(
        **ratios,
        percent={k: number(pct(v)) for k, v in ratios.items()},
        undefined={k: "zero_denominator" for k, v in ratios.items() if not v[1]},
        delta_pp=number(delta),
        destinations=dest,
        gained=gained,
        paired=len(differences),
        unpaired=n - len(differences),
        unpaired_reasons=dict(reasons),
        median_score_delta=median(differences) if differences else None,
        lost_paired=lost_paired,
        lost_unpaired=sum(lost_reasons.values()),
        lost_unpaired_reasons=dict(lost_reasons),
        intersection=both,
    )


def round_data(groups, rates, c, draw, seed, d1):
    results = {g: summarize(groups[g]) for g in GROUPS}
    for field, key in (("base_rec", "C4"), ("compound_rec", c)):
        rec = rates[key]["rec"]
        need(
            [sum(r[field][i] for r in results.values()) for i in (0, 1)]
            == [rec["numerator"], rec["denominator"]],
            f"Grouped {key} Rec does not balance",
        )
    end, other = [pct(results[g]["compound_rec"]) for g in GROUPS]
    gap = other - end if end is not None and other is not None else None
    if d1 is not None:
        e = results["endpoint"]
        need(
            sum(d1) == e["compound_rec"][1] and d1[2] == e["compound_rec"][0],
            "D1(c) count differs",
        )
    return dict(draw=draw, seed=seed, groups=results, gap_pp=number(gap), d1=d1)


def aggregate(rounds):
    groups = {}
    for g in GROUPS:
        data = [r["groups"][g] for r in rounds]
        groups[g] = dict(
            **{k: ratio_series([row[k] for row in data]) for k in RATIOS},
            delta_pp=series(
                [pct((r["gained"] - r["loss"][0], r["base_rec"][1])) for r in data]
            ),
            median_score_delta=series([r["median_score_delta"] for r in data]),
            totals={
                k: sum(row[k] for row in data)
                for k in (
                    "paired",
                    "unpaired",
                    "gained",
                    "lost_paired",
                    "lost_unpaired",
                    "intersection",
                )
            },
            destinations=[
                sum(row["destinations"][i] for row in data) for i in range(4)
            ],
        )
    return dict(
        rounds=rounds, groups=groups, gap_pp=series([r["gap_pp"] for r in rounds])
    )
