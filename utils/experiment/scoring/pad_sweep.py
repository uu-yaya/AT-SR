"""阶段 A。固定峰值和资格，在相邻阈值之间追溯每个新增报警。"""

from collections import defaultdict
from fractions import Fraction
from itertools import pairwise

import numpy as np

from utils.io import need

from .pad_metrics import percent, series


def additions(score, peak, old, new, left, right):
    need(old >= new and not (left & ~right).any(), "Alarm sets are not nested")
    added = right & ~left
    need(
        np.array_equal(added, peak & (score > new) & (score <= old)),
        "Wrong interval additions",
    )
    return added


def detail(z, truth, alarms, policies):
    offset = truth["offset"][z["frames"]]
    bg = (truth["reference_observed"] & ~truth["missing"] & ~truth["offset"])[
        z["frames"]
    ]
    score = z["score"]
    changes = []
    for lft, rgt in pairwise(policies):
        mask = additions(
            score,
            z["peak"],
            policies[lft]["threshold"],
            policies[rgt]["threshold"],
            alarms[lft],
            alarms[rgt],
        )
        need(
            not (mask & ~(offset | bg)).any(), "New alarm outside reference population"
        )
        loc = np.argwhere(mask)
        loc[:, 0] += 2
        changes.append(
            dict(
                points=loc.tolist(),
                scores=score[mask].tolist(),
                hits=offset[mask].tolist(),
                new_hits=int((offset & mask).sum()),
                new_background=int((bg & mask).sum()),
            )
        )
    return changes


def export(members, rounds, policies):
    groups = defaultdict(list)
    matched: dict[tuple, tuple] = {}
    for m in members:
        c, d = m["condition"], m["draw"]
        groups[c, d].append(m)
        if c != "C0":
            ref = (m["source_id"], d)
            identity = (m["seed"], m["off_id"], m["direction_id"])
            need(
                matched.setdefault(ref, identity) == identity,
                "Wrong adjacent comparison identity",
            )
    levels = [
        dict(rule=k, alpha=p["alpha"], threshold=p["threshold"])
        for k, p in policies.items()
    ]
    preset = next(iter(policies.values()))["preset"]
    axis = [100 * p["alpha"] for p in levels]
    need(axis == sorted(set(axis)) and 100 * preset in axis, "Invalid sweep levels")
    figure: dict[str, list[dict]] = {"rec": [], "uar": []}
    intervals = []
    paired = []
    summaries = {}
    for c in sorted({c for c, d in groups}):
        rows = [r for r in rounds if r["condition"] == c]
        fields = ["uar"] if c == "C0" else ["rec", "uar"]
        for k, p in policies.items():
            for field in fields:
                figure[field].append(
                    dict(
                        condition=c,
                        rule=k,
                        alpha_pct=p["alpha"] * 100,
                        rate_pct=series(
                            [percent(r["metrics"][k][field]) for r in rows]
                        ),
                    )
                )
        for i, (old, new) in enumerate(pairwise(policies)):
            entries = []
            for r in rows:
                d = r["draw"]
                details = [m["detail"][i] for m in groups[c, d]]
                data = {}
                for field in fields:
                    a, b = [r["metrics"][k][field] for k in (old, new)]
                    n = a["denominator"]
                    numerator = sum(
                        v["new_hits" if field == "rec" else "new_background"]
                        for v in details
                    )
                    need(
                        n == b["denominator"]
                        and b["numerator"] - a["numerator"] == numerator,
                        f"Wrong {field} increment in {c} draw {d}",
                    )
                    change = Fraction(100 * numerator, n) if n else None
                    data[field] = dict(
                        added=numerator,
                        denominator=n,
                        delta_pp=float(change) if change is not None else None,
                    )
                    summaries[c, i, d, field] = change
                entries.append(dict(draw=d, **data))
            intervals.append(
                dict(
                    condition=c,
                    old=old,
                    new=new,
                    rounds=entries,
                    delta_pp={
                        k: series([summaries[c, i, r["draw"], k] for r in rows])
                        for k in fields
                    },
                )
            )
    if {"C3", "C4"} <= {c for c, d in groups}:
        draws = sorted(d for c, d in groups if c == "C3")
        need(
            draws == sorted(d for c, d in groups if c == "C4"),
            "Missing paired sweep round",
        )
        for d in draws:
            need(
                {m["source_id"] for m in groups["C3", d]}
                == {m["source_id"] for m in groups["C4", d]},
                "Wrong sweep roster",
            )
        for i, (old, new) in enumerate(pairwise(policies)):
            contrasts = {}
            for metric in ("rec", "uar"):
                diff = []
                for d in draws:
                    a, b = [summaries[c, i, d, metric] for c in ("C3", "C4")]
                    diff.append(b - a if a is not None and b is not None else None)
                contrasts[metric] = dict(
                    draws=draws,
                    delta_pp=[float(v) if v is not None else None for v in diff],
                    summary=series(diff),
                )
            paired.append(dict(old=old, new=new, C4_minus_C3=contrasts))
    return dict(
        levels=levels,
        combinations=len(policies) * len(rounds),
        log_axis_pct=axis,
        preset_pct=100 * preset,
        point_order=["frame", "slot", "joint"],
        intervals=intervals,
        paired_intervals=paired,
        figure_D3=figure,
    )
