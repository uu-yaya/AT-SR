"""D7。只在同轮、同一共同集合比较三个分数，半胜按整数累计。"""

from fractions import Fraction
from collections import Counter

import numpy as np

from atsr.pipeline import _config
from utils.io import need
from .sor_offsets import direction, stats
from .sor_quality import EPS, category, evaluation, gains

SCORES = ("pad", "ext", "abs")
COUNTS = (
    "offsets",
    "missed",
    "no_candidate",
    "no_evidence",
    "common",
    "beneficial",
    "neutral",
    "harmful",
)


def auc(pos, neg):
    n = np.sort(np.asarray(neg, dtype=np.float64))
    need(
        len(pos) > 0 and len(n) > 0 and np.isfinite(pos).all() and np.isfinite(n).all(),
        "Expected finite scores of both classes",
    )
    halfwins = int(n.searchsorted(pos, "left").sum()) + int(
        n.searchsorted(pos, "right").sum()
    )
    return Fraction(halfwins, 2 * len(pos) * len(n))


def _round(clips):
    points = [p for c in clips for p in c["points"]]
    labels = Counter(category(p["gain"]) for p in points)
    positive = [p for p in points if category(p["gain"]) == "beneficial"]
    negative = [p for p in points if category(p["gain"]) == "harmful"]
    r = {k: sum(c[k] for c in clips) for k in COUNTS[:4]}
    r.update(
        condition=clips[0]["condition"],
        draw=clips[0]["draw"],
        common=len(points),
        **{k: labels[k] for k in COUNTS[5:]},
    )
    need(
        r["offsets"] == sum(r[k] for k in COUNTS[1:5])
        and sum(r[k] for k in COUNTS[5:]) == len(points),
        "D7 population mismatch",
    )
    missing = [k for k in ("beneficial", "harmful") if not r[k]]
    r.update(
        reason="missing " + ",".join(missing) if missing else None,
        pairs=len(positive) * len(negative),
    )
    for name in SCORES:
        r[name] = (
            None
            if missing
            else auc([p[name] for p in positive], [p[name] for p in negative])
        )
    r["delta"] = None if missing else r["ext"] - r["pad"]
    return r


def _decimal(d):
    return {k: float(v) if isinstance(v, Fraction) else v for k, v in d.items()}


def _case(points, label):
    subset = [p for p in points if category(p["gain"]) == label]
    if not subset:
        return None
    first = min(p["draw"] for p in subset)
    subset = sorted(
        (p for p in subset if p["draw"] == first), key=lambda p: (p["gain"], p["key"])
    )
    n = len(subset)
    middle = {subset[(n - 1) // 2]["gain"], subset[n // 2]["gain"]}
    return min((p for p in subset if p["gain"] in middle), key=lambda p: p["key"])


def summary(clips):
    grouped: dict[tuple, list] = {}
    for c in clips:
        grouped.setdefault((c["condition"], c["draw"]), []).append(c)
    rows = [_round(grouped[key]) for key in sorted(grouped)]
    tables = []
    for condition in sorted({r["condition"] for r in rows}):
        sub = [r for r in rows if r["condition"] == condition]
        valid = [r for r in sub if r["delta"] is not None]
        values = {
            name: _decimal(stats(sub, lambda r: r[name])) for name in (*SCORES, "delta")
        }
        above = direction(valid, lambda r: r["ext"] - Fraction(1, 2))
        delta = direction(valid, lambda r: r["delta"])
        h = dict(
            ext_above_half=_decimal(above),
            delta=_decimal(delta),
            both=sum(r["ext"] > Fraction(1, 2) and r["delta"] > 0 for r in valid),
            n=len(valid),
            both_means_positive=bool(above["mean"] > 0 and delta["mean"] > 0)
            if valid
            else None,
        )
        tables.append(
            dict(
                condition=condition,
                H6a=h,
                **values,
                **{k: sum(r[k] for r in sub) for k in COUNTS},
            )
        )
    preferred = next(
        (t for t in tables if t["condition"] == "C5" and t["common"]),
        next((t for t in tables if t["common"]), tables[0]),
    )
    selected = [
        p
        for c in clips
        if c["condition"] == preferred["condition"]
        for p in c["points"]
    ]
    density = dict(
        condition=preferred["condition"],
        samples=selected,
        no_evidence=preferred["no_evidence"],
        x="ext",
        y="gain",
        lines=[-EPS, 0, EPS],
        threshold=_config()["gate"]["threshold"],
        cases={label: _case(selected, label) for label in COUNTS[5:]},
    )
    return dict(
        rounds=[_decimal(r) for r in rows],
        D7=tables,
        figure_D6a=dict(
            chance=0.5,
            points=[{k: t[k] for k in ("condition", *SCORES, "delta")} for t in tables],
        ),
        density=density,
        write_back=False,
    )


def summarize(base, prepared, members, runs, output, rec):
    run, results = runs["BLCE"]
    clips = []
    for m, info, z, truth, scales in evaluation(base, prepared, members, rec):
        k = m["token"]
        d = output(run, m, "BLCE", results[k])
        off = truth["offset"]
        hit = off[tuple(d["idx"][:, 1:].T)]
        count = Counter(d["evidence_status"][hit])
        points = []
        for i, delta in gains(z, truth, scales, d).items():
            if d["evidence_status"][i] == "no_evidence":
                continue
            t, p, j = map(int, d["idx"][i, 1:])
            scores = {s: float(d["score" if s == "pad" else s][i]) for s in SCORES}
            need(
                all(np.isfinite(v) for v in scores.values()),
                "Invalid score in common set",
            )
            points.append(
                dict(
                    token=k,
                    condition=info["condition"],
                    draw=info["draw"],
                    key=[info["video"], info["anchor"], int(z["persons"][p]), j, t],
                    alarm_index=i,
                    **delta,
                    **scores,
                )
            )
        need(len(points) == count["finite"], "D7 common set differs")
        clips.append(
            dict(
                info,
                points=points,
                offsets=int(off.sum()),
                missed=int(off.sum() - hit.sum()),
                no_candidate=count["no_candidate"],
                no_evidence=count["no_evidence"],
            )
        )
    return clips, summary(clips)
