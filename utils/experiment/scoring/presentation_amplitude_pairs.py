"""D4(b) 只在合成归档内按实际缺口回查 C4。逐点、逐轮保留三种分母。"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite
from statistics import mean, median, stdev

import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp

GROUPS = ("endpoint", "nonendpoint")
RATIOS = ("base_rec", "compound_rec", "decrease", "crossing", "loss")
COMPOUNDS = ("C5", "C6")
GAP_COLUMNS = "slot joint frame start end artificial left right left_weight right_weight kind".split()
ARTIFICIAL_COLUMNS = ["gap_index", "left", "right"]


def same(x, y, where):
    need(fp(x) == fp(y), f"{where} 不符")


def fields(row, where, **expected):
    for k, v in expected.items():
        need(k in row, f"{where} 缺 {k}")
        same(row[k], v, f"{where}/{k}")


def percentage(n, d):
    return Fraction(100 * n, d) if d else None


def series(values):
    valid = [v for v in values if v is not None]
    n = len(valid)
    return dict(
        valid=n,
        mean=float(mean(valid)) if n else None,
        sd=stdev(valid) if n > 1 else None,
        state="undefined" if not n else "single" if n == 1 else "mean",
        reason=None if n else "zero_denominator",
    )


def gap_index(z, base_observed, ordered, where):
    """按当前复合条件的全部显式缺口查最近观测，人工缺失另建索引。"""
    obs = z["observed"]
    mask = z["explicit_missing"]
    need(
        mask.shape == obs.shape == base_observed.shape
        and mask.dtype == obs.dtype == bool
        and not (mask & obs).any()
        and not (obs & ~base_observed).any(),
        where + " 观测掩码冲突",
    )
    injected = base_observed & ~obs
    need(not (injected & ~mask).any(), where + " 人工缺失不在显式缺口内")
    index = {tuple(p): i for i, p in enumerate(ordered)}
    refs, artificial = defaultdict(list), defaultdict(list)
    used = set()
    gaps, rows = [], []
    for t, s, j in np.argwhere(mask).tolist():
        start = end = t
        while start > 0 and mask[start - 1, s, j]:
            start -= 1
        while end < 19 and mask[end + 1, s, j]:
            end += 1
        lo = next((u for u in range(start - 1, -1, -1) if obs[u, s, j]), -1)
        hi = next((u for u in range(end + 1, 20) if obs[u, s, j]), -1)
        kind = (int(lo >= 0) + 2 * int(hi >= 0)) or 4
        need(
            [
                int(z[k][t, s, j])
                for k in ("left_frame", "right_frame", "gap_length", "gap_kind")
            ]
            == [lo, hi, end - start + 1, kind],
            f"{where} 缺口端点错误 {(s, j, t)}",
        )
        wl, wr = (
            ((hi - t) / (hi - lo), (t - lo) / (hi - lo))
            if kind == 3
            else (float(lo >= 0), float(hi >= 0))
        )
        i = len(gaps)
        added = bool(injected[t, s, j])
        gaps.append([s, j, t, start, end, added, lo, hi, wl, wr, kind])
        if added:
            rows.append([i, lo, hi])
        for u in (lo, hi):
            if u < 0:
                continue
            point = (s, j, u)
            used.add(point)
            if point in index:
                n = index[point]
                refs[str(n)].append(i)
                if added:
                    artificial[str(n)].append(i)
    ends = set(map(int, refs))
    injected_ends = set(map(int, artificial))
    return dict(
        gaps=gaps,
        used=[list(p) for p in sorted(used)],
        endpoint=sorted(ends),
        references=dict(refs),
        artificial_rows=rows,
        artificial_references=dict(artificial),
        shared=sorted(ends & injected_ends),
        mcti_only=sorted(ends - injected_ends),
        artificial_only=sorted(injected_ends - ends),
    )


def change(base, other, gate):
    """分数配对只要求两个中心分数有效。邻帧无效仍可能有可比较的中心。"""
    excluded = []
    for label, point in (("C4", base), ("compound", other)):
        code = point["reasons"][1]
        x = point["score"]
        if code or x is None or not isfinite(x):
            excluded.append(f"{label}:{code or 'nonfinite'}")
    valid = not excluded
    above = valid and base["score"] > gate
    fallen = valid and base["score"] > other["score"]
    hit = base["state"] == 3
    after = other["state"] == 3
    return dict(
        score_delta=other["score"] - base["score"] if valid else None,
        unpaired=excluded,
        above=above,
        crossed=above and other["score"] <= gate,
        decreased=fallen,
        base_hit=hit,
        destination=other["state"],
        lost=hit and not after,
        gained=not hit and after,
        intersection=fallen and hit and not after,
    )


def append_pairs(clip, gate, groups):
    """先按位置键匹配同轮成员。C5 和 C6 各取本次缺口端点，不共享分组。"""
    members = clip["members"]
    c4 = members["C4"]
    for c in COMPOUNDS:
        other = members[c]
        ends = set(other["gaps"]["endpoint"])
        for i, (ref, x, y) in enumerate(
            zip(clip["ordered"], c4["points"], other["points"], strict=True)
        ):
            group = "endpoint" if i in ends else "nonendpoint"
            event = change(x, y, gate)
            location = [c4["video"], c4["anchor"], c4["draw"], *ref["point"]]
            fields(y, f"{c}/{location}", xy=x["xy"], group=group, change=event)
            groups[c, c4["draw"], group].append(
                dict(
                    location=location,
                    offset_index=i,
                    base=c4["token"],
                    compound=other["token"],
                    gap_indices=other["gaps"]["references"].get(str(i), []),
                    group=group,
                    **event,
                )
            )


def counts(rows):
    n = len(rows)
    paired = [r for r in rows if not r["unpaired"]]
    above = [r for r in paired if r["above"]]
    hits = [r for r in rows if r["base_hit"]]
    lost = [r for r in hits if r["lost"]]
    after = sum(r["destination"] == 3 for r in rows)
    gained = sum(r["gained"] for r in rows)
    need(after - len(hits) == gained - len(lost), "按组计算的净变化不平衡")
    totals = dict(
        base_rec=[len(hits), n],
        compound_rec=[after, n],
        decrease=[sum(r["decreased"] for r in paired), len(paired)],
        crossing=[sum(r["crossed"] for r in above), len(above)],
        loss=[len(lost), len(hits)],
    )

    def reasons(source):
        return dict(Counter(" + ".join(r["unpaired"]) for r in source if r["unpaired"]))

    def value(a, b):
        return float(percentage(a, b)) if b else None

    lost_unpaired = sum(bool(r["unpaired"]) for r in lost)
    return dict(
        **totals,
        percent={k: value(*v) for k, v in totals.items()},
        undefined={k: "zero_denominator" for k, (_, d) in totals.items() if not d},
        delta_pp=value(gained - len(lost), n),
        destinations=[sum(r["destination"] == i for r in hits) for i in range(4)],
        gained=gained,
        paired=len(paired),
        unpaired=n - len(paired),
        unpaired_reasons=reasons(rows),
        lost_unpaired_reasons=reasons(lost),
        lost_paired=len(lost) - lost_unpaired,
        lost_unpaired=lost_unpaired,
        median_score_delta=median(r["score_delta"] for r in paired) if paired else None,
        intersection=sum(r["intersection"] for r in lost),
    )


def aggregate(rounds):
    out = {}
    for name in RATIOS:
        pairs = [r[name] for r in rounds]
        out[name] = dict(
            **series([percentage(*pair) for pair in pairs]),
            rounds=len(rounds),
            check_sum=[sum(col) for col in zip(*pairs, strict=True)],
        )
    net = [
        percentage(r["compound_rec"][0] - r["base_rec"][0], r["base_rec"][1])
        for r in rounds
    ]
    return dict(
        **out,
        delta_pp=series(net),
        median_score_delta=series([r["median_score_delta"] for r in rounds]),
        destinations=[sum(r["destinations"][i] for r in rounds) for i in range(4)],
        totals={
            k: sum(r[k] for r in rounds)
            for k in (
                "paired",
                "unpaired",
                "gained",
                "lost_paired",
                "lost_unpaired",
                "intersection",
            )
        },
    )


def compare_groups(clips, result, gate, seeds):
    fields(
        result, "D4(b)", gap_columns=GAP_COLUMNS, artificial_columns=ARTIFICIAL_COLUMNS
    )
    groups = defaultdict(list)
    for clip in clips:
        append_pairs(clip, gate, groups)
    data = {}
    for c in COMPOUNDS:
        saved = result["comparisons"][c]
        rounds, points, gaps = [], [], []
        for d, seed in enumerate(seeds, 1):
            by_group = {g: groups[c, d, g] for g in GROUPS}
            totals = {g: counts(rows) for g, rows in by_group.items()}
            points.append(dict(draw=d, seed=seed, groups=by_group))
            end, other = [percentage(*totals[g]["compound_rec"]) for g in GROUPS]
            gap = other - end if end is not None and other is not None else None
            gaps.append(float(gap) if gap is not None else None)
            row = dict(draw=d, seed=seed, groups=totals, gap_pp=gaps[-1])
            fields(saved["rounds"][d - 1], f"{c}/{d} 端点逐轮", **row)
            rounds.append(row)
        summary = {g: aggregate([r["groups"][g] for r in rounds]) for g in GROUPS}
        need(len(saved["rounds"]) == 3, f"{c} 轮数错误")
        fields(saved, c + " 分组表", groups=summary, gap_pp=series(gaps))
        same(
            result["figure"][c],
            {
                g: {k: v[k] for k in ("base_rec", "compound_rec", "delta_pp")}
                for g, v in summary.items()
            },
            c + " 端点图",
        )
        data[c] = dict(
            rounds=rounds, points=points, groups=summary, gap_pp=series(gaps)
        )
    return data
