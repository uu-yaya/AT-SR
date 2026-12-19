"""训练集偏离量的全局分位数、来源和逐视频留一分析。不得由统计量自动选档。"""

from fractions import Fraction
from statistics import median

import numpy as np

BASIS_POINTS = (9900, 9950, 9980, 9990, 9995, 9999)
LEVELS = tuple(f"P{bp / 100:g}" for bp in BASIS_POINTS)


def rates(counts, exceed):
    frequencies = [
        Fraction(c, n) if n else None for n, c in zip(counts, exceed, strict=True)
    ]
    total = sum(exceed)
    missing = [j for j, n in enumerate(counts) if n == 0]
    reason = (
        "missing_denominator" if missing else "no_exceedance" if not total else None
    )
    norm = sum(f for f in frequencies if f is not None)
    return dict(
        n=sum(counts),
        counts=counts,
        exceed=exceed,
        total=total,
        minimum=min(exceed),
        frequencies=[float(f) if f is not None else None for f in frequencies],
        missing_joints=missing,
        reason=reason,
        weights=None
        if reason
        else [float(f / norm) for f in frequencies if f is not None],
        composition=[c / total if total else None for c in exceed],
    )


def source_summary(counts, total):
    if sum(counts.values()) != total:
        raise ValueError("Source counts differ from total exceedances")
    peak = max(counts.values(), default=0)
    contributing = sum(n > 0 for n in counts.values())
    alerts = []
    if total and contributing < 2:
        alerts.append("single_source")
    if total and peak * 2 >= total:
        alerts.append("half_or_more")
    return dict(
        counts=[dict(video=v, count=c) for v, c in counts.items()],
        contributing=contributing,
        maximum_count=peak,
        maximum_share=peak / total if total else None,
        maximum_videos=[v for v, c in counts.items() if c == peak and c],
        alerts=alerts,
    )


def thresholds(values):
    # 整数余数避免本来落在整数秩的分位点因浮点舍入偏移。
    if not len(values):
        return [None] * len(LEVELS)
    ranks = [divmod((len(values) - 1) * bp, 10000) for bp in BASIS_POINTS]
    indices = {i for i, _ in ranks} | {i + 1 for i, r in ranks if r}
    values.partition(sorted(indices))
    return [
        float(values[i] + (values[i + 1] - values[i]) * (r / 10000))
        if r
        else float(values[i])
        for i, r in ranks
    ]


def estimates(videos, *, sources=False):
    pool = np.concatenate([a for joints in videos.values() for a in joints])
    limits = thresholds(pool)
    counts = np.sum(
        [[len(a) for a in joints] for joints in videos.values()], axis=0
    ).tolist()
    # 每次留一只在保留的视频上重新求全局阈值。每个视频各关节序列已排序。
    cutoffs = [np.inf if value is None else value for value in limits]
    by_video = np.array(
        [
            [len(a) - a.searchsorted(cutoffs, side="right") for a in joints]
            for joints in videos.values()
        ]
    )
    result = []
    for k, (level, limit) in enumerate(zip(LEVELS, limits, strict=True)):
        exceed = by_video[:, :, k].sum(0).tolist()
        row = dict(level=level, threshold=limit, **rates(counts, exceed))
        if not len(pool):
            row["reason"] = "no_centers"
        if sources:
            row["sources"] = [
                dict(
                    joint=j,
                    **source_summary(dict(zip(videos, by_video[:, j, k].tolist())), c),
                )
                for j, c in enumerate(exceed)
            ]
        result.append(row)
    return result


def exact_weights(row):
    fractions = [
        Fraction(c, n) for c, n in zip(row["exceed"], row["counts"], strict=True)
    ]
    total = sum(fractions)
    return [f / total for f in fractions]


def compare(full, omitted, video):
    a, b = full["weights"], omitted["weights"]
    if a is None or b is None:
        return dict(
            excluded=video,
            **omitted,
            tvd=None,
            delta=None,
            invalid=dict(full=full["reason"], omitted=omitted["reason"]),
        )
    delta = [
        y - x for x, y in zip(exact_weights(full), exact_weights(omitted), strict=True)
    ]
    for j, (x, y) in enumerate(zip(a, b, strict=True)):
        if x > 0 and y == 0:
            full["zeroed"].append(
                dict(
                    excluded=video,
                    joint=j,
                    thresholds=[full["threshold"], omitted["threshold"]],
                    counts=[full["counts"][j], omitted["counts"][j]],
                    exceed=[full["exceed"][j], omitted["exceed"][j]],
                    weights=[x, y],
                )
            )
    return dict(
        excluded=video,
        **omitted,
        tvd=sum(map(abs, delta)) / 2,
        delta=list(map(float, delta)),
        invalid=None,
    )


def stability(rows):
    values = [r["tvd"] for r in rows if r["tvd"] is not None]
    maximum = max(values, default=None)
    return dict(
        valid=len(values),
        median=float(median(values)) if values else None,
        maximum=float(maximum) if maximum is not None else None,
        videos=[
            r["excluded"] for r in rows if maximum is not None and r["tvd"] == maximum
        ],
        invalid=[
            dict(excluded=r["excluded"], **r["invalid"]) for r in rows if r["invalid"]
        ],
    )


def tail_data(videos):
    pool = np.concatenate([a for joints in videos.values() for a in joints])
    pool.sort()
    x = np.unique(pool)
    if len(x) and x[0] > 0:
        x = np.insert(x, 0, 0.0)
    exceed = len(pool) - pool.searchsorted(x, side="right")
    return dict(
        x=x, exceed=exceed, rate=exceed / len(pool) if len(pool) else np.empty(0)
    )


def analyze(data):
    """data 以视频为键。每个视频给出按关节分开的合格中心偏离量。"""
    videos = {
        v: [np.sort(np.asarray(a, dtype=np.float64)) for a in data[v]]
        for v in sorted(data)
    }
    if len(videos) < 2 or len({len(rows) for rows in videos.values()}) != 1:
        raise ValueError("Expected aligned joints on at least two source videos")
    if any(
        a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any()
        for rows in videos.values()
        for a in rows
    ):
        raise ValueError("Deviations must be finite and nonnegative")
    full = estimates(videos, sources=True)
    for row in full:
        row["zeroed"] = []
    loo: list[dict] = []
    for video in videos:
        remaining = estimates({v: a for v, a in videos.items() if v != video})
        loo.extend(compare(a, b, video) for a, b in zip(full, remaining, strict=True))
    table = []
    for i, row in enumerate(full):
        stats = stability([r for r in loo if r["level"] == row["level"]])
        row["stability"] = stats
        row["incomplete_loo"] = stats["valid"] < len(videos)
        prev = full[i - 1]["weights"] if i else None
        weights = row["weights"]
        change = (
            None
            if prev is None or weights is None
            else [y - x for x, y in zip(prev, weights)]
        )
        row["change_from_previous"] = change
        table.append(
            dict(
                level=row["level"],
                threshold=row["threshold"],
                exceed=row["total"],
                minimum=row["minimum"],
                weights=weights,
                valid=stats["valid"],
                median_pct=None if not stats["valid"] else stats["median"] * 100,
                maximum_pct=None if not stats["valid"] else stats["maximum"] * 100,
                videos=stats["videos"],
            )
        )
    for r in loo:
        if r["tvd"] is not None:
            r["tvd_ratio"] = [r["tvd"].numerator, r["tvd"].denominator]
            r["tvd"] = float(r["tvd"])
    return dict(
        state="awaiting_confirmation", levels=full, leave_one_out=loo, table24=table
    ), tail_data(videos)
