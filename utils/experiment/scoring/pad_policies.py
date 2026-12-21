"""阶段 B。部位按当轮全部偏移点计算贡献，跨幅度仅比较共同有效轮。"""

from fractions import Fraction
from statistics import mean
import numpy as np
from utils.io import need
from utils.readers.pad_parts import parts
from .pad_metrics import series

COLUMNS = (
    "offsets",
    "hits_G",
    "hits_J",
    "background",
    "alarms_background_G",
    "alarms_background_J",
    "changed",
)


def groups(counts, joints):
    layout = parts(joints)
    need(
        counts.shape == (len(joints), len(COLUMNS))
        and counts.dtype.kind in "iu"
        and (counts >= 0).all(),
        "Invalid joint counts",
    )
    n = int(counts[:, 0].sum())
    need(
        (counts[:, 1:3] <= counts[:, 0:1]).all()
        and (counts[:, 4:6] <= counts[:, 3:4]).all(),
        "Invalid hits",
    )
    result = []
    for part, indices in layout.items():
        row = counts[indices].sum(axis=0).tolist()
        m, g, j, u, ag, aj, _ = row
        result.append(
            dict(
                part=part,
                joints=indices,
                **dict(zip(COLUMNS, row, strict=True)),
                rec_G=g / m if m else None,
                rec_J=j / m if m else None,
                uar_G=ag / u if u else None,
                uar_J=aj / u if u else None,
                contribution_pp=100 * (g - j) / n if n else None,
            )
        )
    need(
        sum(r["hits_G"] - r["hits_J"] for r in result)
        == int(counts[:, 1].sum()) - int(counts[:, 2].sum()),
        "Wrong contribution total",
    )
    return result


def cross(counts, a, b):
    draws = {d for c, d in counts if c == a}
    need(draws and draws == {d for c, d in counts if c == b}, "Missing paired round")
    signed = []
    details = []
    for d in sorted(draws):
        n, g, j = counts[a, d]
        m, h, k = counts[b, d]
        need(
            n == m and all(0 <= x <= n for x in (g, j, h, k)),
            "Mismatch of paired denominators",
        )
        if not n:
            details.append(
                dict(
                    draw=d, denominator=0, first_pp=None, second_pp=None, delta_pp=None
                )
            )
            continue
        left = Fraction(100 * (g - j), n)
        right = Fraction(100 * (h - k), n)
        signed.append((left, right))
        details.append(
            dict(
                draw=d,
                denominator=n,
                first_pp=float(left),
                second_pp=float(right),
                delta_pp=float(right - left),
            )
        )
    means = [mean(axis) for axis in zip(*signed)] if signed else []
    return dict(
        conditions=[a, b],
        draws=details,
        delta_pp=series([b - a for a, b in signed]),
        signed_gap_pp=list(map(float, means)) if means else [None, None],
        absolute_gap_pp=[float(abs(v)) for v in means] if means else [None, None],
        reversal=means[0] * means[1] < 0 if means else None,
    )


def clip(z, offset, background, g, j, policies):
    from utils.io import bits

    score = z["score"]
    low = np.minimum(policies["G"]["threshold"], policies["J"]["threshold"])
    high = np.maximum(policies["G"]["threshold"], policies["J"]["threshold"])
    changed = g ^ j
    expected = z["peak"] & (score > low) & (score <= high)
    need(
        np.array_equal(changed, expected) and np.array_equal(g, z["alarm"]),
        "Wrong changed interval",
    )
    coords = np.argwhere(changed)
    coords[:, 0] += 2
    counts = np.stack(
        [
            field.sum((0, 1))
            for field in (
                offset,
                g & offset,
                j & offset,
                background,
                g & background,
                j & background,
                changed,
            )
        ],
        axis=-1,
    )
    return dict(
        joint_counts=counts.tolist(),
        offset_digest=bits(offset),
        changes=np.column_stack(
            [coords, g[changed], j[changed], offset[changed]]
        ).tolist(),
    )


def aggregate(members, names):
    counts = np.sum([m["detail"]["joint_counts"] for m in members], axis=0)
    by_part = groups(counts, names)
    n, hg, hj, b, ag, aj, changed = counts.sum(0).tolist()
    need(
        sum(len(m["detail"]["changes"]) for m in members) == changed,
        "Missing changed points",
    )
    for rule, hits, alerts in (("G", hg, ag), ("J", hj, aj)):
        rows = [m["metrics"][rule] for m in members]
        for metric, num, den in (
            ("rec", hits, n),
            ("uar", alerts, b),
            ("prec", hits, hits + alerts),
        ):
            need(
                sum(r[metric]["numerator"] for r in rows) == num
                and sum(r[metric]["denominator"] for r in rows) == den,
                "Joint counts differ from point totals",
            )
    return dict(
        members=len(members),
        joint_counts=counts.tolist(),
        parts=by_part,
        offsets=n,
        hits_G=hg,
        hits_J=hj,
        delta_pp=100 * (hg - hj) / n if n else None,
    )


def export(members, rounds, names):
    from collections import defaultdict
    from ..inputs.acceptance import compare
    from .pad_metrics import percent

    linked: dict[tuple, tuple] = {}
    grouped = defaultdict(list)
    by_video = defaultdict(list)
    for m in members:
        condition, draw = m["condition"], m["draw"]
        grouped[condition, draw].append(m)
        by_video[condition, draw, m["video"]].append(m)
        if condition != "C0":
            identity = (m["video"], m["anchor"], draw)
            point_set = (
                m["source_id"],
                m["seed"],
                m["off_id"],
                m["direction_id"],
                m["detail"]["offset_digest"],
            )
            compare(
                f"paired points {identity}",
                point_set,
                linked.setdefault(identity, point_set),
            )
    table = []
    per_round = []
    numerators = {}
    for (condition, draw), items in grouped.items():
        stats = aggregate(items, names)
        if condition != "C0":
            numerators[condition, draw] = (
                stats["offsets"],
                stats["hits_G"],
                stats["hits_J"],
            )
            per_round.append(dict(condition=condition, draw=draw, **stats))
    conditions = sorted({c for c, d in grouped})
    for condition in conditions:
        rows = [r for r in rounds if r["condition"] == condition]
        metrics = ["cov", "uar"] if condition == "C0" else ["cov", "rec", "prec", "uar"]
        for rule in ("G", "J"):
            cells = {
                k: series([percent(r["metrics"][rule][k]) for r in rows])
                for k in metrics
            }
            table.append(dict(condition=condition, strategy=rule, metrics=cells))
    videos = [
        dict(condition=c, draw=d, video=v, **aggregate(items, names))
        for (c, d, v), items in by_video.items()
    ]
    pairs = {
        f"{b}_minus_{a}": cross(numerators, a, b)
        for a, b in (("C3", "C4"), ("C4", "C5"), ("C4", "C6"))
        if {a, b} <= set(conditions)
    }
    differences = strategy_summary(per_round, names)
    return dict(
        differences=differences,
        joints=names,
        columns=COLUMNS,
        changes=["frame", "slot", "joint", "G", "J", "offset"],
        table_D3=table,
        table_unit="percent",
        by_round=per_round,
        by_video=videos,
        paired=pairs,
    )


def strategy_summary(per_round, names):
    groups_by_name = parts(names)
    result = {}
    for condition in sorted({r["condition"] for r in per_round}):
        if condition == "C0":
            continue
        items = [r for r in per_round if r["condition"] == condition]
        need(len({r["draw"] for r in items}) == len(items), "Repeated strategy round")
        result[condition] = dict(
            delta_pp=series(
                [
                    Fraction(100 * (r["hits_G"] - r["hits_J"]), r["offsets"])
                    if r["offsets"]
                    else None
                    for r in items
                ]
            ),
            contribution_pp={
                group: series([r["parts"][i]["contribution_pp"] for r in items])
                for i, group in enumerate(groups_by_name)
            },
        )
    return result
