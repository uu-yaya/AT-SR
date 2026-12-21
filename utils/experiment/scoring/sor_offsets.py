"""实验 2.1。封存的三个 Xoff 在同轮原始观测上的配对评价。"""

from math import fsum, isclose
from statistics import mean, stdev

import numpy as np

from atsr.pipeline import _config
from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from .pad_transitions import endpoint_mask


def clip(member, z, truth, outputs):
    ref, obs = truth["reference"], truth["reference_observed"]
    off, miss = truth["offset"], truth["missing"]
    need(
        np.array_equal(z["observed"], obs & ~miss & ~z["nonfinite"])
        and not np.any(off & ~z["observed"])
        and not np.any(miss & ~obs),
        "Truth and observations disagree",
    )
    untouched = obs & ~off & ~miss
    t, p, j = np.nonzero(off)
    scales, _ = torso_scales(ref, obs, COCO)
    need(
        np.all(scales[p] > 0) and np.isfinite(scales[p]).all(),
        "Invalid reference scale",
    )
    points = [
        dict(
            key=[
                member["video"],
                member["anchor"],
                int(z["persons"][slot]),
                int(joint),
                int(frame),
            ],
            token=member["token"],
            scale=float(scales[slot]),
            errors={},
        )
        for frame, slot, joint in zip(t, p, j, strict=True)
    ]
    methods = {}
    for name, out in outputs.items():
        dist = np.linalg.norm(out.after_offsets - ref, axis=-1)
        changed = untouched & (dist > 1e-6)
        error = dist[off] / scales[p]
        need(
            np.isfinite(error).all() and np.isfinite(dist[untouched]).all(),
            "Nonfinite distance",
        )
        for point, value in zip(points, error, strict=True):
            point["errors"][name] = float(value)
        methods[name] = dict(
            modified=np.argwhere(changed).tolist(),
            accepted=int(out.accepted.sum()),
            failures=int((~out.rows["available"]).sum()),
        )
    if len(outputs) == 3:
        _partition(z, truth, outputs, points, off)
    return dict(
        member=member, points=points, methods=methods, untouched=int(untouched.sum())
    )


def _partition(z, truth, outputs, points, off):
    o0, o2, fb = (outputs[k] for k in ("O0", "O2", "O-FB"))
    r = fb.rows
    index = tuple(r["idx"][:, 1:].T)
    fall = np.zeros_like(off)
    fall[index] = r["fallback_used"]
    need(
        np.array_equal(fb.after_offsets[~fall], o2.after_offsets[~fall], equal_nan=True)
        and np.array_equal(fb.after_offsets[fall], o0.after_offsets[fall]),
        "Unexpected change outside fallback",
    )
    endpoints = endpoint_mask(z)
    hit = {tuple(pos): i for i, pos in enumerate(r["idx"][:, 1:])}
    limit = _config()["offset"]["max_span"]
    for point, loc in zip(points, np.argwhere(off).tolist(), strict=True):
        t, p, j = loc
        i = hit.get(tuple(loc))
        if i is None:
            point.update(group="missed")
            continue
        both = bool(r["bilateral"][i])
        span = int(r["span"][i])
        a = bool(
            both and span <= limit and o0.accepted[t, p, j] and o2.accepted[t, p, j]
        )
        b = bool(both and span > limit and o0.accepted[t, p, j])
        need(b == fall[t, p, j] and not (a and b), "Fallback membership differs")
        point.update(
            span=span if both else None,
            alarm_index=i,
            left=int(r["left"][i]),
            right=int(r["right"][i]),
        )
        e = point["errors"]
        if a:
            used = []
            for q in (t - 1, t + 1):
                if z["filled"][q, p, j] and t in (
                    z["left_frame"][q, p, j],
                    z["right_frame"][q, p, j],
                ):
                    used.append(
                        dict(
                            frame=q,
                            origin="artificial"
                            if truth["missing"][q, p, j]
                            else "native",
                        )
                    )
            need(bool(used) == endpoints[t, p, j], "Inconsistent endpoint")
            gap = float(
                np.linalg.norm(o2.after_offsets[t, p, j] - o0.after_offsets[t, p, j])
            )
            point.update(
                group="endpoint" if used else "other",
                dependencies=used,
                candidate_distance=gap,
                delta=e["O2"] - e["O0"],
            )
        elif b:
            point.update(group="fallback", delta=e["O-FB"] - e["O2"])
        else:
            point.update(group="no_side" if not both else "failed")


def closest(points):
    """偶数样本的两个中央值均为最近值。直接取这两种值，避免中点舍入。"""
    values = sorted(p["delta"] for p in points)
    centre = {values[(len(values) - 1) // 2], values[len(values) // 2]}
    return min((p for p in points if p["delta"] in centre), key=lambda p: p["key"])


def restore(count, n, local):
    return None if not n else (count / n) * local if count else 0.0


def paired(points, a, b):
    n = len(points)
    left = fsum(p["errors"][a] for p in points)
    right = fsum(p["errors"][b] for p in points)
    return dict(
        n=n,
        A=left / n if n else None,
        B=right / n if n else None,
        sum_A=left,
        sum_B=right,
        delta=mean(p["delta"] for p in points) if n else None,
        reason=None if n else "empty_group",
    )


def round_result(clips):
    first = clips[0]["member"]
    points = [p for c in clips for p in c["points"]]
    n = len(points)
    u = sum(c["untouched"] for c in clips)
    d6 = {}
    for name in sorted(clips[0]["methods"]):
        num = fsum(p["errors"][name] for p in points)
        modified = sum(len(c["methods"][name]["modified"]) for c in clips)
        d6[name] = dict(
            nmeoff=dict(
                numerator=num,
                denominator=n,
                value=num / n if n else None,
                reason=None if n else "no_offsets",
            ),
            umr=dict(
                numerator=modified,
                denominator=u,
                percent=100 * modified / u if u else None,
                reason=None if u else "no_untouched",
            ),
        )
    result = dict(
        condition=first["condition"],
        draw=first["draw"],
        seed=first["seed"],
        clips=len(clips),
        offsets=n,
        D6=d6,
    )
    if len(d6) < 3:
        return result
    end = [p for p in points if p["group"] == "endpoint"]
    other = [p for p in points if p["group"] == "other"]
    fall = [p for p in points if p["group"] == "fallback"]
    size = len(end) + len(other)
    local = paired(fall, "O2", "O-FB")
    overall = (
        mean(p["errors"]["O-FB"] - p["errors"]["O2"] for p in points) if n else None
    )
    restored = restore(len(fall), n, local["delta"])
    if overall is not None:
        need(
            isclose(restored, overall, rel_tol=1e-12, abs_tol=1e-14)
            and isclose(
                overall,
                d6["O-FB"]["nmeoff"]["value"] - d6["O2"]["nmeoff"]["value"],
                rel_tol=1e-12,
                abs_tol=1e-14,
            ),
            "D6 fallback identity differs",
        )
    result.update(
        D5a=dict(
            all=paired(end + other, "O0", "O2"),
            endpoint=paired(end, "O0", "O2"),
            endpoint_percent=100 * len(end) / size if size else None,
            non_endpoint=dict(
                different=sum(p["candidate_distance"] > 1e-6 for p in other),
                total=len(other),
            ),
        ),
        D5b=dict(local, percent=100 * len(fall) / n if n else None, denominator=n),
        fallback_ratio=len(fall) / n if n else None,
        overall_delta=overall,
        restored_delta=restored,
        missing_side=sum(p["group"] == "no_side" for p in points),
    )
    return result


def stats(rows, get):
    valid = [(r["draw"], get(r)) for r in rows if get(r) is not None]
    values = [v for _, v in valid]
    return dict(
        n=len(valid),
        draws=[d for d, _ in valid],
        mean=mean(values) if values else None,
        sd=stdev(values) if len(values) > 1 else None,
        status="multiple" if len(values) > 1 else "single" if values else "undefined",
    )


def direction(rows, get):
    vals = [get(r) for r in rows if get(r) is not None]
    return dict(
        stats(rows, get),
        negative=sum(x < 0 for x in vals),
        equal=vals.count(0),
        positive=sum(x > 0 for x in vals),
    )


def summary(clips):
    grouped: dict[tuple, list] = {}
    for c in clips:
        key = (c["member"]["condition"], c["member"]["draw"])
        grouped.setdefault(key, []).append(c)
    rounds = [round_result(grouped[k]) for k in sorted(grouped)]
    result: dict = dict(rounds=rounds, conditions={})
    paired_run = len(rounds[0]["D6"]) == 3
    hypotheses = []
    figure = []
    for condition in sorted({r["condition"] for r in rounds}):
        rows = [r for r in rounds if r["condition"] == condition]
        d6 = {
            m: dict(
                nmeoff=stats(rows, lambda r: r["D6"][m]["nmeoff"]["value"]),
                umr_percent=stats(rows, lambda r: r["D6"][m]["umr"]["percent"]),
            )
            for m in rows[0]["D6"]
        }
        tables = result["conditions"][condition] = dict(D6=d6)
        if not paired_run:
            continue

        def panel(get):
            return {k: stats(rows, lambda r: get(r)[k]) for k in ("A", "B", "delta")}

        endpoint = panel(lambda r: r["D5a"]["endpoint"])
        fallback = panel(lambda r: r["D5b"])
        tables.update(
            D5a=dict(
                all=panel(lambda r: r["D5a"]["all"]),
                endpoint=endpoint,
                endpoint_percent=stats(rows, lambda r: r["D5a"]["endpoint_percent"]),
            ),
            D5b=fallback,
            overall_delta=stats(rows, lambda r: r["overall_delta"]),
        )
        hypotheses.append(
            dict(
                condition=condition,
                H5a=direction(rows, lambda r: r["D5a"]["endpoint"]["delta"]),
                H5b=direction(rows, lambda r: r["D5b"]["delta"]),
            )
        )
        if condition not in ("C5", "C6"):
            continue
        group = "endpoint" if condition == "C5" else "fallback"
        sample = None
        for row in rows:
            pool = [
                p
                for c in grouped[condition, row["draw"]]
                for p in c["points"]
                if p["group"] == group
            ]
            if pool:
                sample = dict(closest(pool), draw=row["draw"])
                break
        figure.append(
            dict(
                condition=condition,
                a=endpoint,
                b=fallback,
                group=group,
                case=sample,
                status="selected" if sample else "empty_group",
                counts=[
                    dict(
                        draw=r["draw"],
                        a=r["D5a"]["endpoint"]["n"],
                        a_percent=r["D5a"]["endpoint_percent"],
                        b=r["D5b"]["n"],
                        b_percent=r["D5b"]["percent"],
                    )
                    for r in rows
                ],
            )
        )
    if paired_run:
        result.update(hypotheses=hypotheses, figure_D5=figure)
    return result
