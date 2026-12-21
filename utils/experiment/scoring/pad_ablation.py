"""D2 主比较及只在评分侧使用的两项分组。"""

from collections import defaultdict, Counter
from fractions import Fraction
import numpy as np
from utils.io import need
from .pad_metrics import percent, series
from ..predict import pad_components as comp
from utils.readers.anatomy import torso_scales


def medsub(background, can, full, removed, alarm_full, alarm_removed):
    common = background & can
    diff = full[common] - removed[common]
    need(np.isfinite(diff).all(), "Invalid paired score")
    return diff, dict(
        background=int(background.sum()),
        common=len(diff),
        full=int((background & alarm_full).sum()),
        removed=int((background & alarm_removed).sum()),
    )


def classes(value, cutoff, positive=False):
    valid = np.isfinite(value)
    if positive:
        valid &= value > 0
    labels = ("small", "large") if positive else ("low", "high")
    return {
        labels[0]: valid & (value < cutoff),
        labels[1]: valid & (value >= cutoff),
        "invalid": ~valid,
    }


def detail(z, truth, alarms, policies, group, holder):
    frames = z["frames"]
    bg = (truth["reference_observed"] & ~truth["missing"] & ~truth["offset"])[frames]
    off = truth["offset"][frames]
    result: dict[str, object] = {}
    if "ScaleNorm" in alarms:
        scale = comp.variant(z, "ScaleNorm")
        diffs = comp.peak_differences(z, scale)
        for row in diffs:
            point = (row["frame"] - 2, row["slot"], row["joint"])
            for side, key in (("pixel", "ScaleNorm"), ("full", "Full")):
                limit = (
                    policies["ScaleNorm"]["threshold"]
                    if side == "pixel"
                    else policies["ScaleNorm"]["full_threshold"]
                )
                row[side].update(
                    threshold=limit, alarm=bool(alarms.get(key, z["alarm"])[point])
                )
        result.update(
            peak_differences=diffs,
            full_only=sum(v["full"]["peak"] for v in diffs),
            pixel_only=sum(v["pixel"]["peak"] for v in diffs),
        )
    if not group:
        return result
    kind = group["kind"]
    cutoff = group["threshold"]
    if kind == "reference_norm":
        values, _ = comp.group_samples(z, kind, group["joints"])
        alt = comp.variant(z, "MedSub")["scores"][1:-1]
        counts = {}
        for label, selection in classes(values, cutoff).items():
            diff, counts[label] = medsub(
                bg & selection[:, :, None],
                z["can"],
                z["score"],
                alt,
                alarms["Full"],
                alarms["MedSub"],
            )
            holder[label].append(diff)
    else:
        values, _ = torso_scales(
            truth["reference"], truth["reference_observed"], group["joints"]
        )
        counts = {}
        for label, selection in classes(values, cutoff, True).items():
            pos = off & selection[None, :, None]
            clean = bg & selection[None, :, None]
            counts[label] = dict(offsets=int(pos.sum()), background=int(clean.sum()))
            for k, a in alarms.items():
                counts[label][k + "_hits"] = int((pos & a).sum())
                counts[label][k + "_alerts"] = int((clean & a).sum())
    reference = values.astype(object)
    reference[~np.isfinite(values)] = None
    result.update(groups=counts, reference=reference.tolist())
    return result


def ratio(n, d):
    return Fraction(100 * int(n), int(d)) if d else None


def delta(x, y):
    return x - y if x is not None and y is not None else None


def number(value):
    return float(value) if value is not None else None


def pooled(rows, label):
    group: Counter[str] = Counter()
    for m in rows:
        group.update(m["detail"]["groups"][label])
    return dict(group)


def med_table(items, holder):
    table = []
    for label in ("low", "high", "invalid"):
        c = pooled(items, label)
        values = np.concatenate(holder[label])
        need(len(values) == c["common"], "Wrong paired median denominator")
        med = float(np.median(values)) if len(values) else None
        a, b = (ratio(c[k], c["background"]) for k in ("full", "removed"))
        table.append(
            dict(
                group=label,
                **c,
                median_score_difference=med,
                full_uar_pct=number(a),
                removed_uar_pct=number(b),
                delta_uar_pp=number(delta(a, b)),
                score_decreased=med < 0 if med is not None else None,
                alarm_rate_decreased=a < b if a is not None else None,
            )
        )
    return table


def scale_round(members):
    rates = {}
    groups = {}
    methods = ("Full", "ScaleNorm")
    for label in ("small", "large", "invalid"):
        g = groups[label] = pooled(members, label)
        for name, n, d in (("rec", "hits", "offsets"), ("uar", "alerts", "background")):
            a, b = [ratio(g[k + "_" + n], g[d]) for k in methods]
            rates[label, name] = delta(a, b)
            g[name] = dict(
                full_pct=number(a), removed_pct=number(b), delta_pp=number(delta(a, b))
            )
            if name == "rec":
                for k, v in zip(methods, [a, b]):
                    rates[label, k] = v
    gaps = []
    for k in methods:
        diff = delta(rates["large", k], rates["small", k])
        gaps.append(abs(diff) if diff is not None else None)
    change = delta(*gaps)
    large = rates["large", "rec"]
    return dict(
        groups=groups,
        full_gap_pp=number(gaps[0]),
        removed_gap_pp=number(gaps[1]),
        gap_delta_pp=number(change),
        narrowed_with_large_drop=(change < 0 and large < 0)
        if change is not None
        else None,
    )


def scale_table(items):
    buckets = defaultdict(list)
    for m in items:
        buckets[m["condition"], m["draw"]].append(m)
    table = []
    for c in sorted({c for c, d in buckets}):
        rows = [
            dict(draw=d, **scale_round(buckets[k, d]))
            for k, d in sorted(buckets)
            if k == c
        ]
        by_group = {
            g: {
                metric: {
                    k: series([r["groups"][g][metric][k] for r in rows])
                    for k in ("full_pct", "removed_pct", "delta_pp")
                }
                for metric in ("rec", "uar")
            }
            for g in ("small", "large", "invalid")
        }
        valid = [r for r in rows if r["gap_delta_pp"] is not None]
        small = series([r["groups"]["small"]["rec"]["delta_pp"] for r in valid])
        large = series([r["groups"]["large"]["rec"]["delta_pp"] for r in valid])
        gap = series([r["gap_delta_pp"] for r in valid])
        table.append(
            dict(
                condition=c,
                rounds=rows,
                groups=by_group,
                paired_small_delta_pp=small,
                paired_large_delta_pp=large,
                mean_gap_shrank_with_large_drop=bool(
                    gap["mean"] < 0 and large["mean"] < 0
                )
                if valid
                else None,
                **{
                    k: series([r[k] for r in rows])
                    for k in ("full_gap_pp", "removed_gap_pp", "gap_delta_pp")
                },
            )
        )
    return table


def export(members, rounds, policies, group, holder):
    table = []
    paired = []
    figure = []
    for c in sorted({r["condition"] for r in rounds}):
        rows = [r for r in rounds if r["condition"] == c]
        fields = ("cov", "uar") if c == "C0" else ("cov", "rec", "prec", "uar")
        for rule in policies:
            metrics = {
                k: series([percent(r["metrics"][rule][k]) for r in rows])
                for k in fields
            }
            table.append(dict(condition=c, method=rule, metrics=metrics))
            if c != "C0":
                figure.append(
                    dict(
                        condition=c,
                        method=rule,
                        rec=metrics["rec"],
                        prec=metrics["prec"],
                    )
                )
            if rule != "Full" and "Full" in policies:
                values = {
                    k: [
                        delta(
                            percent(r["metrics"]["Full"][k]),
                            percent(r["metrics"][rule][k]),
                        )
                        for r in rows
                    ]
                    for k in fields
                }
                paired.append(
                    dict(
                        condition=c,
                        removed=rule,
                        delta_pp={k: series(v) for k, v in values.items()},
                        rounds=[
                            dict(
                                draw=r["draw"],
                                delta_pp={k: number(v[i]) for k, v in values.items()},
                            )
                            for i, r in enumerate(rows)
                        ],
                    )
                )
    result: dict[str, object] = dict(
        table_D2=table,
        figure_D2=figure,
        paired=paired,
        unit="percent",
        difference="Full minus ablation (pp)",
    )
    if "ScaleNorm" in policies:
        result["peak_differences"] = {
            k: sum(m["detail"][k] for m in members) for k in ("full_only", "pixel_only")
        }
    if group:
        if group["kind"] == "reference_norm":
            result["table_A"] = med_table(
                [m for m in members if "groups" in m["detail"]], holder
            )
        else:
            result["table_B"] = scale_table(
                [m for m in members if "groups" in m["detail"]]
            )
    return result
