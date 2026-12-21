"""D10(c–e)。写回预算和期望按整轮计算，描述和判断采用各自的有效轮次。"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import fsum, isfinite

from utils.io import need
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from .sor_quality import category
from .sor_expectation import (
    METHODS,
    CONTROLS,
    RATES,
    expectation,
    quality,
    difference,
    deltas,
    trend,
    judgment,
    numeric,
)

ACTUAL = ("fixed", "all", "topk", "full")


def totals(clips):
    """对每个偏移均计误差，包括未报警和无有效候选。以同一行索引支持三个选择方案。"""
    counts: Counter[str | tuple[str, str]] = Counter()
    costs: dict[str, list[float]] = {name: [] for name in ACTUAL}
    common = []
    for clip in clips:
        points = clip["offsets"]
        offsets = {p["alarm_index"]: p for p in points if p["alarm_index"] is not None}
        counts["offsets"] += len(points)
        counts["missed"] += len(points) - len(offsets)
        counts["untouched"] += clip["untouched"]
        valid = {c["alarm_index"]: c for c in clip["candidates"]}
        need(
            len(valid) == len(clip["candidates"])
            and len(offsets) == sum(p["alarm_index"] is not None for p in points),
            "Duplicate candidate or offset",
        )
        for i, c in valid.items():
            need(c["untouched"] == (i not in offsets), "Wrong candidate population")
            evidence = c["evidence"]
            counts["N" if evidence else "M"] += 1
            need(evidence or (c["full"] and c["topk"]), "Missing direct write")
            for name, accept in (
                ("fixed", not evidence),
                ("all", True),
                ("topk", c["topk"]),
                ("full", c["full"]),
            ):
                if accept:
                    counts[name, "accepted"] += 1
                    if c["modified"]:
                        counts[name, "modified"] += 1
                        counts[name, "untouched_modified"] += int(c["untouched"])
        for p in points:
            i = p["alarm_index"]
            candidate = valid.get(i)
            before, after = p["input_error"], p["all_error"]
            need(
                isfinite(before) and isfinite(after) and min(before, after) >= 0,
                "Invalid contribution to NMEoff",
            )
            fixed = candidate is not None and not candidate["evidence"]
            costs["all"].append(after)
            costs["fixed"].append(after if fixed else before)
            for name in ("full", "topk"):
                costs[name].append(after if candidate and candidate[name] else before)
            if not candidate:
                need(
                    before == after and p["gain"] is None, "Unexpected candidate error"
                )
                counts["no_candidate"] += int(i is not None)
            elif fixed:
                counts["no_evidence"] += 1
            elif p["gain"] is None:
                counts["unevaluable"] += 1
            else:
                label = category(p["gain"])
                common.append((clip["token"], i))
                counts[label] += 1
                for name in ("full", "topk"):
                    counts[name, "b"] += int(label == "beneficial" and candidate[name])
                    counts[name, "r"] += int(label == "harmful" and not candidate[name])
    counts["B"] = counts["beneficial"]
    counts["H"] = counts["harmful"]
    need(
        len(common) == counts["B"] + counts["H"] + counts["neutral"]
        and counts["offsets"]
        == len(common)
        + sum(
            counts[k] for k in ("missed", "no_candidate", "no_evidence", "unevaluable")
        ),
        "Incomplete offset classification",
    )
    actual = {
        name: dict(
            modified=counts[name, "modified"],
            untouched_modified=counts[name, "untouched_modified"],
            error_sum=fsum(costs[name]),
        )
        for name in ACTUAL
    }
    return counts, actual, fingerprint(common)


def metrics(cost, accepted, untouched, offsets):
    modified = cost["modified"]
    u = cost["untouched_modified"]
    need(
        0 <= u <= min(untouched, modified)
        and modified <= accepted
        and 0 <= modified - u <= offsets,
        "Invalid actual or expected modification count",
    )
    return dict(
        cost,
        accepted=accepted,
        umr=Fraction(100 * u, untouched) if untouched else None,
        nmeoff=cost["error_sum"] / offsets if offsets else None,
    )


def round_result(meta, clips):
    need(
        len(clips) == meta["members"]
        and clips
        and len({c["token"] for c in clips}) == len(clips)
        and all(
            c["position"] == i
            and all(c[k] == meta[k] for k in ("group", "draw", "condition"))
            for i, c in enumerate(clips)
        ),
        "Incomplete or mismatched selection group",
    )
    counts, actual, common = totals(clips)
    n, m = counts["N"], counts["M"]
    k = counts["full", "accepted"] - m
    compare(
        "V12 counts",
        [
            n,
            k,
            m,
            k + m,
            counts["topk", "accepted"],
            actual["topk"]["modified"],
            actual["full"]["modified"],
        ],
        [
            meta[t]
            for t in ("N", "K", "M", "accepted", "accepted", "modified", "full_changes")
        ],
    )
    B, H = counts["B"], counts["H"]
    quality_counts = {
        name: (counts[name, "b"], counts[name, "r"]) for name in ("full", "topk")
    }
    rates = quality(n, k, B, H, quality_counts)
    denominators = (counts["untouched"], counts["offsets"])
    random = expectation(n, k, actual["fixed"], actual["all"])
    methods = {
        name: dict(
            metrics(random if name == "random" else actual[name], k + m, *denominators),
            **rates[name],
        )
        for name in METHODS
    }
    if k in (0, n):
        need(
            methods["full"] == methods["topk"] == methods["random"],
            "Divergent degenerate strategies",
        )
    state = {
        key: counts[key]
        for key in (
            "B",
            "H",
            "neutral",
            "unevaluable",
            "no_evidence",
            "no_candidate",
            "missed",
            "offsets",
            "untouched",
        )
    }
    if meta["condition"] == "C0":
        need(
            meta["draw"] is None and not counts["offsets"],
            "Unexpected C0 offsets or draw",
        )
    reasons = {
        "umr": "no_untouched",
        "nmeoff": "no_offset",
        "retention_pct": "no_beneficial",
        "rejection_pct": "no_harmful",
    }
    res = dict(
        meta,
        **state,
        methods=methods,
        selection=0 < k < n,
        common_sha256=common,
        undefined={
            key: why for key, why in reasons.items() if methods["full"][key] is None
        },
        p=Fraction(k, n) if n else None,
        fixed=metrics(actual["fixed"], m, *denominators),
        all=metrics(actual["all"], n + m, *denominators),
    )
    diffs = {}
    for control in CONTROLS:
        diffs[control] = dict(
            deltas(res, control),
            **{
                name: difference(methods["full"][name], methods[control][name])
                for name in ("umr", "nmeoff", "modified")
            },
        )
    res["delta"] = diffs
    res["exact"] = {
        ctrl: {key: str(val) for key, val in row.items() if isinstance(val, Fraction)}
        for ctrl, row in diffs.items()
    }
    res["exact"]["expectations"] = {
        key: str(value)
        for key, value in methods["random"].items()
        if isinstance(value, Fraction)
    }
    return res


def overall(rows):
    methods = {}
    for name in METHODS:

        def get(metric):
            return trend(rows, lambda r: r["methods"][name][metric])

        methods[name] = dict(
            modified=sum(r["methods"][name]["modified"] for r in rows),
            modified_per_draw=get("modified"),
            umr=get("umr"),
            nmeoff=get("nmeoff"),
        )
    return dict(
        **{k: sum(r[k] for r in rows) for k in ("N", "K", "M", "accepted")},
        draws=[r["draw"] for r in rows],
        no_choice_draws=[r["draw"] for r in rows if not r["selection"]],
        methods=methods,
    )


def paired(rows, control):
    out = {
        key: trend(rows, lambda r: r["delta"][control][key])
        for key in ("modified", "umr", "nmeoff", *RATES)
    }
    complete = [
        r
        for r in rows
        if all(r["delta"][control][k] is not None for k in ("umr", "nmeoff"))
    ]
    out.update(
        paired_draws=[r["draw"] for r in complete],
        both_lower=sum(
            all(r["delta"][control][k] < 0 for k in ("umr", "nmeoff")) for r in complete
        ),
    )
    return out


def descriptive(rows):
    methods = {}
    for name in METHODS:
        methods[name] = dict(
            b=sum(r["methods"][name]["b"] for r in rows),
            r=sum(r["methods"][name]["r"] for r in rows),
            **{
                metric: trend(rows, lambda x: x["methods"][name][metric])
                for metric in RATES.values()
            },
        )
    return dict(
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "B",
                "H",
                "neutral",
                "unevaluable",
                "no_evidence",
                "no_candidate",
                "missed",
            )
        },
        methods=methods,
        eligible_draws={
            rate: [
                r["draw"]
                for r in rows
                if r["selection"] and r["methods"]["full"][rate] is not None
            ]
            for rate in RATES.values()
        },
        no_choice_draws=[r["draw"] for r in rows if not r["selection"]],
    )


def report(groups, clips):
    by_group = defaultdict(list)
    for clip in clips:
        by_group[clip["group"]].append(clip)
    need(
        groups
        and len(groups) == len(by_group)
        and set(by_group) == {g["group"] for g in groups}
        and len({(g["condition"], g["draw"]) for g in groups}) == len(groups),
        "Missing or duplicate matched groups",
    )
    rounds = [round_result(g, by_group[g["group"]]) for g in groups]
    by_condition = defaultdict(list)
    for r in rounds:
        by_condition[r["condition"]].append(r)
    c, d, e, h = {}, {}, {}, {}
    fig: dict = dict(a={}, b={}, methods=list(METHODS), conditions=[])
    for condition in sorted(by_condition, key=lambda v: int(v[1:])):
        rows = by_condition[condition]
        c[condition] = overall(rows)
        d[condition] = {ctrl: paired(rows, ctrl) for ctrl in CONTROLS}
        if condition == "C0":
            continue
        e[condition] = descriptive(rows)
        h[condition] = {ctrl: judgment(rows, ctrl) for ctrl in CONTROLS}
        fig["conditions"].append(condition)
        for panel, (key, rate) in zip(("a", "b"), RATES.items(), strict=True):
            series = {name: e[condition]["methods"][name][rate] for name in METHODS}
            values = {ctrl: v["single"][key] for ctrl, v in h[condition].items()}
            fig[panel][condition] = dict(
                series=series,
                eligible_draws=values["random"]["draws"],
                eligible_delta_pp=values,
            )
    return numeric(dict(rounds=rounds, D10c=c, D10d=d, D10e=e, figure_D7_2=fig, H7b=h))
