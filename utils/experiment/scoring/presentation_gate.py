"""D9 测试配对、D7 验证阈值。只读合成证据，在每轮内按点评价。"""

from collections import defaultdict
from math import fsum, isclose
import os
from pathlib import Path
from statistics import mean, stdev

from utils.io import need, save, sha
from .presentation_gate_evidence import (
    TEST,
    FIG,
    TABLE,
    CONDITIONS,
    METHODS,
    MULTIPLIERS,
    FREEZE,
    evidence,
    same,
)


def stats(rows, get, signed=False):
    values = [(r["draw"], v) for r in rows if (v := get(r)) is not None]
    n = len(values)
    xs = [x for _, x in values]
    result = dict(
        n=n,
        draws=[d for d, _ in values],
        mean=mean(xs) if n else None,
        sd=stdev(xs) if n > 1 else None,
        status="multiple" if n > 1 else "single" if n else "undefined",
    )
    if signed:
        result.update(
            negative=sum(x < 0 for x in xs),
            equal=xs.count(0),
            positive=sum(x > 0 for x in xs),
        )
    return result


def counts(rows, keys):
    return {k: sum(r[k] for r in rows) for k in keys}


def rate(num, den):
    return 100 * num / den if den else None


def gate(row, members):
    n, off, clean = (row[k] for k in ("valid", "offsets", "untouched"))
    for method in METHODS:
        values = [c["methods"][method] for c in members]
        cells = counts(values, ("evidence", "accepted", "modified"))
        err = fsum(c["error_sum"] for c in values)
        cells.update(
            valid=n,
            error_sum=err,
            sec=rate(cells["evidence"], n),
            umr=rate(cells["modified"], clean),
            nmeoff=err / off if off else None,
        )
        row[method] = cells
    row["undefined"] = [
        why
        for num, why in (
            (n, "no valid candidates"),
            (off, "no offsets"),
            (clean, "no unperturbed observations"),
        )
        if not num
    ]
    for name in ("no_evidence", "direct_modified"):
        row[name] = sum(len(c[name]) for c in members)
    delta = {
        k: v - row["retain"][k] if v is not None else None
        for k, v in row["full"].items()
        if k != "error_sum"
    }
    need(
        delta["evidence"] == 0
        and delta["accepted"] == row["no_evidence"] == n - row["full"]["evidence"]
        and delta["modified"] == row["direct_modified"],
        "D9 两侧差值无法从无证据点还原",
    )
    affected = [p for c in members for p in c["affected"] if p["offset"]]
    categories = {}
    for tag in ("beneficial", "neutral", "harmful"):
        gains = [p["gain"] for p in affected if p["category"] == tag]
        categories[tag] = dict(n=len(gains), gain_sum=fsum(gains))
    total = fsum(p["gain"] for p in affected)
    restored = -total / off if off else None
    need(
        sum(g["n"] for g in categories.values()) == len(affected)
        and (
            not off or isclose(restored, delta["nmeoff"], abs_tol=1e-12, rel_tol=1e-12)
        ),
        "D9 无证据偏移点与配对误差差值不符",
    )
    row.update(
        delta=delta,
        restoration=dict(
            offset_candidates=len(affected),
            categories=categories,
            gain_sum=total,
            coefficient=-1,
            nmeoff=restored,
        ),
    )


def sweep(row, members):
    clean, off = row["untouched"], row["offsets"]
    perturbed = row["condition"] != "C0"
    levels = []
    for i, k in enumerate([*MULTIPLIERS, None]):
        m, a = (sum(c[name][i] for c in members) for name in ("modified", "accepted"))
        need(
            0 <= m <= a <= row["valid"]
            and m <= clean
            and (
                not i
                or k is None
                or (m <= levels[-1]["modified"] and a <= levels[-1]["accepted"])
            ),
            "D7 接受或实际修改计数与门限不符",
        )
        value = dict(multiplier=k, modified=m, accepted=a, umr=rate(m, clean))
        if perturbed:
            err = fsum(c["error_sum"][i] for c in members)
            value.update(error_sum=err, nmeoff=err / off if off else None)
        levels.append(value)
    row.update(
        members=len(members),
        levels=levels,
        undefined=[
            reason
            for reason, skip in (
                ("empty unperturbed set", not clean),
                ("empty offsets", not off and perturbed),
            )
            if skip
        ],
    )


def aggregate(stage, clips):
    grouped = defaultdict(list)
    for c in clips:
        grouped[c["condition"], c["draw"]].append(c)
    rounds = []
    by_condition = defaultdict(list)
    for pair in sorted(grouped):
        members = grouped[pair]
        row = {k: members[0][k] for k in ("condition", "draw", "group", "seed")}
        row.update(counts(members, ("valid", "untouched", "offsets")))
        (gate if stage == "gate" else sweep)(row, members)
        rounds.append(row)
        by_condition[row["condition"]].append(row)
    same(list(by_condition), CONDITIONS[stage], "条件矩阵")
    cells = []
    if stage == "gate":
        for condition, rows in by_condition.items():
            cell = counts(
                rows,
                ("valid", "offsets", "untouched", "no_evidence", "direct_modified"),
            )
            cell["condition"] = condition
            for method in (*METHODS, "delta"):
                totals = counts(
                    [r[method] for r in rows],
                    ("valid", "evidence", "accepted", "modified"),
                )
                for metric in ("sec", "umr", "nmeoff"):
                    totals[metric] = stats(
                        rows, lambda r: r[method][metric], method == "delta"
                    )
                cell[method] = totals
            cells.append(cell)
        return dict(rounds=rounds, methods=METHODS, D9=cells)
    for i, k in enumerate([*MULTIPLIERS, None]):
        value = dict(
            method="G0" if k is None else "G2",
            multiplier=k,
            threshold=None if k is None else k * FREEZE,
            umr={},
            nmeoff={},
        )
        for condition, rows in by_condition.items():
            for metric in ("umr", "nmeoff"):
                if metric == "nmeoff" and condition == "C0":
                    continue
                value[metric][condition] = stats(rows, lambda r: r["levels"][i][metric])
        cells.append(value)
    return dict(
        rounds=rounds,
        D7_1=cells,
        figure_D7=dict(curve=cells[:5], frozen=1.0, separate=cells[5]),
    )


def rebuild(query, receipt, receipt_sha256, seal=None, binding=None):
    need(query in (TEST, FIG, TABLE), "未知门控图表")
    stage = "gate" if query == TEST else "sweep"
    source, clips, report = evidence(
        Path(os.path.abspath(receipt)), receipt_sha256, stage, seal, binding
    )
    result = aggregate(stage, clips)
    same(sorted(report), sorted(result), "表或图的身份")
    for key, rows in result.items():
        same(rows, report[key], query + "/" + key)
    return dict(
        query=query,
        scope="synthetic-Verify",
        formal=False,
        formal_eligible=False,
        source=source,
        clips=clips,
        threshold=FREEZE,
        **result,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_gate_plot import publish

    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    folder = out / query
    folder.mkdir()
    save(folder / "detail.json", data)
    publish(folder, data)
    return dict(
        source=data["source"],
        members=len(data["clips"]),
        rounds=len(data["rounds"]),
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(folder.iterdir())},
        automatic="passed",
        template="not_run",
        printing="not_run",
    )
