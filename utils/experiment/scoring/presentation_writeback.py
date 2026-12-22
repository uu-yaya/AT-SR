"""P7 测试阶段写回对照和九态残余距离。单项只核对对应显示汇总。"""

from math import fsum, isclose
from statistics import mean, stdev
import numpy as np

from utils.io import need, read, save, sha
from .presentation_writeback_evidence import (
    CONDITIONS,
    DRAWS,
    FIGURE,
    STATES,
    TABLE,
    inspect,
    public,
    receipt as signed,
    unseal,
    validate,
    verify,
)


def breakdown(points):
    n = len(points)
    total = fsum(p["full_error"] for p in points)
    groups = {}
    for state in STATES:
        errors = [p["full_error"] for p in points if p["state"] == state]
        amount = fsum(errors)
        groups[state] = dict(
            count=len(errors),
            error_sum=amount,
            point_percent=100 * len(errors) / n if n else None,
            residual_percent=100 * amount / total if total else None,
            contribution=amount / n if n else None,
        )
    need(
        sum(g["count"] for g in groups.values()) == n
        and isclose(
            fsum(g["error_sum"] for g in groups.values()), total, rel_tol=1e-12, abs_tol=1e-14
        ),
        "九态点数或残余距离不守恒",
    )
    for field, denom in (("point_percent", n), ("residual_percent", total)):
        if denom:
            need(
                isclose(fsum(g[field] for g in groups.values()), 100.0, abs_tol=1e-12),
                field + " 合计不符",
            )
    return groups


def stats(pairs):
    items = [(d, v) for d, v in pairs if v is not None]
    values = [v for _, v in items]
    return dict(
        draws=[d for d, _ in items],
        n=len(items),
        mean=mean(values) if items else None,
        sd=stdev(values) if len(items) > 1 else None,
        status="multiple" if len(items) > 1 else "single" if items else "undefined",
    )


def method(clips, name, points, u):
    changed = [p["distance"] for c in clips for p in c["methods"][name]["positions"]]
    ids = sorted({(c["video"], c["anchor"]) for c in clips if c["methods"][name]["modified"]})
    total = fsum(p[name + "_error"] for p in points)
    quantiles = (
        np.quantile(changed, [0.5, 0.95], method="linear").tolist() if changed else [None, None]
    )
    return dict(
        accepted=sum(c["methods"][name]["accepted"] for c in clips),
        modified=len(changed),
        clips=[list(x) for x in ids],
        modified_clips=len(ids),
        p50=quantiles[0],
        p95=quantiles[1],
        umr=100 * len(changed) / u if u else None,
        error_sum=total,
        nmeoff=total / len(points) if points else None,
    )


def aggregate(clips):
    points = [p for c in clips for p in c["points"]]
    n = len(points)
    row = {k: clips[0][k] for k in ("condition", "draw", "group", "seed")}
    for k in ("untouched", "valid", "N", "M", "K"):
        row[k] = sum(c[k] for c in clips)
    u = row["untouched"]
    before = fsum(p["input_error"] for p in points) / n if n else None
    row.update(
        input=before,
        offsets=n,
        states=breakdown(points),
        no_evidence_direct=sum(p["no_evidence_direct"] for p in points),
        rejected_gain_sum=fsum(p["gain"] for p in points if p["state"] == "rejected"),
    )
    a, b = (method(clips, k, points, u) for k in ("all", "full"))
    row.update(
        all=a,
        full=b,
        delta=dict(
            umr=b["umr"] - a["umr"] if u else None,
            nmeoff=b["nmeoff"] - a["nmeoff"] if n else None,
            all_input=a["nmeoff"] - before if n else None,
            full_input=b["nmeoff"] - before if n else None,
        ),
    )
    if n:
        need(
            isclose(
                fsum(x["contribution"] for x in row["states"].values()), b["nmeoff"], abs_tol=1e-12
            )
            and isclose(row["rejected_gain_sum"] / n, row["delta"]["nmeoff"], abs_tol=1e-12),
            "总体偏移误差或拒绝点差值还原失败",
        )
    row["undefined"] = [
        reason
        for reason, skip in (
            ("empty offsets", not n),
            ("zero residual", n and not b["error_sum"]),
            ("empty unperturbed set", not u),
            ("all no modification", not a["modified"]),
            ("full no modification", not b["modified"]),
        )
        if skip
    ]
    return row


def table(rounds):
    results = {}
    for c in CONDITIONS:
        rows = [r for r in rounds if r["condition"] == c]
        need([r["draw"] for r in rows] == ([None] if c == "C0" else [1, 2, 3]), c + " 缺轮或乱序")
        group = dict(input=stats((r["draw"], r["input"]) for r in rows))
        for k in ("all", "full"):
            cells = {
                name: stats((r["draw"], r[k][name]) for r in rows)
                for name in (
                    "umr",
                    "nmeoff",
                    "accepted",
                    "modified",
                    "modified_clips",
                    "p50",
                    "p95",
                )
            }
            ids = sorted({tuple(x) for r in rows for x in r[k]["clips"]})
            group[k] = dict(
                cells,
                modified_point_occurrences=sum(r[k]["modified"] for r in rows),
                modified_clip_occurrences=sum(r[k]["modified_clips"] for r in rows),
                distinct_clips=len(ids),
                clips=[list(x) for x in ids],
            )
        results[c] = group
    return results


def figure(rows):
    results = {}
    for c in ("C5", "C6"):
        group = [r for r in rows if r["condition"] == c]
        need([r["draw"] for r in group] == [1, 2, 3], c + " 九态缺轮或乱序")
        results[c] = {
            s: {
                field: stats((r["draw"], r["states"][s][field]) for r in group)
                for field in ("point_percent", "residual_percent", "contribution")
            }
            for s in STATES
        }
    return results


def rebuild(query, receipt, digest, seal=None, binding=None):
    need(query in (FIGURE, TABLE) and binding is None, "仅接受完整写回回执和可选 --seal")
    r, clips, hashes = signed(receipt, digest)
    inspected = {}
    if seal is not None:
        bundle = unseal(seal, r, clips)
        clean = [public(bundle[0], c) for c in clips if c["condition"] == "C0"]
    for c in clips:
        validate(c)
        if seal is not None:
            inspected[c["token"]] = inspect(bundle, c, clean[c["position"]])
    rows = []
    report = r["report"]
    for (c, d), expected in zip(DRAWS, report["rounds"], strict=True):
        group = [x for x in clips if (x["condition"], x["draw"]) == (c, d)]
        row = aggregate(group)
        verify(expected, f"{c}/{d}", **row)
        row.update(members=[x["token"] for x in group])
        rows.append(row)
    if query == FIGURE:
        result = figure(rows)
        verify(report, "九态", state_order=list(STATES), figure_D7_1=result)
    else:
        result = table(rows)
        verify(report, "表 D10(a)", D10a=result)
    source = dict(
        receipt_sha256=digest,
        versions=hashes,
        **{
            k: r[k]
            for k in (
                "schema",
                "config",
                "source",
                "public",
                "config_sha256",
                "details_sha256",
                "environment",
                "scope",
                "implementation",
                "seals",
                "stage",
            )
        },
    )
    return dict(
        schema=f"atsr.presentation.{query}.v1",
        query=query,
        mode="synthetic-Verify",
        formal_eligible=False,
        source=source,
        level="sealed" if seal is not None else "receipt",
        clips=clips,
        inspected=inspected,
        state_order=list(STATES),
        rounds=rows,
        result=result,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    if query == FIGURE:
        from .presentation_writeback_plot import publish
    else:
        from .presentation_writeback_table import publish
    folder = out / query
    folder.mkdir()
    save(folder / "detail.json", data)
    cells = publish(folder, read(folder / "detail.json"))
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(folder.iterdir())},
        level=data["level"],
        source=data["source"],
        cases=len(data["clips"]),
        pieces=len(data["rounds"]),
        inspected=len(data["inspected"]),
        cell_count=cells,
        automatic="svg-checked" if query == FIGURE else "tex-checked",
        printing="not_run",
        template="not_run",
    )
