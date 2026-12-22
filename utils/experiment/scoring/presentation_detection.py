"""P7 图 D1。从 P1 已验收的逐点配对重建各轮读数和九格转移，案例独立查询。"""

from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev
import numpy as np

from utils.io import need, read, save, sha
from .presentation_detection_evidence import (
    DRAWS,
    TRANSITIONS,
    STATES,
    checked_points,
    receipt as open_receipt,
    verify,
)

COVERAGE = ("C0", "C4", "C1", "C2", "C5", "C6")
RECALL = ("C4", "C5", "C6")


def series(values):
    active = [x for x in values if x is not None]
    n = len(active)
    return dict(
        valid=n,
        mean=float(mean(active)) if n else None,
        sd=stdev(active) if n > 1 else None,
        state="mean" if n > 1 else "single" if n else "undefined",
        reason=None if n else "zero_denominator",
    )


def percentage(metric):
    n = metric["denominator"]
    return Fraction(100 * metric["numerator"], n) if n else None


def paired(rows, metric):
    a, b = ([percentage(r["rates"][s][metric]) for r in rows] for s in "AB")
    diffs = [y - x if x is not None and y is not None else None for x, y in zip(a, b, strict=True)]
    return dict(A=series(a), B=series(b), delta_pp=series(diffs))


def transition(positions, rates):
    parts = np.zeros((2, 3, 3), dtype=int)
    for _, _, _, _, a, b, end in positions:
        parts[int(end), a, b] += 1
    grid = parts.sum(0)
    n = int(grid.sum())
    rows = grid.sum(1).tolist()
    cols = grid.sum(0).tolist()
    gain = cols[2] - int(grid[2, 2])
    loss = rows[2] - int(grid[2, 2])
    for side, margin in (("A", rows), ("B", cols)):
        verify(rates[side]["rec"], side + " 转移边际", numerator=margin[2], denominator=n)
    need(gain - loss == cols[2] - rows[2], "检出边际差不符")
    return dict(
        counts=grid.tolist(),
        denominator=n,
        percent=[[100 * x / n if n else None for x in row] for row in grid.tolist()],
        endpoint=parts[1].tolist(),
        non_endpoint=parts[0].tolist(),
        gain=gain,
        loss=loss,
        row_totals=rows,
        column_totals=cols,
        recovered_hit=int(grid[0, 2]),
        recovered_missed=int(grid[0, 1]),
        rec_delta_pp=100 * (gain - loss) / n if n else None,
        reason=None if n else "zero_denominator",
    )


def heatmap(rows, c):
    need(
        [r["draw"] for r in rows] == [1, 2, 3] and all(r["condition"] == c for r in rows),
        c + " 转移缺轮或错配",
    )
    valid = [r for r in rows if r["denominator"]]

    def cell(i, j):
        return (
            float(mean(Fraction(100 * r["counts"][i][j], r["denominator"]) for r in valid))
            if valid
            else None
        )

    return dict(
        condition=c,
        draws=[1, 2, 3],
        valid=len(valid),
        state="measured" if valid else "undefined",
        reason=None if valid else "zero_denominator",
        denominators=[r["denominator"] for r in rows],
        mean_percent=[[cell(i, j) for j in range(3)] for i in range(3)],
        total_counts=np.sum([r["counts"] for r in rows], axis=0).tolist(),
    )


def summarize(rounds):
    def points(conditions, metric):
        return [
            dict(
                condition=c,
                state="measured",
                **{metric: paired([r for r in rounds if r["condition"] == c], metric)},
            )
            for c in conditions
        ]

    return dict(
        figure_a=points(COVERAGE, "cov"),
        figure_b=points(RECALL, "rec"),
        figure_c=heatmap([r for r in rounds if r["condition"] == "C5"], "C5"),
        figure_d=heatmap([r for r in rounds if r["condition"] == "C6"], "C6"),
    )


def counts(clips, side, metric):
    n, d = [sum(m["rates"][side][metric][k] for m in clips) for k in ("numerator", "denominator")]
    return dict(numerator=n, denominator=d, value=n / d if d else None)


def statistics(members, reports, folder):
    met, trans = reports["metrics"], reports["transitions"]
    verify(met, "配对图", axis=[0, 100], unit="%", difference="B-A (pp)", errors="sample_sd")
    verify(
        trans,
        "九格方向",
        rows="A",
        columns="B",
        states=STATES,
        color_percent=[0, 100],
        positions=["frame", "source_frame", "person", "joint", "A", "B", "endpoint"],
    )
    for m in members:
        checked_points(folder, m)
    rounds = []
    grids = iter(trans["rounds"])
    for (c, d), target in zip(DRAWS, met["rounds"], strict=True):
        clips = [m for m in members if (m["condition"], m["draw"]) == (c, d)]
        row = dict(
            condition=c,
            draw=d,
            seed=clips[0]["seed"],
            clips=len(clips),
            tokens=[m["token"] for m in clips],
        )
        where = f"{c}/{d}"
        verify(target, where, **row)
        rates = {s: {k: counts(clips, s, k) for k in ("cov", "rec")} for s in "AB"}
        for s in "AB":
            verify(target["rates"][s], where + s, **rates[s])
        row.update(rates=rates)
        for k in ("cov", "rec"):
            diff = paired([row], k)["delta_pp"]["mean"]
            verify(
                target["paired"][k],
                where + k,
                delta_pp=diff,
                zero_denominator=[s for s in "AB" if not rates[s][k]["denominator"]],
            )
        if c in ("C5", "C6"):
            check = next(grids, None)
            need(check is not None, where + " 缺少转移")
            for s in "AB":
                verify(check["rates"][s], where + s, **rates[s])
            row.update(transition([p for m in clips for p in m["analysis"]["transitions"]], rates))
            verify(check, where, **{k: v for k, v in row.items() if k != "rates"})
        rounds.append(row)
    need(next(grids, None) is None, "额外转移轮")
    figures = summarize(rounds)
    verify(met, "配对汇总", figure_a=figures["figure_a"], figure_b=figures["figure_b"])
    verify(trans, "九格汇总", figure_c=figures["figure_c"], figure_d=figures["figure_d"])
    return dict(rounds=rounds, figures=figures, states=STATES)


def rebuild(query, receipt, digest, seal=None, binding=None):
    r, reports = open_receipt(receipt, digest, query)
    source = dict(
        receipt_sha256=digest,
        **{k: r[k] for k in ("batch", "implementation", "environment", "runs", "scope", "schema")},
        reports={k: r["reports"][k] for k in reports},
    )
    members = r["members"]
    if query == TRANSITIONS:
        need(seal is None and binding is None, "统计图只读配对材料")
        detail = statistics(members, reports, Path(receipt).parent)
        for m in members:
            m["analysis"] = dict(transitions=m["analysis"].get("transitions"))
    else:
        from .presentation_detection_examples import examples

        detail = examples(r, reports["cases"], Path(receipt).parent, seal, binding)
    return dict(
        schema=f"atsr.presentation.{query}.v1",
        query=query,
        mode="synthetic-Verify",
        formal_eligible=False,
        source=source,
        members=members,
        **detail,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_detection_plot import publish

    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    audit = publish(root, read(root / "detail.json"))
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        source=data["source"],
        pieces=len(data.get("rounds", data.get("examples", []))),
        cases=len(data["members"]),
        automatic="svg-checked" if audit else "no_case",
        template="not_run",
        printing="not_run",
    )
