"""P7 图 D5。只消费已有合成测量记录，配对统计和附录选例按项导出。"""

from math import fsum, isclose
from statistics import mean, median, stdev

from utils.io import need, read, save, sha
from .presentation_candidates_evidence import (
    ERRORS,
    EXAMPLES,
    METHODS,
    check_case,
    point,
    read_clip,
    receipt as signed,
    unseal,
    verify,
)


def comparison(points, left, right):
    n = len(points)
    a, b = [fsum(p["errors"][method] for p in points) for method in (left, right)]
    return dict(
        n=n,
        A=a / n if n else None,
        B=b / n if n else None,
        sum_A=a,
        sum_B=b,
        delta=mean(p["errors"][right] - p["errors"][left] for p in points) if n else None,
        reason=None if n else "empty_group",
    )


def aggregate(clips):
    first = clips[0]["member"]
    points = [p for clip in clips for p in clip["points"]]
    n = len(points)
    endpoint = [p for p in points if p["group"] == "endpoint"]
    other = [p for p in points if p["group"] == "other"]
    all_a = endpoint + other
    fall = [p for p in points if p["group"] == "fallback"]
    a = comparison(endpoint, "O0", "O2")
    b = comparison(fall, "O2", "O-FB")
    d5a = dict(
        all=comparison(all_a, "O0", "O2"),
        endpoint=a,
        endpoint_percent=100 * len(endpoint) / len(all_a) if all_a else None,
        non_endpoint=dict(
            total=len(other), different=sum(p["candidate_distance"] > 1e-6 for p in other)
        ),
    )
    ratio = len(fall) / n if n else None
    d5b = dict(b, denominator=n, percent=100 * len(fall) / n if n else None)
    overall = comparison(points, "O2", "O-FB")["delta"]
    restore = None if not n else ratio * b["delta"] if fall else 0.0
    totals = {}
    for k in METHODS:
        value = fsum(p["errors"][k] for p in points)
        totals[k] = dict(
            numerator=value,
            denominator=n,
            value=value / n if n else None,
            reason=None if n else "no_offsets",
        )
    if n:
        for x in (restore, totals["O-FB"]["value"] - totals["O2"]["value"]):
            need(
                isclose(overall, x, rel_tol=1e-12, abs_tol=1e-14),
                "回退比例乘局部差未还原同轮总体差",
            )
    return dict(
        condition=first["condition"],
        draw=first["draw"],
        seed=first["seed"],
        clips=len(clips),
        offsets=n,
        D5a=d5a,
        D5b=d5b,
        fallback_ratio=ratio,
        overall_delta=overall,
        restored_delta=restore,
        missing_side=sum(p["group"] == "no_side" for p in points),
        nmeoff=totals,
        members=[c["member"]["token"] for c in clips],
    )


def stats(entries):
    valid = [(d, v) for d, v in entries if v is not None]
    xs = [x for _, x in valid]
    return dict(
        n=len(valid),
        draws=[d for d, _ in valid],
        mean=mean(xs) if xs else None,
        sd=stdev(xs) if len(xs) > 1 else None,
        status="multiple" if len(xs) > 1 else "single" if xs else "undefined",
    )


def summary(rounds):
    result = []
    for c in ("C5", "C6"):
        rows = [r for r in rounds if r["condition"] == c]
        need([r["draw"] for r in rows] == [1, 2, 3], c + " 缺轮或错序")
        a = {
            k: stats((r["draw"], r["D5a"]["endpoint"][k]) for r in rows)
            for k in ("A", "B", "delta")
        }
        b = {k: stats((r["draw"], r["D5b"][k]) for r in rows) for k in ("A", "B", "delta")}
        counts = [
            dict(
                draw=r["draw"],
                a=r["D5a"]["endpoint"]["n"],
                a_percent=r["D5a"]["endpoint_percent"],
                b=r["D5b"]["n"],
                b_percent=r["D5b"]["percent"],
            )
            for r in rows
        ]
        result.append(
            dict(
                condition=c, a=a, b=b, counts=counts, group="endpoint" if c == "C5" else "fallback"
            )
        )
    return result


def select(clips, condition):
    """原始列表保留所有候选，精确同值按视频、片段、槽位、关节、帧次序。"""
    kind = "endpoint" if condition == "C5" else "fallback"
    history = []
    winner = None
    for d in (1, 2, 3):
        pool = [
            p
            for clip in clips
            if (clip["member"]["condition"], clip["member"]["draw"]) == (condition, d)
            for p in clip["points"]
            if p["group"] == kind
        ]
        delta = sorted(p["delta"] for p in pool)
        chosen = None
        ties = []
        if pool and winner is None:
            # 两个中间值与中位数等距，避免舍入后的中点引入次序偏差。
            mid = {delta[(len(pool) - 1) // 2], delta[len(pool) // 2]}
            ties = sorted([p for p in pool if p["delta"] in mid], key=lambda p: p["key"])
            chosen = winner = dict(ties[0], draw=d)
        history.append(
            dict(
                draw=d,
                count=len(pool),
                median=median(delta) if pool else None,
                eligible=[
                    dict(token=p["token"], key=p["key"], index=p["alarm_index"], delta=p["delta"])
                    for p in pool
                ],
                tied=[p["key"] for p in ties],
                reason="empty_group" if not pool else "first" if chosen else "later_draw",
            )
        )
    return dict(
        condition=condition,
        group=kind,
        history=history,
        status="selected" if winner else "empty_group",
        winner=winner,
    )


def rebuild(query, receipt, digest, seal=None, binding=None):
    need(
        query in (ERRORS, EXAMPLES) and binding is None,
        "P3 候选使用 --seal 指向 prepared.json，无需 --binding",
    )
    r, clips = signed(receipt, digest)
    bundle = unseal(seal, r, clips) if seal is not None else None
    grouped = {}
    inspected = {}
    for i, clip in enumerate(clips):
        m = clip["member"]
        token = m["token"]
        grouped.setdefault((m["condition"], m["draw"]), []).append(clip)
        positions = set()
        indices = []
        for pt in clip["points"]:
            point(m, pt)
            positions.add(tuple(pt["key"]))
            if "alarm_index" in pt:
                indices.append(pt["alarm_index"])
        need(
            len(positions) == len(clip["points"]) and indices == sorted(set(indices)),
            token + " 偏移点或报警索引重复、错序",
        )
        if bundle:
            _, _, inspected[token] = read_clip(bundle, i, clip)
    rows = []
    for (c, d), expected in zip(sorted(grouped), r["report"]["rounds"], strict=True):
        row = aggregate(grouped[c, d])
        verify(
            expected, f"{c}/{d}", **{k: v for k, v in row.items() if k not in ("nmeoff", "members")}
        )
        for method in METHODS:
            verify(expected["D6"][method], f"{c}/{d}/{method}", nmeoff=row["nmeoff"][method])
        rows.append(row)
    panels = summary(rows)
    selections = []
    examples = []
    for panel, actual in zip(panels, r["report"]["figure_D5"], strict=True):
        c = panel["condition"]
        verify(actual, c, **panel)
        verify(r["report"]["conditions"][c]["D5a"], c, endpoint=panel["a"])
        verify(r["report"]["conditions"][c], c, D5b=panel["b"])
        if query == EXAMPLES:
            selection = select(clips, c)
            selections.append(selection)
            verify(actual, c, status=selection["status"])
            p = selection["winner"]
            if p is None:
                verify(actual, c, case=None)
                continue
            i = next(i for i, z in enumerate(clips) if z["member"]["token"] == p["token"])
            extra = read_clip(bundle, i, clips[i])[:2] if bundle else None
            ex = check_case(
                {k: v for k, v in p.items() if k != "draw"}, actual["case"], p["draw"], extra
            )
            examples.append(dict(condition=c, **ex))
    source = dict(
        receipt_sha256=digest,
        **{
            k: r[k]
            for k in (
                "schema",
                "scope",
                "config",
                "config_sha256",
                "source",
                "public",
                "seals",
                "environment",
                "binding_sha256",
                "references_sha256",
                "implementation",
                "measure_sha256",
                "details_sha256",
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
        rounds=rows,
        panels=panels,
        selection=selections,
        examples=examples,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_candidates_plot import publish

    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    visible = publish(root, read(root / "detail.json"))
    return dict(
        files={f.relative_to(out).as_posix(): sha(f) for f in sorted(root.iterdir())},
        source=data["source"],
        level=data["level"],
        inspected=len(data["inspected"]),
        pieces=len(data["examples"]) if query == EXAMPLES else 2,
        cases=len(data["clips"]),
        automatic="svg-checked" if visible else "no_case",
        template="not_run",
        printing="not_run",
    )
