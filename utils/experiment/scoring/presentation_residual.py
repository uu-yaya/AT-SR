"""P7 D13、D14。单表只用签收成员。显式给出封存时增加逐点与逐分量核对。"""

from math import fsum, isfinite
from statistics import mean, stdev

from utils.io import need, read, save, sha
from ..pad_contract import key
from .presentation_archive import document
from .presentation_residual_evidence import (
    POINTS,
    COUNTS,
    BIAS,
    LABELS,
    CONDITIONS,
    POINT_SHAPE,
    SHAPE,
    dependencies,
    feature_rows,
    masks,
    ordered,
    points,
    protocol,
    take,
    unpack,
    unseal,
    verify,
)

NUMBERS = (
    "remaining",
    "artificial_remaining",
    "native_remaining",
    "artificial_filled",
    "native_filled",
    "no_endpoints",
    "ofmr_rows",
)
FIELDS = ("defined", "dependent", "changed", "invalid_before", "invalid_after", "invalid_union")


def stats(rows, field):
    valid = [(r["draw"], r[field]) for r in rows if r[field] is not None]
    values = [v for _, v in valid]
    n = len(valid)
    return dict(
        draws=[d for d, _ in valid],
        n=n,
        mean=mean(values) if n else None,
        sd=stdev(values) if n > 1 else None,
        status="multiple" if n > 1 else "single" if n else "undefined",
    )


def point_round(clips, condition):
    need(clips and len({m["token"] for m in clips}) == len(clips), "轮内片段缺失或重复")
    affected = []
    for m in clips:
        need(
            all(type(m[k]) is int and m[k] >= 0 for k in NUMBERS)
            and m["remaining"] == m["artificial_remaining"] + m["native_remaining"]
            and m["ofmr_rows"] == m["remaining"] + m["artificial_filled"] + m["native_filled"]
            and m["no_endpoints"] <= m["remaining"]
            and type(m["pad_skipped"]) is bool,
            f"{m['token']} 剩余点数或填补分组不符",
        )
        if condition == "C0":
            need(m["artificial_remaining"] == m["artificial_filled"] == 0, "C0 人工缺失须为零")
        if condition == "C14":
            need(m["artificial_filled"] == 0, "C14 人工缺失无填补端点")
        if m["remaining"]:
            affected.append(m["token"])
    totals = {k: sum(m[k] for m in clips) for k in (*NUMBERS, "pad_skipped")}
    return dict(**totals, affected=len(affected), ratio=len(affected) / len(clips)), affected


def combine_counts(audits):
    groups = {}
    for i, name in enumerate(LABELS):
        s, g = divmod(i, 2)
        values = {k: [r[k][s][g] for r in audits] for k in FIELDS}
        need(
            all(type(v) is int and v >= 0 for col in values.values() for v in col),
            f"{name} 计数无效",
        )
        for a, b, c in zip(values["defined"], values["dependent"], values["changed"], strict=True):
            need(c <= b <= a, f"{name} 变化、依赖或有定义分量计数错误")
        item = {k: sum(col) for k, col in values.items()}
        need(not any(item[k] for k in FIELDS[3:]), f"{name} 有非有限特征")
        n = item["defined"]
        groups[name] = dict(
            **item,
            ratio=item["dependent"] / n if n else None,
            undefined=None if n else "no_defined_component",
        )
    return groups


def errors(n, before, after):
    need(
        type(n) is int
        and n >= 0
        and all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in (before, after))
        and (n or before == after == 0),
        "可评价数与误差和不符",
    )
    x = before / n if n else None
    y = after / n if n else None
    return dict(
        count=n,
        sum_pre=before,
        sum_post=after,
        mae_pre=x,
        mae_post=y,
        delta=y - x if n else None,
        undefined=None if n else "empty_denominator",
    )


def clip_bias(m, layout, mask, values):
    occupied, remaining, dep = mask
    bias = m["bias"]
    key(bias["reference_id"])
    artificial = unpack(bias["artificial_remaining_bits"], POINT_SHAPE)
    eligible = unpack(bias["eligible_bits"], SHAPE)
    affected = dependencies(artificial, occupied, layout)
    native = dependencies(remaining & ~artificial, occupied, layout)
    need(
        not (artificial & ~remaining).any() and not (eligible & (~dep | ~affected | native)).any(),
        f"{m['token']} 人工剩余缺失或原生缺失参照不符",
    )
    counts = eligible.reshape(8, -1).sum(1).tolist()
    items = {}
    offset = 0
    for k, n in zip(LABELS, counts, strict=True):
        if values is None:
            original = bias["groups"][k]
            sums = (original["sum_pre"], original["sum_post"])
        else:
            # 特征张量按 C 顺序取出，八组自然连续。数值不变的分量仍在分母内。
            subset = slice(offset, offset + n)
            ref = values["reference"][subset]
            sums = [
                fsum(abs(a - b) for a, b in zip(values[side][subset], ref, strict=True))
                for side in ("pre", "post")
            ]
        offset += n
        items[k] = errors(n, *sums)
    verify(bias, dict(groups=items), m["token"])
    return items


def pool(items):
    need(items, "D14 未运行")
    return errors(
        sum(item["count"] for item in items),
        *(fsum(item[k] for item in items) for k in ("sum_pre", "sum_post")),
    )


def bias_summary(rows, name):
    series = [dict(draw=r["draw"], **r["groups"][name]) for r in rows]
    deltas = [item["delta"] for item in series if item["count"]]
    trend = dict(
        **stats(series, "delta"),
        negative=sum(v < 0 for v in deltas),
        positive=sum(v > 0 for v in deltas),
        equal=deltas.count(0),
    )
    return dict(
        count=sum(x["count"] for x in series),
        unit="rad" if name == "B_angle" else "px",
        rounds=len(rows),
        mae_pre=stats(series, "mae_pre"),
        mae_post=stats(series, "mae_post"),
        delta=trend,
        undefined=None if deltas else "empty_denominator",
    )


def summarize(query, rounds):
    table, excluded = {}, {}
    for condition in ("C14", "C2", "C6") if query == BIAS else CONDITIONS:
        rows = [r for r in rounds if r["condition"] == condition]
        need(
            rows and [r["draw"] for r in rows] == ([None] if condition == "C0" else [1, 2, 3]),
            f"{condition} 未运行、缺轮或乱序",
        )
        if query == POINTS:
            table[condition] = dict(
                remaining=sum(r["remaining"] for r in rows),
                artificial_remaining=sum(r["artificial_remaining"] for r in rows),
                affected=stats(rows, "affected"),
                ratio=stats(rows, "ratio"),
            )
        elif query == COUNTS:
            groups = {}
            for name in LABELS:
                series = [dict(draw=r["draw"], **r["groups"][name]) for r in rows]
                groups[name] = dict(
                    **{k: sum(item[k] for item in series) for k in FIELDS},
                    ratio=stats(series, "ratio"),
                )
            table[condition] = groups
        else:
            groups = {name: bias_summary(rows, name) for name in LABELS}
            if condition == "C14" or any(g["count"] for g in groups.values()):
                table[condition] = groups
            else:
                excluded[condition] = dict(reason="no_evaluable_component", groups=groups)
    return table, excluded


def rebuild(query, receipt, digest, seal=None, binding=None):
    report = document(receipt, digest)
    recovery = protocol(report, query)
    groups = ordered(report, query)
    need(
        (seal is None and binding is None)
        or (seal is not None and (binding is not None) == (query == BIAS)),
        "D13 深查只需 --seal。D14 深查须同给 --seal 和 --binding",
    )
    rec = features = None
    if seal is not None:
        if query != COUNTS:
            rec = unseal(seal if query == POINTS else binding, recovery, False)
        if query != POINTS:
            features = unseal(seal, report, True)
    source = dict(
        receipt_sha256=digest,
        batch=report["batch"]["id"],
        batch_sha256=report["batch"]["sha256"],
        prepared_sha256=report["prepared_sha256"],
        version=report["version"],
        plan=report["plan"],
        schema=report["schema"],
        verifier=report["verifier"],
        extra=report.get("extra"),
        rules=report.get("rules"),
        review=recovery["review"],
        checks=recovery["checks"],
        mask_check=recovery["mask_check"],
        recovery_version=recovery["version"],
        recovery_prepared_sha256=recovery["prepared_sha256"],
        recovery_seal=recovery["seals"]["M-B"]["seal"],
        feature_seal=report.get("seal"),
        scope=report["scope"],
        ticket=report["ticket"],
        recovery_ticket=recovery["ticket"],
    )
    inspected, clean, rounds = {}, {}, []
    layout = report.get("layout")
    for r, clips in groups:
        c = r["condition"]
        row = dict(condition=c, draw=r["draw"], group=r["group"])
        where = f"{c}/{r['draw']}"
        items = []
        for m in clips:
            token = m["token"]
            original = inp = values = None
            if rec is not None:
                inp, out = take(rec, m)
                if c == "C0":
                    clean[m["position"]] = inp
                original = clean[m["position"]]
                if query == POINTS:
                    inspected[token] = points(m, original, inp, out)
            if query == POINTS:
                continue
            mask = masks(m, layout)
            if features is not None:
                values = feature_rows(m, layout, features, original, inp)
                inspected[token] = values
            if query == BIAS and c != "C0":
                items.append(clip_bias(m, layout, mask, values))
        if query == POINTS:
            totals, tokens = point_round(clips, c)
            verify(r, totals, where)
            row.update(**totals, affected_members=tokens)
        else:
            verify(r, dict(ok=True, faults=[]), where)
            counts = combine_counts([m["audit"] for m in clips])
            verify(r["groups"], counts, where)
            if query == COUNTS:
                row.update(groups=counts)
            elif c == "C0":
                continue
            else:
                row.update(ok=True, groups={k: pool([a[k] for a in items]) for k in LABELS})
        row.update(clips=len(clips), members=[m["token"] for m in clips])
        rounds.append(row)
    table, excluded = summarize(query, rounds)
    if query == BIAS:
        rounds.sort(key=lambda r: (("C14", "C2", "C6").index(r["condition"]), r["draw"]))
        for actual, row in zip(report["bias_rounds"], rounds, strict=True):
            verify(
                actual,
                {k: v for k, v in row.items() if k not in ("members", "clips")},
                row["group"],
            )
        verify(report, dict(D14=table, D14_notes=excluded), "D14")
    elif query == COUNTS:
        need(report["D13b"].keys() == table.keys(), "D13(b) 条件错误")
        for c, groups in table.items():
            verify(report["D13b"][c], groups, f"D13(b)/{c}")
    else:
        verify(report, dict(D13a=table), "D13(a)")
    return dict(
        schema=f"atsr.presentation.{query}.v1",
        query=query,
        mode="synthetic-Verify",
        formal_eligible=False,
        source=source,
        level="sealed" if seal is not None else "receipt",
        layout=layout,
        order=list(table),
        labels=list(LABELS) if query != POINTS else [],
        members=report["members"],
        inspected=inspected,
        rounds=rounds,
        table=table,
        excluded=excluded,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_residual_tables import publish

    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    count = publish(root, read(root / "detail.json"))
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        pieces=len(data["rounds"]),
        cases=len(data["members"]),
        source=data["source"],
        level=data["level"],
        inspected=len(data["inspected"]),
        conditions=data["order"],
        cell_count=count,
        automatic="tex-checked",
        template="not_run",
        printing="not_run",
    )
