"""表 D2、附表 D3 与图 D3。百分率按逐成员整数归并，在各自统计单位内等权。"""

from collections import defaultdict
from fractions import Fraction
from statistics import mean, stdev

from utils.io import need, save, sha
from ..inputs.build import fingerprint as fp
from . import presentation_threshold_evidence as ev

FIGURE = "threshold-transfer"
ABLATION = "pad-ablation"
POLICIES = "threshold-policies"
CLEAN = ("cov", "uar")


def pct(cell):
    n, d = cell["numerator"], cell["denominator"]
    return Fraction(100 * n, d) if d else None


def summary(values):
    valid = [x for x in values if x is not None]
    n = len(valid)
    return dict(
        mean=float(mean(valid)) if valid else None,
        sd=stdev(valid) if n > 1 else None,
        valid=n,
        reason=None if n else "zero_denominator",
        state="undefined" if not n else "single" if n == 1 else "mean",
    )


def pool(rows, name, metrics=ev.METRICS):
    need(rows, "缺少成员，不能当作零分母")
    result = {}
    for k in metrics:
        cells = [r["metrics"][name][k] for r in rows]
        result[k] = ev.rate(
            sum(c["numerator"] for c in cells), sum(c["denominator"] for c in cells)
        )
    return result


def rounds(doc, rules):
    groups = defaultdict(list)
    for m in doc["members"]:
        groups[m["condition"], m["draw"], m["seed"]].append(m)
    records = []
    for (c, d, s), rows in groups.items():
        fields = CLEAN if c == "C0" else ev.METRICS
        counts = {name: pool(rows, name) for name in rules}
        values = {name: {k: a[k]["value"] for k in fields} for name, a in counts.items()}
        records.append(dict(condition=c, draw=d, seed=s, metrics=counts, reported=values))
    ev.verify(doc, "逐轮汇集", rounds=records)
    return records


def pair(rows, a, b, fields):
    values = defaultdict(list)
    draws = []
    for r in rows:
        delta = {}
        for k in fields:
            left, right = (pct(r["metrics"][name][k]) for name in (a, b))
            diff = left - right if left is not None and right is not None else None
            values[k].append(diff)
            delta[k] = float(diff) if diff is not None else None
        draws.append(dict(draw=r["draw"], delta_pp=delta))
    return dict(rounds=draws, delta_pp={k: summary(seq) for k, seq in values.items()})


def compare(doc, records, rules):
    table = []
    pairs = []
    for c in ev.CONDS:
        fields = CLEAN if c == "C0" else ev.METRICS
        rows = [r for r in records if r["condition"] == c]
        for name in rules:
            cells = {k: summary([pct(r["metrics"][name][k]) for r in rows]) for k in fields}
            table.append(
                {
                    "condition": c,
                    "method" if rules == ev.METHODS else "strategy": name,
                    "metrics": cells,
                }
            )
        for other in rules[1:]:
            delta = pair(rows, rules[0], other, fields)
            pairs.append(
                dict(condition=c, removed=other, **delta)
                if rules == ev.METHODS
                else dict(condition=c, contrast="G - J", **delta)
            )
            if rules == ev.PAIR and c != "C0":
                ev.verify(
                    doc["report"]["differences"][c],
                    c + " 配对差",
                    delta_pp=delta["delta_pp"]["rec"],
                )
    if rules == ev.METHODS:
        ev.verify(
            doc["report"],
            "表 D2",
            table_D2=table,
            paired=pairs,
            unit="percent",
            difference="Full minus ablation (pp)",
        )
    else:
        ev.verify(doc["report"], "附表 D3", table_D3=table, table_unit="percent")
    return table, pairs


def sweep(doc):
    levels = []
    for rule, alpha in zip(ev.SWEEP, ev.ALPHA, strict=True):
        p = doc["decisions"][rule]["policy"]
        levels.append(dict(rule=rule, alpha=alpha, threshold=p["threshold"]))
    thresholds = [a["threshold"] for a in levels]
    need(thresholds == sorted(thresholds, reverse=True), "验证阈值非单调")
    for m in doc["members"]:
        prev = None
        seen = set()
        need(len(m["detail"]) == 4 and set(m["metrics"]) == set(ev.SWEEP), "验证档位不完整")
        for i, rule in enumerate(ev.SWEEP):
            cells = m["metrics"][rule]
            for k in ev.METRICS:
                a = cells[k]
                need(a == ev.rate(a["numerator"], a["denominator"]), m["token"] + " 验证读数不符")
            rec, prec, uar = (cells[k] for k in ("rec", "prec", "uar"))
            need(
                rec["numerator"] == prec["numerator"]
                and rec["numerator"] + uar["numerator"]
                == prec["denominator"]
                <= cells["cov"]["numerator"],
                "验证报警计数不守恒",
            )
            if prev is not None:
                added = m["detail"][i - 1]
                hit, other = (cells[k]["numerator"] - prev[k]["numerator"] for k in ("rec", "uar"))
                ev.verify(added, rule, new_hits=hit, new_background=other)
                need(
                    cells["cov"] == prev["cov"]
                    and all(
                        cells[k]["denominator"] == prev[k]["denominator"] for k in ("rec", "uar")
                    )
                    and len(added["points"]) == hit + other
                    and sum(added["hits"]) == hit,
                    "相邻档分母或新增点不符",
                )
                for point, score, flag in zip(
                    added["points"], added["scores"], added["hits"], strict=True
                ):
                    t, s, j = point
                    need(
                        2 <= t <= 17
                        and 0 <= s < 12
                        and 0 <= j < 17
                        and tuple(point) not in seen
                        and type(flag) is bool
                        and thresholds[i] < score <= thresholds[i - 1],
                        "验证档位新增点重复或越界",
                    )
                    seen.add(tuple(point))
            prev = cells
    records = rounds(doc, ev.SWEEP)
    curves = {}
    for k, conditions in [("rec", ev.CONDS[1:3]), ("uar", ev.CONDS[:3])]:
        curves[k] = [
            dict(
                condition=c,
                rule=rule,
                alpha_pct=a * 100,
                rate_pct=summary(
                    [pct(r["metrics"][rule][k]) for r in records if r["condition"] == c]
                ),
            )
            for c in conditions
            for rule, a in zip(ev.SWEEP, ev.ALPHA, strict=True)
        ]
    ev.verify(
        doc["report"],
        "验证五档",
        levels=levels,
        preset_pct=0.5,
        log_axis_pct=[a * 100 for a in ev.ALPHA],
        combinations=len(doc["members"]) * 5,
        figure_D3=curves,
    )
    return dict(
        levels=levels,
        curves=curves,
        rounds=records,
        members=doc["members"],
        preset_pct=0.5,
        coverage="signed member counts and interval changes only",
    )


def video_report(members, training, rule):
    clean = [r for r in members if r["condition"] == "C0"]
    vids = sorted({r["video"] for r in clean})
    need(len(vids) == 16, "测试侧需要完整的 16 个视频名册")
    by_draw = {
        d: [r for r in members if r["condition"] == "C4" and r["draw"] == d] for d in (1, 2, 3)
    }
    videos = []
    means = []
    for v in vids:
        draws = []
        for d, group in by_draw.items():
            rows = [m for m in group if m["video"] == v]
            rec = pool(rows, rule, ["rec"])["rec"]
            draws.append(dict(draw=d, seed=rows[0]["seed"], rec=rec))
        values = [pct(row["rec"]) for row in draws]
        valid = [x for x in values if x is not None]
        if valid:
            means.append(mean(valid))
        videos.append(
            dict(
                video=v,
                C0=pool([m for m in clean if m["video"] == v], rule, CLEAN),
                C4=draws,
                rec_pct=summary(values),
            )
        )
    stats = dict(mean=None, sd=None, min=None, max=None)
    if len(means) == 16:
        stats = dict(
            mean=float(mean(means)), sd=stdev(means), min=float(min(means)), max=float(max(means))
        )
    train = pool(training, rule, CLEAN)
    base = pct(train["uar"])
    pooled = [dict(draw=d, rec=pool(rows, rule, ["rec"])["rec"]) for d, rows in by_draw.items()]
    return dict(
        videos=videos,
        train=train,
        target=pool(clean, rule, CLEAN),
        valid_videos=f"{len(means)}/16",
        between_videos_pct=stats,
        pooled=pooled,
        upper_reference_pct=stats["mean"],
        lower_reference_pct=float(base) if base is not None else None,
    )


def rebuild(query, path, digest, seal, binding):
    source = dict(receipt_sha256=digest, scope=ev.SCOPE, formal=False)
    data = dict(
        schema="atsr.presentation.thresholds.v1",
        query=query,
        source=source,
        mode=ev.SCOPE,
        formal=False,
        formal_eligible=False,
    )
    if query == FIGURE:
        (val, val_pin), (path, test_pin) = ev.joined(path, digest)
        validation = ev.receipt(val, val_pin, "1.3A")
        data["validation"] = sweep(validation)
        source.update(
            validation=val_pin,
            validation_calibration=validation["decisions"]["sweep-1"]["policy"]["calibration"],
            validation_decisions={n: v["sha256"] for n, v in validation["decisions"].items()},
        )
    else:
        test_pin = digest
    rules = ev.METHODS if query == ABLATION else ev.PAIR
    doc = ev.receipt(path, test_pin, "1.2" if query == ABLATION else "1.3B")
    evidence = ev.open_test(path, doc, seal, binding, rules, transfer=query == FIGURE)
    source.update(
        test=test_pin,
        public=doc["public_sha256"],
        private=doc["private_sha256"],
        batch=doc["batch"]["sha256"],
        seal=doc["seal_sha256"],
        selection=doc["selection_version"],
        implementation=fp(doc["implementation"]),
        detector=fp(doc["detector"]),
        policies=evidence["policies"],
    )
    records = rounds(doc, rules)
    table, pairs = compare(doc, records, rules)
    data.update(
        members=doc["members"],
        point_checks=evidence["checks"],
        rounds=records,
        table=table,
        paired=pairs,
        unit="percent",
        paired_unit="pp",
    )
    if query == FIGURE:
        data["training"] = evidence["training"]
        reports = {}
        signed = doc["report"]["transfer"]
        ev.verify(signed, "训练标定", calibration=source["policies"]["G"]["calibration"])
        for rule in rules:
            reports[rule] = video_report(doc["members"], data["training"], rule)
            ev.verify(signed[rule], rule + " 逐视频", **reports[rule])
        data["transfer"] = reports
    return data


def export(out, query, receipt, receipt_sha256, seal, binding):
    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    if query == FIGURE:
        from .presentation_threshold_plot import publish
    else:
        from .presentation_threshold_tables import publish
    result = publish(root, data)
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        members=len(data["members"]),
        conditions=len(ev.CONDS),
        source=data["source"],
        template="not_run",
        printing="not_run",
        **result,
    )
