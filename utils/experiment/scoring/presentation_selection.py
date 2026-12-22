"""等写回量比较。重建精确期望、各自有效的图示比例和共同轮判断。"""

from collections import Counter
from fractions import Fraction
from math import fsum
from statistics import mean, stdev
from utils.io import need, read, save, sha
from ..inputs.build import fingerprint as fp
from .presentation_selection_evidence import (
    CONDITIONS,
    DRAWS,
    TABLE,
    FIGURE,
    signed,
    validate,
    verify,
    budget,
)

METHODS = ("random", "topk", "full")
CONTROLS = METHODS[:2]
RATES = {"retention_pp": "retention_pct", "rejection_pp": "rejection_pct"}


def numeric(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else float(value)
    if isinstance(value, dict):
        return {k: numeric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [numeric(v) for v in value]
    return value


def trend(pairs):
    valid = [(d, Fraction(v) if type(v) is int else v) for d, v in pairs if v is not None]
    values = [v for d, v in valid]
    n = len(valid)
    avg = mean(values) if n else None
    return dict(
        n=n,
        draws=[d for d, _ in valid],
        mean=avg,
        sd=stdev(values) if n > 1 else None,
        status="multiple" if n > 1 else "single" if n else "undefined",
        positive=sum(v > 0 for v in values),
        negative=sum(v < 0 for v in values),
        equal=values.count(0),
        mean_exact=str(avg) if isinstance(avg, (Fraction, int)) else None,
        direction=None if not n else (avg > 0) - (avg < 0),
    )


def expectation(n, k, fixed, total):
    need(0 <= k <= n and (n or fixed == total), "写回预算或固定贡献错误")
    if not n:
        return fixed
    p = Fraction(k, n)
    return (1 - p) * fixed + p * total


def aggregate(clips):
    meta = budget(clips)
    n, k, m = [meta[x] for x in ("N", "K", "M")]
    u = sum(c["untouched"] for c in clips)
    entries = [(c["token"], a) for c in clips for a in c["candidates"]]
    index = {(t, a["alarm_index"]): a for t, a in entries}
    points = [((c["token"], p["alarm_index"]), p) for c in clips for p in c["offsets"]]
    size = len(points)
    counts = Counter(p["quality"] for _, p in points)
    common = [key for key, p in points if p["quality"] in ("beneficial", "harmful", "neutral")]
    B, H = counts["beneficial"], counts["harmful"]
    reasons = {
        k: counts[k] for k in ("missed", "no_evidence", "no_candidate", "unevaluable", "neutral")
    }
    need(
        B + H + sum(reasons.values()) == size and len(index) == len(entries), "偏移点或候选计数不符"
    )

    def actual(mode):
        ids = {
            key
            for key, a in index.items()
            if (mode == "all" or (not a["evidence"] if mode == "fixed" else a[mode]))
        }
        changed = [index[key] for key in ids if index[key]["modified"]]
        need(len(ids) == dict(fixed=m, all=n + m, topk=k + m, full=k + m)[mode], "写回数量不符")
        return dict(
            modified=len(changed),
            untouched_modified=sum(a["untouched"] for a in changed),
            error_sum=fsum(p["all_error"] if key in ids else p["input_error"] for key, p in points),
            b=sum(key in ids for key, p in points if p["quality"] == "beneficial"),
            r=sum(key not in ids for key, p in points if p["quality"] == "harmful"),
        )

    fixed, all_writes = actual("fixed"), actual("all")
    random = {field: expectation(n, k, fixed[field], all_writes[field]) for field in fixed}
    if n == 0:
        random["b"] = random["r"] = 0

    def metrics(cost, accepted, include_rates=False):
        mod = cost["modified"]
        unperturbed = cost["untouched_modified"]
        need(
            0 <= unperturbed <= min(u, mod) and mod <= accepted and mod - unperturbed <= size,
            "实改与分母不符",
        )
        result = dict(
            accepted=accepted,
            modified=mod,
            untouched_modified=unperturbed,
            umr=Fraction(100 * unperturbed, u) if u else None,
            error_sum=cost["error_sum"],
            nmeoff=cost["error_sum"] / size if size else None,
        )
        if include_rates:
            b, r = cost["b"], cost["r"]
            result.update(
                b=b,
                r=r,
                retention_pct=Fraction(100 * b, B) if B else None,
                rejection_pct=Fraction(100 * r, H) if H else None,
            )
        return result

    methods = {
        name: metrics(random if name == "random" else actual(name), k + m, True) for name in METHODS
    }
    if k in (0, n):
        need(methods["random"] == methods["full"] == methods["topk"], "无选择空间时方案不一致")
    diffs = {}
    for name in CONTROLS:
        diffs[name] = {
            k: methods["full"][v] - methods[name][v] if methods["full"][v] is not None else None
            for k, v in dict(RATES, umr="umr", nmeoff="nmeoff", modified="modified").items()
        }
    exact = {
        name: {f: str(q) for f, q in values.items() if isinstance(q, Fraction)}
        for name, values in dict(diffs, expectations=methods["random"]).items()
    }
    undefined = {
        f: why
        for f, why in dict(
            umr="no_untouched",
            nmeoff="no_offset",
            retention_pct="no_beneficial",
            rejection_pct="no_harmful",
        ).items()
        if methods["full"][f] is None
    }
    return dict(
        **{x: clips[0][x] for x in ("group", "draw", "condition")},
        **meta,
        **reasons,
        B=B,
        H=H,
        members=len(clips),
        modified=methods["topk"]["modified"],
        full_changes=methods["full"]["modified"],
        selection=0 < k < n,
        p=Fraction(k, n) if n else None,
        untouched=u,
        offsets=size,
        common_sha256=fp(common),
        methods=methods,
        delta=diffs,
        exact=exact,
        undefined=undefined,
        fixed=metrics(fixed, m),
        all=metrics(all_writes, n + m),
    )


def judgment(rows, ctrl):
    eligible = [r for r in rows if 0 < r["K"] < r["N"]]
    common = [r for r in eligible if r["B"] and r["H"]]

    def differences(items):
        return {k: trend((r["draw"], r["delta"][ctrl][k]) for r in items) for k in RATES}

    joint = differences(common)
    positive = [r["draw"] for r in common if all(r["delta"][ctrl][k] > 0 for k in RATES)]
    n = len(common)
    joint.update(
        n=n,
        draws=[r["draw"] for r in common],
        status="multiple" if n > 1 else "single" if n else "no_common_draw",
        both_positive=len(positive),
        both_positive_draws=positive,
        both_means_higher=all(joint[k]["mean"] > 0 for k in RATES) if n >= 2 else None,
    )
    return dict(single=differences(eligible), joint=joint)


def summarize(rows, query):
    need([(r["condition"], r["draw"]) for r in rows] == DRAWS, "条件或轮次次序错误")
    table = {}
    quality = {}
    decision = {}
    figure = dict(conditions=list(CONDITIONS[1:]), methods=list(METHODS), a={}, b={})
    for c in CONDITIONS:
        items = [r for r in rows if r["condition"] == c]

        def total(k):
            return sum(r[k] for r in items)

        def series(method, field):
            return trend((r["draw"], r["methods"][method][field]) for r in items)

        def count(method, field):
            return sum(r["methods"][method][field] for r in items)

        no_choice = [r["draw"] for r in items if not r["selection"]]
        if query == TABLE:
            table[c] = dict(
                **{k: total(k) for k in ("N", "K", "M", "accepted")},
                draws=[r["draw"] for r in items],
                no_choice_draws=no_choice,
                methods={
                    name: dict(
                        modified=count(name, "modified"),
                        modified_per_draw=series(name, "modified"),
                        umr=series(name, "umr"),
                        nmeoff=series(name, "nmeoff"),
                    )
                    for name in METHODS
                },
            )
        elif c != "C0":
            h = decision[c] = {name: judgment(items, name) for name in CONTROLS}
            methods = {
                name: dict(
                    b=count(name, "b"),
                    r=count(name, "r"),
                    **{rate: series(name, rate) for rate in RATES.values()},
                )
                for name in METHODS
            }
            valid = {}
            for panel, (key, rate) in zip(("a", "b"), RATES.items(), strict=True):
                diff = {ctrl: h[ctrl]["single"][key] for ctrl in CONTROLS}
                valid[rate] = diff["random"]["draws"]
                figure[panel][c] = dict(
                    series={name: methods[name][rate] for name in METHODS},
                    eligible_draws=valid[rate],
                    eligible_delta_pp=diff,
                )
            quality[c] = dict(
                **{
                    k: total(k)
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
                eligible_draws=valid,
                no_choice_draws=no_choice,
            )
    return numeric(
        dict(D10c=table) if query == TABLE else dict(D10e=quality, figure_D7_2=figure, H7b=decision)
    )


def rebuild(query, receipt, digest, seal=None, binding=None):
    need(
        query in (TABLE, FIGURE) and seal is None and binding is None,
        "只接受完整的匹配评分回执和同目录明细",
    )
    r, clips, versions = signed(receipt, digest)
    for c in clips:
        validate(c)
    rows = []
    for (c, d), expected in zip(DRAWS, r["report"]["rounds"], strict=True):
        group = [x for x in clips if (x["condition"], x["draw"]) == (c, d)]
        row = aggregate(group)
        verify(expected, f"{c}/{d}", **numeric(row))
        row.update(tokens=[x["token"] for x in group], seed=group[0]["seed"])
        rows.append(row)
    result = summarize(rows, query)
    verify(r["report"], query, **result)
    source = dict(
        receipt_sha256=digest,
        versions=versions,
        **{
            k: r[k]
            for k in (
                "schema",
                "stage",
                "scope",
                "config",
                "config_sha256",
                "public",
                "details_sha256",
                "preparation_sha256",
                "seal_sha256",
                "environment",
                "source",
                "writeback",
            )
        },
    )
    return dict(
        schema=f"atsr.presentation.{query}.v1",
        query=query,
        mode="synthetic-Verify",
        formal_eligible=False,
        source=source,
        clips=clips,
        rounds=numeric(rows),
        result=result,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    if query == FIGURE:
        from .presentation_selection_plot import publish
    else:
        from .presentation_selection_table import publish
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    cells = publish(root, read(root / "detail.json"))
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        source=data["source"],
        cases=len(data["clips"]),
        pieces=len(data["rounds"]),
        cell_count=cells,
        automatic="svg-checked" if query == FIGURE else "tex-checked",
        printing="not_run",
        template="not_run",
    )


def check_detail(data, query):
    verify(
        data,
        "展示明细",
        query=query,
        schema=f"atsr.presentation.{query}.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
    )
    rows = []
    for (c, d), row in zip(DRAWS, data["rounds"], strict=True):
        group = [x for x in data["clips"] if (x["condition"], x["draw"]) == (c, d)]
        item = aggregate(group)
        verify(
            row,
            f"{c}/{d}",
            **numeric(item),
            tokens=[x["token"] for x in group],
            seed=group[0]["seed"],
        )
        rows.append(item)
    verify(data, query, result=summarize(rows, query))
