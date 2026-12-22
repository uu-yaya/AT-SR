"""D6 的共同候选、逐轮排序与 D8 配对差。只使用验封后的 Verify 材料。"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil, floor, fsum, isclose, log2
from statistics import mean, stdev

import numpy as np
from utils.io import need, read, save, sha
from ..presentation import NAMES
from . import presentation_ranking_evidence as ev

MAIN = "candidate-evidence"
DENSITY = "candidate-density"
ADDED = "added-evidence"
SCORES = ("pad", "ext", "abs")
CATEGORIES = ("beneficial", "neutral", "harmful")
PRIORITY = ("C5", "C3", "C4", "C6", "C7")
DIFF = ("valid", "evidence", "accepted", "modified", "sec", "umr", "nmeoff")


def summarize(rows, field, signed=False):
    valid = [(row["draw"], row[field]) for row in rows if row[field] is not None]
    values = [v for _, v in valid]
    n = len(values)
    summary = dict(
        draws=[d for d, _ in valid],
        n=n,
        mean=float(mean(values)) if n else None,
        sd=stdev(values) if n > 1 else None,
        status="undefined" if n == 0 else "single" if n == 1 else "multiple",
    )
    if signed:
        summary.update(
            positive=sum(v > 0 for v in values),
            negative=sum(v < 0 for v in values),
            equal=values.count(0),
        )
    return summary


def auc(points):
    """逐组累计平分对，保留分数形式直到配对差汇总。"""
    pos = [p for p in points if p["category"] == "beneficial"]
    neg = [p for p in points if p["category"] == "harmful"]
    n = len(pos) * len(neg)
    missing = [label for label, group in [("beneficial", pos), ("harmful", neg)] if not group]
    result = dict(pairs=n, reason="missing " + ",".join(missing) if missing else None)
    for k in SCORES:
        if not n:
            result[k] = None
            continue
        below = 0
        twice = 0
        ordered = sorted((*pos, *neg), key=lambda p: p[k])
        from itertools import groupby

        for _, group in groupby(ordered, key=lambda p: p[k]):
            count = Counter(p["category"] for p in group)
            twice += count["beneficial"] * (2 * below + count["harmful"])
            below += count["harmful"]
        result[k] = Fraction(twice, 2 * n)
    result["delta"] = result["ext"] - result["pad"] if n else None
    return result


def choose(samples, label):
    group = [p for p in samples if p["category"] == label]
    if not group:
        return None
    first = min(p["draw"] for p in group)
    rows = sorted([p for p in group if p["draw"] == first], key=lambda p: p["gain"])
    # 偶数个样本时，中间两值离精确中位数等距。相同值全部按身份解并列。
    middle = [p["gain"] for p in rows[(len(rows) - 1) // 2 : len(rows) // 2 + 1]]
    return min((p for p in rows if p["gain"] in middle), key=lambda p: p["key"])


def select(groups):
    history = []
    for c in PRIORITY:
        samples = []
        none = 0
        for d in (1, 2, 3):
            rows = groups.get((c, d))
            if not rows:
                raise FileNotFoundError(f"{c} 第 {d} 轮未签收，不能启用替补")
            samples.extend(p for r in rows for p in r["points"])
            none += sum(r["no_evidence"] for r in rows)
        history.append(dict(condition=c, common=len(samples), no_evidence=none))
        if samples:
            return dict(
                condition=c,
                samples=samples,
                history=history,
                no_evidence=none,
                cases={k: choose(samples, k) for k in CATEGORIES},
            )
    return dict(
        condition=None,
        samples=[],
        history=history,
        no_evidence=sum(r["no_evidence"] for r in history),
        cases={},
    )


def edges(vals, unit, target):
    # 固定零点网格。仅按事先指定的二倍数规则拓宽分箱，范围含阈值、零线和全部点。
    lo = min(0.0, min(vals))
    hi = max(unit, max(vals))
    step = unit * 2 ** max(0, ceil(log2((hi - lo) / (target * unit))))
    return [step * i for i in range(floor(lo / step) - 1, ceil(hi / step) + 2)]


def density_view(samples):
    x = [p["ext"] for p in samples]
    y = [p["gain"] for p in samples]
    xe = edges([ev.LIMIT, *x], 0.25, 44)
    ye = edges([ev.EPS, -ev.EPS, *y], 0.125, 26)
    flat = len(set(x)) == 1 or len(set(y)) == 1
    bins = np.histogram2d(x, y, [xe, ye])[0].astype(int)
    need(int(bins.sum()) == len(x), "分箱遗失点次")
    return dict(
        x_edges=xe,
        y_edges=ye,
        counts=bins.tolist(),
        mode="points" if flat else "bins",
        accepted=sum(a > ev.LIMIT for a in x),
        rejected=sum(a <= ev.LIMIT for a in x),
        per_class=dict(Counter(p["category"] for p in samples)),
    )


def ranking(report, data, scenes):
    groups = defaultdict(list)
    for m in data["clips"]:
        groups[m["condition"], m["draw"]].append(m)
    selected = select(groups)
    records = []
    points = []
    for c in sorted({m["condition"] for m in data["clips"]}):
        rows = []
        for d in (1, 2, 3):
            clips = groups[c, d]
            need(clips, f"{c} 第 {d} 轮缺签收")
            included = [p for m in clips for p in m["points"]]
            counts = Counter(p["category"] for p in included)
            row = {
                k: sum(m[k] for m in clips)
                for k in ("offsets", "missed", "no_candidate", "no_evidence")
            }
            need(
                sum(counts.values()) + row["missed"] + row["no_candidate"] + row["no_evidence"]
                == row["offsets"],
                "偏移分母不守恒",
            )
            row.update(
                condition=c,
                draw=d,
                common=len(included),
                **{k: counts[k] for k in CATEGORIES},
                **auc(included),
            )
            rows.append(row)
            records.append({k: float(v) if isinstance(v, Fraction) else v for k, v in row.items()})
        item = dict(condition=c, **{k: summarize(rows, k) for k in (*SCORES, "delta")})
        points.append(item)
    ev.verify(
        report,
        "D6(a)",
        rounds=records,
        write_back=False,
        figure_D6a=dict(chance=0.5, points=points),
    )
    for row, pt in zip(report["D7"], points, strict=True):
        ev.verify(row, "D7", **pt)
    ev.verify(
        report["density"],
        "密度",
        lines=[-ev.EPS, 0, ev.EPS],
        threshold=ev.LIMIT,
        x="ext",
        y="gain",
        samples=[
            p for m in data["clips"] if m["condition"] == selected["condition"] for p in m["points"]
        ],
    )
    selected.update(threshold=ev.LIMIT, epsilon=ev.EPS, examples=[], omitted=[])
    if selected["condition"]:
        ev.verify(
            report["density"],
            "密度",
            condition=selected["condition"],
            no_evidence=selected["no_evidence"],
            cases=selected["cases"],
        )
        selected["view"] = density_view(selected["samples"])
        for label in ("beneficial", "harmful"):
            case = selected["cases"][label]
            if case is None:
                selected["omitted"].append(label)
                continue
            scene = scenes[case["token"]][case["alarm_index"]]
            selected["examples"].append(dict(point=case, scene=scene))
    else:
        need(not any(report["density"]["cases"].values()), "空分布却有案例")
        selected["omitted"] = ["beneficial", "harmful"]
    data.update(rounds=records, points=points, density=selected)
    return data


def gate_round(clips):
    first = clips[0]
    record = {k: first[k] for k in ("condition", "draw", "seed", "group")}
    for k in ("valid", "untouched", "offsets"):
        record[k] = sum(m[k] for m in clips)
    for k in ("added", "rejected", "avoided", "no_evidence"):
        record[k] = sum(len(m[k]) for m in clips)
    for name in ("limb", "full"):
        scheme = [m["methods"][name] for m in clips]
        v = {k: sum(m[k] for m in scheme) for k in ("evidence", "accepted", "modified")}
        v.update(valid=record["valid"], error_sum=fsum(m["error_sum"] for m in scheme))
        for field, numerator, denominator, scale in [
            ("sec", "evidence", "valid", 100),
            ("umr", "modified", "untouched", 100),
            ("nmeoff", "error_sum", "offsets", 1),
        ]:
            v[field] = scale * v[numerator] / record[denominator] if record[denominator] else None
        record[name] = v
    a, b = record["limb"], record["full"]
    change = {k: b[k] - a[k] if b[k] is not None else None for k in DIFF}
    record["delta"] = change
    need(
        (change["evidence"], -change["accepted"], -change["modified"])
        == (record["added"], record["rejected"], record["avoided"])
        and b["evidence"] + record["no_evidence"] == record["valid"],
        "新增、转拒或实改计数不守恒",
    )
    altered = [p for m in clips for p in m["affected"] if p["offset"]]
    total = fsum(p["gain"] for p in altered)
    if record["condition"] == "C0":
        need(record["offsets"] == 0 and change["nmeoff"] is None, "Clean 误报偏移误差")
    if record["offsets"]:
        need(
            isclose(total / record["offsets"], change["nmeoff"], abs_tol=1e-12),
            "G 未能还原偏移误差变化",
        )
    return record, Counter(p["category"] for p in altered)


def coverage(report, data):
    groups = defaultdict(list)
    for m in data["clips"]:
        groups[m["condition"], m["draw"]].append(m)
    records = []
    table = []
    figure = []
    for c in ev.GATE:
        rows = []
        counts = Counter()
        for d in [None] if c == "C0" else [1, 2, 3]:
            row, classes = gate_round(groups[c, d])
            rows.append(row)
            counts.update(classes)
        records.extend(rows)
        value = {
            k: sum(r[k] for r in rows)
            for k in (
                "added",
                "rejected",
                "avoided",
                "no_evidence",
                "valid",
                "offsets",
                "untouched",
            )
        }
        value.update(
            condition=c,
            rejected_offsets=sum(counts.values()),
            rejected_offset_categories={k: counts[k] for k in CATEGORIES},
        )
        for name in ("limb", "full", "delta"):
            series = [dict(draw=r["draw"], **r[name]) for r in rows]
            value[name] = {
                k: summarize(series, k, name == "delta") for k in ("sec", "umr", "nmeoff")
            }
        table.append(value)
        names = ("limb", "full", "delta")
        figure.append(
            dict(
                condition=c,
                points={k: value[k]["sec"] for k in names},
                rounds=[dict(draw=r["draw"], **{k: r[k]["sec"] for k in names}) for r in rows],
            )
        )
    for signed, row in zip(report["rounds"], records, strict=True):
        ev.verify(signed, "D8 逐轮", **row)
    for signed, row in zip(report["D8"], table, strict=True):
        for name in ("limb", "full", "delta"):
            ev.verify(signed[name], "D8 " + name, **row[name])
        ev.verify(
            signed,
            "D8 合计",
            **{k: v for k, v in row.items() if k not in ("limb", "full", "delta")},
        )
    ev.verify(report, "D6(b)", figure_D6b=figure)
    data.update(rounds=records, table=table, groups=figure)
    return data


def rebuild(query, receipt, digest, seal, binding):
    data = dict(
        schema="atsr.presentation.ranking.v1",
        query=query,
        scope=ev.VERIFY["scope"],
        formal=False,
        formal_eligible=False,
        source=dict(receipt=digest, scope=ev.VERIFY["scope"]),
    )
    rank = gate = (receipt, digest)
    if query == MAIN:
        need(seal is None, "联合清单应由各侧目录关联各自封存")
        rank, gate = ev.joint(receipt, digest)
    if query != ADDED:
        doc, payload, scenes = ev.read(*rank, binding, True, seal=seal, density=query == DENSITY)
        data["ranking"] = ranking(doc, payload, scenes)
        data["source"]["ranking"] = payload["source"]
    if query != DENSITY:
        doc, payload, _ = ev.read(*gate, binding, False, seal=seal)
        data["coverage"] = coverage(doc, payload)
        data["source"]["coverage"] = payload["source"]
    if query == MAIN:
        a, b = data["ranking"], data["coverage"]
        ev.verify(a["source"], "跨图来源", batch=b["source"]["batch"], pad=b["source"]["pad"])
        common = {m["token"]: m["pad"] for m in a["checks"]}
        for m, chk in zip(b["clips"], b["checks"], strict=True):
            if m["condition"] != "C0":
                need(common.get(m["token"]) == chk["pad"], "跨图共同成员错配")
    return data


def signed(num, digits):
    if num is None:
        return "—"
    value = f"{num:.{digits}f}"
    return value.lstrip("-") if not float(value) else ("+" if num > 0 else "−") + value.lstrip("-")


def reading(cell, digits):
    text = signed(cell["mean"], digits)
    if cell["sd"] is not None:
        text += f"±{cell['sd']:.{digits}f}"
    return text


def table(root, data):
    title = dict(
        zh="补充头肩虚拟骨段后的结构证据与写回变化（合成演示）",
        en="Effects of virtual head–shoulder segments on evidence and write-back (synthetic demonstration)",
        note="变化量均为加入头肩虚拟骨段后减加入前。新增证据按点次累计。Clean 只测一次，无人工偏移，偏移误差变化记“—”。其余条件按轮汇集点级计数，再报告三轮均值和样本标准差。",
    )
    save(root / "caption.json", title)
    rows = data["coverage"]["table"]
    lines = [
        r"新增结构证据及写回变化见表~\ref{tab:added-evidence}。",
        r"\begin{table}[htbp]\centering\zihao{-5}\rmfamily\songti",
        r"\caption{" + title["zh"] + r"}\label{tab:added-evidence}",
        r"\caption*{Table~\thetable\quad " + title["en"] + "}",
        r"\setlength{\tabcolsep}{0pt}\renewcommand{\arraystretch}{1.4}",
        r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}lccc@{}}",
        r"\toprule",
        r"实验条件 & 新增证据（点次） & UMR 变化（pp） & 偏移修复误差变化 \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            " & ".join(
                [
                    NAMES[r["condition"]],
                    str(r["added"]),
                    reading(r["delta"]["umr"], 3),
                    reading(r["delta"]["nmeoff"], 4),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\par\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + title["note"],
            r"\end{minipage}\end{table}",
            "",
        ]
    )
    path = root / "table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    saved = read(root / "detail.json")["coverage"]
    cells = check_table(saved, path.read_text(encoding="utf-8"))
    save(root / "cells.json", cells)
    return dict(automatic="tex-checked", cell_count=12)


def check_table(data, tex):
    body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    cells = []
    for c, line in zip(ev.GATE, body, strict=True):
        rows = [r for r in data["rounds"] if r["condition"] == c]
        expected = [NAMES[c], str(sum(r["added"] for r in rows))]
        for k, n in (("umr", 3), ("nmeoff", 4)):
            vals = [dict(draw=r["draw"], value=r["delta"][k]) for r in rows]
            expected.append(reading(summarize(vals, "value"), n))
        need(line == " & ".join(expected) + r" \\", f"{c} 可见值与逐轮计数不符")
        cells.append(dict(condition=c, visible=expected))
    return cells


def export(out, query, receipt, receipt_sha256, seal, binding):
    data = rebuild(query, receipt, receipt_sha256, seal, binding)
    folder = out / query
    folder.mkdir()
    save(folder / "detail.json", data)
    if query == ADDED:
        result = table(folder, data)
    else:
        from .presentation_ranking_plot import publish

        result = publish(folder, data)
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(folder.iterdir())},
        source=data["source"],
        members=sum(len(data[k]["clips"]) for k in ("ranking", "coverage") if k in data),
        template="not_run",
        printing="not_run",
        **result,
    )
