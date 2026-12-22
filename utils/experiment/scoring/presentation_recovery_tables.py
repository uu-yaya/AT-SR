"""D11(a)、D11(b)、D12。逐格记录计数、分母、有效轮及原生三线表读数。"""

from collections import defaultdict
from math import fsum
from statistics import mean, stdev

from utils.io import need, read, save
from ..inputs.build import fingerprint as fp

COLUMNS = {
    "fill-overall": ("nme_a", "nme_b", "delta"),
    "fill-modified": (
        "modified",
        "share",
        "local_valid",
        "local_delta",
        "lower",
        "same",
        "higher",
    ),
    "offset-endpoints": (
        "n",
        "detection_rate",
        "modification_rate",
        "input_nme",
        "output_nme",
        "associated",
    ),
}
RATES = {"share", "detection_rate", "modification_rate"}
SIGNED = {"delta", "local_delta"}
TITLES = {
    "fill-overall": (
        "两种端点坐标来源下的缺失填补误差",
        "Imputation error for two sources of endpoint coordinates",
        "比较使用输入骨架和偏移校正骨架的端点坐标时，人工缺失点的填补误差。",
        "方案 A 读取输入骨架，方案 B 读取偏移校正骨架。各方案仅统计成功填补且参考躯干尺度有效的人工缺失点。"
        "归一化平均误差（NME）按参考躯干尺度计算。差值仅用共同可评价点，按 B 减 A 计算。负值表示误差降低。",
    ),
    "fill-modified": (
        "使用已修改端点的人工缺失点的填补误差变化",
        "Changes in imputation error for missing points with modified endpoints",
        "列出共同填补点中使用已修改端点的位置及其误差变化。",
        "至少一个端点被实际修改即计一次，双端变化抵消时也计入。占比以全部共同填补点为分母。"
        "误差评价仅取该组中参考躯干尺度有效的点。归一化平均误差差值按偏移校正骨架减输入骨架计算。"
        "逐点误差差值的绝对值不超过 0.000001 时记为近似不变。末三列合计为可评价点数。",
    ),
    "offset-endpoints": (
        "人工偏移端点的检出率、修改率及修复前后误差",
        "Detection, modification and localization error of perturbed endpoints",
        "比较人工偏移端点的检出与修改情况，并列出其关联的人工缺失点数。",
        "从全部人工缺失点提取人工偏移端点。每轮按片段、球员槽位、帧和关节去重。"
        "两项比例均以全部去重端点为分母。修复前后的归一化平均误差（NME）保留未检出和未修改的端点。"
        "统计关联点时也保留未恢复位置。同一缺失点关联两个端点时只计一次。",
    ),
}
HEADERS = {
    "fill-overall": [
        r" & \multicolumn{2}{c}{缺失填补误差（NME）} & \\",
        r"\cmidrule(lr){2-3}",
        r"条件 & 方案 A（输入骨架） & 方案 B（偏移校正骨架） & 差值（B − A） \\",
    ],
    "fill-modified": [
        r" & \multicolumn{2}{c}{使用已修改端点} & \multicolumn{2}{c}{误差评价} & \multicolumn{3}{c}{填补误差变化（点数）} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"条件 & 点数 & 占比（\%） & 可评价点数 & NME 差值 & 减小 & 近似不变 & 增大 \\",
    ],
    "offset-endpoints": [
        r" & & \multicolumn{2}{c}{端点比例（\%）} & \multicolumn{2}{c}{端点误差（NME）} & \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"条件 & 端点数 & PAD 检出率 & SOR 修改率 & 修复前 & 修复后 & 关联点数 \\",
    ],
}


def number(value, digits, signed=False):
    raw = f"{abs(value):.{digits}f}"
    if not signed or float(raw) == 0:
        return raw
    return ("+" if value > 0 else "−") + raw


def _fraction(field, members):
    """独立从逐点明细还原表格的一轮分子、分母，空分母不变成真零。"""
    if field in COLUMNS["offset-endpoints"]:
        ends = [e for m in members for e in m["endpoints"]]
        if field == "associated":
            union = {
                (m["token"], i)
                for m in members
                for e in m["endpoints"]
                for i in e["links"]
            }
            return len(union), None
        if field == "n":
            return len(ends), None
        if field in RATES:
            key = "detected" if field == "detection_rate" else "changed"
            return sum(e[key] for e in ends), len(ends)
        key = "input_error" if field == "input_nme" else "output_error"
        return fsum(e[key] for e in ends), len(ends)
    common = [p for m in members for p in m["points"] if p["written"]]
    local = [p for p in common if any(p["moved"])]
    if field == "modified":
        return len(local), None
    if field == "share":
        return len(local), len(common)
    if field == "local_valid":
        return sum(p["delta"] is not None for p in local), None
    if field in ("lower", "same", "higher"):
        return sum(p["category"] == field for p in local), None
    rows = local if field == "local_delta" else common
    key = {"nme_a": "error_a", "nme_b": "error_b"}.get(field, "delta")
    errors = [p[key] for p in rows if p[key] is not None]
    return fsum(errors), len(errors)


def _cell(field, groups, recorded, where):
    values = []
    for draw, members in sorted(groups.items()):
        num, den = _fraction(field, members)
        value = num if den is None else num / den if den else None
        values.append(dict(draw=draw, numerator=num, denominator=den, value=value))
    support = [v for v in values if v["value"] is not None]
    raw = [v["value"] for v in support]
    if values[0]["denominator"] is None:
        total = sum(raw)
        need(fp(total) == fp(recorded), f"{where} 点数不一致")
        return dict(unit="points", per_draw=values, total=total, displayed=str(total))
    n = len(raw)
    avg = mean(raw) if n else None
    sd = stdev(raw) if n > 1 else None
    stats = dict(n=n, draws=[v["draw"] for v in support], mean=avg, sd=sd)
    need(
        fp(stats) == fp({k: recorded[k] for k in stats}),
        f"{where} 分母、有效轮或读数不符",
    )
    factor, digits, unit = (100, 2, "%") if field in RATES else (1, 3, "NME")
    text = "—" if not n else number(avg * factor, digits, field in SIGNED)
    if sd is not None:
        text += " ± " + number(sd * factor, digits)
    return dict(unit=unit, per_draw=values, **stats, digits=digits, displayed=text)


def cells(data):
    groups = defaultdict(lambda: defaultdict(list))
    for m in data["members"]:
        groups[m["condition"]][m["draw"]].append(m)
    result = {}
    for c in data["order"]:
        values = data["summary"][c]
        result[c] = {}
        for k in COLUMNS[data["query"]]:
            expected = values[k] if k in values else values["classes"][k]
            result[c][k] = _cell(k, groups[c], expected, f"{c}/{k}")
    return result


def _notes(data, readings):
    q = data["query"]
    rounds = {
        "fill-overall": {"nme_a": "方案 A", "nme_b": "方案 B", "delta": "差值"},
        "fill-modified": {"share": "占比", "local_delta": "差值"},
        "offset-endpoints": {"detection_rate": "端点比例与误差"},
    }[q]
    counts = {readings[c][k]["n"] for k in rounds for c in data["order"]}
    if len(counts) == 1:
        info = f"各项均有 {next(iter(counts))} 个有效轮次。"
    else:
        parts = []
        for k, name in rounds.items():
            by_n = defaultdict(list)
            for c in data["order"]:
                by_n[readings[c][k]["n"]].append(c)
            for n, labels in by_n.items():
                label = "、".join(labels) if len(by_n) > 1 else "各条件"
                parts.append(f"{label} 的{name}有效轮数为 {n}。")
        info = "".join(parts)
    excluded = (
        sum(r["common_invalid"] for r in data["rounds"])
        if q != "offset-endpoints"
        else 0
    )
    scale = (
        f"各轮共有 {excluded} 个共同填补点因尺度无效而不参与误差评价。"
        if excluded
        else ""
    )
    return (
        f"合成测试集每轮 {len(data['roster'])} 个片段。"
        + TITLES[q][3]
        + scale
        + info
        + ("点数按轮累加。" if q != "fill-overall" else "")
        + "各有效轮等权。多轮列均值 ± 样本标准差，单轮列原值，空集上的比例或误差记为“—”。"
    )


def caption(data, readings):
    q = data["query"]
    zh, en, ref, _ = TITLES[q]
    return dict(
        zh=zh + "（合成演示）",
        en=en + " (synthetic demonstration)",
        reference=r"表~\ref{tab:" + q + "} " + ref,
        note=_notes(data, readings),
    )


def render(data, readings, titles):
    q = data["query"]
    cols = COLUMNS[q]
    rows = [
        " & ".join([c, *[readings[c][k]["displayed"] for k in cols]]) + r" \\"
        for c in data["order"]
    ]
    return "\n".join(
        [
            titles["reference"],
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{" + titles["zh"] + "}",
            r"\label{tab:" + q + "}",
            r"\caption*{Table~\thetable\quad " + titles["en"] + "}",
            r"\zihao{-5}\rmfamily\songti",
            r"\setlength{\tabcolsep}{2pt}",
            r"\renewcommand{\arraystretch}{1.25}",
            r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}l"
            + "r" * len(cols)
            + r"@{}}",
            r"\toprule",
            *HEADERS[q],
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}\par\vspace{3pt}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + titles["note"],
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


def check_table(data, text, titles):
    readings = cells(data)
    need(titles == caption(data, readings), "读回的题注或有效轮不符")
    lines = text.splitlines()
    rows = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    for c, row in zip(data["order"], rows, strict=True):
        parts = row.removesuffix(r" \\").split(" & ")
        need(parts[0] == c, f"{c} 条件顺序错误")
        for k, v in zip(COLUMNS[data["query"]], parts[1:], strict=True):
            need(readings[c][k]["displayed"] == v, f"{c}/{k} 表格可见读数不符")
    need(text == render(data, readings, titles), "正文首引、题注或表头有误")
    return readings


def publish(root, data):
    need(
        data["scope"] == "synthetic-Verify"
        and data["formal"] is False
        and data["formal_eligible"] is False,
        "仅合成 Verify",
    )
    readings = cells(data)
    titles = caption(data, readings)
    save(root / "detail.json", data)
    save(root / "caption.json", titles)
    path = root / "table.tex"
    path.write_text(render(data, readings, titles), encoding="utf-8")
    verified = check_table(
        read(root / "detail.json"),
        path.read_text(encoding="utf-8"),
        read(root / "caption.json"),
    )
    save(root / "cells.json", verified)
    return dict(
        cell_count=sum(map(len, verified.values())),
        automatic="tex-checked",
        template="not_run",
        printing="not_run",
    )
