"""五条件的原生表和可见单元格回读。"""

from utils.io import need, read, save
from ..presentation import NAMES
from . import presentation_thresholds as stats
from .presentation_threshold_evidence import CONDS, METHODS, METRICS, PAIR

LABELS = {
    "Full": "PAD",
    "MedSub": "PAD w/o MedSub",
    "ScaleNorm": "PAD w/o ScaleNorm",
    "PeakFilter": "PAD w/o PeakFilter",
    "G": "全局报警阈值",
    "J": "逐关节报警阈值",
}


def caption(query):
    d2 = query == stats.ABLATION
    prefix = (
        "四种方案共用可判定掩码。完整 PAD 使用冻结阈值，三项消融分别标定阈值。"
        if d2
        else r"两种策略的目标报警比例均为 0.5\%，共用异常分数、可判定掩码和局部峰值。"
    )
    return dict(
        zh=(
            "五项测试条件下的 PAD 组件消融结果"
            if d2
            else "相同目标报警比例下两种阈值策略的检测表现"
        )
        + "（合成演示）",
        en=(
            "PAD component ablations under five test conditions"
            if d2
            else "Detection with two threshold strategies at the same target alarm rate"
        )
        + " (synthetic demonstration)",
        reference=("各组件移除前后的检测表现" if d2 else "全局与逐关节报警阈值的检测表现")
        + r"见表~\ref{tab:"
        + query
        + "}。",
        note=prefix
        + ("C0（Clean）" if d2 else "Clean")
        + " 只测一次，Rec 与 Prec 不适用，以“—”表示。其余条件每轮先汇集所有视频的点数，再对有效轮次等权。报告三轮的均值和样本标准差。有效轮数不足三轮时以方括号标注，单轮只报单值，无有效轮次记“—”。",
    )


def number(k, cell, clean):
    if not cell or not cell["valid"]:
        return "—"
    n = cell["valid"]
    precision = 3 if k == "uar" else 2
    out = f"{cell['mean']:.{precision}f}"
    if n >= 2:
        out += f"±{cell['sd']:.{precision}f}"
    if not clean and n < 3:
        out += f" [{n}]"
    return out


def render(data, title):
    q = data["query"]
    d2 = q == stats.ABLATION
    head = "检测方案" if d2 else "阈值策略"
    widths = (16, 34, 23, 23, 23, 28) if d2 else (26, 24, 23, 23, 23, 28)
    columns = "".join(r">{\centering\arraybackslash}m{" + str(w) + "mm}" for w in widths)
    header = [
        r"\toprule",
        "实验条件 & " + head + r" & Cov（\%） & Rec（\%） & Prec（\%） & UAR（\%） \\",
        r"\midrule",
    ]
    lines = [
        title["reference"],
        r"\begingroup\zihao{-5}\rmfamily\songti",
        r"\setlength{\LTcapwidth}{147mm}\setlength{\tabcolsep}{0pt}",
        r"\setlength{\LTleft}{0pt plus 1fil}\setlength{\LTright}{0pt plus 1fil}",
        r"\renewcommand{\arraystretch}{1.25}",
        r"\begin{longtable}{" + columns + "}",
        r"\caption{" + title["zh"] + r"}\label{tab:" + q + r"}\\",
        r"\caption*{Table~\thetable\quad " + title["en"] + r"}\\",
        *header,
        r"\endfirsthead",
        r"\caption[]{" + title["zh"] + r"（续）}\\",
        *header,
        r"\endhead",
        r"\midrule",
        r"\multicolumn{6}{r}{续下页}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\multicolumn{6}{p{147mm}}{注　" + title["note"] + r"}\\",
        r"\endlastfoot",
    ]
    methods = METHODS if d2 else PAIR
    for i, row in enumerate(data["table"]):
        c = row["condition"]
        method = row["method" if d2 else "strategy"]
        if method == methods[0]:
            if i:
                lines.append(r"\addlinespace[2pt]")
            label = c if d2 else NAMES[c]
            group = r"\multirow{" + str(len(methods)) + "}{*}{" + label + "}"
        else:
            group = ""
        cells = [number(k, row["metrics"].get(k), c == "C0") for k in METRICS]
        lines.append(
            " & ".join([group, LABELS[method], *cells])
            + (r" \\" if method == methods[-1] else r" \\*")
        )
    return "\n".join([*lines, r"\end{longtable}", r"\endgroup", ""])


def check(data, title, tex):
    d2 = data["query"] == stats.ABLATION
    need(caption(data["query"]) == title and render(data, title) == tex, "原生表或题注与来源不符")
    methods = METHODS if d2 else PAIR
    body = tex.split(r"\endlastfoot")[1]
    rows = [r.split(" & ") for r in body.splitlines() if " & " in r]
    result = []
    for (c, name), row in zip(((c, m) for c in CONDS for m in methods), rows, strict=True):
        need(row[1] == LABELS[name] and len(row) == 6, "可见表行顺序错误")
        row[-1] = row[-1].split(" \\")[0]
        group = [r for r in data["rounds"] if r["condition"] == c]
        for k, value in zip(METRICS, row[2:], strict=True):
            raw = (
                [stats.pct(r["metrics"][name][k]) for r in group]
                if c != "C0" or k in stats.CLEAN
                else []
            )
            summary = stats.summary(raw) if raw else None
            need(value == number(k, summary, c == "C0"), f"{c}/{name}/{k} 与逐轮读数不符")
            result.append(
                dict(
                    condition=c,
                    method=name,
                    metric=k,
                    visible=value,
                    raw=summary,
                    reason="not_applicable" if not raw else summary["reason"],
                )
            )
    return result


def publish(root, data):
    titles = caption(data["query"])
    save(root / "caption.json", titles)
    path = root / "table.tex"
    path.write_text(render(data, titles), encoding="utf-8")
    cells = check(
        read(root / "detail.json"), read(root / "caption.json"), path.read_text(encoding="utf-8")
    )
    save(root / "cells.json", cells)
    return dict(automatic="tex-checked", cell_count=len(cells))
