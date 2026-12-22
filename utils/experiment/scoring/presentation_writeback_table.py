"""D10(a) 原生三线表和逐格读数检查。"""

from utils.io import need, read, save
from .presentation_writeback import table, stats
from .presentation_writeback_evidence import TABLE, CONDITIONS, verify

TITLE = dict(
    zh="全部有效候选均写回与完整 SCG 的修复结果（合成演示）",
    en="Writing all valid candidates versus full SCG (synthetic demonstration)",
    reference=r"表~\ref{tab:writeback-effect} 比较全部写回和完整 SCG 的修复结果。",
    note="未扰动点修改率（UMR）按全窗未扰动点计算。偏移点归一化平均误差包括漏检等未修改位置，取偏移校正后的坐标。C0 仅一次且无人工偏移。多轮列均值和样本标准差，单轮列原值，无定义记为“—”。",
)


def number(stat, digits):
    if stat["mean"] is None:
        return "—"
    value = f"{stat['mean']:.{digits}f}"
    return value if stat["sd"] is None else value + f" ± {stat['sd']:.{digits}f}"


def values(record):
    return [
        record["all"]["umr"],
        record["full"]["umr"],
        record["input"],
        record["all"]["nmeoff"],
        record["full"]["nmeoff"],
    ]


def render(data):
    rows = [
        TITLE["reference"],
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + TITLE["zh"] + r"}\label{tab:writeback-effect}",
        r"\caption*{Table~\thetable\quad " + TITLE["en"] + "}",
        r"\zihao{-5}\rmfamily\songti",
        r"\setlength{\tabcolsep}{0pt}\renewcommand{\arraystretch}{1.4}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{12mm}*{5}{>{\centering\arraybackslash}p{27mm}}}",
        r"\toprule",
        r"实验条件 & \multicolumn{2}{c}{UMR（\%）} & \multicolumn{3}{c}{偏移点归一化平均误差} \\",
        r" & 全部写回 & 完整 SCG & 受扰输入 & 全部写回 & 完整 SCG \\",
        r"\midrule",
    ]
    for c in CONDITIONS:
        line = [number(v, 2 if i < 2 else 3) for i, v in enumerate(values(data["result"][c]))]
        rows.append(" & ".join([c, *line]) + r" \\")
    rows.extend(
        [
            r"\bottomrule",
            r"\end{tabular}\par",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + TITLE["note"],
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(rows)


def check(data, title, tex):
    verify(data, "D10(a) 逐轮", result=table(data["rounds"]))
    need(title == TITLE and tex == render(data), "写回表题或可见读数不符")
    lines = tex.splitlines()
    rows = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    audit = {}
    for c, line in zip(CONDITIONS, rows, strict=True):
        label, *cells = line.removesuffix(r" \\").split(" & ")
        need(label == c, "条件错误")
        draws = [r for r in data["rounds"] if r["condition"] == c]
        audit[c] = []
        for i, text in enumerate(cells):
            pairs = []
            for row in draws:
                n = row["offsets"] if i >= 2 else row["untouched"]
                method = "all" if i in (0, 3) else "full"
                num = row[method]["modified"] * 100 if i < 2 else row[method]["error_sum"]
                val = row["input"] if i == 2 else num / n if n else None
                pairs.append((row["draw"], val))
            stat = stats(pairs)
            need(text == number(stat, 2 if i < 2 else 3), f"{c} 第 {i + 1} 列错误")
            audit[c].append(dict(displayed=text, per_draw=pairs, summary=stat))
    return audit


def publish(root, data):
    need(
        data["query"] == TABLE
        and data["mode"] == "synthetic-Verify"
        and data["formal_eligible"] is False,
        "仅限合成写回表",
    )
    save(root / "caption.json", TITLE)
    path = root / "table.tex"
    path.write_text(render(data), encoding="utf-8")
    cells = check(data, read(root / "caption.json"), path.read_text(encoding="utf-8"))
    save(root / "cells.json", cells)
    return sum(len(v) for v in cells.values())
