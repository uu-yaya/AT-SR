"""D10(c) 三种选择方式分行，接受数与实际修改分列。"""

from utils.io import need, read, save
from .presentation_selection import METHODS, CONDITIONS, TABLE, check_detail

NAMES = {"random": "均匀随机", "topk": "PAD 排序", "full": "完整 SCG"}
TITLE = dict(
    zh="相同写回数量下三种选择方式的修复结果（合成演示）",
    en="Repair results at equal write counts (synthetic demonstration)",
    reference=r"表~\ref{tab:equal-budget} 比较相同写回数量下的三种选择方式。",
    note="N 为有结构证据的有效候选数，K 为其中接受数。无证据候选 M 个均写回。计数按条件累计，坐标实际改变才计入修改。均匀随机列精确期望。未扰动点修改率（UMR）覆盖全窗，偏移点归一化平均误差包含未修改点。多轮列均值和样本标准差，单轮列原值，横线表示无定义。",
)


def display(s, digits):
    if s["mean"] is None:
        return "—"
    value = f"{s['mean']:.{digits}f}"
    return value if s["sd"] is None else value + f" ± {s['sd']:.{digits}f}"


def series(data):
    rows = []
    for c in CONDITIONS:
        record = data["result"]["D10c"][c]
        for name in METHODS:
            s = record["methods"][name]
            modified = s["modified"]
            text = f"{modified:.2f}" if isinstance(modified, float) else str(modified)
            cells = [
                c,
                NAMES[name],
                *(str(record[k]) for k in ("N", "K", "M", "accepted")),
                text,
                display(s["umr"], 2),
                display(s["nmeoff"], 3),
            ]
            details = [
                dict(
                    draw=r["draw"],
                    K=r["K"],
                    N=r["N"],
                    M=r["M"],
                    untouched=r["untouched"],
                    offsets=r["offsets"],
                    **r["methods"][name],
                )
                for r in data["rounds"]
                if r["condition"] == c
            ]
            rows.append(dict(condition=c, method=name, displayed=cells, per_draw=details))
    return rows


def render(rows):
    widths = [9, 20, 12, 12, 10, 13, 16, 26, 29]
    cols = "".join(r">{\centering\arraybackslash}p{" + str(w) + "mm}" for w in widths)
    tex = [
        TITLE["reference"],
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + TITLE["zh"] + r"}\label{tab:equal-budget}",
        r"\caption*{Table~\thetable\quad " + TITLE["en"] + "}",
        r"\zihao{-5}\rmfamily\songti",
        r"\setlength{\tabcolsep}{0pt}\renewcommand{\arraystretch}{1.28}",
        r"\begin{tabular}{" + cols + "}",
        r"\toprule",
        r"条件 & 选择方式 & N & K & M & K+M & 修改数 & UMR（\%） & 偏移误差 \\",
        r"\midrule",
    ]
    for row in rows:
        tex.append(" & ".join(row["displayed"]) + r" \\")
    tex.extend(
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
    return "\n".join(tex)


def check(data, caption, tex):
    check_detail(data, TABLE)
    rows = series(data)
    need(caption == TITLE and tex == render(rows), "数量表读数或标题有误")
    lines = tex.splitlines()
    body = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    for line, row in zip(body, rows, strict=True):
        vals = line.removesuffix(r" \\").split(" & ")
        drawn = row["per_draw"]
        need(
            vals == row["displayed"]
            and all(
                int(vals[j]) == sum(r[k] for r in drawn)
                for j, k in enumerate(("N", "K", "M", "accepted"), 2)
            )
            and int(vals[3]) + int(vals[4]) == int(vals[5])
            and abs(float(vals[6]) - sum(r["modified"] for r in drawn)) < 0.005001,
            row["condition"] + " 预算或实改点数不符",
        )
    return rows


def publish(root, data):
    save(root / "caption.json", TITLE)
    p = root / "table.tex"
    p.write_text(render(series(data)), encoding="utf-8")
    rows = check(data, read(root / "caption.json"), p.read_text(encoding="utf-8"))
    save(root / "cells.json", rows)
    return len(rows) * 7
