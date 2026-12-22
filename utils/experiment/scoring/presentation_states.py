"""P7 §4.4.3。由可回查的片段重建八态表和三联矩阵。"""

from collections import Counter

import numpy as np
from utils.io import need, save, sha
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..presentation import number
from . import presentation_59a as main
from .presentation_archive import MATRIX, open_archive

FIGURE = "confusion-c5"
TABLE = "prediction-states"
STAGES = ("clean", "raw", "full")
CODES = tuple(f"{i:03b}" for i in reversed(range(8)))


def fraction(num, den):
    return dict(
        numerator=num,
        denominator=den,
        rate=num / den if den else None,
        reason=None if den else "empty group",
    )


def states(labels, pred, row):
    """位序固定为原始、受扰、修复。按片段记录状态，按轮核实分母及翻转。"""
    vectors = [pred[row[k]] for k in STAGES]
    codes = [
        "".join("1" if p == y else "0" for p in group)
        for y, *group in zip(labels, *vectors, strict=True)
    ]
    freq = Counter(codes)
    counts = {code: freq[code] for code in CODES}
    correct = [sum(v for k, v in counts.items() if k[j] == "1") for j in range(3)]
    pf = counts["101"] + counts["001"]
    nf = counts["110"] + counts["010"]
    n = len(labels)
    pair = row["full_minus_raw"]
    need(
        sum(counts.values()) == n == pair["n"]
        and n > 0
        and correct == [int(np.count_nonzero(np.asarray(x) == labels)) for x in vectors]
        and (pf, nf) == (pair["pf"], pair["nf"])
        and correct[2] - correct[1] == pf - nf
        and 100 * (pf - nf) / n == pair["pp"],
        f"八态与翻转不一致 {row['raw']}",
    )
    return dict(
        codes=codes,
        counts=counts,
        correct=correct,
        pf=pf,
        nf=nf,
        n=n,
        recovered=fraction(counts["101"], counts["101"] + counts["100"]),
        introduced=fraction(counts["110"], counts["110"] + counts["111"]),
    )


def panel(names, metrics):
    """每轮先归一化。缺失类别的整行保持无定义，MCA 仍按所有片段计算。"""
    draws = [metrics[k] for k in names]
    support = draws[0]["support"]
    n = sum(support)
    k = len(support)
    normalized = []
    for name, m in zip(names, draws, strict=True):
        counts = np.asarray(m["matrix"])
        need(
            counts.shape == (k, k)
            and counts.dtype.kind in "iu"
            and (counts >= 0).all()
            and counts.sum(1).tolist() == m["support"] == support
            and m["n"] == n > 0
            and counts.trace() == m["correct"],
            f"矩阵分母或类别错误 {name}",
        )
        rows = [(r / den).tolist() if den else None for r, den in zip(counts, support, strict=True)]
        mpca = float(np.mean([r[i] for i, r in enumerate(rows)])) if all(support) else None
        need(mpca == m["mpca"] and m["correct"] / n == m["mca"], f"MCA 或 MPCA 不一致 {name}")
        normalized.append(rows)
    mean = [
        np.mean([r[i] for r in normalized], axis=0).tolist() if den else None
        for i, den in enumerate(support)
    ]
    for row in mean:
        need(row is None or abs(sum(row) - 1) < 1e-12, "行归一化不闭合")
    return dict(
        rounds=draws,
        support=support,
        rows=mean,
        **{t: main.aggregate([d[t] for d in draws]) for t in ("mca", "mpca")},
    ), normalized


def focus(rows):
    """受扰图最大非对角比例，真实类、预测类升序打破并列。"""
    positive = [
        (v, i, j)
        for i, r in enumerate(rows)
        if r is not None
        for j, v in enumerate(r)
        if i != j and v > 0
    ]
    if not positive:
        return None
    _, i, j = min(positive, key=lambda v: (-v[0], v[1], v[2]))
    return [i, j]


def matrices(c5, metrics, classes):
    figure = dict(classes=classes, condition="C5", scale_percent=[0, 100])
    rows = []
    for stage in STAGES:
        names = [r[stage] for r in c5["rounds"]]
        if stage == "clean":
            names = [main.CLEAN]
        section, norm = panel(names, metrics)
        need(
            fp(section["mca"]) == fp(c5["summary"][stage]["mca"]),
            f"与表 59(a) 的 MCA 不一致 {stage}",
        )
        figure[stage] = section
        for name, values in zip(names, norm, strict=True):
            for i, proportions in enumerate(values):
                rows.append(
                    dict(
                        piece=name,
                        true_class=i,
                        label=classes[i],
                        denominator=section["support"][i],
                        counts=metrics[name]["matrix"][i],
                        proportions=proportions,
                        reason="empty class" if proportions is None else None,
                    )
                )
    return figure, rows


def rebuild(query, report, evidence):
    need(query in (FIGURE, TABLE), "未登记图表")
    cfg = rc.config()
    labels = np.asarray(evidence["labels"])
    pred, metrics = main.predictions(report, evidence)
    classes = list(rc.CLASSES)
    joint = evidence["source"]["entry"] == MATRIX
    required = rc.expand(["17" if query == FIGURE else "60"])
    need(pred.keys() == required.keys() and report["classes"] == classes, "预测范围或类序不符")
    conditions = ["C5"] if query == FIGURE else [c for c in cfg["table59a"] if c != "C0"]
    table = {
        c: main.condition(c, cfg["draws"], labels, pred, metrics, report["table59a"][c])
        for c in conditions
    }
    data = dict(
        schema=f"atsr.presentation.{query}.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        split=rc.SPLIT,
        roster=rc.roster(),
        members=rc.tokens(),
        classes=classes,
        conditions=conditions,
        draws=cfg["draws"],
        metrics=metrics,
        table59a=table,
        excluded=[],
        unit="clip",
        **evidence,
    )
    if query == FIGURE:
        figure, rows = matrices(table["C5"], metrics, classes)
        if joint:
            need(fp(figure) == fp(report["figure17"]), "图 17 的类序、逐轮矩阵或读数不一致")
        data.update(figure17=figure, counts=rows, focus=focus(figure["raw"]["rows"]))
    else:
        original = report["table60"] if joint else None
        result = []
        for c, group in table.items():
            for row in group["rounds"]:
                item = dict(condition=c, draw=row["draw"], **states(labels, pred, row))
                if joint:
                    need(
                        fp(item) == fp(original[len(result)]),
                        f"八态成员、计数或轮序错误 {c}/{row['draw']}",
                    )
                result.append(item)
        need(not joint or len(original) == len(result), "八态行数错误")
        data.update(table60=result, code_order=CODES)
    return data


def table_cells(row):
    counts = row["counts"]
    pp = 100 * (row["pf"] - row["nf"]) / row["n"]
    values = [
        row["condition"],
        *[str(counts[k]) for k in CODES],
        str(row["pf"]),
        str(row["nf"]),
        number(pp, None, True),
    ]
    for name in ("recovered", "introduced"):
        item = row[name]
        values.append("—" if not item["denominator"] else f"{100 * item['rate']:.3f}")
    return values


def render_table(data):
    n = len(data["members"])
    cap = dict(
        zh="原始、受扰和修复输入下的片段预测状态（合成演示）",
        en="Clip prediction states before perturbation, after perturbation and after repair (synthetic demonstration)",
        reference=r"表~\ref{tab:prediction-states} 按轮列出八种预测状态和正负翻转数。",
        note=f"合成测试集每行 {n:,} 个片段，无排除。正翻转数 PF 为 101 与 001 之和，"
        "负翻转数 NF 为 110 与 010 之和。识别准确率变化逐轮按 AT-SR 减 Unrepaired 计算。"
        "恢复比例为 101 在 101 和 100 中的占比，新增错误比例为 110 在 110 和 111 中的占比。"
        "分母为零时记为“—”。",
    )
    definition = "三位依次表示原始、受扰、修复输入下的预测，1 为判对，0 为判错。"
    head = [
        r"\toprule",
        r"\multicolumn{14}{@{}l}{" + definition + r"}\\",
        "条件 & " + " & ".join(CODES) + r" & PF & NF & 变化 (pp) & 恢复 (\%) & 新增 (\%) \\",
        r"\midrule",
    ]
    tex = [
        cap["reference"],
        r"\begingroup",
        r"\zihao{-5}\rmfamily\songti",
        r"\setlength{\LTcapwidth}{147mm}",
        r"\setlength{\LTpost}{0pt}",
        r"\setlength{\tabcolsep}{2pt}",
        r"\setlength{\LTleft}{0.55mm plus 1fil}",
        r"\setlength{\LTright}{0.55mm plus 1fil}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\begin{longtable}{@{\extracolsep{\fill}}l*{13}{r}@{}}",
        r"\caption{" + cap["zh"] + r"}\label{tab:prediction-states}\\",
        r"\caption*{Table~\thetable\quad " + cap["en"] + r"}\\",
        *head,
        r"\endfirsthead",
        r"\caption[]{" + cap["zh"] + r"（续）}\\",
        *head,
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for d in data["draws"]:
        tex.append(r"\multicolumn{14}{@{}l}{第 " + str(d) + r" 轮}\\*")
        group = [r for r in data["table60"] if r["draw"] == d]
        need(
            [r["condition"] for r in group] == data["conditions"], f"缺少、重复或调换条件 第 {d} 轮"
        )
        for i, row in enumerate(group):
            tex.append(" & ".join(table_cells(row)) + r" \\" + ("*" if i + 1 < len(group) else ""))
    tex.extend([r"\end{longtable}", r"\noindent 注　" + cap["note"], r"\endgroup", ""])
    return "\n".join(tex), cap


def read_table(data, tex):
    """按 TeX 实际轮块读数，独立从片段代码回算每一个数值。"""
    expected, _ = render_table(data)
    need(tex == expected, "八态表内容或题注不一致")
    found = []
    for line in tex.splitlines():
        if line.startswith(r"\multicolumn{14}{@{}l}{第 "):
            draw = int(line.split(" ")[1])
        if not line.startswith("C"):
            continue
        values = line.removesuffix("*").removesuffix(r" \\").split(" & ")
        row = next(r for r in data["table60"] if r["draw"] == draw and r["condition"] == values[0])
        counts = Counter(row["codes"])
        pf, nf = counts["101"] + counts["001"], counts["110"] + counts["010"]
        check = [str(counts[k]) for k in CODES] + [
            str(pf),
            str(nf),
            number(100 * (pf - nf) / len(row["codes"]), None, True),
        ]
        for x, y in (("101", "100"), ("110", "111")):
            den = counts[x] + counts[y]
            check.append(f"{100 * counts[x] / den:.3f}" if den else "—")
        need(values[1:] == check, f"八态表读数错误 {draw}/{values[0]}")
        found.append(dict(draw=draw, condition=values[0], values=values[1:]))
    need(len(found) == len(data["table60"]), "八态表缺行")
    return found


def export(out, query, receipt, receipt_sha256, seal, binding):
    names = rc.expand(["17" if query == FIGURE else "60"])
    data = rebuild(query, *open_archive(receipt, receipt_sha256, seal, binding, names=names))
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    if query == FIGURE:
        from .presentation_matrix import draw

        result = draw(root, data)
    else:
        tex, titles = render_table(data)
        save(root / "caption.json", titles)
        path = root / "table.tex"
        path.write_text(tex, encoding="utf-8")
        rows = read_table(data, path.read_text(encoding="utf-8"))
        save(root / "cells.json", rows)
        result = dict(
            rows=len(rows), cell_count=sum(len(r["values"]) for r in rows), automatic="tex-checked"
        )
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        source=data["source"],
        pieces=len(names),
        cases=len(data["cases"]),
        members=len(data["members"]),
        template="not_run",
        printing="not_run",
        **result,
    )
