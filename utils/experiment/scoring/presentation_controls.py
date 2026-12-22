"""P7 表 59(b)、62(a/b)。基础读数和共同区间独立重建，目录按请求隔离。"""

from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean, stdev

from utils.io import need, read, save, sha
from .. import recognition_contract as rc
from ..presentation import number
from . import presentation_archive as archive
from .presentation_control_values import (
    ABLATION,
    CONTROL,
    FIELDS,
    SCOPE,
    catalog,
    rebuild,
)

TITLES = {
    CONTROL: (
        "AT-SR 与不同输入端处理方案的群体活动识别表现",
        "Group activity recognition with AT-SR and alternative input processing methods",
    ),
    ABLATION: (
        "各消融方案与完整 AT-SR 的群体活动识别表现",
        "Group activity recognition with ablated and complete AT-SR",
    ),
    SCOPE: (
        "各模块涉及的片段数及预测变化",
        "Clips affected by each module and changes in predicted classes",
    ),
}
HEAD = {
    CONTROL: (
        r"实验条件 & 对照方法 & 对照 & AT-SR & 识别准确率变化 \\",
        r" & & MCA（\%） & MCA（\%） & （pp） \\",
    ),
    ABLATION: (
        r"条件 & 消融方案 & 消融 & AT-SR & 识别准确率变化 & 95\% 置信区间 \\",
        r" & & MCA（\%） & MCA（\%） & （pp） & （pp） \\",
    ),
    SCOPE: (
        r"条件 & 消融方案 & 局部处理 & 输入特征 & 预测类别 & 正翻转数 & 负翻转数 \\",
        r" & & & 变化 & 变化 & PF & NF \\",
    ),
}
METRICS = ("a_mca", "b_mca", "pp")
DIRECTION = {
    "increase": "区间全在零以上",
    "decrease": "区间全在零以下",
    "includes_zero": "区间包含零，方向不确定",
}


def caption(data, with_bounds):
    query = data["query"]
    zh, en = TITLES[query]
    n = len(data["roster"])
    note = f"每轮统计全部 {n:,} 个合成测试片段。"
    english = f"All {n:,} synthetic test clips are included in each draw. "
    if query == SCOPE:
        note += (
            "各列逐轮按片段去重，列出三轮均值和样本标准差。局部处理按各模块的处理结果判定，"
            "输入特征按实际入网值判定。相对消融方案，完整方法由错转对计入 PF，由对转错计入 NF。"
            "两者均判错且类别不同也计入预测类别变化。"
        )
        english += (
            "Each column counts distinct clips per draw and reports the mean and sample standard deviation across three draws. "
            "Local changes use module outputs. Input changes use the received features. "
            "PF and NF count corrections and new errors from ablated to complete AT-SR. "
            "Class changes also include switches between two incorrect classes."
        )
    else:
        note += (
            "多类准确率（MCA）按片段等权计算，变化量为完整 AT-SR 减本行方案，以百分点（pp）表示。"
        )
        english += "MCA weights clips equally. Differences in percentage points are complete AT-SR minus the listed method. "
        if query == CONTROL:
            note += "C0 仅观测一次，其他条件"
            english += "C0 is observed once. Other conditions "
        else:
            english += "Values "
        note += "列出三轮均值和样本标准差。"
        english += "show the mean and sample standard deviation across three draws."
        if query == CONTROL:
            texts = []
            for c in ("C1", "C2"):
                stats = data["auxiliary"][c + "/mask-vs-raw"]["pp"]
                texts.append(f"{c} {number(stats['mean'], stats['sd'], True)} pp")
            note += "另按 Mask-Only 减 Unrepaired 计算，" + "，".join(texts) + "。"
            english += " Mask-Only minus Unrepaired gives " + " and ".join(texts) + "."
        elif with_bounds:
            note += "变化量的置信区间按来源视频聚类抽样，包含零时方向不确定。"
            english += " Confidence intervals use a video cluster bootstrap. Direction is uncertain if zero is included."
        else:
            zh = "消融方案与完整 AT-SR 的识别表现（仅点估计与轮间波动）"
            en = "AT-SR ablations, point estimates and variation across draws"
    return dict(
        zh=zh + "（合成演示）",
        en=en + " (synthetic demonstration)",
        note=note,
        note_en=english,
        reference="表~\\ref{tab:"
        + query
        + "} 展示"
        + (" " if query == CONTROL else "")
        + zh
        + "。",
    )


def interval_cell(summary):
    lo, hi = summary["bounds_pp"]
    return "[" + number(lo, None, True) + ", " + number(hi, None, True) + "]"


def display(field, stats):
    scale = 100 if field in ("a_mca", "b_mca") else 1
    sd = stats["sd"]
    if field in FIELDS:
        return f"{stats['mean']:.1f} ± {sd:.1f}"
    return number(stats["mean"] * scale, None if sd is None else sd * scale, field == "pp")


def render(data, title, limits=None):
    """从未舍入的汇总生成原生可编辑表。62(a) 的无区间副本单独标识。"""
    query = data["query"]
    header = HEAD[query]
    if query == ABLATION and limits is None:
        header = tuple(line.rsplit(" & ", 1)[0] + r" \\" for line in header)
    rows = []
    for key in data["order"]:
        r = data["rows"][key]
        cells = [r["condition"], r["method"]]
        if query == SCOPE:
            cells.extend(display(k, r["counts"][k]) for k in FIELDS)
        else:
            cells.extend(display(k, r[k]) for k in METRICS)
        if limits is not None:
            cells.append(interval_cell(limits[key]))
        rows.append(" & ".join(cells) + r" \\")
    spec = "ll" + "r" * (len(cells) - 2)
    return "\n".join(
        [
            title["reference"],
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{" + title["zh"] + "}",
            r"\label{tab:" + query + "}",
            r"\caption*{Table~\thetable\quad " + title["en"] + "}",
            r"\zihao{-5}\rmfamily\songti",
            r"\setlength{\tabcolsep}{1pt}",
            r"\renewcommand{\arraystretch}{1.3}",
            r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}" + spec + "@{}}",
            r"\toprule",
            *header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}\par\vspace{3pt}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + title["note"],
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


def check(data, title, tex, limits=None):
    query = data["query"]
    need(
        title == caption(data, limits is not None) and render(data, title, limits) == tex,
        "题注或表源不符",
    )
    lines = tex.splitlines()
    rows = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    required = catalog(rc.config())[0 if query == CONTROL else 1]
    need(data["order"] == list(required) and len(rows) == len(required), "行顺序或数量不符")
    checked = {}
    for line, (key, (condition, method)) in zip(rows, required.items(), strict=True):
        c, m, *cells = line.removesuffix(r" \\").split(" & ")
        need((c, m) == (condition, method), f"{key} 错行")
        entries = checked[key] = {}
        if limits is not None:
            summary = limits[key]
            actual = cells.pop()
            need(actual == interval_cell(summary) and summary["key"] == key, f"{key} 区间错行")
            entries["ci"] = dict(unit="pp", displayed=actual, **summary)
        rounds = data["rows"][key]["rounds"]
        for k, actual in zip(FIELDS if query == SCOPE else METRICS, cells, strict=True):
            values = []
            for r in rounds:
                n = r["n"]
                need(n == len(data["members"]), f"{key} 分母错误")
                if query == SCOPE:
                    values.append(len(r["indices"][k]))
                elif k == "pp":
                    values.append(100 * (r["pf"] - r["nf"]) / n)
                else:
                    values.append(100 * r["left" if k == "a_mca" else "right"] / n)
            mean, sd = fmean(values), stdev(values) if len(values) > 1 else None
            expected = f"{mean:.1f} ± {sd:.1f}" if query == SCOPE else number(mean, sd, k == "pp")
            need(actual == expected, f"{key}/{k} 读数不符")
            entries[k] = dict(
                unit="clip" if query == SCOPE else ("pp" if k == "pp" else "%"),
                displayed=actual,
                per_draw=values,
                mean=mean,
                sd=sd,
                n=len(values),
                denominator=n,
            )
    return checked


def write_table(root, data, limits=None):
    interim = data["query"] == ABLATION and limits is None
    prefix = "estimates-" if interim else ""
    title = caption(data, limits is not None)
    path = root / (prefix + "table.tex")
    path.write_text(render(data, title, limits), encoding="utf-8")
    cap = root / (prefix + "caption.json")
    save(cap, title)
    cells = check(data, read(cap), path.read_text(encoding="utf-8"), limits)
    save(root / (prefix + "cells.json"), cells)
    return sum(map(len, cells.values()))


def interval_note(limits):
    """单独生成区间说明，比较键与区间保存在同一行。"""
    lines = [
        r"\par\begingroup\zihao{-5}\rmfamily\songti",
        r"合成演示。完整 AT-SR 减对应方案的准确率变化及其 95\% 置信区间均以百分点表示。"
        r"有放回地抽取 16 个来源视频，按抽中次数计入全部片段。"
        r"三轮等权，十二项比较共用 10,000 次抽样。\par",
    ]
    for item in limits.values():
        lines.append(
            f"{item['condition']} {item['a']}　{number(item['point_pp'], None, True)}　"
            f"{interval_cell(item)}，{DIRECTION[item['direction']]}。" + r"\par"
        )
    return "\n".join([*lines, r"\endgroup", ""])


def publish_intervals(root, data, args):
    from .presentation_intervals import rebuild as rebuild_intervals

    ci, raw = rebuild_intervals(*args)
    save(root / "intervals.json", ci)
    (root / "replicates.npz").write_bytes(raw)
    need(sha(root / "replicates.npz") == ci["arrays_sha256"], "导出抽样矩阵不符")
    locked = read(root / "intervals.json")
    limits = {r["key"]: r for r in locked["comparisons"] if r["key"] in data["rows"]}
    path = root / "intervals.tex"
    path.write_text(interval_note(limits), encoding="utf-8")
    selected = {r["key"]: r for r in ci["comparisons"] if r["key"] in data["order"]}
    need(
        list(limits) == list(selected)
        and path.read_text(encoding="utf-8") == interval_note(selected),
        "区间说明不匹配",
    )
    return limits, len(ci["cases"])


def export(out, query, receipt, receipt_sha256, seal, binding):
    need(query in TITLES, "未知表")
    receipt = Path(os.path.abspath(receipt))
    if seal is not None:
        seal = Path(os.path.abspath(seal))
    request = ["59b", "C0/AT-SR", "C1/Mask-Only", "C2/Mask-Only"] if query == CONTROL else ["62"]
    report, evidence = archive.open_archive(
        receipt, receipt_sha256, seal, binding, names=rc.expand(request)
    )
    run = archive.document(receipt, receipt_sha256)
    sealed = seal or archive.sibling(
        receipt, archive.option(run["command"], archive.MATRIX), "seal.json"
    )
    doc = archive.document(sealed, report["seal_sha256"])
    data = rebuild(report, evidence, query, doc, sealed.parent)
    del report
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    data = read(root / "detail.json")
    cells = write_table(root, data)
    extra = {}
    if query != SCOPE:
        args = (receipt, receipt_sha256, sealed, binding, doc, run)
        try:
            limits, cases = publish_intervals(root, data, args)
            if query == ABLATION:
                cells = write_table(root, data, limits)
            extra.update(
                interval_pieces=48,
                interval_cases=cases,
                comparisons=12,
                endpoints=24,
                interval_rows=list(limits),
                replicates_checked=120000,
            )
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
            RuntimeError,
        ) as exc:
            save(
                root / "interval-failure.json",
                dict(
                    mode="synthetic-Verify",
                    formal_eligible=False,
                    error=f"{type(exc).__name__}: {exc}",
                    affected=list(catalog(rc.config())[2]),
                    retained={
                        p.name: sha(p)
                        for p in root.iterdir()
                        if p.name.startswith("estimates-")
                        or p.name in ("detail.json", "caption.json", "cells.json", "table.tex")
                    },
                ),
            )
            raise
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        source=data["source"],
        pieces=len(data["pieces"]),
        cases=len(data["cases"]),
        members=len(data["members"]),
        cell_count=cells,
        rows=len(data["order"]),
        automatic="tex-checked",
        template="not_run",
        printing="not_run",
        **extra,
    )


def redraw(receipt, digest, query, filename):
    """单独重建同版 TeX 字符串。只读已验 P7 回执、索引和必要明细，不接触 P6。"""
    allowed = {
        CONTROL: {"table.tex", "intervals.tex"},
        ABLATION: {"estimates-table.tex", "table.tex", "intervals.tex"},
        SCOPE: {"table.tex"},
    }
    need(filename in allowed.get(query, ()), "不支持的重绘项")
    run = archive.document(receipt, digest)
    need(
        run["schema"] == "atsr.presentation.verify.v1"
        and run["entry"] == "--verify-presentation"
        and run["ok"] is True
        and run["scope"] == "synthetic"
        and run["mode"] == "Verify"
        and run["formal"] is False
        and run["formal_eligible"] is False
        and query in run["exported"],
        "需要已通过的合成 P7 回执",
    )
    index = archive.document(receipt.with_name("index.json"), run["index_sha256"])
    items = [r for r in index["items"] if r["id"] == query]
    need(
        index["mode"] == "synthetic-Verify"
        and index["formal_eligible"] is False
        and len(items) == 1
        and items[0]["status"] == "checked",
        "P7 项目未通过",
    )
    result = items[0]["result"]

    def source(name):
        doc = archive.document(receipt.parent / query / name, result["files"][query + "/" + name])
        need(
            doc["mode"] == "synthetic-Verify"
            and doc["formal_eligible"] is False
            and doc["source"] == result["source"],
            f"明细来源错误 {name}",
        )
        return doc

    limits = None
    if filename == "intervals.tex" or (query == ABLATION and filename == "table.tex"):
        limits = {
            r["key"]: r
            for r in source("intervals.json")["comparisons"]
            if r["key"] in result["interval_rows"]
        }
        need(list(limits) == result["interval_rows"], "区间顺序错误")
    if filename == "intervals.tex":
        text = interval_note(limits)
    else:
        data = source("detail.json")
        need(data["query"] == query, "表源身份不符")
        title = caption(data, limits is not None)
        text = render(data, title, limits)
        check(data, title, text, limits)
    need(
        sha256(text.encode()).hexdigest() == result["files"][query + "/" + filename],
        "同版 TeX 重建未通过",
    )
    return text
