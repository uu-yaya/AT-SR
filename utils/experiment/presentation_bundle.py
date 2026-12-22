"""同一 P6 签收的三个 P7 适配器。排版和文件校验按登记行工作。"""

from collections import Counter
from pathlib import Path
import re
import sys

from utils.io import need, read, save, sha
from . import presentation as p
from .inputs.build import fingerprint as fp
from .scoring import presentation_archive as archive
from .scoring import presentation_case_plot as case_plot
from .scoring import presentation_cases as cases
from .scoring import presentation_matrix as matrix
from .scoring import presentation_states as states
from . import recognition_contract as rc

TABLE = p.MAIN
MATRIX = states.FIGURE
CASE = cases.QUERY
KINDS = {TABLE: "table", MATRIX: "figure", CASE: "figure"}


def cross_check(data, digest):
    main = data[TABLE]
    need(
        main["source"]["receipt_sha256"] == digest
        and main["source"]["entry"] == archive.MATRIX,
        "需同批 P6 联合签收",
    )
    for name, other in data.items():
        need(
            other["mode"] == "synthetic-Verify"
            and other["formal_eligible"] is False
            and other["schema"] == f"atsr.presentation.{name}.v1",
            name + " 合成明细范围错误",
        )
        for field in ("source", "roster", "classes", "labels", "assignment"):
            need(fp(main[field]) == fp(other[field]), f"{name}/{field} 与同批来源不符")
        for field in ("pieces", "cases"):
            for k, v in other[field].items():
                need(fp(main[field][k]) == fp(v), f"{name}/{field}/{k} 与同批来源不符")
    need(
        fp(main["table59a"]["C5"]) == fp(data[MATRIX]["table59a"]["C5"]),
        "图表 C5 轮次不一致",
    )
    case_plot._verify_detail(data[CASE])


def empty_fixture(data):
    """覆盖候选层的全空反例。保留每轮原始入选索引，严禁冒作评分结论。"""
    before = data["selection"]
    for row in data["rounds"]:
        row["before_fixture"] = row["figure20"]
        row["figure20"] = cases.population(row["codes"], [None] * len(data["roster"]))
    data["fixture"] = dict(
        kind="empty-candidate-test",
        before=before,
        note="仅演练移除全部可选案例后的编排，不代表签收结果。",
    )
    data["selection"] = cases.select(data["rounds"], data["roster"], data["assignment"])
    need(not data["selection"]["chosen"], "全空反例仍有入选")
    data["examples"] = []


def collect(root, receipt, digest, seal=None, binding=None, empty=False):
    need(
        archive.document(receipt, digest)["entry"] == archive.MATRIX, "需要 P6 联合签收"
    )
    p.table(root, receipt, digest, seal, binding)
    a = read(root / TABLE / "detail.json")
    b = states.rebuild(
        MATRIX,
        *archive.open_archive(receipt, digest, seal, binding, names=rc.expand(["17"])),
    )
    c = cases.rebuild(receipt, digest, seal, binding)
    cross_check({TABLE: a, MATRIX: b, CASE: c}, digest)
    if empty:
        empty_fixture(c)
    for uid, item in ((MATRIX, b), (CASE, c)):
        (root / uid).mkdir()
        save(root / uid / "detail.json", item)
    return {uid: sha(root / uid / "detail.json") for uid in KINDS}


def draw_worker():
    """子进程只收路径、已验明细摘要与代码版本，不接触评分目录。"""
    import matplotlib
    import numpy

    root = Path(sys.argv[1])
    task = archive.document(root / "drawing.json", sys.argv[2])
    need(
        Path(sys.prefix).resolve() != Path(task["parent"]).resolve(), "请用独立绘图环境"
    )
    need(task["code"] == p.hashes(set(task["code"])), "绘图与复算代码版本不一致")
    need(
        (matplotlib.__version__, numpy.__version__) == ("3.11.2", "1.26.4"),
        "绘图环境不符合项目锁定版本",
    )
    data = {
        uid: archive.document(root / uid / "detail.json", task["pins"][uid])
        for uid in KINDS
    }
    cross_check(data, task["source"])
    a = matrix.draw(root / MATRIX, data[MATRIX])
    b = case_plot.publish(root / CASE, data[CASE])
    save(
        root / "drawn.json",
        dict(
            python=sys.version,
            prefix=sys.prefix,
            matplotlib=matplotlib.__version__,
            numpy=numpy.__version__,
            result={MATRIX: a, CASE: b},
        ),
    )


def record(uid, kind, *, omit=None, parts=None):
    """通用版面登记。编号、引用和区域均由有效登记顺序派生。"""
    need(
        isinstance(uid, str)
        and re.fullmatch("[a-z][a-z0-9-]*", uid)
        and kind in ("figure", "table"),
        "非法稳定标识或图表类型",
    )
    label = ("fig:" if kind == "figure" else "tab:") + uid
    need(omit is None or (type(omit) is str and omit.strip()), "缺省略依据")
    pages = parts if parts is not None else ([] if omit else [kind + ".tex"])
    need(
        type(pages) is list
        and bool(pages) == (omit is None)
        and len(set(pages)) == len(pages)
        and all(re.fullmatch(r"[a-z][a-z0-9-]*\.tex", s) for s in pages),
        "缺件、重复或多余版面",
    )
    return dict(id=uid, kind=kind, label=label, omitted=omit, parts=pages)


def layout(records):
    ids = set()
    counts = Counter(figure=0, table=0)
    entries = []
    page = 0
    for r in records:
        key = r["id"]
        need(
            key not in ids
            and r == record(key, r["kind"], omit=r["omitted"], parts=r["parts"]),
            "重复或无效排版登记 " + key,
        )
        ids.add(key)
        if r["omitted"]:
            entries.append(dict(**r, number=None, pages=[]))
            continue
        counts[r["kind"]] += 1
        n = len(r["parts"])
        entries.append(
            dict(
                **r, number=counts[r["kind"]], pages=list(range(page + 1, page + n + 1))
            )
        )
        page += n
    need(page > 0, "无可排版项目")
    return dict(items=entries, counts=dict(counts), pages=page)


def body(plan):
    lines = []
    for item in plan["items"]:
        if item["id"] == CASE and not item["omitted"]:
            lines.append(r"\newcommand{\ATSRCasePath}{" + CASE + "/figure.pdf}")
        for part in item["parts"]:
            lines.extend([r"\input{" + item["id"] + "/" + part + "}", r"\clearpage"])
    return "\n".join(lines) + "\n"


def proof_tex(plan):
    return "\n".join(
        [
            r"\documentclass{SZUthesis}",
            r"\begin{document}",
            r"\setfooter",
            r"\typeout{ATSR-WIDTH=\the\textwidth}",
            r"\input{body.tex}",
            r"\end{document}",
            "",
        ]
    )


def split_table(text, n):
    """按完整条件行分页。原始表保留，续页重用编号、双语题和表头单位。"""
    lines = text.splitlines()
    i, j = lines.index(r"\midrule") + 1, lines.index(r"\bottomrule")
    need(type(n) is int and 0 < n < j - i, "续表切分应在两个条件之间")
    first = lines[: i + n] + lines[j:]
    second = (
        [
            r"\begin{table}[htbp]",
            r"\centering",
            lines[3].replace(r"\caption{", r"\caption*{表~\thetable（续）\quad "),
            lines[5].replace(r"\thetable", r"\thetable\ (continued)"),
        ]
        + lines[6:i]
        + lines[i + n :]
    )
    return ["\n".join(page) + "\n" for page in (first, second)]


def verify_source(root, uid, data):
    folder = root / uid
    caption = read(folder / "caption.json")
    if uid == TABLE:
        cells = p.check_table(data, (folder / "table.tex").read_text(), caption)
        need(cells == read(folder / "cells.json"), "条件表读数不符")
    elif uid == MATRIX:
        checked = read(folder / "cells.json")
        need(
            caption == matrix.captions(data)
            and (folder / "figure.tex").read_text() == matrix.figure_tex(caption),
            "矩阵题注版本错误",
        )
        cells = matrix.validate_svg(folder / "figure.svg", data, checked["colors"])
        need(
            checked["stages"] == cells and checked["focus"] == data["focus"],
            "矩阵读数不符",
        )
    elif uid == CASE:
        need(caption == case_plot.caption(data), "案例题注版本错误")
        if data["examples"]:
            need(
                (folder / "figure.tex").read_text() == case_plot.tex(caption),
                "案例引用版本错误",
            )
            case_plot.check_svg(folder / "figure.svg", read(folder / "visible.json"))
        else:
            need(
                {f.name for f in folder.iterdir()} == {"caption.json", "detail.json"}
                and set(caption["omitted"]) == set(cases.GROUPS),
                "空例仍含图或省略证据不足",
            )
    return caption


def assemble(root, digest, pins, split_after=None):
    data = {
        uid: archive.document(root / uid / "detail.json", pins[uid]) for uid in KINDS
    }
    cross_check(data, digest)
    rows = []
    for uid, kind in KINDS.items():
        cap = verify_source(root, uid, data[uid])
        if uid == CASE and not data[CASE]["examples"]:
            rows.append(
                record(
                    uid,
                    kind,
                    omit="empty-candidate-test"
                    if "fixture" in data[CASE]
                    else "no eligible clip",
                )
            )
            continue
        parts = None
        if uid == TABLE and split_after is not None:
            parts = ["part-1.tex", "part-2.tex"]
            text = (root / uid / "table.tex").read_text()
            for name, page in zip(parts, split_table(text, split_after), strict=True):
                (root / uid / name).write_text(page)
        row = record(uid, kind, parts=parts)
        tex = (root / uid / row["parts"][0]).read_text()
        ref = tex.index(r"\ref{" + row["label"] + "}")
        title = tex.index(r"\caption{" + cap["zh"] + "}")
        obj = tex.index(r"\includegraphics" if kind == "figure" else r"\begin{tabular")
        need(
            tex.startswith(cap["reference"])
            and "合成演示" in cap["zh"]
            and tex.index(r"\label{" + row["label"] + "}") > title
            and ref < min(obj, title)
            and (title > obj) == (kind == "figure"),
            uid + " 首引、标签或题注顺序错误",
        )
        rows.append(row)
    plan = layout(rows)
    plan.update(
        examples=len(data[CASE]["examples"]),
        omitted_groups=data[CASE]["selection"]["omitted"],
        fixture=data[CASE].get("fixture", {}).get("kind"),
        split_after=split_after,
    )
    save(root / "layout.json", plan)
    (root / "body.tex").write_text(body(plan))
    (root / "proof.tex").write_text(proof_tex(plan))
    return plan


if __name__ == "__main__":
    draw_worker()
