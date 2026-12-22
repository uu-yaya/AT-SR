"""C5 翻转点图。横向错开同轮的两类真实点，零不当作缺项。"""

from math import ceil, floor, log10
from xml.etree import ElementTree as ET

from utils.io import need, save
from .presentation_case_plot import _fonts, check_svg


def signed(v, decimals):
    s = f"{abs(v):.{decimals}f}"
    if float(s) == 0:
        return s
    return ("+" if v > 0 else "−") + s


def draw(root, data):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    style = data["style"]
    marks = []
    audit = dict(
        fonts=_fonts(),
        matplotlib=mpl.__version__,
        width_mm=147,
        height_mm=73,
        texts={},
        scenes=[dict(marks=marks)],
    )
    maximum = max(r[k] for r in data["rounds"] for k in ("pf", "nf"))
    step = max(1, ceil(maximum / 4))
    unit = 10 ** max(0, floor(log10(step)) - 1)
    step = ceil(step / unit) * unit
    audit.update(ticks=[i * step for i in range(5)], zero_mm=49, mm_per_clip=8 / step)
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.c5-flips.v1",
        }
    ):
        fig = Figure(figsize=(147 / 25.4, 73 / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 147), ylim=(73, 0))
        ax.axis("off")

        def label(tag, x, y, s, align="center"):
            audit["texts"][tag] = s
            ax.text(x, y, s, fontsize=9, ha=align, va="center", color="#183650", gid=tag)

        def point(tag, x, y, k):
            marks.append(dict(id=tag, xy_mm=[x, y], color=style[k]))
            ax.plot(x, y, marker="o" if k == "pf" else "s", ms=5, color=style[k], gid=tag)

        label("unit", 1, 4, "片段数", "left")
        label("demo", 146, 4, "合成演示", "right")
        for k, x, s in (("pf", 42, "正翻转（PF）"), ("nf", 81, "负翻转（NF）")):
            point(f"key-{k}", x, 4, k)
            label(f"label-{k}", x + 3, 4, s, "left")
        for i, v in enumerate(audit["ticks"]):
            y = 49 - i * 8
            label(f"tick-{i}", 18, y, str(v), "right")
            ax.plot([21, 145], [y, y], color="#8B9BA9" if not i else "#CFD9DE", lw=0.65, zorder=0)
        label("net", 1, 66, "变化（pp）", "left")
        for j, r in enumerate(data["rounds"]):
            x = 42 + j * 40
            label(f"round-{j}", x, 56, f"第 {r['draw']} 轮")
            label(f"change-{j}", x, 66, signed(r["pp"], style["precision"]))
            for k, shift in (("pf", -7), ("nf", 7)):
                y = 49 - r[k] * 8 / step
                point(f"{k}-{j}", x + shift, y, k)
                label(f"value-{k}-{j}", x + shift, y - 4.3, str(r[k]))
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.texts]
        for i, box in enumerate(boxes):
            need(
                fig.bbox.contains(*box.min)
                and fig.bbox.contains(*box.max)
                and not any(box.overlaps(b) for b in boxes[:i]),
                f"C5 翻转图文字越界或重叠 {i}",
            )
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
    return audit


def verify(path, audit):
    check_svg(path, audit)
    elements = {e.get("id"): e for e in ET.parse(path).iter() if e.get("id")}
    for mark in audit["scenes"][0]["marks"]:
        node = elements[mark["id"]].find(".//{*}use")
        need(
            f"fill: {mark['color'].lower()}" in node.get("style", ""),
            f"翻转点配色不符 {mark['id']}",
        )


def publish(root, data):
    audit = draw(root, data)
    verify(root / "figure.svg", audit)
    save(root / "visible.json", audit)
    note = (
        "正翻转为受扰时判错、修复后判对，负翻转为受扰时判对、修复后判错。"
        f"每轮识别准确率变化为两者之差除以同轮 {len(data['members'])} 个片段，再乘 100，单位为百分点。"
    )
    if data["design"] == "事后探索":
        note += "查看八个条件后按三轮净翻转总数择优，最高组含 C5 时选 C5。仅供事后探索。"
    else:
        note += "按指定条件展示，不作择优比较。"
    titles = dict(
        zh="C5 三轮群体活动预测翻转（合成演示）",
        en="Prediction flips over three C5 rounds (synthetic demonstration)",
        reference=r"图~\ref{fig:c5-flips} 比较 C5 条件下各轮修复前后的预测翻转。",
        note=note,
    )
    save(root / "caption.json", titles)
    tex = "\n".join(
        [
            titles["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\includegraphics[width=147mm]{c5-flips/figure.pdf}",
            r"\caption{" + titles["zh"] + "}",
            r"\label{fig:c5-flips}",
            r"\caption*{Figure~\thefigure\quad " + titles["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + note,
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )
    (root / "figure.tex").write_text(tex, encoding="utf-8")
