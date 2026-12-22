"""D7-1 正文图。九态顺序固定，两组共用百分数轴。"""

import re
from xml.etree import ElementTree as ET
from utils.io import need, save, sha
from .presentation_archive import document
from .presentation_case_plot import _fonts, check_svg
from .presentation_writeback import figure
from .presentation_writeback_evidence import FIGURE, STATES, verify

NAMES = (
    "不可判定",
    "可判定但非峰值",
    "峰值未超阈",
    "报警后无有效候选",
    "有效候选被拒绝",
    "已接受但坐标未变",
    "修改后误差减小",
    "修改后误差近似不变",
    "修改后误差增大",
)
INK = "#17324B"
BLUE = "#175780"
ORANGE = "#BA4B15"
TITLE = dict(
    zh="完整 SCG 各终态的人工偏移点数占比与残余距离占比（合成演示）",
    en="Offset points and residual distance by final state (synthetic demonstration)",
    reference=r"图~\ref{fig:offset-states} 展示完整 SCG 的九种终态。",
    note="分别按各轮全部人工偏移点数和残余归一化距离总和计算占比，再对各自有效轮等权平均。总残余距离为零时，只排除该轮的距离占比。横线表示无有效轮。",
)


def tex():
    return "\n".join(
        [
            TITLE["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\providecommand{\ATSRStates}{figure.pdf}",
            r"\includegraphics[width=147mm]{\ATSRStates}",
            r"\caption{" + TITLE["zh"] + r"}\label{fig:offset-states}",
            r"\caption*{Figure~\thefigure\quad " + TITLE["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + TITLE["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def number(value):
    return "—" if value is None else f"{value:.2f}"


def check_bars(path, audit):
    items = {
        e.get("id"): e
        for e in ET.parse(path).getroot().iter()
        if (e.get("id") or "").startswith("bar-")
    }
    need(len(items) == sum(b["mean"] is not None for b in audit["bars"]), "九态图条数不符")
    for b in audit["bars"]:
        name = b["id"]
        v = b["mean"]
        if v is None:
            need(name not in items, "无定义占比被绘为零")
            continue
        d = items[name].find(".//{*}path").get("d")
        positions = [
            (float(x) * 25.4 / 72, float(y) * 25.4 / 72)
            for x, y in re.findall(r"[ML] ([-.0-9]+) ([-.0-9]+)", d)
        ]
        x, y = b["left"], b["center"]
        end = x + v * 0.44
        expected = [(x, y - 1.4), (end, y - 1.4), (end, y + 1.4), (x, y + 1.4)]
        need(
            len(positions) == 4
            and all(
                abs(a - c) < 1e-4 and abs(v - d) < 1e-4
                for (a, v), (c, d) in zip(positions, expected, strict=True)
            ),
            name + " 条形长度或位置不符",
        )


def publish(root, data):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    verify(
        data,
        "九态图",
        schema="atsr.presentation.offset-states.v1",
        query=FIGURE,
        mode="synthetic-Verify",
        formal_eligible=False,
        state_order=list(STATES),
        result=figure(data["rounds"]),
    )
    audit = dict(
        fonts=_fonts(),
        matplotlib=mpl.__version__,
        width_mm=147,
        height_mm=132,
        texts={},
        scenes=[],
        bars=[],
        axis=[0, 100],
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.states",
        }
    ):
        fig = Figure(figsize=(147 / 25.4, 132 / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 147), ylim=(132, 0))
        ax.axis("off")

        def text(x, y, label, align="center", size=8.5, color=INK):
            gid = "reading-" + str(len(audit["texts"]))
            audit["texts"][gid] = label
            ax.text(x, y, label, va="center", ha=align, color=color, fontsize=size, gid=gid)

        text(1, 4, "合成演示", align="left", color=BLUE)
        for x, label, color in ((45, "人工偏移点数占比", BLUE), (89, "残余距离占比", ORANGE)):
            ax.add_patch(Rectangle((x, 2.5), 5, 3, fc=color, lw=0))
            text(x + 7, 4, label, align="left")
        for i, label in enumerate(NAMES):
            y = 28 + 11 * i
            text(31, y, label, align="right")
            if i in (2, 5):
                ax.plot([0, 146], [y + 5.5] * 2, lw=0.7, c="#9FB1BC")
        for c, x in (("C5", 34), ("C6", 94)):
            text(x + 22, 13, c + "（%）", size=9)
            for tick in (0, 25, 50, 75, 100):
                pos = x + tick * 0.44
                ax.plot(
                    [pos, pos], [22, 121], lw=0.6, c="#B1C3CC" if not tick else "#DFE8EB", zorder=0
                )
                text(pos, 18.5, str(tick), size=8)
            for i, state in enumerate(STATES):
                for field, dy, color in (
                    ("point_percent", -2, BLUE),
                    ("residual_percent", 2, ORANGE),
                ):
                    stat = data["result"][c][state][field]
                    value = stat["mean"]
                    y = 28 + 11 * i + dy
                    name = f"bar-{c}-{state}-{field}"
                    audit["bars"].append(
                        dict(
                            id=name,
                            condition=c,
                            state=state,
                            metric=field,
                            mean=value,
                            valid=stat["draws"],
                            left=x,
                            center=y,
                            displayed=number(value),
                        )
                    )
                    if value is not None:
                        need(0 <= value <= 100, "终态占比越界")
                        ax.add_patch(
                            Rectangle((x, y - 1.4), value * 0.44, 2.8, fc=color, lw=0, gid=name)
                        )
                    inside = value is not None and value > 78
                    end = x + (value or 0) * 0.44
                    text(
                        end - 1 if inside else end + 1.1,
                        y,
                        number(value),
                        align="right" if inside else "left",
                        size=8,
                        color="white" if inside else INK,
                    )
        text(73.5, 127, "各状态上行为点数占比，下行为残余距离占比。")
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "preview.png", dpi=180)
    check_svg(root / "figure.svg", audit)
    check_bars(root / "figure.svg", audit)
    save(root / "visible.json", audit)
    save(root / "caption.json", TITLE)
    (root / "figure.tex").write_text(tex(), encoding="utf-8")
    return len(audit["bars"])


def redraw(target, detail, digest):
    data = document(detail, digest)
    target.mkdir()
    n = publish(target, data)
    return dict(cells=n, source=digest, files={p.name: sha(p) for p in target.iterdir()})
