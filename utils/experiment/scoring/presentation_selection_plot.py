"""图 D7-2。图示比例按各自有效轮，图注另列可判断轮及联合轮次。"""

from xml.etree import ElementTree as ET
import re
from utils.io import need, save, sha
from .presentation_archive import document
from .presentation_case_plot import _fonts, check_svg
from .presentation_selection import CONDITIONS, METHODS, FIGURE, check_detail

INK = "#162B40"
COLORS = ("#B9C6CF", "#354A94", "#D68694")
BOTTOM = 70
SCALE = 0.5
HALF = 1.48


def caption(data):
    f = data["result"]["figure_D7_2"]
    info = []
    for panel in ("a", "b"):
        valid = "、".join(str(f[panel][c]["series"]["full"]["n"]) for c in f["conditions"])
        eligible = "、".join(str(len(f[panel][c]["eligible_draws"])) for c in f["conditions"])
        info.append(f"（{panel}）{valid} 轮和 {eligible} 轮")
    return dict(
        zh="等量写回下有益候选保留率与有害候选拒绝率（合成演示）",
        en="Retention and rejection rates at equal write counts (synthetic demonstration)",
        reference=r"图~\ref{fig:selection-quality} 比较三种选择方式对有益与有害候选的处理。",
        note="柱高为各类分母非零时的轮均值，误差线为轮间样本标准差，三角表示区间超出坐标范围。随机组取各轮精确期望。单轮无线，横线表示无定义。按 C3 至 C7 顺序，有效轮数和其中可判断轮数分别为"
        + "，".join(info)
        + "。可判断轮还须有结构证据的接受数大于零且小于候选总数。",
    )


def tex(title):
    return "\n".join(
        [
            title["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\providecommand{\ATSRSelection}{figure.pdf}",
            r"\includegraphics[width=147mm]{\ATSRSelection}",
            r"\caption{" + title["zh"] + r"}\label{fig:selection-quality}",
            r"\caption*{Figure~\thefigure\quad " + title["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + title["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def check_bars(path, audit):
    root = ET.parse(path).getroot()
    nodes = {
        n.get("id"): n for n in root.iter() if (n.get("id") or "").startswith(("bar-", "error-"))
    }

    def compare(gid, points):
        node = nodes.pop(gid).find(".//{*}path")
        actual = [
            (float(x) * 25.4 / 72, float(y) * 25.4 / 72)
            for x, y in re.findall(r"[ML] ([-.0-9]+) ([-.0-9]+)", node.get("d"))
        ]
        need(
            len(actual) == len(points)
            and all(
                abs(x - a) < 1e-4 and abs(y - b) < 1e-4
                for (x, y), (a, b) in zip(actual, points, strict=True)
            ),
            gid + " 位置不符",
        )

    for b in audit["bars"]:
        if b["mean"] is None:
            continue
        x = b["x"]
        top = BOTTOM - SCALE * b["mean"]
        a, z = x - HALF, x + HALF
        compare("bar-" + b["id"], [(a, top), (z, top), (z, BOTTOM), (a, BOTTOM)])
        if b["sd"] is not None:
            compare(
                "error-" + b["id"],
                [(x, max(20, top - SCALE * b["sd"])), (x, min(BOTTOM, top + SCALE * b["sd"]))],
            )
    need(not nodes, "柱数或误差线数不符")


def publish(root, data):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    check_detail(data, FIGURE)
    title = caption(data)
    values = data["result"]["figure_D7_2"]
    audit = dict(
        fonts=_fonts(),
        matplotlib=mpl.__version__,
        width_mm=147,
        height_mm=100,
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
            "svg.hashsalt": "atsr.d7.2",
        }
    ):
        fig = Figure(figsize=(147 / 25.4, 100 / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 147), ylim=(100, 0))
        ax.axis("off")

        def text(x, y, label, size=8.5, align="center", color=INK):
            gid = "reading-" + str(len(audit["texts"]))
            audit["texts"][gid] = label
            ax.text(x, y, label, va="center", ha=align, color=color, fontsize=size, gid=gid)

        def bar(x, y, w, h, color, gid=None):
            ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", lw=0, gid=gid))

        text(1, 3, "合成演示", align="left", color=COLORS[1])
        for i, (x, label) in enumerate(
            ((31, "均匀随机选择"), (70, "PAD 异常分数排序"), (116, "完整 SCG"))
        ):
            bar(x, 1.5, 4, 3, COLORS[i])
            text(x + 5.4, 3, label, align="left")
        for panel, x0, heading in (
            ("a", 10, "(a)  有益候选保留率（%）"),
            ("b", 85, "(b)  有害候选拒绝率（%）"),
        ):
            text(x0 + 30, 12, heading, size=9)
            for tick in (0, 25, 50, 75, 100):
                y = BOTTOM - SCALE * tick
                ax.plot(
                    [x0, x0 + 61], [y, y], lw=0.6, c="#7991A6" if not tick else "#D5E0E6", zorder=0
                )
                text(x0 - 1.5, y, str(tick), align="right")
            for j, name in enumerate(("随机", "PAD", "SCG")):
                text(x0 - 1, 82 + j * 6, name, align="right", size=8)
            for i, c in enumerate(CONDITIONS[1:]):
                center = x0 + 6.1 + i * 12.2
                text(center, 76, c)
                for j, method in enumerate(METHODS):
                    record = values[panel][c]["series"][method]
                    x = center + 3.35 * (j - 1)
                    gid = f"{panel}-{c}-{method}"
                    avg, sd = record["mean"], record["sd"]
                    shown = f"{avg:.2f}" if avg is not None else "—"
                    text(center, 82 + j * 6, shown, size=8)
                    audit["bars"].append(
                        dict(
                            id=gid,
                            condition=c,
                            method=method,
                            panel=panel,
                            x=x,
                            mean=avg,
                            sd=sd,
                            displayed=shown,
                            draws=record["draws"],
                        )
                    )
                    if avg is None:
                        continue
                    top = BOTTOM - SCALE * avg
                    bar(x - HALF, top, 2 * HALF, BOTTOM - top, COLORS[j], "bar-" + gid)
                    if sd is not None:
                        high, low = top - SCALE * sd, top + SCALE * sd
                        ax.plot(
                            [x, x],
                            [max(20, high), min(BOTTOM, low)],
                            lw=0.8,
                            c=INK,
                            gid="error-" + gid,
                        )
                        for end in (high, low):
                            if end < 20 or end > BOTTOM:
                                ax.plot(
                                    x,
                                    19.5 if end < 20 else BOTTOM + 0.5,
                                    marker="^" if end < 20 else "v",
                                    ms=3,
                                    c=INK,
                                )
                            else:
                                ax.plot([x - 0.88, x + 0.88], [end, end], lw=0.8, c=INK)
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "preview.png", dpi=180)
    check_svg(root / "figure.svg", audit)
    check_bars(root / "figure.svg", audit)
    save(root / "visible.json", audit)
    save(root / "caption.json", title)
    (root / "figure.tex").write_text(tex(title), encoding="utf-8")
    return len(audit["bars"])


def redraw(target, detail, digest):
    data = document(detail, digest)
    target.mkdir()
    n = publish(target, data)
    return dict(cells=n, source=digest, files={p.name: sha(p) for p in target.iterdir()})
