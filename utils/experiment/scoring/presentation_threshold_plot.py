"""图 D3 四个面板。横向尺寸由学校版心确定，坐标和参考线均逐件回读。"""

from math import ceil, floor, log, log10
from xml.etree import ElementTree as ET
import re

import numpy as np

from utils.io import need, save
from ..presentation import NAMES
from . import presentation_case_plot as plot
from .presentation_thresholds import pct, summary

INK = "#12314B"
GREY = "#506779"
COLORS = {"C0": "#355044", "C3": "#B84A11", "C4": "#175E9C"}
SHAPES = {"C0": ("s", 7.9, ":"), "C3": ("o", 5.7, "--"), "C4": ("D", 3.3, "-")}
WIDTH, HEIGHT = 147, 128


def limits(values, base):
    edges = [base]
    for item in values:
        if item["mean"] is not None:
            edge = item["sd"] or 0.0
            edges.extend([item["mean"] - edge, item["mean"] + edge])
    vmax = max(edges)
    step = 10 ** floor(log10(vmax))
    top = ceil(vmax / step * 2) * step / 2
    return -ceil(-min(0, min(edges)) / top * 4) * top / 4, top


def panels(data):
    validation = data["validation"]
    test = data["transfer"]["G"]
    videos = test["videos"]
    levels = [100 * a["alpha"] for a in validation["levels"]]
    result = []
    for metric in ("rec", "uar"):
        is_rec = metric == "rec"
        top = 28 if is_rec else 81
        for side in ("validation", "test"):
            left = side == "validation"
            xs = levels if left else [v["video"] for v in videos]
            x0, x1 = (14.0, 61.0) if left else (78.0, 144.0)
            positions = [
                x0
                + (x1 - x0)
                * (log(v / levels[0]) / log(levels[-1] / levels[0]) if left else i / (len(xs) - 1))
                for i, v in enumerate(xs)
            ]
            if left:
                series = {
                    c: [r["rate_pct"] for r in validation["curves"][metric] if r["condition"] == c]
                    for c in (["C3", "C4"] if is_rec else ["C0", "C3", "C4"])
                }
                reference = validation["preset_pct"]
            else:
                series = {
                    "C4" if is_rec else "C0": [
                        v["rec_pct"] if is_rec else summary([pct(v["C0"]["uar"])]) for v in videos
                    ]
                }
                reference = test["upper_reference_pct" if is_rec else "lower_reference_pct"]
            lower, upper = limits(
                [p for row in series.values() for p in row],
                100 if is_rec else max(0.01, reference or 0) if not left else 0.01,
            )
            result.append(
                dict(
                    side=side,
                    metric=metric,
                    top=top,
                    bottom=top + 29,
                    lower=lower,
                    upper=upper,
                    reference=reference,
                    x=xs,
                    positions=positions,
                    series=series,
                )
            )
    return result


def caption(data, spec):
    test = data["transfer"]["G"]
    overlaps = all(
        len({tuple(r["mean"] for r in seq) for seq in s["series"].values()}) == 1
        for s in spec
        if s["side"] == "validation"
    )
    note = r"左栏以对数间距标出验证集五档目标报警比例，竖虚线表示预设档。"
    if overlaps:
        note += "本次合成验证中，同一面板内各曲线重合。"
    note += r"右栏使用冻结的全局阈值。上图横线取 16 个测试视频的等权均值，下图横线取训练集 Clean 的实际报警率。"
    if test["upper_reference_pct"] is None:
        note += f"本次仅 {test['valid_videos']} 个视频有有效轮次，省略上图横线。"
    if test["lower_reference_pct"] is None:
        note += "训练集分母为零，省略下图横线。"
    note += "Clean 仅测一次。其余点取有效轮次均值，至少两轮时误差线为样本标准差。"
    gaps = []
    for s in spec:
        for c, seq in s["series"].items():
            for x, a in zip(s["x"], seq, strict=True):
                if not a["valid"] or (c != "C0" and a["valid"] == 1):
                    gaps.append(
                        ("验证档 " if s["side"] == "validation" else "视频 ")
                        + f"{x} {NAMES[c]} {s['metric'].upper()} 有效 {a['valid']} 轮"
                    )
    if gaps:
        note += "，".join(gaps) + "。无有效轮次时不画点。"
    return dict(
        zh="目标报警比例对检测表现的影响与全局报警阈值的跨视频迁移（合成演示）",
        en="Alarm rate sensitivity and transfer of the global threshold across videos (synthetic demonstration)",
        reference=r"验证集的阈值敏感性与测试视频间的差异见图~\ref{fig:threshold-transfer}。",
        note=note,
    )


def check_svg(path, audit):
    plot.check_svg(path, audit)
    elements = {node.get("id"): node for node in ET.parse(path).iter() if node.get("id")}
    for segment in audit["segments"]:
        gid = segment["id"]
        node = elements[gid].find(".//{*}path")
        nums = [float(s) for s in re.findall(r"[-+0-9.eE]+", node.attrib["d"])]
        need(
            len(nums) == 4
            and np.allclose(nums, np.ravel(segment["ends"]) * 72 / 25.4, atol=0.0001, rtol=0),
            gid + " 曲线、误差线或参考线位置不符",
        )


def draw(root, spec):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fonts = plot._fonts()
    marks = []
    audit = dict(
        fonts=fonts,
        matplotlib=mpl.__version__,
        width_mm=WIDTH,
        height_mm=HEIGHT,
        texts={},
        scenes=[dict(marks=marks)],
        segments=[],
        panels=spec,
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.thresholds.v1",
            "savefig.bbox": None,
        }
    ):
        fig = Figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        ax.axis("off")

        def text(x, y, value, size=8.5, align="center", color=INK, rotation=0):
            gid = f"reading-{len(audit['texts'])}"
            audit["texts"][gid] = value
            ax.text(
                x,
                y,
                value,
                gid=gid,
                ha=align,
                va="center",
                color=color,
                fontsize=size,
                rotation=rotation,
            )

        def segment(x, y, u, v, role, color, style="-", width=0.85):
            gid = f"{role}-{len(audit['segments'])}"
            audit["segments"].append(dict(id=gid, ends=[[x, y], [u, v]]))
            ax.plot(
                [x, u],
                [y, v],
                gid=gid,
                color=color,
                lw=width,
                ls=style,
                solid_capstyle="butt",
                zorder=1,
            )

        def dot(x, y, c, gid):
            marker, size, _ = SHAPES[c]
            ax.plot(
                x,
                y,
                gid=gid,
                marker=marker,
                ms=size,
                mew=0.9,
                mec=COLORS[c],
                mfc=COLORS[c] if c == "C4" else "none",
                linestyle="none",
                zorder=3,
            )

        text(1, 3.5, "合成演示", 9, "left")
        for x, c in [(42, "C0"), (77, "C3"), (112, "C4")]:
            ax.plot([x - 5, x + 5], [3.5, 3.5], lw=1, ls=SHAPES[c][2], color=COLORS[c])
            dot(x, 3.5, c, "legend-" + c)
            text(x + 7, 3.5, NAMES[c], 8.5, "left")
        text(35, 11, "验证集 · 五档目标报警比例", 9)
        text(109, 11, "测试集 · 全局报警阈值", 9)
        for index, p in enumerate(spec):
            left = p["side"] == "validation"
            rec = p["metric"] == "rec"
            top, bottom = p["top"], p["bottom"]
            xs = p["positions"]
            first, last = xs[0], xs[-1]
            low, high = p["lower"], p["upper"]

            def transform(y):
                return bottom - (y - low) / (high - low) * (bottom - top)

            text(first - 12.5, top - 8, ("Rec" if rec else "UAR") + " (%)", 8.5, "left")
            for y in np.linspace(low, high, 5):
                h = transform(y)
                label = f"{y:.6f}".rstrip("0").rstrip(".")
                text(first - 2.2, h, label, 8.1, "right", GREY)
                ax.plot([first - 1.6, last + 1.6], [h, h], color="#D6DFE6", lw=0.55, zorder=0)
            ref = p["reference"]
            if left:
                x = xs[p["x"].index(ref)]
                segment(x, top - 2, x, bottom + 2, "preset", GREY, "--")
                text(last + 2, top - 8, f"完整 PAD 预设值 {ref:.1f}%", 8.25, "right", GREY)
                for x, a in zip(xs, p["x"], strict=True):
                    text(x, bottom + 5, f"{a:.1f}", 8.25)
            else:
                if ref is not None:
                    h = transform(ref)
                    segment(first - 1.6, h, last + 1.6, h, "reference", GREY, "--")
                source = "视频等权均值" if rec else "训练集 Clean"
                value = (f"{ref:.2f}%" if rec else f"{ref:.3f}%") if ref is not None else "无定义"
                text(last + 1.5, top - 8, source + " " + value, 8.25, "right", GREY)
                if not rec:
                    for x, v in zip(xs, p["x"], strict=True):
                        text(x, bottom + 6, str(v), 8.1, rotation=90)
            for c, seq in p["series"].items():
                prev = None
                for i, (x, cell) in enumerate(zip(xs, seq, strict=True)):
                    if not cell["valid"]:
                        prev = None
                        continue
                    val = cell["mean"]
                    y = transform(val)
                    gid = f"point-{index}-{c}-{i}"
                    if left and prev:
                        segment(*prev, x, y, "curve", COLORS[c], SHAPES[c][2], 1.1)
                    if cell["sd"]:
                        upper, lower = transform(val + cell["sd"]), transform(val - cell["sd"])
                        segment(x, upper, x, lower, "error", COLORS[c])
                        for h in (upper, lower):
                            segment(x - 0.8, h, x + 0.8, h, "cap", COLORS[c])
                    dot(x, y, c, gid)
                    marks.append(dict(id=gid, xy_mm=[x, y], raw=cell, x=p["x"][i], condition=c))
                    prev = (x, y)
        text(36, 124, "目标报警比例 (%) · 对数刻度", 8.5)
        text(111, 124, "测试视频编号", 8.5)
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(root / "figure.svg", metadata={"Date": None})
    return audit


def publish(root, data):
    spec = panels(data)
    titles = caption(data, spec)
    save(root / "caption.json", titles)
    audit = draw(root, spec)
    check_svg(root / "figure.svg", audit)
    save(root / "visible.json", audit)
    tex = "\n".join(
        [
            titles["reference"],
            r"\begin{figure}[htbp]\centering",
            r"\providecommand{\ATSRThresholdPath}{threshold-transfer/figure.pdf}",
            r"\includegraphics[width=147mm]{\ATSRThresholdPath}",
            r"\caption{" + titles["zh"] + r"}\label{fig:threshold-transfer}",
            r"\caption*{Figure~\thefigure\quad " + titles["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + titles["note"],
            r"\end{minipage}\end{figure}",
            "",
        ]
    )
    (root / "figure.tex").write_text(tex, encoding="utf-8")
    return dict(automatic="svg-checked", cell_count=len(audit["scenes"][0]["marks"]))
