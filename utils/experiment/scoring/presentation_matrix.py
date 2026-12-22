"""图 17 离线绘制。只使用验封后的逐轮数据，色块与文字分别保留 SVG 标识。"""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

from utils.io import need, save, sha
from ..presentation import MissingFont
from .presentation_states import STAGES, focus

WIDTH, HEIGHT = 147, 99
SIDE, TOP = 41.6, 13.9
LEFT = (16.4, 59.9, 103.4)
INK = "#182332"
RULE = "#b9c9d7"
SCALE = [
    (0.0, "#f2f7fc"),
    (0.10, "#b5d2ef"),
    (0.25, "#7caee0"),
    (0.60, "#2865a6"),
    (1.0, "#092e62"),
]


def fonts(manager):
    folder = os.environ.get("ATSR_FONT_DIR")
    if not folder:
        raise MissingFont("用 ATSR_FONT_DIR 指定含 SimHei.ttf 的目录")
    try:
        arial = os.environ.get("ATSR_ARIAL") or manager.findfont("Arial", fallback_to_default=False)
        files = {"Arial": Path(arial), "SimHei": Path(folder) / "SimHei.ttf"}
        for name, path in files.items():
            if manager.FontProperties(fname=path).get_name() != name:
                raise MissingFont(f"字体文件不是 {name}")
    except (OSError, ValueError, RuntimeError) as exc:
        raise MissingFont(f"检查 ATSR_ARIAL 和 ATSR_FONT_DIR/SimHei.ttf，{exc}") from exc
    return files


def compact(p):
    if p is None:
        return "—"
    need(0 <= p <= 1, "矩阵比例超出范围")
    if 0 < p < 0.01:
        return "<1"
    if 0.99 < p < 1:
        return ">99"
    return f"{100 * p:.0f}"


def percent(stats):
    if stats["mean"] is None:
        return "—"
    text = f"{100 * stats['mean']:.3f}%"
    if stats["sd"] is not None:
        text += f" ± {100 * stats['sd']:.3f}%"
    return text


def captions(data):
    k = data["focus"]
    box = (
        "三图框选受扰后比例最高的非对角格，并列时依次取真实类、预测类编号最小者。"
        if k is not None
        else "受扰后没有误判，未框选。"
    )
    classes = "，".join(f"{i} {c.replace('_', '-')}" for i, c in enumerate(data["classes"], 1))
    missing = (
        "无片段的类别整行留空，宏平均类别准确率无定义，均记为短横线。"
        if not all(data["figure17"]["clean"]["support"])
        else ""
    )
    return dict(
        zh="离散随机缺失与 2L 偏移并存时的群体活动识别混淆矩阵（合成演示）",
        en="Group activity confusion matrices for random missing joints and 2L offsets (synthetic demonstration)",
        reference=r"图~\ref{fig:confusion-c5} 比较 C5 条件下原始、受扰与修复后的识别结果。",
        note=f"每行以该真实类的片段数为分母。合成测试集每轮 {len(data['members']):,} 个片段，无排除。"
        "原始参照计算一次。受扰和修复结果先逐轮归一化，再取三轮均值。格内为百分数，按整数显示。"
        "多类准确率（MCA）按片段等权，宏平均类别准确率（MPCA）按类别等权。± 后为轮间样本标准差。"
        + missing
        + box
        + "类别编号依次为 "
        + classes
        + "。",
    )


def figure_tex(cap):
    return "\n".join(
        [
            cap["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\includegraphics[width=147mm]{confusion-c5/figure.pdf}",
            r"\caption{" + cap["zh"] + "}",
            r"\label{fig:confusion-c5}",
            r"\caption*{Figure~\thefigure\quad " + cap["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + cap["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def display(data):
    """按行标识、列标识和方法保存读数。所有百分数只在此格式化。"""
    figure = data["figure17"]
    pair = focus(figure["raw"]["rows"])
    need(data["focus"] == pair, "框选位置错误")
    result = {}
    for name in STAGES:
        section = figure[name]
        labels = [
            [compact(v) for v in (row if row is not None else [None] * len(section["rows"]))]
            for row in section["rows"]
        ]
        result[name] = dict(
            labels=labels,
            mca=percent(section["mca"]),
            mpca=percent(section["mpca"]),
            focus=None if pair is None else f"{section['rows'][pair[0]][pair[1]] * 100:.2f}%",
        )
    return result


def canvas(fig, files, data, readings):
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D

    blue = LinearSegmentedColormap.from_list("atsr", SCALE, N=1024)

    def label(uid, x, y, text, size=8.3, align="center", color=INK, zh=False):
        family = "SimHei" if zh else "Arial"
        style = FontProperties(family=family, fname=files[family], size=size)
        fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            text,
            va="center",
            ha=align,
            gid=uid,
            fontproperties=style,
            color=color,
        )

    def block(uid, x, y, w, h, color, edge="none", lw=0, z=1):
        fig.add_artist(
            Rectangle(
                (x / WIDTH, 1 - (y + h) / HEIGHT),
                w / WIDTH,
                h / HEIGHT,
                facecolor=color,
                edgecolor=edge,
                lw=lw,
                zorder=z,
                gid=uid,
            )
        )

    def rule(y):
        fig.add_artist(
            Line2D([1 / WIDTH, 1 - 1 / WIDTH], [1 - y / HEIGHT] * 2, linewidth=0.55, color=RULE)
        )

    label("demo", 1, 3.2, "合成演示", 9, "left", zh=True)
    label("condition", 146, 3.2, "C5    Rand + Off-2L", 9, "right")
    rule(6.2)
    label("truth", 3.9, 10.4, "真类", 8.4, zh=True)
    label("n", 11.6, 10.4, "n", 8.6)
    support = data["figure17"]["clean"]["support"]
    step = SIDE / len(support)
    for i, n in enumerate(support):
        y = TOP + (i + 0.5) * step
        label(f"truth-{i}", 3.9, y, str(i + 1))
        label(f"support-{i}", 11.6, y, str(n))

    colors = {}
    for name, x, title in zip(
        STAGES, LEFT, ("(a) Clean-Ref", "(b) Unrepaired", "(c) AT-SR"), strict=True
    ):
        section = data["figure17"][name]
        mid = x + SIDE / 2
        label("title-" + name, mid, 10.4, title, 9.5)
        for j in range(len(support)):
            label(f"pred-{name}-{j}", x + (j + 0.5) * step, TOP + SIDE + 2.7, str(j + 1))
        for i, row in enumerate(section["rows"]):
            for j in range(len(support)):
                uid = f"{name}-{i}-{j}"
                value = None if row is None else row[j]
                bright = value is None or value < 0.52
                colors[uid] = "#ffffff" if value is None else to_hex(blue(float(value)))
                xx, yy = x + j * step, TOP + i * step
                block("cell-" + uid, xx, yy, step, step, colors[uid], "#ffffff", 0.4)
                label(
                    "read-" + uid,
                    xx + step / 2,
                    yy + step / 2,
                    readings[name]["labels"][i][j],
                    8.0,
                    color=INK if bright else "#ffffff",
                )
                if data["focus"] == [i, j]:
                    # 外框沿网格向外扩，白线压在格边。保留三位数的墨迹留白，不覆盖邻格文字。
                    block(
                        "focus-" + uid,
                        xx - 0.13,
                        yy - 0.13,
                        step + 0.26,
                        step + 0.26,
                        "none",
                        INK,
                        0.72,
                        z=2,
                    )
                    block("light-" + uid, xx, yy, step, step, "none", "#ffffff", 0.4, z=2)
        for field, y in (("mca", 67.9), ("mpca", 73.6), ("focus", 79.3)):
            if readings[name][field] is not None:
                label(f"{field}-value-{name}", mid, y, readings[name][field], 8.6)
    label("prediction", WIDTH / 2, 61.9, "预测类别", 9, zh=True)
    rule(64.7)
    label("mca", 1, 67.9, "MCA", 8.6, "left")
    label("mpca", 1, 73.6, "MPCA", 8.6, "left")
    pair = data["focus"]
    if pair is not None:
        label("selected", 1, 79.3, f"{pair[0] + 1} → {pair[1] + 1}", 8.6, "left")
    rule(82.2)
    label("scale", 1, 88.4, "行占比", 8.5, "left", zh=True)
    for i in range(128):
        block(f"scale-{i}", 16.4 + i * 58 / 128, 87, 58 / 128 + 0.01, 2.8, blue(i / 127))
    for tick in range(0, 101, 25):
        label(f"tick-{tick}", 16.4 + 58 * tick / 100, 93.3, f"{tick}%")
    if pair is not None:
        block("key", 83, 88, 3, 3, "none", INK, 0.95)
        label("explain", 88, 89.5, "受扰时误判比例最高的类别组合", 8.4, "left", zh=True)
    else:
        label("explain", 83, 89.5, "受扰时没有误判", 8.4, "left", zh=True)
    return colors


def validate_svg(path, data, colors):
    root = ET.parse(path).getroot()
    ids = [g for g in root.iter() if g.get("id")]
    elements = {g.get("id"): g for g in ids}
    need(len(ids) == len(elements), "SVG 重复标识")
    expected = display(data)
    width, height = map(float, root.get("viewBox").split()[-2:])

    def text(uid, actual):
        node = elements[uid].find(".//{*}text")
        need(node is not None and "".join(node.itertext()) == actual, f"图中读数不符 {uid}")
        return node

    support = data["figure17"]["clean"]["support"]
    for i, value in enumerate(support):
        text(f"support-{i}", str(value))
        text(f"truth-{i}", str(i + 1))
    for tick in range(0, 101, 25):
        text(f"tick-{tick}", f"{tick}%")
    for k, name in enumerate(STAGES):
        for field in ("mca", "mpca", "focus"):
            value = expected[name][field]
            if value is not None:
                text(f"{field}-value-{name}", value)
        step = SIDE / len(support)
        for i, row in enumerate(expected[name]["labels"]):
            text(f"pred-{name}-{i}", str(i + 1))
            for j, shown in enumerate(row):
                uid = f"{name}-{i}-{j}"
                node = text("read-" + uid, shown)
                x = float(node.get("x")) * WIDTH / width
                y = float(node.get("y")) * HEIGHT / height
                shape = elements["cell-" + uid].find(".//{*}path")
                need(
                    abs(x - (LEFT[k] + step * (j + 0.5))) < 0.01
                    and TOP + i * step < y < TOP + (i + 1) * step
                    and ("fill: " + colors[uid]) in shape.get("style")
                    and (("focus-" + uid in elements) == (data["focus"] == [i, j])),
                    f"格位置、色阶或框选错误 {uid}",
                )
    return expected


def draw(root, data):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import font_manager

    files = fonts(font_manager)
    settings = {
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "atsr-c5-verify",
        "savefig.bbox": None,
        "text.usetex": False,
        "font.size": 8.3,
    }
    with mpl.rc_context(settings):
        fig = Figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=144, facecolor="white")
        render = FigureCanvasAgg(fig)
        colors = canvas(fig, files, data, display(data))
        render.draw()
        bounds = fig.get_tightbbox(render.get_renderer())
        need(
            min(bounds.x0, bounds.y0, WIDTH / 25.4 - bounds.x1, HEIGHT / 25.4 - bounds.y1) >= 0,
            "图 17 超出画布",
        )
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
    checked = validate_svg(root / "figure.svg", data, colors)
    cap = captions(data)
    (root / "figure.tex").write_text(figure_tex(cap), encoding="utf-8")
    save(root / "caption.json", cap)
    save(
        root / "cells.json",
        dict(stages=checked, colors=colors, scale_percent=[0, 100], focus=data["focus"]),
    )
    return dict(
        rows=len(data["counts"]),
        cell_count=len(colors),
        automatic="svg-checked",
        width_mm=WIDTH,
        height_mm=HEIGHT,
        matplotlib=mpl.__version__,
        fonts={k: sha(v) for k, v in files.items()},
    )
