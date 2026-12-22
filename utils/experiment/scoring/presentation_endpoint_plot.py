"""图 18。逐轮并排，箭头传递同一片段内的关联关系，不用宽度暗示比例。"""

from xml.etree import ElementTree as ET

from utils.io import need, save, sha
from .presentation_matrix import INK, RULE, fonts

WIDTH, HEIGHT = 147, 112
BLUE = "#174775"
PALE = "#e5eff8"
WHITE = "#ffffff"


def readings(data):
    rows = []
    for c in data["conditions"]:
        for row in data["rows"][c]["rounds"]:
            a = row["figure18a"]
            m = row["figure18b"]
            counts = a["counts"]
            all_counts = row["counts"]
            cells = m["cells"]
            matrix = [[len(group) for group in line] for line in cells]
            columns = [sum(col) for col in zip(*matrix)]
            need(
                matrix == m["matrix"]
                and columns == [m["states"][k] for k in ("101", "100")]
                and sum(columns) == len(m["members"]),
                "图 18(b) 成员与四格不符",
            )
            rows.append(
                dict(
                    condition=c,
                    draw=row["draw"],
                    path=[
                        counts["modified_endpoints"],
                        counts["used"],
                        counts["changed"],
                        len(a["members"]["changed"]),
                        len(row["indices"]["input"]),
                        len(row["indices"]["prediction"]),
                    ],
                    all_flips=[all_counts["pf"], all_counts["nf"]],
                    matrix=matrix,
                    columns=columns,
                    subset_flips=[matrix[1][0], matrix[0][1]],
                    n=sum(columns),
                )
            )
    return rows


def captions(n):
    return dict(
        zh="缺口端点更新与片段预测变化的分析流程（合成演示）",
        en="Gap endpoint updates and clip prediction changes (synthetic demonstration)",
        reference=r"图~\ref{fig:endpoint-predictions} 分别统计全组变化和原始判对、受扰判错片段的预测翻转。",
        note=f"每轮合成测试集共 {n:,} 个片段。两方案固定缺口端点帧号和插值权重。"
        "（a）按端点、缺失点、片段分别去重，含原生缺失。使用已修改端点的共同填补点即使两端作用相抵也计入，"
        "实际变化另计。箭头表示同一片段内的对应关系。"
        "（b）行表示消融方案的预测，列表示完整方法的预测。101、100 分别表示原始判对、受扰判错后，"
        "完整方法判对、判错。只按前两位选取，不限端点修改或误差变化。"
        "两图均从消融方案到完整方法，PF 为错转对，NF 为对转错。",
    )


def tex(cap):
    return "\n".join(
        [
            cap["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\includegraphics[width=147mm]{endpoint-predictions/figure.pdf}",
            r"\caption{" + cap["zh"] + "}",
            r"\label{fig:endpoint-predictions}",
            r"\caption*{Figure~\thefigure\quad " + cap["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + cap["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def canvas(fig, files, rows):
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    expected = {}

    def text(uid, x, y, value, size=8.4, align="center", color=INK):
        value = str(value)
        name = "SimHei" if any("\u4e00" <= k <= "\u9fff" for k in value) else "Arial"
        expected[uid] = dict(text=value, x=x, y=y)
        fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            value,
            ha=align,
            va="center",
            gid=uid,
            fontproperties=FontProperties(family=name, fname=files[name], size=size),
            color=color,
        )

    def box(uid, x, y, w, h, color):
        fig.add_artist(
            Rectangle(
                (x / WIDTH, 1 - (y + h) / HEIGHT),
                w / WIDTH,
                h / HEIGHT,
                gid=uid,
                facecolor=color,
                edgecolor="none",
            )
        )

    def line(uid, x1, y1, x2, y2, color=RULE):
        fig.add_artist(
            Line2D(
                [x1 / WIDTH, x2 / WIDTH],
                [1 - y1 / HEIGHT, 1 - y2 / HEIGHT],
                lw=0.55,
                color=color,
                gid=uid,
            )
        )

    def flips(pair):
        return f"{pair[0]} / {pair[1]}"

    text("demo", 1, 3.5, "合成演示", 9, "left")
    text("direction", 146, 3.5, "w/o OFMR  →  AT-SR", 9.5, "right", BLUE)
    line("top", 1, 6.5, 146, 6.5)
    text("a", 1, 10.2, "(a)", 9.5, "left", BLUE)
    text("overall", 7, 10.2, "全组的端点更新与预测变化", 9.5, "left")
    text("unit0", 26, 16, "端点数", color=BLUE)
    text("unit1", 54, 16, "缺失点数", color=BLUE)
    text("unit2", 108.5, 16, "片段数", color=BLUE)
    for j, (left, right) in enumerate([(17.5, 34.5), (36, 72), (73.5, 145.5)]):
        line(f"unit-{j}", left, 18.6, right, 18.6)
    text("condition", 8.5, 22.3, "条件与轮次")
    headings = ("已修改", "使用修改端点", "坐标变化", "填补变化", "入网变化", "类别变化", "PF / NF")
    for j, (x, w, heading) in enumerate(
        zip(
            (26, 46, 64.5, 82, 99.5, 117, 136),
            (13.5, 18, 13, 14, 14, 14, 18),
            headings,
            strict=True,
        )
    ):
        box(f"header-{j}", x - w / 2, 19.5, w, 5.7, PALE)
        text(f"field-{j}", x, 22.3, heading, 8.2)
        if j < 5:
            text(f"arrow-{j}", (34.8, 56.5, 73, 90.75, 108.25)[j], 22.3, "→", 8.5, color=BLUE)
    for i, r in enumerate(rows):
        y = 28.4 + 4.7 * i
        if i in (1, 3, 5):
            box(f"band-{i}", 1, y - 2.3, 145, 4.6, "#f4f7fa")
        text(f"condition-{i}", 8, y, f"{r['condition']} / {r['draw']}")
        for j, (x, v) in enumerate(zip((26, 46, 64.5, 82, 99.5, 117), r["path"], strict=True)):
            text(f"path-{i}-{j}", x, y, v)
        text(f"all-{i}", 136, y, flips(r["all_flips"]))
    line("between", 1, 40.1, 146, 40.1)
    line("middle", 1, 55, 146, 55)
    text("b", 1, 59.6, "(b)", 9.5, "left", BLUE)
    text("scope", 7, 59.6, "仅原始判对、受扰判错的片段", 9.5, "left")
    if not any(r["n"] for r in rows):
        text("empty", 146, 59.6, "六轮均无符合条件的片段", 8.6, "right", BLUE)
    text("control", 13.2, 72.2, "w/o OFMR", 8.8)
    text("correct", 13.2, 81.7, "判对")
    text("wrong", 13.2, 88.2, "判错")
    text("sum", 13.2, 95.1, "列合计")
    text("subset", 13.2, 101, "PF / NF", 8.5)
    for g in range(2):
        mid = 55.7 + 60 * g
        text(f"group-{g}", mid, 66, rows[g * 3]["condition"] + "     AT-SR", 9, color=BLUE)
        line(f"range-{g}", mid - 28.7, 68.6, mid + 28.7, 68.6)
    for i, r in enumerate(rows):
        x = 35.9 + 19.8 * i + 0.6 * (i // 3)
        text(f"draw-start-{i}", x - 2.7, 71.8, "第")
        text(f"draw-{i}", x, 71.8, r["draw"])
        text(f"draw-end-{i}", x + 2.7, 71.8, "轮")
        for j, k in enumerate(("101", "100")):
            xx = x + (j - 0.5) * 9.2
            text(f"code-{i}-{j}", xx, 76, k, 8.2)
            for y in range(2):
                yy = 81.7 + y * 6.5
                box(f"cell-{i}-{y}-{j}", xx - 4.5, yy - 3.1, 9, 6.2, PALE if j == y else "#f4f7fa")
                text(f"read-{i}-{y}-{j}", xx, yy, r["matrix"][y][j])
            text(f"sum-{i}-{j}", xx, 95.1, r["columns"][j], color=BLUE)
        text(f"sub-{i}", x, 101, flips(r["subset_flips"]))
    line("bottom", 1, 104.5, 146, 104.5)
    text("col1", 2, 108, "101", 8.5, "left", BLUE)
    text("key1", 8, 108, "完整方法判对", 8.5, "left")
    text("col2", 42, 108, "100", 8.5, "left", BLUE)
    text("key2", 48, 108, "完整方法判错", 8.5, "left")
    text("pf", 88, 108, "PF", 8.5, "left", BLUE)
    text("key3", 93, 108, "错转对", 8.5, "left")
    text("nf", 120, 108, "NF", 8.5, "left", BLUE)
    text("key4", 125, 108, "对转错", 8.5, "left")
    return expected


def validate_svg(path, expected):
    root = ET.parse(path).getroot()
    width, height = map(float, root.get("viewBox").split()[-2:])
    elements = [g for g in root.iter() if g.get("id")]
    ids = {g.get("id"): g for g in elements}
    need(
        len(ids) == len(elements) and len(root.findall(".//{*}text")) == len(expected),
        "SVG 文字缺少或重复",
    )
    for uid, record in expected.items():
        node = ids[uid].find(".//{*}text")
        need(
            node is not None
            and "".join(node.itertext()) == record["text"]
            and abs(float(node.get("x")) * WIDTH / width - record["x"]) < 0.01
            and abs(float(node.get("y")) * HEIGHT / height - record["y"]) < 1.65,
            f"图 18 读数或位置不符 {uid}",
        )


def draw(root, data):
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    files = fonts(font_manager)
    rows = readings(data)
    with mpl.rc_context(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr-endpoints",
            "savefig.bbox": None,
            "text.usetex": False,
        }
    ):
        fig = Figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=144, facecolor=WHITE)
        image = FigureCanvasAgg(fig)
        expected = canvas(fig, files, rows)
        image.draw()
        bounds = fig.get_tightbbox(image.get_renderer())
        need(
            min(bounds.x0, bounds.y0, WIDTH / 25.4 - bounds.x1, HEIGHT / 25.4 - bounds.y1) >= 0,
            "图 18 文字或连线超出画布",
        )
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
    validate_svg(root / "figure.svg", expected)
    cap = captions(len(data["members"]))
    (root / "figure.tex").write_text(tex(cap), encoding="utf-8")
    save(root / "caption.json", cap)
    save(root / "cells.json", dict(rows=rows, labels=expected))
    return dict(
        rows=len(rows),
        cell_count=14 * len(rows),
        numeric_values=16 * len(rows),
        automatic="svg-checked",
        width_mm=WIDTH,
        height_mm=HEIGHT,
        matplotlib=mpl.__version__,
        fonts={k: sha(v) for k, v in files.items()},
    )
