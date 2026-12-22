"""D6 及候选密度与实例。按毫米排版，保存可复核的文本、图元和坐标变换。"""

from math import ceil, floor
from xml.etree import ElementTree as ET
import re

import numpy as np

from utils.io import need, save
from ..presentation import NAMES
from . import presentation_case_plot as style
from .presentation_ranking import MAIN, signed

INK = "#132F49"
GRAY = "#4A637A"
GRID = "#D8E2EA"
BLUE = "#2364A3"
GREEN = "#10815E"
ORANGE = "#CC5917"
METHODS = {
    "pad": ("o", BLUE, "PAD 异常分数"),
    "ext": ("s", GREEN, "单侧骨长偏差减少量"),
    "abs": ("^", ORANGE, "双向骨长偏差减少量"),
}
MARKS = {
    "original": ("o", INK, "偏移前", 8.5),
    "input": ("x", ORANGE, "受扰", 6),
    "candidate": ("^", BLUE, "候选", 4.5),
}
TITLES = {"beneficial": "有益", "harmful": "有害"}


class Canvas:
    def __init__(self, height):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        import matplotlib

        self.fig = Figure(figsize=(147 / 25.4, height / 25.4), dpi=160)
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, 147), ylim=(height, 0))
        self.ax.axis("off")
        self.marks = []
        self.audit = dict(
            texts={},
            scenes=[dict(marks=self.marks)],
            paths=[],
            width_mm=147,
            height_mm=height,
            fonts=style._fonts(),
            matplotlib=matplotlib.__version__,
        )

    def text(self, x, y, s, size=8.5, align="center", color=INK):
        gid = f"label-{len(self.audit['texts'])}"
        self.audit["texts"][gid] = s
        self.ax.text(x, y, s, gid=gid, ha=align, va="center", fontsize=size, color=color, zorder=6)

    def mark(self, x, y, marker, color, key, size=5, open=False):
        gid = f"point-{len(self.marks)}"
        self.marks.append(dict(id=gid, key=key, xy_mm=[x, y]))
        self.ax.plot(
            x,
            y,
            marker=marker,
            mfc="none" if open else color,
            mec=color,
            mew=1,
            ms=size,
            ls="none",
            gid=gid,
            zorder=5,
        )

    def line(self, x, y, u, v, key, color=GRAY, width=0.8, ls="-"):
        gid = f"segment-{len(self.audit['paths'])}"
        self.audit["paths"].append(dict(id=gid, key=key, vertices=[[x, y], [u, v]]))
        self.ax.plot(
            [x, u], [y, v], lw=width, color=color, ls=ls, gid=gid, zorder=3, solid_capstyle="butt"
        )

    def block(self, x, y, w, h, key, color):
        from matplotlib.patches import Rectangle

        gid = f"block-{len(self.audit['paths'])}"
        self.audit["paths"].append(
            dict(
                id=gid,
                key=key,
                vertices=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                fill=color.lower(),
            )
        )
        self.ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", gid=gid, zorder=2))

    def write(self, root):
        self.fig.savefig(root / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
        self.fig.savefig(root / "figure.svg", metadata={"Date": None})
        check_svg(root / "figure.svg", self.audit)
        save(root / "visible.json", self.audit)


def check_svg(path, audit):
    style.check_svg(path, audit)
    elements = {node.get("id"): node for node in ET.parse(path).iter() if node.get("id")}
    for item in audit["paths"]:
        node = elements[item["id"]].find(".//{*}path")
        nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", node.attrib["d"])]
        expected = np.ravel(item["vertices"]) * 72 / 25.4
        need(
            len(nums) == len(expected) and np.allclose(nums, expected, rtol=0, atol=1e-4),
            item["id"] + " 坐标不符",
        )
        if "fill" in item:
            need(item["fill"] in node.attrib["style"].lower(), item["id"] + " 填色不符")


def main(p, data):
    pts = data["ranking"]["points"]
    p.text(1, 3.5, "(a)  三项分数的候选排序表现", 9, "left")
    p.text(146, 3.5, "合成演示", 8.5, "right", GRAY)
    for x, (marker, color, name) in zip([6, 48, 101], METHODS.values()):
        p.mark(x, 11, marker, color, name, open=marker == "o")
        p.text(x + 3, 11, name, 8.5, "left")
    p.text(1, 19, "条件与扰动", 8.5, "left")
    p.text(80, 19, "ROC-AUC")
    p.text(135.5, 19, "ΔAUC")
    bounds = [
        (s["mean"] - (s["sd"] or 0), s["mean"] + (s["sd"] or 0))
        for r in pts
        for s in [r[k] for k in METHODS]
        if s["n"]
    ]
    left = floor(min([0] + [a for a, b in bounds]) * 10) / 10
    right = ceil(max([0.5] + [b for a, b in bounds]) * 10) / 10 + 0.1

    def ax(v):
        return 40 + 80 * (v - left) / (right - left)

    ticks = round((right - left) * 10)
    for tick in range(0, ticks + 1, 2 if ticks > 9 else 1):
        v = left + tick / 10
        x = ax(v)
        p.ax.plot([x, x], [23, 76], color=GRID, lw=0.6, zorder=0)
        p.text(x, 80, f"{v:.1f}", 8.2, color=GRAY)
    p.line(ax(0.5), 23, ax(0.5), 76, "chance", GRAY, 0.8, "--")
    for i, row in enumerate(pts):
        y = 28 + i * 10.7
        c = row["condition"]
        p.text(1, y, f"{c}   {NAMES[c]}", 8.5, "left")
        p.text(135.5, y, signed(row["delta"]["mean"], 3), 8.5)
        if not row["delta"]["n"]:
            p.text(80, y, "无有效轮次", 8.5, color=GRAY)
            continue
        p.line(
            ax(row["pad"]["mean"]),
            y - 1.5,
            ax(row["ext"]["mean"]),
            y - 1.5,
            c + " pair",
            "#9BA9B6",
            1,
        )
        for k, (marker, color, _) in METHODS.items():
            val = row[k]["mean"]
            sd = row[k]["sd"]
            yy = y + (1.65 if k == "abs" else -1.5)
            if sd:
                p.line(ax(val - sd), yy, ax(val + sd), yy, c + k, color, 0.9)
                for x in (ax(val - sd), ax(val + sd)):
                    p.line(x, yy - 0.9, x, yy + 0.9, c + k, color, 0.85)
            p.mark(ax(val), yy, marker, color, c + k, 6.5 if k == "pad" else 4.2, k == "pad")
    p.text(1, 90, "(b)  结构证据覆盖率 (%)", 9, "left")
    for x, col, name in [(66, "#9AC1DD", "仅四肢"), (97, BLUE, "四肢与头肩虚拟骨段")]:
        p.block(x, 88.6, 4.6, 2.8, "legend", col)
        p.text(x + 6, 90, name, 8.5, "left")
    rows = data["coverage"]["groups"]
    ymax = max(
        [100]
        + [
            ceil((s["mean"] + (s["sd"] or 0)) / 10) * 10
            for r in rows
            for s in [r["points"][k] for k in ("limb", "full")]
            if s["n"]
        ]
    )

    def by(v):
        return 130 - 32 * v / ymax

    for v in [0, 25, 50, 75, 100]:
        p.text(9, by(v), str(v), 8, "right", GRAY)
        p.ax.plot([11, 146], [by(v)] * 2, color=GRID, lw=0.6, zorder=0)
    for i, row in enumerate(rows):
        c = row["condition"]
        x = 27 + i * 34.2
        p.text(x, 135, NAMES[c])
        for dx, k, col in [(-5, "limb", "#9AC1DD"), (5, "full", BLUE)]:
            cell = row["points"][k]
            if cell["mean"] is None:
                p.text(x + dx, 125, "—")
                continue
            y = by(cell["mean"])
            p.block(x + dx - 4.2, y, 8.4, 130 - y, c + k, col)
            sd = cell["sd"]
            if sd:
                lo, hi = (by(cell["mean"] + a * sd) for a in [-1, 1])
                p.line(x + dx, lo, x + dx, hi, c + k, INK)
                for h in (lo, hi):
                    p.line(x + dx - 1.7, h, x + dx + 1.7, h, c + k, INK)
    p.audit.update(auc_bounds=[left, right], sec_bounds=[0, ymax])


def example(p, ex, cx):
    scene, point = ex["scene"], ex["point"]
    name = TITLES[point["category"]]
    v, a, person, j, t = point["key"]
    p.text(cx, 92, f"{name}候选   G = {signed(point['gain'], 3)}", 9)
    p.text(
        cx,
        98,
        f"第 {point['draw']} 轮   视频 {v}   片段 {a}   人员 {person}   关节 {j}   帧 {t}",
        8.1,
    )
    coords = np.array([scene[k] for k in MARKS])
    middle = (coords.min(0) + coords.max(0)) / 2
    span = np.maximum(np.ptp(coords, axis=0), 1)
    scale = min(50 / span[0], 21 / span[1])

    def position(xy):
        return list((np.asarray(xy) - middle) * scale + [cx, 114])

    p.block(cx - 34, 102, 68, 24, point["category"], "#F4F7FA")
    context = scene["context"]
    for i, j in style.EDGES:
        if scene["joint"] not in (i, j) or context[i] is None or context[j] is None:
            continue
        a, b = position(context[i]), position(context[j])
        if all(abs(x - cx) < 33 and abs(y - 114) < 11.6 for x, y in [a, b]):
            p.ax.plot([a[0], b[0]], [a[1], b[1]], color="#A4AFBA", lw=0.8, zorder=2.5)
    for k in ("input", "candidate"):
        if scene[k] != scene["original"]:
            p.line(*position(scene[k]), *position(scene["original"]), k, MARKS[k][1], 0.8, "--")
    for k, (marker, color, _, size) in MARKS.items():
        p.mark(
            *position(scene[k]), marker, color, point["category"] + "-" + k, size, k == "original"
        )
    p.text(
        cx, 130, f"偏移误差   {point['input_error']:.3f}   →   {point['candidate_error']:.3f}", 8.5
    )
    p.audit.setdefault("examples", []).append(
        dict(
            key=point["key"],
            px_per_unit=point["scale"],
            mm_per_px=scale,
            origin=middle.tolist(),
            canvas_center=[cx, 114],
        )
    )


def density(p, d):
    from matplotlib.colors import to_hex, LinearSegmentedColormap

    p.text(1, 3.5, f"{d['condition']}   {NAMES[d['condition']]}", 9, "left")
    p.text(146, 3.5, "合成演示", 8.5, "right", GRAY)
    p.text(
        1,
        10,
        f"共同候选 {len(d['samples'])} 点次    无结构证据 {d['no_evidence']} 点次",
        8.5,
        "left",
    )
    p.text(146, 10, "接受阈值 " + str(d["threshold"]), 8.5, "right")
    v = d["view"]
    xe, ye = v["x_edges"], v["y_edges"]

    def xx(x):
        return 13 + 105 * (x - xe[0]) / (xe[-1] - xe[0])

    def yy(y):
        return 65 - 47 * (y - ye[0]) / (ye[-1] - ye[0])

    p.text(5, 16, "G", 9)
    cmap = LinearSegmentedColormap.from_list("count", ["#A7D0ED", "#4382B9", "#083969"])
    n = max(map(max, v["counts"]))
    p.block(13, 18, 105, 47, "background", "#F5F8FA")
    if v["mode"] == "bins":
        for i, row in enumerate(v["counts"]):
            for j, count in enumerate(row):
                if count:
                    p.block(
                        xx(xe[i]),
                        yy(ye[j + 1]),
                        xx(xe[i + 1]) - xx(xe[i]),
                        yy(ye[j]) - yy(ye[j + 1]),
                        [i, j, count],
                        to_hex(cmap(float(count / n))),
                    )
        p.text(133, 19, "每格点次")
        for i in range(32):
            p.block(128, 58 - (i + 1), 4, 1.015, "legend", to_hex(cmap((i + 0.5) / 32)))
        for h in sorted({1, max(n // 2, 1), n}):
            p.text(134, 58 - 32 * h / n, str(h), 8, "left")
    else:
        for x, y in sorted({(r["ext"], r["gain"]) for r in d["samples"]}):
            p.mark(xx(x), yy(y), "o", BLUE, "sample")
        p.text(133, 38, "同值重合")
    for axis, edges, pos in [("x", xe, xx), ("y", ye, yy)]:
        stride = ceil((len(edges) - 1) / 6)
        for i in range(0, len(edges), stride):
            val = edges[i]
            if axis == "x":
                p.text(pos(val), 69, f"{val:g}", 8.1, color=GRAY)
            else:
                p.text(11, pos(val), f"{val:g}", 8.1, "right", GRAY)
    p.block(13, yy(d["epsilon"]), 105, yy(-d["epsilon"]) - yy(d["epsilon"]), "tolerance", "#EADAB4")
    p.line(13, yy(0), 118, yy(0), "zero", INK, 0.8)
    p.line(xx(d["threshold"]), 18, xx(d["threshold"]), 65, "threshold", ORANGE, 1, "--")
    p.text(65, 74, "单侧骨长偏差减少量", 8.5)
    if not d["examples"]:
        return
    for x, (marker, color, name, size) in zip([39, 72, 102], MARKS.values()):
        p.mark(x, 83, marker, color, "legend-" + name, size, name == "偏移前")
        p.text(x + 3, 83, name, 8.5, "left")
    for ex, cx in zip(d["examples"], [37, 110] if len(d["examples"]) == 2 else [73.5]):
        example(p, ex, cx)


def title(data):
    if data["query"] == MAIN:
        counts = "、".join(
            f"{r['condition']} 为 {r['delta']['n']} 轮" for r in data["ranking"]["points"]
        )
        return dict(
            zh="候选排序与结构证据覆盖率（合成演示）",
            en="Candidate ranking and structural evidence coverage (synthetic demonstration)",
            note="上图虚线为随机排序参考值 0.5。ΔAUC 为单侧骨长偏差减少量与 PAD 异常分数的 ROC-AUC 之差。有效轮次依次为 "
            + counts
            + "。下图以全部有效候选为分母，Clean 仅测一次。至少两轮有效时，误差线为样本标准差。",
        )
    d = data["ranking"]["density"]
    if not d["samples"]:
        return dict(zh=None, en=None, note="五项条件的共同候选均为零，省略密度与实例。")
    note = f"{d['condition']} 三轮累计 {len(d['samples'])} 点次，缺类轮仍计入。阈值右侧为接受区，等号归拒绝。水平实线为零线。G 为输入误差减候选误差，近似不变区间为 [−0.000001, 0.000001]。"
    if d["examples"]:
        note += "实例取各类首次出现轮次中最接近 G 中位数的候选。虚线表示到偏移前位置的距离，重合标记保留原位。"
    if d["omitted"]:
        note += "本条件未出现" + "、".join(TITLES[x] for x in d["omitted"]) + "候选。"
    return dict(
        zh="人工偏移候选的结构分数与误差变化（合成演示）",
        en="Structural scores and error changes for offset candidates (synthetic demonstration)",
        note=note,
    )


def publish(root, data):
    titles = title(data)
    save(root / "caption.json", titles)
    if not titles["zh"]:
        return dict(automatic="omitted-no-eligible-clips", cell_count=0)
    import matplotlib as mpl

    is_main = data["query"] == MAIN
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.ranking.v1",
            "savefig.bbox": None,
        }
    ):
        if is_main:
            p = Canvas(139)
            main(p, data)
        else:
            d = data["ranking"]["density"]
            p = Canvas(134 if d["examples"] else 78)
            density(p, d)
        p.write(root)
    q = data["query"]
    lines = [
        ("候选排序与结构证据覆盖率" if is_main else "结构分数与误差变化")
        + r"见图~\ref{fig:"
        + q
        + "}。",
        r"\begin{figure}[htbp]\centering",
        r"\includegraphics[width=147mm]{" + q + "/figure.pdf}",
        r"\caption{" + titles["zh"] + r"}\label{fig:" + q + "}",
        r"\caption*{Figure~\thefigure\quad " + titles["en"] + "}",
        r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
        "注　" + titles["note"],
        r"\end{minipage}\end{figure}",
        "",
    ]
    (root / "figure.tex").write_text("\n".join(lines), encoding="utf-8")
    return dict(automatic="svg-checked", cell_count=len(p.marks) + len(p.audit["paths"]))
