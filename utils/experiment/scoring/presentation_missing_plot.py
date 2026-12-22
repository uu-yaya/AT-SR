"""图 19 合成骨架与读数。复用图 20 的坐标变换、骨段及字形检查。"""

from math import ceil, log10

import numpy as np
from utils.io import need, save
from . import presentation_case_plot as pose
from .presentation_missing_values import MOTION

WIDTH = 147
HEIGHT = {"19a": 111, "19b": 57}
INK, BLUE, OFF, GRAY = pose.INK, pose.BLUE, pose.OFF, pose.GRAY
RULE = "#b8c8d7"


def captions(active, verified):
    parts = []
    for key, data in verified.items():
        chosen = data["selected"]
        if chosen is None:
            parts.append(f"{data['condition']} 无合格片段，省略该子图。")
            continue
        p, j, t = chosen["point"]
        prefix = f"（{key[-1]}）{data['condition']} 第 {chosen['draw']} 轮，视频 {chosen['key'][1]}，合成片段索引 {chosen['key'][2]}，槽位 {p}，关节 {j}。"
        if key == "19a":
            f = data["scene"]["source_frames"]
            parts.append(
                prefix + f"缺口边界为原帧 {f[t - 1]}→{f[t]} 和 {f[t + 4]}→{f[t + 5]}。"
                "1 表示人工缺失。V 和 M 分别为横向关节与骨向量一步差分，绝对误差按相邻帧中点绘制。"
                "底纹表示分量依赖受扰时的人工缺失。第 18→19 帧无差分读数。"
            )
        else:
            parts.append(
                prefix + f"原帧 {chosen['frame']}。两方案共用最终骨架、剩余缺失掩码和球轨迹。"
                "同一分量的绝对误差（AE）均以原始观测为参照，不能替代总体平均绝对误差。"
            )
    title, en = {
        ("19a",): ("连续缺失边界的输入特征变化", "Input feature changes at gap boundaries"),
        ("19b",): (
            "整窗部位持续缺失时的输入特征变化",
            "Feature masking for persistent missing joints",
        ),
        ("19a", "19b"): (
            "连续缺失边界与整窗部位持续缺失条件下的输入特征变化",
            "Input feature changes at gap boundaries and under persistent joint loss",
        ),
    }[tuple(active)]
    return dict(
        zh=title + "（合成演示）",
        en=en + " (synthetic demonstration)",
        reference=r"图~\ref{fig:missing-examples} 展示" + title + "。",
        note="".join(parts),
    )


def tex(titles):
    return "\n".join(
        [
            titles["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\includegraphics[width=147mm]{missing-examples/figure.pdf}",
            r"\caption{" + titles["zh"] + "}",
            r"\label{fig:missing-examples}",
            r"\caption*{Figure~\thefigure\quad " + titles["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + titles["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def limit(peak):
    if peak == 0:
        return 1
    unit = 10 ** (int(np.floor(log10(peak))) - 1)
    return ceil(peak / unit) * unit


class Artwork:
    def __init__(self, ax, audit):
        self.ax = ax
        self.audit = audit

    def text(self, x, y, s, align="center", size=8.4, color=INK):
        uid = f"label-{len(self.audit['texts'])}"
        self.audit["texts"][uid] = str(s)
        self.ax.text(
            x, y, str(s), ha=align, va="center", gid=uid, fontsize=size, color=color, zorder=6
        )

    def rule(self, x, y, r, color=RULE):
        self.ax.plot([x, r], [y, y], lw=0.55, c=color, zorder=1)

    def box(self, x, y, w, h, color):
        from matplotlib.patches import Rectangle

        self.ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", zorder=0))

    def mark(self, x, y, shape, color, uid, size=4):
        self.ax.plot(x, y, marker=shape, ms=size, mfc=color, mec=color, mew=0.5, zorder=5, gid=uid)
        self.audit["scenes"][0]["marks"].append(dict(id=uid, xy_mm=[x, y], shape=shape))

    def skeletons(self, key, data, centers, overview, size):
        from matplotlib.patches import Rectangle

        chosen = data["selected"]
        scene = data["scene"]
        slot = chosen["slot_index"]
        joint = chosen["point"][1]
        wide = pose.transform(scene["overview"], (21, 14))
        for i, group in enumerate(scene["overview"]):
            nodes = pose.project(group, wide, *overview)
            pose._skeleton(self.ax, nodes, INK if i == slot else "#909ba5", True)
            if i == slot:
                pts = np.array([p for p in nodes if p is not None])
                self.ax.add_patch(
                    Rectangle(
                        pts.min(0) - 1, *list(np.ptp(pts, axis=0) + 2), ec=BLUE, fc="none", lw=0.75
                    )
                )
        groups = scene["local"]
        view = pose.transform([g for row in groups.values() for g in row], size)
        checked = []
        for role, locs in centers.items():
            for i, (group, (x, y)) in enumerate(zip(groups[role], locs, strict=True)):
                points = pose.project(group, view, x, y)
                pose._skeleton(self.ax, points, GRAY, False)
                for old, point in zip(group, points, strict=True):
                    if old is not None:
                        restored = (np.array(point) - [x, y]) / view["mm_per_px"] + view[
                            "center_px"
                        ]
                        need(np.allclose(restored, old, rtol=0, atol=1e-8), "局部标记逆变换错误")
                uid = f"{key}-{role}-{i}"
                checked.append(
                    dict(id=uid, center=[x, y], target_px=group[joint], target_mm=points[joint])
                )
                if points[joint] is not None:
                    marker, color = {"clean": ("o", INK), "raw": ("s", OFF), "full": ("^", BLUE)}[
                        role
                    ]
                    self.mark(*points[joint], marker, color, uid, 4.7)
        self.audit["views"][key] = dict(
            overview=wide, overview_center=overview, local=view, positions=checked
        )

    def heading(self, key, data, y, title):
        r = data["selected"]
        slot, joint, _ = r["point"]
        self.text(1, y, f"({key[-1]})  {data['condition']}   {title}", "left", 9.3)
        self.text(
            146,
            y,
            f"第 {r['draw']} 轮    槽位 {slot}    关节 {joint}    合成演示",
            "right",
            8.6,
            BLUE,
        )

    def short_gap(self, data, y):
        s = data["selected"]
        scene = data["scene"]
        self.heading("19a", data, y + 3.5, "连续五帧缺失")
        self.rule(1, y + 6.6, 146)
        xs = [51.5 + 20.8 * i for i in range(5)]
        for x, t in zip(xs, s["frames"], strict=True):
            self.text(x, y + 10.2, f"原帧 {scene['source_frames'][t]}")
        self.text(12.8, y + 10.2, "全景定位")
        centers = {}
        for name, label, offset in (
            ("clean", "原始观测", 18.5),
            ("raw", "受扰输入", 32),
            ("full", "修复后", 45.5),
        ):
            self.text(33, y + offset, label)
            centers[name] = [(x, y + offset) for x in xs]
        self.skeletons("19a", data, centers, (12.8, y + 22), (17, 10.6))
        self.text(12.8, y + 33, f"原帧 {scene['source_frames'][scene['focus']]}")
        for j, (label, color, shape) in enumerate((("受扰", OFF, "s"), ("修复", BLUE, "^"))):
            self.mark(5, y + 41 + j * 5.8, shape, color, f"key-{j}", 3.8)
            self.text(14, y + 41 + j * 5.8, label)
        self.rule(1, y + 52, 146)
        self.text(1, y + 56, "窗口帧", "left")
        self.text(1, y + 61.6, "缺失掩码", "left")
        x0, step = 29, 5.95
        for i, flag in enumerate(s["mask"]):
            x = x0 + step * i
            self.text(x, y + 56, i, size=8.1)
            self.box(x - step / 2 + 0.1, y + 59, step - 0.2, 5.2, BLUE if flag else "#ecf1f5")
            self.text(x, y + 61.6, flag, color="white" if flag else INK)
        details = {}
        for j, (name, k) in enumerate(MOTION.items()):
            baseline = y + 82.8 + 19 * j
            height = 15
            motion = [p["motion"][name] for p in s["pairs"]]
            hi = limit(max(v["errors"][state] for v in motion if v for state in ("raw", "full")))
            self.text(1, baseline - 9, "VM"[j] + "  AE", "left")
            self.text(1, baseline - 4.4, "(px)", "left")
            for frac in (0, 0.5, 1):
                self.rule(x0, baseline - height * frac, x0 + step * 19)
                self.text(x0 - 1.6, baseline - height * frac, f"{hi * frac:.4g}", "right", 8.1)
            traces = []
            for t, v in enumerate(motion):
                if v is None:
                    continue
                mid = x0 + (t + 0.5) * step
                if v["hit"]:
                    self.box(mid - step * 0.5, baseline - height, step, height, "#dfeaf3")
                for state, dx, shape, color in (("raw", -1, "s", OFF), ("full", 1, "^", BLUE)):
                    x = mid + dx
                    err = v["errors"][state]
                    yy = baseline - height * err / hi
                    uid = f"ae-{name}-{state}-{t}"
                    self.ax.plot([x, x], [baseline, yy], c=color, lw=1.15, zorder=3)
                    self.mark(x, yy, shape, color, uid, 2.9)
                    traces.append(dict(id=uid, mid=t + 0.5, x_mm=mid, value=err, hit=v["hit"]))
            details[name] = dict(top=hi, baseline_mm=baseline, height_mm=height, traces=traces)
        self.audit["motion"] = details
        self.box(1, y + 105, 4, 3.9, "#dfeaf3")
        self.text(7, y + 106.9, "依赖人工缺失的分量", "left")
        self.text(146, y + 106.9, "18 → 19  无差分读数", "right")

    def persistent(self, data, y):
        s = data["selected"]
        self.heading("19b", data, y + 3.6, "整窗部位持续缺失")
        self.rule(1, y + 6.6, 146)
        for x, label in ((13, "全景定位"), (41, "原始观测"), (69, "最终骨架")):
            self.text(x, y + 10.1, label)
        self.skeletons(
            "19b", data, dict(clean=[(41, y + 21)], full=[(69, y + 21)]), (13, y + 21), (20, 15)
        )
        self.text(84, y + 14.4, f"原帧 {s['frame']}    窗口帧 {s['point'][2]}", "left")
        self.text(84, y + 20.5, "原始位置用圆点标出", "left")
        self.text(84, y + 26.6, "剩余缺失处断开骨段", "left")
        header = (
            "通道组",
            "节点",
            "通道",
            "原帧",
            "单位",
            "原始",
            "屏蔽前",
            "屏蔽后",
            "前 AE",
            "后 AE",
        )
        xs = (11.4, 27, 38, 51.7, 65, 77, 92.3, 108, 123.5, 139)
        self.box(1, y + 30.6, 145, 5.9, "#e5eff8")
        for x, label in zip(xs, header, strict=True):
            self.text(x, y + 33.5, label, size=8.1)
        for i, c in enumerate(s["components"]):
            values = [
                f"{c[k]:.4g}".replace("-", "−")
                for k in ("clean", "pre", "post", "ae_pre", "ae_post")
            ]
            identity = [
                c["label"],
                c["node"],
                str(c["channel"]) + "/" + c["axis"],
                "–".join(map(str, c["source_frames"])),
                c["unit"],
            ]
            for x, value in zip(xs, identity + values, strict=True):
                self.text(x, y + 40 + i * 6.2, value, size=8.1)
        self.rule(1, y + 43 + (len(s["components"]) - 1) * 6.2, 146)


def draw(root, active, verified):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height = sum(HEIGHT[k] for k in active)
    audit = dict(
        texts={},
        views={},
        scenes=[dict(marks=[])],
        fonts=pose._fonts(),
        width_mm=WIDTH,
        height_mm=height,
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.fig19.v1",
            "savefig.bbox": None,
            "text.usetex": False,
        }
    ):
        fig = Figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
        ax.axis("off")
        art = Artwork(ax, audit)
        y = 0
        for key, d in active.items():
            if key == "19a":
                art.short_gap(d, y)
            else:
                art.persistent(d, y)
            y += HEIGHT[key]
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.texts]
        for i, b in enumerate(boxes):
            need(
                fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max),
                f"图 19 超界 {ax.texts[i].get_text()}",
            )
            for j, other in enumerate(boxes[:i]):
                need(
                    not b.overlaps(other),
                    f"图 19 文字重叠 {ax.texts[i].get_text()}、{ax.texts[j].get_text()}",
                )
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
    pose.check_svg(root / "figure.svg", audit)
    titles = captions(active, verified)
    (root / "figure.tex").write_text(tex(titles), encoding="utf-8")
    save(root / "caption.json", titles)
    save(root / "visible.json", audit)
    return dict(
        width_mm=WIDTH,
        height_mm=height,
        automatic="svg-checked",
        fonts=audit["fonts"],
        matplotlib=mpl.__version__,
        cell_count=len(audit["texts"]),
        marks=len(audit["scenes"][0]["marks"]),
    )
