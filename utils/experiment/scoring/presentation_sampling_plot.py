"""从 P0 已复核统计重绘两幅图和两个版式的表 24。无输入生成或推理入口。"""

from math import ceil, floor, log10
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from utils.io import need, save, sha
from .presentation_sampling import FIXED, SAMPLE, TAIL, WEIGHTS, verify_tail

WIDTH = 147
INK, MUTED, BLUE, RED, GRID = "#163754", "#4d6477", "#23659b", "#ab3b12", "#d2dbe1"
NATIVE = [
    ("level", "分位数"),
    ("threshold", r"全局\\阈值"),
    ("exceed", r"超阈\\中心数"),
    ("minimum", r"单关节最少\\超阈中心数"),
    ("min_videos", r"单关节最少\\来源视频数"),
    ("median_pct", r"留一 TVD\\中位数（\%）"),
    ("maximum_pct", r"留一 TVD\\最大值（\%）"),
]


def scope(data):
    if data["scope"] == "synthetic-Verify":
        return "合成演示", "synthetic demonstration"
    return "P0 训练汇总核验", "P0 training summary"


def caption(data):
    kind, en_kind = scope(data)
    q = data["query"]
    if q == WEIGHTS:
        title = "训练集超阈中心数与留一视频权重稳定性"
        en = "Exceedances and leave-one-video-out weight stability"
        first = "比较六档分位数下的训练样本量和抽样权重变化。"
        valid = [r["valid"] for r in data["table24"]]
        note = (
            "每次移除一个训练视频，按其余视频的全局阈值重估权重。"
            "总变差距离（TVD）比较留一和全量训练权重。单关节最小值分别在 17 个关节中求取。"
            "保留 P99.9，按未舍入阈值严格计数。"
        )
        note += (
            "六档各有 31 个有效比较。"
            if min(valid) == 31
            else "各档有效比较数依次为 "
            + "、".join(map(str, valid))
            + "，无定义记为“—”。"
        )
    elif q == TAIL:
        title = "训练集归一化二阶差分的尾部分布"
        en = "Tail of normalized second differences in training"
        first = "展示训练集严格超阈比例及六个分位点。"
        p, t = data["population"], data["tail"]
        note = (
            f"横轴为归一化偏离量的阈值，纵轴为严格超阈中心比例。"
            f"对有观测槽位，逐帧计算第 2 至 17 帧的 17 个关节，另有 {p['empty_slots']:,} 个全空槽位。"
            f"依次排除中心缺失 {p['missing_center']:,} 处、邻帧不全 {p['missing_neighbor']:,} 处和尺度无效 {p['invalid_scale']:,} 处。"
            f"保留 {t['n']:,} 个中心，含零偏离 {t['zeros']:,} 个。"
            f"右连续阶梯在 {t['last']:.3f} 处降至零，零值不取对数。"
        )
    else:
        title = "关节超阈频率、冻结权重与实际入选比例"
        en = "Joint exceedance rates, frozen weights and selection shares"
        first = "按关节对照训练频率、冻结权重与两组实际入选比例。"
        a, b = [data["distribution"][k] for k in ("weighted", "uniform")]

        def numbers(group):
            return "、".join(str(r["denominator"]) for r in group["rounds"])

        def rate(x):
            return "—" if x is None else f"{x * 100:.3f}" + r"\%"

        tvd = "、".join(rate(r["tvd"]) for r in a["rounds"])
        note = (
            "左图按该关节合格中心计 P99.9 严格超阈频率，17 项频率归一化得到冻结权重。"
            "右图按三轮等权平均，虚线为等份参考。"
            f"C4 与 C13 按片段配对，位移均为躯干尺度的两倍，位置可不同。"
            f"第 1 至 3 轮加权组入选 {numbers(a)} 点，均匀组入选 {numbers(b)} 点。"
            f"加权组实选比例与冻结权重的总变差距离依次为 {tvd}，"
            f"均值 {rate(a['tvd_mean'])}，样本标准差 {rate(a['tvd_sample_sd'])}。"
            + (
                "无实选点，比例与距离无定义，省略实选标记。"
                if not a["valid_draws"]
                else ""
            )
        )
    prefix = r"表~\ref{tab:" if q == WEIGHTS else r"图~\ref{fig:"
    return dict(
        zh=f"{title}（{kind}）",
        en=f"{en} ({en_kind})",
        reference=prefix + q + "} " + first,
        note=note,
    )


def tex(data, titles, columns=()):
    q = data["query"]
    table = bool(columns)
    legacy = len(columns) == 6
    name = "table" if table else "figure"
    key = ("tab:" if table else "fig:") + q
    label = key + ("-six" if legacy else "")
    first = titles["reference"].replace(key, label)
    lines = [first, r"\begin{" + name + "}[htbp]", r"\centering"]
    if not table:
        cmd = r"\ATSRJointPath" if q == SAMPLE else r"\ATSRTailPath"
        lines.extend(
            [
                r"\providecommand{" + cmd + "}{figure.pdf}",
                r"\includegraphics[width=147mm]{" + cmd + "}",
            ]
        )
    lines.extend(
        [
            r"\caption{" + titles["zh"] + "}",
            r"\label{" + label + "}",
            r"\caption*{"
            + name.title()
            + r"~\the"
            + name
            + r"\quad "
            + titles["en"]
            + "}",
        ]
    )
    if table:
        lines.extend(
            [
                r"\zihao{-5}\rmfamily\songti",
                r"\setlength{\tabcolsep}{1pt}",
                r"\renewcommand{\arraystretch}{1.25}",
                r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}l"
                + "r" * (len(columns) - 1)
                + r"@{}}",
                r"\toprule",
                " & ".join(r"\shortstack[r]{" + h + "}" for _, h in columns) + r" \\",
                r"\midrule",
            ]
        )
        for r in data["table24"]:
            lines.append(" & ".join(cell(r[k]) for k, _ in columns) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular*}\par\vspace{3pt}"])
    lines.extend(
        [
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + titles["note"],
            r"\end{minipage}",
            r"\end{" + name + "}",
            "",
        ]
    )
    return "\n".join(lines)


def cell(value):
    if value is None:
        return "—"
    if type(value) is int:
        return f"{value:,}"
    return value if isinstance(value, str) else f"{value:.3f}"


def check_table(text, data, columns):
    lines = text.splitlines()
    body = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    cells = []
    for line, r in zip(body, data["table24"], strict=True):
        row = {}
        for (k, _), shown in zip(
            columns, line.removesuffix(r" \\").split(" & "), strict=True
        ):
            need(shown == cell(r[k]), f"{r['level']}/{k} 表 24 读数不符")
            row[k] = dict(raw=r[k], shown=shown)
        cells.append(row)
    need(text == tex(data, caption(data), columns), "表 24 表头或说明不一致")
    return cells


def fonts():
    from matplotlib import font_manager as fm

    path = os.getenv("ATSR_FONT_DIR")
    if not path:
        raise FileNotFoundError("请指定 ATSR_FONT_DIR")
    try:
        files = {
            "SimHei": Path(path) / "SimHei.ttf",
            "Arial": Path(
                os.environ.get("ATSR_ARIAL")
                or fm.findfont("Arial", fallback_to_default=False)
            ),
        }
        for name, p in files.items():
            fm.fontManager.addfont(str(p))
            actual = fm.findfont(name, fallback_to_default=False)
            need(
                fm.FontProperties(fname=p).get_name() == name and sha(actual) == sha(p),
                name,
            )
    except (RuntimeError, OSError, ValueError) as exc:
        raise FileNotFoundError(
            f"请核对 ATSR_FONT_DIR 和 ATSR_ARIAL 字体 {exc}"
        ) from exc
    return {name: sha(p) for name, p in files.items()}


def dot(ax, marks, uid, x, y, shape, color, size=4, inside=None):
    ax.plot(
        x,
        y,
        marker=shape,
        ms=size,
        mfc=inside or color,
        mec=color,
        mew=0.85,
        linestyle="none",
        clip_on=False,
        gid=uid,
        zorder=5,
    )
    marks[uid] = (ax, float(x), float(y))


def style(ax, axis):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, length=2, width=0.6, pad=3)
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def steps(x, e, n, lo, hi, resolution, anchors=()):
    """只合并在 1 微米输出精度上同一横坐标的垂线。保留每列首末高度及原始结点索引。"""
    start = max(0, int(x.searchsorted(lo, side="right")) - 1)
    end = int(x.searchsorted(hi, side="right"))
    grid = np.floor((x[start:end] - lo) / resolution).astype(np.int64)
    last = np.r_[np.flatnonzero(np.diff(grid)), len(grid) - 1] + start
    left = np.r_[start, last[:-1] + 1]
    need(np.all(x[last] - x[left] <= resolution), "阶梯横轴精度不足")
    # 同列下降在该列末结点发生。首平台向左裁切，末端只延续到最后的正值右边界。
    final = min(end - 1, len(x) - 2)
    protect = x.searchsorted(anchors, side="right")
    boundary = np.r_[start, final, protect - 1, protect]
    indices = np.union1d(last, boundary[(boundary >= start) & (boundary <= final)])
    indices = indices[e[indices] > 0]
    if not len(indices):
        return np.empty(0), np.empty(0), dict(start=start, end=end, knots=0)
    xs = x[indices]
    ys = e[indices] / n * 100
    for pos in anchors:
        original = e[x.searchsorted(pos, side="right") - 1]
        if original:
            need(
                ys[xs.searchsorted(pos, side="right") - 1] == original / n * 100,
                "缩放后分位点处的严格超阈比例发生变化",
            )
    a = min(hi, x[-1])
    return (
        np.r_[xs, a],
        np.r_[ys, ys[-1]],
        dict(
            start=start,
            end=end,
            knots=end - start,
            plotted=len(xs),
            max_dx=float(np.max(x[last] - x[left])),
            resolution=resolution,
            max_column_span_mm=0.001,
            last_positive_index=int(indices[-1]),
            max_knots_per_column=int(np.max(last - left + 1)),
            zero_endpoint_omitted=bool(hi >= x[-1]),
        ),
    )


def tail_panels(fig, data, curve, marks):
    from matplotlib.ticker import NullLocator, MaxNLocator

    x, e = curve["x"], curve["exceed"]
    n = data["tail"]["n"]
    levels = data["levels"]
    lo, hi = levels[0]["threshold"], levels[-1]["threshold"]
    pad = max((hi - lo) * 0.2, x[-1] * 0.02)
    full = (0, float(x[-1]))
    zoom = (max(0, lo - pad), min(float(x[-1]), hi + pad))
    panels = []
    if not e[0]:
        fig.text(0.5, 0.5, "全部偏离量为零，无正的超阈比例", ha="center")
        return dict(panels=[])
    for i, (a, b) in enumerate([full, zoom]):
        ax = fig.add_axes((0.146 + 0.46 * i, 0.18, 0.365, 0.665))
        style(ax, "y")
        ax.set_title(["(a)  全部阈值", "(b)  六档分位点附近"][i], pad=8, size=9)
        ax.set_xlim(a, b)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("归一化偏离阈值", labelpad=5)
        if not i:
            ax.set_ylabel("严格超阈比例（%）", labelpad=5)
        xs, ys, info = steps(
            x,
            e,
            n,
            a,
            b,
            (b - a) / (0.365 * WIDTH * 1000),
            [r["threshold"] for r in levels],
        )
        panels.append(dict(xlim=[a, b], **info))
        if not len(ys):
            ax.text(0.5, 0.5, "该区间无正值", ha="center", transform=ax.transAxes)
            continue
        ax.set_yscale("log")
        bottom = floor(log10(min(ys)))
        top = ceil(log10(max(ys)))
        if top == bottom:
            top += 1
        ticks = [10.0**i for i in range(bottom, top + 1)]
        ax.set_yticks(ticks, [f"{y:.8f}".rstrip("0").rstrip(".") for y in ticks])
        ax.set_ylim(ticks[0] / 1.2, ticks[-1] * 1.2)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.step(xs, ys, where="post", color=INK, lw=1.05, gid=f"curve-{i}")
        panels[-1]["ylim"] = list(map(float, ax.get_ylim()))
        for k, r in enumerate(levels):
            threshold = r["threshold"]
            y = r["total"] / n * 100
            if not y:
                continue
            selected = r["level"] == FIXED
            color = RED if selected else BLUE
            dot(
                ax,
                marks,
                f"level-{i}-{k}",
                threshold,
                y,
                "D" if selected else "o",
                color,
                4.3 if selected else 3.4,
                None if selected else "white",
            )
            if i:
                # 按分位点顺序错开，标签不改变标记数据坐标。
                above = k < 4
                ax.annotate(
                    r["level"],
                    (threshold, y),
                    xytext=(5, 4) if above else (-5, -5),
                    textcoords="offset points",
                    ha="left" if above else "right",
                    va="bottom" if above else "top",
                    color=color,
                    fontsize=8.1,
                )
    return dict(panels=panels)


# 以球员自身为左右方向。每个序号对应 COCO-17 的一个关节。
POINTS = (
    (0, 14),
    (1.1, 15),
    (-1.1, 15),
    (2.25, 14),
    (-2.25, 14),
    (3.1, 10),
    (-3.1, 10),
    (5.2, 5.5),
    (-5.2, 5.5),
    (6.3, 1),
    (-6.3, 1),
    (2.25, 0),
    (-2.25, 0),
    (2.8, -6),
    (-2.8, -6),
    (3.4, -12),
    (-3.4, -12),
)
EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
)


def joint_panels(fig, data, marks):
    from matplotlib import colors, colormaps
    from matplotlib.ticker import MaxNLocator

    freq = np.array(data["frozen"]["frequencies"]) * 100
    norm = colors.Normalize(0, max(freq))
    cmap = colormaps["Blues"]
    ax = fig.add_axes(
        (0.015, 0.195, 0.32, 0.66), aspect="equal", xlim=(-7.6, 7.6), ylim=(-13.5, 16.5)
    )
    ax.axis("off")
    for a, b in EDGES:
        ax.plot(*zip(POINTS[a], POINTS[b]), lw=1.4, color=MUTED)
    for j, (x, y) in enumerate(POINTS):
        dot(
            ax,
            marks,
            f"joint-{j}",
            x,
            y,
            "o",
            INK,
            7,
            colors.to_hex(cmap(norm(freq[j]))),
        )
    for x, side in ((-5, "右侧"), (5, "左侧")):
        ax.text(x, 15, side, ha="center", color=MUTED)
    bar = fig.add_axes((0.056, 0.155, 0.235, 0.025))
    bar.set_xticks(
        [0, max(freq) / 2, max(freq)],
        [f"{x:.3f}" for x in [0, max(freq) / 2, max(freq)]],
    )
    bar.set_yticks([])
    for i in range(100):
        bar.axvspan(
            max(freq) * i / 100, max(freq) * (i + 1) / 100, fc=cmap(i / 99), lw=0
        )
    bar.set_xlim(0, max(freq))
    bar.set_xlabel("超阈频率（%）", labelpad=5)
    bar.tick_params(length=2)
    fig.text(0.175, 0.908, "(a)  训练超阈频率", ha="center", size=9)
    fig.text(0.69, 0.908, "(b)  冻结权重与实选比例", ha="center", size=9)
    ax = fig.add_axes((0.433, 0.122, 0.54, 0.705))
    style(ax, "x")
    ax.set_yticks(
        range(17), [f"{j}  {label}" for j, label in enumerate(data["joints"])]
    )
    ax.set_ylim(16.65, -0.65)
    ax.set_xlabel("权重或入选比例（%）", labelpad=4)
    ax.axvline(100 / 17, color=MUTED, ls="--", lw=0.8, gid="reference")
    ax.plot([], [], marker=None, ls="--", lw=0.8, color=MUTED, label="1/17")
    means = [
        data["distribution"][name]["mean_proportions"]
        for name in ("weighted", "uniform")
    ]
    series = [data["frozen"]["weights"], *means]
    for k, (values, label, shape, color) in enumerate(
        zip(
            series,
            ("权重", "C4 加权", "C13 均匀"),
            ("D", "o", "^"),
            (INK, RED, BLUE),
            strict=True,
        )
    ):
        if values is None:
            continue
        need(abs(sum(values) - 1) < 1e-12, "17 关节合计不为 1")
        inside = "white" if k == 1 else color
        ax.plot(
            [], [], marker=shape, ms=4, mfc=inside, mec=color, ls="none", label=label
        )
        for j, p in enumerate(values):
            dot(
                ax,
                marks,
                f"share-{k}-{j}",
                p * 100,
                j + (k - 1) * 0.275,
                shape,
                color,
                3.4,
                inside,
            )
    ax.set_xlim(-1, max(max(arr) for arr in series if arr) * 105)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.47, 1.005),
        frameon=False,
        handlelength=1.2,
        columnspacing=0.85,
        handletextpad=0.4,
        borderpad=0,
    )
    return dict(
        reference=1 / 17, frequencies_pct=freq.tolist(), positions=POINTS, edges=EDGES
    )


def check_svg(path, marks, fig):
    root = ET.parse(path).getroot()
    elements = {e.get("id"): e for e in root.iter() if e.get("id")}
    audit = {}
    for uid, (ax, x, y) in marks.items():
        use = elements[uid].find(".//{*}use")
        x_pt, y_pt = ax.transData.transform((x, y)) * 72 / fig.dpi
        paper = [float(x_pt), float(fig.get_figheight() * 72 - y_pt)]
        actual = [float(use.get(k)) for k in ("x", "y")]
        need(np.allclose(actual, paper, rtol=0, atol=0.001), f"SVG {uid} 可见位置不符")
        audit[uid] = dict(raw=[x, y], expected_pt=paper, svg_pt=actual)
    return audit


def plot(root, data, curve):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    q = data["query"]
    height = 115 if q == SAMPLE else 79
    audit = dict(
        fonts=fonts(), width_mm=WIDTH, height_mm=height, matplotlib=mpl.__version__
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "path.simplify": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "svg.hashsalt": "atsr.sampling.v1",
        }
    ):
        fig = Figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=180)
        FigureCanvasAgg(fig)
        marks = {}
        fig.text(
            0.5, 0.985, scope(data)[0], ha="center", va="top", color=MUTED, size=8.5
        )
        if q == TAIL:
            audit.update(tail_panels(fig, data, curve, marks))
        else:
            audit.update(joint_panels(fig, data, marks))
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "preview.png", dpi=180)
        need(
            scope(data)[0] in (root / "figure.svg").read_text(encoding="utf-8"),
            "来源标记不符",
        )
        audit["marks"] = check_svg(root / "figure.svg", marks, fig)
    return audit


def publish(root, data, curve):
    q = data["query"]
    titles = caption(data)
    save(root / "caption.json", titles)
    if q == WEIGHTS:
        audit = {}
        for filename, columns in (
            ("table.tex", NATIVE),
            ("table6.tex", [c for c in NATIVE if c[0] != "min_videos"]),
        ):
            file = root / filename
            file.write_text(tex(data, titles, columns), encoding="utf-8")
            audit[filename] = check_table(
                file.read_text(encoding="utf-8"), data, columns
            )
    else:
        audit = plot(root, data, curve)
        (root / "figure.tex").write_text(tex(data, titles), encoding="utf-8")
        if q == TAIL:
            np.savez_compressed(root / "tail.npz", **curve)
            with np.load(root / "tail.npz", allow_pickle=False) as z:
                need(
                    verify_tail(z, data["tail"]["n"], data["levels"]) == data["tail"],
                    "归档阶梯不一致",
                )
    save(root / "visible.json", audit)
