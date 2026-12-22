"""D4 正文图与附表只消费已复核的同一批逐点配对。"""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from utils.io import need, save, sha
from .presentation_amplitude import FIG
from .presentation_amplitude_pairs import COMPOUNDS, GROUPS, RATIOS

INK, MUTED, GRID, RED, BLUE = "#14334c", "#516276", "#d9e0e6", "#ac4315", "#216396"
GROUP_NAMES = {"endpoint": "缺口端点", "nonendpoint": "非端点"}
LABELS = ["不可判定", "可判定非峰值", "峰值未超阈", "成功检出"]


def number(value, signed=False):
    if value is None:
        return "—"
    if signed and float(f"{value:.2f}") != 0:
        return ("+" if value > 0 else "−") + f"{abs(value):.2f}"
    return f"{abs(value):.2f}"


def displayed(stat, signed=False):
    main = number(stat["mean"], signed)
    return main + (" ± " + number(stat["sd"]) if stat["sd"] is not None else "")


def caption(data):
    figure = data["query"] == FIG
    common = (
        "按 C5 和 C6 各自的缺口端点身份分组，分别回查 C4 同轮同一偏移点。"
        "召回率（Rec）以组内全部偏移点为分母。净变化按复合条件减 C4 计算，单位为百分点（pp）。"
    )
    if figure:
        title = "偏移幅度下的判定状态与缺口端点召回率"
        en = "Detection states by offset magnitude and recall at gap endpoints"
        first = r"图~\ref{fig:amplitude-endpoints} 左侧比较偏移幅度，右侧分别比较添加两种缺失前后的召回率。"
        note = (
            "左图四类按各档全部人工偏移点计比例，横轴以躯干尺度为单位。右图中 C4 为两倍尺度偏移，"
            "C5 叠加随机缺失，C6 叠加连续五帧的部位缺失。"
            + common
            + "三轮等权取均值。右图误差线为样本标准差，单轮显示原值，无有效轮时省略对应点与连线。"
        )
    else:
        title = "复合条件下缺口端点与非端点的检出变化"
        en = "Detection changes at gap endpoints and other offsets"
        first = r"表~\ref{tab:endpoint-detection} 分别列出两种复合条件中的分数变化和检出转漏检比例。"
        note = (
            common
            + "分数下降以两侧中心分数均有效的配对数为分母。跨阈指 C4 中心分数严格超阈而复合条件下不再超阈，"
            "分母为有效配对中 C4 超阈的点次。检出转漏检以 C4 已检出点次为分母。"
            "各项先按轮计算，列有效轮均值 ± 样本标准差，单轮列原值，无定义记为“—”。比例下方为三轮累计分子与分母。"
        )
    return dict(
        zh=title + "（合成演示）",
        en=en + " (synthetic demonstration)",
        reference=first,
        note=note,
    )


def tex(data, titles):
    figure = data["query"] == FIG
    name = "figure" if figure else "table"
    tag = "fig:" if figure else "tab:"
    lines = [titles["reference"], r"\begin{" + name + "}[htbp]", r"\centering"]
    if figure:
        lines.extend(
            [
                r"\providecommand{\ATSRDfourPath}{figure.pdf}",
                r"\includegraphics[width=147mm]{\ATSRDfourPath}",
            ]
        )
    lines.extend(
        [
            r"\caption{" + titles["zh"] + "}",
            r"\label{" + tag + data["query"] + "}",
            r"\caption*{"
            + name.title()
            + r"~\the"
            + name
            + r"\quad "
            + titles["en"]
            + "}",
        ]
    )
    if not figure:
        lines.extend(
            [
                r"\zihao{-5}\rmfamily\songti",
                r"\setlength{\tabcolsep}{1pt}",
                r"\renewcommand{\arraystretch}{1.16}",
                r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}llrrrrrr@{}}",
                r"\toprule",
                r" & & \multicolumn{5}{c}{比例（\%）} & 净变化 \\",
                r"\cmidrule(lr){3-7}",
                r"条件 & 分组 & C4 Rec & 复合 Rec & 分数下降 & 跨阈 & 检出转漏检 & （pp） \\",
                r"\midrule",
            ]
        )
        for c in COMPOUNDS:
            if c == "C6":
                lines.append(r"\midrule")
            for g in GROUPS:
                group = data["B"]["comparisons"][c]["groups"][g]
                label = r"\multirow{4}{*}{" + c + "}" if g == GROUPS[0] else ""
                values = [displayed(group[k]) for k in RATIOS]
                fraction = ["/".join(map(str, group[k]["check_sum"])) for k in RATIOS]
                lines.append(
                    " & ".join(
                        [
                            label,
                            r"\multirow{2}{*}{" + GROUP_NAMES[g] + "}",
                            *values,
                            displayed(group["delta_pp"], True),
                        ]
                    )
                    + r" \\"
                )
                lines.append(" & ".join(["", "", *fraction, ""]) + r" \\")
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


def check_table(data, text):
    rows = [
        line.removesuffix(r" \\").split(" & ")
        for line in text.splitlines()
        if line.startswith((r"\multirow", " & ")) and "multicolumn" not in line
    ]
    need(len(rows) == 8, "D4(b) 表体不完整")
    cells = []
    for i, (c, g) in enumerate((c, g) for c in COMPOUNDS for g in GROUPS):
        source = data["B"]["comparisons"][c]
        for j, k in enumerate([*RATIOS, "delta_pp"], 2):
            stat = source["groups"][g][k]
            shown, count = rows[2 * i][j], rows[2 * i + 1][j]
            expected = "/".join(map(str, stat["check_sum"])) if k in RATIOS else ""
            need(
                shown == displayed(stat, k == "delta_pp") and count == expected,
                f"D4(b) {c}/{g}/{k} 可见读数错误",
            )
            cells.append(
                dict(
                    condition=c,
                    group=g,
                    metric=k,
                    raw=stat,
                    visible=shown,
                    count=count,
                    by_draw=[r["groups"][g][k] for r in source["rounds"]],
                )
            )
    need(text == tex(data, caption(data)), "D4(b) 题注或表头不符")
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
            need(
                fm.FontProperties(fname=p).get_name() == name
                and sha(fm.findfont(name, fallback_to_default=False)) == sha(p),
                name,
            )
    except (RuntimeError, OSError, ValueError) as exc:
        raise FileNotFoundError(
            f"请核对 ATSR_FONT_DIR 和 ATSR_ARIAL 字体 {exc}"
        ) from exc
    return {name: sha(p) for name, p in files.items()}


def axis(ax, ticks):
    ax.set_ylim(0, 100)
    ax.set_yticks(ticks)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, length=2, width=0.6, pad=3)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def mark(ax, uid, x, y, shape, color, open_circle, audit):
    if y is None:
        audit[uid] = dict(raw=[x, None], omitted="zero_denominator")
        return
    ax.plot(
        x,
        y,
        marker=shape,
        ms=4.1,
        mew=0.9,
        mec=color,
        mfc="white" if open_circle else color,
        linestyle="none",
        gid=uid,
        zorder=5,
        clip_on=False,
    )
    audit[uid] = dict(raw=[x, y])
    pt = ax.transData.transform([x, y]) * 72 / ax.figure.dpi
    audit[uid]["pt"] = [float(pt[0]), float(ax.figure.get_figheight() * 72 - pt[1])]


def amplitude(fig, data, marks):
    ax = fig.add_axes((0.103, 0.18, 0.397, 0.535))
    axis(ax, [0, 20, 40, 60, 80, 100])
    ax.set_xlim(0.43, 2.07)
    points = data["A"]["curves"]
    x = [p["multiplier"] for p in points]
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.set_ylabel("各类偏移点比例（%）")
    ax.set_xlabel("偏移幅度（躯干尺度倍数）", labelpad=6)
    style = [
        ("o", MUTED, ":"),
        ("s", BLUE, "--"),
        ("^", "#966417", "-."),
        ("D", RED, "-"),
    ]
    for i, (symbol, color, line) in enumerate(style):
        values = [r["summary_pct"][i]["mean"] for r in points]
        ax.plot(x, values, ls=line, lw=1, color=color)
        ax.plot(
            [],
            [],
            color=color,
            ls=line,
            lw=1,
            marker=symbol,
            ms=4.1,
            mew=0.9,
            mfc="white" if i != 3 else color,
            label=LABELS[i],
        )
        for j, (u, v) in enumerate(zip(x, values, strict=True)):
            mark(ax, f"state-{i}-{j}", u, v, symbol, color, i != 3, marks)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.055),
        ncol=2,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.9,
        borderpad=0,
    )
    fig.text(0.285, 0.908, "(a)  七档偏移幅度", ha="center", size=9)


def endpoints(fig, data, marks):
    fig.text(0.765, 0.908, "(b)  缺口端点与非端点", ha="center", size=9)
    labels = {}
    for j, c in enumerate(COMPOUNDS):
        bottom = 0.555 - 0.407 * j
        ax = fig.add_axes((0.598, bottom, 0.171, 0.259))
        axis(ax, [0, 50, 100])
        ax.set_xlim(-0.2, 1.2)
        ax.set_xticks([0, 1], ["C4", c])
        ax.set_ylabel("Rec（%）", labelpad=1)
        source = data["B"]["comparisons"][c]
        for i, g in enumerate(GROUPS):
            stats = source["groups"][g]
            color = (RED, BLUE)[i]
            xs = np.asarray([0.0, 1.0]) + (-0.067, 0.067)[i]
            values = [stats[k] for k in ("base_rec", "compound_rec")]
            if stats["delta_pp"]["valid"]:
                ax.plot(
                    xs,
                    [v["mean"] for v in values],
                    lw=0.9,
                    color=color,
                    ls=("-", "--")[i],
                )
            for k, (x, v) in enumerate(zip(xs, values, strict=True)):
                if v["sd"] is not None:
                    ax.errorbar(
                        x,
                        v["mean"],
                        yerr=v["sd"],
                        ecolor=color,
                        capsize=1.8,
                        elinewidth=0.8,
                        fmt="none",
                        clip_on=False,
                    )
                mark(
                    ax,
                    f"paired-{c}-{g}-{k}",
                    float(x),
                    v["mean"],
                    ("o", "s")[i],
                    color,
                    i == 0,
                    marks,
                )
            y = bottom + 0.21 - 0.144 * i
            fig.text(
                0.816, y, GROUP_NAMES[g], color=color, ha="left", va="center", size=8.5
            )
            key = f"delta-{c}-{g}"
            labels[key] = number(stats["delta_pp"]["mean"], True) + " pp"
            fig.text(
                0.816,
                y - 0.061,
                labels[key],
                color=color,
                ha="left",
                va="center",
                gid=key,
                size=8.5,
            )
            ax.plot(
                [1.13],
                [0.81 - 0.555 * i],
                color=color,
                marker=("o", "s")[i],
                ls="none",
                ms=4,
                mfc="white" if i == 0 else color,
                transform=ax.transAxes,
                clip_on=False,
            )
    return labels


def check_svg(path, marks, labels):
    elements = {e.get("id"): e for e in ET.parse(path).getroot().iter() if e.get("id")}
    for uid, row in marks.items():
        if row.get("omitted"):
            need(uid not in elements, f"{uid} 无定义点误画")
            continue
        use = elements[uid].find(".//{*}use")
        xy = [float(use.get(k)) for k in ("x", "y")]
        need(np.allclose(row["pt"], xy, rtol=0, atol=0.001), f"D4 {uid} 位置错误")
        row["svg_pt"] = xy
    for uid, text in labels.items():
        need("".join(elements[uid].itertext()).strip() == text, f"D4 {uid} 差值不符")


def plot(root, data):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    marks = {}
    audit = dict(fonts=fonts(), width_mm=147, height_mm=89, matplotlib=mpl.__version__)
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "svg.hashsalt": "atsr.d4.v1",
        }
    ):
        fig = Figure(figsize=(147 / 25.4, 89 / 25.4), dpi=180)
        FigureCanvasAgg(fig)
        fig.text(0.5, 0.958, "合成演示", ha="center", size=8.5, color=MUTED)
        amplitude(fig, data, marks)
        labels = endpoints(fig, data, marks)
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "preview.png", dpi=180)
        check_svg(root / "figure.svg", marks, labels)
    return dict(**audit, marks=marks, labels=labels)


def publish(root, data):
    titles = caption(data)
    save(root / "caption.json", titles)
    figure = data["query"] == FIG
    file = root / ("figure.tex" if figure else "table.tex")
    file.write_text(tex(data, titles), encoding="utf-8")
    audit = (
        plot(root, data)
        if figure
        else dict(cells=check_table(data, file.read_text(encoding="utf-8")))
    )
    save(root / "visible.json", audit)
