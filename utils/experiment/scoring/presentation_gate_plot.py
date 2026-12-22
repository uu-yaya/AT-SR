"""按同轮 D7_1 重绘验证曲线，D9 仅使用测试配对。"""

import os
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np

from utils.io import need, save, sha
from .presentation_gate_evidence import FIG, TEST, MULTIPLIERS, FREEZE, same

WIDTH = 147
CONDITIONS = ("C0", "C3", "C4", "C5")
STYLES = {
    "C0": ("#4B5563", "o", "-", 4.5),
    "C3": ("#156197", "s", "--", 4.6),
    "C4": ("#B6431F", "D", ":", 5.1),
    "C5": ("#006B57", "^", "-.", 4.3),
}
TICKS = ["0", "0.5", "1", "1.5", "2"]
SEPARATE = 2.78


def caption(data):
    q = data["query"]
    if q == TEST:
        zh = "测试集无结构证据候选的两种处理规则"
        en = "Two rules for test candidates without structural evidence"
        ref = "对照保留输入和直接写回的结果。"
        note = (
            "有效数与无证据数按轮累计。对有结构证据的候选保持相同接受规则。"
            "对无证据候选，差值取同轮直接写回减保留输入，修改率差用百分点。"
        )
        groups = ["C4", "C5", "C6"]
        cells = {k: data["D9"][i]["full"] for i, k in enumerate(["C0", *groups])}
    else:
        zh = "验证集接受阈值与全部写回的对照"
        en = "Acceptance thresholds and unconditional writes on validation data"
        ref = "对照五档接受阈值与写回全部有效候选的结果。"
        note = (
            "有证据时，骨长偏差减少量须严格大于倍数与 0.18359375 的乘积，零倍也须大于零。"
            "无证据时直接写回。"
        )
        note += (
            "竖虚线为冻结的一倍阈值，最右列为全部写回。"
            if q == FIG
            else "末行为全部写回。"
        )
        groups = ["C3", "C4", "C5"]
        cells = {
            k: {
                "umr": data["D7_1"][0]["umr"][k],
                "nmeoff": data["D7_1"][0]["nmeoff"].get(k),
            }
            for k in CONDITIONS
        }
    note += "UMR 统计全窗未扰动观测点中实际修改的比例，偏移 NME 为按参考躯干尺度归一化的偏移点平均误差。"
    note += (
        "点为有效轮均值，误差线为轮间样本标准差，每档从左至右依次为 C3、C4、C5。"
        if q == FIG
        else "列出有效轮均值及轮间样本标准差，单轮只列原值。"
    )
    note += "C0 只计一次 UMR。"
    if all(cells[k][m]["n"] == 3 for k in groups for m in ("umr", "nmeoff")):
        note += "其余条件各三轮。"
    else:
        note += (
            "各条件 UMR 与偏移 NME 的有效轮数依次为"
            + "、".join(
                f"{k} {cells[k]['umr']['n']}/{cells[k]['nmeoff']['n']}" for k in groups
            )
            + "。"
        )
    if q != FIG:
        note += "“—”表示不适用或无定义。"
    elif not cells["C0"]["umr"]["n"] or any(
        not cells[k][m]["n"] for k in groups for m in ("umr", "nmeoff")
    ):
        note += "无定义处不绘点。"
    label = ("fig:" if q == FIG else "tab:") + q
    return dict(
        zh=zh + "（合成演示）",
        en=en + " (synthetic demonstration)",
        label=label,
        reference=("图" if q == FIG else "表") + r"~\ref{" + label + "} " + ref,
        note=note,
    )


def check_sweep(data):
    rows = data["D7_1"]
    same([r["multiplier"] for r in rows], MULTIPLIERS + [None], "阈值顺序")
    same(
        data["figure_D7"],
        dict(curve=rows[:5], frozen=1.0, separate=rows[-1]),
        "图表互核",
    )
    for i, row in enumerate(rows):
        same(row["method"], "G2" if i < 5 else "G0", "全部写回分列")
        same(row["threshold"], MULTIPLIERS[i] * FREEZE if i < 5 else None, "实际阈值")
        for j, k in enumerate(("umr", "nmeoff")):
            same(sorted(row[k]), list(CONDITIONS[j:]), k + " 对照范围")


def format_cell(x, metric, signed=False):
    if x["mean"] is None:
        return "—"
    digits = 2 if metric == "umr" else 3
    value = x["mean"]
    s = f"{value:+.{digits}f}" if signed and value else f"{value:.{digits}f}"
    if x["n"] == 1:
        need(x["sd"] is None, "单轮不能有标准差")
        return s
    return r"\shortstack[r]{" + s + r"\\± " + f"{x['sd']:.{digits}f}" + "}"


def native(data):
    if data["query"] == TEST:
        headers = [
            "条件",
            r"有效\\候选",
            r"无结构\\证据",
            r"保留\\UMR（\%）",
            r"写回\\UMR（\%）",
            r"修改率差\\（百分点）",
            r"保留\\偏移 NME",
            r"写回\\偏移 NME",
            r"偏移 NME\\差值",
        ]
        rows = [
            [r["condition"], str(r["valid"]), str(r["no_evidence"])]
            + [
                format_cell(r[m][k], k, m == "delta")
                for k in ("umr", "nmeoff")
                for m in ("retain", "full", "delta")
            ]
            for r in data["D9"]
        ]
    else:
        check_sweep(data)
        headers = (
            ["阈值倍数"]
            + [c + r"\\UMR（\%）" for c in CONDITIONS]
            + [c + r"\\偏移 NME" for c in CONDITIONS[1:]]
        )
        rows = []
        for label, row in zip(
            ["0", "0.5", "1（冻结）", "1.5", "2", "全部写回"], data["D7_1"], strict=True
        ):
            rows.append(
                [label]
                + [
                    format_cell(row[k][c], k)
                    for j, k in enumerate(("umr", "nmeoff"))
                    for c in CONDITIONS[j:]
                ]
            )
    return [r"\shortstack[r]{" + s + "}" for s in headers], rows


def tex(data):
    cap = caption(data)
    table = data["query"] != FIG
    name = "table" if table else "figure"
    lines = [cap["reference"], r"\begin{" + name + "}[htbp]", r"\centering"]
    if not table:
        lines.extend(
            [
                r"\providecommand{\ATSRGatePath}{figure.pdf}",
                r"\includegraphics[width=147mm]{\ATSRGatePath}",
            ]
        )
    lines.extend(
        [
            r"\caption{" + cap["zh"] + "}",
            r"\label{" + cap["label"] + "}",
            r"\caption*{"
            + name.title()
            + r"~\the"
            + name
            + r"\quad "
            + cap["en"]
            + "}",
        ]
    )
    if table:
        headers, rows = native(data)
        lines.extend(
            [
                r"\zihao{-5}\rmfamily\songti",
                r"\setlength{\tabcolsep}{1pt}",
                r"\renewcommand{\arraystretch}{1.3}",
                r"\begin{tabular*}{147mm}{@{\extracolsep{\fill}}l"
                + "r" * (len(headers) - 1)
                + r"@{}}",
                r"\toprule",
                " & ".join(headers) + r" \\",
                r"\midrule",
            ]
        )
        lines.extend(" & ".join(row) + r" \\[4pt]" for row in rows)
        lines.extend([r"\bottomrule", r"\end{tabular*}\par\vspace{3pt}"])
    lines.extend(
        [
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + cap["note"],
            r"\end{minipage}",
            r"\end{" + name + "}",
            "",
        ]
    )
    return "\n".join(lines)


def check_table(text, data):
    lines = text.splitlines()
    headers, rows = native(data)
    body = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    shown = [line.removesuffix(r" \\[4pt]").split(" & ") for line in body]
    same(shown, rows, "表内读数")
    need(text == tex(data), "题注或表头不符")
    return dict(headers=headers, cells=shown)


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


def xy(fig, ax, x, y):
    u, v = ax.transData.transform((x, y)) * 72 / fig.dpi
    return [float(u), float(fig.get_figheight() * 72 - v)]


def svg_check(path, marks, paths):
    root = ET.parse(path).getroot()
    for gid, r in marks.items():
        items = root.findall(f".//*[@id='{gid}']//{{*}}use")
        need(len(items) == 1, gid + " 标记数错误")
        actual = [float(items[0].attrib[d]) for d in ("x", "y")]
        need(np.allclose(actual, r["pt"], atol=0.001, rtol=0), gid + " 坐标不符")
    for gid, pts in paths.items():
        item = root.find(f".//*[@id='{gid}']//{{*}}path")
        need(item is not None, gid + " 缺失路径")
        got = [
            list(map(float, p))
            for p in re.findall(r"[ML]\s+([\d.-]+)\s+([\d.-]+)", item.attrib["d"])
        ]
        need(
            len(got) == len(pts) and np.allclose(got, pts, rtol=0, atol=0.001),
            gid + " 折线、误差线或冻结线位置错误",
        )


def plot(folder, data):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from PIL import Image

    check_sweep(data)
    pins = fonts()
    marks, paths = {}, {}
    with rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "gate-v1",
            "axes.linewidth": 0.65,
            "axes.unicode_minus": False,
        }
    ):
        fig = Figure(figsize=(WIDTH / 25.4, 83 / 25.4), dpi=144)
        FigureCanvasAgg(fig)
        legend = []
        for c, (color, marker, ls, size) in STYLES.items():
            legend.append(
                Line2D(
                    [],
                    [],
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    lw=1,
                    ms=size,
                    mfc="white" if c in ("C0", "C4") else color,
                    label=c,
                )
            )
        fig.legend(
            handles=legend,
            ncol=4,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.028, 0.995),
            fontsize=8.5,
        )
        fig.text(
            0.976,
            0.942,
            "验证集  ·  合成演示",
            fontsize=8.5,
            ha="right",
            color="#4B5563",
        )
        for j, (metric, title) in enumerate(
            (("umr", "未扰动点修改率（%）"), ("nmeoff", "偏移 NME"))
        ):
            left = 0.074 + 0.494 * j
            ax = fig.add_axes([left, 0.19, 0.383, 0.594])
            fig.text(
                left - 0.06,
                0.83,
                "(a)" if j == 0 else "(b)",
                fontsize=11,
                weight="bold",
            )
            fig.text(left + 0.18, 0.83, title, fontsize=9, ha="center", weight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(width=0.65, length=2.5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DCE2E9", lw=0.4)
            ax.set_xticks(MULTIPLIERS + [SEPARATE], TICKS + ["全部\n写回"])
            ax.set_xlim(-0.13, 3.05)
            ax.set_xlabel("接受阈值倍数", fontsize=9, labelpad=2)
            ax.axvspan(2.42, 3.05, color="#F2F5F8", zorder=-2)
            values = [
                s["mean"] + sign * (s["sd"] or 0)
                for row in data["D7_1"]
                for s in row[metric].values()
                if s["n"]
                for sign in (-1, 1)
            ]
            low, high = (min(values), max(values)) if values else (0, 1)
            pad = 0.12 * (high - low) or max(0.01, abs(low) * 0.08)
            ax.set_ylim(low - pad, high + pad)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            if not values:
                ax.set_yticks([])
                ax.text(0.5, 0.5, "无有效轮", transform=ax.transAxes, ha="center")

            def line(uid, pts, **style):
                ax.plot(*zip(*pts), gid=uid, **style)
                paths[uid] = [xy(fig, ax, *p) for p in pts]

            line(
                metric + "-frozen",
                [(1, v) for v in ax.get_ylim()],
                ls="--",
                color="#525D68",
                lw=0.8,
            )
            for c in CONDITIONS[j:]:
                color, marker, ls, size = STYLES[c]
                points = []
                for i, row in enumerate(data["D7_1"]):
                    cell = row[metric][c]
                    if not cell["n"]:
                        continue
                    x = row["multiplier"] if i < 5 else SEPARATE
                    y = cell["mean"]
                    uid = f"gate-{metric}-{c}-{i}"
                    if cell["sd"] is not None:
                        u = x + (CONDITIONS.index(c) - 2) * 0.081
                        line(
                            uid + "-sd",
                            [(u, y - cell["sd"]), (u, y + cell["sd"])],
                            lw=0.8,
                            color=color,
                            alpha=0.75,
                            zorder=1,
                        )
                    ax.plot(
                        x,
                        y,
                        marker=marker,
                        ms=size,
                        mec=color,
                        mew=0.9,
                        mfc="white" if c in ("C0", "C4") else color,
                        ls="none",
                        gid=uid,
                        zorder=4,
                    )
                    marks[uid] = dict(
                        pt=xy(fig, ax, x, y),
                        condition=c,
                        multiplier=row["multiplier"],
                        metric=metric,
                        **cell,
                    )
                    if i < 5:
                        points.append((x, y))
                if len(points) == 5:
                    line(
                        metric + "-curve-" + c,
                        points,
                        color=color,
                        lw=1,
                        linestyle=ls,
                        zorder=2,
                    )
        fig.savefig(folder / "figure.svg", metadata={"Date": None})
        fig.savefig(folder / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(folder / "preview.png", dpi=240)
        with Image.open(folder / "preview.png") as im:
            im.convert("L").save(folder / "gray.png")
        svg_check(folder / "figure.svg", marks, paths)
        return dict(marks=marks, paths=paths, fonts=pins, checked="svg", width_mm=WIDTH)


def publish(folder, data):
    save(folder / "caption.json", caption(data))
    figure = data["query"] == FIG
    path = folder / ("figure.tex" if figure else "table.tex")
    path.write_text(tex(data), encoding="utf-8")
    visible = plot(folder, data) if figure else check_table(path.read_text(), data)
    save(folder / "visible.json", visible)
