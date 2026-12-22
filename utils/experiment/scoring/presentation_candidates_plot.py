"""图 D5 的矢量输出。按同轮数据核对柱高、误差线、差值和示例坐标。"""

from math import ceil, floor, log10
from xml.etree import ElementTree as ET
import re

from utils.io import need, save, sha
from .presentation_archive import document
from .presentation_case_plot import _fonts, check_svg
from .presentation_candidates import summary, select
from .presentation_candidates_evidence import ERRORS, EXAMPLES, verify, check_case

INK = "#172F44"
BLUE = "#145E81"
RED = "#B44E1E"
PALE = "#CFDDE5"
GRAY = "#687987"


def signed(value):
    if value is None:
        return "—"
    return ("0.000" if not round(value, 3) else f"{value:+.3f}").replace("-", "−")


def caption(data):
    q = data["query"]
    if q == ERRORS:
        zh = "独立线性插值与回退策略的误差比较"
        en = "Errors of independent interpolation and fallback"
        note = (
            "柱高是各方案有效轮的躯干归一化平均误差（NME）均值，误差线表示至少两轮的样本标准差。"
            "差值为同轮同点 B 减 A 后的轮均值。点数按轮次排列。回退占比以该轮全部人工偏移点为分母。"
        )
    else:
        zh = "缺口端点的独立线性插值与超出跨度时的回退"
        en = "Independent interpolation at a gap endpoint and fallback"
        if not data["examples"]:
            return dict(
                zh="合成演示未观察到适用实例",
                en="No eligible synthetic examples",
                note="两组可选位置均为零。",
                reference=None,
            )
        note = (
            "横轴为窗口帧号，纵轴为原始像素坐标。原始观测和受扰输入各自在缺失处断开。"
            "右侧列出相邻帧与双侧独立参考帧。A、B 对应同一目标点的两种结果。"
        )
        missing = [s["condition"] for s in data["selection"] if s["status"] == "empty_group"]
        if missing:
            note += "、".join(missing) + " 三轮可选位置均为零。"
            if missing == ["C6"]:
                zh, en = "缺口端点的独立线性插值", "Independent interpolation at a gap endpoint"
            else:
                zh, en = "超出跨度时的回退", "Fallback beyond the interpolation span"
    return dict(
        zh=zh + "（合成演示）",
        en=en + " (synthetic demonstration)",
        note=note,
        reference="图~\\ref{fig:" + q + "} 展示" + zh + "。",
    )


def tex(q, title):
    macro = "\\ATSRCandidate" + ("Errors" if q == ERRORS else "Examples")
    return "\n".join(
        [
            title["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\providecommand{" + macro + r"}{figure.pdf}",
            r"\includegraphics[width=147mm]{" + macro + "}",
            r"\caption{" + title["zh"] + "}",
            r"\label{fig:" + q + "}",
            r"\caption*{Figure~\thefigure\quad " + title["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + title["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def axis(values):
    maximum = max(values, default=0) or 1.0
    unit = 10 ** floor(log10(maximum / 4))
    step = ceil(maximum / (4 * unit)) * unit
    return step * 4


def metrics(ax, text, mark, box, audit, data):
    panels = data["panels"]
    verify(data, "D5", panels=summary(data["rounds"]))
    limit = axis(
        [
            g["mean"] + (g["sd"] or 0)
            for p in panels
            for k in ("a", "b")
            for g in [p[k]["A"], p[k]["B"]]
            if g["mean"] is not None
        ]
    )
    lower = min(
        [0.0]
        + [
            v["mean"] - (v["sd"] or 0.0)
            for p in panels
            for part in ("a", "b")
            for v in [p[part]["A"], p[part]["B"]]
            if v["mean"] is not None
        ]
    )
    scale = 39 / (limit - lower)
    audit["axis"] = [lower, limit]
    text(1, 3, "合成演示", align="left", color=BLUE)
    text(73.5, 3, "躯干归一化平均误差（NME）", size=9)
    for part, x0, name, left, right in (
        ("a", 11, "(a)  缺口端点组", "相邻帧均值", "独立插值"),
        ("b", 86, "(b)  回退组", "保留输入", "回退至相邻帧"),
    ):
        text(x0 + 29, 11, name, size=9)
        for dx, color, s in ((1, BLUE, "A  " + left), (29, RED, "B  " + right)):
            box(x0 + dx, 16, 3, 3, color)
            text(x0 + dx + 4, 17.5, s, align="left")
        bottom = 68 + lower * scale
        for i in range(5):
            y = bottom - limit * scale * i / 4
            ax.plot([x0, x0 + 58], [y, y], lw=0.6, c=GRAY if not i else PALE, zorder=0)
            text(x0 - 1.6, y, f"{i * limit / 4:g}", align="right")
        for index, panel in enumerate(panels):
            x = x0 + 14.5 + 29 * index
            record = panel[part]
            if not record["A"]["n"]:
                text(x, 49, "无可评价位置", color=GRAY)
            for side, dx, color in (("A", -6, BLUE), ("B", 6, RED)):
                v = record[side]
                if not v["n"]:
                    continue
                mean = v["mean"]
                sd = v["sd"]
                cx = x + dx
                top = bottom - scale * mean
                gid = f"bar-{part}-{index}-{side}"
                box(cx - 4.5, top, 9, scale * mean, color, gid)
                if sd is not None:
                    high = top - scale * sd
                    low = top + scale * sd
                    ax.plot([cx, cx], [high, low], c=INK, lw=0.9)
                    for y in (high, low):
                        ax.plot([cx - 1.6, cx + 1.6], [y, y], c=INK, lw=0.9)
                text(cx, top - scale * (sd or 0) - 3.5, f"{mean:.3f}", size=8)
                audit["bars"].append(
                    dict(
                        gid=gid,
                        condition=panel["condition"],
                        panel=part,
                        side=side,
                        mean=mean,
                        sd=sd,
                        top=top,
                        baseline=bottom,
                        center=cx,
                    )
                )
            text(x, 73, panel["condition"])
            text(x, 79, "差值 " + signed(record["delta"]["mean"]))
            text(x, 85, "点数 " + " / ".join(str(r[part]) for r in panel["counts"]), size=8)
            if part == "b":
                text(
                    x,
                    91,
                    " / ".join(
                        "—"
                        if r["b_percent"] is None
                        else f"{r['b_percent']:.3f}".rstrip("0").rstrip(".")
                        for r in panel["counts"]
                    ),
                    size=8,
                )
        if part == "b":
            text(x0 + 29, 97, "各轮回退占比（%）")


def track(ax, text, mark, audit, ex, y, index):
    case = ex["case"]
    video, anchor, slot, j, t = case["key"]
    raw = case["raw"]
    a, b = ("O0", "O2") if ex["condition"] == "C5" else ("O2", "O-FB")
    chosen = case["methods"]
    name = "C5  缺口端点" if a == "O0" else "C6  回退"
    text(1, y + 3, name, color=BLUE, size=9, align="left")
    text(
        30,
        y + 3,
        f"第 {case['draw']} 轮    {video}-{anchor}    槽 {slot}    关节 {j}    中心帧 {case['frames'][t]}",
        align="left",
    )
    ax.plot([0, 147], [y + 7, y + 7], c=PALE, lw=0.6)
    x0 = 16
    xs = [x0 + 4.3 * f for f in range(20)]
    x1 = xs[-1]
    for dim, component in enumerate("xy"):
        center = y + 21 + 28 * dim
        vals = [
            v[dim] for name in ("original", "raw", "filled") for v in case[name] if v is not None
        ]
        vals.extend(chosen[k]["xoff"][dim] for k in (a, b))
        lo = floor(min(vals))
        hi = max(ceil(max(vals)), lo + 1)

        def pos(f, pt):
            return xs[f], center + 10 - 20 * (pt[dim] - lo) / (hi - lo)

        audit["views"].append(
            dict(
                index=index,
                axis=component,
                frames=case["frames"],
                minimum=lo,
                maximum=hi,
                x0=x0,
                step=4.3,
                baseline=center + 10,
                height=20,
            )
        )
        for v in (lo, hi):
            level = center + 10 if v == lo else center - 10
            ax.plot([x0, x1], [level, level], lw=0.55, c=PALE, zorder=0)
            text(x0 - 2, level, str(v), align="right")
        text(x0 - 2, center, component + " (px)", align="right", size=8)
        ax.plot([xs[t]] * 2, [center - 11, center + 11], lw=0.6, ls=":", c=GRAY, zorder=0)
        for name, color, style in (("original", GRAY, "--"), ("raw", BLUE, "-")):
            row = case[name]
            for f, pt in enumerate(row):
                if pt is None:
                    continue
                xy = pos(f, pt)
                if f and row[f - 1] is not None:
                    ax.plot(*zip(pos(f - 1, row[f - 1]), xy), c=color, lw=1.1, ls=style, zorder=2)
                if name == "raw":
                    mark(*xy, "o", BLUE, 3.6)
        for f, pt in enumerate(case["filled"]):
            if pt is not None:
                mark(*pos(f, pt), "D", RED, 4.1)
        for f in ex["independent"]:
            mark(*pos(f, raw[f]), "s", INK, 5.2)
        mark(*pos(t, chosen[a]["xoff"]), "o", BLUE, 7, hollow=True)
        mark(*pos(t, chosen[b]["xoff"]), "^", RED, 5)
    for f in sorted(set([0, 4, 8, 12, 16, 19, t])):
        if abs(f - t) != 1 or f == t:
            text(xs[f], y + 64, str(f), color=BLUE if f == t else INK, size=8)
    text(122, y + 13, "参考帧与候选位置")
    text(122, y + 20, "相邻帧  " + str(t - 1) + "、" + str(t + 1))
    text(122, y + 26, f"独立帧  {case['left']}、{case['right']}")
    text(122, y + 32, f"跨度 {case['span']} 帧    目标帧 {t}")
    for k, letter, color, dy in ((a, "A", BLUE, 40), (b, "B", RED, 53)):
        label = {
            "O0": "相邻帧均值",
            "O2": "独立插值" if b == "O2" else "保留输入",
            "O-FB": "回退至相邻帧",
        }[k]
        text(122, y + dy, letter + "  " + label, color=color)
        xcoord, ycoord = chosen[k]["xoff"]
        text(122, y + dy + 5.5, f"({xcoord:.2f}, {ycoord:.2f})", size=8)


def examples(ax, text, mark, box, audit, data):
    text(1, 3, "合成演示", color=BLUE, align="left")
    ax.plot([23, 28], [3, 3], c=GRAY, lw=1.1, ls="--")
    text(29, 3, "原始观测", align="left", size=8)
    for x, shape, color, name in (
        (46, "o", BLUE, "受扰输入"),
        (63, "D", RED, "临时填补"),
        (80, "s", INK, "独立参考"),
        (99, "o", BLUE, "A"),
        (110, "^", RED, "B"),
    ):
        mark(x, 3, shape, color, 5, hollow=name == "A")
        text(x + 2.5, 3, name, align="left", size=8)
    text(146, 3, "窗口帧 0–19", align="right", size=8)
    verify(data, "D5 案例", selection=[select(data["clips"], c) for c in ("C5", "C6")])
    for i, (ex, selection) in enumerate(
        zip(data["examples"], [s for s in data["selection"] if s["winner"]], strict=True)
    ):
        p = selection["winner"]
        verify(
            ex,
            "复选",
            condition=selection["condition"],
            **check_case({k: v for k, v in p.items() if k != "draw"}, ex["case"], p["draw"], None),
        )
        track(ax, text, mark, audit, ex, 10 + i * 72, i)


def check_bars(path, audit):
    root = ET.parse(path).getroot()
    actual = {e.get("id"): e for e in root.iter() if (e.get("id") or "").startswith("bar-")}
    need(len(actual) == len(audit["bars"]), "柱数错误")
    low, high = audit["axis"]
    for bar in audit["bars"]:
        node = actual[bar["gid"]].find(".//{*}path")
        positions = [
            (float(x) * 25.4 / 72, float(y) * 25.4 / 72)
            for x, y in re.findall(r"[ML] ([-.0-9]+) ([-.0-9]+)", node.get("d"))
        ]
        x = bar["center"]
        base = 68 + 39 * low / (high - low)
        top = base - 39 * bar["mean"] / (high - low)
        expected = [(x - 4.5, top), (x + 4.5, top), (x + 4.5, base), (x - 4.5, base)]
        need(
            len(positions) == 4
            and all(
                abs(a - c) < 1e-4 and abs(b - d) < 1e-4
                for (a, b), (c, d) in zip(positions, expected, strict=True)
            ),
            bar["gid"] + " 柱高或基线错误",
        )


def publish(root, data):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    q = data["query"]
    need(
        q in (ERRORS, EXAMPLES)
        and data["schema"] == f"atsr.presentation.{q}.v1"
        and data["mode"] == "synthetic-Verify"
        and data["formal_eligible"] is False,
        "仅接受已验收的合成 D5 明细",
    )
    title = caption(data)
    save(root / "caption.json", title)
    if not title["reference"]:
        return None
    fonts = _fonts()
    h = 102 if q == ERRORS else 7 + 72 * len(data["examples"])
    audit = dict(
        fonts=fonts,
        matplotlib=mpl.__version__,
        width_mm=147,
        height_mm=h,
        texts={},
        scenes=[dict(marks=[])],
        bars=[],
        views=[],
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.d5",
        }
    ):
        fig = Figure(figsize=(147 / 25.4, h / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 147), ylim=(h, 0))
        ax.axis("off")

        def text(x, y, label, align="center", size=8.5, color=INK):
            gid = "reading-" + str(len(audit["texts"]))
            audit["texts"][gid] = label
            ax.text(
                x,
                y,
                label,
                va="center",
                ha=align,
                color=color,
                fontsize=size,
                gid=gid,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
            )

        def mark(x, y, shape, color, size, hollow=False):
            marks = audit["scenes"][0]["marks"]
            gid = "point-" + str(len(marks))
            marks.append(dict(id=gid, xy_mm=[x, y], shape=shape))
            ax.plot(
                x,
                y,
                marker=shape,
                ms=size,
                mew=1 if hollow else 0.3,
                mec=color if hollow else "white",
                mfc="none" if hollow else color,
                ls="",
                gid=gid,
                zorder=5,
            )

        def box(x, y, w, height, color, gid=None):
            ax.add_patch(Rectangle((x, y), w, height, fc=color, ec="none", lw=0, zorder=1, gid=gid))

        draw = metrics if q == ERRORS else examples
        draw(ax, text, mark, box, audit, data)
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "preview.png", dpi=180)
    check_svg(root / "figure.svg", audit)
    if q == ERRORS:
        check_bars(root / "figure.svg", audit)
    save(root / "visible.json", audit)
    (root / "figure.tex").write_text(tex(q, title), encoding="utf-8")
    return audit


def redraw(target, detail, digest):
    data = document(detail, digest)
    target.mkdir()
    audit = publish(target, data)
    return dict(
        source=digest, files={p.name: sha(p) for p in target.iterdir()}, plotted=bool(audit)
    )
