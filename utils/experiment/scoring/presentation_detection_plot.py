"""图 D1 的矢量重绘与读数校验。绘制时仅接收已经核实的合成明细。"""

from utils.io import need, save, sha
from .presentation_archive import document
from .presentation_case_plot import _fonts, _skeleton, check_svg, project, transform
from .presentation_detection import summarize
from .presentation_detection_evidence import TRANSITIONS, EXAMPLES, RULE, fp, verify

INK = "#142C43"
BLUE = "#12577C"
RED = "#B84912"
FAINT = "#C6D4DC"
TITLES = {
    "recovered_hit": "恢复判定并检出",
    "recovered_missed": "恢复判定后仍漏检",
    "loss": "原先检出后漏检",
    "added": "未扰动点新增报警",
}
WHY = {
    "nonpeak": "非峰值，未报警",
    "below": "峰值未超阈，未报警",
    "alarm": "峰值超阈，报警",
    "window": "整窗跳过",
    "scale": "尺度无效",
    "scores": "分数无效",
    "five_frames": "五帧不全",
    "reference": "参考无效",
    "centre_score": "中心分数无效",
    "neighbour_score": "相邻分数无效",
}


def caption(data):
    q = data["query"]
    if q == TRANSITIONS:
        figs = data["figures"]
        den = ["、".join(str(n) for n in figs[f]["denominators"]) for f in ("figure_c", "figure_d")]
        zh = "临时填补前后的覆盖率、召回率与判定转移"
        en = "Coverage, recall and state transitions with temporary filling"
        note = (
            "A 不作临时填补，B 使用临时填补。差值按轮配对，误差线表示至少两轮的样本标准差。"
            "九格按行 A、列 B 读取。上行为每轮占全部人工偏移点的比例均值，下行为累计点次。"
            f"C5 各轮分母为 {den[0]}，C6 为 {den[1]}。横线表示无有效轮。"
        )
    else:
        zh = "临时填补前后的关节轨迹与检测判定"
        en = "Joint trajectories and detection decisions with temporary filling"
        missing = [name for k, name in TITLES.items() if data["selection"][k]["state"] == "no_case"]
        note = (
            "三图共用原始像素视野。圆点为中心目标，方框为实际端点，菱形为参与计算的补点。"
            "下方按帧展示目标横坐标，缺失处断开，虚线表示临时填补。A 不作临时填补，B 使用临时填补。"
            "分数留白表示无效。补点参与计算不说明其改变了报警。"
        )
        if missing:
            note += "未观察到" + "、".join(missing) + "。"
        if not data["examples"]:
            return dict(
                zh="合成演示未观察到适用案例",
                en="No eligible synthetic cases",
                note=note,
                reference=None,
            )
    return dict(
        zh=zh + "（合成演示）",
        en=en + " (synthetic demonstration)",
        note=note,
        reference="图~\\ref{fig:" + q + "} 展示" + zh + "。",
    )


def tex(q, caption):
    macro = "\\ATSRDetection" + ("Stats" if q == TRANSITIONS else "Cases")
    return "\n".join(
        [
            caption["reference"],
            r"\begin{figure}[htbp]",
            r"\centering",
            r"\providecommand{" + macro + r"}{figure.pdf}",
            r"\includegraphics[width=147mm]{" + macro + "}",
            r"\caption{" + caption["zh"] + "}",
            r"\label{fig:" + q + "}",
            r"\caption*{Figure~\thefigure\quad " + caption["en"] + "}",
            r"\begin{minipage}{147mm}\zihao{-5}\rmfamily\songti",
            "注　" + caption["note"],
            r"\end{minipage}",
            r"\end{figure}",
            "",
        ]
    )


def score(value):
    return "" if value is None else f"{value:.3f}"


def signed(value):
    if value is None:
        return "—"
    return ("0.0" if round(value, 1) == 0 else f"{value:+.1f}").replace("-", "−")


def shade(value):
    if value is None:
        return "#FFFFFF"
    rgb = [round(a + (b - a) * value / 100) for a, b in zip((232, 243, 247), (8, 59, 91))]
    return "#" + "".join(f"{x:02x}" for x in rgb)


def draw_stats(ax, text, mark, box, audit, data):
    figs = data["figures"]
    verify(data, "D1 图读数", figures=summarize(data["rounds"]))
    text(1, 3, "合成演示", align="left", color=BLUE)
    mark(41, 3, "o", BLUE)
    text(44, 3, "A  不作临时填补", align="left")
    mark(81, 3, "^", RED)
    text(84, 3, "B  临时填补", align="left")
    for index, (key, metric, title, x0, x1) in enumerate(
        (
            ("figure_a", "cov", "(a)  覆盖率（%）", 12, 80),
            ("figure_b", "rec", "(b)  召回率（%）", 97, 145),
        )
    ):
        rows = figs[key]
        text((x0 + x1) / 2, 11, title, size=9)
        for tick in range(0, 101, 25):
            y = 55 - tick * 0.38
            ax.plot([x0, x1], [y, y], lw=0.55, c=FAINT, zorder=0)
            text(x0 - 1.5, y, str(tick), align="right")
        dx = (x1 - x0) / len(rows)
        for i, row in enumerate(rows):
            x = x0 + dx * (i + 0.5)
            record = row[metric]
            text(x, 59, row["condition"])
            text(x, 65, signed(record["delta_pp"]["mean"]), size=8)
            readings = {}
            for side, off, color, shape in [("A", -2.4, BLUE, "o"), ("B", 2.4, RED, "^")]:
                m = record[side]
                if m["mean"] is None:
                    text(x + off, 51, "—")
                    continue
                y = 55 - 0.38 * m["mean"]
                readings[side] = (x + off, y)
                if m["sd"] is not None:
                    d = 0.38 * m["sd"]
                    ax.plot([x + off] * 2, [y - d, y + d], lw=0.9, c=color)
                    for end in (y - d, y + d):
                        ax.plot([x + off - 0.85, x + off + 0.85], [end, end], lw=0.8, c=color)
                mark(x + off, y, shape, color)
            if len(readings) == 2:
                ax.plot(*zip(*readings.values()), lw=0.7, c=INK, zorder=1)
            audit["pairs"].append(
                dict(
                    condition=row["condition"],
                    metric=metric,
                    points=readings,
                    delta=record["delta_pp"],
                )
            )
    text(73.5, 71, "条件下方为 B 减 A 的差值（百分点）")
    labels = ["不可判定", "未检出", "检出"]
    for key, left, letter in (("figure_c", 18, "c"), ("figure_d", 94, "d")):
        g = figs[key]
        text(left + 25.5, 80, "(" + letter + ")  " + g["condition"] + " 判定转移", size=9)
        for i, state in enumerate(labels):
            text(left - 1, 97 + 12 * i, state, align="right")
            text(left + 8.5 + 17 * i, 87, state)
            for j in range(3):
                x = left + 17 * j
                y = 91 + 12 * i
                v = g["mean_percent"][i][j]
                n = g["total_counts"][i][j]
                box(x, y, 17, 12, shade(v))
                color = "white" if v is not None and v >= 53 else INK
                text(x + 8.5, y + 3.8, "—" if v is None else f"{v:.2f}%", color=color)
                text(x + 8.5, y + 8.4, str(n) + " 点次", color=color)
                audit["cells"].append(
                    dict(condition=g["condition"], A=i, B=j, mean=v, count=n, fill=shade(v))
                )
    text(73.5, 133, "行 A    列 B     /     占全部人工偏移点的比例")
    for i in range(101):
        box(26 + 0.94 * i, 138, 1, 3, shade(i), False)
    for n in (0, 25, 50, 75, 100):
        text(26.5 + 0.94 * n, 144.5, str(n) + "%")


def draw_examples(ax, text, mark, box, audit, data):
    text(1, 3, "合成演示", color=BLUE, align="left")
    text(146, 3, f"全局报警阈值  {data['threshold']:.4f}", align="right")
    for x, title in zip((16, 47, 78), ("原始观测", "受扰输入", "临时检测骨架")):
        text(x, 10, title)
    for x, title in zip((107, 122, 137), ("前帧", "中心", "后帧")):
        text(x, 10, title)
    for i, ex in enumerate(data["examples"]):
        y = 14 + i * 40
        scene = ex["case"]
        info = ex["member"]
        aux = ex["auxiliary"]["selected"]
        track = scene["trajectory"]
        t = scene["frame"]
        slot = scene["person"]
        j = scene["joint"]
        values = scene["panels"]
        view = transform([frame for seq in values.values() for frame in seq], (25, 18))
        audit["examples"].append(dict(kind=ex["kind"], view=view, frame=t, joint=j, slot=slot))
        ax.plot([0, 147], [y, y], c=FAINT, lw=0.65)
        text(1, y + 3.7, TITLES[ex["kind"]], color=BLUE, align="left", size=9)
        text(
            38,
            y + 3.7,
            f"{info['condition']}    {info['sample']}    槽 {slot}    关节 {j}    中心帧 {scene['source_frame']}",
            align="left",
        )
        for x, key in zip((16, 47, 78), ("original", "input", "temporary")):
            pose = project(values[key][t], view, x, y + 17)
            _skeleton(ax, pose, "#839BAC", False)
            path = [r[key] for r in track]
            need(path == [row[j] for row in values[key]], "三态轨迹与同帧骨架不符")
            coords = project(path, view, x, y + 17)
            trace = [
                None
                if v is None
                else (
                    x - 13 + k * 26 / 19,
                    y + 33 - (v[0] - view["center_px"][0]) * view["mm_per_px"] * 0.27,
                )
                for k, v in enumerate(path)
            ]
            box(x - 14, y + 28.5, 28, 9, "#F0F5F7", False)
            for k in range(20):
                if path[k] is None:
                    continue
                temp = key == "temporary"
                fill = temp and track[k]["filled"]
                if k and path[k - 1] is not None:
                    dash = temp and (fill or track[k - 1]["filled"])
                    for coords2 in (coords, trace):
                        ax.plot(
                            *zip(coords2[k - 1], coords2[k]),
                            c=RED if dash else BLUE,
                            lw=0.95,
                            ls="--" if dash else "-",
                            zorder=4,
                        )
                if k == t and track[k]["endpoint"] and key != "original":
                    mark(*trace[k], "s", INK, 6.4)
                if k == t:
                    for pos in (coords[k], trace[k]):
                        mark(*pos, "o", BLUE)
                elif track[k]["endpoint"] and key != "original":
                    mark(*trace[k], "s", INK)
                elif fill:
                    mark(*trace[k], ".", RED)
            if key == "temporary" and aux:
                xy = project([aux["xy"]], view, x, y + 17)[0]
                mark(*xy, "D", RED)
        for k, s in enumerate("AB"):
            row = scene[s]
            top = y + 11 + k * 11
            text(96, top, s, color=BLUE if s == "A" else RED)
            for x, point in zip((107, 122, 137), row["scores"], strict=True):
                need(point["valid"] == (point["score"] is not None), "有效性与分数不符")
                if point["valid"]:
                    text(x, top, score(point["score"]))
            text(121, top + 4.8, WHY[row["decision"]])
        msg = (
            "仅中心帧，无参与证据"
            if aux is None
            else f"补点  帧 {aux['source_frame']}  关节 {aux['joint']}"
        )
        text(121, y + 34, msg, color=RED)


def publish(root, data):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    q = data["query"]
    need(
        q in (TRANSITIONS, EXAMPLES)
        and data["mode"] == "synthetic-Verify"
        and data["formal_eligible"] is False
        and data["schema"] == f"atsr.presentation.{q}.v1",
        "仅接受本版合成检测明细",
    )
    if q == EXAMPLES:
        from .presentation_detection_examples import choose, GROUPS, rank

        need(
            fp(data["rule"]) == RULE and data["threshold"] == data["rule"]["threshold"],
            "选例规则不符",
        )
        winners = {
            kind: choose(kind, data["candidates"][kind], data["threshold"]) for kind in GROUPS
        }
        verify(data, "案例明细", selection=winners)
        kinds = [k for k, v in winners.items() if v["chosen"] is not None]
        for k, item in zip(kinds, data["examples"], strict=True):
            choice = winners[k]["chosen"]
            need(item["kind"] == k and item["member"]["token"] == choice["token"], "入选片段错误")
            s, j, t = choice["key"][2:5]
            verify(item["case"], k, person=s, joint=j, frame=t)
            aux = item["auxiliary"]
            ordered = rank(aux["fills"], t)
            verify(aux, k, eligible=ordered, selected=ordered[0] if ordered else None)
    title = caption(data)
    save(root / "caption.json", title)
    if not title["reference"]:
        return None
    fonts = _fonts()
    h = 149 if q == TRANSITIONS else 15 + 40 * len(data["examples"])
    audit = dict(
        fonts=fonts,
        matplotlib=mpl.__version__,
        width_mm=147,
        height_mm=h,
        texts={},
        scenes=[dict(marks=[])],
        cells=[],
        pairs=[],
        examples=[],
    )
    with mpl.rc_context(
        {
            "font.family": ["Arial", "SimHei"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "atsr.d1",
        }
    ):
        fig = Figure(figsize=(147 / 25.4, h / 25.4), dpi=160)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 147), ylim=(h, 0))
        ax.axis("off")

        def text(x, y, label, align="center", size=8.5, color=INK):
            gid = "reading-" + str(len(audit["texts"]))
            audit["texts"][gid] = label
            ax.text(x, y, label, va="center", ha=align, color=color, fontsize=size, gid=gid)

        def mark(x, y, shape, color, size=4):
            marks = audit["scenes"][0]["marks"]
            gid = "point-" + str(len(marks))
            marks.append(dict(id=gid, xy_mm=[x, y], shape=shape))
            ax.plot(
                x, y, marker=shape, ms=size, mew=0.4, mec="white", c=color, ls="", gid=gid, zorder=6
            )

        def box(x, y, w, height, color, border=True):
            ax.add_patch(
                Rectangle(
                    (x, y),
                    w,
                    height,
                    fc=color,
                    ec="white" if border else color,
                    lw=0.65 if border else 0,
                    zorder=0,
                )
            )

        draw = draw_stats if q == TRANSITIONS else draw_examples
        draw(ax, text, mark, box, audit, data)
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        fig.savefig(root / "figure.pdf", metadata={"CreationDate": None})
        fig.savefig(root / "preview.png", dpi=180)
    check_svg(root / "figure.svg", audit)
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
