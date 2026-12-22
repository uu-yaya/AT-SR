"""D13(a/b)、D14 原生三线表。每个通道组的读数再从逐轮分母回读。"""

from statistics import mean, stdev

from utils.io import need, read, save
from .presentation_residual_evidence import BIAS, COUNTS, POINTS, LABELS

NAMES = dict(
    zip(
        LABELS,
        (
            "绝对位置",
            "相对位置",
            "相邻帧关节差分",
            "隔帧关节差分",
            "骨向量",
            "骨方向角",
            "相邻帧骨向量差分",
            "隔帧骨向量差分",
        ),
        strict=True,
    )
)
TITLE = {
    POINTS: ("剩余缺失点及涉及的片段", "Residual missing points and affected clips"),
    COUNTS: (
        "依赖剩余缺失点的特征分量及实际变化",
        "Feature dependencies on missing points and changes after RMFM",
    ),
    BIAS: (
        "剩余缺失特征屏蔽前后的通道组平均绝对误差",
        "Mean absolute error by channel group before and after RMFM",
    ),
}
NOTES = {
    POINTS: (
        "点数逐轮去重后累计。涉及片段数逐轮去重，占比以当轮全部片段为分母。",
        "Point counts accumulate across draws. The share divides distinct affected clips by all clips in each draw.",
    ),
    COUNTS: (
        "前三项分量数逐轮去重后累计。依赖占比按每轮依赖分量数除以有定义分量数计算。V、M 排除末两帧固定填零位置。",
        "Counts accumulate across draws. Each share divides dependent by defined components in that draw. The last two fixed frames of V and M are excluded.",
    ),
    BIAS: (
        "可评价数逐轮累计。两种方案在同一组可评价分量上计算平均绝对误差（MAE），保留数值未变者。差值为开启减关闭。",
        "Counts accumulate across draws. Both MAEs use the same eligible components, including unchanged values. Differences are masking on minus off.",
    ),
}
WIDTHS = {
    POINTS: (21, 24, 34, 33, 35),
    COUNTS: (10, 7, 30, 20, 20, 20, 40),
    BIAS: (10, 7, 28, 9, 15, 25, 25, 28),
}
HEADERS = {
    POINTS: [r"条件 & 剩余缺失点 & 未恢复人工缺失点 & 涉及片段数 & 占比（\%） \\"],
    COUNTS: [r"条件 & 路 & 通道组 & 有定义 & 依赖 & 变化 & 依赖占比（\%） \\"],
    BIAS: [
        r"条件 & 路 & 通道组 & 单位 & 可评价数 & \multicolumn{2}{c}{MAE} & 差值 \\*",
        r" & & & & & 关闭 & 开启 & 开启减关闭 \\",
    ],
}


def caption(data):
    q = data["query"]
    zh, en = TITLE[q]
    first, second = NOTES[q]
    n = data["rounds"][0]["clips"]
    first = f"每轮 {n:,} 个合成片段。" + first
    second = f"Each draw includes {n:,} synthetic clips. " + second
    if q == BIAS:
        omitted = [c for c in ("C2", "C6") if c in data["excluded"]]
        if omitted:
            first += "、".join(omitted) + " 各轮均无可评价分量，故未列出。"
            second += " No eligible components in any draw for " + " and ".join(omitted) + "."
    else:
        first += "C0 仅一次，其余条件三轮。"
        second += " C0 is observed once, other conditions three times."
    first += "多轮结果以有效轮均值和样本标准差表示，单轮只列原值，无定义记为“—”。"
    second += " Multiple valid draws show mean and sample standard deviation. A single draw shows its value. A dash marks an undefined result."
    return dict(
        zh=zh + "（合成演示）",
        en=en + " (synthetic demonstration)",
        note=first,
        note_en=second,
        reference="表~\\ref{tab:" + q + "} 列出" + zh + "。",
    )


def number(stats, digits, signed=False, scale=1):
    if stats["mean"] is None:
        return "—"
    avg = stats["mean"] * scale
    value = f"{abs(avg):.{digits}f}"
    if signed and float(value):
        value = ("+" if avg > 0 else "−") + value
    return value if stats["sd"] is None else f"{value} ± {stats['sd'] * scale:.{digits}f}"


def cells(data, c, name):
    g = data["table"][c]
    if name is None:
        return [
            str(g["remaining"]),
            str(g["artificial_remaining"]),
            number(g["affected"], 1),
            number(g["ratio"], 2, scale=100),
        ]
    item = g[name]
    if data["query"] == COUNTS:
        return [str(item[k]) for k in ("defined", "dependent", "changed")] + [
            number(item["ratio"], 2, scale=100)
        ]
    return [
        str(item["count"]),
        number(item["mae_pre"], 3),
        number(item["mae_post"], 3),
        number(item["delta"], 3, True),
    ]


def columns(widths):
    need(sum(widths) == 147, "三线表总宽异常")
    return "".join(
        (
            ">{\\raggedright\\arraybackslash}"
            if i < 3 and len(widths) > 5 or i == 0
            else ">{\\raggedleft\\arraybackslash}"
        )
        + "p{"
        + str(w)
        + "mm}"
        for i, w in enumerate(widths)
    )


def labels(c, name, q):
    if name is None:
        return [c]
    pieces = [c, name[0], NAMES[name]]
    if q == BIAS:
        pieces.append("rad" if name == "B_angle" else "px")
    return pieces


def render(data, title):
    q = data["query"]
    header = [r"\toprule", *HEADERS[q], r"\midrule"]
    caption = r"\caption{" + title["zh"] + r"}\label{tab:" + q + r"}\\"
    en = r"\caption*{Table~\thetable\quad " + title["en"] + r"}\\"
    lines = [
        title["reference"],
        r"\begingroup\zihao{-5}\rmfamily\songti",
        r"\setlength{\LTcapwidth}{147mm}",
        r"\setlength{\tabcolsep}{0pt}",
        r"\setlength{\LTleft}{0pt plus 1fil}\setlength{\LTright}{0pt plus 1fil}",
        r"\renewcommand{\arraystretch}{1.35}",
        r"\begin{longtable}{" + columns(WIDTHS[q]) + "}",
        caption,
        en,
        *header,
        r"\endfirsthead",
        r"\caption[]{" + title["zh"] + r"（续）}\\",
        *header,
        r"\endhead",
        r"\midrule",
        r"\multicolumn{" + str(len(WIDTHS[q])) + r"}{r}{续下页}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\multicolumn{" + str(len(WIDTHS[q])) + r"}{p{147mm}}{注　" + title["note"] + r"}\\",
        r"\endlastfoot",
    ]
    names = LABELS if q != POINTS else [None]
    for i, c in enumerate(data["order"]):
        for name in names:
            end = (
                r" \\"
                if name == LABELS[-1] or (name is None and i == len(data["order"]) - 1)
                else r" \\*"
            )
            lines.append(" & ".join(labels(c, name, q) + cells(data, c, name)) + end)
    return "\n".join([*lines, r"\end{longtable}", r"\endgroup", ""])


def readings(q, rounds, name):
    if q == POINTS:
        return [
            [r["remaining"] for r in rounds],
            [r["artificial_remaining"] for r in rounds],
            [len(r["affected_members"]) for r in rounds],
            [100 * len(r["affected_members"]) / r["clips"] for r in rounds],
        ]
    groups = [r["groups"][name] for r in rounds]
    if q == COUNTS:
        return [[x[k] for x in groups] for k in ("defined", "dependent", "changed")] + [
            [100 * x["dependent"] / x["defined"] if x["defined"] else None for x in groups]
        ]
    a, b = (
        [x[k] / x["count"] if x["count"] else None for x in groups] for k in ("sum_pre", "sum_post")
    )
    return [
        [x["count"] for x in groups],
        a,
        b,
        [y - x if x is not None else None for x, y in zip(a, b, strict=True)],
    ]


def check(data, title, tex):
    need(title == caption(data) and tex == render(data, title), "读数、表题或表注版本不符")
    q = data["query"]
    lines = iter(tex.splitlines()[tex.splitlines().index(r"\endlastfoot") + 1 :])
    result = {}
    head = {POINTS: (None, None, 1, 2), COUNTS: (None, None, None, 2), BIAS: (None, 3, 3, 3)}[q]
    for c in data["order"]:
        rounds = [r for r in data["rounds"] if r["condition"] == c]
        for name in LABELS if q != POINTS else [None]:
            row = next(lines, "").rstrip("*").removesuffix(r" \\").split(" & ")
            identity = labels(c, name, q)
            need(row[:-4] == identity, f"{c}/{name} 行或单位错误")
            key = c if name is None else c + "/" + name
            result[key] = []
            for i, (text, values, digits) in enumerate(
                zip(row[-4:], readings(q, rounds, name), head, strict=True)
            ):
                usable = [v for v in values if v is not None]
                if digits is None:
                    expected = str(sum(usable))
                else:
                    expected = number(
                        dict(
                            mean=mean(usable) if usable else None,
                            sd=stdev(usable) if len(usable) > 1 else None,
                        ),
                        digits,
                        q == BIAS and i == 3,
                    )
                need(text == expected, f"{key} 第 {i + 1} 列不符")
                result[key].append(
                    dict(
                        displayed=text,
                        per_draw=values,
                        n=len(usable),
                        aggregation="sum" if digits is None else "mean",
                    )
                )
    need(next(lines) == r"\end{longtable}", "附加数据行")
    return result


def publish(root, data):
    title = caption(data)
    save(root / "caption.json", title)
    path = root / "table.tex"
    path.write_text(render(data, title), encoding="utf-8")
    cells = check(data, read(root / "caption.json"), path.read_text(encoding="utf-8"))
    save(root / "cells.json", cells)
    return sum(len(r) for r in cells.values())
