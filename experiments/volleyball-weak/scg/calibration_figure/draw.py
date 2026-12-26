"""WS-41 验证集 SCG 双门槛和规则内排序，仅使用当批四张统计表。"""

import csv
import json
import os
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

from utils.io import need, sha

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "experiments/volleyball-weak/results/ws-scg-20261227"
STYLE = ROOT / "docs/画图约定/AT-SR_图表制作清单与绘图模板/examples"
NAME = "ws41-scg-calibration"
AMP = {"1L": (3, 7), "2L": (4, 5, 6)}
POLICIES = ("F1", "F2")
ANCHOR = 0.18359375
FILES = ("ranking", "conditions", "shortlist", "leave_video_out")


def index(name, *keys):
    result = {}
    with (RUN / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys) if len(keys) > 1 else row[keys[0]]
            need(key not in result, f"Duplicate {key} in {name}")
            result[key] = row
    return result


def check(row, key, value):
    need(abs(float(row[key]) - value) <= 1e-10, f"{row['arm']} {key} mismatch")


def validate(group):
    """每次留一均重新计算基准收益、两项门槛和规则内名次。"""
    base = group["G0"]
    need(len(group) == 105, "Incomplete candidate set")
    for row in group.values():
        for amp in AMP:
            orig = float(base["input_" + amp])
            gain = orig - float(base["nme_" + amp])
            need(gain >= 0.05, "Unexpected reference gain regime")
            limit = orig - 0.95 * gain
            actual = float(row["nme_" + amp])
            check(row, "limit_" + amp, limit)
            check(row, "retained_" + amp, (orig - actual) / gain)
            check(row, "pass_" + amp, int(actual <= limit))
        check(row, "pass_both", int(row["pass_1L"]) * int(row["pass_2L"]))
    for policy in POLICIES:
        valid = [
            r
            for r in group.values()
            if r["policy"] == policy
            and float(r["threshold"]) >= 0
            and r["pass_both"] == "1"
        ]
        valid.sort(
            key=lambda r: tuple(
                float(r[k])
                for k in ("umr", "harmful", "nme_off", "bg_move_Lref", "threshold")
            )
        )
        expected = {r["arm"]: str(i) for i, r in enumerate(valid, 1)}
        for r in group.values():
            if r["policy"] == policy:
                need(
                    r["rank"] == expected.get(r["arm"], ""),
                    f"Incorrect ranking {r['arm']}",
                )


def recompute():
    full = index("ranking", "arm")
    cond = index("conditions", "arm", "condition")
    short = index("shortlist", "arm")
    loo = index("leave_video_out", "excluded_video", "arm")
    videos = sorted({int(v) for v, _ in loo})
    need(
        len(cond) == 840 and len(loo) == 840 and len(videos) == 8 and len(short) == 7,
        "Source grid",
    )
    validate(full)
    for vid in map(str, videos):
        subset = {a: loo[vid, a] for a in full}
        need(
            all(
                (r["threshold"], r["policy"])
                == (full[a]["threshold"], full[a]["policy"])
                for a, r in subset.items()
            ),
            "Mismatched leave-one-out grid",
        )
        validate(subset)
    curves = {policy: [] for policy in POLICIES}
    for arm, r in full.items():
        parts = [cond[arm, f"C{i}"] for i in range(8)]
        need(
            [int(q["draws"]) for q in parts] == [1] + [3] * 7
            and all(
                q["policy"] == r["policy"] and q["threshold"] == r["threshold"]
                for q in parts
            )
            and all((p["nme_off"] == "") == (i < 3) for i, p in enumerate(parts)),
            "Mismatched conditions",
        )
        for amp, ids in AMP.items():
            check(r, "nme_" + amp, fmean(float(parts[i]["nme_off"]) for i in ids))
        check(r, "umr", fmean(float(p["umr"]) for p in parts))
        check(r, "nme_off", fmean(float(p["nme_off"]) for p in parts[3:]))
        check(
            r,
            "harmful",
            round(sum(float(p["harmful"]) * int(p["draws"]) for p in parts)),
        )
        if r["policy"] in POLICIES and float(r["threshold"]) >= 0:
            curves[r["policy"]].append(r)
    for policy in POLICIES:
        curve = curves[policy]
        curve.sort(key=lambda r: float(r["threshold"]))
        need(
            len(curve) == 49
            and min(curve, key=lambda r: float(r["nme_off"]))["threshold"] == "0.0",
            "Check nonnegative grid and minimum",
        )
        top = next(r for r in curve if r["rank"] == "1")
        after = curve[curve.index(top) + 1]
        need(
            after["pass_1L"] == "0" and after["pass_2L"] == "1",
            "Review limiting criterion",
        )
    need(
        len(set(r["threshold"] for r in curves["F1"])) == 49
        and [r["threshold"] for r in curves["F1"]]
        == [r["threshold"] for r in curves["F2"]],
        "Unmatched grids",
    )
    focus = []
    for policy in POLICIES:
        for r in curves[policy]:
            if float(r["threshold"]) not in (0, ANCHOR) and r["rank"] != "1":
                continue
            arm = r["arm"]
            need(all(short[arm][k] == v for k, v in r.items()), "Shortlist differs")
            s = [loo[str(v), arm] for v in videos]
            passed = sum(int(x["pass_both"]) for x in s)
            first = sum(x["rank"] == "1" for x in s)
            check(short[arm], "leave_one_pass", passed)
            check(short[arm], "leave_one_first", first)
            fails = [v for v, x in zip(videos, s, strict=True) if x["pass_both"] == "0"]
            if r["rank"] == "1":
                need(
                    fails == [2, 40] and all(x["pass_2L"] == "1" for x in s),
                    "Changed leave-one-out finding",
                )
            focus.append(
                dict(
                    policy=policy,
                    role="首位"
                    if r["rank"] == "1"
                    else "迁移"
                    if float(r["threshold"]) == ANCHOR
                    else "零阈值",
                    threshold=r["threshold"].removesuffix(".0"),
                    nme_1L=f"{float(r['nme_1L']):.4f}",
                    nme_2L=f"{float(r['nme_2L']):.4f}",
                    umr_pct=f"{float(r['umr']) * 100:.4f}",
                    passed=f"{passed}/8",
                    first=f"{first}/8",
                )
            )
    need(len(focus) == 6, "Missing focus rows")
    return curves, focus


def draw(dst, curves, focus):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    sys.path.insert(0, str(STYLE))
    import atsr_style as style

    os.environ.setdefault(
        "ATSR_FONT_DIR", str(ROOT.parents[2] / "本科毕业论文模板（主修）latex模板")
    )
    style.install(strict=True)
    ink = "#172A3B"
    mpl.rcParams.update(
        {
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.edgecolor": ink,
            "svg.hashsalt": NAME,
        }
    )
    height = 169
    fig = plt.figure(figsize=style.size(height))

    def text(x, y, label, sz=8, bold=False, **kwargs):
        fig.text(
            x,
            1 - y / height,
            label,
            size=sz,
            weight="bold" if bold else "normal",
            va="center",
            **kwargs,
        )

    colors = {"F1": style.PAD_A, "F2": style.PAD_B}
    lines = {"F1": "-", "F2": (0, (4, 2))}
    markers = {
        "F1": dict(marker="o", ms=5.5, mfc="white", mew=1.1),
        "F2": dict(marker="s", ms=4.5, mfc=style.PAD_B, mew=0.55),
    }
    handles = [
        Line2D([], [], label=label, ls=lines[p], lw=1.15, color=colors[p], **markers[p])
        for p, label in zip(
            POLICIES, ("F1  直接接受有效候选", "F2  保留输入观测"), strict=True
        )
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0, 1 - 4.2 / height),
        ncol=2,
        columnspacing=1.5,
        handlelength=2.7,
    )
    text(0.987, 4.2, "点标记各规则内首位", ha="right")
    specs = [
        ("a", "1L 偏移修复误差", "nme_1L", 16, (0.30, 1.055), [0.4, 0.6, 0.8, 1]),
        ("b", "2L 偏移修复误差", "nme_2L", 48, (0.26, 1.45), [0.4, 0.7, 1, 1.3]),
        (
            "c",
            "全窗未扰动点修改率 UMR (%)",
            "umr",
            80,
            (-0.003, 0.064),
            [0, 0.02, 0.04, 0.06],
        ),
    ]
    for letter, title, field, top, lim, yticks in specs:
        text(0.008, top - 4, f"({letter})", 11, True)
        text(0.062, top - 4, title, 9, True)
        if letter != "c":
            text(0.27, top - 4, "NME", 9, True)
            text(0.32, top - 3, "off")
        ax = fig.add_axes([0.085, 1 - (top + 22) / height, 0.886, 22 / height])
        ax.set_xlim(-0.045, 3.02)
        ax.set_xticks([k / 2 for k in range(7)])
        ax.tick_params(length=2.5, pad=2.5, labelbottom=letter == "c")
        ax.set_ylim(*lim)
        ax.set_yticks(yticks)
        ax.axvline(ANCHOR, color="#718293", lw=0.8, ls=(0, (1, 1.7)), zorder=1)
        if letter != "c":
            upper = float(curves["F1"][0]["limit_" + field[-2:]])
            ax.axhline(upper, color="#4A5D6F", lw=0.8, ls=(0, (6, 2, 1, 2)), zorder=1)
            text(0.987, top - 4, f"误差上限  {upper:.4f}", ha="right")
        else:
            text(0.987, top - 4, "原迁移阈值  0.18359375", ha="right")
            ax.set_xlabel("骨长偏差接受阈值", labelpad=4)
        for p, curve in curves.items():
            x = [float(r["threshold"]) for r in curve]
            y = [float(r[field]) * (100 if field == "umr" else 1) for r in curve]
            need(lim[0] < min(y) <= max(y) < lim[1], "Axis bounds")
            ax.plot(x, y, ls=lines[p], color=colors[p], lw=1.15)
            idx = next(i for i, r in enumerate(curve) if r["rank"] == "1")
            ax.plot(x[idx], y[idx], color=colors[p], zorder=4, **markers[p])
    text(0.008, 118, "(d)", 11, True)
    text(0.062, 118, "双门槛内按未扰动点修改率优先排序", 9, True)
    text(0.987, 118, "逐一排除验证视频复核", ha="right")

    def rule(mm, lw):
        fig.add_artist(
            Line2D(
                [0.01, 0.99],
                [1 - mm / height] * 2,
                color=ink,
                linewidth=lw,
                transform=fig.transFigure,
            )
        )

    rule(121.5, 0.8)
    columns = [0.053, 0.156, 0.295, 0.452, 0.571, 0.684, 0.81, 0.933]
    for x, k in zip(
        columns,
        (
            "方案",
            "档位",
            "阈值",
            "1L 误差",
            "2L 误差",
            "UMR (%)",
            "留一通过",
            "留一首位",
        ),
        strict=True,
    ):
        text(x, 125, k, 8, True, ha="center")
    rule(128.5, 0.45)
    for i, row in enumerate(focus):
        y = 131.9 + i * 6
        main = row["role"] == "首位"
        if main:
            fig.add_artist(
                Rectangle(
                    (0.01, 1 - (y + 2.9) / height),
                    0.98,
                    5.8 / height,
                    facecolor="#EDF2F7",
                    lw=0,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        for x, value in zip(columns, row.values(), strict=True):
            text(x, y, value, 8, main, ha="center")
    rule(165.5, 0.8)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    need(min(box.x0, box.y0, w - box.x1, h - box.y1) >= 0, "Figure bounds")
    for ext, meta in (
        ("pdf", {"CreationDate": None}),
        ("svg", {"Date": None}),
        ("png", {}),
    ):
        fig.savefig(dst / f"{NAME}.{ext}", dpi=450, metadata=meta)
    plt.close(fig)
    return mpl.__version__


def main():
    inputs = [
        *(RUN / f"{k}.csv" for k in FILES),
        Path(__file__),
        STYLE / "atsr_style.py",
    ]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    curves, focus = recompute()
    dst = RUN / "calibration_figure"
    need(dst.resolve() == dst, "Unexpected output link")
    dst.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dst) as temp:
        scratch = Path(temp)
        os.environ["MPLCONFIGDIR"] = str(scratch / "cache")
        version = draw(scratch, curves, focus)
        with (scratch / "readings.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, focus[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(focus)
        files = [p for p in scratch.iterdir() if p.is_file()]
        need(all(sha(ROOT / k) == s for k, s in hashes.items()), "Changed inputs")
        proof = dict(
            inputs=hashes,
            outputs={f.name: sha(f) for f in files},
            matplotlib=version,
            split="validation",
            plotted_grid_per_policy=49,
            ranking_rows=105,
            condition_rows=840,
            loo_rows=840,
            shortlist_displayed=6,
            checks="Recomputed condition means, 95% gain limits and within-policy rankings, including all eight leave-one-video-out rankings. No new threshold selected.",
        )
        record = scratch / "verification.json"
        record.write_text(
            json.dumps(proof, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        )
        for file in [*files, record]:
            file.replace(dst / file.name)


if __name__ == "__main__":
    main()
