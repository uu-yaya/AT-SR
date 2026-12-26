"""复核弱监督排球的逐轮记录，绘制相同 PAD 与 SCG 阈值下两种回退方案。"""

import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys
from tempfile import TemporaryDirectory

from utils.io import need, read, sha

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "experiments/volleyball-weak/results/ws-scg-20261227"
STYLE = ROOT / "docs/画图约定/AT-SR_图表制作清单与绘图模板/examples"
NAME = "ws41-scg-fallback"
POLICIES = ("F1", "F2")
LABELS = {"C0": "Clean", "C3": "Off-1L", "C4": "Off-2L"}
PANELS = [
    ("a", "nme_off", "偏移修复躯干归一化平均误差", "1", 4),
    ("b", "umr", "全窗未扰动点修改率 UMR (%)", "%", 4),
    ("c", "background_px_per_1000", "每千个未扰动点的累计修改距离 (px)", "px/1000", 2),
]


def load():
    cfg = read(RUN / "choice.json")
    pad = cfg["pad"]
    need(
        cfg["anchor"] == 0.18359375
        and cfg["span"] == 6
        and cfg["split"] == "validation"
        and cfg["gate"] == "G2/F3"
        and cfg["policies"] == list(POLICIES)
        and not any(cfg[k] for k in ("test", "labels", "auto_freeze"))
        and (pad["arm"], pad["method"], pad["alpha"], pad["threshold"])
        == ("G004", "G", 0.004, 0.8524561386391806),
        "Unexpected SCG design",
    )
    rows, domains, targets = {}, set(), set()
    with (RUN / "branch_rounds.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["sampling"] not in ("clean", "ws_p999"):
                continue
            method, c, d = row["policy"], row["condition"], int(row["draw"])
            key = method, c, d
            need(
                method in POLICIES and c in LABELS and key not in rows, f"Bad row {key}"
            )
            need(
                (row["sampling"], d) == ("clean", 0)
                if c == "C0"
                else row["sampling"] == "ws_p999" and d in (1, 2, 3),
                f"Bad draw {key}",
            )
            version = 0 if c == "C0" else 2 * d - int(c == "C3")
            need(int(row["version"]) == version, f"Wrong version {key}")
            n, bg, m, a, oa = (
                int(row[k])
                for k in (
                    "targets",
                    "background",
                    "modified",
                    "accepted",
                    "offset_accepted",
                )
            )
            dist = float(row["distance"])
            need(
                bg > 0
                and 0 <= oa <= n
                and 0 <= m <= min(a - oa, bg)
                and (n == 0) == (d == 0)
                and dist >= 0,
                f"Invalid counts {key}",
            )
            domains.add(bg + n)
            values = {"umr": m / bg, "background_px_per_1000": 1000 * dist / bg}
            if n:
                targets.add(n)
                # 存储的 delta 是写回点误差增量之和。未写回点仍以注入幅度计入。
                values["nme_off"] = (1 if c == "C3" else 2) + float(row["delta"]) / n
            else:
                need(
                    row["nme_off"] == "" and float(row["delta"]) == 0,
                    "No offset error on Clean",
                )
            for field, value in values.items():
                need(
                    math.isfinite(value)
                    and value >= 0
                    and abs(value - float(row[field])) <= 1e-10,
                    f"Recalculation failed {key} {field}",
                )
            values["umr"] *= 100
            rows[key] = values
    need(
        len(rows) == 14 and domains == {4975288} and targets == {225619},
        "Invalid paired observations",
    )
    return rows


def aggregate(rows):
    points, changes = [], []
    for letter, metric, _, unit, precision in PANELS:
        for c, label in LABELS.items():
            if metric == "nme_off" and c == "C0":
                continue
            draws = [0] if c == "C0" else [1, 2, 3]
            key = dict(
                panel=letter,
                metric=metric,
                sampling="clean" if c == "C0" else "ws_p999",
                condition=c,
                label=label,
                n=len(draws),
            )
            series = [[rows[m, c, d][metric] for d in draws] for m in POLICIES]
            for method, values in zip(POLICIES, series, strict=True):
                avg = fmean(values)
                points.append(
                    dict(
                        **key,
                        policy=method,
                        unit=unit,
                        mean=avg,
                        sd=stdev(values) if len(values) > 1 else None,
                        display=f"{avg:.{precision}f}",
                    )
                )
            delta = [f2 - f1 for f1, f2 in zip(*series, strict=True)]
            changes.append(
                dict(
                    **key,
                    contrast="F2-F1",
                    unit="pp" if metric == "umr" else unit,
                    mean=fmean(delta),
                    sd=stdev(delta) if len(delta) > 1 else None,
                )
            )
    need(len(points) == 16 and len(changes) == 8, "Incomplete figure")
    return points, changes


def render(dst, points):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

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
            "axes.edgecolor": ink,
            "svg.hashsalt": NAME,
        }
    )
    h = 127
    fig = plt.figure(figsize=style.size(h))
    markers = [
        dict(color=style.PAD_A, marker="o", mfc="white", mew=1.1, ms=5.5),
        dict(color=style.PAD_B, marker="s", mfc=style.PAD_B, mew=0.55, ms=4.5),
    ]
    handles = [
        Line2D([], [], ls="none", label=label, **spec)
        for spec, label in zip(
            markers, ("F1  直接接受有效候选", "F2  保留输入观测"), strict=True
        )
    ]
    fig.text(0.008, 1 - 4 / h, "无结构证据时", fontsize=9, va="center")
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.60, 1 - 4 / h),
        ncol=2,
        columnspacing=2.8,
        handletextpad=0.4,
    )
    scale = [
        (0.304, 0.341, [i / 1000 for i in range(305, 341, 5)]),
        (0.009, 0.031, [i / 1000 for i in range(10, 31, 5)]),
        (0, 70, list(range(0, 71, 10))),
    ]
    for (letter, metric, title, _, _), top, (lo, hi, ticks) in zip(
        PANELS, (18, 52, 94), scale, strict=True
    ):
        data = [r for r in points if r["metric"] == metric]
        pairs = list(zip(data[::2], data[1::2], strict=True))
        n = len(pairs)
        height = n * 8
        header = 1 - (top - 5) / h
        fig.text(0.008, header, "(" + letter + ")", va="center", size=11, weight="bold")
        fig.text(0.061, header, title, va="center", size=9, weight="bold")
        if letter == "a":
            fig.text(0.362, header, "NME", size=9, weight="bold", va="center")
            fig.text(0.411, header - 0.007, "off", size=8, va="center")
        for x, name in zip((0.810, 0.939), POLICIES, strict=True):
            fig.text(x, header, name, size=9, weight="bold", ha="center", va="center")
        ax = fig.add_axes([0.108, 1 - (top + height) / h, 0.626, height / h])
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n), [""] * n)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.4, pad=2.5)
        ax.set_xticks(ticks)
        ax.set_xlim(lo, hi)
        for i, (f1, f2) in enumerate(pairs):
            need(f1["condition"] == f2["condition"], "Unpaired")
            y = 1 - (top + (i + 0.5) * 8) / h
            fig.text(0.008, y, f1["label"], va="center", size=8)
            ax.plot(
                [f1["mean"], f2["mean"]], [i, i], lw=0.9, color=style.PAIRED, zorder=2
            )
            for j, p in enumerate((f1, f2)):
                avg, sd = p["mean"], p["sd"]
                need(
                    lo < avg - (sd or 0) <= avg + (sd or 0) < hi, "Check plotting range"
                )
                if sd is not None:
                    ax.errorbar(
                        avg,
                        i,
                        xerr=sd,
                        fmt="none",
                        ecolor=markers[j]["color"],
                        elinewidth=0.8,
                        capsize=2.2,
                        capthick=0.8,
                        zorder=3,
                    )
                ax.plot(avg, i, zorder=4 + j, **markers[j])
                fig.text(
                    (0.810, 0.939)[j], y, p["display"], ha="center", size=8, va="center"
                )
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, height = fig.get_size_inches()
    need(min(box.x0, box.y0, w - box.x1, height - box.y1) >= 0, "Outside figure")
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
        RUN / "choice.json",
        RUN / "branch_rounds.csv",
        Path(__file__),
        STYLE / "atsr_style.py",
    ]
    evidence = {str(f.relative_to(ROOT)): sha(f) for f in inputs}
    rows = load()
    points, changes = aggregate(rows)
    target = RUN / "figure"
    need(target.resolve() == target, "Unexpected alias")
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        scratch = Path(temp)
        os.environ["MPLCONFIGDIR"] = str(scratch / "cache")
        version = render(scratch, points)
        for name, records in (("points", points), ("paired", changes)):
            with (scratch / f"{name}.csv").open(
                "x", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        files = [p for p in scratch.iterdir() if p.is_file()]
        need(all(sha(ROOT / p) == s for p, s in evidence.items()), "Input changed")
        report = dict(
            inputs=evidence,
            outputs={p.name: sha(p) for p in files},
            matplotlib=version,
            rows_checked=len(rows),
            points=len(points),
            contrasts=len(changes),
            sampling=["clean", "ws_p999"],
            split="validation",
            draws={"C0": 1, "C3": 3, "C4": 3},
            scope="Checked pairing by version and draw. Recomputed full-window UMR and distance per thousand and all-target NME from the offset factor and error change.",
            aggregation="Equal-weight mean and sample SD, no SD for clean. Contrasts use paired F2 minus F1 within each draw.",
        )
        rec = scratch / "verification.json"
        rec.write_text(
            json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        )
        for file in [*files, rec]:
            file.replace(target / file.name)


if __name__ == "__main__":
    main()
