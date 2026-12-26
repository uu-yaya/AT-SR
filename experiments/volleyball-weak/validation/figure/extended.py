"""WS-41 PAD 20 档探索性补充曲线。仅依赖验证回执与统计表，不访问样本或检测器。"""

import csv
import json
import os
from pathlib import Path
from statistics import fmean, stdev
import sys
from tempfile import TemporaryDirectory

import yaml

from utils.io import need, read, sha

from draw import check, load_table, CONFIG, GRID, RUN, STYLE, ROOT, PANELS

EXTRA = RUN / "sensitivity"
NAME = "ws41-pad-exploratory"


def points():
    receipt = read(EXTRA / "receipt.json")
    extra = read(EXTRA / "grid.json")
    need(
        receipt["verified"]
        and receipt["exploratory"]
        and not receipt["auto_select"]
        and extra["exploratory"]
        and extra["training"] == "ws-pad-20261226",
        "Expected verified exploratory evidence",
    )
    for f in ("grid.json", "summary.csv", "rounds.csv"):
        need(receipt["files"][f] == sha(EXTRA / f), f"Changed exploratory {f}")
    cfg = yaml.safe_load(CONFIG.read_bytes())
    grid = yaml.safe_load(GRID.read_bytes())
    need(
        cfg["split"] == "validation"
        and cfg["primary"] == "ws_p999"
        and cfg["clips"] == 773
        and cfg["videos"] == 8
        and not cfg["test"]
        and not cfg["auto_select"]
        and grid["window"] == "WS-41"
        and grid["centres_inclusive"] == [2, 38]
        and grid["G"] == [1, 2, 5, *range(10, 21)]
        and grid["J"] == grid["G"][2:],
        "Unexpected validation design",
    )
    scored = read(RUN / "scored.json")
    for file in ("summary.csv", "rounds.csv"):
        need(scored["hashes"][file] == sha(RUN / file), f"Changed {file}")
    keys = ("condition", "method", "alpha")
    summary = load_table("summary.csv", keys)
    rounds = load_table("rounds.csv", (*keys, "draw"))
    need(len(summary) == 78 and len(rounds) == 182, "Missing or extra records")
    added = {(r["method"], r["alpha"]) for r in extra["extra"]}
    need(
        len(added) == len(extra["extra"]) == 14
        and added
        == {
            (m, k / 1000) for m in ("G", "J") for k in range(1, 21) if k not in grid[m]
        },
        "Wrong extension grid",
    )
    for group, name, fields in [
        (summary, "summary.csv", keys),
        (rounds, "rounds.csv", (*keys, "draw")),
    ]:
        rows = load_table(EXTRA / name, fields)
        need(
            rows.keys().isdisjoint(group) and {(r[1], r[2]) for r in rows} == added,
            "Grid conflict",
        )
        group.update(rows)
    need(len(summary) == 120 and len(rounds) == 280, "Incomplete extended grid")
    populations = {}
    for panel, condition, label, metric, _ in PANELS:
        draws = (0,) if condition == "C0" else (1, 2, 3)
        for method in ("G", "J"):
            for k in range(1, 21):
                key = condition, method, k / 1000
                group = summary[key]
                values = []
                for d in draws:
                    r = rounds[*key, str(d)]
                    domain, n, tp, fp, alerts = (
                        int(r[f]) for f in ("domain", "targets", "tp", "fp", "alarms")
                    )
                    need(
                        (domain, n) == populations.setdefault(d, (domain, n))
                        and domain > n >= tp >= 0
                        and 0 <= fp <= domain - n
                        and alerts == tp + fp
                        and (n == 0) == (d == 0),
                        f"Inconsistent counts {key} {d}",
                    )
                    a, b = {
                        "rec": (tp, n),
                        "prec": (tp, alerts),
                        "uar": (fp, domain - n),
                    }[metric]
                    check(r, metric, a / b if b else None)
                    if b:
                        values.append(a / b)
                count = len(values)
                need(
                    int(group["draws"]) == len(draws)
                    and int(group[metric + "_n"]) == count,
                    f"Wrong round count {key}",
                )
                avg = fmean(values) if count else None
                sd = stdev(values) if count > 1 else None
                check(group, metric, avg)
                check(group, metric + "_sd", sd)
                need(
                    count == len(draws),
                    f"Review incomplete point {key} {metric} before plotting",
                )
                yield dict(
                    panel=panel,
                    source="exploratory" if (method, k / 1000) in added else "initial",
                    sampling=group["sampling"],
                    condition=condition,
                    label=label,
                    metric=metric,
                    method=method,
                    target_pct=k / 10,
                    mean_pct=avg * 100,
                    sd_pp=None if sd is None else sd * 100,
                    n=count,
                )


def render(dst, data):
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
            "svg.hashsalt": NAME,
            "text.color": ink,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.labelcolor": ink,
        }
    )
    styles = {
        "G": dict(
            color=style.PAD_A, marker="o", ms=5.5, mfc="white", mew=1.1, ls=(0, (4, 2))
        ),
        "J": dict(
            color=style.PAD_B, marker="s", ms=3.8, mfc=style.PAD_B, mew=0.5, ls="-"
        ),
    }
    fig = plt.figure(figsize=style.size(163))
    handles = [
        Line2D([], [], label=name, lw=1.1, **styles[m])
        for m, name in (("G", "全局阈值 (G)"), ("J", "逐关节阈值 (J)"))
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.0),
        ncol=2,
        columnspacing=3,
        handlelength=3.2,
    )
    for i, (letter, _, label, metric, title) in enumerate(PANELS):
        ax = fig.add_axes([0.239, 0.792 - i * 0.178, 0.752, 0.142])
        ax.set_xlim(0.045, 2.045)
        ticks = [k / 10 for k in range(1, 21)]
        ax.axvspan(0.35, 0.55, color="#EEF2F7", linewidth=0, zorder=0)
        ax.set_xticks(ticks, [f"{x:.1f}" for x in ticks])
        ax.tick_params(axis="both", length=2.4, pad=2.7, labelbottom=i == 4)
        # 1L 召回在低档迅速变化，2L 召回集中在 94%–99%，分面独立标尺。
        lo, hi, step = [
            (0, 100, 25),
            (94, 99, 1),
            (20, 100, 20),
            (60, 100, 10),
            (0, 3, 1),
        ][i]
        pad = (hi - lo) * 0.08
        ax.set_yticks(range(lo, hi + 1, step))
        ax.set_ylim(lo - pad, hi + pad)
        for method in styles:
            series = [p for p in data if p["panel"] == letter and p["method"] == method]
            x = [p["target_pct"] for p in series]
            y = [p["mean_pct"] for p in series]
            need(
                all(
                    lo
                    <= p["mean_pct"] - (p["sd_pp"] or 0)
                    <= p["mean_pct"] + (p["sd_pp"] or 0)
                    <= hi
                    for p in series
                ),
                f"Review axis range for panel {letter}",
            )
            if metric != "uar":
                ax.errorbar(
                    x,
                    y,
                    yerr=[p["sd_pp"] for p in series],
                    fmt="none",
                    ecolor=styles[method]["color"],
                    elinewidth=0.8,
                    capsize=2.2,
                    capthick=0.8,
                    zorder=1,
                )
            ax.plot(x, y, lw=1.1, zorder=2 if method == "G" else 3, **styles[method])
        fig.text(
            0.007, ax.get_position().y1, f"({letter})", va="top", size=11, weight="bold"
        )
        fig.text(
            0.007, ax.get_position().y1 - 0.043, label, va="top", size=9, weight="bold"
        )
        fig.text(0.007, ax.get_position().y1 - 0.074, title, va="top", size=9)
        fig.text(
            0.007,
            ax.get_position().y1 - 0.104,
            f"{metric.capitalize() if i < 4 else 'UAR'} (%)",
            va="top",
            size=9,
        )
    ax.set_xlabel("训练集目标报警比例 (%)", labelpad=6)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    need(min(bounds.x0, bounds.y0, w - bounds.x1, h - bounds.y1) >= 0, "Outside figure")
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
        CONFIG,
        GRID,
        Path(__file__),
        Path(__file__).with_name("draw.py"),
        EXTRA / "receipt.json",
        EXTRA / "grid.json",
        EXTRA / "summary.csv",
        EXTRA / "rounds.csv",
        STYLE / "atsr_style.py",
        RUN / "scored.json",
        RUN / "rounds.csv",
        RUN / "summary.csv",
    ]
    evidence = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    data = list(points())
    need(len(data) == 200, "Incomplete panel set")
    target = EXTRA / "figure"
    need(target.resolve() == target, "Unexpected output alias")
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        scratch = Path(temp)
        os.environ["MPLCONFIGDIR"] = str(scratch / "cache")
        version = render(scratch, data)
        with (scratch / "points.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        need(all(sha(ROOT / p) == val for p, val in evidence.items()), "Input changed")
        files = [f for f in scratch.iterdir() if f.is_file()]
        proof = dict(
            inputs=evidence,
            outputs={f.name: sha(f) for f in files},
            split="validation",
            clips=773,
            videos=8,
            matplotlib=version,
            exclusions=["position_uniform", "fs_p999", "FS-G"],
            exploratory=True,
            original_candidates=26,
            additional_candidates=14,
            rounds_checked=280,
            groups_checked=120,
            plotted_points=len(data),
            error="one sample SD across three draws, Clean once without SD",
            scope="Recomputed plotted aggregates from round counts, tolerance 1e-12",
        )
        record = scratch / "verification.json"
        record.write_text(
            json.dumps(proof, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        )
        for file in [*files, record]:
            file.replace(target / file.name)


if __name__ == "__main__":
    main()
