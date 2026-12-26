"""WS-41 验证集 SOR 写回对照。仅读取本批协议和逐轮统计，不调用检测和修复。"""

import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys
from tempfile import TemporaryDirectory

import yaml

from utils.io import need, read, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CONFIG = HERE.parent / "protocol.yaml"
RUN = HERE.parents[1] / "results/ws-writeback-20261227"
STYLE = ROOT / "docs/画图约定/AT-SR_图表制作清单与绘图模板/examples"
ARMS = ["G004", "J004", "G005", "J005"]
LABELS = {"C0": "Clean", "C3": "Off-1L", "C4": "Off-2L"}
PANELS = [
    ("a", "nme_off", "偏移修复躯干归一化平均误差", 4),
    ("b", "umr", "全窗未扰动点修改率 UMR (%)", 4),
    ("c", "median_px", "已修改未扰动点的修改距离中位数 (px)", 2),
]
NAME = "ws41-sor-writeback"


def load():
    cfg = yaml.safe_load(CONFIG.read_bytes())
    receipt = read(RUN / "receipt.json")
    audit = read(RUN / "audit.json")
    plan = read(RUN / "protocol.json")
    for name in ("protocol.json", "rounds.csv", "summary.csv", "audit.json"):
        need(receipt["files"][name] == sha(RUN / name), f"Changed {name}")
    need(
        plan["design"] == sha(CONFIG)
        and audit["verified"]
        and audit["rows_checked"] == 76
        and audit["rounds_sha256"] == sha(RUN / "rounds.csv"),
        "Audit or design mismatch",
    )
    need(
        cfg["schema"] == "atsr.ws41.sor.validation.v1"
        and cfg["split"] == "validation"
        and cfg["frames"] == 41
        and cfg["clips"] == 773
        and cfg["videos"] == 8
        and cfg["arms"] == ARMS
        and cfg["changed_above_px"] == 1e-6
        and cfg["target_error"] == "all_offset_points_with_pre_injection_scale"
        and cfg["background"] == "observed_full_window_except_injected_positions"
        and cfg["distances"] == "modified_background_only_px"
        and cfg["aggregation"] == "pooled_per_draw_then_equal_draw_mean_sample_sd"
        and not any(cfg[k] for k in ("test", "auto_select", "formal", "use_labels")),
        "Unexpected validation design",
    )
    rows, versions, domains, targets = {}, {}, set(), {}
    with (RUN / "rounds.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            arm, c, d = row["arm"], row["condition"], int(row["draw"])
            if row["sampling"] not in ("clean", "ws_p999"):
                continue
            key = arm, c, d
            need(arm in ARMS and c in LABELS and key not in rows, f"Invalid key {key}")
            need(
                (row["sampling"], d) == ("clean", 0)
                if c == "C0"
                else (row["sampling"] == "ws_p999" and d in (1, 2, 3)),
                f"Invalid draw {key}",
            )
            version = int(row["version"])
            need(
                0 <= version < len(plan["versions"])
                and plan["versions"][version] == [row["sampling"], c, d]
                and versions.setdefault((c, d), version) == version,
                f"Unpaired versions {key}",
            )
            n, a, tp, acc, bg, changed = (
                int(row[k])
                for k in (
                    "targets",
                    "alarms",
                    "tp",
                    "accepted",
                    "unperturbed",
                    "modified",
                )
            )
            need(
                0 <= tp <= n == targets.setdefault(d, n)
                and tp <= a
                and bg > 0
                and (n == 0) == (d == 0)
                and 0 <= changed <= acc <= a
                and changed <= min(bg, a - tp),
                f"Bad counts {key}",
            )
            domains.add(bg + n)
            need(abs(float(row["umr"]) - changed / bg) <= 1e-12, f"Bad UMR {key}")
            if n:
                need(
                    abs(float(row["nme_off"]) - float(row["after_sum"]) / n) <= 1e-12,
                    f"Bad NME {key}",
                )
            for field, defined in (
                ("nme_off", n),
                ("median_px", changed),
                ("p95_px", changed),
                ("mean_px", changed),
            ):
                value = row[field]
                need(
                    (math.isfinite(float(value)) and float(value) >= 0)
                    if defined
                    else value == "",
                    f"Bad {field} {key}",
                )
            if changed:
                need(
                    1e-6 < float(row["median_px"]) <= float(row["p95_px"]),
                    f"Inconsistent quantiles {key}",
                )
            rows[key] = row
    need(
        len(rows) == 28 and len(set(versions.values())) == 7 and len(domains) == 1,
        "Incomplete grid or changed observation count",
    )
    return rows


def aggregate(rows):
    for letter, field, _, precision in PANELS:
        for c, label in LABELS.items():
            if field == "nme_off" and c == "C0":
                continue
            draws = [0] if c == "C0" else [1, 2, 3]
            for arm in ARMS:
                rr = [rows[arm, c, d] for d in draws]
                values = [
                    100 * int(r["modified"]) / int(r["unperturbed"])
                    if field == "umr"
                    else float(r[field])
                    for r in rr
                    if r[field] != ""
                ]
                need(
                    len(values) == len(draws),
                    f"Review missing draws for {field} {c} {arm}",
                )
                avg = fmean(values)
                yield dict(
                    panel=letter,
                    metric=field,
                    unit={"nme_off": "1", "umr": "%", "median_px": "px"}[field],
                    sampling=rr[0]["sampling"],
                    condition=c,
                    label=label,
                    arm=arm,
                    target_pct=int(arm[1:]) / 10,
                    mean=avg,
                    sd=stdev(values) if len(values) > 1 else None,
                    n=len(values),
                    display=f"{avg:.{precision}f}",
                )


def check_summary(points):
    with (RUN / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["sampling"] in ("clean", "ws_p999")
        ]
    indexed = {(r["arm"], r["sampling"], r["condition"]): r for r in rows}
    need(len(rows) == len(indexed) == 12, "Unpaired summary")
    for p in points:
        r = indexed[p["arm"], p["sampling"], p["condition"]]
        name = p["metric"]
        factor = 100 if name == "umr" else 1
        need(
            int(r[name + "_n"]) == p["n"]
            and abs(float(r[name]) * factor - p["mean"]) <= 1e-12,
            "Summary mismatch",
        )
        sd = r[name + "_sd"]
        need(
            sd == "" if p["sd"] is None else abs(float(sd) * factor - p["sd"]) <= 1e-12,
            "SD mismatch",
        )


def render(dst, points):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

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
            "axes.unicode_minus": False,
        }
    )
    height = 155
    fig = plt.figure(figsize=style.size(height))
    markers = [
        dict(color=style.PAD_A, marker="o", mfc="white", mew=1.1, ms=5.6),
        dict(color=style.PAD_B, marker="s", mfc=style.PAD_B, mew=0.55, ms=3.9),
    ]
    for top, (letter, field, title, _) in zip([10, 54, 110], PANELS, strict=True):
        data = [r for r in points if r["metric"] == field]
        pairs = list(zip(data[::2], data[1::2], strict=True))
        count = len(pairs)
        axis_h = count * 6.1
        ax = fig.add_axes([0.207, 1 - (top + axis_h) / height, 0.536, axis_h / height])
        header = 1 - (top - 5.4) / height
        fig.text(
            0.008, header, "(" + letter + ")", fontsize=11, weight="bold", va="center"
        )
        fig.text(0.061, header, title, fontsize=9, weight="bold", va="center")
        if letter == "a":
            fig.text(0.362, header, "NME", size=9, weight="bold", va="center")
            fig.text(0.411, header - 0.006, "off", size=8, va="center")
        for j, (x, method) in enumerate(((0.795, "全局"), (0.915, "逐关节"))):
            fig.text(x, header, method, size=8.5, va="center")
            ax.plot(
                [x - 0.021],
                [header],
                transform=fig.transFigure,
                clip_on=False,
                **markers[j],
            )
        ax.set_ylim(count - 0.5, -0.5)
        ax.set_yticks(range(count), [""] * count)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.4, pad=2.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.margins(x=0.085)
        for i, (g, j) in enumerate(pairs):
            need(
                g["condition"] == j["condition"] and g["target_pct"] == j["target_pct"],
                "Unpaired row",
            )
            y = 1 - (top + (i + 0.5) * 6.1) / height
            fig.text(0.008, y, g["label"], va="center", size=8)
            fig.text(
                0.19, y, f"{g['target_pct']:.1f}%", ha="right", va="center", size=8
            )
            ax.plot(
                [g["mean"], j["mean"]], [i, i], lw=0.9, color=style.PAIRED, zorder=2
            )
            for k, p in enumerate((g, j)):
                if p["sd"] is not None:
                    ax.errorbar(
                        p["mean"],
                        i,
                        xerr=p["sd"],
                        fmt="none",
                        ecolor=markers[k]["color"],
                        capsize=2,
                        elinewidth=0.8,
                        capthick=0.8,
                        zorder=3,
                    )
                ax.plot(p["mean"], i, zorder=4 + k, **markers[k])
                fig.text(
                    [0.845, 0.976][k], y, p["display"], ha="right", va="center", size=8
                )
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
        CONFIG,
        RUN / "rounds.csv",
        RUN / "summary.csv",
        RUN / "protocol.json",
        RUN / "audit.json",
        RUN / "receipt.json",
        Path(__file__),
        STYLE / "atsr_style.py",
    ]
    evidence = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    rows = load()
    points = list(aggregate(rows))
    need(len(points) == 32, "Missing points")
    check_summary(points)
    target = RUN / "figure"
    need(target.resolve() == target, "Unexpected alias")
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        scratch = Path(temp)
        os.environ["MPLCONFIGDIR"] = str(scratch / "cache")
        version = render(scratch, points)
        with (scratch / "points.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, points[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(points)
        files = [p for p in scratch.iterdir() if p.is_file()]
        need(all(sha(ROOT / p) == s for p, s in evidence.items()), "Input changed")
        report = dict(
            inputs=evidence,
            outputs={p.name: sha(p) for p in files},
            matplotlib=version,
            rows_checked=len(rows),
            plotted_points=len(points),
            sampling=["clean", "ws_p999"],
            split="validation",
            draws={"C0": 1, "C3": 3, "C4": 3},
            background_plus_targets=int(rows["G004", "C0", 0]["unperturbed"]),
            scope="Checked input hashes, version and draw pairing, UMR, NME from sums and 32 summary means and SDs. Medians use independently audited per-draw values.",
            aggregation="Equal-weight mean and sample SD, no SD for clean",
        )
        rec = scratch / "verification.json"
        rec.write_text(
            json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        )
        for file in [*files, rec]:
            file.replace(target / file.name)


if __name__ == "__main__":
    main()
