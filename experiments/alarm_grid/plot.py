"""以验证集锁定的三个文件制作目标报警比例诊断图。只读 validation 汇总与逐轮数据。"""

import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ROOT = HERE.parents[1]
PROJECT = ROOT.parent / "AT-SR"
KIT = PROJECT / "docs/画图约定/AT-SR_图表制作清单与绘图模板"
FONT = Path(os.getenv("ATSR_FONT_DIR", ROOT.parents[2] / "本科毕业论文模板（主修）latex模板"))
NAME = "validation_diagnostics"
WIDTH, HEIGHT = 147, 168
ORIGINAL, N = 50, 773
BP = [10, 20, 35, 50, 60, 70, 80, 90, 100, 150, 200]
CONDITIONS, DRAWS = ["C3", "C4", "C5", "C6", "C7"], [1, 2, 3]
VERSIONS = ["C0"] + [f"{c}-{r}" for c in CONDITIONS for r in DRAWS]
INK, BLUE, PINK, LINE = "#172A3B", "#50588A", "#CF7196", "#2364A3"
PANELS = [
    ("mca", "五种扰动条件的平均 MCA (%) ↑"),
    ("c0", "原始输入 · MCA (%) ↑"),
    ("umr", "原始输入 · UMR (%) ↓"),
    ("recall", "偏移点召回率 (%) ↑"),
    ("f1", "偏移检测 F1 (%) ↑"),
    ("uar", "未扰动点报警率 (%) ↓"),
    ("nme_off", "偏移修复躯干归一化平均误差 ↓"),
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def agree(estimate, source, name):
    require(math.isclose(estimate, float(source), rel_tol=1e-12, abs_tol=1e-12),
            f"{name} 与逐轮复算不一致")


def load():
    selection = json.loads((OUT / "selection.json").read_bytes())
    rule = selection["rule"]
    require(selection["scope"] == "validation only" and rule["split"] == "validation"
            and rule["conditions"] == CONDITIONS and rule["method"] == "AT-SR"
            and rule["draws"] == DRAWS and rule["n"] == N
            and set(selection["arms"]) == set(map(str, BP)), "验证集选择协议不符")

    def records(filename):
        path = OUT / filename
        require(digest(path) == selection["files"][filename], f"文件摘要不符 {filename}")
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    summary = records("validation.csv")
    raw = records("validation_rounds.csv")
    rows = {int(q["bp"]): q for q in summary}
    rounds = {(int(q["bp"]), q["version"]): q for q in raw}
    require(sorted(rows) == BP and len(summary) == len(BP)
            and len(rounds) == len(raw) == len(BP) * len(VERSIONS)
            and set(rounds) == {(bp, v) for bp in BP for v in VERSIONS}, "缺档、缺轮或重复记录")
    require(np.all(np.diff([float(rows[b]["tau"]) for b in BP]) < 0), "标定阈值顺序不符")
    for v in VERSIONS:
        group = [rounds[b, v] for b in BP]
        for key in ("offsets", "untouched", "n"):
            require(len({q[key] for q in group}) == 1, f"{v} 跨档分母变化 {key}")
        for key in ("tp", "untouched_alarms"):
            require(np.all(np.diff([int(q[key]) for q in group]) >= 0), f"{v} 非嵌套报警 {key}")
    by_bp = {}
    rank = {}
    for b in BP:
        row = rows[b]
        agree(float(row["alpha_pct"]), b / 100, "目标报警比例")
        for v in VERSIONS:
            q = rounds[b, v]
            h, n, a, u, ua, correct = (int(q[k]) for k in (
                "tp", "offsets", "alarms", "untouched", "untouched_alarms", "correct"
            ))
            require(0 <= h <= n and 0 <= ua <= u and h + ua == a and u > 0
                    and 0 <= correct <= N == int(q["n"]), f"{b}/{v} 分子分母不符")
            agree(correct / N, q["accuracy"], "MCA")
            agree(ua / u, q["uar"], "UAR")
            if v == "C0":
                require(n == 0 and all(not q[k] for k in ("recall", "precision", "f1", "nme_off")),
                        "原始输入应保留空指标")
                agree(100 * ua / u, row["c0_uar_pct"], "原始输入 UAR")
                continue
            require(n > 0 and a > 0 and 0 <= float(q["nme_off"]) < math.inf, "缺少有效轮")
            agree(h / n, q["recall"], "Rec")
            agree(h / a, q["precision"], "Prec")
            agree(2 * h / (n + a), q["f1"], "F1")
        total = sum(int(rounds[b, v]["correct"]) for v in VERSIONS[1:])
        clean = int(rounds[b, "C0"]["correct"])
        changed, observed = int(row["changed"]), int(row["observed"])
        require(total == int(row["correct"]) and int(row["n"]) == len(CONDITIONS)*3*N
                and clean == int(row["c0_correct"]) and 0 <= changed <= observed == 3147380,
                "MCA 或 UMR 计数不符")
        rank[b] = (total, clean, -Fraction(changed, observed))
        values = dict(c0=[100 * clean / N], umr=[100 * changed / observed])
        agree(values["c0"][0], row["c0_mca_pct"], "原始输入 MCA")
        agree(values["umr"][0], row["umr_pct"], "原始输入 UMR")
        for field in ("accuracy", "recall", "precision", "f1", "uar", "nme_off"):
            # 同一轮的五种输入先等权平均，保留三个独立抽样轮次的波动。
            data = np.array([[float(rounds[b, f"{c}-{r}"][field]) for c in CONDITIONS]
                             for r in DRAWS])
            scale = 1 if field == "nme_off" else 100
            if field == "accuracy":
                for c, mean in zip(CONDITIONS, data.mean(axis=0), strict=True):
                    agree(100 * mean, row[c + "_pct"], c + " MCA")
                agree(100 * data.mean(), row["mca_pct"], "五条件 MCA")
            else:
                agree(data.mean(), row[field], field)
            values["mca" if field == "accuracy" else field] = (scale * data.mean(axis=1)).tolist()
        by_bp[b] = values
    best = max(rank.values())
    winners = sorted((b for b in BP if rank[b] == best), key=lambda b: (abs(b - ORIGINAL), b))
    require(winners == selection["tied_bp"] and winners[0] == selection["selected_bp"]
            and float(rows[winners[0]]["tau"]) == selection["selected_tau"], "选档复算不符")
    for b in BP:
        agree(100*(rank[b][0] - rank[ORIGINAL][0]) / (15*N), rows[b]["vs_base_pp"], "MCA 差值")
    return selection, by_bp


def style():
    for name in ("SimHei.ttf", "SimHei-Bold.ttf"):
        fm.fontManager.addfont(str(FONT / name))
    fonts = {}
    for family in ("SimHei", "Arial"):
        for weight in ("normal", "bold"):
            font = fm.FontProperties(family=family, weight=weight)
            fonts[family + "-" + weight] = fm.findfont(font, fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": ["Arial", "SimHei"], "font.size": 8, "axes.linewidth": .65,
        "text.color": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": NAME,
        "savefig.bbox": None, "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return fonts


def limits(ax, field, mean, sd):
    lo, hi = (mean - sd).min(), (mean + sd).max()
    floor = {"mca": .25, "c0": .25, "nme_off": .01}.get(field, .025)
    pad = max((hi - lo) * .12, floor)
    a, b = (max(0., lo - pad) if lo >= 0 else lo - pad), hi + pad
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(a, b)
    ticks = ticks[(ticks >= a - 1e-10) & (ticks <= b + 1e-10)]
    decimals = next(n for n in range(7) if np.allclose(ticks.round(n), ticks, rtol=0, atol=1e-8))
    ax.set_yticks(ticks, [f"{v:.{decimals}f}" for v in ticks])
    ax.set_ylim(a, b)
    ax.yaxis.grid(True, color="#DCE2E9", linewidth=.4)


def draw(samples, choice):
    fonts = style()
    fig = plt.figure(figsize=(WIDTH/25.4, HEIGHT/25.4), dpi=200)
    fig.set_label("AT-SR validation")
    x = np.asarray(BP) / 100
    first, selected = BP.index(ORIGINAL), BP.index(choice)
    statistics = {}
    labels = []

    def label(x_mm, y_mm, text, size=9, *, right=False, bold=False, color=INK):
        labels.append(fig.text(x_mm/WIDTH, 1-y_mm/HEIGHT, text, va="center",
                               ha="right" if right else "left", fontsize=size, color=color,
                               weight="bold" if bold else "normal"))

    def handle(marker, color, face, name, line):
        return Line2D([], [], marker=marker, markersize=5, markerfacecolor=face,
                      markeredgecolor=color, color=color, lw=.8, ls=line, label=name)

    handles = [
        handle("o", BLUE, "white", "原档 0.5%", (0, (4, 2.2))),
        handle("s", "#A43E68", PINK, f"验证集所选档 {choice/100:g}%", (0, (1, 2))),
        handle("o", LINE, LINE, "其余档位", "-"),
    ]
    lg = fig.legend(handles=handles, ncol=3, loc="center left", bbox_to_anchor=(.01, 1-4.1/HEIGHT),
                    borderaxespad=0, frameon=False, fontsize=8.5, columnspacing=1.6,
                    handlelength=2, handletextpad=.5)
    labels.extend(lg.get_texts())
    label(145, 4.1, "差值 = 所选档 − 原档", 8.5, right=True)
    for num, (key, title) in enumerate(PANELS):
        paired = np.asarray([samples[b][key] for b in BP])
        mean = paired.mean(axis=1)
        sd = paired.std(axis=1, ddof=1) if paired.shape[1] == 3 else np.zeros_like(mean)
        delta = paired[selected] - paired[first]
        statistics[key] = dict(
            mean=mean.tolist(), sample_sd=sd.tolist() if paired.shape[1] == 3 else None,
            paired_difference=float(delta.mean()),
            paired_sd=float(delta.std(ddof=1)) if len(delta) > 1 else None,
        )
        top = 12 if num == 0 else 57 + 34 * ((num-1)//2)
        left = 1.5 if num == 0 or num % 2 else 77.5
        right = 144.5 if num == 0 or not num % 2 else 68.5
        height = 29 if num == 0 else 23.7
        start = left + 10.7
        ident = chr(ord("a") + num)
        label(left, top, f"({ident})", 11, bold=True)
        label(left + 7.4, top, title, bold=True)
        digits = 4 if key == "nme_off" else 2 if key in ("recall", "f1") else 3
        change = f"{delta.mean():+.{digits}f}".replace("-", "−")
        if round(float(delta.mean()), digits) == 0:
            change = f"{0:.{digits}f}"
        if key != "nme_off":
            change += " pp"
        if num == 0:
            change = f"{mean[first]:.3f}%  →  {mean[selected]:.3f}%       " + change
        label(right, top, change, 8.5, right=True, bold=True, color="#374F6B")
        ax = fig.add_axes([start/WIDTH, 1-(top+5+height)/HEIGHT, (right-start)/WIDTH, height/HEIGHT])
        ax.set_gid("panel-" + ident)
        ax.set_xscale("log")
        ax.set_xlim(.091, 2.18)
        ticks = x if num == 0 else [.1, .2, .5, 1., 2.]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(pad=2, labelbottom=(num == 0 or num >= 5))
        limits(ax, key, mean, sd)
        ax.axvline(x[first], color=BLUE, lw=.8, ls=(0, (4, 2.2)), zorder=1)
        ax.axvline(x[selected], color="#A43E68", lw=.85, ls=(0, (1, 2)), zorder=1)
        if paired.shape[1] == 3:
            ax.errorbar(x, mean, yerr=sd, fmt="none", capsize=1.7, capthick=.8,
                        elinewidth=.8, ecolor="#6F869C", zorder=2)
        ax.plot(x, mean, ls="-", lw=1.1, marker="o", ms=3.9, mec="white", mew=.45,
                color=LINE, clip_on=False, zorder=3)
        ax.plot(x[first], mean[first], "o", mfc="white", mec=BLUE, mew=1.2,
                ms=7.6 if first == selected else 5.7, zorder=4, clip_on=False)
        ax.plot(x[selected], mean[selected], "s", mfc=PINK, mec="#A43E68", mew=.8,
                ms=4.1 if first == selected else 5.0, zorder=5, clip_on=False)
        labels.extend(ax.get_xticklabels() + ax.get_yticklabels())
    labels.append(fig.text(.5, 1-164/HEIGHT, "PAD 目标报警比例 (%) · 对数刻度",
                           ha="center", va="center", fontsize=9))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in labels if t.get_visible()]
    clashes = [(a, b) for i, (a, u) in enumerate(boxes) for b, v in boxes[:i] if u.overlaps(v)]
    require(not clashes, f"文字重叠 {clashes}")
    require(all(fig.bbox.contains(*pt) for _, box in boxes for pt in box.get_points()),
            "文字超出版面")
    return fig, dict(fonts=fonts, labels=len(boxes), intersections=clashes, panels=statistics)


def caption(selection):
    selected = selection["selected_bp"]
    levels = selection["tied_bp"]
    targets = ", ".join(f"{b/100:g}%" for b in levels)
    tie_zh = tie_en = ""
    if len(levels) > 1:
        tie_zh = f"三项指标下并列的目标报警比例为 {targets}。图中按预设规则标出 {selected/100:g}%。"
        tie_en = (f"Targets {targets} tie on all three criteria. The prespecified display rule "
                  f"marks {selected/100:g}%.")
    return f"""## 中文题注

**PAD 目标报警比例对 AT-SR 验证集表现的影响。** 在 Volleyball 验证集的 8 个视频、773 个片段上，仅调整训练集标定用的目标报警比例。含球 MP-GCN 固定使用第 41 轮权重。空心圆和实心方块分别标出原档 0.5% 与验证集所选档 {selected/100:g}%。{tie_zh}

(a) 五种扰动条件的平均多类准确率（MCA）。(b、c) 原始输入（C0）的 MCA 与全窗未扰动点修改率（UMR），各测一次。(d–g) 五种扰动条件的召回率、检测 F₁、中心区未扰动点报警率和偏移修复躯干归一化平均误差。召回率和修复误差均计入所有人工偏移点。F₁ 为精确率与召回率的调和平均。箭头指示指标改善方向。差值为所选档减原档，比例差用百分点（pp）表示，修复误差无量纲。

五种条件（C3–C7）依次为 Off-1L、Off-2L、Rand + Off-2L、Part-5f + Off-2L 和 Rand + Off-1L。L 表示参考躯干尺度，Rand 表示离散随机缺失，Part-5f 表示连续 5 帧部位缺失。每轮先对五种条件等权平均，点和误差线分别表示三轮均值与样本标准差。所选档按 (a) 最高、(b) 最高、(c) 最低依次确定。

## English caption

**Effect of the PAD target alarm rate on AT-SR validation performance.** The comparison uses 773 clips from eight Volleyball validation videos. Only the target rate used for training-set calibration varies. MP-GCN uses ball trajectories and the same epoch-41 checkpoint throughout. The open circle marks the original 0.5% setting and the filled square marks the validation choice of {selected/100:g}%. {tie_en}

(a) Mean multiclass accuracy (MCA) over five perturbation conditions. (b, c) MCA and the full-window modification rate of unperturbed points (UMR) on the original input (C0), evaluated once. (d–g) Recall, detection F₁, the alarm rate of unperturbed points in the central frames, and mean torso-normalized offset repair error over the five conditions. Recall and repair error include all injected offsets. F₁ is the harmonic mean of precision and recall. Arrows indicate the preferred direction. Differences subtract the original setting from the selected setting. Rate differences are in percentage points (pp). Repair error is dimensionless.

Conditions C3–C7 are Off-1L, Off-2L, Rand + Off-2L, Part-5f + Off-2L and Rand + Off-1L, respectively. L is the reference torso scale. Rand indicates random missing points and Part-5f indicates a missing body part over five consecutive frames. Each draw gives equal weight to the five conditions. Points and error bars show the mean and sample standard deviation of the three draw means. Selection maximizes (a), breaking ties by maximizing (b) and then minimizing (c).
"""


def checks(pdf, svg, text):
    """单图版幅、字体与术语检查。模板试排和实物打印需单独核查。"""
    proof = OUT / "validation_proof"
    proof.mkdir(exist_ok=True)

    def call(*args):
        return subprocess.run([sys.executable, "-B", *args], text=True, capture_output=True)

    preflight = call(KIT / "qa/preflight.py", pdf, svg, "--width", str(WIDTH), "--out", proof)
    require(preflight.returncode in (0, 1), preflight.stderr or preflight.stdout)
    report = json.loads((proof / "report.json").read_bytes())
    fonts = call(PROJECT / ".agents/skills/atsr-figures/scripts/check_fonts.py", pdf)
    require(fonts.returncode in (0, 1), fonts.stderr or fonts.stdout)
    (proof / "fonts.json").write_text(fonts.stdout, encoding="utf-8")
    lint = call(PROJECT / "utils/terminology.py", "lint", "--scope", "formal", text, svg)
    require(lint.returncode == 0 or
            (lint.returncode == 1 and not lint.stderr and "F1：工程代号" in lint.stdout
             and all("F1：工程代号" in s or "待人工核对" in s for s in lint.stdout.splitlines())),
            lint.stderr or lint.stdout)
    return dict(
        preflight=report["status"], fonts=json.loads(fonts.stdout)["status"],
        terminology=lint.stdout.splitlines(),
        terminology_note="图 (e) 的 F1 为精确率与召回率的调和平均，词表扫描同时会标记同名工程代号。",
        remaining="彩色与灰度目检需另行记录。未做论文模板试排或实物打印。",
    )


def main():
    selection, samples = load()
    fig, qa = draw(samples, selection["selected_bp"])
    pdf, png, svg = [OUT / f"{NAME}.{s}" for s in ("pdf", "png", "svg")]
    text = OUT / "validation_caption.md"
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(svg, metadata={"Date": None})
    fig.savefig(png, dpi=450)
    plt.close(fig)
    # Keep text and vector output free of trailing whitespace while preserving all SVG commands.
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n", encoding="utf-8")
    text.write_text("\n".join(line.rstrip() for line in caption(selection).splitlines())+"\n", encoding="utf-8")
    qa.update(
        validation_only=True, method="AT-SR", scope="Volleyball validation",
        levels_bp=BP, selected_bp=selection["selected_bp"], tied_bp=selection["tied_bp"],
        selection_sha256=digest(OUT / "selection.json"), source_files=selection["files"],
        script_sha256=digest(Path(__file__)), python=sys.version, matplotlib=mpl.__version__,
        numpy=np.__version__, output_mm=[WIDTH, HEIGHT], png_dpi=450,
        records=len(VERSIONS)*len(BP), clips_each=N, conditions=CONDITIONS, draws=DRAWS,
        aggregation="各轮先对五条件等权平均，再按三轮等权取均值和样本标准差。C0 单次。",
        unit="除偏移修复误差无量纲外，读数均为百分数，差值为百分点。",
        review=("按片段判对数和逐点计数复算准确率、修改率、召回率、精确率、F1 和报警率。"
                "修复误差从逐轮值复算均值，未从坐标重算。"),
        outputs={p.name: digest(p) for p in (pdf, png, svg, text)},
        checks=checks(pdf, svg, text),
    )
    target = OUT / "validation_qa.json"
    target.write_text(json.dumps(qa, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(pdf, png, svg, text, target, qa["checks"], sep="\n")


if __name__ == "__main__":
    main()
