"""独立从封存的八类分数和原 Formal 片段绑定复验，不经过补测评分函数。"""

import csv
from pathlib import Path
import numpy as np
from utils.io import read, sha, need
from utils.experiment.grid_entry import publish, WORK as OLD, HERE
from utils.experiment.pad_contract import checked_json

root = Path(__file__).resolve().parent
res = root / "results"
work = root / "workdir"
parent = HERE / "results"


def rows(p):
    with p.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def check(row, **expected):
    for k, v in expected.items():
        need(abs(float(row[k]) - v) < 1e-10, f"{k} mismatch: {row[k]} vs {v}")


def main():
    receipt = read(res / "receipt.json")
    cfg = checked_json(root / "plan.json", receipt["run"]["plan"])
    delivery = checked_json(parent / "delivery.json", cfg["delivery"])
    need(
        all(sha(parent / p) == h for p, h in delivery["files"].items())
        and all(sha(res / p) == h for p, h in receipt["files"].items()),
        "Content drift",
    )
    combined = rows(res / "recognition_rounds.csv")
    old = rows(parent / "recognition_rounds.csv")
    extra = rows(res / "new_rounds.csv")
    need(
        len(combined) == 1551
        and len(old) == 1320
        and len(extra) == 231
        and combined == old + extra,
        "Historical records or coverage",
    )
    seal = checked_json(work / "sealed.json", receipt["seal"])
    data = checked_json(OLD / "bp050/recognition/binding.json", receipt["annotations"])
    labels = np.array(data["labels"])
    vids = np.array(data["keys"])[:, 0]
    need(len(vids) == len(labels) == 1337 and len(np.unique(vids)) == 16, "Roster size")
    levels = cfg["levels_bp"]
    methods = cfg["methods"]
    draws = cfg["draws"]
    hits = {}
    counters = {(int(r["bp"]), int(r["draw"]), r["method"]): r for r in extra}
    need(len(counters) == 231, "Duplicated record")
    for d in draws:
        tokens = [
            r["token"]
            for r in checked_json(
                work / f"input-{d}/sealed.json", receipt["inputs"]["inputs"][str(d)]
            )["records"]
        ]
        for k in levels:
            name = f"bp{k:03d}-{d}"
            group = checked_json(work / name / "seal.json", seal["groups"][name])
            for i, m in enumerate(methods):
                p = checked_json(work / name / f"pred-{i}.json", group["pins"][m])
                need(
                    [row["member"] for row in p["rows"]] == tokens and p["method"] == m,
                    "Order",
                )
                pred = np.array(
                    [max(range(8), key=row["scores"].__getitem__) for row in p["rows"]]
                )
                correct = pred == labels
                hits[k, d, m] = correct
                r = counters[k, d, m]
                need(
                    r["condition"] == "P5-1L" and r["source"] == "part5_1l", "Condition"
                )
                check(r, n=1337, correct=correct.sum())
    cube = {
        (k, m): np.stack([hits[k, d, m] for d in draws])
        for k in levels
        for m in methods
    }
    summary = rows(res / "summary.csv")
    need(
        len({(s["bp"], s["method"]) for s in summary}) == len(summary) == 77,
        "Missing summary",
    )
    for s in summary:
        c = cube[int(s["bp"]), s["method"]]
        cls = np.array([c[:, labels == j].mean() for j in range(8)])
        check(
            s,
            correct=c.sum(),
            n=c.size,
            mca_pct=100 * c.mean(),
            mpca_pct=100 * cls.mean(),
            sd_pp=100 * np.std(c.sum(axis=1) / 1337, ddof=1),
        )
    vl = np.unique(vids)
    rng = np.random.Generator(np.random.PCG64(cfg["bootstrap_video_seed"]))
    freq = np.array(
        [np.bincount(z, minlength=16) for z in rng.integers(16, size=(10000, 16))]
    )
    sizes = np.array([np.count_nonzero(vids == v) for v in vl])
    den = freq @ sizes
    pairs = rows(res / "paired.csv")
    expected = {(k, k, m, "AT-SR") for k in levels for m in methods if m != "AT-SR"} | {
        (50, 150, "AT-SR", "AT-SR")
    }
    need(len(pairs) == len(expected) == 67, "Paired coverage")
    for row in pairs:
        ka, kb, a, b = int(row["a_bp"]), int(row["b_bp"]), row["a"], row["b"]
        expected.remove((ka, kb, a, b))
        left, right = cube[ka, a], cube[kb, b]
        pf = (~left & right).sum()
        nf = (left & ~right).sum()
        by_clip = right.sum(axis=0) - left.sum(axis=0)
        block = np.array([by_clip[vids == v].sum() for v in vl])
        lo, hi = np.percentile(100 * (freq @ block) / (3 * den), [2.5, 97.5])
        check(
            row,
            n=4011,
            PF=pf,
            NF=nf,
            a_correct=left.sum(),
            b_correct=right.sum(),
            a_pct=left.mean() * 100,
            b_pct=right.mean() * 100,
            delta_pp=(pf - nf) * 100 / 4011,
            low_pp=lo,
            high_pp=hi,
            **{
                f"delta_{d}_pp": 100 * (right[d - 1].mean() - left[d - 1].mean())
                for d in draws
            },
        )
    delta = rows(res / "table_C.csv")
    new = next(r for r in delta if r["condition"] == cfg["display"])
    need(
        [r for r in delta if r != new] == rows(parent / "table_C.csv"),
        "Original table C",
    )
    for k in levels:
        check(
            new,
            **{
                f"{k / 100:g}%": 100
                * (cube[k, "AT-SR"].mean() - cube[k, "Naive-Rep"].mean())
            },
        )
    diagnostics = rows(res / "diagnostics.csv")
    need(
        len(diagnostics) == len({(r["bp"], r["draw"]) for r in diagnostics}) == 33,
        "Missing diagnostics",
    )
    for r in diagnostics:
        k, d = int(r["bp"]), int(r["draw"])
        counts = read(work / f"input-{d}/sealed.json")
        n = counts["offsets"]
        bg = 5417560 - counts["missing"] - n
        tp, alarm = int(r["tp"]), int(r["alarms"])
        check(
            r,
            offsets=n,
            missing=counts["missing"],
            unperturbed_full_window=bg,
            recall=tp / n,
            precision=tp / alarm,
            f1=2 * tp / (n + alarm),
            uar=(alarm - tp) / int(r["untouched"]),
            umr=int(r["changed"]) / bg,
            umr_naive=int(r["changed_naive"]) / bg,
        )
    publish(
        res / "audit.json",
        dict(
            receipt=sha(res / "receipt.json"),
            code=sha(__file__),
            original_rows=len(old),
            new_rows=len(extra),
            paired_intervals=len(pairs),
            means=len(summary),
            point_summaries=len(diagnostics),
            argmax_rechecked=len(extra) * len(labels),
            selection=cfg["selection"],
        ),
    )
    print(
        "PASS",
        len(extra),
        "versions",
        len(pairs),
        "contrasts",
        len(diagnostics),
        "diagnostics",
    )


if __name__ == "__main__":
    main()
