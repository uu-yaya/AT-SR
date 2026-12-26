"""只读查验共同窗口交付件。从视频分子、分母独立复算轮次汇总、均值及配对差。"""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "results/ws-common20-local-v1"
METRICS = {
    "NME_off": ("sum_off", "targets"),
    "NME_miss": ("sum_miss", "evaluable"),
    "GFR": ("filled", "artificial"),
    "UMR": ("modified", "background"),
    "native_coverage": ("native_filled", "native"),
}
GROUPS = ("same", "changed", "unclear")
for group in GROUPS:
    METRICS[group + "_NME_off"] = (group + "_sum_off", group + "_targets")


def check(value):
    if not value:
        raise ValueError("Common-window audit failed")


def close(text, value):
    check(
        text == ""
        if value is None
        else isclose(float(text), value, rel_tol=1e-12, abs_tol=1e-13)
    )


def table(name, n):
    with (OUT / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        values = list(csv.DictReader(stream))
    check(len(values) == n)
    return values


def key(r):
    return (r["source"], r["condition"], r["method"], r["draw"])


def main():
    rec = json.loads((OUT / "receipt.json").read_text())
    for k, v in rec["files"].items():
        check(sha256((OUT / k).read_bytes()).hexdigest() == v)
    index = table("index", 1337)
    check(len({r["sample_id"] for r in index}) == 1337)
    clips = Counter(r["sample_id"].split("-")[0] for r in index)
    check(len(clips) == 16)
    entries = defaultdict(dict)
    for r in table("videos", 2816):
        check(r["video"] not in entries[key(r)])
        check(int(r["clips"]) == clips[r["video"]])
        entries[key(r)][r["video"]] = r
    check(len(entries) == 176 and all(set(v) == set(clips) for v in entries.values()))
    scores = {}
    for r in table("rounds", 176):
        k = key(r)
        check(k not in scores and k in entries)
        values = list(entries[k].values())
        for field in set(values[0]) - {
            "video",
            "clips",
            "source",
            "condition",
            "draw",
            "method",
        }:
            if values[0][field]:
                close(r[field], sum(float(v[field]) for v in values))
            else:
                check(r[field] == "")
        if k[0] == "WS-20":
            for field in ("targets", "sum_off"):
                close(r[field], sum(float(r[g + "_" + field]) for g in GROUPS))
        scores[k] = {}
        for metric, (num, den) in METRICS.items():
            v = float(r[num]) / int(r[den]) if int(r[den] or 0) else None
            close(r[metric], v)
            scores[k][metric] = v
    for name, n in (("summary", 64), ("paired", 56)):
        seen = set()
        for row in table(name, n):
            src, c = row["source"], row["condition"]
            a, b = row.get("A"), row.get("B", row.get("method"))
            check((src, c, a, b) not in seen)
            seen.add((src, c, a, b))
            draws = ("0",) if c == "C0" else ("1", "2", "3")
            for metric in METRICS:
                series = []
                for d in draws:
                    y = scores[src, c, b, d][metric]
                    x = scores[src, c, a, d][metric] if a else 0
                    if y is not None:
                        series.append(y - x)
                check(int(row[metric + "_n"]) == len(series))
                avg = mean(series) if series else None
                sd = (
                    sqrt(sum((v - avg) ** 2 for v in series) / (len(series) - 1))
                    if len(series) > 1
                    else None
                )
                close(row[metric], avg)
                close(row[metric + "_sd"], sd)
    print("Passed: 1337 pairs, 2816 video rows, 176 draws, 64 summaries, 56 contrasts")


if __name__ == "__main__":
    main()
