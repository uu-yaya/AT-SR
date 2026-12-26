"""独立复算 WS-41 正式局部结果的分母、轮次、变化方向和摘要，不打开原始样本。"""

import argparse
import csv
from collections import defaultdict
from math import fsum, isclose, sqrt

import numpy as np

import local_seal as batch
import local_score as score
from utils.io import sha, read, need, verify_files
from utils.experiment.volleyball_weak.roster import roster


def rows(name):
    with (batch.OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def agree(text, value):
    need(
        (
            text == ""
            if value is None
            else isclose(float(text), value, rel_tol=1e-10, abs_tol=1e-11)
        ),
        f"Different value {text} vs {value}",
    )


def summary(values):
    n = len(values)
    avg = fsum(values) / n if n else None
    sd = sqrt(fsum((v - avg) ** 2 for v in values) / (n - 1)) if n > 1 else None
    return n, avg, sd


def audit_table(kind):
    grouped = defaultdict(dict)
    for r in rows(kind + "_rounds.csv"):
        c, d, m = r["condition"], int(r["draw"]), r["method"]
        need(
            d not in grouped[c, m] and int(r["clips"]) == 1337,
            "Duplicate or incomplete row",
        )
        grouped[c, m][d] = r
        for key, (num, den) in score.RATES[kind].items():
            divisor = int(r[den])
            defined = divisor > 0 and (key != "Prec" or int(r["offsets"]) > 0)
            agree(r[key], float(r[num]) / divisor if defined else None)
        if kind == "coordinates":
            need(
                int(r["original"])
                == int(r["offsets"]) + int(r["missing"]) + int(r["untouched"])
                and int(r["missing"]) >= int(r["filled"]) >= int(r["evaluable"]) >= 0
                and int(r["untouched"]) >= int(r["modified"]) >= 0
                and int(r["native"]) >= int(r["native_filled"]) >= 0,
                "Coordinate totals",
            )
            if m in batch.repair.RAW or m == "Miss-Only":
                agree(r["NME_off"], batch.perturb.FACTORS.get(c))
                agree(r["UMR"], 0.0)
        if kind == "pad":
            need(
                int(r["alarms"]) == int(r["hits"]) + int(r["false_alarms"])
                and int(r["input"]) == int(r["background"]) + int(r["offsets"])
                and int(r["input"]) >= int(r["decidable"]) >= int(r["alarms"])
                and int(r["offsets"]) >= int(r["hits"]),
                "Detector totals",
            )
    seen = set()
    for row in rows(kind + "_summary.csv"):
        c, m = row["condition"], row["method"]
        block = grouped[c, m]
        need(
            (c, m) not in seen and set(block) == ({0} if c == "C0" else {1, 2, 3}),
            "Summary groups",
        )
        seen.add((c, m))
        for k in score.RATES[kind]:
            calc = summary([float(r[k]) for r in block.values() if r[k] != ""])
            for part, v in zip(("defined", "mean", "sd"), calc, strict=True):
                agree(row[k + "_" + part], v)
    need(set(grouped) == seen, "Summary coverage")
    return grouped


def audit():
    need(batch.freeze.check()["verification"] == batch.STAMP, "Wrong freeze")
    r = read(batch.OUT / "receipt.json")
    verify_files(batch.OUT, r["files"])
    seal = read(batch.OUT / "seal.json")
    need(
        r["verification"] == batch.STAMP
        and r["implementation"] == sha(batch.__file__)
        and r["score"] == sha(score.__file__)
        and r["seal"] == sha(batch.OUT / "seal.json")
        and set(seal["files"]) == set(roster()["test"])
        and r["split"] == "test"
        and not any(r[k] for k in ("labels", "recognition", "training"))
        and seal["versions"] == list(map(list, batch.VERSIONS)),
        "Incorrect provenance",
    )
    pad, coord, pair = [
        audit_table(kind) for kind in ("pad", "coordinates", "paired_missing")
    ]
    need(
        sum(map(len, (pad, coord, pair))) == 207
        and [sum(len(series) for series in z.values()) for z in (pad, coord, pair)]
        == [186, 212, 195],
        "Plan size",
    )
    for c, d in batch.VERSIONS:
        ref = pad[c, "PAD-W"][d]
        detectors = {"PAD-" + a for a in ("V", "R", "W")}
        if c in batch.PC:
            detectors |= {"w/o " + k for k in batch.SPEC["controls"]["components"]}
        for m in detectors:
            other = pad[c, m][d]
            need(
                all(
                    other[k] == ref[k]
                    for k in ("input", "offsets", "decidable", "background", "rejected")
                ),
                "Unpaired detectors",
            )
        if c in batch.perturb.FACTORS:
            need(
                ref["offsets"] == pad["C4", "PAD-W"][d]["offsets"],
                "Offset count changed",
            )
        methods = batch.SPEC["recognition"].get(c, [])
        for m in methods:
            y = coord[c, m][d]
            base = coord[c, methods[0]][d]
            need(
                y["offsets"] == ref["offsets"]
                and all(
                    y[k] == base[k]
                    for k in ("untouched", "native", "original", "missing")
                ),
                "Unpaired methods",
            )
            if c in ("C5", "C6", "WS-S2"):
                agree(
                    coord[c, "w/o OFMR"][d]["NME_off"],
                    float(coord[c, "AT-SR-W"][d]["NME_off"]),
                )
                agree(
                    coord[c, "w/o OFMR"][d]["UMR"], float(coord[c, "AT-SR-W"][d]["UMR"])
                )
    for (c, m), series in pair.items():
        a, b = m.split(" → ")
        for d, y in series.items():
            left, right = coord[c, a][d], coord[c, b][d]
            need(
                int(y["common"])
                <= min(int(left["evaluable"]), int(right["evaluable"])),
                "Ineligible points",
            )
            if int(y["common"]):
                agree(
                    y["delta_NME_miss"], float(y["NME_miss_B"]) - float(y["NME_miss_A"])
                )
                for x, side in [(left, "A"), (right, "B")]:
                    if y["common"] == x["evaluable"]:
                        agree(y["NME_miss_" + side], float(x["NME_miss_own"]))
    return pad, coord, pair


def contrasts(pad, coord, pair):
    output = []

    def add(kind, c, a, b, key, deltas):
        n, avg, sd = summary(deltas)
        if n:
            output.append(
                dict(
                    kind=kind,
                    condition=c,
                    A=a,
                    B=b,
                    metric=key,
                    n=n,
                    mean_B_minus_A=avg,
                    sd=sd,
                    negative=sum(x < 0 for x in deltas),
                    positive=sum(x > 0 for x in deltas),
                )
            )

    for c, a, b in batch.SPEC["comparisons"]:
        if (c, a) not in coord or (c, b) not in coord:
            continue
        for key in ("NME_off", "UMR", "GFR"):
            add(
                "coordinates",
                c,
                a,
                b,
                key,
                [
                    float(coord[c, b][d][key]) - float(x[key])
                    for d, x in coord[c, a].items()
                    if x[key] and coord[c, b][d][key]
                ],
            )
        if (c, a + " → " + b) in pair:
            add(
                "paired_missing",
                c,
                a,
                b,
                "NME_miss",
                [
                    float(x["delta_NME_miss"])
                    for x in pair[c, a + " → " + b].values()
                    if x["delta_NME_miss"]
                ],
            )
    for c in batch.PC:
        for a in batch.SPEC["controls"]["components"]:
            for key in ("Rec", "Prec", "UAR"):
                add(
                    "pad",
                    c,
                    "w/o " + a,
                    "PAD-W",
                    key,
                    [
                        float(pad[c, "PAD-W"][d][key]) - float(x[key])
                        for d, x in pad[c, "w/o " + a].items()
                        if x[key] and pad[c, "PAD-W"][d][key]
                    ],
                )
    return output


def partition_offsets(total, hits, available, accepted):
    """同一 ITRC 下 G0 接受所有可用候选。未检出包含无法判定的位置。"""
    need(total >= hits >= available >= accepted >= 0, "Invalid offset partition")
    return dict(
        offsets=total,
        not_detected=total - hits,
        no_candidate=hits - available,
        rejected_by_scg=available - accepted,
        accepted=accepted,
    )


def flows(pad, coord):
    for c in batch.SPEC["ablations"]["w/o SCG"]:
        for d in (1, 2, 3):
            det = pad[c, "PAD-W"][d]
            full = coord[c, "AT-SR-W"][d]
            all_valid = coord[c, "w/o SCG"][d]
            yield dict(
                condition=c,
                draw=d,
                **partition_offsets(
                    int(det["offsets"]),
                    int(det["hits"]),
                    int(all_valid["accepted_offsets"]),
                    int(full["accepted_offsets"]),
                ),
            )


def local_check():
    """只读检查留在 workdir 的封存，验证完整写回集合包含于 G0。"""
    seal = read(batch.OUT / "seal.json")
    need(seal == read(batch.WORK / "seal.json"), "Wrong local seal")
    batch.IDENTITY = seal["identity"]
    for key, digest in seal["files"].items():
        h, _, writes, _ = batch.load(key, digest)
        start = 0
        for row in h["rows"]:
            methods = row[4]
            if "w/o SCG" in methods:
                full = writes[start + methods.index("AT-SR-W")]
                all_valid = writes[start + methods.index("w/o SCG")]
                need(not np.any(full & ~all_valid), "Write outside G0")
            start += len(methods)
        need(start == len(writes), "Incomplete write masks")
    print("Verified local seal and write masks", len(seal["files"]))


def verify_table(name, values, write):
    path = batch.OUT / name
    if write:
        score.table(path, values)
    saved = rows(name)
    need(len(values) == len(saved), "Missing " + name)
    for row, item in zip(saved, values, strict=True):
        need(
            row == {k: ("" if v is None else str(v)) for k, v in item.items()},
            "Changed " + name,
        )
    print(name, len(values), sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-contrasts", action="store_true")
    parser.add_argument("--write-flow", action="store_true")
    parser.add_argument("--check-local-seal", action="store_true")
    args = parser.parse_args()
    pad, coord, pair = audit()
    if args.check_local_seal:
        local_check()
    verify_table("contrasts.csv", contrasts(pad, coord, pair), args.write_contrasts)
    verify_table("candidate_flow.csv", list(flows(pad, coord)), args.write_flow)
    print("WS-41 verified. 593 round rows, 207 summaries.")
