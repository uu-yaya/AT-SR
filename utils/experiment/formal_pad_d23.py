"""D2、D3。离线评分使用已验封的分数、共同判定资格与各方案决定。"""

from argparse import ArgumentParser
from collections import defaultdict, Counter
from pathlib import Path
from io import BytesIO

import numpy as np

from utils.io import need, sha, now, save
from utils.readers.anatomy import COCO, torso_scales
from .formal_pad import G, CAL
from .formal_pad_d1 import verified, V_PIN
from .formal_pad_review import linked, compress, reduce_rates, metrics
from .formal_pairs import version_key, versions
from .inputs.build import fingerprint
from .pad_contract import checked_json, checked_bytes
from .scoring import (
    pad_ablation as ab,
    pad_policies as policies,
    pad_transfer as transfer,
    pad_peak_cost as peak,
)
from .scoring.pad_metrics import series, percent
from .predict.pad_components import ABLATIONS


def grouping(z, y, limits):
    scale, _ = torso_scales(y["reference"], y["reference_observed"], COCO)
    need(np.array_equal(scale, y["scale"], equal_nan=True), "Reference scale mismatch")
    norm = np.linalg.norm(z["reference_vector"][1:-1], axis=-1)
    return dict(
        reference_norm=ab.classes(norm, limits["reference_norm"]),
        reference_scale=ab.classes(scale, limits["reference_scale"], True),
    )


def validate_groups(root):
    r = checked_json(root / "calibration.json", CAL)
    limits = {row["key"]: row["threshold"] for row in r["boundaries"]}
    counts = Counter()
    for _, rec, y in linked(root, verified(root, "validation"), "C0", None):
        z = rec["B"]
        groups = grouping(z, y, limits)
        for key, masks in groups.items():
            valid = z["occupied"]
            for name, mask in masks.items():
                counts[f"{key}/{name}"] += int((valid & mask).sum())
    need(
        all(
            counts[k]
            for k in (
                "reference_norm/high",
                "reference_norm/low",
                "reference_scale/small",
                "reference_scale/large",
            )
        ),
        "Missing validation group",
    )
    path = root / "evaluation" / "validation" / "boundaries.json"
    save(
        path,
        dict(
            mode="Formal",
            split="validation",
            condition="C0",
            calibration=CAL,
            unchanged=limits,
            unit={
                "reference_norm": "occupied person-centre",
                "reference_scale": "occupied slot",
            },
            counts=counts,
            implementation=sha(__file__),
        ),
    )
    print(path, sha(path), limits, counts)


def train(root, cal, cut):
    need(cal["C0"]["can"] == cal["C0"]["observed"], "Check C0 domain explicitly")
    members = []
    for i, pin in enumerate(cal["batches"]):
        payload = checked_bytes(root / "fit" / f"{i:04d}.npz", pin)
        with np.load(BytesIO(payload), allow_pickle=False) as f:
            can, scores, peaks, alarms = (
                f[k] for k in ("can", "score", "peak", "alarm")
            )
        need(np.array_equal(peaks & (scores > G), alarms), "Different training G")
        for j in range(len(peaks)):
            v, a, _ = cal["pose_sources"][len(members)]
            n = int(can[j].sum())
            row = {}
            for rule, gate in (("G", G), ("J", cut)):
                n_alarm = int((peaks[j] & (scores[j] > gate)).sum())
                row[rule] = {
                    name: dict(numerator=m, denominator=d)
                    for name, m, d in (
                        ("cov", n, n),
                        ("rec", 0, 0),
                        ("prec", 0, n_alarm),
                        ("uar", n_alarm, n),
                    )
                }
            members.append(dict(video=v, anchor=a, source_id=f"{v}-{a}", metrics=row))
    totals = reduce_rates(members, ("G", "J"))
    need(
        len(members) == 2720
        and totals["G"]["uar"]["numerator"] == cal["C0"]["alarm"]
        and totals["J"]["uar"]["numerator"]
        == sum(q["alarms"] for q in cal["thresholds"] if q["role"] == "joint"),
        "Training transfer count mismatch",
    )
    return members


def grouped_ablation(z, y, d, alarms, c, holder, limits):
    diff = z["peak"] ^ d["ScaleNorm"]["selected"]
    side = dict(
        full_only=int((diff & z["peak"]).sum()),
        pixel_only=int((diff & ~z["peak"]).sum()),
        differences=np.argwhere(diff).tolist(),
    )
    if c not in ("C0", "C3", "C4"):
        return side
    groups = grouping(z, y, limits)
    mask = y["offset"][2:18]
    bg = (y["reference_observed"] & ~y["missing"] & ~y["offset"])[2:18]
    counts = {}
    if c == "C0":
        for label, selected in groups["reference_norm"].items():
            values, counts[label] = ab.medsub(
                bg & selected[:, :, None],
                z["can"],
                z["score"],
                d["MedSub"]["scores"],
                z["alarm"],
                d["MedSub"]["alarm"],
            )
            holder[label].append(values)
    else:
        for label, selected in groups["reference_scale"].items():
            injected, clean = (v & selected[None, :, None] for v in (mask, bg))
            counts[label] = dict(
                offsets=int(injected.sum()), background=int(clean.sum())
            )
            for rule, a in alarms.items():
                counts[label][rule + "_hits"] = int((injected & a).sum())
                counts[label][rule + "_alerts"] = int((clean & a).sum())
    need(
        sum(r["background"] for r in counts.values()) == int(bg.sum()),
        "Incomplete ablation grouping",
    )
    return dict(side, groups=counts)


def score(root):
    evidence = verified(root, "test")
    cal = checked_json(root / "calibration.json", CAL)
    limits = {q["key"]: q["threshold"] for q in cal["boundaries"]}
    cuts = np.asarray(
        [q["threshold"] for q in cal["thresholds"] if q["role"] == "joint"]
    )
    gates = {"G": dict(threshold=G), "J": dict(threshold=cuts)}
    methods = ("Full", *ABLATIONS)
    out = root / "evaluation" / "test" / "D23"
    out.mkdir(parents=True)
    holders = defaultdict(list)
    records, ab_rows, rounds, peak_rounds = [], [], [], []
    files = {}
    for c, d in versions("test"):
        if c not in ("C0", "C3", "C4", "C5", "C6"):
            continue
        batch, aa, fixed = [], [], []
        for m, rec, y in linked(root, evidence, c, d):
            z, h = rec["B"], rec["decisions"]
            alarms = dict(
                Full=z["alarm"], **{name: h[name]["alarm"] for name in ABLATIONS}
            )
            result = metrics(z, y, dict(**alarms, J=h["J"]))
            result["G"] = result["Full"]
            need(
                all(v["cov"] == result["Full"]["cov"] for v in result.values()),
                "Common eligibility drift",
            )
            offset = y["offset"][2:18]
            bg = (y["reference_observed"] & ~y["missing"] & ~y["offset"])[2:18]
            aa.append(
                dict(m, detail=grouped_ablation(z, y, h, alarms, c, holders, limits))
            )
            batch.append(
                dict(
                    m,
                    metrics=result,
                    detail=policies.clip(z, offset, bg, z["alarm"], h["J"], gates),
                )
            )
            if c == "C4":
                t = peak.clip(offset, bg, z["can"], h["fixed-off"], z["alarm"])
                k = sum(t[label]["K"] for label in ("isolated", "apart2"))
                removed = sum(t[label]["D"] for label in ("isolated", "apart2"))
                need(k - removed == result["G"]["rec"]["numerator"], "Peak imbalance")
                fixed.append(dict(m, detail=t))
        key = version_key(c, d)
        rates = reduce_rates(batch, (*methods, "G", "J"))
        rounds.append(dict(condition=c, draw=d, seed=batch[0]["seed"], metrics=rates))
        files[key] = compress(
            out / f"{key}.jsonl.gz",
            (dict(row, ablation=a["detail"]) for row, a in zip(batch, aa, strict=True)),
        )
        records.extend(batch)
        ab_rows.extend(aa)
        if fixed:
            files["fixed-" + key] = compress(out / f"fixed-{key}.jsonl.gz", fixed)
            peak_rounds.append(
                dict(draw=d, **peak.summary([x["detail"] for x in fixed]))
            )
        print(now(), key, len(batch), flush=True)
    need(
        len(rounds) == 13 and len(peak_rounds) == 3 and len(records) == 13 * 1337,
        "Incomplete D2/D3",
    )
    clean = [m for m in records if m["condition"] == "C0"]
    d2 = ab.export(ab_rows, rounds, methods, None, None)
    d2.update(
        table_A=ab.med_table([m for m in ab_rows if m["condition"] == "C0"], holders),
        table_B=ab.scale_table([m for m in ab_rows if m["condition"] in ("C3", "C4")]),
        group_limits=limits,
    )
    summary = {
        k: ("loss_pp", "removed_pct")
        for k in ("total", "apart2", "isolated", "apart2_minus_isolated")
    }
    summary["neighbors"] = ("off_rate", "on_rate", "delta_pp")
    d2.update(
        fixed_peak_rounds=peak_rounds,
        table_C={
            k: {f: series([r[k][f] for r in peak_rounds]) for f in fields}
            for k, fields in summary.items()
        },
    )
    d3 = policies.export(records, rounds, list(COCO))
    d3["clean_parts"] = policies.aggregate(clean, list(COCO))
    d3["validation"] = checked_json(
        root / "evaluation" / "validation" / "report.json", V_PIN
    )["c0_comparison"]
    d3["transfer"] = transfer.video_report(
        train(root, cal, cuts),
        clean,
        [m for m in records if m["condition"] == "C4"],
        "test",
    )
    for row in d3["transfer"].values():
        values = [
            float(percent(v["C0"]["uar"]))
            for v in row["videos"]
            if v["C0"]["uar"]["denominator"]
        ]
        row["between_videos_UAR_pct"] = dict(
            **series(values), min=min(values), max=max(values)
        )
    path = out / "report.json"
    save(
        path,
        dict(
            mode="Formal",
            split="test",
            time=now(),
            evidence=fingerprint(evidence),
            implementation=sha(__file__),
            methods=methods,
            calibration=CAL,
            rounds=rounds,
            files=files,
            D2=d2,
            D3=d3,
        ),
    )
    print(path, sha(path))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("validation", "test"))
    args = p.parse_args()
    (validate_groups if args.split == "validation" else score)(args.root)
