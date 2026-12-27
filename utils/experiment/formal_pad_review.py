"""正式 PAD 单划分验封。验完全部公开分批摘要后，评分端才能按匿名键关联真值。"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from utils.io import need, save, now, sha, read, bits
from . import formal_pad as prediction, formal_pairs as pairs
from .inputs.build import fingerprint
from .pad_contract import checked_json, checked_bytes
from .preflight_pad_score import _rate
from .scoring import pad_metrics, pad_pair, pad_sweep
from .scoring.detection import aggregate_detection_metrics


def seal(root, split):
    """按预测进程完结时登记的原始摘要，逐件重读所有分批文件。"""
    source = root.parent / "pairs"
    need(
        sha(source / "pins" / f"{split}.json") == prediction.PAIRS[split],
        "Pair registration mismatch",
    )
    log = (root / f"{split}.log").read_text().splitlines()
    versions = [
        (c, d) for c, d in pairs.versions(split) if split == "test" or c != "C14"
    ]
    pins = {}
    for line in log:
        _, part, c, d, n, _, _, digest = line.split()
        d = None if d == "None" else int(d)
        need(
            part == split
            and (c, d) in versions
            and int(n) == pairs.SIZES[split]
            and (c, d) not in pins,
            "Unexpected or duplicate PAD request",
        )
        pins[c, d] = digest
    need(set(pins) == set(versions), "Partial PAD results")
    summary = {}
    for c, d in versions:
        entry = prediction.manifest(root, split, c, d)
        folder, pin = prediction._paths(root, split, c, d)
        need(read(pin)["sha256"] == pins[c, d], "Substituted PAD seal")
        for i, h in enumerate(entry["batches"]):
            checked_bytes(folder / f"{i:04d}.npy.z", h)
        summary[pairs.version_key(c, d)] = dict(
            pin=pins[c, d],
            count=entry["count"],
            batches=len(entry["batches"]),
            bytes=entry["bytes"],
        )
    return dict(
        mode="Formal",
        split=split,
        calibration=prediction.CAL,
        pairs=prediction.PAIRS[split],
        code=prediction._code(),
        log=sha(root / f"{split}.log"),
        versions=summary,
    )


def linked(root, seal, c, d):
    split = seal["split"]
    src = root.parent / "pairs"
    folder, pin = prediction._paths(root, split, c, d)
    need(
        seal["versions"][pairs.version_key(c, d)]["pin"] == read(pin)["sha256"],
        "Changed PAD manifest",
    )
    protocol = read(root.parent / "protocol.json")
    seed = protocol["seeds"][d - 1] if d is not None else None
    last = (-1, -1)
    for rec, truth in zip(
        prediction._records(root, split, c, d),
        pairs.iter_truth(src, split, c, d),
        strict=True,
    ):
        z = rec["B"]
        v, a = truth["video"], truth["anchor"]
        need(
            last < (v, a)
            and truth["token"] == rec["token"]
            and z["anchor"].item() == a
            and np.array_equal(
                z["observed"],
                truth["reference_observed"] & ~truth["missing"] & ~z["nonfinite"],
            ),
            "Mismatched PAD truth",
        )
        last = (v, a)
        ref = fingerprint([v, a, bits(truth["reference"]), bits(truth["scale"])])
        m = dict(
            split=split,
            source_id=ref,
            video=v,
            anchor=a,
            condition=c,
            draw=d,
            seed=seed,
            sample=f"{v}-{a}",
            token=rec["token"],
            off_id=bits(truth["offset"]),
            direction_id=bits(truth["direction"]),
        )
        yield m, rec, truth


def pair(m, rec, truth):
    a, b = rec["A"], rec["B"]
    domain = b["observed"][2:18]
    need(
        np.array_equal(a["observed"], b["observed"])
        and np.array_equal(a["raw"], b["raw"]),
        "Different PAD inputs",
    )
    code = a["can"].astype(np.uint8) + 2 * b["can"].astype(np.uint8)
    counts = np.bincount(code[domain], minlength=4).tolist()
    slots = truth["reference_observed"].sum((0, 2)).tolist()
    group, status = pad_pair.classify(
        m["condition"], slots, not a["nonfinite"].any(), counts[3]
    )
    if group == "complete":
        x, y = [dict(z, hit=z["alarm"] & truth["offset"][2:18]) for z in (a, b)]
        src = dict(persons=b["persons"].tolist(), frames=b["source_frames"].tolist())
        pad_pair.complete(x, y, m, src, {})
    return dict(
        m,
        group=group,
        check=status,
        counts=counts,
        reject_a=int(a["reject"]),
        reject_b=int(b["reject"]),
    )


def metrics(z, y, alarms):
    values = {name: _rate(z, y, mask) for name, mask in alarms.items()}
    for v in values.values():
        need(
            v["prec"]["denominator"] == v["rec"]["numerator"] + v["uar"]["numerator"],
            "Alarm conservation",
        )
    return values


def reduce_rates(members, keys):
    return {
        k: aggregate_detection_metrics(m["metrics"][k] for m in members) for k in keys
    }


def compress(path, items):
    with gzip.open(path, "xt", encoding="utf-8", compresslevel=1) as fp:
        for item in items:
            json.dump(
                item, fp, allow_nan=False, separators=(",", ":"), ensure_ascii=False
            )
            fp.write("\n")
    return sha(path)


def validate(root):
    split = "validation"
    evidence = seal(root, split)
    out = root / "evaluation" / split
    out.mkdir(parents=True)
    p = prediction.params(root, split)
    policies = {q["key"]: dict(q, preset=0.005) for q in p["1.3A"]}
    rows, rounds, ab = [], [], []
    files = {}
    for c, d in pairs.versions(split):
        if c == "C14":
            continue
        batch = []
        check = []
        for m, rec, y in linked(root, evidence, c, d):
            if "A" in rec:
                u = pair(m, rec, y)
                check.append(
                    dict(
                        u,
                        analysis={
                            "metrics": pad_metrics.clip(m, rec["A"], rec["B"], y)
                        },
                    )
                )
            if c == "C5":
                continue
            z = rec["B"]
            decisions = rec["decisions"]
            need(np.array_equal(decisions["G/3"], z["alarm"]), "Wrong preset")
            details = pad_sweep.detail(z, y, decisions, policies)
            batch.append(dict(m, metrics=metrics(z, y, decisions), detail=details))
        if check:
            ab.append(
                dict(
                    condition=c,
                    draw=d,
                    count=len(check),
                    skip_A=sum(x["reject_a"] != 0 for x in check),
                    skip_B=sum(x["reject_b"] != 0 for x in check),
                    matched=sum(x["check"] == "matched" for x in check),
                    comparable=sum(
                        x["counts"][3] for x in check if x["check"] == "matched"
                    ),
                    neither_A_only_B_only_both=np.sum(
                        [x["counts"] for x in check], axis=0
                    ).tolist(),
                )
            )
            files[f"pairs-{c}-{d}.jsonl.gz"] = compress(
                out / f"pairs-{c}-{d}.jsonl.gz", check
            )
        if batch:
            files[f"sweep-{c}-{d}.jsonl.gz"] = compress(
                out / f"sweep-{c}-{d}.jsonl.gz", batch
            )
            for m in batch:
                m["detail"] = [
                    {k: v for k, v in cell.items() if k.startswith("new_")}
                    for cell in m["detail"]
                ]
            rows.extend(batch)
            rounds.append(
                dict(
                    condition=c,
                    draw=d,
                    seed=batch[0]["seed"],
                    metrics=reduce_rates(batch, policies),
                )
            )
    sweep = pad_sweep.export(rows, rounds, policies)
    need(
        sweep["combinations"] == 35 and len(rows) == 5411 and len(ab) == 7,
        "Incomplete sensitivity",
    )
    train = checked_json(root / "calibration.json", prediction.CAL)["C0"]
    c0 = rounds[0]["metrics"]["G/3"]
    report = dict(
        mode="Formal",
        split=split,
        time=now(),
        seal=evidence,
        implementation=sha(__file__),
        files=files,
        rounds=rounds,
        figure_and_intervals=sweep,
        consistency=ab,
        c0_comparison=dict(
            training=train,
            validation={k: c0[k] for k in ("cov", "uar")},
            UAR_delta_pp=100 * (c0["uar"]["value"] - train["UAR"]),
        ),
    )
    path = out / "report.json"
    save(path, report)
    print(now(), sha(path), len(rows), sweep["combinations"], report["c0_comparison"])


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("root", type=Path)
    cmd.add_argument("phase", choices=("validation", "seal-test"))
    arg = cmd.parse_args()
    if arg.phase == "validation":
        validate(arg.root)
    else:
        target = arg.root / "test-seal.json"
        need(not target.exists(), "Already sealed")
        save(target, seal(arg.root, "test"))
        print(now(), sha(target))
