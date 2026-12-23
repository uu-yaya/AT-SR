"""Formal PAD 标定。按登记原件读取训练人体，封存判定与阈值的来源。"""

import argparse
from collections import Counter
from pathlib import Path
import pickle
import time

import numpy as np

from atsr.pad import get_parameters
from utils.io import need, sha, save, now, observed
from utils.readers.pad_training import calibration_profile
from utils.readers.volleyball_audit import raw_rows
from .inputs.mpgcn_roster import read_split
from .inputs.build import fingerprint
from .pad_contract import checked_bytes, detector, ROOT
from .predict import pad_trace, pad_components as comp, calibration
from .preflight_calibration import _GLOBAL, _JOINT


def fit(p0, raw, out):
    start = time.perf_counter()
    profile = calibration_profile("volleyball_hrnet")
    train = read_split(p0, "train")
    need(
        sha(train["metadata"][0]) == profile["table21_sha256"],
        "Unexpected training registration",
    )
    need((train["videos"], train["clips"]) == (31, 2720), "Incomplete training data")
    shape = (2720, 16, 12, 17)
    score = np.empty(shape)
    can = np.empty(shape, bool)
    peak = np.empty_like(can)
    variants = {
        name: (np.empty_like(score), np.empty_like(can)) for name in comp.ABLATIONS
    }
    values = {name: [] for name in comp.GROUPS}
    reasons = {name: Counter() for name in comp.GROUPS}
    records = []
    folder = out / "fit"
    folder.mkdir(parents=True)
    n = alarms = 0
    batches = []
    block = []
    for i, r in enumerate(train["rows"]):
        v, a = r["video"], r["anchor"]
        path = raw / "joints" / str(v) / f"{a}.pickle"
        payload = checked_bytes(path, r["hashes"]["human"])
        errors = {}
        poses = raw_rows(
            pickle.loads(payload, encoding="latin1"),
            list(range(a - 10, a + 10)),
            {},
            dict(errors=errors),
        )
        need(
            not errors and poses.shape == (20, 12, 17, 3), f"Training {v}/{a}: {errors}"
        )
        xy = poses[..., :2].astype(np.float64)
        mask = observed(xy)
        z = pad_trace.trace(xy, observed=mask, occupied=mask.any((0, 2)))
        score[i], can[i], peak[i] = z["score"], z["can"], z["peak"]
        block.append(
            {
                k: z[k]
                for k in (
                    "pre_score",
                    "score",
                    "score_reason",
                    "reason",
                    "can",
                    "peak",
                    "alarm",
                    "reference_vector",
                    "scale",
                )
            }
        )
        n += int(z["detection_domain"].sum())
        alarms += int(z["alarm"].sum())
        records.append([v, a, r["hashes"]["human"]])
        for name, (s, selected) in variants.items():
            variant = comp.variant(z, name)
            s[i] = variant["scores"][1:-1]
            selected[i] = variant["selected"]
            block[-1][name + "_score"] = variant["scores"]
            block[-1][name + "_selected"] = variant["selected"]
        for name in comp.GROUPS:
            x, c = comp.group_samples(z, name, profile["joints"])
            values[name].append(x)
            reasons[name].update(c)
            block[-1][name] = x
        if len(block) == 32:
            path = folder / f"{len(batches):04d}.npz"
            with path.open("xb") as fh:
                np.savez_compressed(
                    fh, **{k: np.stack([m[k] for m in block]) for k in block[0]}
                )
            batches.append(sha(path))
            block.clear()
    need(not block and len(batches) == 85, "Incomplete training evidence")
    common, joints = calibration.thresholds(
        *(x.reshape(-1, 17) for x in (score, can, peak)), profile
    )
    checks = calibration.reference_check(
        common,
        joints,
        profile,
        "Formal",
        get_parameters("PAD-G").threshold,
        get_parameters("PAD-J").threshold,
    )
    need(
        checks["G"] == checks["J"] == "verified"
        and common[2]["threshold"] == 1.330834063894972
        and alarms == common[2]["alarms"],
        f"Reference disagreement {checks}",
    )
    unit = profile["unit"]
    results = [
        dict(key=k, role=role, unit=unit, **item)
        for keys, role, items in (
            (_GLOBAL, "global", common),
            (_JOINT, "joint", joints),
        )
        for k, item in zip(keys, items, strict=True)
    ]
    for name, (s, selected) in variants.items():
        stats = calibration.calibrate(
            s,
            can,
            selected,
            profile["joint_alpha"],
            filtered=name != "PeakFilter",
            witness=True,
        )
        results.append(
            dict(
                key=name,
                role="ablation",
                unit="pixel" if name == "ScaleNorm" else unit,
                **stats,
            )
        )
    boundaries = []
    for name, parts in values.items():
        stats = comp.boundary(name, np.stack(parts))
        need(sum(reasons[name].values()) == stats["excluded"], "Exclusion mismatch")
        boundaries.append(
            dict(
                key=name,
                role="grouping",
                unit="pixel",
                reasons=dict(reasons[name]),
                **stats,
            )
        )
    need(len(results) == 25 and len(boundaries) == 2, "Calibration count")
    need(
        all(sha(folder / f"{i:04d}.npz") == p for i, p in enumerate(batches)),
        "Damaged training data",
    )
    record = dict(
        mode="Formal",
        role="calibrate",
        split="train",
        condition="C0",
        time=now(),
        videos=31,
        clips=2720,
        pose_sources=records,
        batches=batches,
        profile=profile,
        code={
            item: sha(ROOT / item)
            for item in (
                "utils/experiment/formal_pad_fit.py",
                "utils/experiment/predict/calibration.py",
                "utils/experiment/predict/pad_components.py",
                "utils/experiment/inputs/mpgcn_roster.py",
                "utils/readers/volleyball_audit.py",
            )
        },
        detector=detector(),
        numpy=np.__version__,
        precision="float64",
        quantile="linear",
        checks=checks,
        thresholds=results,
        boundaries=boundaries,
        C0=dict(
            observed=n,
            can=int(can.sum()),
            alarm=alarms,
            Cov=int(can.sum()) / n,
            UAR=alarms / n,
        ),
        index={item["key"]: fingerprint(item) for item in results + boundaries},
        seconds=time.perf_counter() - start,
    )
    save(out / "calibration.json", record)
    pin = sha(out / "calibration.json")
    save(
        out / "calibration-pin.json",
        dict(sha256=pin, index=fingerprint(record["index"])),
    )
    print(pin, record["seconds"], record["C0"], common[2], checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("p0", "raw", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    fit(args.p0, args.raw, args.out)
