"""新入口回放已验收的 C0–C7，逐窗核对 OFMR 状态、坐标、可见度及 PAD 消融的掩码。"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from utils.io import bits, need, now, read, save, sha
from utils.experiment.predict.pad_components import ABLATIONS, variant
from . import calibration, perturb, repair
from .verify_c14 import WORK, sources, load_native, digest, rows

PREVIOUS = WORK / "nba-rmfm-xyv-20261226/results"
OFMR = WORK / "nba-ofmr-rmfm-20261226/ofmr"
ORDER = (("C0", 0),) + tuple((f"C{i}", d) for d in range(1, 4) for i in range(1, 8))
COMPONENT_INPUTS = {"C0", "C3", "C4", "C5", "C6"}


def component_alarms(z, params):
    """三项消融只改变分数或峰值与对应重新标定的阈值。"""
    need(
        params["target_g"] == repair.THRESHOLDS["N"]
        and params["primary_alpha"] == 0.019,
        "Mismatch with G19",
    )
    alarms = {"PAD": z["peak"] & (z["score"] > params["target_g"])}
    for name in ABLATIONS:
        spec = params["removed_components"][name]
        result = variant(z, name)
        need(
            spec["alpha"] == 0.019 and np.array_equal(result["can"], z["can"]),
            "Different coverage",
        )
        alarms[name] = result["selected"] & (result["scores"][1:-1] > spec["threshold"])
        need(not (alarms[name] & ~z["can"]).any(), "Out-of-scope alarm")
    return alarms


def replay(bundle):
    item, previous, ofmr, params = bundle
    x, v, _ = load_native(item)
    sample = item["sample_id"]
    total = reject = 0
    for (c, d), ref, old in zip(ORDER, previous, ofmr, strict=True):
        if c == "C0":
            y, w = x, v
        else:
            if c == "C1":
                inputs = perturb.prepare(
                    x, v, split="validation", sample_id=sample, draw=d
                )
            y, w = inputs.observable(c)
        r = repair.repair(y, w)
        need(
            ref["sample_id"] == sample
            and all(
                (row["condition"], int(row["draw"])) == (c, d)
                and row["index"] == item["index"]
                for row in (ref, old)
            ),
            "Reference order",
        )
        need(
            digest(r["coordinates"], r["post_valid"], r["M_remain"])
            == ref["ofmr_sha256"]
            == old["sha256"]
            and bits(r["visible"]) == ref["v_sha256"]
            and int(old["PAD_reject"]) == r["reject"]
            and r["alarm"].sum() == int(old["alarm"])
            and r["accepted"].sum() == int(old["accepted"]),
            f"Changed output {sample} {c} {d}",
        )
        reject += r["reject"]
        if c in COMPONENT_INPUTS:
            masks = component_alarms(repair.trace(y), params)
            need(np.array_equal(masks["PAD"], r["alarm"][2:-2]), "G19 alarm mismatch")
            total += 1
    return dict(sample_id=sample, windows=len(ORDER), rejected=reject, components=total)


def run(calibration_dir, output, workers=4):
    native, _ = sources()
    params = calibration.read_parameters(calibration_dir)
    paths = [PREVIOUS / "windows.csv", OFMR / "windows.csv"]
    for p in paths:
        need(sha(p) == read(p.parent / "receipt.json")["windows"], "Invalid reference")
    files = paths + [
        calibration_dir / "receipt.json",
        Path(__file__),
        Path(repair.__file__),
        Path(perturb.__file__),
    ]
    hashes = {str(p): sha(p) for p in files}
    prior, ofmr = map(rows, paths)
    need(len(prior) == len(ofmr) == len(native) * 22, "Incorrect previous size")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    tasks = (
        (n, prior[i * 22 : (i + 1) * 22], ofmr[i * 22 : (i + 1) * 22], params)
        for i, n in enumerate(native)
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(replay, tasks, chunksize=3)):
            results.append(r)
            if i % 200 == 0:
                print(now(), i + 1, flush=True)
    path = output / "replay.csv"
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    totals = {
        k: sum(r[k] for r in results) for k in ("windows", "rejected", "components")
    }
    need(
        totals["windows"] == 33616
        and totals["components"] == 19864
        and all(sha(p) == h for p, h in hashes.items()),
        "Incomplete replay or changed inputs",
    )
    save(
        output / "receipt.json",
        dict(
            status="verified",
            time=now(),
            split="validation",
            activity_labels=False,
            test=False,
            training=False,
            **totals,
            clips=len(native),
            sha256=sha(path),
            sources=hashes,
        ),
    )
    print(now(), totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    run(args.calibration, args.output, args.workers)
