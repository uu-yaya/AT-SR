"""从每场验证比赛取首个片段，核对所有识别输入版本。不加载模型或活动标签。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from utils.io import bits, need, now, read, save, sha, verify_files
from . import matrix, training, repair, c14
from .verify_c14 import load_native, sources, rows, digest


def _one(job):
    row, seals = job
    sample = row["sample_id"]
    native = training.native_clip(sample)
    need(
        all(
            np.array_equal(a, b) for a, b in zip(native, load_native(row), strict=True)
        ),
        "Raw NBA input does not match sealed input",
    )

    def reader(key):
        need(key == sample, "Unexpected sample")
        return native

    make = matrix.provider(reader, "validation")
    _, versions, _ = matrix.load()
    result = {}
    for c, d, m in versions:
        feat = make(sample, c, d, m)
        need(
            feat.shape == training.STREAM_SHAPE and np.isfinite(feat).all(),
            "Invalid NBA features",
        )
        result[f"{c}/{d}/{m}"] = bits(feat.astype(np.float32))
    x, v, obj = native
    for d in (1, 2, 3):
        y, w, _, _ = c14.prepare(x, v, split="validation", sample_id=sample, draw=d)
        rec = repair.repair(y, w)
        pre = make(sample, "C14", d, "w/o RMFM")
        post = make(sample, "C14", d, "AT-SR-N")
        need(
            digest(rec["coordinates"], rec["visible"], rec["M_remain"], pre, post)
            == seals[d],
            "Recognition and C14 branches disagree",
        )
    return sample, result


def code():
    names = [
        "matrix.py",
        "repair.py",
        "c14.py",
        "perturb.py",
        "check_matrix.py",
        "training.py",
        "verify_c14.py",
    ]
    return {
        str(p.relative_to(training.ROOT)): sha(p)
        for p in [matrix.SPEC, *(Path(__file__).with_name(f) for f in names)]
    }


def run(c14_dir, output, workers):
    hashes = code()
    ref = read(c14_dir / "receipt.json")
    verify_files(c14_dir, ref["files"])
    verify_files(training.ROOT, read(c14_dir / "protocol.json")["source_sha256"])
    targets = {}
    for row in sources()[0]:
        targets.setdefault(row["sample_id"].split("-")[0], row)
    need(len(targets) == 30, "Validation game coverage mismatch")
    seals = {r["sample_id"]: {} for r in targets.values()}
    for row in rows(c14_dir / "windows.csv"):
        if row["sample_id"] in seals:
            seals[row["sample_id"]][int(row["draw"])] = row["sealed"]
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(
            pool.map(_one, [(r, seals[r["sample_id"]]) for r in targets.values()])
        )
    _, plan, pairs = matrix.load()
    need(
        set(results) == set(seals)
        and all(len(r) == len(plan) for r in results.values())
        and code() == hashes,
        "Incomplete input matrix or changed generator",
    )
    save(output / "inputs.json", results)
    rec = dict(
        status="verified",
        split="validation",
        time=now(),
        games=len(results),
        versions=len(plan),
        pairs=len(pairs),
        features=len(results) * len(plan),
        training=False,
        test=False,
        labels=False,
        files={"inputs.json": sha(output / "inputs.json")},
        sources=hashes,
        c14=sha(c14_dir / "receipt.json"),
    )
    save(output / "receipt.json", rec)
    print(now(), rec["features"], "feature tensors verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c14", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    run(args.c14, args.output, args.workers)
