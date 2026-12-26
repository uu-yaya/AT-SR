"""WS-20 原生分槽后裁窗。用训练集 C0 独立标定全局 0.5% PAD 阈值。"""

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from utils.experiment.predict.pad_trace import trace
from utils.experiment.volleyball_weak.archive import DATA, EXPERIMENT, ROOT
from utils.experiment.volleyball_weak.native import read_clip, window
from utils.experiment.volleyball_weak.roster import register
from utils.experiment.volleyball_weak.verify import rows, verify
from utils.io import bits, need, now, read, save, sha, verify_files

# 与 WS-2 使用同一个独立检测实现，仅为逐点复核，绝不读取 WS-41 分数。
sys.path.insert(0, str(EXPERIMENT / "pad"))
from ws_trace import trace as replay  # noqa: E402

INPUT = EXPERIMENT / "workdir/ws-verify-20261226"
PROOF = "5cf7c4f0ca33b77f7d9d609ed10ef0aeb6d02e7e71051d0c7308bc6b4fe509d5"
RESULT = EXPERIMENT / "results/ws-common20-20261227"
V = 1.330834063894972
ALPHA = 0.005


def sources():
    code = [
        Path(__file__).resolve(),
        EXPERIMENT / "pad/ws_trace.py",
        ROOT / "utils/experiment/predict/pad_trace.py",
        ROOT / "utils/experiment/predict/pad_components.py",
        ROOT / "atsr/resources/volleyball/parameters.json",
        *(ROOT / "atsr/pad").glob("*.py"),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in code}


def fit(values):
    """非峰值在分位数样本中记零。按全排序相邻值和严格右边界独立复核。"""
    n = values.size
    need(
        values.dtype == np.float64
        and values.shape == (n,)
        and n > 0
        and np.isfinite(values).all()
        and (values >= 0).all(),
        "Invalid calibration sample",
    )
    q = 1.0 - ALPHA
    cutoff = float(np.quantile(values, q, method="linear"))
    alarms = int((values > cutoff).sum())
    rank = (n - 1) * q
    ordered = np.sort(values)
    i, j = int(rank), int(np.ceil(rank))
    a, b = float(ordered[i]), float(ordered[j])
    f = rank - i
    predicted = a + (b - a) * f if f < 0.5 else b - (b - a) * (1 - f)
    need(
        cutoff == predicted and alarms == n - ordered.searchsorted(cutoff, "right"),
        "Calibration mismatch",
    )
    return dict(
        alpha=ALPHA,
        threshold=cutoff,
        lower=a,
        upper=b,
        rank=rank,
        included=n,
        alarms=alarms,
        rate=alarms / n,
        equal=int((values == cutoff).sum()),
    )


def measure(xy):
    ref = trace(xy)
    alt = replay(xy)
    for field in ("observed", "occupied", "scale", "temporary", "can", "peak", "score"):
        need(np.array_equal(ref[field], alt[field], equal_nan=True), f"WS-20 {field}")
    domain, can, peak = ref["observed"][2:-2], ref["can"], ref["peak"]
    need(
        not (can & ~domain).any()
        and not (peak & ~can).any()
        and np.array_equal(ref["alarm"], peak & (ref["score"] > V)),
        "Unexpected PAD-G domain, peak, or reference cutoff",
    )
    scores = np.where(peak[can], ref["score"][can], 0.0)
    return scores, dict(
        xy_sha256=bits(xy),
        sample_sha256=bits(scores),
        observed=int(ref["observed"].sum()),
        domain=int(domain.sum()),
        included=len(scores),
        peaks=int(peak.sum()),
        rejected=int(bool(ref["reject"])),
        alarms_v=int(ref["alarm"].sum()),
    )


def calibrate():
    need(verify(INPUT)["receipt_sha256"] == PROOF, "WS-0 mismatch")
    roster, members = register(INPUT / "import")
    train = INPUT / "train"
    pairs = rows(train / "pairing.csv")
    need([r["sample_id"] for r in pairs] == roster["train"], "Training roster changed")
    expected = read(train / "WS-20/summary.json")["counts"]
    values = np.empty(expected["centers_h"], dtype=np.float64)
    start = 0
    stats = []
    for item in pairs:
        key = item["sample_id"]
        clip = read_clip(DATA, *key.split("-"), hashes=members)
        for field in ("pose", "ids", "ball"):
            need(
                bits(getattr(clip, field)) == item[field + "_sha256"], f"Changed {key}"
            )
        sample, row = measure(window(clip).pose[..., :2])
        stop = start + len(sample)
        values[start:stop] = sample
        stats.append(dict(sample_id=key, **row))
        start = stop
        if len(stats) % 500 == 0:
            print(now(), len(stats), flush=True)
    totals = {
        k: sum(r[k] for r in stats)
        for k in ("observed", "domain", "included", "peaks", "rejected", "alarms_v")
    }
    n = totals["domain"]
    videos = len({r["sample_id"].split("-")[0] for r in stats})
    need(
        videos == 31
        and len(stats) == 2720
        and n == expected["centers_h"]
        and totals["observed"] == expected["observed"]
        and 0 < start == totals["included"] <= n,
        "Training totals mismatch",
    )
    result = fit(values[:start])
    ptr = 0
    for r in stats:
        sample = values[ptr : ptr + r["included"]]
        need(bits(sample) == r["sample_sha256"], "Wrong sample")
        r["alarms_r"] = int((sample > result["threshold"]).sum())
        ptr += len(sample)
    need(
        sum(r["alarms_r"] for r in stats) == result["alarms"]
        and int((values[:start] > V).sum()) == totals["alarms_v"]
        and result["threshold"] > 0,
        "Invalid alarm count",
    )
    totals.pop("included")
    return stats, dict(
        schema="atsr.ws20.calibration.v1",
        split="train",
        condition="C0",
        clips=len(stats),
        videos=videos,
        frames=20,
        window=[10, 30],
        assignment_frames=41,
        centers_inclusive=[2, 17],
        method="G",
        sample="all decidable centers, zero nonpeaks, linear quantile, strict >",
        input_receipt=PROOF,
        sample_sha256=bits(values[:start]),
        threshold_v=V,
        uar_v=totals["alarms_v"] / n,
        uar=result["alarms"] / n,
        **result,
        **totals,
        numpy=np.__version__,
        python=platform.python_version(),
        labels_used=False,
        model_training=False,
        validation_used=False,
        official_test=False,
        frozen=False,
        random_seed=None,
    )


def load():
    result = read(RESULT / "calibration.json")
    verify_files(RESULT, result["outputs"])
    need(
        result["input_receipt"] == PROOF
        and result["sources"] == sources()
        and result["split"] == "train"
        and result["frames"] == 20
        and result["threshold_v"] == V
        and result["alpha"] == ALPHA
        and not any(
            result[k]
            for k in ("labels_used", "validation_used", "official_test", "frozen")
        ),
        "Stale WS-20 calibration",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    check = parser.parse_args().verify
    path = RESULT / "calibration.json"
    clips = RESULT / "train_counts.csv"
    need(RESULT.resolve() == RESULT and (check or not RESULT.exists()), "Unsafe output")
    source = sources()
    records, data = calibrate()
    need(source == sources(), "Changed calibration code")
    if check:
        old = load()
        need(
            all(old[k] == v for k, v in data.items())
            and rows(clips) == [{k: str(v) for k, v in r.items()} for r in records],
            "WS-20 replay mismatch",
        )
    else:
        RESULT.mkdir(exist_ok=False)
        with clips.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        save(
            path,
            dict(
                **data,
                sources=source,
                outputs={clips.name: sha(clips)},
                time=now(),
                git_head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
            ),
        )
        need(load()["threshold"] == data["threshold"], "Unreadable calibration")
    print(json.dumps(data, indent=2), sha(path))


if __name__ == "__main__":
    main()
