"""实验 1.2 的 NBA 全局阈值。只读原始训练集 72 帧封存分数。"""
import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import platform
import subprocess

import numpy as np

from utils.experiment.predict.pad_components import ABLATIONS
from utils.io import need, now, read, save, sha, verify_files

WORK = Path("experiments/nba/workdir")
TRAIN = WORK / "nba-0.2-0.3-20261226/split/train_clips.csv"
PAD = WORK / "nba-p999-pad-20261226/pad"
DECISION = WORK / "nba-pad-selection-20261226/decision.json"
# 固定已逐点复核的训练轨迹和已确认的 G19 口径，不从其他划分补样本。
TRAIN_SEAL = "c66fe2c01e99174b3c190964ca38ba2d1893ff28f116a44506441369c7847dce"
G19_SEAL = "2c98ef4283d29e7ec80dda1fd62f8baa663e179419dc844b4142c35abd0c9498"
ALPHA = 0.019
PRIOR = 0.005
SCHEMA = "atsr.nba.pad.components.v1"


def _rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def _sources():
    need(sha(PAD / "receipt.json") == TRAIN_SEAL and sha(DECISION) == G19_SEAL,
         "NBA PAD training receipt or confirmed G19 changed")
    seal, g19 = read(PAD / "receipt.json"), read(DECISION)
    need(seal["training_only"] and sha(TRAIN) == seal["train_sha256"]
         and g19["alpha"] == ALPHA and g19["arm"] == "G19", "Wrong split or policy")
    files = ("trace_games.csv", "trace_clips.csv", "calibration.json", "independent.json")
    verify_files(PAD, {k: seal["outputs"][k] for k in files})
    roster, clips = _rows(TRAIN), _rows(PAD / "trace_clips.csv")
    games = _rows(PAD / "trace_games.csv")
    counts = Counter(row["video_id"] for row in roster)
    need(len(roster) == seal["clips"] and len(games) == len(counts) == seal["games"]
         and [r["sample_id"] for r in roster] == [r["sample"] for r in clips]
         and [r["video"] for r in games] == list(counts)
         and all(int(r["clips"]) == counts[r["video"]] for r in games),
         "Training clips or games changed")
    old = read(PAD / "calibration.json")
    previous = {v["removed"]: v for v in old["components"]}
    previous["PAD"], = (v for v in old["global_rows"] if v["alpha"] == PRIOR)
    return seal, g19, games, previous


def _samples(trace, method, shape):
    """使用完整 PAD 可判定掩码；去除 PeakFilter 时保留全部可判定分数。"""
    need(method in ("PAD", *ABLATIONS), "Unknown component")
    score_key = "score" if method in ("PAD", "PeakFilter") else method
    score, can = trace[score_key], trace["can"]
    peak = can if method == "PeakFilter" else trace[
        "peak" if method == "PAD" else method + "_peak"
    ]
    need(score.shape == can.shape == peak.shape == shape and score.dtype == np.float64
         and can.dtype == peak.dtype == bool and not (peak & ~can).any(),
         "Invalid common mask, component peaks or score shape")
    values = score[can]
    need(np.isfinite(values).all() and (values >= 0).all(), "Invalid component score")
    zeros = int(np.count_nonzero(values == 0))
    values[~peak[can]] = 0.0
    return values, int(peak.sum()), zeros


def _quantiles(values):
    """先求线性分位数，再通过全排序及严格超阈计数复核。允许分数并列。"""
    need(values.size > 0, "No eligible training centres")
    levels = (PRIOR, ALPHA)
    thresholds = np.quantile(values, [1 - a for a in levels], method="linear")
    alarms = [int(np.count_nonzero(values > t)) for t in thresholds]
    values.sort()
    results = []
    for alpha, t, n in zip(levels, thresholds, alarms, strict=True):
        rank = (len(values) - 1) * (1 - alpha)
        lo, hi = float(values[int(rank)]), float(values[int(np.ceil(rank))])
        f = rank - int(rank)
        expected = lo + (hi - lo) * f if f < 0.5 else hi - (hi - lo) * (1 - f)
        need(expected == t and len(values) - values.searchsorted(t, side="right") == n,
             "Sorted threshold or strict alarm count mismatch")
        results.append(dict(alpha=alpha, threshold=float(t), alarms=n, rate=n / len(values),
                            rank=rank, lower=lo, upper=hi))
    return results


def _fit(method, games, prior):
    # 一次只保存一种方案的一维 float64 数组。逐场验封，避免同时加载四套结果。
    values = np.empty(prior["included"], dtype=np.float64)
    total = peaks = zeros = 0
    for game in games:
        payload = (PAD / "sealed" / (game["video"] + ".npz")).read_bytes()
        need(hashlib.sha256(payload).hexdigest() == game["trace_file_sha256"],
             "Changed NBA training trace " + game["video"])
        with np.load(BytesIO(payload), allow_pickle=False) as z:
            block, count, raw_zeros = _samples(z, method, (int(game["clips"]), 68, 12, 17))
        values[total:total + len(block)] = block
        total += len(block)
        peaks += count
        zeros += raw_zeros
    need(total == len(values), "Training denominator changed")
    counts = dict(included=total, peaks=peaks, zeros=zeros,
                  sample_zeros=int(total - np.count_nonzero(values)))
    baseline, selected = _quantiles(values)
    need(all(prior[k] == v for k, v in {**counts, **baseline}.items() if k in prior),
         "Prior 0.5% control mismatch for " + method)
    return dict(removed=method, unit="pixel" if method == "ScaleNorm" else "torso_length",
                **counts, **selected, prior_threshold=baseline["threshold"],
                prior_alarms=baseline["alarms"])


def _parameters(rows):
    need([r["removed"] for r in rows] == ["PAD", *ABLATIONS]
         and all(r["alpha"] == ALPHA and r["included"] == rows[0]["included"]
                 and np.isfinite(r["threshold"]) and r["threshold"] >= 0 for r in rows),
         "Invalid NBA calibration rows")
    return dict(dataset="NBA", window=72, slots=12, centres_inclusive=[2, 69],
                condition="train_C0", primary_alpha=ALPHA, target_g=rows[0]["threshold"],
                removed_components={r["removed"]: {k: r[k] for k in ("alpha", "threshold", "unit")}
                                    for r in rows[1:]})


def read_parameters(path):
    """消费已核验参数时不必重新读取训练分数。"""
    root = Path(path)
    receipt = read(root / "receipt.json")
    need(receipt["schema"] == SCHEMA and receipt["training_only"]
         and receipt["training_receipt_sha256"] == TRAIN_SEAL
         and receipt["decision_sha256"] == G19_SEAL, "Wrong calibration receipt")
    verify_files(root, {k: receipt["outputs"][k] for k in ("parameters.json", "components.csv")})
    params = read(root / "parameters.json")
    need(params == _parameters(receipt["rows"]), "Calibration parameter mismatch")
    return params


def run(output):
    output = Path(output)
    need(not output.exists(), "Use a new NBA calibration directory")
    seal, g19, games, previous = _sources()
    rows = [_fit(k, games, previous[k]) for k in ("PAD", *ABLATIONS)]
    need(rows[0]["threshold"] == g19["threshold"]
         and rows[0]["included"] == g19["training"]["included"]
         and rows[0]["alarms"] == g19["training"]["alarms"], "G19 mismatch")
    parameters = _parameters(rows)
    output.mkdir(parents=True)
    save(output / "parameters.json", parameters)
    with (output / "components.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[1].keys())
        writer.writeheader()
        writer.writerows(rows[1:])
    save(output / "receipt.json", dict(
        schema=SCHEMA, time=now(), training_only=True, dataset="NBA", split="train",
        validation_inputs_used=False, test_used=False, formal=False, seed=None,
        games=seal["games"], clips=seal["clips"], train_sha256=seal["train_sha256"],
        training_receipt_sha256=TRAIN_SEAL, decision_sha256=G19_SEAL,
        trace_index_sha256=seal["outputs"]["trace_games.csv"],
        code_sha256=sha(__file__), python=platform.python_version(), numpy=np.__version__,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        method="float64 linear quantile, nonpeaks zero unless PeakFilter removed, strict >",
        checks=["all_trace_hashes", "prior_0.005", "G19", "sorted_quantiles", "strict_counts"],
        outputs={p.name: sha(p) for p in output.iterdir()}, rows=rows,
    ))
    return read_parameters(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
