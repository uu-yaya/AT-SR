"""对已登记的 3-25020/P5_s1 封存执行评分回归及独立逐点复算。"""
import argparse
import math
from pathlib import Path
import shutil
import statistics

import numpy as np

from utils.experiment.scoring.score import score
from utils.io import read, save, sha


def independent_counts(truth, coords, arm):
    ref = truth["reference"]
    valid = truth["reference_observed"]
    offset, missing = truth["offset"], truth["missing"]
    final = coords[arm]
    # 本历史样例的原生映射是 COCO17。独立按帧计算中点及各球员的中位数。
    scales = []
    for p in range(ref.shape[1]):
        lengths = []
        for t in range(len(ref)):
            if all(valid[t, p, j] for j in (5, 6, 11, 12)):
                ls, rs, lh, rh = ref[t, p, [5, 6, 11, 12]]
                length = math.dist((ls + rs) / 2, (lh + rh) / 2)
                if math.isfinite(length) and length > 0:
                    lengths.append(length)
        scales.append(statistics.median(lengths) if lengths else None)
    modified = background = 0
    off, miss = [], []
    for t, p, j in np.ndindex(valid.shape):
        loc = t, p, j
        error = math.dist(final[loc], ref[loc])
        if offset[loc]:
            off.append(error / scales[p])
        elif missing[loc]:
            if arm != "input" and coords["recovered"][loc] and np.isfinite(final[loc]).all():
                miss.append(error / scales[p])
        elif valid[loc]:
            background += 1
            modified += int(error > 1e-6)
    return {"umr": (modified, background), "nme_off": (math.fsum(off), len(off)),
            "nme_miss": (math.fsum(miss), len(miss))}


def verify(old_dir, output):
    registry = read(Path(__file__).resolve().parents[1] / "docs/migration/issue-20/acceptance.json")["legacy"]
    sample, version = "3-25020", "P5_s1"
    original = old_dir / "results/off.json"
    before = sha(original)
    assert before == "99fe6d36dddd0ab79cb0cf7e386ba65e4439b38903dd05d87ea68d6e3b9b614f"
    assert sha(old_dir / "workdir/off/predictions_frozen.json") == registry["seal_sha256"]
    assert sha(old_dir / "labels.csv") == registry["labels_sha256"]
    output.mkdir(parents=True, exist_ok=False)
    copy = output / "legacy"
    shutil.copytree(old_dir, copy)
    run = copy / "workdir/off"
    path = score(run, copy / "labels.csv", rescore=True)
    assert sha(copy / "results/off.json") == sha(original) == before
    new, old = read(path), read(original)
    assert new["rescore_of"]["sha256"] == before
    assert new["seal_sha256"] == old["seal_sha256"] == registry["seal_sha256"]
    assert new["labels_sha256"] == old["labels_sha256"] == registry["labels_sha256"]
    row, = new["rows"]
    prior, = old["rows"]
    for key in ("version", "identity", "models", "missing_sampling"):
        assert row[key] == prior[key]
    setup = read(run / "run.json")
    source = setup["input_versions"][version]
    directory = run.parent / "inputs" / source["directory"]
    assert sha(directory / "manifest.json") == source["manifest_sha256"]
    expected = read(directory / "manifest.json")["files"][sample]
    truth = directory / "evaluation_only" / (sample + ".npz")
    coordinates = run / sample / version / "coordinates.npz"
    sealed = read(run / "predictions_frozen.json")["files"]
    hashes = {key: sha(file) for key, file in dict(
        input_manifest=directory / "manifest.json", shared_input=directory / (sample + ".npz"),
        reference_and_masks=truth, coordinates=coordinates, predictions=run / "predictions.json",
        prediction_seal=run / "predictions_frozen.json", original_report=original,
        labels=copy / "labels.csv", rescored_report=path).items()}
    assert hashes["shared_input"] == expected["observable"] and hashes["reference_and_masks"] == expected["truth"]
    assert hashes["coordinates"] == sealed[str(coordinates.relative_to(run))]
    assert hashes["predictions"] == sealed["predictions.json"]
    comparisons = {}
    with np.load(truth) as labels, np.load(coordinates) as coords:
        for arm, old_metrics in prior["coordinates"].items():
            new_metrics = row["coordinates"][arm]
            assert {k: new_metrics[k] for k in old_metrics} == old_metrics
            checks = {}
            for key, (total, n) in independent_counts(labels, coords, arm).items():
                d = new_metrics["metric_details"][key]
                assert d["denominator"] == n
                assert math.isclose(d["numerator"], total, abs_tol=1e-12, rel_tol=1e-12)
                value = new_metrics[key]
                if n:
                    assert math.isclose(value, total / n, abs_tol=1e-12, rel_tol=1e-12)
                else:
                    assert value is None
                checks[key] = dict(independent_sum=total, denominator=n, score=value)
            comparisons[arm] = dict(legacy_fields_verified=sorted(old_metrics), independent=checks)
    receipt = dict(sample=sample, version=version, source="issue-20 legacy", hashes=hashes,
                   implementation_sha256=new["implementation_sha256"], original_report_preserved=True,
                   models_verified=sorted(prior["models"]), comparisons=comparisons)
    save(output / "acceptance.json", receipt)
    print(path)
    print(output / "acceptance.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.archive.resolve(), args.output.resolve())
