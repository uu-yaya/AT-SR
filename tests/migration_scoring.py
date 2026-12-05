"""Recount the acceptance clip metrics from sealed rows and individual observed points."""

import csv
import json
from pathlib import Path

import numpy as np


def recount(run, label_file, report):
    def read(path):
        return json.loads(Path(path).read_bytes())

    predictions = read(run / "predictions.json")
    setup = read(run / "run.json")
    samples = setup["experiment"]["samples"]
    with open(label_file, newline="") as stream:
        labels = {r["sample"]: int(r["label"]) for r in csv.DictReader(stream)}
    classes = len(predictions["classes"])
    for group in report["rows"]:
        version = group["version"]
        folder = run.parent / "inputs" / setup["input_versions"][version]["directory"]
        condition = next(c for c in setup["experiment"]["conditions"] if c["id"] == version)
        if "missing_sampling" in group:  # Earlier reports predate the sampling summary.
            assert group["missing_sampling"] == condition.get("operations", {}).get("missing")
        for name, model in group["models"].items():
            rows = [r for r in predictions["rows"] if r["model"] == name and r["version"] == version]
            lookup = {(r["sample"], r["method"]): int(np.argmax(r["logits"])) for r in rows}
            for arm in {r["method"] for r in rows}:
                matrix = np.zeros((classes, classes), dtype=int)
                for sample in samples:
                    matrix[labels[sample], lookup[sample, arm]] += 1
                np.testing.assert_array_equal(model[arm]["confusion"], matrix)
                np.testing.assert_allclose(model[arm]["top1_pct"], 100 * matrix.trace() / len(samples))
                supports = matrix.sum(axis=1)
                if np.all(supports):
                    np.testing.assert_allclose(
                        model[arm]["mpca_pct"], 100 * np.mean(matrix.diagonal() / supports)
                    )
                else:
                    assert model[arm]["mpca_pct"] is None
            comparisons = model.get("comparisons")
            if comparisons is None:
                comparisons = ([dict(baseline="input", candidate="repaired", paired_flips=model["paired_flips"])]
                               if "paired_flips" in model else [])
            for comparison in comparisons:
                if "paired_flips" not in comparison:
                    continue
                counts = dict.fromkeys(
                    (
                        "wrong_to_correct",
                        "correct_to_wrong",
                        "both_correct",
                        "both_wrong",
                        "wrong_to_different_wrong",
                        "prediction_changed",
                        "prediction_unchanged",
                    ),
                    0,
                )
                for sample in samples:
                    left, right = (lookup[sample, comparison[arm]] for arm in ("baseline", "candidate"))
                    before, after = left == labels[sample], right == labels[sample]
                    categories = [["both_wrong", "wrong_to_correct"], ["correct_to_wrong", "both_correct"]]
                    counts[categories[before][after]] += 1
                    counts["prediction_changed" if left != right else "prediction_unchanged"] += 1
                    counts["wrong_to_different_wrong"] += int(left != right and not before and not after)
                counts["net_correct"] = counts["wrong_to_correct"] - counts["correct_to_wrong"]
                for key, n in counts.items():
                    assert comparison["paired_flips"][key] == n
        for arm, scores in group["coordinates"].items():
            before_errors, after_errors, recovery_errors = [], [], []
            n_missing = n_background = n_changed = 0
            n_original_observed = 0
            for sample in samples:
                with (
                    np.load(folder / "evaluation_only" / (sample + ".npz")) as truth,
                    np.load(run / sample / version / "coordinates.npz") as case,
                ):
                    original, raw, final = truth["reference"], case["input"], case[arm]
                    for t, p, j in np.ndindex(raw.shape[:-1]):
                        idx = (t, p, j)
                        if np.isfinite(original[idx]).all() and np.any(original[idx] != 0):
                            n_original_observed += 1
                        if truth["offset"][idx]:
                            before_errors.append(float(np.linalg.norm(original[idx] - raw[idx])))
                            after_errors.append(float(np.linalg.norm(original[idx] - final[idx])))
                        elif truth["missing"][idx]:
                            n_missing += 1
                            if arm == "repaired" and case["occupied"][p] and not case["remaining"][idx]:
                                recovery_errors.append(float(np.linalg.norm(original[idx] - final[idx])))
                        elif np.all(np.isfinite(raw[idx])) and np.any(raw[idx] != 0):
                            n_background += 1
                            n_changed += int(np.any(raw[idx] != final[idx]))
            for key, value in dict(
                offset_positions=len(after_errors),
                missing_positions=n_missing,
                recovered=len(recovery_errors),
                background_observations=n_background,
                background_changed=n_changed,
            ).items():
                assert scores[key] == value
            if "actual_missing_pct" in scores:
                assert scores["original_observed_positions"] == n_original_observed
                if n_original_observed:
                    np.testing.assert_allclose(scores["actual_missing_pct"], 100 * n_missing / n_original_observed)
                else:
                    assert scores["actual_missing_pct"] is None
            for key, values in (
                ("offset_before_mean_px", before_errors),
                ("offset_after_mean_px", after_errors),
                ("recovered_mean_px", recovery_errors),
            ):
                if values:
                    np.testing.assert_allclose(scores[key], np.mean(values))
                else:
                    assert scores[key] is None
