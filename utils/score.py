"""Score a sealed experiment run in a separate process."""

import argparse
import csv
from itertools import groupby, product
from pathlib import Path
from uuid import uuid4
from tempfile import TemporaryDirectory
import os

import yaml

import numpy as np

from atsr.recognizers.profiles import digest, verify
from .config import frame_offsets
from .io import bits, observed, read, save, verify_files
from .metrics import measures, paired


def verify_coordinate_bindings(run, setup, rows, inputs):
    models = {model["profile"]["id"]: model for model in setup["recognizers"]}
    dataset = setup["dataset"]
    grouped = groupby(rows, key=lambda row: (row["sample"], row["version"]))
    for ((sample, version), predictions), record in zip(grouped, setup["shared"], strict=True):
        error = f"Invalid coordinate binding for {sample}/{version}"
        if (record["sample"], record["version"]) != (sample, version):
            raise ValueError(error)
        folder, manifest = inputs[version]
        source = folder / (sample + ".npz")
        verify(source, manifest["files"][sample]["observable"])
        anchor = int(sample.split("-")[1])
        frames = [anchor + offset for offset in frame_offsets(dataset)]
        persons = dataset["person_ids"]
        with (np.load(source, allow_pickle=False) as shared,
              np.load(run / sample / version / "coordinates.npz", allow_pickle=False) as coords):
            xy = shared["xy"]
            for key, expected_ids in (("frames", frames), ("persons", persons)):
                if (record[key] != expected_ids or not np.array_equal(coords[key], expected_ids)
                        or not np.array_equal(shared[key], expected_ids)):
                    raise ValueError(f"{error}: {key}")
            hashes = {}
            for arm in ("input", "repaired"):
                if arm in coords:
                    values = coords[arm]
                    if values.shape != xy.shape:
                        raise ValueError(f"{error}: {arm} shape")
                    hashes[arm] = bits(values)
            if hashes != record["coordinate_sha256"] or hashes.get("input") != bits(xy):
                raise ValueError(f"{error}: run or shared input digest")
        for row in predictions:
            model = models[row["model"]]
            model_frames = [anchor + offset for offset in frame_offsets(model["profile"])]
            # Both adapters in older receipts used the native ascending Volleyball slot order.
            model_persons = model.get("person_ids", sorted(persons))
            arm = "input" if row["method"] == "input" else "repaired"
            if (row["frames"] != model_frames or row["persons"] != model_persons
                    or arm not in hashes or row["coordinate_sha256"] != hashes[arm]):
                raise ValueError(f"{error}: prediction {row['model']}/{row['method']}")


def validate(run):
    seal = read(run / "predictions_frozen.json")
    if not {"predictions.json", "run.json", "effective.yaml", "run.log"} <= seal["files"].keys():
        raise ValueError("Incomplete prediction seal")
    metadata = {k: seal["files"][k] for k in ("run.json", "effective.yaml", "predictions.json", "run.log")}
    verify_files(run, metadata)
    setup = read(run / "run.json")
    pred = read(run / "predictions.json")
    spec = setup["experiment"]
    effective = yaml.safe_load((run / "effective.yaml").read_bytes())
    if effective != dict(
        experiment=spec,
        dataset=setup["dataset"],
        repair=setup["repair"],
        recognizers=[m["profile"] for m in setup["recognizers"]],
    ):
        raise ValueError("Prediction roster or model configuration differs from effective YAML")
    expected = []
    artifacts = set(metadata)
    for sample, condition in product(spec["samples"], spec["conditions"]):
        version = condition["id"]
        case = Path(sample) / version
        artifacts.add(str(case / "coordinates.npz"))
        for stage, selected in spec.get("debug", {}).items():
            if sample in selected:
                artifacts.add(str(case / (stage + ".npz")))
        for model in setup["recognizers"]:
            profile = model["profile"]
            for arm in spec["methods"] + spec.get("model_controls", {}).get(profile["adapter"], []):
                expected.append((sample, version, profile["id"], arm))
                if spec.get("keep_features", False):
                    artifacts.add(str(case / (profile["id"] + "_" + arm + ".npz")))
    if set(seal["files"]) != artifacts:
        raise ValueError("Inconsistent sealed artifact inventory")
    keys = [(r["sample"], r["version"], r["model"], r["method"]) for r in pred["rows"]]
    if keys != expected or len(set(keys)) != len(keys) or len(keys) != seal["rows"]:
        raise ValueError("Incomplete or misordered prediction matrix")
    if pred["classes"] != setup["dataset"]["classes"]:
        raise ValueError("Different class order")
    for row in pred["rows"]:
        logits = np.asarray(row["logits"])
        if (
            logits.shape != (len(pred["classes"]),)
            or not np.isfinite(logits).all()
            or logits.argmax() != row["prediction"]
        ):
            raise ValueError("Invalid sealed class scores")
    verify_files(run, {k: seal["files"][k] for k in artifacts - set(metadata)})
    inputs = {}
    conditions = spec["conditions"]
    if set(setup["input_versions"]) != {c["id"] for c in conditions}:
        raise ValueError("Input version coverage differs")
    for condition in conditions:
        version = condition["id"]
        entry = setup["input_versions"][version]
        folder = run.parent / "inputs" / entry["directory"]
        if folder.resolve().parent != (run.parent / "inputs").resolve():
            raise ValueError("Input manifest outside shared directory")
        verify(folder / "manifest.json", entry["manifest_sha256"])
        manifest = read(folder / "manifest.json")
        if (
            manifest["identity"] != entry["identity"]
            or manifest["request"]["samples"] != spec["samples"]
            or manifest["request"]["condition"] != condition
            or manifest["request"]["dataset"] != setup["dataset"]
            or manifest["request"]["split"] != spec["split"]
        ):
            raise ValueError("Mismatched input identities")
        inputs[version] = folder, manifest
    verify_coordinate_bindings(run, setup, pred["rows"], inputs)
    return setup, pred, inputs


def coordinate_metrics(run, samples, version, folder, manifest, arm):
    n_offset = n_missing = n_recovered = n_background = n_modified = 0
    n_original_observed = 0
    before_error = after_error = recovered_error = 0.0
    for sample in samples:
        meta = manifest["files"][sample]
        truth = folder / "evaluation_only" / (sample + ".npz")
        verify(truth, meta["truth"])
        with (
            np.load(truth, allow_pickle=False) as labels,
            np.load(run / sample / version / "coordinates.npz", allow_pickle=False) as coord,
        ):
            ref, offset, missing = labels["reference"], labels["offset"], labels["missing"]
            raw, final = coord["input"], coord[arm]
            if arm == "input":
                recovered = np.zeros_like(missing)
            elif "recovered" in coord:
                recovered = missing & coord["recovered"]
            else:
                # Earlier sealed bundles retained occupancy and remaining-missing masks.
                recovered = missing & coord["occupied"][None, :, None] & ~coord["remaining"]
            background = observed(raw) & ~offset
            n_offset += int(offset.sum())
            before_error += float(np.linalg.norm(raw[offset] - ref[offset], axis=-1).sum())
            after_error += float(np.linalg.norm(final[offset] - ref[offset], axis=-1).sum())
            n_missing += int(missing.sum())
            n_original_observed += int(observed(ref).sum())
            n_recovered += int(recovered.sum())
            recovered_error += float(np.linalg.norm(final[recovered] - ref[recovered], axis=-1).sum())
            n_background += int(background.sum())
            n_modified += int((np.any(final != raw, axis=-1) & background).sum())
    return dict(
        offset_positions=n_offset,
        offset_before_mean_px=before_error / n_offset if n_offset else None,
        offset_after_mean_px=after_error / n_offset if n_offset else None,
        missing_positions=n_missing,
        original_observed_positions=n_original_observed,
        actual_missing_pct=100 * n_missing / n_original_observed if n_original_observed else None,
        recovered=n_recovered,
        recovery_rate=n_recovered / n_missing if n_missing else None,
        recovered_mean_px=recovered_error / n_recovered if n_recovered else None,
        background_observations=n_background,
        background_changed=n_modified,
        background_change_rate=n_modified / n_background if n_background else None,
    )


def score(run, labels_path=None):
    run = Path(run).resolve()
    if run.parent.name != "workdir" or not run.is_dir():
        raise ValueError("Expected an experiment workdir/<run>")
    results = run.parent.parent / "results"
    results.mkdir(exist_ok=True)
    target = results / (run.name + ".json")
    if target.exists():
        raise FileExistsError(target)
    try:
        setup, pred, inputs = validate(run)
        spec = setup["experiment"]
        metrics = set(spec["metrics"])
        samples = spec["samples"]
        group_metrics = metrics & {"confusion", "top1", "mpca", "paired_flips"}
        y = None
        label_sha = None
        if group_metrics:
            if labels_path is None:
                raise ValueError("Selected metrics require a sample,label CSV")
            with Path(labels_path).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            labels = {r["sample"]: int(r["label"]) for r in rows}
            if len(labels) != len(rows) or not set(samples) <= labels.keys():
                raise ValueError("Missing or duplicate scoring sample")
            y = np.asarray([labels[s] for s in samples])
            label_sha = digest(Path(labels_path))
        summary = []
        for version, (folder, manifest) in inputs.items():
            entry = dict(version=version, identity=manifest["identity"], models={})
            if "coordinates" in metrics:
                entry["missing_sampling"] = manifest["request"]["condition"].get("operations", {}).get("missing")
                coordinate_arms = {
                    "input" if row["method"] == "input" else "repaired"
                    for row in pred["rows"]
                    if row["version"] == version
                }
                entry["coordinates"] = {
                    arm: coordinate_metrics(run, samples, version, folder, manifest, arm)
                    for arm in sorted(coordinate_arms)
                }
            for model in setup["recognizers"]:
                name = model["profile"]["id"]
                rows = [r for r in pred["rows"] if r["model"] == name and r["version"] == version]
                arms = {
                    arm: np.array([r["prediction"] for r in rows if r["method"] == arm])
                    for arm in dict.fromkeys(r["method"] for r in rows)
                }
                values: dict[str, object] = {}
                for arm, predictions in arms.items():
                    if group_metrics:
                        m, cm = measures(y, predictions, num_classes=len(pred["classes"]))
                        out = dict(n=m["n"], represented_classes=m["class_count"])
                        if "top1" in metrics:
                            out["top1_pct"] = m["accuracy_pct"]
                        if "mpca" in metrics:
                            out["mpca_pct"] = m["mpca_pct"]
                        if "confusion" in metrics:
                            out["confusion"] = cm.tolist()
                        values[arm] = out
                if "paired_flips" in metrics:
                    values["paired_flips"] = paired(y, arms["input"], arms["repaired"])
                if "prediction_changed" in metrics:
                    values["prediction_changed"] = int(np.sum(arms["input"] != arms["repaired"]))
                entry["models"][name] = values
            summary.append(entry)
        report = dict(
            run=f"workdir/{run.name}",
            seal_sha256=digest(run / "predictions_frozen.json"),
            labels_sha256=label_sha,
            classes=pred["classes"],
            metrics=spec["metrics"],
            rows=summary,
        )
        # Reserve publication so concurrent scorers cannot replace another report.
        with TemporaryDirectory(dir=results) as temp:
            staged = Path(temp) / "result.json"
            save(staged, report)
            os.link(staged, target)
    except Exception as exc:
        save(results / f"{run.name}-failure-{uuid4().hex}.json", dict(run=run.name, error=str(exc)))
        raise
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--labels", type=Path)
    args = p.parse_args()
    print(score(args.run, args.labels))


if __name__ == "__main__":
    main()
