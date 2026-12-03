"""Score a completed prediction bundle in a separate process."""
import argparse
import csv
from pathlib import Path

import numpy as np

from atsr.recognizers.profiles import digest, verify
from evaluation.io import read, save
from evaluation.metrics import measures, paired


def score(directory, labels_path=None):
    out = Path(directory)
    frozen = read(out/"predictions_frozen.json")
    for name, expected in frozen["files"].items():
        verify(out/name,expected)
    setup = read(out/"run.json")
    pred = read(out/"predictions.json")
    if len(pred["rows"]) != frozen["rows"]:
        raise ValueError("Prediction count differs from the receipt")
    metrics = setup["experiment"]["metrics"]
    labels = None
    if set(metrics) & {"paired_flips","top1","mpca"}:
        if labels_path is None:
            raise ValueError("The chosen metrics require a scoring label table")
        with Path(labels_path).open(newline="") as f:
            data = list(csv.DictReader(f))
        labels = {row["sample"]:int(row["label"]) for row in data}
        if len(labels) != len(data):
            raise ValueError("Duplicate scoring sample IDs")
    samples = setup["experiment"]["samples"]
    y = None if labels is None else np.asarray([labels[s] for s in samples])
    if y is not None and np.any((y<0) | (y>=len(pred["classes"]))):
        raise ValueError("Scoring label outside the configured class order")
    result = []
    for spec in setup["experiment"]["perturbations"]:
        for params in setup["recognizers"]:
            name = params["profile"]["id"]
            rows = [r for r in pred["rows"] if r["model"]==name and r["version"]==spec["id"]]
            arms = {}
            for arm in sorted({r["method"] for r in rows}):
                part = [r for r in rows if r["method"]==arm]
                if [r["sample"] for r in part] != samples:
                    raise ValueError("Incomplete or misordered pairs")
                arms[arm] = np.array([r["prediction"] for r in part])
            summary = dict(version=spec["id"],model=name,n=len(samples))
            if "prediction_changed" in metrics:
                summary["prediction_changed"] = int(np.sum(arms["input"]!=arms["repaired"]))
            if "paired_flips" in metrics:
                summary["paired_coordinate_flips"] = paired(y,arms["input"],arms["repaired"])
            if set(metrics) & {"top1","mpca"}:
                summary["methods"] = {}
                for key, prediction in arms.items():
                    values,_ = measures(y,prediction,num_classes=len(pred["classes"]))
                    entry = dict(represented_classes=values["class_count"])
                    if "top1" in metrics:
                        entry["top1_pct"] = values["accuracy_pct"]
                    if "mpca" in metrics:
                        entry["mpca_pct"] = values["mpca_pct"]
                    summary["methods"][key] = entry
            result.append(summary)
    path = out/"scores"
    path.mkdir(exist_ok=False)
    save(path/"metrics.json",dict(metrics=metrics,rows=result,prediction_receipt_sha256=digest(out/"predictions_frozen.json"),
                                 labels_sha256=digest(Path(labels_path)) if labels is not None else None))
    return path/"metrics.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--labels",type=Path)
    args = parser.parse_args()
    print(score(args.directory,args.labels))
