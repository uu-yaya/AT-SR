"""Regenerate the 15 P3–P7 versions of the 773 development clips through atsr-inputs."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import yaml

from tests.verify_paired_experiment import ROOT, prepare, versions, write
from utils.experiment.new_experiment import create
from utils.io import read, save, sha


def verify(out, pilot):
    out.mkdir(parents=True, exist_ok=False)
    archive = pilot / "inputs"
    roster = read(archive / "samples.json")
    registration = read(archive / "inputs.json")
    assert registration["group"] == "development" and len(set(roster)) == len(roster) == 773
    assert len({name.split("-")[0] for name in roster}) == 8
    example = yaml.safe_load((ROOT / "experiments/examples/paired-volleyball.yaml").read_bytes())
    rule = example["pair_groups"]
    assert rule["weighted"]["weights"] == read(pilot / "calibrate/calibration.json")["joint_weights"]
    path = create(out / "development", ROOT, None, "official_train")
    spec = yaml.safe_load(path.read_bytes())
    conditions = []
    gap = {n: c["operations"] for n, c in zip(("P4", "P5", "P6"), example["conditions"])}
    for draw in (1, 2, 3):
        for p, magnitude, gap_source in (
            ("P3", 1, "P4"), ("P4", 2, "P4"), ("P5", 2, "P5"), ("P6", 2, "P6"), ("P7", 1, "P5")
        ):
            conditions.append(dict(id=f"{p}_s{draw}", draw=draw, magnitude=magnitude,
                                   operations=gap[gap_source], pair_group="weighted"))
    spec.update(samples=roster, conditions=conditions, pair_groups=rule, recognizers=[], methods=["input"],
                model_controls={}, metrics=["coordinates"])
    write(path, spec)
    prepare(path)
    generated = versions(path)
    report = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  roster_sha256=sha(archive / "samples.json"), registration_sha256=sha(archive / "inputs.json"),
                  config_sha256=sha(path), samples=len(roster), videos=8, clip_versions=0, versions={})
    for draw in (1, 2, 3):
        truth_path = archive / f"evaluation_only/s{draw}.npz"
        assert sha(truth_path) == registration["truth_sha256"][truth_path.name]
        with np.load(truth_path) as truth:
            diffs = truth["weighted"]
            gaps = {key: truth[key] for key in ("S10", "P20")}
        for p, gap_key in (("P3", None), ("P4", None), ("P5", "S10"), ("P6", "P20"), ("P7", "S10")):
            version = f"{p}_s{draw}"
            coords_path = archive / "observations" / (version + ".npy")
            assert sha(coords_path) == registration["versions"][version]
            coords = np.load(coords_path, mmap_mode="r")
            folder, manifest = generated[version]
            assert manifest["request"]["samples"] == roster
            totals = dict(xy=0, missing=0, offset=0, direction=0)
            for i, sample in enumerate(roster):
                mask = gaps[gap_key][i] if gap_key else np.zeros(diffs.shape[1:-1], dtype=bool)
                with (np.load(folder / f"{sample}.npz") as obs,
                      np.load(folder / "evaluation_only" / f"{sample}.npz") as actual):
                    differences = dict(
                        xy=int((obs["xy"] != coords[i]).any(-1).sum()),
                        missing=int((actual["missing"] != mask).sum()),
                        offset=int((actual["offset"] != diffs[i].any(-1)).sum()),
                        direction=int((actual["direction"] != diffs[i]).any(-1).sum()),
                    )
                if any(differences.values()):
                    raise AssertionError((version, sample, differences))
                for key, count in differences.items():
                    totals[key] += count
            report["versions"][version] = dict(samples=len(roster), differences=totals,
                                                input_identity=manifest["identity"],
                                                archive_sha256=registration["versions"][version])
            report["clip_versions"] += len(roster)
    assert report["clip_versions"] == 11595
    save(out / "replay.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=ROOT.parent.parent / "pre-experiment/PAD-Pilot/runs/e1_v1")
    args = parser.parse_args()
    verify(args.output.resolve(), args.pilot.resolve())
