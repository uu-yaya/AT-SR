"""Issue 18 engineering acceptance; only the named development clips enter predictions."""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import yaml

from utils.experiment.config import Experiment
from utils.experiment.inputs.build import prepared_version
from utils.experiment.new_experiment import create
from utils.io import bits, read, save, sha
from utils.readers.volleyball import Volleyball

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "3-25020"
MODEL = "mpgcn_epoch50"
EXPECTED = {
    "P4_s1": "50880a86679a62c7cc8d19779c4db949b47a8fcec18ebe2415d01eec45fd5854",
    "P5_s1": "85e81b75d57b1d196190a7aabfd66532c75af79d7381d0661eb5ebf43008af12",
    "P6_s1": "83208b77c58008effdabc9580f6bcb299cddd40d9652225ad8e22eb686a441a6",
}


def write(path, config):
    path.write_text(yaml.safe_dump(config, sort_keys=False))


def cli(path, name, *args, fail=False, env=None):
    cmd = [str(Path(sys.executable).parent / name), *map(str, args)]
    r = subprocess.run(cmd, cwd=path.parent, env=env, capture_output=True, text=True)
    if (r.returncode == 0) == fail:
        raise AssertionError(f"{name} exited {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r.stderr if fail else r.stdout


def prepare(path, **kwargs):
    return cli(path, "atsr-inputs", "--experiment", path, **kwargs)


def versions(path):
    exp = Experiment.read(path)
    return {c["id"]: prepared_version(exp, c) for c in exp.spec["conditions"]}


def historical(out, pilot):
    example = yaml.safe_load((ROOT / "experiments/examples/paired-volleyball.yaml").read_bytes())
    path = create(out / "historical", ROOT, SAMPLE, "official_train")
    spec = yaml.safe_load(path.read_bytes())
    spec.update(
        conditions=example["conditions"],
        pair_groups=example["pair_groups"],
        recognizers=[],
        model_controls={},
        metrics=["coordinates"],
    )
    write(path, spec)
    calibration = pilot / "calibrate/calibration.json"
    assert spec["pair_groups"]["weighted"]["weights"] == read(calibration)["joint_weights"]
    prepare(path)
    actual = versions(path)
    # The generator has already published every input before the independent archive is opened.
    archive = pilot / "inputs"
    roster = archive / "samples.json"
    i = read(roster).index(SAMPLE)
    truth_path = archive / "evaluation_only/s1.npz"
    assert sha(truth_path) == "0218caecc747bc79cae5745672dc5f151aba790ba1025463aa4f0bcd344ceb64"
    receipt = dict(
        sample=SAMPLE,
        draw=1,
        master_seed=27001,
        calibration_sha256=sha(calibration),
        roster_sha256=sha(roster),
        truth_sha256=sha(truth_path),
        versions={},
    )
    with np.load(truth_path) as archived:
        direction = archived["weighted"][i]
        for name, key in zip(EXPECTED, [None, "S10", "P20"]):
            folder, manifest = actual[name]
            missing = np.zeros(direction.shape[:-1], bool) if key is None else archived[key][i]
            frozen = np.load(archive / "observations" / (name + ".npy"), mmap_mode="r")[i]
            with (
                np.load(folder / (SAMPLE + ".npz")) as shared,
                np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as truth,
            ):
                differences = dict(
                    xy=int((shared["xy"] != frozen).any(-1).sum()),
                    offset=int((truth["offset"] != direction.any(-1)).sum()),
                    direction=int((truth["direction"] != direction).any(-1).sum()),
                    missing=int((truth["missing"] != missing).sum()),
                )
                assert not any(differences.values()), (name, differences)
                assert bits(shared["xy"]) == EXPECTED[name] == bits(frozen)
                assert (
                    truth["offset"].sum() == 163
                    and truth["missing"].sum() == {None: 0, "S10": 412, "P20": 200}[key]
                )
                receipt["versions"][name] = dict(
                    differences=differences,
                    xy_sha256=bits(frozen),
                    offset=int(truth["offset"].sum()),
                    missing=int(missing.sum()),
                    raw_sha256=bits(truth["reference"]),
                    input_identity=manifest["identity"],
                    generator=manifest["request"]["generator"],
                    observable=manifest["files"][SAMPLE],
                )
    return path, receipt


def predict(path, name):
    cli(path, "atsr-predict", "--experiment", path, "--run-name", name)
    return path.parent / "workdir" / name


def scoring_case(out):
    sample = "3-81940"
    path = create(out / "residual", ROOT, sample, "official_train")
    spec = yaml.safe_load(path.read_bytes())
    spec["recognizers"] = spec["recognizers"][:1]
    spec["comparisons"] = {
        MODEL: [
            dict(baseline=left, candidate=right)
            for left, right in [
                ("input", "repaired_rmfm"),
                ("repaired", "repaired_rmfm"),
                ("input", "repaired"),
            ]
        ]
    }
    spec["metrics"] += ["prediction_changed"]
    exp = Experiment.read(path)
    reader = Volleyball(exp)
    clip = reader.read(sample)
    mask = np.zeros(clip.xy.shape[:-1], bool)
    mask[:, :, 9] = np.any(clip.xy[:, :, 9] != 0, axis=-1)
    xy = clip.xy.copy()
    xy[mask] = 0
    archive = path.parent / "wrist.npz"
    np.savez(
        archive,
        sample=sample,
        version="wrist",
        split=spec["split"],
        adapter=exp.dataset["adapter"],
        reference_sha256=bits(clip.xy),
        frames=clip.frames,
        persons=clip.persons,
        xy=xy,
        missing=mask,
        offset=np.zeros_like(mask),
    )
    spec["conditions"] = [dict(id="wrist", replay={sample: dict(path=archive.name, sha256=sha(archive))})]
    write(path, spec)
    prepare(path)
    run = predict(path, "check")
    seal = sha(run / "predictions_frozen.json")
    rows = read(run / "predictions.json")["rows"]
    preds = {r["method"]: int(np.argmax(r["logits"])) for r in rows}
    assert len(rows) == 3 and preds["repaired"] != preds["repaired_rmfm"], preds
    with np.load(run / sample / "wrist/coordinates.npz") as coords:
        assert coords["remaining"].sum() == mask.sum() > 0
    assert rows[1]["coordinate_sha256"] == rows[2]["coordinate_sha256"]
    annotation = reader.root / "videos/3/annotations.txt"
    label_name = next(
        line.split()[1] for line in annotation.read_text().splitlines() if line.split()[0] == "81940.jpg"
    ).replace("-", "_")
    label = read(run / "predictions.json")["classes"].index(label_name)
    labels = path.parent / "labels.csv"
    labels.write_text(f"sample,label\n{sample},{label}\n")
    cli(path, "atsr-score", run, "--labels", labels)
    report = read(path.parent / "results/check.json")["rows"][0]
    actual_pairs = report["models"][MODEL]["comparisons"]
    assert [{k: p[k] for k in ("baseline", "candidate")} for p in actual_pairs] == spec["comparisons"][MODEL]
    checks = []
    for pair in report["models"][MODEL]["comparisons"]:
        l, r = preds[pair["baseline"]], preds[pair["candidate"]]
        assert pair["seal_sha256"] == seal and pair["n"] == 1 and pair["input_identity"] == report["identity"]
        assert pair["prediction_changed"] == int(l != r)
        counts = dict(
            wrong_to_correct=int(l != label and r == label),
            correct_to_wrong=int(l == label and r != label),
            both_correct=int(l == r == label),
            both_wrong=int(l != label and r != label),
            wrong_to_different_wrong=int(l != label and r != label and l != r),
            prediction_changed=int(l != r),
            prediction_unchanged=int(l == r),
            net_correct=int(r == label) - int(l == label),
        )
        assert all(pair["paired_flips"][key] == v for key, v in counts.items())
        checks.append(dict(baseline=pair["baseline"], candidate=pair["candidate"], **counts))
    # Re-seal a deliberately incomplete fixture. Labels are absent on this path.
    invalid = run.parent / "incomplete"
    shutil.copytree(run, invalid)
    prediction = read(invalid / "predictions.json")
    prediction["rows"] = [r for r in prediction["rows"] if r["method"] != "repaired_rmfm"]
    save(invalid / "predictions.json", prediction)
    broken = read(invalid / "predictions_frozen.json")
    broken["rows"] = len(prediction["rows"])
    broken["files"]["predictions.json"] = sha(invalid / "predictions.json")
    save(invalid / "predictions_frozen.json", broken)
    missing_side_error = cli(
        path, "atsr-score", invalid, "--labels", path.parent / "absent.csv", fail=True
    ).splitlines()[-1]
    assert (
        "repaired_rmfm" in missing_side_error and sample in missing_side_error and MODEL in missing_side_error
    )
    spec["recognizers"].append(
        yaml.safe_load(create(out / "incompatible", ROOT, sample, "official_train").read_text())[
            "recognizers"
        ][1]
    )
    spec["comparisons"]["composer_original"] = [dict(baseline="input", candidate="repaired_rmfm")]
    write(path, spec)
    unsupported_error = prepare(path, fail=True).splitlines()[-1]
    assert "composer_original" in unsupported_error and "repaired_rmfm" in unsupported_error
    del spec["comparisons"]["composer_original"]
    spec["recognizers"].pop()
    write(path, spec)
    return dict(
        sample=sample,
        remaining=int(mask.sum()),
        missing_side=missing_side_error,
        unsupported=unsupported_error,
        predictions=preds,
        label=label_name,
        seal_sha256=seal,
        archive_sha256=sha(archive),
        raw_sha256=bits(clip.xy),
        model=MODEL,
        weight_sha256=read(run / "run.json")["recognizers"][0]["actual_weight_sha256"],
        comparisons=checks,
    )


def run_copy(out, tag, spec):
    path = create(out / tag, ROOT, SAMPLE, "official_train")
    copied = copy.deepcopy(spec)
    # All sibling experiments have the same relative paths to source assets.
    write(path, copied)
    return path


def snapshot(path):
    return {name: manifest["identity"] for name, (_, manifest) in versions(path).items()}


def replay_draws(out, path):
    spec = yaml.safe_load(path.read_text())
    for member in list(spec["conditions"]):
        spec["conditions"].append({**member, "draw": 2, "id": member["id"].replace("_s1", "_s2")})
    first = run_copy(out, "draws", spec)
    prepare(first)
    expected = snapshot(first)
    fingerprints = {}
    for name, (folder, _) in versions(first).items():
        with np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as truth:
            fingerprints[name] = {k: bits(truth[k]) for k in ("missing", "offset", "direction")}
    for i in (1, 2):
        assert len({fingerprints[f"{p}_s{i}"]["direction"] for p in ("P4", "P5", "P6")}) == 1
    assert fingerprints["P4_s1"]["offset"] != fingerprints["P4_s2"]["offset"]
    spec["conditions"].reverse()
    reversed_path = run_copy(out, "reversed", spec)
    prepare(reversed_path)
    assert snapshot(reversed_path) == expected
    for name, (folder, _) in versions(reversed_path).items():
        with np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as truth:
            assert all(bits(truth[k]) == digest for k, digest in fingerprints[name].items())
    impossible = yaml.safe_load(path.read_text())
    impossible["conditions"][1]["operations"]["missing"]["percent"] = 100
    bad = run_copy(out, "exhausted", impossible)
    err = prepare(bad, fail=True).strip().splitlines()[-1]
    assert "draw 1" in err and "target 163" in err and "positions 0" in err, err
    assert not list(bad.parent.glob("workdir/inputs/*/manifest.json"))
    return dict(draws=fingerprints, fresh_reversed_ids_equal=True, insufficient=err)


def cache_cases(out, path):
    spec = yaml.safe_load(path.read_text())
    first = snapshot(path)
    old = {k: (folder, sha(folder / "manifest.json")) for k, (folder, _) in versions(path).items()}
    prepare(path)
    assert first == snapshot(path)
    # A second installation represents a generator release with the same numerical output.
    package = out / "source-copy" / "utils"
    shutil.copytree(ROOT / "utils", package, ignore=shutil.ignore_patterns("__pycache__"))
    with (package / "readers/clip.py").open("a") as source:
        source.write("\n# Reproducibility fixture: a separately fingerprinted implementation.\n")
    env = {**os.environ, "PYTHONPATH": str(package.parent)}
    prepare(path, env=env)
    second = snapshot(path)
    second_manifest = versions(path)
    assert all(second[k] != v for k, v in first.items())
    run = predict(path, "prepared-by-second-install")
    pred = read(run / "run.json")["input_versions"]
    assert all(
        pred[k]["identity"] == second[k]
        and pred[k]["generator"] == second_manifest[k][1]["request"]["generator"]
        for k in second
    )
    cli(path, "atsr-score", run)
    assert read(path.parent / "results/prepared-by-second-install.json")["labels_sha256"] is None
    spec["conditions"][1]["operations"]["missing"]["percent"] = 18
    write(path, spec)
    prepare(path, env=env)
    third = snapshot(path)
    assert all(third[k] != second[k] for k in third)
    assert all(sha(folder / "manifest.json") == check for folder, check in old.values())
    return dict(
        original=first,
        second_implementation=second,
        changed_missing_rule=third,
        reuse_identical=True,
        old_manifests_intact=True,
        independent_coordinate_score=True,
        prepared_and_prediction_ids=pred,
        predictions_sha256=sha(run / "predictions_frozen.json"),
    )


def import_cases(out, original_spec, archive17):
    # Use the already accepted #17 input, bound to actual masks and original sample identity.
    archive_file = archive17 / "real-clip/evaluation_only/P5_s1.npz"
    historic = archive17 / "real-clip/P5_s1/workdir/off"
    registration = read(ROOT / "docs/migration/issue-17/acceptance.json")
    assert (
        sha(historic / "predictions_frozen.json")
        == registration["prediction_seals"]["P5_s1/workdir/off/predictions_frozen.json"]
    )
    assert (
        sha(historic / "predictions.json")
        == read(historic / "predictions_frozen.json")["files"]["predictions.json"]
    )
    from utils.experiment.scoring.score import validate

    _, old_predictions, old_inputs = validate(historic)
    condition = old_inputs["P5_s1"][1]["request"]["condition"]
    assert sha(archive_file) == condition["replay"][SAMPLE]["sha256"]
    path = create(out / "import", ROOT, SAMPLE, "official_train")
    spec = yaml.safe_load(path.read_bytes())
    spec["conditions"] = [
        dict(id="P5_s1", replay={SAMPLE: dict(path=str(archive_file), sha256=sha(archive_file))})
    ]
    write(path, spec)
    prepare(path)
    identity = snapshot(path)
    prepare(path)
    assert snapshot(path) == identity
    run = predict(path, "imported")
    before = old_predictions["rows"]
    after = read(run / "predictions.json")["rows"]
    assert len(after) == len(before) == 5 and before == after
    frozen = read(run / "run.json")
    old_setup = read(historic / "run.json")
    assert old_setup["pad_parameters_sha256"] == frozen["pad_parameters_sha256"]
    weights = {m["profile"]["id"]: m["actual_weight_sha256"] for m in frozen["recognizers"]}
    assert weights == {m["profile"]["id"]: m["actual_weight_sha256"] for m in old_setup["recognizers"]}
    assert all(m["actual_weight_sha256"] == m["profile"]["weight_sha256"] for m in frozen["recognizers"])
    with np.load(archive_file) as data:
        changed = dict(data)
    idx = tuple(map(int, np.argwhere(changed["offset"])[0]))
    with np.load(archive17 / "real-clip/P0/workdir/off" / SAMPLE / "original/coordinates.npz") as raw:
        changed["xy"][idx] = raw["input"][idx]
    wrong = path.parent / "invalid.npz"
    np.savez(wrong, **changed)
    spec["conditions"][0]["replay"][SAMPLE] = dict(path=str(wrong), sha256=sha(wrong))
    write(path, spec)
    err = prepare(path, fail=True).strip().splitlines()[-1]
    assert SAMPLE in err and str(idx) in err and "unchanged marked offset" in err
    manifest_count = len(list(path.parent.glob("workdir/inputs/*/manifest.json")))
    assert manifest_count == 1
    # Independent mixed-condition generator covered by #17; no official test split enumeration required.
    ref = read(ROOT / "docs/migration/issue-17/acceptance.json")["dataset_replay"]["replay"]
    independent = run_copy(out, "ordinary", original_spec)
    spec = yaml.safe_load(independent.read_text())
    spec.pop("pair_groups")
    spec["conditions"] = [ref["condition"]]
    write(independent, spec)
    prepare(independent)
    folder, _ = versions(independent)["mixed"]
    with (
        np.load(folder / (SAMPLE + ".npz")) as obs,
        np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as tr,
    ):
        hashes = {
            k: bits(v) for k, v in dict(xy=obs["xy"], missing=tr["missing"], offset=tr["offset"]).items()
        }
    assert hashes == ref["array_sha256"]
    return (
        dict(
            valid_archive_sha256=sha(archive_file),
            forged_archive_sha256=sha(wrong),
            rejected_at=idx,
            diagnostic=err,
            published_manifest_count=manifest_count,
        ),
        dict(
            imported_input=identity,
            archived_rows_equal=len(after),
            original_seal_sha256=sha(historic / "predictions_frozen.json"),
            historical_manifest_schema=old_inputs["P5_s1"][1]["request"]["schema"],
            max_logit_difference=0,
            independent_arrays=hashes,
            weight_sha256=weights,
            pad_parameters_sha256=frozen["pad_parameters_sha256"],
            repair_config_sha256=frozen["config_sha256"][frozen["experiment"]["repair"]],
            historical_generator_sha256=frozen["input_versions"]["P5_s1"]["generator"][
                "historical_generator_sha256"
            ],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pilot", type=Path, default=ROOT.parent.parent / "pre-experiment/PAD-Pilot/runs/e1_v1"
    )
    parser.add_argument("--archive17", type=Path, default=ROOT.parent / "archives/issue-17_2ca3b5e")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    path, first = historical(out, args.pilot.resolve())
    save(out / "A.json", first)
    original = yaml.safe_load(path.read_text())
    save(out / "B.json", replay_draws(out, path))
    save(out / "C.json", scoring_case(out))
    d, f = import_cases(out, original, args.archive17.resolve())
    save(out / "D.json", d)
    save(out / "E.json", cache_cases(out, path))
    save(out / "F.json", f)


if __name__ == "__main__":
    main()
