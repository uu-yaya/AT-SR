"""Run the installed wheel in an external temporary experiment against an archived real clip."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
from tempfile import TemporaryDirectory


import numpy as np
import yaml


def check_swapped_coordinates(run, score_command):
    """A new, internally sealed run must still match the clips used for inference."""
    with TemporaryDirectory() as temp:
        trial = Path(temp) / "workdir" / "swapped"
        shutil.copytree(run, trial)
        (trial.parent / "inputs").symlink_to(run.parent / "inputs", target_is_directory=True)
        paths = [trial / sample / "mixed/coordinates.npz" for sample in ("3-25020", "2-19915")]
        first, second = (path.read_bytes() for path in paths)
        paths[0].write_bytes(second)
        paths[1].write_bytes(first)
        receipt = trial / "predictions_frozen.json"
        seal = json.loads(receipt.read_bytes())
        for path in paths:
            seal["files"][str(path.relative_to(trial))] = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(seal))
        proc = subprocess.run([*score_command, str(trial), "--labels", str(trial / "absent.csv")],
                              capture_output=True, text=True)
        if proc.returncode == 0 or "coordinate binding" not in proc.stderr:
            raise AssertionError(f"Swapped coordinates reached label scoring: {proc.stderr}")


def check(project, baseline, independent, envdir, output, pilot_inputs=None):
    from utils.experiment.new_experiment import create
    from tests.migration_scoring import recount

    output.mkdir(parents=True, exist_ok=False)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "ATSR_VOLLEYBALL_RAW"}
    }

    def cmd(name, *args, **extra):
        subprocess.run(
            [str(envdir / "bin" / name), *map(str, args)], cwd=output, env={**env, **extra}, check=True
        )

    def read(path):
        return json.loads(path.read_bytes())

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    before = read(baseline / "predictions.json")
    for rel, expected in read(baseline / "predictions_frozen.json")["files"].items():
        assert sha(baseline / rel) == expected, rel
    cmd(
        "python",
        "-I",
        "-c",
        "import atsr,mpgcn,utils,sys; from importlib.util import find_spec;"
        "assert all(m.__file__.startswith(sys.prefix) for m in (atsr,mpgcn,utils));"
        "assert find_spec('experiments') is None and find_spec('evaluation') is None",
    )
    for module in ("volleyball.import_dataset", "mpgcn.prepare_source", "mpgcn.build_arrays",
                   "composer.prepare_model", "composer.build_training_stats"):
        cmd("python", "-I", "-m", "utils.prepare." + module, "--help")
    cmd("python", "-I", "-m", "utils.prepare.composer.prepare_model", "--project", project)
    assert not (envdir / "bin/atsr-evaluate").exists()
    name = "3-25020"
    archive_xy = np.load(baseline / name / "P5_s1/coordinates.npz")["input"]
    original = project / "data/volleyball"
    # Read the independently registered development masks, retaining the historical sample binding.
    if pilot_inputs is None:
        pilot_inputs = project.parent.parent / "pre-experiment/PAD-Pilot/runs/e1_v1/inputs"
    roster = pilot_inputs / "samples.json"
    masks = pilot_inputs / "evaluation_only/s1.npz"
    assert sha(roster) == "68c3bb9a50eebf2f9c69651d3e4e56a70eebf5fefd4ffa8f7f226def4393894f"
    assert sha(masks) == "0218caecc747bc79cae5745672dc5f151aba790ba1025463aa4f0bcd344ceb64"
    row_id = read(roster).index(name)
    with np.load(masks) as registered:
        missing = registered["S10"][row_id]
        offset = registered["weighted"][row_id].any(axis=-1) & ~missing
    with np.load(baseline / name / "P0/coordinates.npz") as original_case:
        reference = original_case["input"]
        reference_sha = hashlib.sha256(reference.tobytes()).hexdigest()
        frames, persons = original_case["frames"], original_case["persons"]
    assert missing.sum() == 412 and offset.sum() == 163
    np.testing.assert_array_equal(missing, np.any(reference != 0, axis=-1) & np.all(archive_xy == 0, axis=-1))
    np.testing.assert_array_equal(offset, (~missing) & (reference != archive_xy).any(axis=-1))
    replay = output / "evaluation_only" / "P5_s1.npz"
    replay.parent.mkdir()
    np.savez_compressed(replay, sample=name, version="P5_s1", split="official_train", adapter="volleyball_hrnet",
                        reference_sha256=reference_sha, frames=frames, persons=persons, xy=archive_xy,
                        missing=missing, offset=offset)
    comparisons = []
    independent_checks = read(independent)["checks"]
    independent_diffs = {}
    for version in ("P0", "P5_s1"):
        root = original
        condition_id = "original" if version == "P0" else version
        directory = output / version
        config = create(directory, project, name, "official_train")
        spec = yaml.safe_load(config.read_bytes())
        spec["keep_features"] = True
        if version == "P0":
            spec["samples"].append("2-19915")
            spec["conditions"].append(
                dict(
                    id="mixed",
                    seed=19,
                    operations=dict(
                        missing=dict(mode="part", length=3, percent=12), offset=dict(percent=2, pixels=35)
                    ),
                )
            )
        else:
            spec["conditions"] = [{"id": version, "replay": {name: {
                "path": os.path.relpath(replay, directory), "sha256": sha(replay)}}}]
        config.write_text(yaml.safe_dump(spec))
        cmd("atsr-inputs", "--experiment", config, ATSR_VOLLEYBALL_RAW=str(root))
        observable = next((directory / "workdir/inputs").glob(condition_id + "-*/" + name + ".npz"))
        with (root / "joints/3/25020.pickle").open("rb") as stream:
            joints = pickle.load(stream, encoding="latin1")
        with (root / "tracks_normalized.pkl").open("rb") as stream:
            tracks = pickle.load(stream, encoding="latin1")[(3, 25020)]
        with np.load(observable) as clip:
            frames = sorted(joints)
            np.testing.assert_array_equal(clip["frames"], frames)
            np.testing.assert_array_equal(clip["persons"], np.arange(12))
            np.testing.assert_array_equal(clip["joint_types"], [joints[t][..., 2] for t in frames])
            np.testing.assert_array_equal(clip["boxes"], [tracks[t] for t in frames])
            ball = np.loadtxt(root / "volleyball_ball_annotation/3/25020.txt", dtype=np.int64)
            np.testing.assert_array_equal(clip["ball"], ball[np.array(frames) - 25000])
        expected = np.load(baseline / name / version / "coordinates.npz")
        ids = None
        for mode in ("off", "temporary", "after_offsets", "both") if version == "P0" else ("off",):
            spec["debug"] = {k: [name] for k in ("temporary", "after_offsets") if mode in {k, "both"}}
            config.write_text(yaml.safe_dump(spec))
            # Deliberately hide the original source during prediction.
            cmd(
                "atsr-predict",
                "--experiment",
                config,
                "--run-name",
                mode,
                ATSR_VOLLEYBALL_RAW=str(output / "absent"),
            )
            run = directory / "workdir" / mode
            rec = read(run / "run.json")
            if ids is not None:
                assert ids == rec["input_versions"]
            ids = rec["input_versions"]
            rows = read(run / "predictions.json")
            assert rows["classes"] == before["classes"]
            for sample in spec["samples"]:
                for cond in spec["conditions"]:
                    case = run / sample / cond["id"]
                    for field in ("temporary", "after_offsets"):
                        assert (case / (field + ".npz")).is_file() == (sample in spec["debug"].get(field, []))
                    with np.load(case / "coordinates.npz") as co:
                        if mode != "off":
                            with np.load(
                                directory / "workdir/off" / sample / cond["id"] / "coordinates.npz"
                            ) as first:
                                for k in co.files:
                                    np.testing.assert_array_equal(co[k], first[k])
            if mode != "off":
                assert rows == read(directory / "workdir/off/predictions.json")
            case = run / name / condition_id
            with np.load(case / "coordinates.npz") as actual:
                for k in expected.files:
                    np.testing.assert_array_equal(actual[k], expected[k])
                if mode == "off":
                    np.save(directory / "observed.npy", actual["input"])
            if mode == "off":
                cmd("atsr-repair", directory / "observed.npy", directory / "repair.npz")
                with np.load(directory / "repair.npz") as single:
                    np.testing.assert_array_equal(single["coordinates"], expected["repaired"])
                    np.testing.assert_array_equal(single["M_remain"], expected["remaining"])
            for ref in (r for r in before["rows"] if r["version"] == version):
                row = next(
                    r
                    for r in rows["rows"]
                    if r["sample"] == name
                    and r["version"] == condition_id
                    and (r["model"], r["method"]) == (ref["model"], ref["method"])
                )
                for key in (
                    "frames",
                    "persons",
                    "ball_sha256",
                    "boxes_sha256",
                    "coordinate_sha256",
                    "features_sha256",
                    "prediction",
                ):
                    assert row[key] == ref[key], key
                diff = float(np.max(np.abs(np.array(ref["logits"]) - row["logits"])))
                tol = 0.0002 if row["model"] == "mpgcn_epoch50" else 0.00001
                assert diff <= tol, (row, diff)
                if mode == "off":
                    if (version, row["model"], row["method"]) == ("P0", "composer_original", "input"):
                        native = independent_checks["composer"]["native_logits"]
                    elif (version, row["model"], row["method"]) == (
                        "P5_s1",
                        "mpgcn_epoch50",
                        "repaired_rmfm",
                    ):
                        native = independent_checks["mpgcn"]["reference_logits"]
                    else:
                        native = None
                    if native is not None:
                        independent_diff = float(np.max(np.abs(np.asarray(native) - row["logits"])))
                        assert independent_diff <= tol
                        independent_diffs[row["model"]] = independent_diff
                    comparisons.append(
                        dict(
                            input=version,
                            model=row["model"],
                            method=row["method"],
                            max_abs=diff,
                            tolerance=tol,
                            prediction=row["prediction"],
                            features=row["features_sha256"],
                        )
                    )
        for model_id in ("mpgcn_epoch50", "composer_original"):
            cmd("atsr-predict", "--experiment", config, "--run-name", model_id,
                "--recognizer", model_id, ATSR_VOLLEYBALL_RAW=str(output / "absent"))
            solo = directory / "workdir" / model_id
            assert read(solo / "run.json")["input_versions"] == ids
            assert read(solo / "predictions.json")["rows"] == [
                row for row in rows["rows"] if row["model"] == model_id]
        # Read activity labels only after predictions have been sealed.
        label_path = directory / "evaluation_only" / "labels.csv"
        label_path.parent.mkdir()
        classes = before["classes"]
        with label_path.open("w", newline="") as table:
            writer = csv.writer(table)
            writer.writerow(["sample", "label"])
            for sample in spec["samples"]:
                vid, frame = sample.split("-")
                code = next(
                    line.split()[1]
                    for line in (original / "videos" / vid / "annotations.txt").read_text().splitlines()
                    if line.split()[0] == frame + ".jpg"
                ).replace("-", "_")
                writer.writerow([sample, classes.index(code)])
        cmd("atsr-score", directory / "workdir/off", "--labels", label_path)
        scores = read(directory / "results/off.json")
        for condition_result in scores["rows"]:
            assert "missing_sampling" in condition_result
            for arm in condition_result["coordinates"].values():
                assert {"actual_missing_pct", "original_observed_positions"} <= arm.keys()
        recount(directory / "workdir/off", label_path, scores)
        if version == "P5_s1":
            p5_scores = scores["rows"][0]["coordinates"]
            for arm, metrics in p5_scores.items():
                assert metrics["missing_positions"] == 412 and metrics["offset_positions"] == 163
                assert metrics["recovered"] == (412 if arm == "repaired" else 0)
                expected_xy = expected[arm]
                np.testing.assert_allclose(metrics["offset_after_mean_px"],
                    np.linalg.norm(expected_xy[offset] - reference[offset], axis=-1).mean())
        if version == "P0":
            check_swapped_coordinates(directory / "workdir/off", [str(envdir / "bin/atsr-score")])
            spec.update(
                methods=["input"],
                model_controls={},
                debug={},
                metrics=["coordinates", "top1", "confusion", "mpca"],
            )
            config.write_text(yaml.safe_dump(spec))
            cmd(
                "atsr-predict",
                "--experiment",
                config,
                "--run-name",
                "baseline-only",
                ATSR_VOLLEYBALL_RAW=str(output / "absent"),
            )
            raw_run = directory / "workdir/baseline-only"
            assert all(s["repairs"] == 0 for s in read(raw_run / "run.json")["shared"])
            cmd("atsr-score", raw_run, "--labels", label_path)
            raw_scores = read(directory / "results/baseline-only.json")
            recount(raw_run, label_path, raw_scores)
            assert all(set(g["coordinates"]) == {"input"} for g in raw_scores["rows"])
    return dict(
        sample=name,
        separate_and_joint_model_rows_equal=True,
        installed_preparation_help_entries=5,
        historical_P5_coordinates=p5_scores,
        historical_scoring_masks_sha256=sha(masks),
        coordinate_arrays_equal=True,
        native_types_boxes_ball_equal=True,
        independently_recounted_coordinates_confusions_flips=True,
        swapped_coordinates_rejected_before_labels=True,
        original_observation_denominators_checked=True,
        input_only_repairs=0,
        all_debug_combinations_equal=True,
        debug_selected_clips=1,
        scope_check_clips=2,
        independent_max_abs=independent_diffs,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "baseline", "independent", "envdir", "output"):
        p.add_argument("--" + arg, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--pilot-inputs", type=lambda s: Path(s).resolve())
    args = p.parse_args()
    report = check(**vars(args))
    (args.output / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
