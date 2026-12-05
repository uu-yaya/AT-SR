import unittest

import numpy as np

from utils.experiment.inputs.build import perturb


class ExperimentInputTests(unittest.TestCase):
    def test_repeatable_selective_modifications(self):
        raw = np.arange(20 * 2 * 17 * 2, dtype=float).reshape(20, 2, 17, 2) + 1
        raw[:, 1] = 0
        original = raw.copy()
        ops = dict(missing=dict(mode="point", percent=10), offset=dict(percent=5, pixels=100))
        first, missing, offset = perturb(raw, ops, 123)
        second, *_ = perturb(raw, ops, 123)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.any(missing & offset))
        self.assertFalse(np.any((missing | offset)[:, 1]))
        self.assertTrue(missing.any() and offset.any())
        np.testing.assert_allclose(np.linalg.norm(first[offset] - raw[offset], axis=-1), 100)
        self.assertFalse(np.array_equal(first, perturb(raw, ops, 124)[0]))


class InputBindingTests(unittest.TestCase):
    def test_prepared_version_is_verified_without_rebuilding_arrays(self):
        import pickle
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from utils.experiment.inputs.build import prepare, location

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "3-25020.pickle"
            joints = np.ones((12, 17, 3))
            source.write_bytes(pickle.dumps({t: joints for t in range(25010, 25030)}))
            ball = root / "3-25020.txt"
            np.savetxt(ball, np.ones((41, 2)), fmt="%d")
            condition = dict(id="gap", seed=42, operations={"missing": {"mode": "point", "percent": 10}})
            exp = SimpleNamespace(
                root=root, directory=root, models=[],
                spec=dict(samples=["3-25020"], split="train", conditions=[condition]),
                dataset=dict(raw_root=".", pose_file="{video}-{clip}.pickle", ball_file="{video}-{clip}.txt",
                             boxes_file="boxes.pkl", frame_offsets=[-10, 10], person_ids=list(range(12)),
                             ball_frame_count=41, ball_first_offset=-20),
            )
            (root / "videos/3").mkdir(parents=True)
            (root / "videos/3/annotations.txt").write_text("25020.jpg label\n")
            exp.dataset.update(adapter="volleyball_hrnet", layout="COCO17", splits={"train": [3]}, fields=["ball_xy"])
            prepare(exp)
            folder = location(exp, condition)
            with patch("numpy.savez_compressed", side_effect=AssertionError("Input was rebuilt")):
                prepare(exp)
                original_ball = ball.read_bytes()
                ball.write_bytes(original_ball + b"\n")
                with self.assertRaises(ValueError):
                    prepare(exp)
                ball.write_bytes(original_ball)
                (folder / "evaluation_only/3-25020.npz").write_bytes(b"damaged")
                with self.assertRaises(ValueError):
                    prepare(exp)

    def test_input_identity_ignores_method_but_binds_order_seed_and_condition(self):
        from pathlib import Path
        from types import SimpleNamespace
        from utils.experiment.inputs.build import location

        exp = SimpleNamespace(
            dataset={"units": "pixels", "adapter": "volleyball_hrnet"},
            directory=Path("."),
            spec={"split": "official_train", "samples": ["3-25020", "2-19915"], "methods": ["input"]},
        )
        condition = dict(id="point", seed=1, operations={"missing": {"mode": "point", "percent": 10}})
        original = location(exp, condition)
        exp.spec["methods"] = ["repaired"]
        self.assertEqual(original, location(exp, condition))
        self.assertNotEqual(original, location(exp, {**condition, "seed": 2}))
        self.assertNotEqual(original, location(exp, {**condition, "operations": {}}))
        exp.spec["samples"].reverse()
        self.assertNotEqual(original, location(exp, condition))

    def test_part_gap_samples_a_single_anatomical_unit(self):
        raw = np.ones((20, 1, 17, 2))
        result, missing, offset = perturb(raw, {"missing": {"mode": "part", "length": 4, "percent": 20}}, 1)
        active = np.flatnonzero(missing.any(axis=(1, 2)))
        self.assertEqual(len(active), 4)
        np.testing.assert_array_equal(np.diff(active), [1, 1, 1])
        self.assertIn(int(missing.sum()), [12, 20])
        self.assertTrue(np.all(result[missing] == 0))
        self.assertFalse(offset.any())


class SealedScoringTests(unittest.TestCase):
    def test_incomplete_or_reordered_matrix_precedes_label_access(self):
        import tempfile
        from pathlib import Path
        import yaml
        from utils.io import save, sha
        from utils.experiment.scoring.score import score

        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "workdir" / "trial"
            run.mkdir(parents=True)
            samples = ["3-25020", "2-19915"]
            spec = dict(
                samples=samples,
                conditions=[{"id": "clean"}],
                methods=["input"],
                metrics=["top1"],
                model_controls={},
                debug={},
            )
            profile = {"id": "model", "adapter": "adapter"}
            setup = dict(
                experiment=spec,
                dataset={"classes": ["a", "b"]},
                recognizers=[{"profile": profile}],
                repair={},
            )
            save(run / "run.json", setup)
            (run / "effective.yaml").write_text(yaml.safe_dump({**setup, "recognizers": [profile]}))
            (run / "run.log").touch()
            files = ["run.log", "effective.yaml", "predictions.json", "run.json"]
            for sample in samples:
                path = run / sample / "clean" / "coordinates.npz"
                path.parent.mkdir(parents=True)
                path.touch()
                files.append(str(path.relative_to(run)))
            rows = [dict(sample=s, version="clean", model="model", method="input") for s in reversed(samples)]
            save(run / "predictions.json", dict(classes=["a", "b"], rows=rows))
            save(run / "predictions_frozen.json", dict(rows=2, files={n: sha(run / n) for n in files}))
            with self.assertRaisesRegex(ValueError, "misordered"):
                score(run, Path(temp) / "missing_labels.csv")
            (run / "predictions.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "指纹"):
                score(run, Path(temp) / "missing_labels.csv")
            results = Path(temp) / "results"
            self.assertFalse((results / "trial.json").exists())
            self.assertEqual(len(list(results.glob("*failure*.json"))), 2)


class RecoveryCoverageTests(unittest.TestCase):
    def test_entirely_erased_players_have_no_successful_recoveries(self):
        import tempfile
        from pathlib import Path
        from atsr import repair_window
        from utils.io import sha
        from utils.experiment.scoring.coordinates import coordinate_metrics

        ref = np.ones((20, 12, 17, 2))
        ref[:, -1] = 0  # This slot was empty before the experiment.
        xy, missing, offset = perturb(ref, {"missing": {"mode": "point", "percent": 100}}, 0)
        repaired = repair_window(xy)
        self.assertEqual(int(missing.sum()), 3740)
        self.assertFalse(repaired.missing_recovered.any())
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            case = root / "run" / "3-25020" / "gap"
            case.mkdir(parents=True)
            (root / "evaluation_only").mkdir()
            truth = root / "evaluation_only/3-25020.npz"
            np.savez(truth, reference=ref, missing=missing, offset=offset)
            np.savez(
                case / "coordinates.npz",
                input=xy,
                repaired=repaired.coordinates,
                recovered=repaired.missing_recovered,
                occupied=repaired.pad.occupied,
                remaining=repaired.M_remain,
            )
            scores = coordinate_metrics(
                root / "run",
                ["3-25020"],
                "gap",
                root,
                {"files": {"3-25020": {"truth": sha(truth)}}},
                "repaired",
            )
            self.assertEqual(scores["missing_positions"], 3740)
            self.assertEqual(scores["original_observed_positions"], 3740)
            self.assertEqual(scores["actual_missing_pct"], 100.0)
            self.assertEqual(scores["recovered"], 0)
            self.assertIsNone(scores["recovered_mean_px"])


class ArmIdentityTests(unittest.TestCase):
    def test_reject_alias_of_same_clip(self):
        import tempfile
        from pathlib import Path
        import yaml
        from utils.experiment.new_experiment import create
        from utils.experiment.config import Experiment

        with tempfile.TemporaryDirectory() as tmp:
            path = create(Path(tmp) / "e", Path(__file__).resolve().parents[1], "3-25020", "official_train")
            spec = yaml.safe_load(path.read_bytes())
            spec["samples"].append("03-25020")
            path.write_text(yaml.safe_dump(spec))
            with self.assertRaises(ValueError):
                Experiment.read(path)
