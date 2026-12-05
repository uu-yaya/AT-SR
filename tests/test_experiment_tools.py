import unittest

import numpy as np

from utils.inputs import perturb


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
    def test_input_identity_ignores_method_but_binds_order_seed_and_condition(self):
        from pathlib import Path
        from types import SimpleNamespace
        from utils.inputs import location

        exp = SimpleNamespace(
            dataset={"units": "pixels"},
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
        from utils.score import score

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
