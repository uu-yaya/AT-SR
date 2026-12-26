"""NBA 九类识别。仅使用合成名册、分数和图特征，不读取真实数据。"""

from contextlib import ExitStack
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.experiment.nba import recognition as rec, training as tr
from utils.io import read, save


class NBAProtocol(unittest.TestCase):
    def test_closed(self):
        with patch.object(tr, "_manifest", side_effect=AssertionError):
            for phase in ("eval", "test", "../test", "unlisted"):
                with self.assertRaises(ValueError):
                    tr.roster(phase)
            with self.assertRaises(ValueError):
                tr.native_clip("0-0", split="test", authorize_test=1)
            with self.assertRaises(ValueError):
                tr.train(output=None, device="cpu")
            with self.assertRaises(ValueError):
                rec.predict(
                    training_dir=None,
                    output=None,
                    device="cpu",
                    plan=[],
                    pairs=[],
                    feature_provider=None,
                )
            with self.assertRaises(ValueError):
                rec.score(predictions=None, output=None, plan=[], pairs=[])

    def test_best(self):
        self.assertEqual(tr.best_epoch([0, 114, 104, 114]), 2)
        self.assertEqual(tr.best_epoch([0, 0]), 1)
        for counts in ([], [1529], [1.0], [-1]):
            with self.assertRaises(ValueError):
                tr.best_epoch(counts)

    def test_training_only(self):
        with patch.object(tr, "roster", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                tr._Clips(Path("."), "test")

    def test_roster_split_guard(self):
        tr._allowed.cache_clear()
        try:
            with (
                patch.object(tr, "roster", return_value=("10-1",)),
                patch.object(tr, "read", side_effect=AssertionError),
            ):
                with self.assertRaises(ValueError):
                    tr.native_clip("20-1", split="validation")
        finally:
            tr._allowed.cache_clear()

    def test_validation_cache(self):
        rng = np.random.default_rng(7)
        native = (rng.random((72, 12, 17, 2)), rng.random((72, 12, 17)), rng.random((72, 2, 3)))
        record = "1-1:" + ":".join(map(tr.bits, native)) + "\n"
        expected = hashlib.sha256(record.encode()).hexdigest()
        with (
            TemporaryDirectory() as tmp,
            patch.object(tr, "roster", return_value=("1-1",)),
            patch.object(tr, "_annotations", side_effect=AssertionError),
            patch.object(tr, "native_clip", return_value=native),
            patch.dict(tr.NATIVE_IDS, {"validation": expected}),
        ):
            clip = tr._Clips(Path(tmp), "validation")
            self.assertEqual(len(clip), 1)
            x, index = clip[0]
            self.assertEqual(index, 0)
            np.testing.assert_array_equal(x, tr.build_features(*native).astype(np.float32))
            native[0][0, 0, 0, 0] += 1
            with TemporaryDirectory() as corrupted, self.assertRaises(ValueError):
                tr._Clips(Path(corrupted), "validation")

    def test_validation_scores(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = []
            for epoch in (1, 2, 3):
                path = folder / f"validation-{epoch:02}.npy"
                np.save(path, np.zeros((1528, 9), dtype=np.float32))
                log.append(dict(epoch=epoch, validation_sha256=tr.sha(path)))
            tr._verify_validation(folder, log)
            middle = folder / "validation-02.npy"
            middle.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Validation seal"):
                tr._verify_validation(folder, log)
            for bad in (np.zeros((1528, 8)), np.zeros((1527, 9)), np.full((1528, 9), np.nan)):
                np.save(middle, bad)
                log[1]["validation_sha256"] = tr.sha(middle)
                with self.assertRaisesRegex(ValueError, "Invalid validation"):
                    tr._verify_validation(folder, log)
            middle.unlink()
            with self.assertRaisesRegex(ValueError, "Validation seal"):
                tr._verify_validation(folder, log)

    def test_forged_manifest(self):
        with TemporaryDirectory() as tmp, patch.object(tr, "SPLIT", Path(tmp)):
            save(Path(tmp) / "split.json", {"version": "fake"})
            with self.assertRaises(ValueError):
                tr.roster("validation")

    def test_native_network_forward(self):
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.inference_mode(), torch.random.fork_rng(devices=[]):
                x = torch.zeros((1, *tr.STREAM_SHAPE))
                logits, _ = tr.network().eval()(x)
                self.assertEqual(tuple(logits.shape), (1, 9))
                self.assertTrue(torch.isfinite(logits).all())
        finally:
            torch.set_num_threads(old)


class NineClasses(unittest.TestCase):
    def test_percentages(self):
        y = np.array([*range(9), 8, 8])
        pred = y.copy()
        pred[0] = pred[8] = 5
        m = rec.metrics(y, pred)
        self.assertAlmostEqual(m["MCA"], 900 / 11)
        self.assertAlmostEqual(m["MPCA"], 100 * (7 + 2 / 3) / 9)
        self.assertEqual(m["confusion"][8][5], 1)
        self.assertIsNone(rec.metrics(y[:8], pred[:8])["MPCA"])
        for bad in ([9], [-1], [1.0]):
            with self.assertRaises(ValueError):
                rec.metrics([0], bad)

    def test_all_eight_states(self):
        codes = np.repeat(np.arange(8), np.arange(1, 9))
        y = np.ones(len(codes), int)
        plan = [
            ("C0", 0, "Clean-Ref"),
            ("C5", 2, "Unrepaired"),
            ("C5", 2, "AT-SR-N"),
            ("C14", 2, "AT-SR-N"),
        ]
        pred = np.stack([codes >> 2, (codes >> 1) & 1, codes & 1, y])
        rows = list(rec._three_states(y, pred, plan))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["counts"], {f"{i:03b}": i + 1 for i in range(8)})
        self.assertEqual((rows[0]["PF"], rows[0]["NF"]), (8, 10))
        self.assertEqual(list(rec._three_states(y, pred[1:], plan[1:])), [])

    def test_game_resampling(self):
        clusters = rec._clusters(["a-1", "a-2", "b-1"], 32)
        # Duplicate games retain all clips, including unequal game sizes.
        a = np.array([[1, 1, 0], [0, 1, 1], [1, 1, 1]])
        b = np.array([[0, 0, 1], [1, 1, 0], [2, 1, 1]])
        result = rec._compare(np.zeros(3, int), a, b, clusters)
        self.assertEqual(result["PF"], [2, 1, 0])
        self.assertEqual(result["NF"], [1, 1, 0])
        self.assertEqual(result["changed"], [3, 2, 1])
        self.assertAlmostEqual(result["mean_pp"], 100 / 9)
        self.assertEqual(clusters[1].shape, (10000, 2))
        np.testing.assert_allclose(result["CI95_pp"], [0, 100 / 6])

    def test_incomplete_plan(self):
        for bad in ([], [("C2", 1, "B")], [("C0", 1, "B")], [("C0", 0, "A")] * 2):
            with self.assertRaises(ValueError):
                rec._plan(bad)
        versions = rec._plan([("C0", 0, "Clean-Ref"), *(("C3", d, "B") for d in (1, 2, 3))])
        pairs = rec._comparison_indices(versions, [("C3", "Clean-Ref", "B")])
        self.assertEqual(list(pairs.values()), [([0] * 3, [1, 2, 3])])


class SyntheticSeal(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(TemporaryDirectory()))
        self.keys = tuple(f"{g}-1" for g in range(30))
        self.plan = [("C0", 0, "Clean-Ref"), ("C0", 0, "AT-SR-N")]
        self.pairs = [("C0", "Clean-Ref", "AT-SR-N")]

        def model(x):
            return x, None

        stack.enter_context(patch.object(rec, "roster", return_value=self.keys))
        stack.enter_context(patch.object(rec, "STREAM_SHAPE", (9,)))
        stack.enter_context(patch.object(rec, "selected", return_value=(model, "fixture")))
        self.labels = stack.enter_context(
            patch.object(rec, "_annotations", return_value=np.arange(30) % 9)
        )

    def generate(self):
        def features(key, c, d, method):
            label = int(key.split("-")[0]) % 9
            return np.eye(9)[label if method == "AT-SR-N" else 0]

        rec.predict(
            training_dir=None,
            output=self.base / "sealed",
            plan=self.plan,
            pairs=self.pairs,
            feature_provider=features,
            device="cpu",
            authorize_test=True,
        )
        self.labels.assert_not_called()

    def score(self):
        return rec.score(
            predictions=self.base / "sealed",
            output=self.base / "results",
            plan=self.plan,
            pairs=self.pairs,
            authorize_test=True,
        )

    def test_workflow(self):
        self.generate()
        r = read(self.score())
        self.labels.assert_called_once_with(self.keys)
        self.assertEqual(r["versions"][1]["MPCA"], 100)
        self.assertEqual(r["pairs"][0]["PF"], [26])
        self.assertEqual(r["pairs"][0]["NF"], [0])

    def test_scoring_states(self):
        self.plan.extend(("C5", d, m) for d in (1, 2, 3) for m in ("Unrepaired", "AT-SR-N"))
        self.pairs.append(("C5", "Unrepaired", "AT-SR-N"))
        self.generate()
        report = read(self.score())
        self.assertEqual(len(report["three_states"]), 3)
        for row in report["three_states"]:
            self.assertEqual(row["condition"], "C5")
            self.assertEqual(row["counts"]["001"], 26)
            self.assertEqual(row["counts"]["111"], 4)
            self.assertEqual(sum(row["counts"].values()), 30)
            self.assertEqual(row["PF"], report["pairs"][1]["PF"][row["draw"] - 1])

    def test_feature_tolerance(self):
        def features(key, c, d, method):
            x = np.zeros(9, dtype=np.float64)
            if method == "AT-SR-N":
                x[1] = 5e-7 if int(key.split("-")[0]) % 2 else 1.1e-6
            return x

        rec.predict(
            training_dir=None,
            output=self.base / "sealed",
            plan=self.plan,
            pairs=self.pairs,
            feature_provider=features,
            device="cpu",
            authorize_test=True,
        )
        report = read(self.score())
        self.assertEqual(report["pairs"][0]["changed_features"], [15])
        self.assertTrue(report["review_required"])
        self.assertEqual(len(report["flip_review"]), 15)
        self.assertTrue(
            all(r["status"] == "independent_replay_required" for r in report["flip_review"])
        )

    def test_received_float32_and_reverse_dependency(self):
        self.pairs.append(("C0", "AT-SR-N", "Clean-Ref"))

        def features(key, c, d, method):
            x = np.zeros(9)
            x[4] = 1024 + (2e-6 if method == "AT-SR-N" else 0)
            return x

        rec.predict(
            training_dir=None,
            output=self.base / "sealed",
            plan=self.plan,
            pairs=self.pairs,
            feature_provider=features,
            device="cpu",
            authorize_test=True,
        )
        report = read(self.score())
        self.assertEqual([p["changed_features"] for p in report["pairs"]], [[0], [0]])
        self.assertTrue(np.load(self.base / "sealed/feature_equal.npy").all())

    def test_feature_masks_corrupted(self):
        self.generate()
        path = self.base / "sealed/feature_changes.npy"
        path.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            self.score()
        self.labels.assert_not_called()

    def test_identical_input_flip(self):
        self.generate()
        folder = self.base / "sealed"
        seal = read(folder / "seal.json")
        path = folder / "scores.npy"
        values = np.load(path)
        # Clip zero has identical float32 features. Simulate an inconsistent predictor.
        values[1, 0, 8] = 2
        np.save(path, values)
        seal["files"]["scores.npy"] = tr.sha(path)
        save(folder / "seal.json", seal)
        with self.assertRaisesRegex(ValueError, "identical input"):
            self.score()
        self.labels.assert_not_called()

    def test_tamper(self):
        self.generate()
        with (self.base / "sealed/scores.npy").open("ab") as f:
            f.write(b"changed")
        with self.assertRaises(ValueError):
            self.score()
        self.labels.assert_not_called()

    def test_reordered_plan(self):
        self.generate()
        self.plan.reverse()
        with self.assertRaises(ValueError):
            self.score()
        self.labels.assert_not_called()
