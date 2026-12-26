"""弱监督排球封存与八类评分。输入、模型和标签均为合成值。"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.experiment.volleyball_weak.runner import recognition as rec
from utils.io import read, sha


class Stub:
    def __call__(self, x):
        return torch.nn.functional.one_hot(x[:, 0].long(), 8).float(), None


class FakeInputs:
    def __init__(self, path, stage, enabled):
        assert stage in ("predict", "score") and enabled is True
        self.stage = stage
        self.stamp = sha(path)
        self.keys = {"test": [f"{i % 16}-{i}" for i in range(17)]}

    def reader(self, split):
        assert self.stage == "predict" and split == "test"
        return lambda k: int(k.split("-")[-1]) % 8

    def labels(self, split):
        assert self.stage == "score" and split == "test"
        return np.arange(17) % 8


class WeakRecognition(unittest.TestCase):
    def test_closed(self):
        for auth in (False, 1, True):
            with self.assertRaises(ValueError):
                rec.predict(
                    verification=None,
                    training_dir=None,
                    output=None,
                    device="cpu",
                    authorize_predict=auth,
                )
            with self.assertRaises(ValueError):
                rec.score(
                    verification=None,
                    training_dir=None,
                    predictions=None,
                    output=None,
                    authorize_score=auth,
                )

    def test_full_plan_with_blank_logits(self):
        _, versions, pairs = rec.matrix.load()
        rows = rec._comparison_rows(versions, pairs)
        self.assertEqual((len(versions), len(pairs), len(rows)), (218, 125, 351))
        for (c, d, a, b), (i, j) in rows.items():
            for m, ix in ((a, i), (b, j)):
                self.assertEqual(
                    versions[ix], ("C0", 0, m) if m == "Clean-Ref" else (c, d, m)
                )
        with self.assertRaises(ValueError):
            rec._comparison_rows(versions[:-1], pairs)
        with self.assertRaises(ValueError):
            rec._comparison_rows(versions, pairs + pairs[:1])
        states = list(
            rec._three_states(np.array([0, 1]), np.zeros((len(versions), 2)), versions)
        )
        self.assertTrue(states)
        self.assertTrue(all(r["condition"] not in ("C0", "C14") for r in states))

    def test_balanced_and_unbalanced_accuracy(self):
        x = np.arange(9) % 8
        y = x.copy()
        y[-1] = 1
        m = rec.metrics(x, y)
        self.assertEqual(m["confusion"][0][1], 1)
        self.assertAlmostEqual(m["MCA"], 800 / 9)
        self.assertAlmostEqual(m["MPCA"], 93.75)
        self.assertIsNone(rec.metrics(x[:4], y[:4])["MPCA"])
        with self.assertRaises(ValueError):
            rec.metrics(x, np.full_like(y, 8))

    def test_paired_video_resampling_and_flips(self):
        y = np.array([0, 0, 0, 0])
        a = np.array([[1, 1, 1, 0], [2, 0, 0, 0], [0, 0, 0, 1]])
        b = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]])
        keys = ["2-0", "2-1", "2-2", "10-0"]
        group, weights = rec._clusters(keys, 20261226)
        self.assertEqual(weights.shape, (10000, 2))
        np.testing.assert_array_equal(group, [0, 0, 0, 1])
        np.testing.assert_array_equal(weights.sum(1), 2)
        m = rec._compare(y, a, b, (group, weights))
        self.assertEqual(m["PF"], [3, 0, 1])
        self.assertEqual(m["NF"], [1, 0, 0])
        self.assertEqual(m["wrong_to_different_wrong"], [0, 1, 0])
        self.assertEqual(m["delta_MCA_pp"], [50, 0, 25])
        self.assertEqual(m["mean_pp"], 25)
        # 同一视频在三轮各被抽中相同次数。视频 10 的净变化恰好抵消。
        np.testing.assert_allclose(m["CI95_pp"], [0, 100 / 3])

    def test_eight_states(self):
        versions = [
            ("C0", 0, "Clean-Ref"),
            ("C1", 1, "Unrepaired"),
            ("C1", 1, "AT-SR-W"),
        ]
        pred = np.array([1 - ((np.arange(8) >> bit) & 1) for bit in (2, 1, 0)])
        (state,) = rec._three_states(np.zeros(8, int), pred, versions)
        self.assertEqual(set(state["counts"].values()), {1})
        self.assertEqual((state["PF"], state["NF"]), (2, 2))

    def test_score_after_seal_only(self):
        versions = (("C0", 0, "Clean-Ref"), ("C0", 0, "AT-SR-W")) + tuple(
            ("C1", d, m) for d in (1, 2, 3) for m in ("Unrepaired", "AT-SR-W")
        )
        pairs = (
            ("C0", "Clean-Ref", "AT-SR-W"),
            ("C1", "Unrepaired", "AT-SR-W"),
            ("C1", "Clean-Ref", "Unrepaired"),
        )

        def provider(reader, split):
            def make(key, condition, draw, method):
                return np.array(
                    [(reader(key) + (method == "Unrepaired")) % 8], np.float32
                )

            return make

        with TemporaryDirectory() as temp, ExitStack() as stack:
            base = Path(temp)
            grant = base / "verify" / "toy"
            grant.parent.mkdir()
            grant.write_text("synthetic")
            (base / "train").mkdir()
            (base / "train/trained.json").write_text("synthetic")
            stack.enter_context(
                patch.multiple(
                    rec,
                    Inputs=FakeInputs,
                    STREAM_SHAPE=(1,),
                    selected=lambda *args: (Stub(), "stub"),
                )
            )
            stack.enter_context(
                patch.multiple(
                    rec.matrix,
                    load=lambda: (dict(bootstrap_seed=20261226), versions, pairs),
                    provider=provider,
                )
            )
            common = dict(verification=grant, training_dir=base / "train")
            folder = base / "pred"
            seal = rec.predict(
                **common, output=folder, device="cpu", authorize_predict=True
            )
            self.assertFalse(read(seal)["activity_labels_opened"])
            args = dict(**common, predictions=folder, authorize_score=True)
            report = read(rec.score(**args, output=base / "review"))
            self.assertEqual(report["pairs"][1]["PF"], [17, 17, 17])
            self.assertEqual(report["pairs"][1]["CI95_pp"], [100.0, 100.0])
            self.assertEqual(report["three_states"][0]["counts"]["101"], 17)
            self.assertEqual(report["seal"], sha(seal))
            with (folder / "scores.npy").open("ab") as stream:
                stream.write(b"changed")
            with patch.object(FakeInputs, "labels", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    rec.score(**args, output=base / "must-not-exist")
            self.assertFalse((base / "must-not-exist").exists())
