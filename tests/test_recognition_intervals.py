"""V13–14。边界用整数手算，不用 NumPy 百分位作为预期。"""

from fractions import Fraction
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from utils.experiment.scoring import recognition_bootstrap as boot
from utils.experiment.scoring import recognition_intervals as ci
from utils.experiment.inputs.recognition_plan import prepare
from utils.experiment.predict import recognition_probe
from utils.io import read, sha


class Bootstrap(unittest.TestCase):
    def test_order_repetitions_and_ranges(self):
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        counts = np.array([[2, 0], [1, 1], [0, 2]])
        boot.check(draws, counts, [2, 10], [2, 10])
        for bad in (
            draws.astype(bool),
            draws * 1.0,
            draws - 1,
            draws + 1,
            draws[:, 0],
            draws.astype("uint64") + 2**63,
        ):
            with self.assertRaises(ValueError):
                boot.check(bad, counts, [2, 10], [2, 10])
        for bad in (
            counts[:, ::-1],
            counts - 1,
            counts + 1,
            counts.astype(bool),
            counts * 1.0,
            np.array([[3, -1], [1, 1], [0, 2]]),
        ):
            with self.assertRaises(ValueError):
                boot.check(draws, bad, [2, 10], [2, 10])
        for v in ([10, 2], [2, 2], [2.0, 10], [True, 10]):
            with self.assertRaises(ValueError):
                boot.check(draws, counts, v, [2, 10])
        a = np.zeros((10, 1, 3), bool)
        b = a.copy()
        b[0] = True
        x = boot.both(a, b, [2] + [10] * 9, draws, counts, [2, 10])
        self.assertEqual(x["difference_pp"].ravel().tolist(), [100.0, 10.0, 0.0])
        self.assertEqual(x["sample_size"].tolist(), [2, 10, 18])

    def test_wrong_columns_before_sampling(self):
        with self.assertRaises(ValueError):
            boot.sample(list(reversed(range(16))))

    def test_exact_zero(self):
        for row in ([4, 32, -36], [6, 29, -35]):
            a = np.zeros((100, 1, 3), bool)
            b = a.copy()
            for d, value in enumerate(row):
                (a if value < 0 else b)[: abs(value), 0, d] = True
            x = boot.both(
                a, b, [2] * 100, np.zeros((1, 1), int), np.ones((1, 1), int), [2]
            )
            self.assertEqual(x["difference_pp"][0, 0], 0)
        raw = np.array([-39] * 250 + [1] * 9750)
        den = np.full(10000, 300)
        for values, position in ((raw, 0), (-raw, 1)):
            ends = boot.endpoints(values, den)
            self.assertEqual(ends[position], Fraction(0))
            self.assertEqual(boot.independent(values[::-1], den), ends)
            self.assertEqual(boot.direction(*ends), "includes_zero")
        self.assertEqual(boot.direction(Fraction(1, 10**16), 1), "increase")
        self.assertEqual(boot.direction(-1, Fraction(-1, 10**16)), "decrease")

    def test_only_48_and_no_prediction(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            p = prepare(out=out, request=["intervals"])
            doc = recognition_probe.run(
                Path(p["plan"]), plan_sha256=p["plan_sha256"], out=out
            )
            source = Path(doc["index"])
            with patch.object(recognition_probe, "forward", side_effect=AssertionError):
                data = ci.score(source, index_sha256=doc["index_sha256"], out=out)
                self.assertEqual(
                    (data["replicates_checked"], data["endpoints_checked"]),
                    (120000, 24),
                )
                self.assertGreater(data["without_all_classes"], 0)
                self.assertEqual(data["paired_refs"], 16044)
                entry = next(iter(read(source)["entries"].values()))
                Path(entry["path"]).unlink()
                with patch.object(ci, "labels", side_effect=AssertionError):
                    with self.assertRaises((OSError, ValueError)):
                        ci.score(source, index_sha256=sha(source), out=out)
