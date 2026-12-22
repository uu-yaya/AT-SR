import unittest
import numpy as np
from utils.experiment.inputs.recognition_cases import template
from utils.experiment.predict import recognition_paths as paths
from utils.experiment.scoring import (
    recognition_gaps as gaps,
    recognition_paths as checks,
)


class Gaps(unittest.TestCase):
    def test_first_last_and_interior(self):
        original = template("linear")
        x = {k: v.copy() for k, v in original.items()}
        x["observed"][[0, 5, 6, 19], 0, 3] = False
        d = paths.build("Mask-Only", x)
        d["logits"] = np.zeros(8, np.float32)
        checks.inspect("Mask-Only", d)
        self.assertTrue(d["dependencies"][0, 0, 5, 7 * 18 + 9])
        p = gaps.pairs(original, x, x["xy"], x["observed"])
        self.assertEqual(p["total"], 19 * 34 - 2)
        self.assertEqual(p["groups"]["enter"]["n"], 2)
        self.assertEqual(p["groups"]["leave"]["n"], 2)
        self.assertEqual(p["groups"]["inside"]["n"], 1)
        self.assertEqual(p["groups"]["other"]["n"], p["total"] - 5)
        self.assertIn([18, 0, 3], p["groups"]["enter"]["indices"])
        self.assertEqual(sum(q["unfilled"] for q in p["groups"].values()), 5)
        d["pre"][0, 0, 5, 0, 0] += 1e-8
        with self.assertRaises(ValueError):
            checks.inspect("Mask-Only", d)

    def test_deltas(self):
        vals = np.array([2.0, 0.0])
        self.assertEqual(gaps.metrics(vals, np.zeros(2))["mae"], 1.0)
        self.assertIsNone(gaps.metrics(vals[:0], vals[:0])["mae"])
