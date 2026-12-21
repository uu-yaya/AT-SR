"""原始右腕和球坐标均为合成读数。"""

import unittest
from math import acos, pi
import numpy as np

from mpgcn.dataset.atsr_feeders.volleyball import build_features
from utils.experiment.predict.rmfm import features
from utils.experiment.scoring.rmfm import audit, available, dependencies, trace


class Mask(unittest.TestCase):
    def setUp(self):
        self.slots = np.arange(12) == 0
        self.x = np.zeros((20, 12, 17, 2))
        self.x[:, 0, :, 0] = 90
        self.x[:, 0, 10, 0] = 123
        self.m = np.zeros(self.x.shape[:-1], bool)
        self.m[:2, 0, 10] = True
        self.ball = np.zeros((20, 2))
        self.ball[:, 0] = np.arange(20) * 15 + 120

    def run_window(self):
        valid = self.slots[None, :, None] & ~self.m
        return features(self.x, valid, self.m, self.slots, self.ball)

    def test_trajectory(self):
        f = self.run_window()
        clean = self.x.copy()
        clean[:2, 0, 10, 0] = [100, 105]
        a = build_features(clean, self.ball)
        b, c = f["pre"], f["post"]
        self.assertTrue(np.array_equal(f["converted"], self.m))
        self.assertEqual(self.x[0, 0, 10, 0], 123)
        self.assertEqual(f["human"][0, 0, 10, 0], 0)
        self.assertEqual((b[0, 2, 0, 10, 0], c[0, 2, 0, 10, 0]), (-90, 0))
        self.assertFalse(np.shares_memory(b, c))
        for i, expected in ((2, [20, 120, 0]), (3, [10, 15, 0])):
            self.assertEqual([x[i, 0, 0, 17, 0] for x in (a, b, c)], expected)
        self.assertAlmostEqual(b[2, 2, 0, 17, 0], acos(120 / 120.0001))
        np.testing.assert_array_equal(c[2, 2:, 0, 17, 0], pi / 2)
        np.testing.assert_array_equal(c, build_features(f["human"], self.ball, self.m))
        self.assertTrue(audit(b, c, self.m, self.slots)["ok"])

    def test_graph(self):
        self.m[0, 0, 0] = True
        d = dependencies(self.m, self.slots)
        self.assertFalse(d[1, :, :, 17].any())
        self.assertTrue(d[0, 2, 0, 17])
        self.assertFalse(d[0, 0, 0, 17])
        self.assertTrue(d[2, :, 0, 17].all())
        self.assertEqual(trace("B", 3, 0, 17)["axes"], (0, 1))
        self.assertEqual(trace("J", 3, 1, 35)["human"], ((1, 1, 0),))
        self.assertEqual(trace("M", 0, 0, 17)["human"], ((0, 0, 10), (1, 0, 10)))
        self.assertEqual(trace("M", 2, 0, 17)["ball"], (0, 2))
        self.assertEqual(trace("V", 2, 0, 17)["human"], ())
        self.assertFalse(trace("V", 0, 18, 17)["defined"])
        self.assertFalse(d[:, :, :, 18:].any())
        self.assertEqual(d[3, 0, 0, 17], 1)
        self.assertFalse(d[[1, 3], :, 18:].any())

    def test_required_frames(self):
        self.ball[1] = 0
        observed = np.ones_like(self.m)
        valid = available(observed, self.slots, self.ball)
        self.assertTrue(valid[3, 2, 0, 17])
        self.assertFalse(valid[3, 0, 0, 17])
        for t in (0, 2):
            ball = self.ball.copy()
            ball[t] = 0
            self.assertFalse(available(observed, self.slots, ball)[3, 2, 0, 17])
        observed = np.ones_like(self.m)
        observed[2, 0, 10] = False
        self.assertFalse(available(observed, self.slots, self.ball)[3, 2, 0, 17])
        self.ball[1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.run_window()

    def test_all_defined(self):
        self.m.fill(False)
        f = self.run_window()
        d = audit(f["pre"], f["post"], self.m, self.slots)
        self.assertTrue(d["ok"])
        self.assertEqual(d["defined"], [[720, 720], [648, 648]] * 2)
        self.assertEqual(np.sum(d["dependent"]), 0)
        f["post"][1, 0, 18, 1, 0] = 1
        self.assertFalse(audit(f["pre"], f["post"], self.m, self.slots)["ok"])
        self.x[7, 0, 1, 0] = np.inf
        with self.assertRaises(ValueError):
            self.run_window()

    def test_native_and_injected_share_mask_but_not_reference(self):
        f = self.run_window()
        loc = [(0, 2, 0, 10), (1, 0, 0, 10)]
        dep = dependencies(self.m, self.slots)
        self.assertEqual(sum(int(dep[k]) for k in loc), 2)
        self.assertEqual(
            sum(int(abs(f["pre"][k][0] - f["post"][k][0]) > 1e-6) for k in loc), 1
        )
        for native, n in [(False, 2), (True, 0)]:
            original = ~self.m if native else np.ones_like(self.m)
            eligible = available(original, self.slots, self.ball)
            self.assertEqual(sum(int(eligible[k]) for k in loc), n)

    def test_table57(self):
        f = self.run_window()
        p, q = f["pre"], f["post"]
        p[0, 0, 0, 10, 0] = np.inf
        p[0, 1, 0, 0, 0] = np.nan
        q[0, 0, 0, 0, 0] += 2e-6
        q[0, 1, 0, 10, 0] = 1e-6
        q[2, 0, 0, 17, 0] = np.inf
        q[2, 1, 0, 17, 0] = 1
        q[2, 2, 0, 17, 0] = 0
        q[2, 3, 0, 17, 0] = np.nan
        report = audit(p, q, self.m, self.slots)
        self.assertFalse(report["ok"])
        for name in ("independent", "angle", "pixel"):
            row = report["checks"][name]
            self.assertEqual((row["violations"], row["unavailable"]), (1, 1))
        self.assertEqual(report["checks"]["pixel"]["bad"], [[2, 1, 0, 17]])
        self.assertEqual(report["invalid_pre"], [[0, 0, 0, 10], [0, 1, 0, 0]])
        self.assertEqual(report["changed"][0][0], 0)
