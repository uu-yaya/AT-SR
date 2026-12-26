"""共同窗口合成核验。无原始骨架、活动标签或正式数据访问。"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1] / "experiments/volleyball-weak/common20"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import calibrate
    import paired


class Common20(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((HERE / "protocol.yaml").read_bytes())
        self.xy = np.zeros((20, 12, 17, 2), dtype=np.float64)
        self.xy[:, :2] = np.random.default_rng(5).uniform(150, 200, (20, 2, 17, 2))
        self.xy[:, :2, 11:13, 1] += 50
        self.xy[5:8, 1, 7] = 0
        self.xy[12, 0, 10] += 150

    def test_calibration_strict_boundary_and_domain(self):
        tied = np.ones(201)
        tied[-1] = 2
        row = calibrate.fit(tied)
        self.assertEqual((row["threshold"], row["alarms"], row["equal"]), (1, 1, 200))
        vals, stats = calibrate.measure(self.xy)
        self.assertEqual(len(vals), 16 * 2 * 17 - 3)
        self.assertEqual((vals > 0).sum(), stats["peaks"])
        self.assertGreater((vals == 0).sum(), 0)
        with self.assertRaises(ValueError):
            calibrate.fit(np.array([np.nan]))

    def test_uniform_pool_and_reused_draws(self):
        def batch(source):
            return {
                (condition, draw): (x, m, o)
                for condition, draw, x, m, o, _ in paired.inputs(
                    self.xy, "0-95", source, self.cfg
                )
            }

        ws, fs = map(batch, ("WS-20", "FS-20"))
        self.assertEqual(len(ws), 22)
        self.assertFalse(np.array_equal(ws["C3", 1][2], fs["C3", 1][2]))
        for i in range(1, 4):
            x, m, o = ws["C3", i]
            self.assertEqual(o.sum(), 27)
            self.assertFalse(o[:2].any() or o[-2:].any() or m.any())
            self.assertFalse((o[1:] & o[:-1]).any())
            self.assertFalse(o[5:8, 1, 7].any())
            for c, miss, base in (
                ("C5", "C1", "C4"),
                ("C6", "C2", "C4"),
                ("C7", "C1", "C3"),
            ):
                modified, mask, target = ws[c, i]
                np.testing.assert_array_equal(o, target)
                np.testing.assert_array_equal(mask, ws[miss, i][1])
                self.assertFalse((mask & target).any())
                np.testing.assert_array_equal(modified[o], ws[base, i][0][o])
            np.testing.assert_allclose(
                ws["C4", i][0][o] - self.xy[o], 2 * (x[o] - self.xy[o])
            )

    def test_only_corrupted_xy_for_repair_and_native_exclusion(self):
        clean = self.xy.copy()
        raw = clean.copy()
        raw[:, 1, 7] = 0
        artificial = (raw != clean).any(-1)
        results = paired.predict(raw, {"V": calibrate.V, "R": 0.7})
        self.assertEqual(len(results), 5)
        for state in results.values():
            stats = paired.score(
                clean, artificial, np.zeros_like(artificial), np.ones(12), state
            )
            self.assertEqual(
                (
                    stats["native"],
                    stats["artificial"],
                    stats["filled"],
                    stats["evaluable"],
                ),
                (3, 17, 0, 0),
            )
            self.assertEqual(stats["background"], 20 * 2 * 17 - 20)
        np.testing.assert_array_equal(
            results["AT-SR-R"]["alarm"], results["Naive-Rep-R"]["alarm"]
        )

    def test_tracking_diagnostic_only(self):
        ids = np.zeros((20, 12), int)
        ids[5:, 2] = 1
        ambiguous = np.zeros(20, bool)
        ambiguous[9] = True
        group = paired.identity(ids, ambiguous)
        np.testing.assert_array_equal(np.flatnonzero(group[:, 2] == 1), [4, 5])
        np.testing.assert_array_equal(
            np.flatnonzero(group[:, 2] == 2), [0, 8, 9, 10, 19]
        )
        self.assertEqual(group[4, 4], 0)
