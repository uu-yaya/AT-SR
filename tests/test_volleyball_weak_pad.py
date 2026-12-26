"""WS-41 训练标定。全部样本为合成片段，无真实标签或模型。"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from utils.experiment.predict.calibration import calibrate
from utils.io import sha

PAD = Path(__file__).resolve().parents[1] / "experiments/volleyball-weak/pad"
with patch.object(sys, "path", [str(PAD), *sys.path]):
    from ws_trace import measure, trace, location, plan
    from independent import check_native
    from fit import collect, curves


def sample():
    xy = np.zeros((41, 12, 17, 2))
    xy[:, 0, :, 0] = 3
    xy[:, 0, :, 1] = 10
    xy[:, 0, [11, 12], 1] = 20
    return xy


class WeakPadTest(unittest.TestCase):
    def test_real_centre_range_and_peak_ties(self):
        xy = sample()
        xy[[2, 38], 0, 9, 0] += 20
        xy[20:22, 0, 10, 0] += 20
        z = trace(xy)
        check_native(xy, z)
        self.assertEqual(z["can"].shape, (37, 12, 17))
        self.assertEqual(z["can"].sum(), 37 * 17)
        self.assertEqual(z["peak"][:, 0, 9].nonzero()[0].tolist(), [0, 36])
        # 四个连续同分的二阶差分，首点胜出。
        self.assertEqual(z["peak"][:, 0, 10].nonzero()[0].tolist(), [17])
        self.assertEqual(z["score"][0, 0, 9], 2.0)
        z["peak"][0, 0, 9] = False
        with self.assertRaisesRegex(ValueError, "peak"):
            check_native(xy, z)

    def test_observed_domain_and_interpolation(self):
        xy = sample()
        xy[1:4, 0, 9] = 0
        xy[-2:, 0, 10] = 0
        original = xy.copy()
        data, c = measure(xy)
        self.assertEqual(c["filled"], 5)
        self.assertEqual(c["domain"], 37 * 17 - 2)
        self.assertEqual(c["included"], c["domain"])
        self.assertFalse(data["can"][:2, 0, 9].any())
        self.assertTrue(np.array_equal(xy, original))
        self.assertFalse(data["domain"][:, 1:].any())

    def test_undecidable_not_zero(self):
        xy = sample()
        xy[:, 0, 0] = 0
        d, c = measure(xy)
        self.assertEqual(c["rejected"], 1)
        self.assertGreater(c["domain"], 0)
        self.assertFalse(d["can"].any())
        xy = sample()
        xy[:, 0, :, 1] = 5
        d, c = measure(xy)
        self.assertEqual(c["invalid_scales"], 1)
        self.assertFalse(d["can"].any())

    def test_shared_shift_removed(self):
        xy = sample()
        xy[19, 0, :, 0] += 100
        d, _ = measure(xy)
        self.assertFalse(d["peak"].any())
        self.assertTrue(d["MedSub_peak"][17, 0].all())
        self.assertEqual(d["MedSub"][17, 0, 9], 10)

    def test_strict_quantile_and_replay(self):
        values = np.array([0.0, 0.0, 2.0, 2.0, 2.0, 4.0, np.nan])
        can = np.isfinite(values)
        peak = np.array([False, False, True, True, True, True, False])
        for row in curves(values[can], [1, 5, 10, 20, 400, 900], 7):
            ref = calibrate(values, can, peak, row["alpha"])
            for k in ("threshold", "included", "alarms", "rate"):
                self.assertEqual(row[k], ref[k])
            self.assertEqual(row["uar"], row["alarms"] / 7)
            if row["alpha"] == 0.4:
                self.assertEqual(row["alarms"], 1)
        with self.assertRaises(ValueError):
            curves(values, [1], 7)
        with self.assertRaises(ValueError):
            curves(np.array([]), [1], 7)

    def test_trace_masks_and_corruption(self):
        xy = sample()
        xy[21, 0, 9, 0] = 15
        d, c = measure(xy)
        with TemporaryDirectory() as folder:
            src = Path(folder).resolve()
            path = src / "0.npz"
            np.savez(path, **{k: v[None] for k, v in d.items()})
            videos = [dict(video="0", clips=1, sha256=sha(path))]
            for mode in ("PAD", "PeakFilter", "MedSub", "ScaleNorm"):
                vals, _, _, _ = collect(src, videos, c, mode)
                full = mode in ("PAD", "PeakFilter")
                score = d["score" if full else mode]
                flags = d["peak" if full else mode + "_peak"]
                ref = calibrate(
                    score, d["can"], flags, 0.005, filtered=mode != "PeakFilter"
                )
                result = curves(vals, [5], c["domain"])[0]
                self.assertEqual(result["threshold"], ref["threshold"])
                self.assertEqual(result["alarms"], ref["alarms"])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed trace"):
                collect(src, videos, c, "PAD")

    def test_training_only(self):
        self.assertEqual(plan()["split"], "train")
        self.assertIsNone(plan()["chosen_rate"])
        self.assertIsNone(plan()["chosen_policy"])
        with self.assertRaises(ValueError):
            location("ws-pad-../other")
        for bad in (sample()[:21], np.zeros((41, 12, 17, 3)), sample() + np.nan):
            with self.assertRaises(ValueError):
                trace(bad)
