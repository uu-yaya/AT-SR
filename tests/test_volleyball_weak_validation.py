"""弱监督验证的配对、判定、阈值形式与计数口径。只构造合成片段。"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

BASE = Path(__file__).resolve().parents[1] / "experiments/volleyball-weak"
with patch.object(
    sys, "path", [str(BASE / "validation"), str(BASE / "pad"), *sys.path]
):
    from audit_scores import _grid
    from ws_validation import SAMPLING, VERSIONS
    from predict import predict
    from prepare import one
    from score import check_match, counts, summarize, tally
    from compare import ranking


def sample():
    x = np.zeros((41, 12, 17, 2))
    x[:, 0:2, :, 0] = 30
    x[:, 0:2, :, 1] = 50
    x[:, 0:2, [11, 12], 1] = 65
    x[5:9, 0, 9] = 0
    return x


def paired():
    cfg = dict(seeds=[3, 6, 9], schema="fixture", domain="test-only")
    w = dict(weights=[1 / 17] * 17)
    return one(sample(), "2-1", cfg, dict(ws_p999=w, fs_p999=w))


class WeakValidationTest(unittest.TestCase):
    def test_splits_and_pairing(self):
        public, info, pairs = paired()
        self.assertEqual(len(pairs), 9)
        self.assertEqual(len(VERSIONS), 19)
        self.assertEqual(public.shape, (19, 41, 12, 17, 2))
        self.assertTrue(np.array_equal(public[0], sample()))
        lookup = {(r["sampling"], r["draw"]): r for r in pairs}
        target = check_match(public, info, lookup)
        self.assertFalse(target[0].any())
        self.assertTrue(np.array_equal(target[1::2], target[2::2]))
        for r in (1, 2, 3):
            self.assertEqual(len({lookup[g, r]["pool_sha256"] for g in SAMPLING}), 1)
            self.assertEqual(len({lookup[g, r]["points_sha256"] for g in SAMPLING}), 3)
            self.assertEqual(len({lookup[g, r]["actual"] for g in SAMPLING}), 1)
        self.assertGreater(max(info[f"zones{i}"][:, 2].max() for i in (1, 2, 3)), 15)
        public[2, 0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            check_match(public, info, lookup)

    def test_threshold_broadcast_strict_tie_and_last_bit(self):
        raw = sample()
        raw[:, 11] = raw[:, 1]
        raw[38, 11, 16, 0] += 30
        cuts = np.full((27, 17), 2.0)
        cuts[1, 16] = 1.99
        z = predict(np.repeat(raw[None], 19, axis=0), cuts)
        self.assertTrue(z["peak"][0, -1, -1, -1])
        self.assertEqual(z["score"][0, -1, -1, -1], 2)
        domain = np.any(raw[2:-2] != 0, axis=-1)
        truth = np.zeros_like(z["can"])
        truth[1:, -1, -1, -1] = True
        result = tally(z, domain, truth)
        self.assertEqual(result[0, 1, -1, 3], 0)
        self.assertEqual(result[1, 1, -1, 3], 1)
        z["alarm_bits"][0, 0, -1] |= 128
        with self.assertRaisesRegex(ValueError, "padding"):
            tally(z, domain, truth)

    def test_denominators_and_empty(self):
        row = counts([20, 16, 5, 2, 5, 1, 1])
        self.assertEqual(
            (row["cov"], row["rec"], row["prec"], row["uar"]), (0.8, 0.4, 0.4, 0.2)
        )
        self.assertEqual((row["fp"], row["fn"], row["low_peak"]), (3, 3, 1))
        blank = counts([20, 20, 0, 0, 3, 0, 0])
        self.assertIsNone(blank["prec"])
        self.assertIsNone(blank["rec"])
        self.assertEqual(blank["uar"], 0.15)

    def test_summary_equal_round_weights(self):
        data = [
            dict(condition="C3", draw=i, cov=1.0, rec=r, prec=None, uar=0.0)
            for i, r in enumerate((0.0, 0.5, 1.0), 1)
        ]
        (item,) = summarize(data, ["condition"])
        self.assertEqual((item["rec"], item["rec_sd"]), (0.5, 0.5))
        self.assertEqual(item["prec_n"], 0)
        self.assertIsNone(item["prec"])
        with self.assertRaises(ValueError):
            list(summarize(data[1:], ["condition"]))

    def test_grid_asymmetry(self):
        arms = [dict(method="FS-G", alpha=None, threshold=1.0)]
        for k in (1, 2, 5, *range(10, 21)):
            arms.append(dict(method="G", alpha=k / 1000, threshold=1.0))
            if k >= 5:
                arms.append(dict(method="J", alpha=k / 1000, threshold=[1.0] * 17))
        self.assertEqual(_grid(arms)[1].shape, (27, 17))
        arms[-1]["threshold"] = 1.0
        with self.assertRaises(ValueError):
            _grid(arms)

    def test_cost_excludes_whole_video(self):
        rows = [
            dict(method="G", alpha=".005", video=v, fn=1, fp=4) for v in ["2", "3", "3"]
        ]
        self.assertEqual(ranking(rows, "3", 0.5)[0][0], 3.0)
        self.assertEqual(ranking(rows, None, 2)[0][0], 27.0)
