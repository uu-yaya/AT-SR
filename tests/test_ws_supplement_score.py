"""只用公开片段名册、合成类别与合成预测核验 WS-41 补充评分。"""

import csv
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from utils.experiment.volleyball_weak.roster import roster

supp = import_module("experiments.volleyball-weak.supplement.score")


class SupplementScore(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.videos = np.array([int(k.split("-")[0]) for k in roster()["test"]])
        self.y = np.arange(len(self.videos), dtype=np.uint16) % 8
        self.pred = {}
        for c, ds, direct in (
            ("C0", [0], "Clean-Ref"),
            ("C14", [1, 2, 3], "Unrepaired"),
        ):
            for d in ds:
                self.pred[c, d, direct] = np.zeros_like(self.y)
                self.pred[c, d, "Naive-Rep-W"] = self.y.astype(np.uint8)
                self.pred[c, d, "AT-SR-W"] = self.y.astype(np.uint8)

    def rows(self, table):
        with (self.out / (table + ".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_rounds_and_shared_video_resampling(self):
        self.pred["C0", 0, "Miss-Only"] = self.y
        # C14 每轮在不同视频内从错变对，在另一个视频内从对变错。
        ids, g = np.unique(self.videos, return_inverse=True)
        for d in (1, 2, 3):
            self.pred["C14", d, "Naive-Rep-W"][g == d] ^= 1
            self.pred["C14", d, "AT-SR-W"][g == 0] ^= 1
        supp.score(self.out, self.pred, self.y, self.videos)
        self.assertEqual(len(self.rows("versions")), 12)
        self.assertEqual(len(self.rows("confusion")), 96)
        rows = self.rows("summary")
        self.assertEqual(len(rows), 6)
        self.assertEqual(float(rows[0]["MPCA_mean_pct"]), 12.5)
        self.assertEqual(rows[0]["MCA_sd_pp"], "")
        rounds = self.rows("pair_rounds")
        self.assertEqual(len(rounds), 8)
        sizes = np.bincount(g)
        for d, row in enumerate(rounds[-3:], 1):
            self.assertEqual(int(row["PF"]), sizes[d])
            self.assertEqual(int(row["NF"]), sizes[0])
            self.assertAlmostEqual(
                float(row["delta_MCA_pp"]), 100 * (sizes[d] - sizes[0]) / len(g)
            )

        # 直接累加抽中视频的净增判对数，独立核对三轮共用视频抽样的区间。
        draws = np.random.default_rng(20261226).integers(
            len(ids), size=(10000, len(ids))
        )
        net = np.zeros(len(ids), int)
        net[1:4], net[0] = sizes[1:4], -3 * sizes[0]
        pp = net[draws].sum(1) * 100 / (3 * sizes[draws].sum(1))
        pair = self.rows("pairs")[-1]
        self.assertEqual(
            (pair["condition"], pair["A"], pair["B"]), ("C14", "Naive-Rep-W", "AT-SR-W")
        )
        np.testing.assert_allclose(
            [float(pair[k]) for k in ("CI95_low_pp", "CI95_high_pp")],
            np.percentile(pp, [2.5, 97.5]),
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            supp.score(self.out, self.pred, self.y, self.videos)

    def test_reject_unpaired_inputs_before_writing(self):
        v = ("C14", 2, "AT-SR-W")
        y, videos, pred = self.y, self.videos, self.pred
        for p, t, g in [
            ({k: a for k, a in pred.items() if k != v}, y, videos),
            (pred | {v: y[:-1]}, y, videos),
            (pred | {v: y + 1}, y, videos),
            (pred | {v: y.astype(float)}, y, videos),
            (pred | {("C8", 1, "Naive-Rep-W"): y}, y, videos),
            (pred | {("C0", 1, "Clean-Ref"): y}, y, videos),
            (pred, y % 7, videos),
            (pred, y, videos[::-1]),
        ]:
            with self.assertRaises(ValueError):
                supp.score(self.out, p, t, g)
            self.assertFalse(list(self.out.iterdir()))
