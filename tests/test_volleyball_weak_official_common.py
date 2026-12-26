"""共同 20 帧局部修复的测试全部使用人工构造坐标。"""

from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "experiments/volleyball-weak/official"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import common_seal as seal
    import common_score as scoring


def fixture():
    xy = np.zeros(seal.SHAPE + (2,))
    xy[:, :2] = np.random.default_rng(11).uniform(300, 350, (20, 2, 17, 2))
    xy[:, :2, 11:13, 1] += 70
    xy[3:7, 1, 9] = 0
    xy[5, 0, 10] += 100
    return xy


class CommonLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = seal.protocol()
        cls.clean = fixture()
        cls.sid = "999-888"
        g = np.zeros((20, 12), dtype="u1")
        g[7:12, 1] = 1
        g[16, 1] = 2
        cls.payload = {"identity": g}
        for source in seal.SOURCES:
            seal.pack(cls.payload, source, cls.clean, cls.sid, cls.cfg)

    def test_actual_partition_and_distinct_source_rng(self):
        original = seal.manifests.manifest
        with patch.object(seal.manifests, "manifest", wraps=original) as spy:
            a = list(seal.inputs(self.clean, self.sid, "WS-20", self.cfg))
        self.assertEqual(len(a), 22)
        self.assertEqual(
            {call.args[1]["split"] for call in spy.call_args_list}, {"test"}
        )
        self.assertEqual(
            {call.args[1]["protocol"] for call in spy.call_args_list},
            {"atsr.volleyball.common20.verify.v1"},
        )
        fs = list(seal.inputs(self.clean, self.sid, "FS-20", self.cfg))
        self.assertFalse(np.array_equal(a[1][1], fs[1][1]))
        self.assertFalse(np.array_equal(a[3][2], fs[3][2]))
        for i in (1, 8, 15):
            np.testing.assert_array_equal(a[i][1], a[i + 4][1])
            np.testing.assert_array_equal(a[i + 1][1], a[i + 5][1])
            np.testing.assert_array_equal(a[i + 3][2], a[i + 6][2])

    def unpack(self, **changed):
        buf = BytesIO()
        np.savez(buf, **(self.payload | changed))
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as z:
            return {k: v for s in seal.SOURCES for k, v in scoring.unpack(z, s)}

    def test_sparse_reconstruction_and_denominators(self):
        table = self.unpack()
        self.assertEqual(len(table), 176)
        for k, r in table.items():
            self.assertEqual(r["native"], 4)
            if k[0] == "WS-20":
                self.assertEqual(
                    sum(r[t + "_targets"] for t in ("same", "changed", "unclear")),
                    r["targets"],
                )
                self.assertAlmostEqual(
                    sum(r[t + "_sum_off"] for t in ("same", "changed", "unclear")),
                    r["sum_off"],
                )
        _, means, diffs = scoring.summarize([table])
        self.assertEqual((len(means), len(diffs)), (64, 56))
        for row in means:
            if row["condition"] == "C0":
                self.assertIsNone(row["NME_off"])
                self.assertIsNone(row["UMR_sd"])
            else:
                self.assertEqual(row["UMR_n"], 3)

    def test_corrupt_prediction_or_masks_rejected(self):
        for key in ("FS-20_values", "WS-20_flags", "WS-20_masks", "FS-20_off"):
            bad = self.payload[key].copy()
            bad.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.unpack(**{key: bad})

    def test_unpooled_mean_and_sample_sd(self):
        sample = scoring.round_stats([{"x": 1.0}, {"x": 2.0}, {"x": 3.0}])
        self.assertEqual(sample, dict(x=2.0, x_n=3, x_sd=1.0))
        self.assertIsNone(scoring.ratio(0, 0))
