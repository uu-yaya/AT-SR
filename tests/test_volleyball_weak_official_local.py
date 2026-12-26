"""使用合成坐标和临时目录，覆盖 WS-41 局部修复的封存、复算和故障拦截。"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(
    sys,
    "path",
    [
        str(
            Path(__file__).resolve().parents[1] / "experiments/volleyball-weak/official"
        ),
        *sys.path,
    ],
):
    import local_audit as audit
    import local_seal as batch
    import local_score as score


class Local(unittest.TestCase):
    def test_requires_explicit_local_mode(self):
        with self.assertRaises(ValueError):
            batch.check(False)
        self.assertNotIn("C14", dict(batch.VERSIONS))

    def test_candidate_partition(self):
        self.assertEqual(
            audit.partition_offsets(19, 17, 12, 9),
            dict(
                offsets=19,
                not_detected=2,
                no_candidate=5,
                rejected_by_scg=3,
                accepted=9,
            ),
        )
        for bad in [(1, 2, 1, 0), (2, 0, 1, 0), (2, 1, 0, 1), (2, 1, 1, -1)]:
            with self.assertRaises(ValueError):
                audit.partition_offsets(*bad)

    def test_common_and_undefined(self):
        counts = score.paired(
            np.array([np.nan, 1.0, 1.0]), np.array([0.0, np.nan, 0.25])
        )
        self.assertEqual(counts["common"], 1)
        self.assertEqual(counts["sum_delta"], -0.75)
        self.assertIsNone(
            score.rates("pad", Counter(alarms=7, input=8, background=8))["Prec"]
        )
        self.assertEqual(
            score.stats([None, 3.0, 5.0]), dict(mean=4.0, defined=2, sd=np.sqrt(2))
        )
        self.assertIsNone(score.stats([3.0])["sd"])

    def test_local_denominators(self):
        x = np.array([[[[3.0, 4.0], [2.0, 1.0], [1.0, 3.0], [4.0, 5.0], [0.0, 0.0]]]])
        y = x.copy()
        y[0, 0, 0] = [6, 8]
        y[0, 0, 1:3] = 0
        miss = np.array([[[0, 1, 1, 0, 0]]], bool)
        off = np.array([[[1, 0, 0, 0, 0]]], bool)
        update = np.array([[[0, 1, 0, 1, 1]]], bool)
        counts, errs = score.coordinates(
            x,
            y,
            np.any(x != 0, -1),
            miss,
            off,
            np.array([5.0]),
            update,
            np.array([[2.0, 1.0], [4.0, 4.0], [3.0, 5.0]]),
        )
        m = score.rates("coordinates", counts)
        self.assertEqual(
            (m["GFR"], m["NME_off"], m["UMR"], m["native_coverage"]),
            (0.5, 1.0, 1.0, 1.0),
        )
        np.testing.assert_equal(errs, [0.0, np.nan])

    def test_round_trip(self):
        x = np.zeros((41, 12, 17, 2), np.float64)
        x[:, :4, :, 0] = 100 + np.arange(17)
        x[:, :4, :, 1] = 50
        x[:, :4, [11, 12], 1] = 90
        x[1:6, 0, 0] = 0
        with (
            TemporaryDirectory() as td,
            patch.object(batch, "WORK", Path(td)),
            patch.object(batch, "IDENTITY", {"scope": "synthetic"}, create=True),
            patch.object(batch, "source", return_value=(x, np.ones((41, 2)))),
        ):
            (Path(td) / "predictions").mkdir()
            key, stamp = batch.one("2-42")
            self.assertEqual(batch.one(key), (key, stamp))
            with patch.object(score, "SEAL", dict(files={key: stamp}), create=True):
                rows = score.clip(key)
                self.assertEqual(len(rows), 593)
                self.assertEqual(
                    rows["coordinates", "C0", 0, "Miss-Only"]["native_filled"], 5
                )
                self.assertAlmostEqual(
                    score.rates(
                        "coordinates", rows["coordinates", "C4", 1, "Unrepaired"]
                    )["NME_off"],
                    2.0,
                )
                self.assertEqual(
                    rows["coordinates", "C6", 1, "w/o OFMR"]["sum_off"],
                    rows["coordinates", "C6", 1, "AT-SR-W"]["sum_off"],
                )
                batch.path(key).write_bytes(b"invalid")
                with self.assertRaises(ValueError):
                    score.clip(key)
                with self.assertRaises(ValueError):
                    batch.one(key)
