"""NBA 训练标定的公共掩码、分位数、单位及回执。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from utils.experiment.nba import calibration as nba
from utils.experiment.predict.calibration import calibrate
from utils.io import save, sha


class NBACalibration(TestCase):
    def setUp(self):
        self.trace = {
            "score": np.array([4.0, 99.0, np.nan, 0.0]),
            "can": np.array([True, True, False, True]),
            "peak": np.array([True, False, False, False]),
            "MedSub": np.array([3.0, 7.0, np.nan, 0.0]),
            "MedSub_peak": np.array([False, True, False, False]),
            "ScaleNorm": np.array([40.0, 46.0, np.nan, 0.0]),
            "ScaleNorm_peak": np.array([False, True, False, False]),
        }

    def test_common_mask_and_independent_peaks(self):
        expected = {"PAD": [4., 0., 0.], "MedSub": [0., 7., 0.],
                    "ScaleNorm": [0., 46., 0.], "PeakFilter": [4., 99., 0.]}
        for method, target in expected.items():
            with self.subTest(method=method):
                values, peaks, zeros = nba._samples(self.trace, method, (4,))
                np.testing.assert_array_equal(values, target)
                self.assertEqual(peaks, 3 if method == "PeakFilter" else 1)
                self.assertEqual(zeros, 1)
                key = "score" if method in ("PAD", "PeakFilter") else method
                pk = {"PAD": "peak", "PeakFilter": "can"}.get(method, method + "_peak")
                for result in nba._quantiles(values):
                    ref = calibrate(self.trace[key], self.trace["can"], self.trace[pk],
                                    result["alpha"], filtered=method != "PeakFilter")
                    for field in ("threshold", "rate", "alarms"):
                        self.assertEqual(result[field], ref[field])
        self.assertEqual(self.trace["score"][1], 99.)

    def test_ties_strict_comparison_empty_invalid(self):
        for row in nba._quantiles(np.array([1., 2., 2., 2.])):
            self.assertEqual((row["threshold"], row["alarms"]), (2., 0))
        with self.assertRaises(ValueError):
            nba._quantiles(np.array([]))
        for field, index, value in (("peak", 2, True), ("score", 0, np.inf),
                                    ("score", 1, -1), ("can", 2, True)):
            data = {k: v.copy() for k, v in self.trace.items()}
            data[field][index] = value
            with self.assertRaises(ValueError):
                nba._samples(data, "PAD", (4,))

    def test_earlier_thresholds_and_changed_source(self):
        with TemporaryDirectory() as tmp, patch.object(nba, "PAD", Path(tmp)):
            path = Path(tmp) / "sealed/123.npz"
            path.parent.mkdir()
            shape = (1, 68, 12, 17)
            scores = np.arange(np.prod(shape), dtype=float).reshape(shape)
            can = np.ones(shape, bool)
            peak = scores % 3 == 0
            np.savez(path, can=can, ScaleNorm=scores, ScaleNorm_peak=peak)
            game = dict(video="123", clips=1, trace_file_sha256=sha(path))
            old = calibrate(scores, can, peak, 0.005)
            new = nba._fit("ScaleNorm", [game], old)
            self.assertEqual(new["unit"], "pixel")
            self.assertEqual(new["threshold"], calibrate(scores, can, peak, 0.019)["threshold"])
            with self.assertRaisesRegex(ValueError, "control mismatch"):
                nba._fit("ScaleNorm", [game], dict(old, threshold=0.))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed NBA"):
                nba._fit("ScaleNorm", [game], old)

    def test_readback_rejects_changed_file_or_wrong_alpha(self):
        rows = [dict(removed=k, included=3, threshold=1., alpha=0.019, unit="pixel"
                     if k == "ScaleNorm" else "torso_length") for k in ("PAD", *nba.ABLATIONS)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "parameters.json", nba._parameters(rows))
            (root / "components.csv").write_text("sample")
            save(root / "receipt.json", dict(
                schema=nba.SCHEMA, training_only=True, decision_sha256=nba.G19_SEAL,
                training_receipt_sha256=nba.TRAIN_SEAL, rows=rows,
                outputs={f.name: sha(f) for f in root.iterdir()}))
            self.assertEqual(nba.read_parameters(root)["primary_alpha"], 0.019)
            (root / "parameters.json").write_text("{}")
            with self.assertRaises(ValueError):
                nba.read_parameters(root)
        rows[-1]["alpha"] = 0.005
        with self.assertRaises(ValueError):
            nba._parameters(rows)
