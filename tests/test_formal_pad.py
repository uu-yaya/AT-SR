"""合成件演练盲预测、压缩读回、边界分数和拒收路径。"""

from unittest import TestCase
import numpy as np
from utils.experiment import formal_pad as f
from utils.experiment.preflight_calibration import _USAGE
from utils.experiment.predict.sor import TRACE_KEYS


def synthetic():
    t, m, j = np.indices((20, 12, 17))
    xy = np.stack((t + 100 * m + j, 3 * t + 5 * m + 2 * j), axis=-1).astype(float)
    xy[1, 2, 8] = 0
    xy[3, 2, 8] += 300
    xy[10, 1, 2] = 0
    mask = (xy != 0).any(-1)
    return dict(
        token="d" * 64,
        xy=xy,
        observed=mask,
        occupied=mask.any((0, 2)),
        anchor=100,
        frames=np.arange(90, 110),
        ball=np.ones((41, 2), np.int64),
        ball_frames=np.arange(80, 121),
        persons=np.arange(12),
    )


class FormalPad(TestCase):
    def setUp(self):
        self.row = synthetic()
        self.p = {
            q: [dict(key=k, threshold=f.G) for k in keys]
            for q, keys in _USAGE.items()
            if q != "1.3A"
        }

    def test_handoff_and_damaged_alarm(self):
        row = self.row
        z = f._produce(row, "test", "C4", self.p)
        payload = f._pack([z])
        got = next(f._unpack(payload, 1))
        self.assertEqual(got["B"].keys(), TRACE_KEYS)
        self.assertEqual(f.pad._pin(z["B"]), f.pad._pin(got["B"]))
        f._audit(got, row, "test", "C4", self.p)
        got["B"]["alarm"][1, 2, 8] ^= True
        with self.assertRaises(ValueError):
            f._audit(got, row, "test", "C4", self.p)
        with self.assertRaises(ValueError):
            next(f._unpack(payload, 2))

    def test_bad_edge_or_token(self):
        row = self.row
        rec = f._produce(row, "test", "C4", self.p)
        payload = f._pack([rec])
        for key in ("edge", "token", "joint", "ball"):
            z = next(f._unpack(payload, 1))
            if key == "edge":
                z["decisions"]["MedSub"]["edge_scores"][0] = np.nan
            elif key == "token":
                z["token"] = "f" * 64
            elif key == "joint":
                z["decisions"]["J"][1, 2, 8] ^= True
            else:
                z["ball"][10, 1] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                f._audit(z, row, "test", "C4", self.p)

    def test_validation_levels(self):
        row = self.row
        p = {"1.3A": [dict(key=k, threshold=f.G) for k in _USAGE["1.3A"]]}
        z = next(f._unpack(f._pack([f._produce(row, "validation", "C3", p)]), 1))
        self.assertNotIn("A", z)
        f._audit(z, row, "validation", "C3", p)
        z["decisions"].pop("G/3")
        with self.assertRaises(ValueError):
            f._audit(z, row, "validation", "C3", p)


class FormalPairing(TestCase):
    def test_outcomes_and_nearest_endpoint(self):
        from utils.experiment.formal_pad_d4 import classify, compare
        from utils.experiment.preflight_pad_score import _rate

        row = synthetic()
        y = dict(
            reference_observed=np.ones_like(row["observed"]),
            offset=np.zeros_like(row["observed"]),
            missing=~row["observed"],
        )
        y["offset"][3, 2, 8] = True
        y["offset"][11, 1, 2] = True
        z = f.pad._trace(row, "B")
        x = classify(0, z, y, True)
        self.assertEqual(x["endpoint"].tolist(), [False, True])
        self.assertEqual(x["artificial_endpoint"].tolist(), [False, True])
        rates = _rate(z, y, z["alarm"])
        self.assertEqual(int((x["state"] == 3).sum()), rates["rec"]["numerator"])
        first = np.bincount(
            [int(x["state"][1] > 0) + int(x["state"][1] == 3)], minlength=3
        )
        d = compare(x, x, dict(C4=rates, C5=rates), "C5", 1, 1, first.tolist())
        self.assertEqual(d["overlap"]["shared"], 1)
        self.assertEqual(d["groups"]["endpoint"]["decrease"], [0, 1])
        self.assertEqual(d["groups"]["nonendpoint"]["loss"][0], 0)

    def test_single_point_unknown_and_missing(self):
        from utils.experiment.formal_pad_d4 import COLUMNS, compare

        x = np.zeros(2, dtype=COLUMNS)
        x["endpoint"][1] = True
        x["state"][:] = 3
        x["scores"][:] = 2
        y = x.copy()
        y["state"][:] = [1, 0]
        y["scores"][1, 1] = np.nan
        y["reasons"][1, 1] = 4
        rates = {
            k: {"rec": dict(numerator=n, denominator=2)}
            for k, n in (("C4", 2), ("C5", 0))
        }
        d = compare(x, y, rates, "C5", 1, 1, [1, 0, 0])
        self.assertEqual(d["groups"]["endpoint"]["loss"], [1, 1])
        self.assertEqual(d["groups"]["endpoint"]["lost_unpaired"], 1)
        self.assertEqual(d["groups"]["nonendpoint"]["destinations"], [0, 1, 0, 0])
        self.assertEqual(d["states"]["nonendpoint"]["peak_lost_among_decidable"], 1)
        y["frame"][0] += 1
        with self.assertRaises(ValueError):
            compare(x, y, rates, "C5", 1, 1, [1, 0, 0])
