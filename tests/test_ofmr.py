"""P4 单窗验证。帧号从 0 开始，按显式观测选端点。"""

import unittest
import numpy as np

from atsr.pad import detect_window
from atsr.pipeline import repair_window
from utils.experiment.predict.ofmr import recover, compare_recovery


def sample(n=1):
    x = np.ones((20, n, 17, 2)) * 10
    x[:, :, 11:13, 1] = 40
    return x


def state(x, obs=None):
    return {
        k: (v.copy() if isinstance(v, np.ndarray) else v)
        for k, v in vars(detect_window(x, observed=obs)).items()
    }


class Recovery(unittest.TestCase):
    def test_cancellation_and_alarm(self):
        x = sample()
        x[6:11, 0, 10] = 0
        z = state(x)
        z["alarm"][[3, 9], 0, 10] = True
        y = x.copy()
        y[[5, 11], 0, 10, 0] += [12, -12]
        take = (x != y).any(-1)
        a, b = [recover(z, y, take, m) for m in ("M-A", "M-B")]
        diff = compare_recovery(a, b)
        np.testing.assert_allclose(diff["delta"][:, 0], [8, 4, 0, -4, -8])
        self.assertEqual((diff["used_modified"].sum(), diff["changed"].sum()), (5, 4))
        self.assertTrue(b["endpoint_alarm"].all())
        np.testing.assert_array_equal(b["gap"], [[6, 10]] * 5)
        self.assertFalse(np.shares_memory(a["coordinates"], b["coordinates"]))
        b["written"][[0, 1]] = False
        a["written"][[2, 3]] = False
        with self.assertRaisesRegex(ValueError, "written"):
            compare_recovery(a, b)

    def test_short_long_and_origin(self):
        x = sample()
        x[5:14, 0, 10] = 0
        x[4, 0, 10] = (-10, -5)
        x[14, 0, 10] = (10, 5)
        v = repair_window(x)
        b = recover(vars(v.pad), v.after_offsets, v.offset_accepted, "M-B")
        np.testing.assert_array_equal(b["coordinates"], v.coordinates)
        self.assertTrue(b["post_valid"][9, 0, 10])
        np.testing.assert_array_equal(b["coordinates"][9, 0, 10], [0, 0])
        self.assertTrue(b["written"].all())

    def test_one_side_none_and_slot(self):
        x = sample(2)
        x[:, 1] = 0
        x[:4, 0, 0] = 0
        x[9:, 0, 1] = 0
        x[:, 0, 2] = 0
        x[19, 0, 0] = 999
        z = state(x)
        b = recover(z, x, np.zeros_like(z["observed"]), "M-B")
        self.assertTrue(np.isnan(b["endpoint_xy"][b["endpoints"] < 0]).all())
        np.testing.assert_array_equal(b["coordinates"][:4, 0, 0], 10)
        np.testing.assert_array_equal(b["coordinates"][9:, 0, 1], 10)
        self.assertEqual(b["M_remain"].sum(), 20)
        self.assertFalse(b["post_valid"][:, 1].any())
        np.testing.assert_array_equal(
            b["idx"][:, 1:], np.argwhere(z["explicit_missing"])
        )

    def test_raw_placeholder_and_corruption(self):
        x = sample()
        x[5:8, 0, 10, 0] = [180, 123, 110]
        obs = np.ones(x.shape[:-1], bool)
        obs[6, 0, 10] = False
        z = state(x, obs)
        z["alarm"][3, 0, 10] = True
        y = x.copy()
        y[5, 0, 10, 0] = 100
        take = (x != y).any(-1)
        a, b = [recover(z, y, take, m) for m in ("M-A", "M-B")]
        self.assertEqual(
            (a["coordinates"][6, 0, 10, 0], b["coordinates"][6, 0, 10, 0]), (145, 105)
        )
        self.assertEqual(x[6, 0, 10, 0], 123)
        z["left_frame"][6, 0, 10] = 4
        with self.assertRaisesRegex(ValueError, "left_frame"):
            recover(z, y, take, "M-B")

    def test_nonfinite_and_invalid(self):
        x = sample()
        x[2, 0, 2] = np.nan
        x[3, 0, 2] = 0
        z = state(x)
        b = recover(z, x, np.zeros_like(z["observed"]), "M-B")
        self.assertEqual(b["reason"].tolist(), [3])
        self.assertFalse(b["written"].any())
        self.assertTrue(b["filled"].all())
        x = sample()
        x[7:10, 0, 1] = 0
        z = state(x)
        y = x.copy()
        y[[6, 10], 0, 1, 0] = [-1e308, 1e308]
        z["alarm"][[4, 8], 0, 1] = True
        with np.errstate(over="ignore", invalid="ignore"):
            b = recover(z, y, (x != y).any(-1), "M-B")
        self.assertEqual(b["reason"].tolist(), [4] * 3)
        self.assertFalse(b["written"].any())

    def test_temporaries_origin_and_pair_fields(self):
        x = sample()
        x[6, 0, 8] = 0
        z = state(x)
        take = np.zeros_like(z["observed"])
        a, b = [recover(z, x, take, m) for m in ("M-A", "M-B")]
        for field in (
            "left",
            "right",
            "original_left",
            "original_right",
            "gap_kind",
            "temporary",
            "reason",
        ):
            bad = b[field].copy()
            bad[0] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare_recovery(a, dict(b, **{field: bad}))
        z["temporary"][6, 0, 8] += 1
        with self.assertRaisesRegex(ValueError, "temporary"):
            recover(z, x, take, "M-B")
        z["raw"][7, 0, 8] = 0
        with self.assertRaisesRegex(ValueError, "observation"):
            recover(z, z["raw"], take, "M-B")
        z = state(x)
        z["alarm"][5, 0, 8] = take[7, 0, 8] = True
        x[7, 0, 8] = 0
        self.assertTrue(recover(z, x, take, "M-B")["post_valid"][7, 0, 8])

    def test_frozen(self):
        rng = np.random.default_rng(71)
        for _ in range(6):
            x = rng.normal(120, 20, (20, 12, 17, 2))
            obs = rng.random(x.shape[:-1]) > 0.12
            v = repair_window(x, observed=obs)
            b = recover(vars(v.pad), v.after_offsets, v.offset_accepted, "M-B")
            for k in ("coordinates", "post_valid", "M_remain"):
                np.testing.assert_array_equal(b[k], getattr(v, k))
            for k, val in v.missing_endpoints.items():
                np.testing.assert_array_equal(b[k], val)
