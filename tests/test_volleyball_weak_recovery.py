"""WS-6. Only synthetic 41-frame inputs, including zero-valued legal writes."""

import unittest
from importlib import import_module

import numpy as np

ofmr = import_module("experiments.volleyball-weak.recovery.ws_ofmr")
audit = import_module("experiments.volleyball-weak.recovery.endpoint_check")


class WeakRecovery(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 41, 12, 17, 2))
        self.x[:, :, 0, 0, :] = [1.0, 2.0]
        self.y = self.x.copy()
        self.ok = np.zeros(self.x.shape[:-1], bool)

    def run_recovery(self):
        orig = [z.copy() for z in (self.x, self.y, self.ok)]
        r = ofmr.restore_batch(self.x, self.y, self.ok)
        self.assertLessEqual(audit.check(self.x, self.y, self.ok, r), 1e-9)
        for x, old in zip((self.x, self.y, self.ok), orig, strict=True):
            np.testing.assert_array_equal(x, old)
        return r

    def test_corrected_endpoints_and_isolation(self):
        self.x[0, [0, 40], 0, 3] = [[200, 30], [110, 20]]
        self.x[1, 35, 0, 3] = [85, 20]
        self.y[:] = self.x
        self.y[0, 0, 0, 3] = [100, 30]
        self.ok[0, 0, 0, 3] = True
        r = self.run_recovery()
        np.testing.assert_array_equal(r["input_fill"][0, 20, 0, 3], [155, 25])
        np.testing.assert_array_equal(r["coordinates"][0, 20, 0, 3], [105, 25])
        np.testing.assert_array_equal(
            r["coordinates"][1, :, 0, 3], np.tile([85, 20], (41, 1))
        )
        self.assertEqual(r["written"].sum(), 79)
        self.assertFalse(r["explicit_missing"][:, :, 1:].any())
        self.assertTrue(r["remaining"][:, :, 0, 4].all())
        self.assertFalse(r["post_valid"][:, :, 0, 4].any())
        one = ofmr.restore41(self.x[1], self.y[1], self.ok[1])
        for k in r:
            np.testing.assert_array_equal(one[k], r[k][1])

    def test_valid_zero_is_not_unresolved(self):
        self.x[0, [10, 12], 0, 2] = [[-10, -1], [10, 1]]
        self.x[1, 10, 0, 2] = [7, 8]
        self.y[:] = self.x
        self.y[1, 10, 0, 2] = 0.0
        self.ok[1, 10, 0, 2] = True
        r = self.run_recovery()
        self.assertFalse(r["coordinates"][:, 11, 0, 2].any())
        self.assertTrue(r["written"][:, 11, 0, 2].all())
        self.assertTrue(r["post_valid"][:, :, 0, 2].all())
        self.assertFalse(r["remaining"][:, :, 0, 2].any())

    def test_opposite_endpoint_corrections_cancel(self):
        self.x[0, [3, 5], 0, 7] = [[50, 5], [60, 5]]
        self.y[:] = self.x
        self.y[0, [3, 5], 0, 7] = [[52, 5], [58, 5]]
        self.ok[0, [3, 5], 0, 7] = True
        r = self.run_recovery()
        self.assertEqual(
            r["input_fill"][0, 4, 0, 7, 0], r["coordinates"][0, 4, 0, 7, 0]
        )
        r["left"][0, 4, 0, 7] = 1
        with self.assertRaises(ValueError):
            audit.check(self.x, self.y, self.ok, r)

    def test_reject_invalid_offsets_and_short_windows(self):
        with self.assertRaises(ValueError):
            ofmr.restore_batch(self.x[:, :20], self.y[:, :20], self.ok[:, :20])
        self.y[0, 3, 0, 0] += 2
        with self.assertRaises(ValueError):
            ofmr.restore_batch(self.x, self.y, self.ok)
        self.y[:] = self.x
        self.ok[1, 2, 0, 1] = True
        with self.assertRaises(ValueError):
            ofmr.restore_batch(self.x, self.y, self.ok)


if __name__ == "__main__":
    unittest.main()
