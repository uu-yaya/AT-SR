"""#40 V03–V05。手算的前筛值独立于冻结检测器的中心输出。"""

from dataclasses import fields
from unittest import TestCase

import numpy as np

from atsr.pad import detect_window, get_parameters
from utils.experiment.predict.pad_trace import trace


def wrist(gap=1):
    xy = np.full((20, 1, 17, 2), 100.0)
    xy[:, 0, [11, 12], 1] = 140
    xy[:, 0, 10, 0] = 70 + 5 * np.arange(20)
    xy[6, 0, 10, 0] = 180
    xy[7 : 7 + gap, 0, 10] = 0
    return xy


class FrozenTrace(TestCase):
    def check(self, xy, **kwargs):
        before = xy.copy()
        frozen = detect_window(xy, **kwargs)
        data = trace(xy, **kwargs)
        np.testing.assert_array_equal(xy, before)
        for field in fields(frozen):
            if field.name != "parameters":
                np.testing.assert_array_equal(
                    data[field.name], getattr(frozen, field.name)
                )
        return data

    def test_03_missing_centre_is_still_a_neighbour(self):
        d = self.check(wrist())
        np.testing.assert_array_equal(d["score_frames"], np.arange(1, 19))
        np.testing.assert_array_equal(d["reference_vector"][4:7], 0)
        self.assertEqual(d["scale"][0], 40)
        self.assertEqual(d["temporary"][7, 0, 10, 0], 145)
        np.testing.assert_array_equal(d["pre_score"][4:7, 0, 10], [1, 1.5, 0])
        self.assertTrue(d["score_valid"][6, 0, 10])
        self.assertTrue(d["alarm"][4, 0, 10])
        self.assertFalse(d["can"][5, 0, 10])
        self.assertTrue(np.isnan(d["score"][5, 0, 10]))

    def test_04_gap_and_limits(self):
        d = self.check(wrist(5))
        self.assertAlmostEqual(d["temporary"][7, 0, 10, 0], 515 / 3)
        self.assertAlmostEqual(d["score"][4, 0, 10], 7 / 6)
        self.assertTrue(d["can"][4, 0, 10])
        self.assertFalse(d["alarm"][4, 0, 10])
        xy = wrist(0)
        xy[:, 0, 10, 0] = 0
        xy[[2, 17], 0, 10, 0] = 80
        d = self.check(xy)
        np.testing.assert_array_equal(d["pre_score"][[0, -1], 0, 10], [1, 1])
        self.assertTrue(d["alarm"][[0, -1], 0, 10].all())
        xy[:, 0, [11, 12], 1] = 101
        xy[[2, 17], 0, 10, 0] = get_parameters().threshold
        d = self.check(xy)
        self.assertTrue(d["peak"][0, 0, 10])
        self.assertEqual(d["score"][0, 0, 10], 1.330834063894972)
        self.assertFalse(d["alarm"].any())
        xy[:, 0, 10, 0] = 0
        xy[6:8, 0, 10, 0] = [4, -4]
        d = self.check(xy)
        np.testing.assert_array_equal(d["alarm"][4:6, 0, 10], [True, False])

    def test_05_endpoints_and_rejections(self):
        xy = wrist()
        xy[:3, 0, 9] = 0
        xy[-3:, 0, 11] = 0
        d = self.check(xy)
        self.assertEqual(d["left_frame"][1, 0, 9], -1)
        self.assertEqual(d["right_frame"][1, 0, 9], 3)
        self.assertEqual(d["right_frame"][-1, 0, 11], -1)
        self.assertEqual(d["left_frame"][-1, 0, 11], 16)
        for v, code in [(0, 1), (np.inf, 3)]:
            xy[:, 0, 9] = v
            d = self.check(xy)
            self.assertEqual(d["reject"], code)
            self.assertFalse(d["score_valid"].any())
            self.assertFalse(d["can"].any())
            self.assertTrue(d["detection_domain"].any())
            self.assertTrue((d["score_reason"] != 0).all())

    def test_empty_scale_and_no_endpoints(self):
        xy = np.concatenate(
            [wrist(), np.ones_like(wrist()), np.zeros_like(wrist())], axis=1
        )
        d = self.check(xy)
        self.assertTrue(d["score_valid"][:, 0].all())
        self.assertTrue(np.isnan(d["pre_score"][:, 1:]).all())
        self.assertFalse(d["score_valid"][:, 1:].any())
        self.assertTrue((d["score_reason"][:, 1] != d["score_reason"][:, 2]).all())
        d = self.check(xy, occupied=np.ones(3, bool))
        self.assertEqual(d["reject"], 1)
        self.assertTrue((d["gap_kind"][:, 2] == 4).all())
        self.assertFalse(d["filled"][:, 2].any())
