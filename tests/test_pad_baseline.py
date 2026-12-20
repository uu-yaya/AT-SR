"""表 33 和 V03–V05。手算期望与完整 PAD 的已冻结行为分开验证。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests.test_pad_trace import wrist
from utils.experiment.predict.pad_baseline import baseline
from utils.experiment.predict.pad_trace import trace


class Baseline(TestCase):
    def test_v03_v04_wrist_needs_five_frames_even_with_a_valid_centre_score(self):
        for gap, expected, alarm in [(1, 1.5, True), (5, 7 / 6, False)]:
            xy = wrist(gap)
            before = xy.copy()
            with patch(
                "utils.experiment.predict.pad_trace.detect_window",
                side_effect=AssertionError,
            ):
                a = baseline(xy)
            b = trace(xy)
            np.testing.assert_array_equal(xy, before)
            self.assertFalse(
                {"temporary", "left_frame", "right_frame", "filled"} & a.keys()
            )
            self.assertFalse(a["can"][4, 0, 10])
            self.assertFalse(a["alarm"][4, 0, 10])
            self.assertTrue(np.isnan(a["pre_score"][5, 0, 10]))
            self.assertTrue(a["score_valid"][4, 0, 10])
            self.assertTrue(b["can"][4, 0, 10])
            self.assertAlmostEqual(b["score"][4, 0, 10], expected)
            self.assertEqual(b["alarm"][4, 0, 10], alarm)

    def test_even_median_changes_reference_despite_complete_target(self):
        xy = wrist(0)
        xy[:, 0, 10] = [100, 100]
        # t=6 有 16 项，x 中间两项为 7、8，y 为 −16、−14。
        xy[5, 0, :16] += np.arange(16)[:, None] * np.array([1.0, -2.0])
        declared = np.ones(xy.shape[:-1], bool)
        declared[6, 0, 16] = False
        a = baseline(xy, observed=declared)
        b = trace(xy, observed=declared)
        self.assertEqual(a["reference_count"][5, 0], 16)
        np.testing.assert_array_equal(a["reference_vector"][5, 0], [7.5, -15])
        np.testing.assert_array_equal(b["reference_vector"][5, 0], [7, -14])
        self.assertTrue(a["can"][4, 0, 10])
        self.assertTrue(a["five_frame_observed"][4, 0, 10].all())
        self.assertNotEqual(a["score"][4, 0, 10], b["score"][4, 0, 10])

    def test_alternating_shoulders_and_other_player(self):
        xy = np.repeat(wrist(0), 2, axis=1)
        xy[::2, 0, 5] = 0
        xy[1::2, 0, 6] = 0
        a, b = baseline(xy), trace(xy)
        self.assertFalse(a["scale_valid_frames"][:, 0].any())
        self.assertTrue(np.isnan(a["scale"][0]))
        self.assertFalse(a["score_valid"][:, 0].any())
        self.assertTrue(a["can"][:, 1].all())
        self.assertTrue(b["scale_valid_frames"].all())
        self.assertTrue(b["can"][4, 0, 10])

    def test_no_reference_no_endpoint_side_and_nonfinite(self):
        xy = wrist()
        xy[0:3, 0, 8] = 0
        xy[:, 0, 9] = 0
        a, b = baseline(xy), trace(xy)
        self.assertEqual(b["reject"], 1)
        self.assertTrue(a["can"][10, 0, 10])
        self.assertFalse(a["can"][2, 0, 8])
        self.assertTrue(a["can"][3, 0, 8])
        xy[10] = 0
        a = baseline(xy)
        self.assertEqual(a["reference_count"][9, 0], 0)
        self.assertFalse(a["reference_valid"][9, 0])
        self.assertTrue(np.isnan(a["reference_vector"][9]).all())
        self.assertFalse(a["score_valid"][9].any())
        xy[10, 0, 4] = np.inf
        for d in (baseline(xy), trace(xy)):
            self.assertEqual(d["reject"], 3)
            self.assertFalse(d["score_valid"].any())
            self.assertFalse(d["can"].any())
            self.assertTrue(d["detection_domain"].any())

    def test_boundaries_ties_and_empty_slot(self):
        xy = np.concatenate([wrist(0), np.zeros_like(wrist(0))], axis=1)
        xy[:, 0, 10, 0] = 0
        xy[:, 0, [11, 12], 1] = 101
        xy[[2, 17], 0, 10, 0] = 1.330834063894972
        xy[6:8, 0, 10, 0] = [4, -4]
        a, b = baseline(xy), trace(xy)
        self.assertFalse(a["score_valid"][:, 1].any())
        self.assertTrue(a["score_valid"][:, 0].all())
        self.assertTrue(a["peak"][[0, 15], 0, 10].all())
        self.assertFalse(a["alarm"][[0, 15], 0, 10].any())
        np.testing.assert_array_equal(a["alarm"][4:6, 0, 10], [True, False])
        for k in (
            "score_frames",
            "score_valid",
            "reference_vector",
            "scale",
            "pre_score",
            "detection_domain",
            "can",
            "score",
            "peak",
            "alarm",
        ):
            np.testing.assert_array_equal(a[k], b[k])

    def test_neighbour_only_gap_keeps_centre_score_but_blocks_peak(self):
        xy = wrist(0)
        xy[8, 0, 10] = 0
        d = baseline(xy)
        i = (4, 0, 10)
        self.assertEqual(d["score"][i], 2)
        np.testing.assert_array_equal(d["score_valid"][4:7, 0, 10], [True, True, False])
        self.assertEqual(d["reason"][i], (1 << 2) | (1 << 1))
        self.assertEqual(d["primary_reason"][i], 3)
        self.assertFalse(d["can"][i])
        self.assertFalse(d["alarm"][i])
