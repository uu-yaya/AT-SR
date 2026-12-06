"""识别入口应使用声明的观测状态，而非无效坐标的占位数值。"""
from pathlib import Path
import unittest

import numpy as np
import torch

from atsr import recognition_features, repair_window
from atsr.recognition import predict_window
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph
from tests.frozen_features import four_streams
from utils.experiment.config import Experiment
from tests.test_pipeline import skeleton


class JointReadout(torch.nn.Module):
    atsr_batch_size = 1

    def forward(self, features):
        # 读取左腕与第二个球员的关节，直接检验送入模型的特征。
        return (features[:, 0, 0, 10, [9, 18, 19, 20, 21, 22, 23, 24], 0],)


class RecognitionValidityTests(unittest.TestCase):
    def test_placeholder_invariance(self):
        xy = skeleton(12)
        ball = np.full((20, 2), 17.0)
        obs = np.ones(xy.shape[:-1], bool)
        obs[:, :, 9] = False
        obs[:, 1] = False
        occupied = obs.any(axis=(0, 2))
        zero = xy.copy()
        zero[~obs] = 0
        original = [a.copy() for a in (xy, obs, occupied, ball)]
        for method in ("U", "Full"):
            with self.subTest(method=method):
                def logits(coords):
                    return predict_window(coords, ball, JointReadout(), "cpu", method=method,
                                          observed=obs, occupied=occupied)
                np.testing.assert_array_equal(logits(xy), logits(zero))
        for a, b in zip(original, (xy, obs, occupied, ball)):
            np.testing.assert_array_equal(a, b)

    def test_example_declares_four_model_specific_comparisons(self):
        root = Path(__file__).resolve().parents[1]
        spec = Experiment.read(root / "experiments/examples/paired-volleyball.yaml").spec
        pairs = {name: [(p["baseline"], p["candidate"]) for p in group]
                 for name, group in spec["comparisons"].items()}
        self.assertCountEqual(pairs["mpgcn_epoch50"], [
            ("input", "repaired"), ("input", "repaired_rmfm"), ("repaired", "repaired_rmfm")])
        self.assertEqual(pairs["composer_original"], [("input", "repaired")])

    def test_recovered_origin_keeps_derived_features(self):
        xy = skeleton(12)
        xy[:, 0, 3] = 0
        xy[8:11, 0, 9] = [[-10, 7], [0, 0], [10, -7]]
        expected = xy.copy()
        xy[5, 0, 5] = 0
        ball = np.ones((20, 2))
        result = repair_window(xy)
        remain = np.zeros(xy.shape[:-1], bool)
        remain[:, 0, 3] = True
        np.testing.assert_array_equal(result.model_coordinates, expected)
        np.testing.assert_array_equal(result.M_remain, remain)
        self.assertTrue(result.post_valid[9, 0, 9] and result.post_valid[5, 0, 5])
        features = four_streams(expected[None], ball[None], remain[None], volleyball_graph())
        np.testing.assert_array_equal(recognition_features(result, ball), features[0])

    def test_invalid_observations_still_rejected(self):
        xy = skeleton(12)
        valid = np.ones(xy.shape[:-1], dtype=bool)
        occupied = np.ones(12, dtype=bool)
        ball = np.ones((20, 2))
        for method in ("U", "Full"):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    predict_window(xy, ball, JointReadout(), "cpu", method=method,
                                   observed=valid, occupied=~occupied)
                broken = xy.copy()
                broken[0, 0, 0, 0] = np.nan
                with self.assertRaises(ValueError):
                    predict_window(broken, ball, JointReadout(), "cpu", method=method,
                                   observed=np.isfinite(broken).all(axis=-1), occupied=occupied)
