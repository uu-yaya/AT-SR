"""WS-41 与 WS-20 的含球 J/V/B/M 和剩余缺失屏蔽，全部使用合成输入。"""

from pathlib import Path
import pickle
import unittest
from unittest.mock import mock_open, patch

import numpy as np
import yaml

from mpgcn.dataset import Graph, Volleyball_Feeder
from mpgcn.dataset.atsr_feeders import volleyball, volleyball_weak as ws
from utils.experiment.scoring.rmfm import dependencies


class WeakFeatures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.pose = rng.random((41, 12, 17, 3))
        self.ball = rng.random((41, 2))
        self.xy = self.pose[..., :2]
        self.mask = np.zeros(self.xy.shape[:-1], bool)

    def test_official_feeder_and_common_window(self):
        cfg = Path(__file__).resolve().parents[1] / "config/volleyball-weak/mpgcn.yaml"
        spec = yaml.safe_load(cfg.read_bytes())
        args = spec["dataset_args"].copy()
        graph = Graph(spec["dataset"], **args)
        del args["graph"]
        args.update(debug=False, graph=graph, phase="train")
        for key in ("center", "connect_joint", "A"):
            np.testing.assert_array_equal(
                getattr(graph, key), getattr(volleyball.volleyball_graph(), key)
            )
        # 官方读取器先拼接球节点，再保留前两个通道。
        objects = np.ones((1, 41, 1, 3))
        objects[0, :, 0, :2] = self.ball
        for span in (slice(0, 41), slice(10, 30)):
            if span.start:
                args["window"] = [10, 30]
            with (
                patch.object(np, "load", side_effect=[self.pose[None], objects]),
                patch(
                    "builtins.open",
                    mock_open(read_data=pickle.dumps([(0, "synthetic")])),
                ),
            ):
                feeder = Volleyball_Feeder(**args)
            expected, _, _ = feeder[0]
            actual = ws.build_features(self.xy[span], self.ball[span])
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(
                actual,
                ws.build_features(self.xy[span], self.ball[span], self.mask[span]),
            )
            self.assertFalse(actual[[1, 3], :, -2:].any())
            self.assertTrue(actual[[1, 3], :, -3].any())

    def test_equal_to_frozen_twenty_frames(self):
        xy, ball = self.xy[10:30], self.ball[10:30]
        mask = np.random.default_rng(20).random(xy.shape[:-1]) < 0.25
        np.testing.assert_array_equal(
            ws.dependency_mask(mask)[..., 0], dependencies(mask, np.ones(12, bool))
        )
        np.testing.assert_array_equal(
            ws.build_features(xy, ball, mask), volleyball.build_features(xy, ball, mask)
        )

    def test_ball_dependencies_and_mask_values(self):
        self.mask[7, 4, 0] = self.mask[12, 4, 10] = self.mask[23, 4, 9] = True
        dep = ws.dependency_mask(self.mask)
        self.assertEqual(dep.shape, (4, 4, 41, 216, 1))
        self.assertEqual(dep.dtype, np.bool_)
        ball = dep[:, :, :, 4 * 18 + 17, 0]
        # 左腕与球在图上相连，但球的父节点只有右腕。
        expected = np.zeros_like(ball)
        expected[0, 2:, 7] = True
        expected[2, :, 12] = True
        expected[3, :2, [11, 12]] = True
        expected[3, 2:, [10, 12]] = True
        np.testing.assert_array_equal(ball, expected)
        self.assertFalse(dep[..., :72, :].any() or dep[..., 90:, :].any())
        raw = ws.build_features(self.xy, self.ball)
        post = raw.copy()
        self.assertIs(ws.apply_rmfm(post, self.mask), post)
        np.testing.assert_array_equal(post[~dep], raw[~dep])
        angles = np.zeros_like(dep)
        angles[2, 2:] = dep[2, 2:]
        np.testing.assert_array_equal(post[angles], np.pi / 2)
        np.testing.assert_array_equal(post[dep & ~angles], 0)
        np.testing.assert_array_equal(
            post, ws.build_features(self.xy, self.ball, self.mask)
        )
        np.testing.assert_array_equal(post.copy(), ws.apply_rmfm(post, self.mask))

    def test_first_last_and_disjoint_missing(self):
        for frames in (20, 41):
            m = self.mask[:frames].copy()
            m[[0, 8, frames - 1], 11, 8] = True
            dep = ws.dependency_mask(m)[..., 0]
            # 右肘影响右腕的骨向量，不影响右腕本身的运动。隔帧只读两端。
            elbow, wrist = 11 * 18 + 8, 11 * 18 + 10
            for s, node in ((1, elbow), (3, elbow), (3, wrist)):
                np.testing.assert_array_equal(
                    np.flatnonzero(dep[s, 0, :, node]), [0, 7, 8]
                )
                np.testing.assert_array_equal(
                    np.flatnonzero(dep[s, 2, :, node]), [0, 6, 8, frames - 3]
                )
            self.assertFalse(dep[1, :, :, wrist].any())
            self.assertFalse(dep[[1, 3], :, -2:].any())
            self.assertTrue(dep[2, :, -1, wrist].all())

    def test_no_implicit_mask_or_visibility(self):
        self.xy[0, 1] = 0
        self.ball[0] = 0
        before = self.xy.copy()
        raw = ws.build_features(self.xy, self.ball, self.mask)
        self.assertFalse(ws.dependency_mask(self.mask).any())
        np.testing.assert_array_equal(raw, ws.build_features(self.xy, self.ball))
        np.testing.assert_array_equal(self.xy, before)
        for xy, b in (
            (self.pose, self.ball),
            (self.xy[:-1], self.ball[:-1]),
            (self.xy, self.ball[:20]),
            (self.xy, self.ball * np.nan),
        ):
            with self.assertRaises(ValueError):
                ws.build_features(xy, b)
        for mask in (self.mask.astype(int), self.mask[:20], self.mask[..., :16]):
            with self.assertRaises(ValueError):
                ws.apply_rmfm(raw, mask)
        with self.assertRaises(ValueError):
            ws.apply_rmfm(raw[..., 0], self.mask)
