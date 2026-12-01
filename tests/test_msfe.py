import unittest

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import build_features, volleyball_graph
from tests.frozen_features import four_streams


class FeatureParityTests(unittest.TestCase):
    def test_joint_and_ball_dependencies_across_20_frames(self):
        rng = np.random.default_rng(771)
        human = rng.normal(size=(20,12,17,2))
        ball = rng.normal(size=(20,2))
        missing = rng.random(human.shape[:-1]) < .15
        human[missing] = 0
        for mask in (None, np.zeros_like(missing), missing):
            expected = four_streams(human[None], ball[None], None if mask is None else mask[None], volleyball_graph())
            np.testing.assert_array_equal(build_features(human, ball, mask), expected[0])

    def test_empty_slots_and_original_ball(self):
        human = np.zeros((20,12,17,2))
        ball = np.arange(40).reshape(20,2)
        tensor = build_features(human, ball)
        for person in range(12):
            np.testing.assert_array_equal(tensor[0,:2,:,18*person+17,0],ball.T)
        with self.assertRaises(ValueError):
            build_features(human, np.full((20,2), np.nan))
