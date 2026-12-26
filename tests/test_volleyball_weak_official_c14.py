"""WS-41 局部 C14 的合成门禁、抽样、端点和特征计数测试，不接触真实片段。"""

from importlib import import_module
import unittest
from unittest.mock import patch

import numpy as np
from utils.io import observed, read

score = import_module("experiments.volleyball-weak.official.c14_score")
seal = score.s


class OfficialC14(unittest.TestCase):
    def setUp(self):
        self.xy = np.zeros((41, 12, 17, 2))
        self.xy[:, 0] = np.random.default_rng(9).uniform(1, 50, (41, 17, 2))
        self.ball = np.full((41, 2), 11.0)
        self.cfg = read(seal.FROZEN / "protocol.json")

    def test_gates_and_order(self):
        with patch.object(seal, "frozen", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                seal.seal()
            with self.assertRaises(ValueError):
                score.score(authorize_local=1)
        with (
            patch.object(seal, "frozen", return_value=[]),
            patch.object(score, "check_seal", side_effect=ValueError("broken seal")),
            patch.object(seal, "batches", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "broken seal"):
                score.score(authorize_local=True)

    def test_independent_replay_with_redraw(self):
        key = "80-0"
        first = seal.perturb.prepare(self.xy, split="test", sample_id=key, draw=1)
        part = first.whole[1]["regions"][0]["part"]
        j = self.cfg["missing"]["parts"][part][0]
        xy = np.zeros_like(self.xy)
        xy[:, 0, j] = self.xy[:, 0, j]
        plan = seal.perturb.prepare(xy, split="test", sample_id=key, draw=1)
        mask, record = score.replay_draw(
            observed(xy), plan.observable("C14"), key, 1, self.cfg
        )
        self.assertGreaterEqual(record["retries"], 1)
        self.assertEqual(record, plan.whole[1])
        np.testing.assert_array_equal(mask, plan.whole[0])
        self.assertFalse(mask.any())
        with self.assertRaises(ValueError):
            score.replay_draw(observed(xy), np.zeros_like(xy), key, 1, self.cfg)

    def test_native_missing_and_ball_reference(self):
        self.xy[0, 0, 10] = 0
        self.xy[3, 0, 13] = 0
        self.ball[1] = 0
        raw = self.xy.copy()
        raw[:, 0, 10] = 0
        obs = observed(self.xy)
        art = obs & ~observed(raw)
        native = ~obs & obs.any((0, 2))[None, :, None]
        _, state, pre, post = seal.infer(raw, self.ball)
        totals, err = score.tally(raw, self.xy, state, art, native, np.ones(12), 0)
        self.assertLessEqual(err, 1e-9)
        self.assertEqual(totals["native"], 2)
        self.assertEqual(totals["native_filled"], 1)
        self.assertEqual(totals["artificial_remaining"], 40)
        self.assertEqual(totals["evaluable"], 0)
        self.assertEqual(totals["residual_tracks"], 1)
        base = score.build_features(self.xy, self.ball)
        stats = score.feature.measure(
            pre, post, base, state["M_remain"], art, native, ball=self.ball
        )
        self.assertEqual(stats["J_absolute"]["eligible"], 80)
        self.assertEqual(stats["J_absolute"]["changed"], 0)
        self.assertEqual(stats["V_1"]["defined"], 39 * 18 * 2)
        for name in ("B_vector", "B_angle"):
            self.assertEqual(stats[name]["dependent"], 41 * 2 * 2)
            self.assertEqual(stats[name]["eligible"], (40 + 39) * 2)
        with self.assertRaisesRegex(ValueError, "Ball mismatch"):
            score.feature.measure(
                pre, post, base, state["M_remain"], art, native, ball=self.ball + 1
            )
        state["left"][0] = 13
        with self.assertRaises(ValueError):
            score.gaps(raw, state)

    def test_equal_weight_summary(self):
        self.assertIsNone(score.ratio(0, 0))
        result = score.summary([dict(a=i, b=None) for i in (1.0, 2.0, 3.0)], ("a", "b"))
        self.assertEqual((result["a_mean"], result["a_sd"]), (2.0, 1.0))
        self.assertEqual(result["b_n"], 0)
        self.assertIsNone(result["b_mean"])
        self.assertIsNone(result["b_sd"])
