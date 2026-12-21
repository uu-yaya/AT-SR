"""原始识别路径 V03，不能通过修复入口补齐显式或天然缺失。"""

import unittest
import numpy as np
from unittest.mock import patch
from atsr.recognizers import mpgcn_direct as direct
from utils.experiment.predict import mpgcn_direct as proof


class Raw(unittest.TestCase):
    def test_observable_inputs(self):
        x = proof.fixture()
        for key in ("frames", "ball_frames", "persons", "joints"):
            bad = x[key].copy()
            bad[[0, 1]] = bad[[1, 0]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                direct.streams(**dict(x, **{key: bad}))
        for key in ("xy", "ball"):
            with self.assertRaises(ValueError):
                direct.streams(**dict(x, **{key: x[key][10:30]}))
            bad = x[key].astype(float)
            bad.flat[0] = np.nan
            with self.assertRaises(ValueError):
                direct.streams(**dict(x, **{key: bad}))
        for key in ("observed", "occupied"):
            with self.assertRaises(ValueError):
                direct.streams(**dict(x, **{key: x[key].astype(int)}))

    def test_independent(self):
        x = proof.fixture()
        import mpgcn.dataset.atsr_feeders.volleyball as base

        with (
            patch.object(base, "repair_window", side_effect=AssertionError),
            patch.object(base, "mask_residual_features", side_effect=AssertionError),
        ):
            a = direct.streams(**x)
        self.assertEqual(a.dtype, np.float32)
        proof.check(x, a)
        for bad in [a[[1, 0, 2, 3]], np.roll(a, 1, axis=2), np.roll(a, 18, axis=3)]:
            with self.assertRaisesRegex(ValueError, "component"):
                proof.check(x, bad)
        for name, tweak in [
            ("ball", lambda a: np.roll(a, 1, axis=0)),
            ("xy", lambda a: a[:, :, ::-1, :]),
        ]:
            with self.assertRaises(ValueError):
                proof.check(x, direct.streams(**dict(x, **{name: tweak(x[name])})))

    def test_wrong_graph_and_silent_changes(self):
        x = proof.fixture()
        g = proof.volleyball_graph()
        bad = g.A.copy()
        bad[0, 0, 0] = 0
        with patch.object(g, "A", bad), self.assertRaises(AssertionError):
            proof.graph_check()
        for name, idx in (("ball", (22, 0)), ("xy", (10, 7, 10, 0))):
            changed = x[name].copy()
            changed[idx] = 100
            with self.assertRaisesRegex(ValueError, "component"):
                proof.check(x, direct.streams(**dict(x, **{name: changed})))

    def test_real_forward_hook_on_synthetic(self):
        r = proof.verify()
        self.assertEqual(r["shape"], [1, 4, 4, 20, 216, 1])
        self.assertEqual(r["different"], 0)
        self.assertEqual(r["entries"], 69120)
