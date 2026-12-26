"""WS-41 实验 3.2 独立核验。仅使用合成人体和球轨迹。"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mpgcn.dataset.atsr_feeders import volleyball_weak as ws
from utils.experiment.scoring import rmfm

BASE = Path(__file__).resolve().parents[1] / "experiments/volleyball-weak/recovery"
with patch.object(sys, "path", [str(BASE), *sys.path]):
    from feature_check import COLUMNS, GROUPS, measure


class WeakFeatureCheck(unittest.TestCase):
    def setUp(self):
        self.xy = np.zeros((41, 12, 17, 2))
        self.xy[:, 2] = np.random.default_rng(2).uniform(10, 100, (41, 17, 2))
        self.ball = np.arange(82, dtype=float).reshape(41, 2)
        self.art = np.zeros((41, 12, 17), bool)

    def inputs(self, residual=None):
        missing = ~(self.xy != 0).any(-1)
        native = missing & ~missing.all((0, 2))[None, :, None]
        residual = self.art.copy() if residual is None else residual
        target = self.xy.copy()
        target[residual] = 0
        pre = ws.build_features(target, self.ball)
        post = ws.apply_rmfm(pre.copy(), residual)
        ref = ws.build_features(self.xy, self.ball)
        return pre, post, ref, residual, self.art, native

    def test_empty_scope_and_unchanged(self):
        inputs = self.inputs()
        result = measure(*inputs)
        self.assertEqual(tuple(result), GROUPS)
        for name, counts in result.items():
            self.assertEqual(tuple(counts), COLUMNS)
            self.assertEqual(
                counts["defined"], 18 * 2 * (39 if name[0] in "VM" else 41)
            )
            self.assertFalse(any(counts[k] for k in COLUMNS[1:]))
        inputs[1][0, 2, 1, 37] += 2
        with self.assertRaises(ValueError):
            measure(*inputs)
        self.xy.fill(0)
        self.assertFalse(any(g["defined"] for g in measure(*self.inputs()).values()))

    def test_wrist_whole_window_invalid_ball_and_unchanged_eligible(self):
        self.art[:, 2, 10] = True
        self.ball[4] = 0
        inputs = self.inputs()
        r = measure(*inputs, ball=self.ball)
        self.assertEqual(r, measure(*inputs))
        # 绝对位置已经是零，但这 82 个分量仍须进入配对评价。
        a = r["J_absolute"]
        self.assertEqual((a["dependent"], a["changed"], a["eligible"]), (82, 0, 82))
        self.assertAlmostEqual(a["sum_abs_pre"], self.xy[:, 2, 10].sum())
        self.assertEqual(a["sum_abs_post"], a["sum_abs_pre"])
        # 第 4 帧球坐标双零，仍计入骨段屏蔽，排除该球帧的偏差。
        for name in ("B_vector", "B_angle"):
            self.assertEqual((r[name]["dependent"], r[name]["eligible"]), (164, 162))
        for step in (1, 2):
            self.assertEqual(r[f"V_{step}"]["eligible"], 78)
            m = r[f"M_{step}"]
            self.assertEqual((m["dependent"], m["eligible"]), (156, 152))
        self.assertLess(r["B_angle"]["sum_abs_post"], 162 * np.pi / 2)
        self.assertGreater(r["B_vector"]["sum_abs_post"], 162 * np.pi / 2)

    def test_native_and_missing_parent_are_never_reference(self):
        self.xy[4, 2, 8] = 0
        self.art[4, 2, 10] = True
        # 即使原生缺失的肘已填补，腕部骨段仍缺原始参照，球到右腕则可评价。
        r = measure(*self.inputs())
        self.assertEqual(
            (r["B_vector"]["dependent"], r["B_vector"]["eligible"]), (4, 2)
        )
        resid = self.art.copy()
        resid[4, 2, 8] = True
        r = measure(*self.inputs(resid))
        self.assertEqual((r["B_angle"]["dependent"], r["B_angle"]["eligible"]), (6, 2))
        self.assertEqual(r["J_absolute"]["eligible"], 2)
        self.art.fill(False)
        resid[4, 2, 10] = False
        r = measure(*self.inputs(resid))
        self.assertTrue(r["B_vector"]["changed"])
        self.assertFalse(any(g["eligible"] for g in r.values()))

    def test_last_nose_and_motion_endpoints(self):
        self.art[40, 2, 0] = True
        self.ball[40] = 0
        r = measure(*self.inputs())
        self.assertEqual(
            (r["J_relative"]["dependent"], r["J_relative"]["eligible"]), (36, 34)
        )
        self.assertEqual(r["V_1"]["dependent"], 0)
        self.assertEqual(r["V_2"]["dependent"], 2)
        self.assertEqual(r["M_1"]["dependent"], 0)
        self.assertEqual(r["M_2"]["dependent"], r["B_vector"]["dependent"])

    def test_frozen_component_domain_on_shared_frames(self):
        # 缺失只放在前 18 帧，新增的时序起点不接触这些缺失。
        rng = np.random.default_rng(3)
        self.art[:18, 2] = rng.random((18, 17)) < 0.4
        self.xy[5:9, 2, 1:7] = 0
        self.art[5:9, 2, 1:7] = False
        self.ball[8] = 0
        resid = self.art.copy()
        resid[::2] = False
        resid[7, 2, 6] = True
        pre, post, ref, *masks = self.inputs(resid)
        r = measure(pre, post, ref, *masks)
        obs = (self.xy[:20] != 0).any(-1)
        slots = obs.any((0, 2))
        dep = rmfm.dependencies(resid[:20], slots)
        valid = rmfm.dependencies((resid & self.art)[:20], slots)
        valid &= rmfm.available(obs, slots, self.ball[:20])
        for idx, name in enumerate(GROUPS):
            i, j = divmod(idx, 2)
            k = i, slice(2 * j, 2 * j + 2), slice(0, 18 if i in (1, 3) else 20)
            a, b, c = [x[..., 0][k] for x in (pre, post, ref)]
            self.assertEqual(r[name]["dependent"], dep[k].sum())
            self.assertEqual(r[name]["changed"], (np.abs(a - b) > 1e-6).sum())
            self.assertEqual(r[name]["eligible"], valid[k].sum())
            self.assertAlmostEqual(
                r[name]["sum_abs_pre"], np.abs(a - c)[valid[k]].sum()
            )
            self.assertAlmostEqual(
                r[name]["sum_abs_post"], np.abs(b - c)[valid[k]].sum()
            )

    def test_reject_bad_masking_reference_and_padding(self):
        self.art[4, 2, 10] = True
        inputs = self.inputs()
        for idx in (
            (2, 2, 4, 53),
            (2, 1, 4, 53),
            (0, 0, 4, 53),
            (3, 2, 39, 36),
            (1, 0, 40, 36),
            (0, 3, 2, 0),
        ):
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                q = inputs[1].copy()
                q[idx] += 1.0
                measure(inputs[0], q, *inputs[2:])
        with self.assertRaises(ValueError):
            measure(*inputs, ball=self.ball + 1)
        with self.assertRaises(ValueError):
            measure(*inputs[:3], self.art.astype(int), *inputs[4:])
        with self.assertRaises(ValueError):
            measure(*inputs[:4], np.zeros_like(self.art), inputs[-1])
