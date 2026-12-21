"""#61 V03。仅合成输入，固定完整 PAD 的报警后分别核验三组候选。"""

from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from atsr.sor.independent_temporal_reference_construction import (
    Reason, Source, apply_offsets, offset_candidates, prepare_offsets,
)
from utils.experiment.predict.pad_trace import trace
from utils.experiment.predict.sor_candidates import candidate_rows, direct_offsets


def window(players=1):
    x = np.full((20, players, 17, 2), 100.0)
    x[:, :, [11, 12], 1] = 112
    x[6, 0, 7, 0] = 237
    return x


class TemporalCandidates(TestCase):
    def check_frozen(self, pad):
        before = {k: v.copy() for k, v in pad.items()}
        frozen = prepare_offsets(pad)
        actual = direct_offsets(pad)
        for name, options in (
            ("O0", {}), ("O2", {"max_span": 6}),
            ("O-FB", {"max_span": 6, "base": "O2"}),
        ):
            out = actual[name]
            expected = offset_candidates(frozen, name, **options)
            xoff = apply_offsets(pad["raw"], expected)
            np.testing.assert_array_equal(out.after_offsets, xoff)
            np.testing.assert_array_equal(out.observed, pad["observed"])
            np.testing.assert_array_equal(out.occupied, pad["occupied"])
            accepted = np.zeros_like(out.observed)
            accepted[tuple(expected["idx"][expected["available"], 1:].T)] = True
            np.testing.assert_array_equal(out.accepted, accepted)
            changed = np.linalg.norm(xoff - pad["raw"], axis=-1) > 1e-6
            np.testing.assert_array_equal(out.changed, changed)
            self.assertEqual(set(out.rows), expected.keys() - {"write", "changed"})
            for key, values in out.rows.items():
                np.testing.assert_array_equal(values, expected[key], err_msg=key)
        for key in before:
            np.testing.assert_array_equal(pad[key], before[key])
        return actual

    def test_span_and_fallback_references(self):
        for end in (11, 12):
            x = window()
            x[7:end, 0, 7] = 0
            x[end:, 0, 7, 0] = 130
            result = self.check_frozen(trace(x))
            rows = result["O-FB"].rows
            self.assertEqual(rows["idx"].tolist(), [[0, 6, 0, 7]])
            self.assertEqual((rows["left"][0], rows["right"][0]), (5, end))
            self.assertEqual(rows["span"][0], end - 5)
            self.assertEqual(rows["fallback_attempted"][0], end == 12)
            self.assertEqual(rows["fallback_used"][0], end == 12)
            self.assertEqual(result["O2"].accepted[6, 0, 7], end == 11)
            self.assertTrue(result["O0"].accepted[6, 0, 7])
            self.assertTrue(result["O-FB"].accepted[6, 0, 7])
            if end == 11:
                self.assertEqual(rows["ref_frames"].tolist(), [[5, 11]])
                self.assertEqual(rows["candidate_xy"][0, 0], 105.0)
            else:
                self.assertEqual(rows["ref_frames"].tolist(), [[5, 7]])
                self.assertEqual(rows["source"][0], Source.O0_SPAN_FALLBACK)
                self.assertEqual(result["O2"].rows["reason"][0], Reason.SPAN_EXCEEDED)
                self.assertEqual(result["O2"].after_offsets[6, 0, 7, 0], 237)

    def test_missing_side_never_falls_back(self):
        for left in (True, False):
            x = window()
            if left:
                x[:6, 0, 7] = 0
                x[7, 0, 7, 0] = 190
            else:
                x[7:, 0, 7] = 0
                x[5, 0, 7, 0] = 190
            result = self.check_frozen(trace(x))
            rows = result["O-FB"].rows
            i = np.flatnonzero(rows["idx"][:, 1] == 6).item()
            self.assertEqual(rows["left" if left else "right"][i], -1)
            self.assertEqual(rows["span"][i], -1)
            self.assertFalse(rows["fallback_attempted"][i])
            self.assertEqual(rows["reason"][i], Reason.NO_BILATERAL_ORIGINAL_REF)
            self.assertTrue(result["O0"].accepted[6, 0, 7])
            self.assertFalse(result["O-FB"].accepted[6, 0, 7])

    def test_failed_fallback_keeps_target_and_failure_record(self):
        x = window()
        x[7:12, 0, 7] = 0
        pad = trace(x)
        # 注入邻帧不可用故障，验证候选层的失败路径。正常 PAD 会先跳过不完整窗口。
        filled = pad["filled"].copy()
        filled[7, 0, 7] = False
        result = self.check_frozen(dict(pad, filled=filled))
        rows = result["O-FB"].rows
        self.assertEqual(rows["reason"][0], Reason.SPAN_EXCEEDED_O0_UNAVAILABLE)
        self.assertTrue(rows["fallback_attempted"][0])
        self.assertFalse(rows["fallback_used"][0])
        self.assertEqual(rows["ref_frames"].tolist(), [[-1, -1]])
        self.assertTrue(np.isnan(rows["candidate_xy"]).all())
        for out in result.values():
            self.assertFalse(out.accepted.any())
            np.testing.assert_array_equal(out.after_offsets, x)

    def test_repeated_endpoint_and_multiple_alarms_use_original_window(self):
        x = window()
        x[[5, 7], 0, 7] = 0
        result = self.check_frozen(trace(x))
        # 第 6 帧同时用于临时填补第 5、7 帧。两次依赖仍对应同一个报警点。
        adjacent = result["O0"].rows
        self.assertEqual(adjacent["idx"][:, 1].tolist(), [4, 6, 8])
        self.assertEqual(adjacent["n_self"].tolist(), [1, 2, 1])
        self.assertEqual(adjacent["candidate_xy"][:, 0].tolist(), [134.25, 168.5, 134.25])
        # 另两个报警点不能成为独立参考，先写回其中一个也不能改变后续候选。
        full = result["O-FB"].rows
        self.assertEqual(full["ref_frames"].tolist(), [[3, 9]] * 3)
        self.assertEqual(full["candidate_xy"][:, 0].tolist(), [100.0] * 3)
        self.assertTrue((result["O-FB"].after_offsets[[5, 7], 0, 7] == 0).all())

    def test_valid_origin_and_unchanged_slot_identity(self):
        x = window(3)
        x[:, 1] = 0
        x[:6, 0, 7] = [1, 2]
        x[7:, 0, 7] = [-1, -2]
        x[[2, 17], 2, 9, 0] = 230
        observed = np.any(x != 0, axis=-1)
        observed[1, 2, 10] = False  # 掩码排除的非零占位仍应原样保留。
        for out in self.check_frozen(trace(x, observed=observed)).values():
            self.assertTrue(out.accepted[6, 0, 7])
            self.assertTrue(out.observed[6, 0, 7])
            np.testing.assert_array_equal(out.after_offsets[6, 0, 7], [0.0, 0.0])
            self.assertTrue(out.accepted[[2, 17], 2, 9].all())
            self.assertFalse(out.accepted[:, 1].any())
            np.testing.assert_array_equal(out.after_offsets[~observed], x[~observed])

    def test_no_alarms_or_rejected_window(self):
        for value in (100, 0):
            x = window()
            x[:, 0, 7] = value
            for out in self.check_frozen(trace(x)).values():
                self.assertEqual(out.rows["idx"].shape, (0, 4))
                self.assertFalse(out.accepted.any())
                np.testing.assert_array_equal(out.after_offsets, x)

    def test_strict_pixel_distance_after_acceptance(self):
        # 用可合成的小躯干尺度使不足 1e-6 像素的偏移也能触发真实 PAD。
        x = window() * 1e-9
        for out in self.check_frozen(trace(x)).values():
            self.assertTrue(out.accepted[6, 0, 7])
            self.assertFalse(out.changed.any())
            self.assertNotEqual(out.after_offsets[6, 0, 7, 0], x[6, 0, 7, 0])

    def test_randomized_equivalence_to_frozen_candidates(self):
        rng = np.random.default_rng(61061)
        for i in range(180):
            players = (1, 3, 12)[i % 3]
            x = rng.normal(100, 5, (20, players, 17, 2))
            x[:, :, [11, 12], 1] += 20
            mask = rng.random(x.shape[:-1]) < 0.09
            x[mask] += rng.normal(0, 60, x[mask].shape)
            x[rng.random(x.shape[:-1]) < (0.05, 0.15, 0.35)[i % 3]] = 0
            if i % 5 == 2:
                x[:, 0] = 0
            if i % 11 == 0:
                x[:, -1, 4] = 0
            with self.subTest(window=i):
                self.check_frozen(trace(x))

    def test_candidate_stage_isolation(self):
        pad = trace(window())
        with ExitStack() as stack:
            for path in (
                "atsr.sor.neighbour_candidates.bone_features",
                "atsr.sor.neighbour_candidates.motion_features",
                "atsr.sor.bone_length_consistency_evaluation.bone_features",
                "atsr.pipeline.candidate_evidence",
                "atsr.pipeline.gate",
                "atsr.pipeline.restore_missing",
            ):
                stack.enter_context(patch(path, side_effect=AssertionError(path)))
            out = direct_offsets(pad)["O-FB"]
            with patch("utils.experiment.predict.sor_candidates.apply_offsets",
                       side_effect=AssertionError("Unexpected write")):
                rows = candidate_rows(pad)
                for key, values in out.rows.items():
                    np.testing.assert_array_equal(rows[key], values)

    def test_invalid_layout_or_alarm_is_rejected(self):
        pad = trace(window())
        for bad in (
            dict(frames=pad["frames"] + 1),
            dict(alarm=np.zeros_like(pad["observed"])),
            dict(score=np.zeros_like(pad["score"])),
            dict(reject=1),
            dict(occupied=np.array([False])),
        ):
            with self.assertRaises(ValueError):
                direct_offsets(dict(pad, **bad))
        with self.assertRaises(ValueError):
            candidate_rows(pad, "O1")
