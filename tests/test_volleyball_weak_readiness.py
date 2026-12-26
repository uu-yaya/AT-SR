"""可观测输入、消融对照、正式入口隔离。只用合成坐标和名册。"""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from utils.experiment.volleyball_weak.runner import matrix, protocol, repair
from utils.experiment.volleyball_weak.roster import roster
from utils.io import read


class WeakReadiness(unittest.TestCase):
    @staticmethod
    def example():
        xy = np.zeros((41, 12, 17, 2))
        xy[:, 0, :, 0] = np.arange(17) * 10 + 100
        xy[:, 0, :, 1] = np.arange(41)[:, None] + 200
        xy[14, 0, 9] += [480, 270]
        xy[15:25, 0, 9] = 0
        return xy

    def test_protocol_and_extra_controls(self):
        spec, plan, pairs = matrix.load()
        self.assertEqual(len(spec["recognition"]), 13)
        self.assertIn(("C0", 0, "Miss-Only"), plan)
        self.assertIn(("C0", "Clean-Ref", "Miss-Only"), pairs)
        self.assertIn(("C0", "Miss-Only", "AT-SR-W"), pairs)
        self.assertEqual(
            [(a, b) for c, a, b in pairs if c == "C14"], [("w/o RMFM", "AT-SR-W")]
        )
        self.assertIn(("WS-S2", "w/o OFMR", "AT-SR-W"), pairs)
        self.assertEqual(sum(a.startswith("w/o ") for _, a, _ in pairs), 9)
        self.assertFalse({c for c, _, _ in plan} & matrix.LOCAL_ONLY)
        spec["recognition"]["C0"].remove("Miss-Only")
        with (
            patch.object(yaml, "safe_load", return_value=spec),
            self.assertRaises(ValueError),
        ):
            matrix.load()

    def test_inputs_checked_before_read(self):
        loader = Mock()
        make = matrix.provider(loader, "validation")
        for sid, c, d, m in [
            (roster()["train"][0], "C0", 0, "Clean-Ref"),
            (roster()["validation"][0], "WS-S1", 1, "w/o OFMR"),
            (roster()["validation"][0], "C0", False, "Miss-Only"),
        ]:
            with self.assertRaises(ValueError):
                make(sid, c, d, m)
        loader.assert_not_called()

    def test_gate_closed_even_with_verify_receipt(self):
        for stage in ("train", "predict", "score"):
            with self.assertRaises(ValueError):
                protocol.require_frozen(matrix.SPEC, stage)

    def test_all_arms_share_missing_and_offset_controls(self):
        xy = self.example()
        original = xy.copy()
        miss = repair.repair(xy, "Miss-Only")
        self.assertEqual(int(miss["written"].sum()), 10)
        self.assertFalse(miss["accepted"].any())
        self.assertFalse(miss["M_remain"].any())
        for arm in ("V", "R", "W"):
            full = repair.repair(xy, "AT-SR-" + arm)
            naive = repair.repair(xy, "Naive-Rep-" + arm)
            np.testing.assert_array_equal(full["alarm"], naive["alarm"])
            self.assertTrue(full["alarm"].any())
            mask = full["explicit_missing"]
            np.testing.assert_array_equal(
                naive["coordinates"][mask], miss["coordinates"][mask]
            )
        no_update = repair.repair(xy, "w/o OFMR")
        np.testing.assert_array_equal(
            no_update["coordinates"][mask], miss["coordinates"][mask]
        )
        np.testing.assert_array_equal(no_update["after_offsets"], full["after_offsets"])
        np.testing.assert_array_equal(original, xy)
        with self.assertRaises(ValueError):
            repair.repair(xy[10:30], "AT-SR-R")
        with self.assertRaises(ValueError):
            repair.repair(xy, cutoff=0.746)

    def test_c14_never_drops_clip(self):
        xy = self.example()
        xy[:, 0, 9] = 0
        state = repair.repair(xy)
        self.assertTrue(state["reject"])
        self.assertFalse(state["alarm"].any())
        self.assertEqual(int(state["M_remain"].sum()), 41)
        np.testing.assert_array_equal(
            repair.repair(xy, "w/o RMFM")["coordinates"], state["coordinates"]
        )
        ball = np.ones((41, 2))
        with_mask = repair.features(xy, ball, "AT-SR-W")
        without = repair.features(xy, ball, "w/o RMFM")
        self.assertTrue(np.any(with_mask != without))
        np.testing.assert_array_equal(ball, np.ones_like(ball))

    def test_component_support(self):
        results = protocol.RESULTS / protocol.EVIDENCE["components"]
        items = read(results)["detectors"]
        xy = self.example()
        can, masks = repair.detection_ablation(xy, items)
        self.assertTrue(can.any())
        self.assertTrue(all(not (mask & ~can).any() for mask in masks.values()))
        items["ScaleNorm"]["unit"] = "torso_length"
        with self.assertRaises(ValueError):
            repair.detection_ablation(xy, items)
