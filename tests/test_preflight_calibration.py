"""F04 单域合成，手算与拒调复验。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from utils.experiment import preflight_calibration as pc
from utils.experiment.preflight import digest


class Calibration(TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(pc.vb, "ball_track", side_effect=AssertionError),
            patch.object(pc.vb, "private_rows", side_effect=AssertionError),
        ):
            cls.view = pc.sources.synthetic_view("calibrate", "train")
            cls.seal, cls.pin = pc.seal_calibration(cls.view)

    def test_analytic_nonzero_window(self):
        # 一个有效槽位，肩髋距离 2。两次单关节脉冲和一次全身同步位移。
        xy = np.zeros((20, 12, 17, 2))
        xy[:, 0] = 50
        xy[:, 0, [11, 12], 1] = 52
        xy[5, 0, 0, 0] += 4
        xy[10, 0, 0, 0] += 2
        xy[14, 0, :, 0] += 4
        observed = (xy != 0).any(-1)
        row = dict(xy=xy, observed=observed, occupied=observed.any((0, 2)))
        # 未登记的数值反例不经过封存入口。
        result = pc._compute([row], pc.calibration_profile("volleyball_hrnet"))
        rows = {r["key"]: r for r in result["thresholds"] + result["boundaries"]}
        # 272 个合格中心。筛峰后只有 2 与 1，索引 269.645 落在 0 和 1 之间。
        self.assertEqual(rows["G/3"]["included"], 272)
        self.assertEqual(rows["G/3"]["peaks"], 2)
        self.assertAlmostEqual(rows["G/3"]["threshold"], 0.645)
        self.assertAlmostEqual(rows["ScaleNorm"]["threshold"], 1.29)
        self.assertEqual(rows["ScaleNorm"]["unit"], "pixel")
        self.assertEqual(rows["MedSub"]["threshold"], 2)
        # 保留两侧非峰后第二、三大为并列的 1。相等不报警。
        self.assertEqual(rows["PeakFilter"]["threshold"], 1)
        self.assertEqual(rows["PeakFilter"]["alarms"], 1)
        self.assertEqual(rows["PeakFilter"]["sample_zeros"], 266)
        self.assertEqual(rows["G/3"]["sample_zeros"], 270)
        self.assertEqual(rows["reference_scale"]["threshold"], 2)
        self.assertEqual(rows["reference_scale"]["at_or_above"], 1)
        self.assertEqual(rows["reference_norm"]["below"], 0)
        self.assertEqual(rows["reference_norm"]["at_or_above"], 16)

    def test_train_only(self):
        with patch.object(pc, "_compute", side_effect=AssertionError):
            for changes in (
                dict(split="test"),
                dict(role="validate"),
                dict(formal_eligible=True),
            ):
                with self.assertRaises(ValueError):
                    pc.seal_calibration(self.view | changes)
            first = self.view["rows"][0]
            for changes in (
                dict(split="validation"),
                dict(member=self.view["rows"][1]["member"]),
                dict(xy=self.view["rows"][1]["xy"]),
            ):
                with patch.dict(first, changes), self.assertRaises(ValueError):
                    pc.seal_calibration(self.view)

    def test_offline_reuse(self):
        with (
            patch.object(pc, "_compute", side_effect=AssertionError),
            patch.object(pc.vb, "rows", side_effect=AssertionError),
            patch.object(pc.calibration, "calibrate", side_effect=AssertionError),
            patch.object(pc.pad_trace, "trace", side_effect=AssertionError),
        ):
            summary = pc.verify_calibration(self.seal, self.pin)
            self.assertEqual((summary["thresholds"], summary["boundaries"]), (25, 2))
            self.assertEqual(summary["synthetic_threshold"], 0.0)
            self.assertEqual(summary["frozen_threshold"], 1.330834063894972)
            self.assertEqual(
                self.seal["thresholds"][2]["included"], 2720 * 11 * 17 * 16
            )
            self.assertEqual(self.seal["boundaries"][1]["included"], 2720 * 11)
            for request, count in [
                ("1.1", 1),
                ("1.2", 4),
                ("1.2-fixed", 1),
                ("1.3A", 5),
                ("1.3B", 18),
                ("1.4", 1),
                ("grouping", 2),
            ]:
                values = pc.parameters(self.seal, self.pin, request)
                self.assertEqual(len(values["items"]), count)
                self.assertEqual(values["pin"], self.pin)
                self.assertFalse(values["formal_eligible"])
                self.assertNotIn("members", values)
                if request == "1.3A":
                    self.assertEqual(
                        [v["alpha"] for v in values["items"]],
                        [0.001, 0.002, 0.005, 0.01, 0.02],
                    )
                    self.assertTrue(all(v["threshold"] == 0 for v in values["items"]))
                elif request != "grouping":
                    self.assertEqual(values["items"][0]["threshold"], 1.330834063894972)
            with self.assertRaises(ValueError):
                pc.parameters(self.seal, self.pin, "unknown")

    def test_missing_duplicate_and_forged_rows(self):
        for group in ("thresholds", "boundaries"):
            for operation in ("drop", "duplicate", "reverse"):
                bad = deepcopy(self.seal)
                if operation == "drop":
                    bad[group].pop()
                if operation == "duplicate":
                    bad[group][1] = bad[group][0]
                if operation == "reverse":
                    bad[group].reverse()
                with self.assertRaises(ValueError):
                    pc.verify_calibration(bad, self.pin)
        for field, value in [
            ("split", "test"),
            ("training_binding", "forged"),
            ("precision", "float32"),
            ("formal_eligible", True),
        ]:
            bad = deepcopy(self.seal)
            bad["contract"][field] = value
            pin = digest({k: bad[k] for k in ("contract", "index")})
            with self.assertRaisesRegex(ValueError, "contract"):
                pc.verify_calibration(bad, pin)
        bad = deepcopy(self.seal)
        bad["thresholds"][0]["threshold"] = 1
        bad["index"]["G/1"] = digest(bad["thresholds"][0])
        pin = digest({k: bad[k] for k in ("contract", "index")})
        with self.assertRaisesRegex(ValueError, "index"):
            pc.verify_calibration(bad, pin)

    def test_precise_impact_and_recovery(self):
        for group, i, affected in [
            ("thresholds", 0, ["1.3A"]),
            ("thresholds", 5, ["1.3B"]),
            ("thresholds", 24, ["1.2"]),
            ("boundaries", 0, ["grouping"]),
        ]:
            bad = deepcopy(self.seal)
            bad[group][i]["threshold"] += 1
            with self.assertRaises(ValueError):
                pc.verify_calibration(bad, self.pin)
            self.assertEqual(pc.inspect_calibration(bad, self.pin)["blocked"], affected)
            with self.assertRaises(ValueError):
                pc.parameters(bad, self.pin, affected[0])
            self.assertEqual(
                pc.parameters(bad, self.pin, "1.2-fixed"),
                pc.parameters(self.seal, self.pin, "1.2-fixed"),
            )
            bad[group][i] = deepcopy(self.seal[group][i])
            self.assertEqual(pc.verify_calibration(bad, self.pin)["pin"], self.pin)
