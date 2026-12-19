"""整窗遮挡专项只通过输入准备和实际可见文件验收。"""

from unittest.mock import patch

import numpy as np

from tests.test_missing_manifests import MaskFixture


class C14(MaskFixture):
    def check(self, **kwargs):
        return self.prepare("C14", stage="--check-c14", **kwargs)

    def test_t07_whole_region_survives_repair_until_masking(self):
        self.xy[:, 1:] = 0
        self.register()
        r = self.check()
        self.assertEqual(r["special"]["state"], "passed")
        self.assertEqual(r["special"]["quantitative_versions"], 0)
        self.assertEqual(len(r["inputs"]), 3)
        for row, manifest in zip(r["inputs"], r["manifests"]):
            self.assertEqual(manifest["attempt_count"], 1)
            self.assertEqual(manifest["regions"][0]["length"], 20)
            checks = row["trace"]
            self.assertEqual(checks["reject_reason"], "partial_observation")
            self.assertEqual(checks["written"], 0)
            self.assertEqual(checks["no_endpoints"], manifest["regions"][0]["added"])
            self.assertEqual(checks["remaining"], checks["no_endpoints"])
            self.assertEqual(checks["feature_shape"], [4, 4, 20, 216, 1])
            with np.load(self.base / "shared" / checks["detail"]) as t:
                np.testing.assert_array_equal(t["explicit"], t["remaining"])
                self.assertFalse(t["written"].any())
                self.assertTrue(t["rmfm"].any())
                self.assertFalse(t["rmfm"][[1, 3], :, 18:].any())

    def forced(self, first_success, failed=False):
        self.xy[:] = 0
        self.xy[:, 7, 10] = [35, 20]
        self.register()
        calls = []

        class Choice:
            def __init__(self, index):
                self.index = index

            def choice(self, size, n, replace):
                calls.append((size, n, replace))
                return [self.index]

        def stream(seed, key, *, attempt=1):
            return Choice(2 if key["draw"] == 1 and attempt < first_success else 3)

        with patch("utils.experiment.inputs.whole_window.research_stream", stream):
            data = self.check(failed=failed)
        self.assertEqual(calls, [(5, 1, False)] * (min(first_success, 512) + 2))
        return data

    def test_t06_reject_arm_allow_zero_additions(self):
        result = self.forced(2)
        m = result["manifests"][0]
        self.assertEqual((m["attempt_count"], m["retries"], m["added_count"]), (2, 1, 0))
        self.assertEqual(m["attempts"][0]["lost"], [7])
        self.assertEqual(m["attempts"][0]["regions"][0]["part"], "right_arm")
        self.assertEqual(m["regions"][0]["part"], "left_leg")
        self.assertEqual(result["totals"][0]["selected"], 1)
        self.assertEqual(result["totals"][0]["zero"], 1)
        self.assertFalse(result["special"]["validation_evidence"])

    def test_t07_final_attempt_success(self):
        r = self.forced(512)
        m = r["manifests"][0]
        self.assertEqual((m["attempt_count"], m["retries"]), (512, 511))
        self.assertEqual(m["attempts"][-1]["lost"], [])

    def test_t07_final_attempt_failure_is_local(self):
        r = self.forced(513, failed=True)
        (failure,) = r["failures"]
        self.assertEqual(failure["attempt_count"], 512)
        self.assertEqual(failure["lost_counts"], {"7": 512})
        self.assertEqual(failure["reason"], "attempts_exhausted")
        self.assertEqual([x["draw"] for x in r["inputs"]], [2, 3])
        self.assertEqual(r["special"]["state"], "incomplete")
        self.assertTrue(self.prepare("C1")["ok"])

    def test_actual_draw_and_resume_exclude_training_and_quantitative_inputs(self):
        initial = self.check()
        self.assertEqual(initial, self.check(operation="resume"))
        self.assertEqual(len(initial["inputs"]), 3)
        for m in initial["manifests"]:
            self.assertEqual(len({(r["slot"], r["part"]) for r in m["regions"]}), 12)
            self.assertTrue(all(r["start"] == 0 and r["length"] == 20 for r in m["regions"]))
