"""独立验封，不读取真值或构造候选。"""

from unittest import TestCase
from unittest.mock import patch
from tests.test_sor_candidates import window
from utils.experiment.predict.pad_trace import trace
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict.sor_stage import compute
from utils.experiment.scoring.sor_stage import validate


class References(TestCase):
    def test_reference_binding(self):
        for end in (11, 12, 20):
            x = window()
            x[7:end, 0, 7] = 0
            z = trace(x)
            alarm = full_alarm(z)
            for method in ("O0", "O2", "O-FB"):
                d = compute(z, alarm, method)
                self.assertEqual(len(d["idx"]), 1)
                with patch(
                    "utils.experiment.predict.sor_candidates.offset_candidates",
                    side_effect=AssertionError,
                ):
                    validate(z, alarm, dict(d), method)
                    for k in (
                        "left",
                        "ref_left",
                        "bilateral",
                        "reference_states",
                        "ref_frames",
                        "ref_kind",
                        "right",
                        "span",
                        "reason",
                        "fallback_attempted",
                        "ref_xy",
                        "n_self",
                        "self_ref",
                        "o0_available",
                    ):
                        with self.subTest(method=method, k=k, end=end):
                            bad = dict(d)
                            if k == "left":
                                del bad[k]
                            else:
                                a = bad[k] = d[k].copy()
                                a.flat[0] = not a.flat[0] if a.dtype == bool else 42
                            with self.assertRaises(ValueError):
                                validate(z, alarm, bad, method)
