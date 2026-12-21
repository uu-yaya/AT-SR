"""V15。只读复评分、候选身份与稀疏登记。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests import test_sor_inputs
from tests.test_sor_candidates import window
from utils.experiment.inputs import dependencies
from utils.experiment.predict.pad_trace import trace
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict import sor_stage as producer
from utils.experiment.scoring import sor, sor_stage


class Integrity(TestCase):
    def test_matching_candidate_and_write_tampering(self):
        for method, end in (("O0", 7), ("O2", 11), ("O-FB", 11), ("O-FB", 12)):
            x = window()
            x[7:end, 0, 7] = 0
            z = trace(x)
            alarm = full_alarm(z)
            d = {k: v.copy() for k, v in producer.compute(z, alarm, method).items()}
            i = int(np.flatnonzero(d["available"])[0])
            self.assertEqual(
                d["source"][i], 4 if end == 12 else 1 if method == "O0" else 3
            )
            with (
                self.subTest(method=method, end=end),
                patch.object(producer, "compute", side_effect=AssertionError),
            ):
                sor_stage.validate(z, alarm, dict(d), method)
                at = tuple(d["idx"][i, 1:])
                d["candidate_xy"][i, 0] += 4.75
                d["after_offsets"][at] = d["candidate_xy"][i]
                d["changed"][at] = (
                    np.linalg.norm(d["after_offsets"][at] - z["raw"][at]) > 1e-6
                )
                with self.assertRaisesRegex(ValueError, "candidate_xy"):
                    sor_stage.validate(z, alarm, d, method)

    def test_alarm_binding_projection(self):
        f = test_sor_inputs.Handoff()
        f.setUp()
        self.addCleanup(f.doCleanups)
        both = f.predict(f.prepare())
        clean = f.predict(f.prepare(conditions=["C0"]))

        def verify(run):
            return sor.verify(run, run.parents[1] / "private.json")[0]

        digest = verify(both)
        isolated = verify(clean)
        original = dependencies.read

        def missing(path):
            if "/missing/bindings/" in str(path):
                raise FileNotFoundError("missing binding")
            return original(path)

        with patch.object(dependencies, "read", missing):
            with self.assertRaisesRegex(FileNotFoundError, "missing binding"):
                verify(both)
            self.assertEqual(verify(clean), isolated)
        self.assertEqual(verify(both), digest)
