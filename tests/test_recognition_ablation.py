import unittest
import numpy as np
from tests.test_sor_blce import critical
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict import recognition_paths as paths
from utils.experiment.inputs.recognition_cases import template
from utils.experiment.scoring import (
    recognition_paths as checks,
    recognition_ablation as ab,
)
from utils.experiment.scoring import sor_gates


class Ablation(unittest.TestCase):
    def test_threshold(self):
        z = critical()
        alarm = full_alarm(z)
        control = paths.offsets(z, alarm, "Naive-Rep")
        rows = paths.offsets(z, alarm, "w/o ITRC")
        np.testing.assert_array_equal(control["candidate_xy"], rows["candidate_xy"])
        self.assertEqual(rows["ext"][1], 0.18359375)
        self.assertFalse(rows["decision"][1])
        self.assertTrue(control["accepted"][alarm][1])
        sor_gates.check(z, alarm, rows, "full", reference="O0")
        rows["decision"][1] = True
        with self.assertRaises(ValueError):
            sor_gates.check(z, alarm, rows, "full", reference="O0")

    def test_seal(self):
        for method in ("w/o ITRC", "w/o SCG"):
            d = paths.build(method, template("spike"))
            d["logits"] = np.zeros(8, np.float32)
            checks.inspect(method, d)
            d["sor_ext"][0] += 1e-13
            with self.assertRaises(ValueError):
                checks.inspect(method, d)

    def test_change(self):
        p = np.array([[0.0, 0.0], [0.0, 0.0]])
        q = np.array([[1.0e-6, 0.0], [0.8e-6, 0.8e-6]])
        np.testing.assert_array_equal(ab.distance(p, q), [False, True])
        x = np.array([1e-6, 0.0], np.float32)
        self.assertFalse(ab.changed(x, np.zeros_like(x)).any())
        x[0] = np.nextafter(x[0], np.float32(1))
        self.assertTrue(ab.changed(x, np.zeros_like(x)).any())
