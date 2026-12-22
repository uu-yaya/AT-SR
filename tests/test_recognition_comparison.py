import unittest
import numpy as np
from unittest.mock import patch
from utils.experiment import recognition_comparison as cc
from utils.experiment.inputs.recognition_cases import template
from utils.experiment.predict import recognition_paths as paths
from utils.experiment.scoring import recognition_paths as checks


class Controls(unittest.TestCase):
    def test_matrix(self):
        jobs = cc.pieces(["102"])
        self.assertEqual(sum(r["method"] == "Naive-Rep" for r in jobs.values()), 7)
        self.assertEqual(sum(r["method"] == "Miss-Only" for r in jobs.values()), 9)
        self.assertIn("Clean-Ref:C0", jobs)
        with self.assertRaises(ValueError):
            cc.pieces([])

    def test_endpoint_and_mask(self):
        x = template("spike")
        x["observed"][[0, 11, 19], 7, 10] = False
        for method in ("Naive-Rep", "Miss-Only"):
            with self.subTest(method=method):
                data = paths.build(method, x)
                data["logits"] = np.zeros(8, np.float32)
                with patch.object(paths, "build", side_effect=AssertionError):
                    checks.inspect(method, data)
                self.assertEqual(data["fill_scheme"], "M-A")
                if method == "Miss-Only":
                    self.assertFalse(data["accepted"].any())
                    np.testing.assert_array_equal(x["xy"], data["xoff"])
                else:
                    self.assertGreater(data["accepted"].sum(), 0)
                    np.testing.assert_array_equal(
                        data["accepted"][data["alarm"]], data["sor_available"]
                    )
                data["fill_endpoint_xy"][0, 0, 0] = 9999
                with self.assertRaises(ValueError):
                    checks.inspect(method, data)

    def test_no_endpoint(self):
        x = template("gap")
        for method in ("Naive-Rep", "Miss-Only"):
            d = paths.build(method, x)
            self.assertTrue(d["fill_M_remain"][:, 0, 10].all())
            self.assertTrue(d["dependencies"].any())

    def test_c0_distance(self):
        from utils.experiment.scoring.recognition_comparison import cost

        x = np.zeros((3, 2))
        r = dict(
            observed=np.array([True, True, False]),
            xy=x,
            fill_coordinates=np.array([[1e-6, 0], [1e-6, 1e-6], [20, 0]]),
            accepted=np.array([True, True, False]),
        )
        c = cost([r], [0, 0])
        self.assertEqual(
            (c["changed"], c["n"], c["accepted_unchanged"], c["clips"]),
            (2, 4, 2, [0, 1]),
        )
