import unittest
from utils.experiment.scoring import recognition_states as rs


class States(unittest.TestCase):
    def test_v09(self):
        result = rs.count([1, 1, 1, 1, 2], [2, 2, 2, 2, 2], [1, 1, 3, 2, 1], [1] * 5)
        self.assertEqual(result["codes"], ["101", "101", "100", "100", "001"])
        self.assertEqual((result["pf"], result["nf"]), (3, 0))
        self.assertEqual(result["recovered"]["rate"], 0.5)
        self.assertIsNone(result["introduced"]["rate"])
        self.assertTrue(result["introduced"]["reason"])
        t = rs.count([1, 2], [1, 1], [2, 2], [1, 1])
        self.assertEqual((t["nf"], t["introduced"]["rate"]), (2, 1))

    def test_matrix(self):
        from utils.experiment.scoring.recognition_59a import measures

        y = list(range(8)) + [0]
        a = measures(y, list(range(8)) + [2])
        b = measures(y, y)
        p = rs.panel([a, a, b])
        self.assertAlmostEqual(p["mca"]["mean"], 25 / 27)
        self.assertAlmostEqual(p["mpca"]["mean"], 23 / 24)
        self.assertAlmostEqual(p["rows"][0][0], 2 / 3)
        self.assertIsNone(rs.panel([measures([0], [1])])["rows"][1])
        a["matrix"][0][0] += 1
        with self.assertRaises(ValueError):
            rs.panel([a])
