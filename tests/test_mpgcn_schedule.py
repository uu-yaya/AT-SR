"""V06。执行调度干跑，不加载网络或真实数据。"""

from copy import deepcopy
import math
import unittest
from utils.experiment.predict import mpgcn_schedule as s


class Schedule(unittest.TestCase):
    runlog: dict

    @classmethod
    def setUpClass(cls):
        cls.runlog = s.verify()

    def test_boundary(self):
        a = self.runlog
        self.assertEqual(len(a["trace"]), 11051)
        for i, v in [
            (0, 0),
            (1, 0.1 / 850),
            (849, 0.1 * 849 / 850),
            (850, 0.1),
            (11049, 0.05 * (1 - math.cos(math.pi / 10200))),
            (11050, 0),
        ]:
            self.assertAlmostEqual(a["trace"][i]["lr"], v, places=15)
        self.assertEqual(
            [r["after"] for r in a["validation"]], list(range(170, 11051, 170))
        )
        self.assertEqual(a["validation"][-1]["sizes"], [16] * 48 + [5])

    def test_drift(self):
        for bad in ("twice", "ahead", "extra", "skip", "steps", "padding"):
            r = deepcopy(self.runlog)
            if bad == "twice":
                r["trace"][850]["lr"] *= 0.1
            if bad == "ahead":
                r["trace"][0]["lr"] = r["trace"][1]["lr"]
            if bad == "extra":
                r["trace"].append(r["trace"][-1])
            if bad == "skip":
                r["validation"] = r["validation"][4::5]
            if bad == "steps":
                r["validation"][0]["after"] += 1
            if bad == "padding":
                r["validation"][0]["sizes"][-1] = 16
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.audit(r["trace"], r["validation"])
