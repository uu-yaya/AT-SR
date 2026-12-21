"""V13–14。小集合穷举只在测试使用，统计直接来自固定分母。"""

from fractions import Fraction
from itertools import combinations
from statistics import mean, stdev
from unittest import TestCase

from utils.experiment.scoring import sor_expectation as ex


def sample(draw, n, k, b, h, keep, reject, top=(0, 0)):
    q = ex.quality(n, k, b, h, dict(full=(keep, reject), topk=top))
    return dict(
        condition="C5",
        draw=draw,
        N=n,
        K=k,
        M=0,
        B=b,
        H=h,
        methods=q,
        selection=0 < k < n,
    )


class Expectation(TestCase):
    def test_enumerate_without_replacement(self):
        fixed = dict(modified=1, untouched_modified=1, error_sum=2.75)
        impacts = [(1, 0, -1.25), (1, 1, 0), (0, 0, 0)]
        for n in range(4):
            all_write = dict(
                zip(
                    fixed,
                    [
                        v + sum(p[i] for p in impacts[:n])
                        for i, v in enumerate(fixed.values())
                    ],
                )
            )
            for k in range(n + 1):
                choices = list(combinations(range(n), k))
                result = ex.expectation(n, k, fixed, all_write)
                for i, (name, v) in enumerate(fixed.items()):
                    exact = mean(
                        Fraction(v) + sum(Fraction(impacts[j][i]) for j in s)
                        for s in choices
                    )
                    self.assertAlmostEqual(result[name], exact)
        self.assertEqual(
            ex.expectation(3, 1, fixed, all_write)["modified"], Fraction(5, 3)
        )
        self.assertEqual(ex.expectation(2, 1, fixed, all_write)["modified"], 2)
        for n, k in [(1, 2), (0, 0), (2, -1)]:
            with self.assertRaises(ValueError):
                ex.expectation(n, k, fixed, all_write)

    def test_counterfactuals(self):
        r = sample(1, 10, 8, 1, 5, 1, 1, top=(1, 2))
        self.assertEqual(r["methods"]["random"]["r"], 1)
        self.assertEqual(ex.deltas(r, "random"), dict(retention_pp=20, rejection_pp=0))
        self.assertEqual(ex.deltas(r, "topk"), dict(retention_pp=0, rejection_pp=-20))
        single = ex.judgment([r], "random")["joint"]
        self.assertIsNone(single["both_means_higher"])
        self.assertEqual(single["both_positive"], 0)
        self.assertIsNone(single["rejection_pp"]["sd"])
        self.assertFalse(
            ex.judgment([r, dict(r, draw=2)], "random")["joint"]["both_means_higher"]
        )
        tied = sample(1, 6, 2, 3, 3, 1, 2, top=(1, 2))
        self.assertEqual(
            ex.deltas(tied, "random"), dict(retention_pp=0, rejection_pp=0)
        )
        self.assertEqual(tied["methods"]["random"]["retention_pct"], Fraction(100, 3))

    def test_two_positive_means_without_same_round(self):
        rows = [
            sample(1, 4, 2, 1, 2, 1, 1, (1, 1)),
            sample(2, 4, 2, 2, 1, 1, 1, (1, 1)),
        ]
        result = ex.judgment(rows, "random")["joint"]
        for key in ("retention_pp", "rejection_pp"):
            self.assertEqual(result[key]["mean"], 25)
            self.assertEqual(result[key]["sd"], stdev([50, 0]))
        self.assertTrue(result["both_means_higher"])
        self.assertEqual((result["both_positive"], result["n"]), (0, 2))
        self.assertFalse(ex.judgment(rows, "topk")["joint"]["both_means_higher"])

    def test_no_joint_and_recomputed_intersection(self):
        rows = [
            sample(1, 2, 1, 1, 0, 1, 0, (1, 0)),
            sample(2, 2, 1, 0, 1, 0, 1, (0, 1)),
        ]
        result = ex.judgment(rows, "random")
        self.assertEqual(result["joint"]["n"], 0)
        self.assertIsNone(result["joint"]["both_means_higher"])
        self.assertEqual(result["single"]["retention_pp"]["draws"], [1])
        self.assertEqual(result["single"]["rejection_pp"]["draws"], [2])
        rows = [
            sample(1, 2, 1, 1, 0, 1, 0, (1, 0)),
            sample(2, 4, 2, 2, 1, 1, 1, (1, 1)),
            sample(3, 4, 2, 2, 1, 1, 1, (1, 1)),
        ]
        result = ex.judgment(rows, "random")
        self.assertGreater(result["single"]["retention_pp"]["mean"], 0)
        self.assertEqual(result["joint"]["retention_pp"]["mean"], 0)
        self.assertFalse(result["joint"]["both_means_higher"])

    def test_zero_degenerate_and_exact_sign(self):
        self.assertIsNone(
            sample(1, 0, 0, 0, 0, 0, 0)["methods"]["random"]["retention_pct"]
        )
        for k in (0, 2):
            a = k // 2
            row = sample(1, 2, k, 1, 1, a, 1 - a, (a, 1 - a))
            self.assertEqual(row["methods"]["random"]["retention_pct"], 100 * a)
            self.assertEqual(
                ex.judgment([row], "random")["single"]["rejection_pp"]["n"], 0
            )
        # 两轮的均值为精确的零，单轮符号不能取决于浮点容差。
        n = 10**9
        one = sample(1, 2 * n + 1, n, 2 * n - 1, 1, n - 1, 0, (n - 1, 0))
        two = sample(2, 2 * n + 1, n + 1, 2 * n - 1, 1, n, 1, (n, 1))
        result = ex.judgment([one, two], "random")["joint"]["retention_pp"]
        self.assertEqual(
            (result["negative"], result["positive"], result["equal"], result["mean"]),
            (1, 1, 0, 0),
        )
