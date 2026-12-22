"""用小型逐点表核对预算、退化轮及联合判定。"""

from fractions import Fraction
import unittest
from utils.experiment.scoring.presentation_selection import aggregate, expectation, judgment, trend
from utils.experiment.scoring.presentation_selection_evidence import budget, quality


def row(d, a, b, k=1):
    return dict(
        draw=d,
        N=2,
        K=k,
        B=int(a is not None),
        H=int(b is not None),
        delta=dict(
            random=dict(retention_pp=a, rejection_pp=b), topk=dict(retention_pp=b, rejection_pp=a)
        ),
    )


def candidate(i, accepted, rank, changed=True, evidence=True):
    return dict(
        alarm_index=i,
        full=accepted,
        topk=accepted,
        modified=changed,
        evidence=evidence,
        score=1.0,
        key=[0, i, 2],
        untouched=True,
        rank=rank,
    )


def clip(pos, items):
    return dict(
        condition="C5",
        draw=1,
        group="test",
        token=str(pos),
        position=pos,
        offsets=[],
        candidates=items,
        untouched=5,
    )


class SelectionTests(unittest.TestCase):
    def test_same_score_global_order(self):
        a = clip(0, [candidate(0, True, 1)])
        b = clip(1, [candidate(0, False, 2)])
        self.assertEqual(budget([a, b])["K"], 1)
        a["candidates"][0]["topk"] = False
        b["candidates"][0]["topk"] = True
        with self.assertRaises(ValueError):
            budget([a, b])

    def test_same_clip_order(self):
        a = clip(0, [candidate(0, True, 2), candidate(1, False, 1)])
        with self.assertRaises(ValueError):
            budget([a])

    def test_expectation(self):
        self.assertEqual(expectation(3, 1, 1, 5), Fraction(7, 3))
        self.assertEqual(expectation(0, 0, 1, 1), 1)
        with self.assertRaises(ValueError):
            expectation(0, 0, 1, 3)

    def test_modifications(self):
        c = clip(
            0,
            [
                candidate(0, True, 1, False),
                candidate(1, False, 2),
                candidate(2, True, 0, evidence=False),
            ],
        )
        result = aggregate([c])
        self.assertEqual((result["N"], result["K"], result["M"], result["accepted"]), (2, 1, 1, 2))
        self.assertEqual(result["methods"]["random"]["modified"], Fraction(3, 2))
        self.assertEqual(result["methods"]["full"]["modified"], 1)
        self.assertEqual(result["methods"]["random"]["umr"], 30)

    def test_empty(self):
        result = aggregate([clip(0, [])])
        self.assertIsNone(result["p"])
        self.assertEqual(result["methods"]["random"]["modified"], 0)
        self.assertIsNone(result["methods"]["random"]["retention_pct"])
        self.assertEqual(judgment([result], "random")["joint"]["status"], "no_common_draw")

    def test_no_choice(self):
        for take in (True, False):
            result = aggregate([clip(0, [candidate(0, take, 1)])])
            self.assertFalse(result["selection"])
            self.assertEqual(result["methods"]["full"], result["methods"]["random"])
            self.assertEqual(
                judgment([row(1, 0, 0, 2 * int(take))], "random")["single"]["retention_pp"]["n"], 0
            )

    def test_one_joint(self):
        cases = [row(1, 1, None), row(2, None, 2), row(3, 3, 4)]
        d = judgment(cases, "random")
        self.assertEqual(d["single"]["retention_pp"]["draws"], [1, 3])
        self.assertEqual(d["single"]["rejection_pp"]["draws"], [2, 3])
        self.assertEqual(d["joint"]["draws"], [3])
        self.assertIsNone(d["joint"]["both_means_higher"])
        self.assertIsNone(d["joint"]["retention_pp"]["sd"])

    def test_positive_means_disjoint(self):
        d = judgment([row(1, 2, -1), row(2, -1, 2)], "random")["joint"]
        self.assertTrue(d["both_means_higher"])
        self.assertEqual(d["both_positive"], 0)
        self.assertEqual(d["both_positive_draws"], [])

    def test_exact_direction(self):
        cases = [row(1, 1, 3), row(2, -1, 4)]
        self.assertFalse(judgment(cases, "random")["joint"]["both_means_higher"])
        cases.append(row(3, Fraction(1, 10**40), 3))
        self.assertTrue(judgment(cases, "random")["joint"]["both_means_higher"])
        self.assertEqual(judgment(cases, "topk")["joint"]["retention_pp"]["mean"], Fraction(10, 3))

    def test_neutral(self):
        for v in (1e-6, -1e-6):
            self.assertEqual(quality(v), "neutral")
        self.assertEqual(quality(1e-5), "beneficial")
        self.assertEqual(quality(-1e-5), "harmful")

    def test_plot_average(self):
        result = trend([(1, None), (2, 0), (3, 100)])
        self.assertEqual(result["draws"], [2, 3])
        self.assertEqual(result["mean"], 50)
