"""手工计数和错件验算。测试只构造合成资料。"""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from fractions import Fraction
import numpy as np

from utils.experiment import presentation
from utils.experiment.scoring import presentation_ranking as r
from utils.experiment.scoring import presentation_ranking_evidence as e
from utils.experiment.scoring import presentation_ranking_plot as chart


def pt(i, g, d=1, x=1):
    return dict(key=[1, 2, 0, i, 1], draw=d, gain=g, category=e.category(g), pad=-g, ext=x, abs=g)


def fixture():
    return {(c, d): [dict(no_evidence=0, points=[])] for c in r.PRIORITY for d in (1, 2, 3)}


class Ranking(unittest.TestCase):
    def test_45_points_zero_valid_rounds(self):
        groups = fixture()
        series = []
        for d, counts in enumerate([(20, 0, 3), (0, 15, 2), (0, 0, 5)], 1):
            rows = [pt(i, g, d) for g, n in zip((1, -1, 0), counts) for i in range(n)]
            groups["C5", d][0].update(points=rows, no_evidence=5)
            scores = r.auc(rows)
            self.assertTrue(all(scores[k] is None for k in (*r.SCORES, "delta")))
            series.append(dict(draw=d, **scores))
        for k in (*r.SCORES, "delta"):
            self.assertEqual(r.summarize(series, k)["n"], 0)
        selected = r.select(groups)
        self.assertEqual(selected["condition"], "C5")
        self.assertEqual(selected["no_evidence"], 15)
        self.assertEqual(len(selected["samples"]), 45)
        self.assertEqual(selected["cases"]["harmful"]["draw"], 2)
        view = r.density_view(selected["samples"])
        self.assertEqual(view["mode"], "points")
        self.assertEqual(sum(map(sum, view["counts"])), 45)
        self.assertEqual(view["per_class"]["neutral"], 10)

    def test_incomplete_is_not_empty(self):
        groups = fixture()
        groups["C3", 2][0]["points"] = [pt(3, -1, 2)]
        self.assertEqual(r.select(groups)["condition"], "C3")
        groups["C5", 3][0]["points"] = [pt(1, 0, 3)]
        chosen = r.select(groups)
        self.assertEqual(chosen["condition"], "C5")
        self.assertIsNone(chosen["cases"]["harmful"])
        self.assertEqual(r.density_view(chosen["samples"])["mode"], "points")
        del groups["C5", 2]
        with self.assertRaises(FileNotFoundError):
            r.select(groups)
        none = r.select(fixture())
        self.assertIsNone(none["condition"])
        with TemporaryDirectory() as wd:
            root = Path(wd)
            audit = chart.publish(root, dict(query=r.DENSITY, ranking=dict(density=none)))
            self.assertEqual(audit["cell_count"], 0)
            self.assertFalse((root / "figure.pdf").exists())

    def test_equal_and_median_ties(self):
        result = r.auc([pt(1, 2), pt(2, -2), pt(3, 0)])
        self.assertEqual(
            [result[k] for k in [*r.SCORES, "delta"]], [0, Fraction(1, 2), 1, Fraction(1, 2)]
        )
        points = [pt(9, 1), pt(2, 5), pt(1, 3, 2)]
        self.assertEqual(r.choose(points, "beneficial")["key"][3], 2)
        self.assertEqual(e.category(e.EPS), "neutral")
        self.assertEqual(e.category(-e.EPS), "neutral")
        self.assertEqual(r.signed(-1e-14, 3), "0.000")

    def test_strict_threshold(self):
        x = np.array([e.LIMIT, np.nextafter(e.LIMIT, 2), 0, 0])
        valid = np.array([True, True, True, False])
        present = np.array([True, True, False, False])
        self.assertEqual(e.accepted(valid, present, x).tolist(), [False, True, True, False])
        view = r.density_view([pt(0, 1, x=e.LIMIT), pt(1, -1, x=1.3)])
        self.assertEqual((view["accepted"], view["rejected"]), (1, 1))

    def test_coverage_uses_all_valid_candidates(self):
        clip = dict(
            condition="C0",
            draw=None,
            seed=None,
            group="x",
            valid=10,
            untouched=50,
            offsets=0,
            added=[0, 1, 2],
            rejected=[1, 2],
            avoided=[1],
            affected=[],
            no_evidence=[3, 4],
            methods=dict(
                limb=dict(evidence=5, accepted=9, modified=4, error_sum=0.0),
                full=dict(evidence=8, accepted=7, modified=3, error_sum=0.0),
            ),
        )
        result, _ = r.gate_round([clip])
        self.assertEqual(result["delta"]["sec"], 30)
        self.assertEqual(result["delta"]["umr"], -2)
        self.assertIsNone(result["delta"]["nmeoff"])
        self.assertEqual((result["added"], result["rejected"], result["avoided"]), (3, 2, 1))
        clip["avoided"] = []
        with self.assertRaises(ValueError):
            r.gate_round([clip])

    def test_stage_dispatch(self):
        for k, q in [("D9", r.ADDED), ("D8", "no-evidence")]:
            with self.assertRaises(FileNotFoundError):
                presentation.check_stage(q, e.SCHEMA, dict(stage="gate", report={k: []}))
        with self.assertRaises(FileNotFoundError):
            presentation.check_stage(r.DENSITY, e.SCHEMA, dict(stage="writeback"))
        presentation.check_stage(r.MAIN, e.JOINT)
