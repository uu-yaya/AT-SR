"""P3 V07–08。独立排序手算与跨进程使用的封存契约。"""

from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests.test_sor_offsets import source, prepare, predict, score
from utils.experiment.scoring import sor_ranking as ranking
from utils.experiment.scoring.sor_quality import category
from utils.io import read


def sample(draw, g, pad, ext, i):
    return dict(
        condition="C5",
        draw=draw,
        gain=g,
        pad=pad,
        ext=ext,
        abs=-ext,
        alarm_index=i,
        token=f"{draw}-{i}",
        key=[1, 100, 0, 7, i],
    )


class Ordering(TestCase):
    def test_exact_ties(self):
        self.assertEqual(ranking.auc([2.0, 1.0], [1.0]), Fraction(3, 4))
        rng = np.random.default_rng(7)
        for i in range(1, 12):
            a = rng.integers(-3, 4, i).tolist()
            b = rng.integers(-3, 4, 13 - i).tolist()
            n = sum((x > y) * 2 + (x == y) for x in a for y in b)
            self.assertEqual(ranking.auc(a, b), Fraction(n, 2 * len(a) * len(b)))
        self.assertEqual(ranking.auc([np.nextafter(1.0, 2.0)], [1.0]), 1)

    def test_limits(self):
        for sign, label in ((-1, "harmful"), (1, "beneficial")):
            self.assertEqual(category(sign * 1e-6), "neutral")
            self.assertEqual(category(sign * np.nextafter(1e-6, 1.0)), label)
        with self.assertRaises(ValueError):
            category(np.nan)

    def test_rounds(self):
        def group(draw, ext):
            # 单个正例胜 11 个 PAD 负例和 18/8 个单侧负例。
            pts = [sample(draw, 1, 10.5, ext, 30)]
            if draw != 3:
                pts.extend(sample(draw, -1, i, i, i) for i in range(20))
            pts.extend(
                sample(draw, g, -4, 2, j) for j, g in enumerate([-1e-6, 1e-6], 40)
            )
            return dict(
                condition="C5",
                draw=draw,
                points=pts,
                no_evidence=4,
                offsets=len(pts) + 4,
                missed=0,
                no_candidate=0,
            )

        clips = [group(i, s) for i, s in enumerate((17.5, 7.5, 0), 1)]
        report = ranking.summary(clips)
        table = report["D7"][0]
        self.assertEqual(table["beneficial"], 3)
        self.assertEqual(table["harmful"], 40)
        self.assertEqual(table["neutral"], 6)
        self.assertEqual((table["ext"]["mean"], table["delta"]["mean"]), (0.65, 0.10))
        self.assertEqual(table["ext"]["n"], 2)
        self.assertEqual(table["H6a"]["both"], 1)
        self.assertEqual(table["H6a"]["ext_above_half"]["negative"], 1)
        self.assertEqual(table["H6a"]["delta"]["positive"], 1)
        self.assertIsNone(report["rounds"][2]["delta"])
        self.assertEqual(len(report["density"]["samples"]), 49)
        self.assertEqual(report["density"]["no_evidence"], 12)
        self.assertIsNone(ranking.summary(clips[1:])["D7"][0]["pad"]["sd"])
        none = ranking.summary(clips[2:])
        self.assertIsNone(none["D7"][0]["pad"]["mean"])
        self.assertEqual(len(none["density"]["samples"]), 3)
        self.assertIsNone(none["density"]["cases"]["harmful"])


class Seals(TestCase):
    def test_reuse(self):
        f, pad = source(self, ["C4", "C5"], (200, 100))
        ticket = prepare(f, pad, "2.2A", ["C5", "C4"])
        run = predict(f, ticket, "BLCE")
        with (
            patch(
                "utils.experiment.predict.sor_candidates._context",
                side_effect=AssertionError,
            ),
            patch("utils.experiment.predict.pad.trace", side_effect=AssertionError),
        ):
            first = read(score(f, run, stage="ranking"))
            self.assertEqual(
                read(score(f, run, stage="ranking"))["report"], first["report"]
            )
            self.assertEqual(len(first["report"]["rounds"]), 6)
            self.assertEqual(first["report"]["density"]["condition"], "C5")
            self.assertEqual(first["actual"], 12)
            for r in first["report"]["rounds"]:
                self.assertEqual(
                    r["common"], r["beneficial"] + r["harmful"] + r["neutral"]
                )
            last = next(run.glob("*.npz"))
            saved = last.read_bytes()
            last.write_bytes(saved[:-1])
            with patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ):
                score(f, run, stage="ranking", blocked="digest")
            last.write_bytes(saved)
            self.assertEqual(
                first["report"], read(score(f, run, stage="ranking"))["report"]
            )
