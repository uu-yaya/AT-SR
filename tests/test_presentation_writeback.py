"""完整写回图表手算反例。这里没有调用修复、模型和上游评分。"""

import unittest
from utils.experiment.scoring.presentation_writeback import (
    aggregate,
    breakdown,
    figure,
    stats,
    table,
)
from utils.experiment.scoring.presentation_writeback_evidence import (
    STATES,
    EPS,
    terminal,
    validate,
    verify,
)
from utils.experiment.scoring.presentation_writeback_table import number


def point(state, error):
    return dict(state=state, full_error=error)


def clip():
    return dict(
        condition="C0",
        token="A",
        video=1,
        anchor=2,
        draw=None,
        group="x",
        seed=None,
        untouched=100,
        N=1,
        M=0,
        K=0,
        valid=1,
        points=[],
        methods=dict(
            all=dict(
                accepted=1,
                modified=1,
                positions=[dict(distance=4.0, alarm_index=0, frame=3, slot=0, joint=1)],
            ),
            full=dict(accepted=0, modified=0, positions=[]),
        ),
    )


class TestWriteback(unittest.TestCase):
    def test_terminal_priority(self):
        for i, state in enumerate(STATES[:6]):
            flags = [j < i for j in range(6)]
            self.assertEqual(terminal(*flags, 0), state)

    def test_exact_eps(self):
        for value, state in [
            (EPS, "neutral"),
            (-EPS, "neutral"),
            (EPS * 2, "beneficial"),
            (-EPS * 2, "harmful"),
        ]:
            self.assertEqual(terminal(*([True] * 6), value), state)
        with self.assertRaises(ValueError):
            terminal(*([True] * 6), None)

    def test_unknown_state(self):
        with self.assertRaises(ValueError):
            breakdown([point("other", 0)])

    def test_two_denominators(self):
        b = breakdown([point("nonpeak", 1), point("unchanged", 3)])
        self.assertEqual(b["unchanged"]["point_percent"], 50)
        self.assertEqual(b["unchanged"]["residual_percent"], 75)
        self.assertEqual(sum(row["contribution"] for row in b.values()), 2)

    def test_zero_residual(self):
        for state, b in breakdown([point("beneficial", 0)]).items():
            self.assertIsNone(b["residual_percent"])
            self.assertEqual(b["point_percent"], 100 if state == "beneficial" else 0)
            self.assertEqual(b["contribution"], 0)

    def test_empty(self):
        for b in breakdown([]).values():
            self.assertIsNone(b["point_percent"])
            self.assertIsNone(b["residual_percent"])
            self.assertIsNone(b["contribution"])
        self.assertEqual(number(stats([]), 3), "—")

    def test_draw_weight(self):
        samples = [[point("nonpeak", 1)], [point("neutral", 2)] * 3, [point("beneficial", 0)]]
        rows = [
            dict(condition=c, draw=i, states=breakdown(s))
            for c in ("C5", "C6")
            for i, s in enumerate(samples, 1)
        ]
        f = figure(rows)["C6"]["nonpeak"]
        self.assertAlmostEqual(f["point_percent"]["mean"], 100 / 3)
        self.assertEqual(f["residual_percent"]["draws"], [1, 2])
        self.assertEqual(f["residual_percent"]["mean"], 50)
        with self.assertRaises(ValueError):
            figure(rows[:-1])

    def test_c0(self):
        c = clip()
        validate(c)
        row = aggregate([c])
        self.assertEqual(row["all"]["umr"], 1.0)
        self.assertEqual(row["full"]["umr"], 0.0)
        self.assertIsNone(row["input"])
        self.assertIsNone(row["full"]["nmeoff"])
        self.assertEqual(number(stats([(None, row["all"]["umr"])]), 2), "1.00")
        with self.assertRaises(ValueError):
            table([row])
        with self.assertRaises(ValueError):
            validate(dict(c, points=[point("unchanged", 0)]))

    def test_rejected_gain(self):
        c = clip()
        p = dict(
            input_error=3.0,
            all_error=1.0,
            full_error=3.0,
            state="rejected",
            gain=2.0,
            no_evidence_direct=False,
        )
        q = dict(
            input_error=2.0,
            all_error=2.0,
            full_error=2.0,
            state="nonpeak",
            gain=None,
            no_evidence_direct=False,
        )
        row = aggregate([dict(c, condition="C5", draw=1, points=[p, q])])
        self.assertEqual(row["full"]["nmeoff"], 2.5)
        self.assertEqual(row["delta"]["nmeoff"], 1.0)
        with self.assertRaises(ValueError):
            aggregate([dict(c, points=[dict(p, gain=-2.0), q])])

    def test_unmodified(self):
        c = clip()
        c["methods"]["all"]["positions"][0]["distance"] = EPS
        with self.assertRaises(ValueError):
            validate(c)

    def test_same_number_wrong_identity(self):
        with self.assertRaises(ValueError):
            verify(dict(modified=1, group="A"), "row", modified=1, group="B")
