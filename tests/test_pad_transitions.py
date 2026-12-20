"""V04/V07。手工指定转移和独立计数，另验完整封存路径。"""

from unittest import TestCase

import numpy as np

from tests import test_pad_metrics as helpers
from tests.test_pad_trace import wrist
from utils.experiment.predict.pad_baseline import baseline
from utils.experiment.predict.pad_trace import trace
from utils.experiment.scoring import pad_transitions as tr
from utils.io import read


def counts(hits, n):
    return {"rec": dict(numerator=hits, denominator=n, value=hits / n if n else None)}


def row(pts):
    return {"analysis": {"transitions": pts}}


class Transitions(TestCase):
    def test_v07_margins_and_repeated_identity(self):
        expected = [[1, 2, 3], [1, 3, 2], [2, 1, 5]]
        pts: list[list[int]] = []
        for a, v in enumerate(expected):
            for b, count in enumerate(v):
                for _ in range(count):
                    i = len(pts)
                    pts.append(
                        [
                            2 + i // 17,
                            92 + i // 17,
                            0,
                            i % 17,
                            a,
                            b,
                            a == 0 and i % 2 == 0,
                        ]
                    )
        rates = {"A": counts(8, 20), "B": counts(10, 20)}
        q = tr.round_data("C5", [row(pts)], rates)
        self.assertEqual(q["counts"], expected)
        self.assertEqual((q["gain"], q["loss"], q["rec_delta_pp"]), (5, 3, 10))
        np.testing.assert_array_equal(
            np.add(q["endpoint"], q["non_endpoint"]), expected
        )
        for bad in (pts[:-1], pts[1:] + pts[-1:], pts[:-1] + [pts[-1][:-1] + [True]]):
            with self.assertRaises(ValueError):
                tr.round_data("C6", [row(bad)], rates)
        with self.assertRaises(ValueError):
            tr.round_data("C5", [row(pts)], dict(rates, A=counts(7, 20)))

    def test_v04_actual_endpoint_and_recovery_without_detection(self):
        xy = wrist(5)
        # 第 6 帧还可被另一缺口重复引用。先核对右腕原例。
        a, b = baseline(xy), trace(xy)
        b.update(persons=np.array([7]), source_frames=np.arange(90, 110))
        offset = np.zeros_like(b["observed"])
        offset[6, 0, 10] = True
        positions = tr.clip({"condition": "C5"}, a, b, {"offset": offset})
        self.assertEqual(positions, [[6, 96, 7, 10, 0, 1, True]])
        r = tr.round_data("C5", [row(positions)], dict(A=counts(0, 1), B=counts(0, 1)))
        self.assertEqual(r["recovered_missed"], 1)
        self.assertEqual(r["loss"], 0)
        xy[5, 0, 10] = 0
        xy[:2, 0, 5] = 0
        xy[18:, 0, 6] = 0
        xy[:, 0, 7] = 0
        z = trace(xy)
        mask = tr.endpoint_mask(z)
        self.assertEqual(mask.sum(), 5)
        self.assertTrue(mask[6, 0, 10] and mask[2, 0, 5] and mask[17, 0, 6])
        self.assertFalse(mask[19].any())
        z["left_frame"] = z["left_frame"].copy()
        z["left_frame"][8, 0, 10] = 4
        with self.assertRaises(ValueError):
            tr.endpoint_mask(z)

    def test_equal_weight_heatmap_and_zero_denominator(self):
        rounds = []
        for d, n, h in ((1, 1, 1), (2, 3, 0), (3, 0, 0)):
            pts = [[2, 92, 0, i, 0, (2 if i < h else 0), False] for i in range(n)]
            one = tr.round_data(
                "C6", [row(pts)], {"A": counts(0, n), "B": counts(h, n)}
            )
            rounds.append(dict(condition="C6", draw=d, **one))
        result = tr.export(rounds)
        self.assertEqual(result["figure_c"]["state"], "not_run")
        self.assertIsNone(rounds[-1]["rec_delta_pp"])
        fig = result["figure_d"]
        self.assertEqual(fig["denominators"], [1, 3, 0])
        self.assertEqual(fig["valid"], 2)
        self.assertEqual(fig["mean_percent"][0][2], 50)
        self.assertEqual(fig["total_counts"][0][2], 1)

    def test_standalone(self):
        f = helpers.Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        path = f.run_reports(["C4", "C5", "C6"], ["transitions"])
        data = read(path.parent / "transitions.json")
        self.assertEqual(set(read(path)["reports"]), {"transitions"})
        self.assertEqual(len(data["rounds"]), 6)
        for r in data["rounds"]:
            self.assertEqual(
                sum(map(sum, r["counts"])), r["rates"]["A"]["rec"]["denominator"]
            )

    def test_wrong_slot_source_state_or_endpoint_even_with_same_margins(self):
        from pathlib import Path
        from unittest.mock import patch

        f = helpers.Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        path = f.run_reports(["C5", "C6"], ["transitions"])
        runs = read(path)["runs"]
        a, b = [Path(runs[k]["run"]) for k in "AB"]
        original = tr.clip

        def corrupt(*args):
            positions = original(*args)
            if positions:
                row = positions[0]
                if field == 6:
                    row[field] = not row[field]
                elif field in (4, 5):
                    row[field] = (row[field] + 1) % 2
                else:
                    row[field] += 1
            return positions

        for field in range(7):
            with self.subTest(field=field), patch.object(tr, "clip", corrupt):
                bad = f.f.score(
                    a,
                    "--pair-with",
                    b,
                    "--pad-report",
                    "transitions",
                    blocked="Offset transition",
                )
                self.assertEqual(read(bad)["report_state"], "input_error")
                self.assertNotIn("reports", read(bad))
        self.assertEqual(len(list(path.parents[1].glob("*/pairs.json"))), 1)
