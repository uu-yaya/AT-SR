"""图 D1 手算阈值、转移和选例，不调用检测及评分。"""

from statistics import median
import unittest
import numpy as np
from utils.experiment.scoring import presentation_detection as stats
from utils.experiment.scoring import presentation_detection_examples as ex
from utils.experiment.scoring import presentation_detection_plot as plot


def metric(n, d):
    return dict(numerator=n, denominator=d)


def grid(i, n, d):
    return dict(condition="C5", draw=i, denominator=d, counts=[[0, 0, n], [0, 0, 0], [0, 0, d - n]])


class D1(unittest.TestCase):
    def test_equal_draw_weight_plus_cumulative_count(self):
        g = stats.heatmap([grid(1, 1, 2), grid(2, 1, 8), grid(3, 0, 0)], "C5")
        self.assertEqual(g["mean_percent"][0][2], 31.25)
        self.assertEqual(g["total_counts"][0][2], 2)
        self.assertEqual(g["valid"], 2)

    def test_empty_heatmap_keeps_second_line_and_refuses_missing_draw(self):
        rows = [grid(i, 0, 0) for i in (1, 2, 3)]
        g = stats.heatmap(rows, "C5")
        self.assertIsNone(g["mean_percent"][1][1])
        self.assertEqual(g["total_counts"][1][1], 0)
        self.assertNotEqual(plot.shade(0), plot.shade(None))
        with self.assertRaises(ValueError):
            stats.heatmap(rows[:2], "C5")

    def test_delta_only_on_matched_draws(self):
        rows = [
            dict(rates=dict(A=dict(rec=metric(*a)), B=dict(rec=metric(*b))))
            for a, b in [((1, 2), (1, 4)), ((1, 1), (0, 0))]
        ]
        result = stats.paired(rows, "rec")
        self.assertEqual(result["A"]["mean"], 75)
        self.assertEqual(result["B"]["mean"], 25)
        self.assertEqual(result["delta_pp"]["mean"], -25)
        self.assertIsNone(result["delta_pp"]["sd"])

    def test_transition_direction_and_margins(self):
        rates = {"A": {"rec": metric(1, 3)}, "B": {"rec": metric(2, 3)}}
        positions = [
            [2, 92, 0, j, a, b, e]
            for j, (a, b, e) in enumerate([(0, 2, True), (2, 0, False), (1, 2, False)])
        ]
        row = stats.transition(positions, rates)
        self.assertEqual((row["gain"], row["loss"]), (2, 1))
        self.assertEqual(row["rec_delta_pp"], 100 / 3)
        self.assertEqual(row["endpoint"][0][2], 1)
        with self.assertRaises(ValueError):
            stats.transition(positions, {"A": rates["B"], "B": rates["A"]})


class Cases(unittest.TestCase):
    @staticmethod
    def p(j, s, d=1, c=5, group="alarm", reason=None):
        return dict(key=[1, 100, 0, j, 5, c], score=s, draw=d, group=group, reason=reason)

    def test_c0_only_first_batch_and_exact_ties(self):
        early = self.p(1, 1.1, None, 0)
        result = ex.choose("added", [self.p(2, 1.2), self.p(0, 1.15, 2), early], 1.0)
        self.assertEqual(result["chosen"], early)
        self.assertEqual(result["tied"], 2)
        self.assertEqual([b["count"] for b in result["batches"]], [2, 1, 0])

    def test_no_case_and_later_first_nonempty(self):
        self.assertEqual(ex.choose("loss", [], 1.0)["state"], "no_case")
        points = [
            self.p(2, None, 2, 5, "undecidable", "window"),
            self.p(0, None, 2, 6, "undecidable", "scale"),
        ]
        result = ex.choose("loss", points, 1.0)
        self.assertEqual(result["first_batch"], 2)
        self.assertEqual(result["chosen"]["reason"], "window")
        with self.assertRaises(ValueError):
            ex.choose("loss", points * 2, 1.0)

    def test_auxiliary_filters_before_distance_and_ties(self):
        fills = [
            dict(frame=t, joint=j, roles=roles)
            for t, j, roles in [
                (6, 1, []),
                (8, 3, ["direct"]),
                (4, 5, ["scale"]),
                (4, 2, ["reference"]),
            ]
        ]
        self.assertEqual(ex.rank(fills, 6), [fills[3], fills[2], fills[1]])
        self.assertEqual(ex.rank([fills[0]], 6), [])

    def test_participation_neither_scale_change_nor_alarm_change(self):
        # 四帧有效尺度依次 1、2、2、9，最后一帧的肩部坐标是实补点。
        xy = np.zeros((20, 1, 17, 2))
        xy[:4, 0, :, 0] = 1
        xy[:4, 0, 5:7, 1] = np.array([1, 2, 2, 9])[:, None]
        valid = np.arange(20)[:, None] < 4
        flags = np.ones((16, 1, 17), bool)
        b = dict(
            temporary=xy,
            can=flags,
            scale=np.array([2.0]),
            scale_valid_frames=valid,
            score_valid=np.ones((18, 1, 17), bool),
            reference_vector=np.zeros((18, 1, 2)),
            direct_context_has_fill=~flags,
            motion_reference_has_fill=~flags,
            scale_context_has_fill=flags,
        )
        result = ex.auxiliary(b, 0, 0, 10, [dict(frame=3, joint=5)])
        self.assertEqual(result["selected"]["roles"], ["scale"])
        values = list(result["scales"].values())
        self.assertEqual(values, [1, 2, 2, 9])
        self.assertEqual(median(values), median(values[:-1]))
        self.assertEqual(
            (result["middle_change"], result["alarm_change"]), ("not_tested", "not_tested")
        )

    def test_valid_zero_and_invalid_blank(self):
        self.assertEqual(plot.score(0), "0.000")
        self.assertEqual(plot.score(None), "")
        xy = np.array([[[0.0, 1.0], [0.0, 0.0]]])
        self.assertEqual(ex.panel(xy, np.array([[True, False]])), [[[0.0, 1.0], None]])

    def test_missing_examples_omit_reference(self):
        d = dict(
            query="detection-examples",
            selection={k: dict(state="no_case") for k in ex.GROUPS},
            examples=[],
        )
        self.assertIsNone(plot.caption(d)["reference"])


if __name__ == "__main__":
    unittest.main()
