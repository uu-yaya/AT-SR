"""D5 仅用可手算明细。"""

import unittest
from utils.experiment.scoring import presentation_candidates as v
from utils.experiment.scoring import presentation_candidates_evidence as e
from utils.experiment.scoring import presentation_candidates_plot as plot


def point(group, delta=0.0, j=5, t=8):
    errors = {"O0": 2.0, "O2": 2.0, "O-FB": 2.0}
    if group == "endpoint":
        errors["O2"] = errors["O-FB"] = 2.0 + delta
    if group == "fallback":
        errors["O0"] = errors["O-FB"] = 2.0 + delta
    item = dict(errors=errors, key=[1, 100, 2, j, t], scale=10.0, token="case", group=group)
    if group == "missed":
        return item
    item.update(
        left=-1 if group == "no_side" else t - 1,
        right=t + 1,
        span=None if group == "no_side" else 2,
        alarm_index=j,
    )
    if group == "endpoint":
        item.update(
            dependencies=[dict(frame=t - 1, origin="native")],
            candidate_distance=abs(delta) * 10,
            delta=delta,
        )
    if group == "fallback":
        item.update(left=t - 6, span=7, delta=delta)
    return item


def clip(draw, points, c="C5"):
    return dict(
        member=dict(video=1, anchor=100, draw=draw, condition=c, seed=draw, token="case"),
        points=points,
    )


class D5(unittest.TestCase):
    def test_two_adjacent_dependencies_count_once(self):
        pt = point("endpoint", -0.5)
        pt["dependencies"].append(dict(frame=9, origin="artificial"))
        row = clip(1, [pt])
        e.point(row["member"], pt)
        result = v.aggregate([row])
        self.assertEqual(result["D5a"]["endpoint"]["n"], 1)
        self.assertEqual(result["D5a"]["endpoint"]["delta"], -0.5)
        pt["dependencies"] *= 2
        with self.assertRaises(ValueError):
            e.point(row["member"], pt)

    def test_missing_side_keeps_input(self):
        pt = point("no_side")
        row = clip(1, [pt])
        e.point(row["member"], pt)
        d = v.aggregate([row])
        self.assertEqual((d["missing_side"], d["fallback_ratio"], d["overall_delta"]), (1, 0, 0))
        self.assertIsNone(d["D5b"]["delta"])
        pt["group"] = "fallback"
        with self.assertRaises(ValueError):
            e.point(row["member"], pt)

    def test_nearest_observation_not_alarm(self):
        track = [[1, 2], None, [4, 3], [2, 5], [1, 4], [2, 3]]
        self.assertEqual(e.references(track, [2, 3], 3), (0, 4))
        self.assertEqual(e.references(track, [0, 2, 3], 3), (-1, 4))
        self.assertEqual(e.classify(-1, 4, True, False, True), "no_side")
        self.assertEqual(e.classify(1, 7, True, True, True), "endpoint")
        self.assertEqual(e.classify(1, 8, True, False, True), "fallback")

    def test_restore_per_draw_even_when_means_flip(self):
        one = v.aggregate([clip(1, [point("fallback", -0.5)] + [point("missed")] * 9)])
        two = v.aggregate([clip(2, [point("fallback", 0.25)])])
        self.assertEqual(one["fallback_ratio"], 0.1)
        self.assertAlmostEqual(one["restored_delta"], -0.05)
        self.assertLess(one["D5b"]["delta"] + two["D5b"]["delta"], 0)
        self.assertGreater(one["overall_delta"] + two["overall_delta"], 0)

    def test_no_offsets_and_true_zero(self):
        row = v.aggregate([clip(1, [])])
        self.assertIsNone(row["overall_delta"])
        self.assertIsNone(row["fallback_ratio"])
        one = v.stats([(1, None), (2, 0.0), (3, None)])
        self.assertEqual((one["mean"], one["sd"], one["draws"]), (0.0, None, [2]))
        self.assertEqual(plot.signed(one["mean"]), "0.000")
        self.assertEqual(plot.signed(None), "—")

    def test_first_valid_draw_tie_joint_before_frame(self):
        clips = [
            clip(1, []),
            clip(2, [point("endpoint", 0.25, 3, 7), point("endpoint", -0.5, 1, 8)]),
            clip(3, [point("endpoint", 0.0, 0, 6)]),
        ]
        result = v.select(clips, "C5")
        self.assertEqual(result["winner"]["key"], [1, 100, 2, 1, 8])
        self.assertEqual(result["winner"]["draw"], 2)
        self.assertEqual(result["history"][1]["median"], -0.125)
        self.assertEqual(result["history"][2]["reason"], "later_draw")
        self.assertEqual(v.select(clips, "C6")["status"], "empty_group")

    def test_no_example_omits_figure(self):
        self.assertIsNone(plot.caption(dict(query=e.EXAMPLES, examples=[]))["reference"])
        with self.assertRaises(ValueError):
            v.summary([v.aggregate([clip(1, [])])])

    def test_same_total_wrong_sign(self):
        pt = point("fallback", 0.5)
        pt["delta"] = -0.5
        with self.assertRaises(ValueError):
            e.point(clip(1, [])["member"], pt)

    def test_svg_bar_height_not_only_text(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as folder:
            path = Path(folder) / "chart.svg"
            path.write_text('<svg><g id="bar-A"><path d="M 0 0 L 1 0 L 1 1 L 0 1 z"/></g></svg>')
            with self.assertRaisesRegex(ValueError, "柱高"):
                plot.check_bars(
                    path, dict(axis=[0.0, 1.0], bars=[dict(gid="bar-A", mean=0.5, center=20.0)])
                )


if __name__ == "__main__":
    unittest.main()
