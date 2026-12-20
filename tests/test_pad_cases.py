"""V10。四类案例的手算批次、分组和严格并列，独立于检测输出。"""

from itertools import permutations
from math import nextafter
from unittest import TestCase

from utils.experiment.scoring.pad_cases import Point, choose

ALL = ("C0", "C1", "C2", "C4", "C5", "C6")


def point(c, score, *, draw=1, key=(1, 100, 7, 10, 6), group="alarm", reason=None):
    return Point(
        str((key, c, draw)),
        0,
        (*key, c),
        None if c == 0 else draw,
        group,
        reason,
        score,
    )


class Selection(TestCase):
    def test_first_batch_pools_all_conditions_before_median(self):
        # 首批合并后幅度为 1、2、3，C0 是中位数。第二轮不参与。
        values = [point(1, 2.0), point(0, 3.0), point(6, 4.0), point(2, 100.0, draw=2)]
        r = choose("added", values, ALL, 1.0)
        self.assertEqual(r["chosen"]["key"][-1], 0)
        self.assertIsNone(r["chosen"]["draw"])
        self.assertEqual([v["count"] for v in r["batches"]], [3, 1, 0])
        self.assertEqual([len(v["versions"]) for v in r["batches"]], [6, 5, 5])
        self.assertEqual(r["median"], 2.0)
        for perm in permutations(values):
            self.assertEqual(choose("added", perm, ALL, 1.0), r)
        values[1] = point(0, 6.0)
        self.assertEqual(choose("added", values, ALL, 1.0)["chosen"]["key"][-1], 6)
        same = [point(6, 3.0), point(0, 3.0)]
        self.assertEqual(choose("added", same, ALL, 1.0)["chosen"]["key"][-1], 0)

    def test_later_batch_missing_and_out_of_scope(self):
        for d in (2, 3):
            values = [point(4, 4.0, draw=d), point(6, 3.0, draw=3)]
            self.assertEqual(choose("added", values, ALL, 1.0)["first_batch"], d)
        r = choose("added", [], ALL, 1.0)
        self.assertEqual(r["state"], "no_case")
        self.assertIsNone(r["chosen"])
        self.assertIsNone(r["first_batch"])
        self.assertEqual(choose("loss", [], ["C0"], 1.0)["state"], "not_run")
        for bad in (
            [point(5, 3.0, draw=4)],
            [point(5, 3.0)] * 2,
            [point(5, 1.0)],
            [point(5, float("nan"))],
        ):
            with self.assertRaises(ValueError):
                choose("added", bad, ALL, 1.0)

    def test_exact_tie_either_side_and_lexicographic_key(self):
        # 两个相邻二进制数的均值会舍入到其中之一。六键较小的一端必须获选。
        lo, hi = 2.0, nextafter(2.0, 3.0)
        earlier = (1, 100, 7, 10, 6)
        for i in range(5):
            later = tuple(
                x if n < i else x + 1 if n == i else x - 1
                for n, x in enumerate(earlier)
            )
            candidates = [point(5, lo, key=later), point(6, hi, key=earlier)]
            result = choose("recovered_hit", candidates, ALL, 1.0)
            self.assertEqual(result["chosen"]["key"], [*earlier, 6])
            self.assertEqual(result["tied"], 2)
        # 严格区分相差一位的单侧距离，奇数情形不能按近似相等选到第三名。
        items = [point(5, lo), point(6, hi), point(5, 3.0, key=(2, 200, 7, 10, 6))]
        self.assertEqual(
            choose("recovered_hit", items, ALL, 1.0)["chosen"]["score"], hi
        )

    def test_miss_order_and_absolute_distance(self):
        values = [point(6, 0.8, group="below"), point(5, 7.0, group="nonpeak")]
        for kind in ("recovered_missed", "loss"):
            self.assertEqual(
                choose(kind, values, ALL, 1.0)["chosen"]["group"], "nonpeak"
            )
        # 非峰值按绝对距离 6, .75, .25 排序，选第二个。
        values.extend(
            [
                point(6, 0.25, key=(2, 101, 7, 10, 6), group="nonpeak"),
                point(5, 1.25, key=(3, 102, 7, 10, 6), group="nonpeak"),
            ]
        )
        r = choose("recovered_missed", values, ALL, 1.0)
        self.assertEqual(r["chosen"]["score"], 0.25)
        self.assertEqual(r["median"], 0.75)
        equal = [point(6, 1.0, group="below")]
        self.assertEqual(choose("recovered_missed", equal, ALL, 1.0)["median"], 0.0)

    def test_loss_group_before_primary_reason(self):
        values = [
            point(5, None, group="undecidable", reason=c, key=(i, 100, 7, 10, 6))
            for i, c in enumerate(("scores", "scale", "window"))
        ]
        values.extend(
            point(6, 3.0, group="nonpeak", key=(i, 100, 7, 10, 6)) for i in range(3)
        )
        r = choose("loss", values, ALL, 1.0)
        self.assertEqual(r["chosen"]["reason"], "window")
        self.assertIsNone(r["median"])
        values.append(
            point(6, None, group="undecidable", reason="scale", key=(4, 100, 7, 10, 6))
        )
        self.assertEqual(choose("loss", values, ALL, 1.0)["chosen"]["key"][0], 1)


class Cases(TestCase):
    def test_hand_checked_three_scores_and_coordinates(self):
        from tests.test_pad_trace import wrist
        from utils.experiment.predict.pad_baseline import baseline
        from utils.experiment.predict.pad_trace import trace
        from utils.experiment.scoring.pad_case_trace import describe
        from atsr.pad import get_parameters
        import numpy as np

        for n in (1, 5):
            xy = wrist(n)
            a, b = baseline(xy), trace(xy)
            for z in (a, b):
                z.update(source_frames=np.arange(90, 110), persons=np.array([7]))
            mask = np.zeros_like(a["observed"])
            mask[7 : 7 + n, 0, 10] = True
            offset = np.zeros_like(mask)
            offset[6, 0, 10] = True
            ref = wrist(1)
            ref[:, 0, 10, 0] = 70 + 5 * np.arange(20)
            truth = dict(
                reference=ref,
                reference_observed=np.ones_like(mask),
                missing=mask,
                offset=offset,
            )
            case = describe(
                {"A": a, "B": b}, truth, 7, 10, 6, get_parameters().threshold
            )
            trajectory = case["trajectory"]
            self.assertEqual(trajectory[6]["original"], [100, 100])
            self.assertEqual(trajectory[6]["input"], [180, 100])
            self.assertIsNone(trajectory[7]["input"])
            self.assertEqual(trajectory[7]["left"], 6)
            self.assertEqual(trajectory[7]["right"], 7 + n)
            self.assertEqual(trajectory[7]["missing"], "injected")
            self.assertAlmostEqual(
                trajectory[7]["temporary"][0], 145 if n == 1 else 171 + 2 / 3
            )
            self.assertFalse(case["A"]["can"])
            self.assertTrue(case["B"]["can"])
            self.assertEqual(case["B"]["alarm"], n == 1)
            self.assertEqual(
                [s["source_frame"] for s in case["B"]["scores"]], [95, 96, 97]
            )
            if n == 1:
                self.assertEqual([s["score"] for s in case["B"]["scores"]], [1, 1.5, 0])
                self.assertIsNone(case["A"]["scores"][1]["score"])
                self.assertEqual(trajectory[7]["source_frame"], 97)
                self.assertTrue(case["B"]["scores"][2]["valid"])

    def test_case_report_from_seals_and_display(self):
        from tests.test_pad_metrics import Reports
        from utils.io import read, sha
        from pathlib import Path
        from unittest.mock import patch

        f = Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        path = f.run_reports(ALL, ["cases"])
        pair = read(path)
        self.assertEqual(set(pair["reports"]), {"cases", "alarms", "transitions"})
        q = read(path.parent / "cases.json")
        self.assertEqual(q["scope"], "synthetic-Verify")
        self.assertEqual(q["rule_id"], pair["rule_id"])
        self.assertEqual(q["classes"]["added"]["state"], "no_case")
        self.assertEqual(q["classes"]["recovered_hit"]["state"], "selected")
        for out in q["classes"].values():
            if out["chosen"]:
                sel = out["chosen"]
                m = next(v for v in pair["members"] if v["token"] == sel["token"])
                self.assertEqual(out["member"]["input_id"], m["input_id"])
                self.assertEqual(
                    m["analysis"]["transitions"][sel["index"]], out["source"]
                )
                self.assertEqual(
                    out["case"]["trajectory"][sel["key"][4]]["source_frame"],
                    out["source"][1],
                )
        a, b = [Path(pair["runs"][s]["run"]) for s in "AB"]
        with patch("utils.experiment.predict.pad.one", side_effect=AssertionError):
            other = f.f.score(
                a,
                "--pair-with",
                b,
                "--pad-report",
                "metrics",
                "--pad-report",
                "cases",
                "--pad-report",
                "alarms",
                "--pad-report",
                "transitions",
                "--rescore",
                "--display-digits",
                "6",
            )
        for filename in ("cases", "alarms", "transitions"):
            self.assertEqual(
                sha(path.parent / (filename + ".json")),
                sha(other.parent / (filename + ".json")),
            )
        self.assertNotEqual(
            sha(path.parent / "display.json"), sha(other.parent / "display.json")
        )

    def test_corrupt_case_source_not_missing_case(self):
        from tests.test_pad_metrics import Reports
        from utils.experiment.scoring.pad_reports import Reports as Aggregate
        from unittest.mock import patch
        from utils.io import read

        f = Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        add = Aggregate.add

        def wrong(self, m, data, truth):
            add(self, m, data, truth)
            positions = m["analysis"]["transitions"]
            if positions:
                positions[0][2] += 1

        with patch.object(Aggregate, "add", wrong):
            bad = f.run_reports(["C5"], ["cases"], blocked="Case source")
        self.assertFalse(read(bad)["ok"])
        self.assertNotIn("reports", read(bad))
        self.assertFalse(list(bad.parent.rglob("cases.json")))

    def test_case_extraction_omission_and_missing_seal_block_joint_publish(self):
        from tests.test_pad_metrics import Reports
        from pathlib import Path
        from utils.io import read
        from unittest.mock import patch

        f = Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        path = f.run_reports(["C5"], ["cases"])
        runs = read(path)["runs"]
        a, b = [Path(runs[s]["run"]) for s in "AB"]

        def blocked(error):
            failure = f.f.score(
                a, "--pair-with", b, "--pad-report", "cases", blocked=error
            )
            self.assertEqual(read(failure)["report_state"], "input_error")
            self.assertNotIn("reports", read(failure))
            self.assertEqual(len(list(path.parents[1].glob("*/cases.json"))), 1)

        with patch("utils.experiment.scoring.pad_cases.candidates", return_value=[]):
            blocked("Case count")
        next(b.glob("*.npz")).unlink()
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            blocked("prediction inventory")

    def test_unsupported_offset_conditions_are_not_missing_cases(self):
        from tests.test_pad_metrics import Reports
        from utils.io import read

        f = Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        path = f.run_reports(["C0"], ["cases"])
        classes = read(path.parent / "cases.json")["classes"]
        self.assertEqual(classes["loss"]["state"], "not_run")
        self.assertEqual(classes["added"]["state"], "no_case")
        self.assertEqual(
            [x["versions"] for x in classes["added"]["batches"]],
            [[{"condition": "C0", "draw": None, "count": 0}], [], []],
        )

    def test_same_size_misbindings_never_publish(self):
        from pathlib import Path
        from unittest.mock import patch
        from tests.test_pad_metrics import Reports
        from utils.io import read
        from utils.experiment.scoring import pad_cases as cases

        f = Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        path = f.run_reports(["C5"], ["cases"])
        pair = read(path)
        runs = pair["runs"]
        sizes = {m["token"]: len(m["analysis"]["transitions"]) for m in pair["members"]}
        a, b = [Path(runs[s]["run"]) for s in "AB"]
        extract = cases.candidates
        select = cases.choose
        describe = cases.trace.describe

        def move_row(m, data, tau):
            rows = list(extract(m, data, tau))
            if m["sample"] == "1-100" and m["draw"] == 1:
                # 同为 B 报警、分数相同。第 1 行是两侧均检出，不能替换第 0 行。
                self.assertEqual(rows[0][:2], ["recovered_hit", 0])
                self.assertEqual(m["analysis"]["transitions"][1][4:6], [2, 2])
                rows[0][1] = 1
            return rows

        def move_winner(kind, *args):
            q = select(kind, *args)
            if kind == "recovered_hit":
                sel = q["chosen"]
                if field == "key":
                    sel["key"][2] += 1
                elif field == "index":
                    # 负下标取回相同行，但不是登记的源索引。
                    sel["index"] -= sizes[sel["token"]]
                else:
                    sel["draw"] = 2
            return q

        def move_trajectory(*args):
            q = describe(*args)
            row = q["trajectory"][q["frame"]]
            if field == "alias":
                # 即使同时改变轨迹与面板，也应能从封存数组复原。
                row["temporary"][0] += 1
                q["panels"]["temporary"][q["frame"]][q["joint"]] = row["temporary"]
            else:
                row["temporary"] = [999.0, 999.0]
            return q

        for field, module, method, wrapper in (
            ("candidate", cases, "candidates", move_row),
            *[(k, cases, "choose", move_winner) for k in ("key", "draw", "index")],
            *[
                (k, cases.trace, "describe", move_trajectory)
                for k in ("track", "alias")
            ],
        ):
            with self.subTest(field=field), patch.object(module, method, wrapper):
                bad = f.f.score(
                    a,
                    "--pair-with",
                    b,
                    "--pad-report",
                    "cases",
                    "--rescore",
                    blocked="Case ",
                )
                failure = read(bad)
                self.assertFalse(failure["ok"])
                self.assertEqual(failure["report_state"], "input_error")
                self.assertNotIn("reports", failure)
        self.assertEqual(
            list(path.parents[1].glob("*/cases.json")), [path.parent / "cases.json"]
        )

    def test_native_alarm_and_undecidable_loss_bound_to_source(self):
        from tests.test_pad_trace import wrist
        from utils.experiment.predict.pad_baseline import baseline
        from utils.experiment.predict.pad_trace import trace
        from utils.experiment.scoring import pad_alarms, pad_transitions, pad_cases
        from atsr.pad import get_parameters
        import numpy as np

        tau = get_parameters().threshold
        for gap, cond, expected in (
            (1, "C0", ["added", 0, "alarm", None, 1.5]),
            (0, "C5", ["loss", 0, "undecidable", "window", None]),
        ):
            xy = wrist(gap)
            if not gap:
                xy[:, 0, 9] = 0  # 另一关节整窗无端点，B 跳过，A 仍能判定右腕。
            a, b = baseline(xy), trace(xy)
            for z in (a, b):
                z.update(source_frames=np.arange(90, 110), persons=np.array([7]))
            offsets = np.zeros_like(b["observed"])
            offsets[6, 0, 10] = cond == "C5"
            truth = dict(
                offset=offsets,
                reference_observed=b["observed"],
                missing=np.zeros_like(offsets),
            )
            member = dict(condition=cond)
            detail = {
                "alarms": pad_alarms.clip(member, a, b, truth),
                "transitions": pad_transitions.clip(member, a, b, truth),
            }
            item = dict(member, analysis=detail)
            rows = list(pad_cases.candidates(item, {"A": a, "B": b}, tau))
            self.assertEqual(rows, [expected])
            detail["cases"] = rows
            pad_cases.verify_candidates(item, b)
            if gap:
                detail["alarms"]["changes"][0]["change"] = "removed"
            else:
                rows[0][3] = "scale"
            with self.assertRaisesRegex(ValueError, "Case "):
                pad_cases.verify_candidates(item, b)
