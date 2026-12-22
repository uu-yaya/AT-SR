"""P7 图 17、附录八态及按需验封。仅模拟已封存结果。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.io import read
from utils.experiment import presentation as view, recognition_contract as rc
from utils.experiment.scoring import (
    presentation_59a as main,
    presentation_archive as archive,
    presentation_matrix as plot,
    presentation_states as states,
)


class Projection(unittest.TestCase):
    def test_names_and_canonical_order(self):
        plan = rc.expand(["all"])
        self.assertEqual(len(archive.selection(plan, None)), 50)
        for scope, n in [
            (["17"], 7),
            (["60"], 49),
            (["59a/C5", "59a/C6"], 13),
            (["62"], 36),
            (["all"], 99),
        ]:
            names = rc.expand(scope)
            selected = archive.selection(plan, reversed(names))
            self.assertEqual(list(selected), sorted(names))
            self.assertEqual(len(selected), n)
        for names in [[], ["AT-SR:C0"] * 2, ["wrong"]]:
            with self.assertRaises(ValueError):
                archive.selection(plan, names)
        with self.assertRaises(ValueError):
            archive.selection(rc.expand(["59a"]), ["w/o RMFM:C14:1"])

    def test_partial_failure_retains_completed_items(self):
        def produce(out, uid, *unused):
            if uid == "confusion-c5":
                raise view.MissingFont("SimHei")
            if uid == "prediction-states":
                raise ValueError("错版")
            return {"id": uid}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(view, "generate", side_effect=produce),
        ):
            out = Path(tmp)
            extra = dict(
                view.catalog()["fill-overall"], id="unimplemented-extra", work_number="test"
            )
            result = view.export(
                out, "all", receipt=Path("input"), receipt_sha256="a" * 64, additions=[extra]
            )
            index = read(out / "index.json")
            entries = {r["id"]: r for r in index["items"]}
            self.assertFalse(index["complete"])
            self.assertIn(view.MAIN, result["exported"])
            self.assertEqual(entries["confusion-c5"]["status"], "needs_font")
            self.assertEqual(entries["prediction-states"]["status"], "failed")
            self.assertEqual(entries["unimplemented-extra"]["status"], "registered")

    def test_item_specific_sources(self):
        self.assertIn("scoring/presentation_matrix", view.dependencies(states.FIGURE))
        self.assertNotIn("scoring/presentation_matrix", view.dependencies(states.TABLE))
        self.assertNotIn("scoring/presentation_intervals", view.dependencies("module-scope"))
        self.assertIn("scoring/presentation_intervals", view.dependencies("recognition-controls"))
        self.assertIn("scoring/presentation_case_plot", view.dependencies("repair-predictions"))
        self.assertIn("../readers/anatomy", view.dependencies("repair-predictions"))

    def test_same_value_wrong_draw_class_or_scope(self):
        scores = [1.0] + [0.0] * 7
        name = next(iter(rc.expand(["17"])))
        evidence = dict(
            source=dict(entry=archive.MATRIX),
            labels=[0],
            pieces={name: ["A"]},
            cases={"A": dict(scores=scores)},
            assignment=[0],
        )
        report = dict(records={name: [main.member("B", scores, 0)]}, classes=list(rc.CLASSES))
        with patch.object(rc, "tokens", return_value=["member"]):
            with self.assertRaisesRegex(ValueError, "成员"):
                states.rebuild(states.FIGURE, report, evidence)
        with patch.object(main, "predictions", return_value=(rc.expand(["17"]), {})):
            with self.assertRaisesRegex(ValueError, "类序"):
                states.rebuild(
                    states.FIGURE, dict(report, classes=report["classes"][::-1]), evidence
                )
            with self.assertRaisesRegex(ValueError, "范围"):
                states.rebuild(states.TABLE, report, evidence)
        with self.assertRaises(KeyError):
            states.rebuild(states.FIGURE, dict(figure17={}), evidence)


class EightStates(unittest.TestCase):
    def sample(self, codes, pf, nf):
        pred = {name: [int(c[j] == "0") for c in codes] for j, name in enumerate(states.STAGES)}
        n = len(codes)
        pair = dict(n=n, pf=pf, nf=nf, pp=100 * (pf - nf) / n)
        return states.states(
            [0] * n, pred, dict(clean="clean", raw="raw", full="full", full_minus_raw=pair)
        )

    def test_counts_and_signed_pp(self):
        codes = list(states.CODES)
        pos = self.sample(codes + ["101"], 3, 2)
        neg = self.sample(codes + ["010"], 2, 3)
        self.assertEqual(pos["correct"], [5, 4, 5])
        self.assertEqual(neg["correct"], [4, 5, 4])
        self.assertEqual(pos["recovered"]["rate"], 2 / 3)
        self.assertEqual(pos["introduced"]["rate"], 0.5)
        for row, sign in [(pos, "+"), (neg, "−")]:
            self.assertEqual(states.table_cells(dict(row, condition="C13"))[11], sign + "11.111")
        with self.assertRaisesRegex(ValueError, "翻转"):
            self.sample(codes, 1, 1)

    def test_read_visible_table_and_zero_denominators(self):
        row = self.sample(["000"] * 1337, 0, 0)
        self.assertIsNone(row["introduced"]["rate"])
        self.assertEqual(states.table_cells(dict(row, condition="C1"))[-3:], ["0.000", "—", "—"])
        entries = [dict(row, draw=i, condition=c) for c in ("C1", "C2") for i in (1, 2, 3)]
        data = dict(members=range(1337), draws=[1, 2, 3], conditions=["C1", "C2"], table60=entries)
        tex, _ = states.render_table(data)
        self.assertEqual(len(states.read_table(data, tex)), 6)
        self.assertIn(r"Table~\thetable", tex)
        with self.assertRaises(ValueError):
            states.read_table(data, tex.replace("1337", "1336", 1))
        bad = dict(data, table60=entries[:-1])
        with self.assertRaisesRegex(ValueError, "条件"):
            states.render_table(bad)
        row["counts"]["000"] = 1300
        with self.assertRaisesRegex(ValueError, "读数"):
            states.read_table(data, states.render_table(data)[0])


class Matrices(unittest.TestCase):
    def test_per_draw_mca_mpca_support(self):
        a = dict(n=3, support=[2, 1], matrix=[[2, 0], [1, 0]], correct=2, mca=2 / 3, mpca=0.5)
        b = dict(a, matrix=[[1, 1], [0, 1]], mpca=0.75)
        group, draws = states.panel(["a", "b"], dict(a=a, b=b))
        self.assertEqual(draws[1], [[0.5, 0.5], [0, 1]])
        self.assertEqual(group["rows"], [[0.75, 0.25], [0.5, 0.5]])
        self.assertEqual(group["mca"]["mean"], 2 / 3)
        self.assertEqual(group["mpca"]["mean"], 0.625)
        self.assertEqual(states.focus(group["rows"]), [1, 0])
        for bad in (
            dict(b, support=[1, 2]),
            dict(b, mpca=0.5),
            dict(b, correct=1),
            dict(b, mca=0.5),
        ):
            with self.assertRaises(ValueError):
                states.panel(["a", "b"], dict(a=a, b=bad))

    def test_undefined_row_ties_and_display(self):
        metric = dict(n=3, support=[3, 0], matrix=[[3, 0], [0, 0]], correct=3, mca=1.0, mpca=None)
        group, draws = states.panel(["only"], dict(only=metric))
        self.assertIsNone(draws[0][1])
        self.assertIsNone(group["mpca"]["mean"])
        self.assertIsNone(group["mca"]["sd"])
        self.assertIsNone(states.focus(group["rows"]))
        self.assertEqual(states.focus([[0.5, 0.5], [0.5, 0.5]]), [0, 1])
        self.assertEqual(
            [plot.compact(p) for p in (0, 0.003, 0.01, 0.99, 0.998, 1, None)],
            ["0", "<1", "1", "99", ">99", "100", "—"],
        )
        data = dict(focus=None, figure17={k: group for k in states.STAGES})
        self.assertEqual(plot.display(data)["raw"]["labels"][1], ["—", "—"])
        with self.assertRaisesRegex(ValueError, "框选"):
            plot.display(dict(data, focus=[0, 1]))
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(view.MissingFont):
                plot.fonts(None)
