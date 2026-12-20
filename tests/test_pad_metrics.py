"""V06/V09 的独立手算与双方案验封。"""

from pathlib import Path
from statistics import stdev
from unittest import TestCase
from unittest.mock import patch

from tests import test_pad_verify as fixtures
from tests.test_detection_scoring import example, rejected_example
from utils.io import read, sha
from utils.experiment.scoring.detection import detection_metrics
from utils.experiment.scoring.pad_reports import round_counts, validate_rounds
from utils.experiment.scoring.pad_metrics import summarize


def rates(a, b):
    def rate(x):
        n, d = x
        return dict(numerator=n, denominator=d, value=n / d if d else None)

    return {"A": {"prec": rate(a)}, "B": {"prec": rate(b)}}


class Rounds(TestCase):
    def test_integer_first_even_if_skipped(self):
        facts = [detection_metrics(**fn()) for fn in (example, rejected_example)]
        for metric, expected in zip(
            ("cov", "rec", "prec", "uar"), [(8, 14), (1, 3), (1, 3), (2, 11)]
        ):
            counts = round_counts([{"A": m, "B": m} for m in facts])
            for scheme in ("A", "B"):
                self.assertEqual(
                    counts[scheme][metric],
                    dict(
                        numerator=expected[0],
                        denominator=expected[1],
                        value=expected[0] / expected[1],
                    ),
                )

    def test_unequal_denominators_sample_sd_and_missing_sides(self):
        rows = [rates((1, 2), (3, 4)), rates((2, 8), (6, 8)), rates((0, 1), (0, 1))]
        s = summarize(rows, "prec")
        self.assertEqual(s["A"]["mean"], 25)
        self.assertEqual(s["B"]["mean"], 50)
        self.assertEqual(s["delta_pp"]["mean"], 25)
        self.assertAlmostEqual(s["delta_pp"]["sd"], stdev([25, 50, 0]))
        for n in range(4):
            cases = rows[:n] + [rates((0, 0), (1, 1))] * (3 - n)
            q = summarize(cases, "prec")
            self.assertEqual(q["B"]["valid"], 3)
            self.assertEqual(q["delta_pp"]["valid"], n)
            self.assertEqual(q["delta_pp"]["sd"] is None, n < 2)
            self.assertEqual(q["delta_pp"]["mean"] is None, n == 0)
        zero = summarize([rates((0, 1), (0, 1))], "prec")
        self.assertEqual(zero["A"]["mean"], 0)
        self.assertEqual(zero["delta_pp"]["state"], "single")

    def test_incomplete_or_duplicate_not_undefined(self):
        for versions in (["C5"], ["C5", "C5"]):
            with self.assertRaises(ValueError):
                validate_rounds(["C5"], [(c, 1) for c in versions])


class Reports(TestCase):
    def setUp(self):
        f = fixtures.VerifyPAD()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f = f

    def run_reports(self, conditions, reports, **kwargs):
        t = self.f.prepare(*conditions)
        a = self.f.cli(
            fixtures.pad_cli.predict, "--pad", t, "--pad-scheme", "A", "--run-name", "a"
        )
        b = self.f.predict(t, "b")
        return self.f.score(
            a,
            "--pair-with",
            b,
            "--display-digits",
            "2",
            *[x for name in reports for x in ("--pad-report", name)],
            **kwargs,
        )

    def test_single_joint_and_display(self):
        p = self.run_reports(["C0", "C1", "C2", "C4", "C5", "C6"], ["metrics"])

        def load(p):
            link = read(p)["reports"]["metrics"]
            self.assertEqual(link["sha256"], sha(p.parent / link["file"]))
            return read(p.parent / link["file"])

        q = load(p)
        self.assertEqual(len(q["rounds"]), 16)
        self.assertEqual(
            list(x["condition"] for x in q["figure_a"]),
            ["C0", "C4", "C1", "C2", "C5", "C6"],
        )
        self.assertEqual(
            list(x["condition"] for x in q["figure_b"]), ["C4", "C5", "C6"]
        )
        self.assertEqual(q["figure_a"][0]["cov"]["A"]["sd"], None)
        self.assertEqual(set(q["table_a"][0]), {"condition", "cov", "uar", "state"})
        self.assertEqual(q["rounds"][0]["seed"], None)
        self.assertEqual(q["rounds"][0]["rates"]["A"]["rec"]["value"], None)
        c5 = load(self.run_reports(["C5"], ["metrics"]))
        self.assertEqual(c5["figure_a"][0]["state"], "not_run")
        self.assertEqual(
            c5["rounds"], [x for x in q["rounds"] if x["condition"] == "C5"]
        )
        self.assertEqual(c5["table_b"][1], q["table_b"][1])
        r = read(p)["runs"]
        with patch("utils.experiment.predict.pad.one", side_effect=AssertionError):
            path = self.f.score(
                Path(r["A"]["run"]),
                "--pair-with",
                r["B"]["run"],
                "--rescore",
                "--pad-report",
                "metrics",
                "--display-digits",
                "5",
            )
        self.assertEqual(load(path), q)
        self.assertNotEqual(
            read(p)["display"]["sha256"], read(path)["display"]["sha256"]
        )
        self.assertEqual(read(p)["runs"], read(path)["runs"])

    def test_duplicate_report_is_an_input_error_not_an_empty_round(self):
        p = self.run_reports(
            ["C5"], ["metrics", "metrics"], blocked="duplicate PAD report"
        )
        r = read(p)
        self.assertFalse(r["ok"])
        self.assertEqual(r["report_state"], "input_error")
        self.assertFalse(list(p.parent.rglob("metrics.json")))
