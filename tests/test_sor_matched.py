"""V13–14。按片段可回查贡献，验证原表、图和 H7b 的不同轮次。"""

from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import stdev

from tests.test_sor_writeback import upstream
from tests.test_sor_offsets import prepare, predict
from utils.io import read
from utils.experiment import sor_cli
from utils.experiment.scoring import sor_selection as summary, sor_matched


def fixture(draw, keys, k, unobserved=0):
    # 每项代表一个有效候选，None 为未扰动。额外两个偏移无有效候选。
    points = []
    candidates = []
    order = list(range(len(keys)))
    for i, g in enumerate(keys):
        ev = i >= unobserved
        selected = i < k + unobserved
        top = not ev or i >= len(keys) - k
        rank = len(order) - i if ev else 0
        if g is not None:
            points.append(
                dict(alarm_index=i, input_error=1.0, all_error=1.0 - g, gain=g)
            )
        candidates.append(
            dict(
                alarm_index=i,
                untouched=g is None,
                modified=i != 2,
                evidence=ev,
                full=selected,
                topk=top,
                rank=rank,
            )
        )
    points.extend(
        [
            dict(alarm_index=i, input_error=1.0, all_error=1.0, gain=None)
            for i in (None, 100)
        ]
    )
    n = len(keys) - unobserved
    clip = dict(
        group=str(draw),
        condition="C5",
        draw=draw,
        token=str(draw),
        position=0,
        untouched=keys.count(None),
        candidates=candidates,
        offsets=points,
    )
    meta = dict(
        group=str(draw),
        condition="C5",
        draw=draw,
        N=n,
        K=k,
        M=unobserved,
        members=1,
        accepted=k + unobserved,
        modified=sum(c["modified"] and c["topk"] for c in candidates),
        full_changes=sum(c["modified"] and c["full"] for c in candidates),
    )
    return meta, clip


class Tables(TestCase):
    def test_exact_means_of_integer_counts_and_paired_differences(self):
        rows = [
            fixture(1, [0.25, -0.5, None, None], 1),
            fixture(2, [0.25, -0.5, None, None], 2),
            fixture(3, [0.25, -0.5], 2),
        ]
        out = summary.report(*zip(*rows))
        c = out["D10c"]["C5"]["methods"]
        d = out["D10d"]["C5"]
        for name, exact in (("full", "5/3"), ("topk", "4/3"), ("random", "17/12")):
            self.assertEqual(c[name]["modified_per_draw"]["mean_exact"], exact)
            self.assertIsNone(c[name]["nmeoff"]["mean_exact"])
        self.assertEqual(d["topk"]["modified"]["mean_exact"], "1/3")
        self.assertEqual(d["random"]["modified"]["mean_exact"], "1/4")
        self.assertIsNone(d["topk"]["nmeoff"]["mean_exact"])

    def test_points_and_expectation(self):
        m, c = fixture(1, [0.5, 0.25, 1e-6, -0.5], 1, 1)
        out = summary.report([m], [c])
        r = out["rounds"][0]
        self.assertEqual(
            (
                r["B"],
                r["H"],
                r["neutral"],
                r["no_evidence"],
                r["missed"],
                r["no_candidate"],
            ),
            (1, 1, 1, 1, 1, 1),
        )
        a = r["methods"]["random"]
        self.assertEqual(a["accepted"], 2)
        self.assertAlmostEqual(a["modified"], 5 / 3)
        self.assertAlmostEqual(a["nmeoff"], (5.5 - (0.25 + 1e-6 - 0.5) / 3) / 6)
        self.assertIsNone(a["umr"])
        self.assertAlmostEqual(a["b"], 1 / 3)
        self.assertAlmostEqual(a["r"], 2 / 3)
        self.assertEqual(r["delta"]["topk"]["rejection_pp"], 100)
        self.assertEqual(r["delta"]["topk"]["retention_pp"], 100)
        self.assertEqual(r["methods"]["topk"]["modified"], 2)
        with self.assertRaises(ValueError):
            summary.report([dict(m, K=2)], [c])

    def test_distinct_denominators_and_degenerate_draws(self):
        rows = [
            fixture(1, [0.25, None], 1),
            fixture(2, [-0.5, None], 1),
            fixture(3, [0.25, -0.5], 0),
        ]
        m, c = zip(*rows)
        out = summary.report(m, c)
        e = out["D10e"]["C5"]
        self.assertEqual(e["methods"]["full"]["retention_pct"]["draws"], [1, 3])
        self.assertEqual(e["methods"]["full"]["rejection_pct"]["draws"], [2, 3])
        self.assertEqual(e["methods"]["full"]["retention_pct"]["mean"], 50)
        self.assertEqual(out["D10c"]["C5"]["no_choice_draws"], [3])
        self.assertEqual(out["D10c"]["C5"]["methods"]["random"]["umr"]["draws"], [1, 2])
        self.assertEqual(out["D10d"]["C5"]["random"]["nmeoff"]["n"], 3)
        self.assertEqual(out["H7b"]["C5"]["random"]["joint"]["n"], 0)
        bars = out["figure_D7_2"]["a"]["C5"]
        self.assertEqual(bars["eligible_draws"], [1])
        self.assertEqual(bars["series"]["random"]["sd"], stdev([50, 0]))
        self.assertEqual(bars["series"]["full"]["mean"], 50)
        with self.assertRaises(ValueError):
            summary.report(m, c[:-1])

    def test_neutral_boundary_and_missing_evaluation(self):
        m, c = fixture(1, [1e-6, -1e-6, 0.0, None], 2)
        c["offsets"][2]["gain"] = None
        r = summary.report([m], [c])["rounds"][0]
        self.assertEqual((r["neutral"], r["unevaluable"]), (2, 1))
        for v in r["methods"].values():
            self.assertEqual((v["b"], v["r"]), (0, 0))
            self.assertIsNone(v["retention_pct"])
            self.assertIsNone(v["rejection_pct"])
        self.assertIsNotNone(r["methods"]["random"]["nmeoff"])

    def test_no_choice(self):
        rows = [
            fixture(1, [None], 0, 1),
            fixture(2, [], 0),
            fixture(3, [0.25, -0.5], 2),
        ]
        m, c = zip(*rows)
        out = summary.report(m, c)
        self.assertEqual(out["D10c"]["C5"]["no_choice_draws"], [1, 2, 3])
        for i in range(2):
            r = out["rounds"][i]
            self.assertIsNone(r["p"])
            self.assertIsNone(r["methods"]["random"]["rejection_pct"])
            self.assertEqual(r["methods"]["random"]["modified"], 1 - i)
        self.assertEqual(
            out["D10e"]["C5"]["methods"]["full"]["retention_pct"]["mean"], 100
        )
        self.assertEqual(out["H7b"]["C5"]["random"]["single"]["retention_pp"]["n"], 0)


class Sealed(TestCase):
    def test_matched_reuse(self):
        f, pad, c7 = upstream(self)
        conditions = ["C0", "C3", "C4", "C5", "C6", "C7"]
        b = predict(f, prepare(f, pad, "2.3B", conditions, c7_run=str(c7)), "writeback")
        ticket = prepare(f, None, "2.3C", conditions, writeback_run=str(b))
        run = predict(f, ticket, "topk")
        base = run.parents[1]
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        def call(blocked=None):
            return f.cli(
                sor_cli.score,
                "--score-sor",
                run,
                "--stage",
                "matched",
                "--binding",
                base / "private.json",
                "--output-root",
                tmp.name,
                blocked=blocked,
            )

        with (
            patch(
                "utils.experiment.predict.sor_topk.predict", side_effect=AssertionError
            ),
            patch(
                "utils.experiment.predict.sor_candidates.candidate_rows",
                side_effect=AssertionError,
            ),
            patch(
                "utils.experiment.predict.pad_trace.detect_window",
                side_effect=AssertionError,
            ),
        ):
            first = read(call())
            self.assertEqual(first["actual"], 32)
            self.assertEqual(
                first["scoring_sha256"], first["scoring_version"]["sor_matched"]
            )
            self.assertEqual(
                first["topk_scoring_sha256"], first["scoring_version"]["sor_topk"]
            )
            self.assertFalse((base / "scores").exists())
            self.assertEqual(len(first["report"]["rounds"]), 16)
            self.assertEqual(len(first["report"]["D10e"]), 5)
            self.assertIsNone(
                first["report"]["D10c"]["C0"]["methods"]["full"]["nmeoff"]["mean"]
            )
            self.assertEqual(len(read(first["details"])), 32)
            for directory in (run, b):
                path = directory / (
                    read(run / "predictions.json")[-1]["members"][-1]["token"] + ".npz"
                )
                raw = path.read_bytes()
                try:
                    path.write_bytes(raw[:-8])
                    with patch(
                        "utils.experiment.scoring.pad.truth_arrays",
                        side_effect=AssertionError,
                    ):
                        call("digest")
                finally:
                    path.write_bytes(raw)
            original = sor_matched.contributions

            def swap(*args):
                clip = original(*args)
                rows = clip["candidates"]
                if len(rows) >= 2:
                    rows[0]["key"], rows[1]["key"] = rows[1]["key"], rows[0]["key"]
                return clip

            with patch.object(sor_matched, "contributions", side_effect=swap):
                call("candidate identity")
            again = read(call())
            self.assertEqual(again["report"], first["report"])
            self.assertEqual(again["details_sha256"], first["details_sha256"])
            self.assertEqual(len(list(Path(tmp.name).rglob("verification.json"))), 2)
