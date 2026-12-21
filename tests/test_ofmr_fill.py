"""V05–07。手算 D11 的同点差、端点作用范围与尺度故障。"""

import unittest
import numpy as np
from tests.test_ofmr import sample, state
from utils.experiment.predict.ofmr import recover
from utils.experiment.scoring import ofmr_fill as d


def gap(n=1, width=1, moved=True) -> tuple[dict, dict, dict]:
    x = sample(n)
    x[5, :, 10, 0] = 180
    x[6 + width, :, 10, 0] = 110
    x[6 : 6 + width, :, 10] = 0
    z = state(x)
    y = x.copy()
    if moved:
        z["alarm"][3, :, 10] = True
        y[5, :, 10, 0] = 100
        if width == 5:
            z["alarm"][9, :, 10] = True
            y[[5, 11], :, 10, 0] = [[192], [98]]
    a, b = [recover(z, y, (x != y).any(-1), m) for m in ("M-A", "M-B")]
    return a, b, dict(reference=sample(n), missing=z["explicit_missing"])


class Fill(unittest.TestCase):
    def test_midpoint_and_boundary(self):
        a, b, truth = gap(3)
        truth["reference"][6, :, 10, 0] = [105, 125, 135]
        p = d.points(a, b, truth, [40] * 3, [40] * 3)
        self.assertEqual([x["delta"] for x in p], [-1, 0, 0.5])
        self.assertEqual(d.reduce_points(p)["classes"], dict(lower=1, same=1, higher=1))
        self.assertEqual(
            [d.category(v) for v in [-1e-6, 1e-6, 1.01e-6]], ["same", "same", "higher"]
        )
        self.assertFalse(d.changed([1e-6, 0]))
        self.assertTrue(d.changed([1e-6, 1e-6]))

    def test_cancellation(self):
        p = d.points(*gap(width=5), [4], [4])
        r = d.reduce_points(p)
        self.assertEqual((r["modified"], r["changed"], r["local_valid"]), (5, 4, 5))
        np.testing.assert_allclose(
            [x["B"][0] - x["A"][0] for x in p], [8, 4, 0, -4, -8], atol=1e-12
        )
        self.assertEqual(r["common_valid"], 5)

    def test_scales(self):
        data = gap(2)
        r = d.reduce_points(d.points(*data, [4, 0], [4, np.nan]))
        self.assertEqual((r["modified"], r["share"], r["local_valid"]), (2, 1, 1))
        self.assertEqual(sum(r["classes"].values()), 1)
        for b in (0, 5):
            r = d.reduce_points(d.points(*data, [4, 4], [4, b]))
            self.assertEqual((r["modified"], r["share"], r["blocked"]), (2, 1, True))
            self.assertIsNone(r["classes"])
            self.assertIsNone(r["delta"])
        r = d.reduce_points(d.points(*gap(moved=False), [4], [4]))
        self.assertEqual(r["share"], 0)
        self.assertIsNone(r["local_delta"])
        self.assertIsNone(d.reduce_points([])["share"])

    def test_equal_rounds(self):
        records = []
        for i, x in enumerate([105, 135, None], 1):
            a, b, t = gap(i)
            t["reference"][6, :, 10, 0] = x or 0
            scales = [40 if x else 0] * i
            records.append(
                dict(draw=i, **d.reduce_points(d.points(a, b, t, scales, scales)))
            )
        r = d.summary("C5", records)
        self.assertEqual(r["delta"]["draws"], [1, 2])
        self.assertEqual(r["delta"]["mean"], -0.25)
        self.assertEqual(r["H8"], "lower")
        self.assertIsNone(d.summary("C1", records)["H8"])
        records[2]["blocked"] = True
        self.assertEqual(d.summary("C6", records)["H8"], "blocked")


def recovery(test, **spec):
    from tests import test_ofmr_verify
    from utils.experiment import ofmr_cli

    stage = test_ofmr_verify.Verify()
    test.addCleanup(stage.doCleanups)
    stage.source()
    run = stage.issue(stage.stage(**spec))
    cli = stage.f.cli
    out = stage.f.cfg.parent
    ticket = cli(
        ofmr_cli.inputs,
        "--prepare-recovery",
        run,
        "--binding",
        run.parents[1] / "private.json",
        "--output-root",
        out,
    )

    def issue(method):
        return cli(
            ofmr_cli.predict,
            "--recover-ofmr",
            ticket,
            "--method",
            method,
            "--run-name",
            method,
        )

    return cli, issue, ticket.parents[1] / "private.json", out


class FillReceipt(unittest.TestCase):
    def test_review_cold_and_failure(self):
        from unittest.mock import patch
        from utils.experiment import ofmr_cli
        from utils.experiment.predict import ofmr
        from utils.io import read

        cli, issue, private, out = recovery(self)
        a, b = issue("M-A"), issue("M-B")

        def score(blocked=None):
            return read(
                cli(
                    ofmr_cli.score,
                    "--score-recovery",
                    b,
                    a,
                    "--binding",
                    private,
                    "--output-root",
                    out,
                    "--d11",
                    blocked=blocked,
                )
            )

        with patch.object(ofmr, "recover", side_effect=AssertionError):
            r = score()
            self.assertEqual((r["actual"], r["sealed"]), (4, 6))

            def mismatch(a, b, t, sa, sb):
                return original(a, b, t, sa, np.zeros_like(sa))

            original = d.points
            with patch.object(d, "points", mismatch):
                failure = score("scale mismatch")
            self.assertTrue(failure["conflicts"])
            self.assertEqual(failure["D11"]["C5"]["share"], r["D11"]["C5"]["share"])
            self.assertEqual(failure["D11"]["C5"]["H8"], "blocked")
            self.assertEqual(score()["D11"], r["D11"])
