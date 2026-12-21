"""V09。人工缺失、原生缺失和无端点情形。"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from tests.test_ofmr import sample, state
from tests.test_ofmr_fill import recovery
from utils.experiment import ofmr_cli
from utils.experiment.inputs.whole_window import whole_window
from utils.experiment.predict import ofmr
from utils.experiment.scoring import ofmr_remaining as d, ofmr_c14 as c
from utils.io import read


class Remaining(unittest.TestCase):
    def test_no_endpoint_and_native_gap(self):
        for cond in ("C2", "C6", "C14"):
            x = sample(12)
            x[:, 1:] = 0
            x[:, 0, 10] = 0
            x[7, 0, 5] = 0
            z = state(x)
            artificial = np.zeros_like(z["observed"])
            artificial[5:10, 0, 10] = True
            result = ofmr.recover(z, x, np.zeros_like(artificial), "M-B")
            self.assertTrue(z["reject"])
            rec = d.counts(z, result, artificial)
            self.assertEqual(
                (rec["remaining"], rec["artificial_remaining"], rec["native_filled"]),
                (20, 5, 1),
                cond,
            )
            self.assertEqual(
                d.counts(z, result, np.zeros_like(artificial))["native_remaining"], 20
            )
            result["write"][8, 0, 10] = True
            with self.assertRaises(ValueError):
                d.counts(z, result, artificial)

    def test_retry_zero_and_empty(self):
        obs = np.zeros((20, 12, 17), bool)
        raw = SimpleNamespace(observed=obs, occupied=obs.any((0, 2)))
        key = dict(purpose="Part-20f", split="test", draw=1)
        m, mask = whole_window(raw, key, 1)
        c.check_mask(obs, mask, m)
        obs[:, 7, 10] = True
        raw.occupied = obs.any((0, 2))
        with patch("utils.experiment.inputs.whole_window.research_stream") as rng:
            rng.return_value.choice.side_effect = [[2], [3]]
            m, mask = whole_window(raw, key, 1)
        c.check_mask(obs, mask, m)
        self.assertEqual((m["retries"], m["regions"][0]["added"]), (1, 0))
        m["attempts"][0]["lost"] = []
        with self.assertRaises(ValueError):
            c.check_mask(obs, mask, m)

    def test_rounds(self):
        r = d.summary(
            [
                dict(
                    draw=i,
                    clips=3,
                    affected=i,
                    ratio=i / 3,
                    remaining=7 * i,
                    artificial_remaining=i,
                )
                for i in (1, 2)
            ]
        )
        self.assertEqual(
            (
                r["remaining"],
                r["artificial_remaining"],
                r["affected"]["mean"],
                r["ratio"]["mean"],
            ),
            (21, 3, 1.5, 0.5),
        )

    def test_b_only(self):
        cli, issue, private, out = recovery(self)
        b = issue("M-B")
        with patch.object(ofmr, "recover", side_effect=AssertionError):
            rec = read(
                cli(
                    ofmr_cli.score,
                    "--score-recovery",
                    b,
                    "--binding",
                    private,
                    "--output-root",
                    out,
                    "--d13a",
                )
            )
        self.assertEqual((rec["sealed"], rec["actual"]), (6, 2))
        self.assertEqual(rec["D13a"]["C0"]["ratio"]["draws"], [None])
