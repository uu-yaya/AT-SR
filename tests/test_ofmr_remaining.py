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


class C14Receipt(unittest.TestCase):
    def test_checked_members_are_ordered_and_complete(self):
        rows = [
            dict(split="validation", video=2, anchor=10, condition="C14", draw=d)
            for d in range(1, 4)
        ]
        items = [["validation", 2, 10, "C14", d] for d in range(1, 4)]
        scan = [["validation", 2, 10, "C0", None], *items]
        c.coverage(rows, items, scan)
        for broken in (
            items[:-1],
            items[::-1],
            items[:2] + [items[0]],
            items[:2] + [["validation", 2, 11, "C14", 3]],
        ):
            with self.assertRaises(ValueError):
                c.coverage(rows, broken, scan)
            with self.assertRaises(ValueError):
                c.coverage(rows, items, broken)

    def test_special_and_batch_purposes(self):
        from utils.experiment.inputs import batch
        from utils.experiment.pad_contract import ROOT
        from utils.readers.registry import audit_factory
        from copy import deepcopy

        spec: dict = dict(
            schema="atsr.experiment.v2", p0=dict(mode="Verify", splits=["validation"])
        )
        plan = batch.scope(
            "validation",
            ["C0"],
            773,
            batch.matrix_config(ROOT, audit_factory("volleyball_hrnet")),
        )
        row = dict(
            special=True, stage="c14", blocked=[], errors=[], receipt="/c14.json"
        )
        a = dict(
            config=spec,
            plan=plan,
            request=dict(experiments=["C0"], special=row["receipt"]),
            upstream=[row],
            gates=dict(verify_gaps=[]),
            scan=dict(blocked=[], not_checked=[]),
        )
        self.assertEqual(c.purpose(a), row)
        for section, k, value in (
            ("plan", "split", "test"),
            ("gates", "verify_gaps", ["bad"]),
            ("scan", "blocked", ["bad"]),
            ("config", "p0", dict(mode="Verify", splits=["test"])),
        ):
            alt = deepcopy(a)
            alt[section][k] = value
            with self.assertRaises(ValueError):
                c.purpose(alt)
        for items in (
            [],
            [row, row],
            [dict(row, stage="paired")],
            [dict(row, errors=["bad"])],
            [dict(row, blocked=["bad"])],
        ):
            with self.assertRaises(ValueError):
                c.purpose(dict(a, upstream=items))
        c.validation_config(spec, special=True)
        for change in (
            dict(conditions=["C0"]),
            dict(mode="Formal"),
            dict(splits=["train"]),
            dict(fixture="x"),
        ):
            with self.assertRaises(ValueError):
                c.validation_config(
                    dict(spec, p0=dict(spec["p0"], **change)), special=True
                )
