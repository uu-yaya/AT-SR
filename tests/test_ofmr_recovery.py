"""V04。单独验封 M-B，不通过配对或重新预测修补缺件。"""

import unittest
from unittest.mock import patch
import numpy as np
from tests import test_ofmr_verify as upstream
from tests.test_ofmr import sample, state
from utils.experiment import ofmr_cli
from utils.experiment.predict import ofmr
from utils.experiment.scoring import ofmr_recovery as review
from utils.io import read


class RecoveryBatch(unittest.TestCase):
    def test_masks_and_reason(self):
        x = sample()
        x[:, 0, 1] = 0
        x[[3, 10], 0, 2] = 0
        z = state(x)
        take = np.zeros_like(z["observed"])
        r = ofmr.recover(z, x, take, "M-B")
        review.validate(z, x, take, "M-B", r)
        missing = np.zeros_like(take)
        missing[:, 0, 1] = True
        counts = review.measures(
            r,
            dict(
                missing=missing,
                offset=take,
                reference=x,
                reference_observed=z["observed"] | missing,
            ),
            np.ones(1),
        )
        self.assertEqual(
            (counts["filled"], counts["missing"], counts["gfr"], counts["nmeoff"]),
            (0, 20, 0, None),
        )
        self.assertIn("nme_fill", counts["undefined"])
        for key in (
            "written",
            "post_valid",
            "M_remain",
            "reason",
            "weights",
            "endpoint_xy",
            "temporary",
            "coordinates",
            "original_left",
            "gap",
            "filled",
        ):
            bad = {**r, key: r[key].copy()}
            idx = np.flatnonzero(np.isfinite(bad[key]))[0]
            bad[key].flat[idx] = 1 if bad[key].flat[idx] == 0 else 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                review.validate(z, x, take, "M-B", bad)

    def test_identical_rate_different_positions(self):
        x = sample()
        x[[4, 7], 0, 1] = 0
        z = state(x)
        a, b = [
            ofmr.recover(z, x, np.zeros_like(z["observed"]), m) for m in ("M-A", "M-B")
        ]
        a["write"][4, 0, 1] = False
        b["write"][7, 0, 1] = False
        diff = review.differences(a, b)
        self.assertEqual(diff["write"], [[4, 0, 1], [7, 0, 1]])
        self.assertEqual(a["write"].sum(), b["write"].sum())

    def test_independent_and_combined(self):
        test = upstream.Verify()
        self.addCleanup(test.doCleanups)
        test.source()
        cli = test.f.cli

        def prepare(**kw):
            run = test.issue(test.stage(**kw))
            return cli(
                ofmr_cli.inputs,
                "--prepare-recovery",
                run,
                "--binding",
                run.parents[1] / "private.json",
                "--output-root",
                test.f.cfg.parent,
            )

        def run(ticket, m, n, blocked=None):
            return cli(
                ofmr_cli.predict,
                "--recover-ofmr",
                ticket,
                "--method",
                m,
                "--run-name",
                n,
                blocked=blocked,
            )

        def score(*runs, blocked=None):
            return cli(
                ofmr_cli.score,
                "--score-recovery",
                *runs,
                "--binding",
                runs[0].parents[1] / "private.json",
                blocked=blocked,
            )

        ticket = prepare()
        for field in ("truth", "condition", "input_id", "video", "private", "seed"):
            self.assertNotIn(field, ticket.read_text())
        a, b = run(ticket, "M-A", "a"), run(ticket, "M-B", "b")
        with patch.object(ofmr, "restore_missing", side_effect=AssertionError):
            joint = read(score(b, a))
            self.assertEqual((joint["actual"], joint["paired"]), (6, 4))
            self.assertEqual(joint["rounds"], read(score(a, b))["rounds"])
            self.assertEqual(len(read(score(a))["members"]), 4)
            path = a / (read(a / "predictions.json")[0]["token"] + ".npz")
            old = path.read_bytes()
            path.write_bytes(b"bad")
            with patch.object(review, "evaluation", side_effect=AssertionError):
                score(a, b, blocked="digest")
            solo = read(score(b))
            self.assertEqual(solo["actual"], 6)
            path.write_bytes(old)
            self.assertEqual(joint["members"], read(score(a, b))["members"])
        real = ofmr.recover

        def move(*args):
            r = real(*args)
            if r["write"].any():
                r["write"] = np.roll(r["write"], 1, axis=0)
            return r

        with patch.object(ofmr, "recover", side_effect=move):
            wrong = run(ticket, "M-A", "moved")
        with patch.object(review, "evaluation", side_effect=AssertionError):
            failure = read(score(wrong, b, blocked="Recovery mismatch"))
            self.assertGreater(failure["differences"]["write"]["count"], 0)
            self.assertFalse(failure["ok"])
        private = ticket.parents[1] / "private.json"
        with patch.object(
            ofmr, "recover", side_effect=lambda *args: private.read_bytes()
        ):
            run(ticket, "M-B", "leak", "outside observable")
        self.assertFalse((private.parent / "seals/leak.ref").exists())
        other = prepare(conditions=["C0", "C5"], experiments=["3.1", "3.2"])
        small = run(other, "M-B", "b")
        score(a, small, blocked="registration")
        expected = {
            m["token"]: m["methods"]["M-B"]["result_id"] for m in solo["members"]
        }
        for m in read(score(small))["members"]:
            self.assertEqual(m["methods"]["M-B"]["result_id"], expected[m["token"]])
        test.request.pop("draws")
        only = prepare(conditions=["C0"], experiments=["3.2"])
        run(only, "M-A", "a", "3.1")
        self.assertEqual(read(score(run(only, "M-B", "b")))["actual"], 2)
