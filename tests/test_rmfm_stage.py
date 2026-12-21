"""D13(b) 独立封存、逐态异常、越权读取与只读复验。"""

import unittest
from unittest.mock import patch
import numpy as np
from tests.test_ofmr_fill import recovery
from utils.experiment import ofmr_cli
from utils.experiment.predict import ofmr, rmfm as predict
from utils.experiment.scoring import rmfm, rmfm_stage as review
from utils.io import read


class GroupTests(unittest.TestCase):
    def setUp(self):
        self.occ = np.arange(12) == 0
        self.left = np.zeros((20, 12, 17), bool)
        self.left[0, 0, 10] = True
        self.ball = np.zeros((20, 2))
        self.x = np.full((*self.left.shape, 2), 10.0)
        self.data = predict.features(
            self.x, self.occ[None, :, None] & ~self.left, self.left, self.occ, self.ball
        )

    def test_layout(self):
        for occ in (np.ones(12, int), self.occ[:, None]):
            with self.assertRaises(ValueError):
                rmfm.dependencies(self.left, occ)
            with self.assertRaises(ValueError):
                rmfm.available(~self.left, occ, self.ball)

    def test_unique_scalars(self):
        p, q = self.data["pre"], self.data["post"]
        p[0, 0, 0, 10, 0] = np.nan
        p[0, 2, 0, 10, 0] = np.nan
        q[0, 2, 0, 10, 0] = np.inf
        q[2, 2, 0, 17, 0] = np.nan
        r = review.inspect(self.data)
        self.assertEqual(
            r["nonfinite"],
            dict(
                pre=[[0, 0, 0, 10], [0, 2, 0, 10]],
                post=[[0, 2, 0, 10], [2, 2, 0, 17]],
                union=[[0, 0, 0, 10], [0, 2, 0, 10], [2, 2, 0, 17]],
            ),
        )
        self.assertEqual(r["checks"]["pixel"]["unavailable"], 1)
        self.assertEqual(r["dependent"][0], [2, 2])
        self.assertEqual(r["changed"][0], [0, 1])
        self.assertFalse(r["ok"])
        counts = review.aggregate([r])
        self.assertEqual(
            [
                counts["J"][k]
                for k in ("invalid_before", "invalid_after", "invalid_union")
            ],
            [2, 1, 2],
        )
        self.assertEqual(counts["B_angle"]["invalid_union"], 1)

    def test_dependent_pre_invalid_does_not_obscure_post(self):
        self.data["pre"][0, 0, 0, 10, 0] = np.nan
        r = review.inspect(self.data)
        self.assertTrue(r["table57_ok"])
        self.assertEqual(r["nonfinite"]["post"], [])
        self.data["post"][0, 0, 0, 10, 0] = 1
        r = review.inspect(self.data)
        self.assertEqual(r["checks"]["pixel"]["bad"], [[0, 0, 0, 10]])

    def test_same_count_wrong_component(self):
        r = review.inspect(self.data)
        m = dict(
            condition="C2",
            video=1,
            anchor=10,
            draw=2,
            token="a",
            source_id="s",
            seed=1,
            miss_id="m",
            observed="o",
            terminal="t",
            audit=r,
        )
        b = dict(m, condition="C6", token="b")
        self.assertTrue(review.pairs([m, b])[0]["shared_terminal"])
        b["audit"] = dict(r, dependent_bits=r["dependent_bits"][::-1])
        with self.assertRaisesRegex(ValueError, "dependent_bits"):
            review.pairs([m, b])
        self.assertFalse(review.pairs([m, dict(b, terminal="u")])[0]["shared_terminal"])

    def test_groups_and_rounds(self):
        clear = review.inspect(self.data)
        a = review.aggregate([clear, clear])
        self.assertEqual(len(a), 12)
        self.assertEqual(
            (a["J"]["defined"], a["J"]["dependent"], a["J"]["ratio"]),
            (2880, 8, 8 / 2880),
        )
        self.assertEqual(a["M"]["defined"], 2592)
        self.assertTrue(clear["ok"])
        clean = review.aggregate(
            [dict(clear, dependent=[[0, 0]] * 4, changed=[[0, 0]] * 4)]
        )
        x = review.summary([dict(draw=1, groups=a), dict(draw=2, groups=clean)])
        self.assertEqual(x["J"]["defined"], 4320)
        self.assertEqual(x["J"]["ratio"]["mean"], 4 / 2880)
        self.assertEqual(x["J"]["ratio"]["draws"], [1, 2])


class FeatureSeal(unittest.TestCase):
    def test_standalone(self):
        cli, issue, binding, out = recovery(self, conditions=["C0", "C5"])
        b = issue("M-B")
        ticket = cli(
            ofmr_cli.inputs,
            "--prepare-rmfm",
            b,
            "--binding",
            binding,
            "--output-root",
            out,
        )
        private = ticket.parents[1] / "private.json"

        def run(name, blocked=None):
            return cli(
                ofmr_cli.predict, "--rmfm", ticket, "--run-name", name, blocked=blocked
            )

        def score(path, blocked=None):
            return read(
                cli(
                    ofmr_cli.score,
                    "--score-rmfm",
                    path,
                    "--binding",
                    private,
                    "--output-root",
                    out,
                    blocked=blocked,
                )
            )

        with patch.object(
            predict, "features", side_effect=lambda **kw: private.read_bytes()
        ):
            run("leak", "outside observable")
        self.assertFalse((private.parent / "seals/leak.ref").exists())
        clean = run("good")
        original = predict.features

        def wrong(**kw):
            f = original(**kw)
            f["post"][0, 0, 0, :, 0] += 10
            return f

        with patch.object(predict, "features", side_effect=wrong):
            bad = run("bad")
        with (
            patch.object(predict, "features", side_effect=AssertionError),
            patch.object(ofmr, "recover", side_effect=AssertionError),
        ):
            first = score(clean)
            self.assertEqual(first["actual"], 2)
            self.assertIn("C0", first["D13b"])
            failure = score(bad, "Table 57")
            self.assertFalse(failure["ok"])
            self.assertTrue(failure["faults"])
            path = clean / (read(clean / "predictions.json")[-1]["token"] + ".npz")
            backup = path.read_bytes()
            path.write_bytes(b"damaged")
            with patch.object(review, "rebind", side_effect=AssertionError):
                score(clean, "digest")
            path.write_bytes(backup)
            self.assertEqual(first["D13b"], score(clean)["D13b"])
