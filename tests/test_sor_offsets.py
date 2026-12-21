"""#62，合成 P0 逐阶段接续和独立的手算边界。"""

from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml

from tests import test_pad_verify, test_input_batches
from tests.test_sor_candidates import window
from utils.experiment import sor_cli
from utils.experiment.inputs.build import fingerprint
from utils.experiment.predict.pad_trace import trace
from utils.experiment.predict.sor_candidates import direct_offsets
from utils.experiment.scoring import sor_offsets as report
from utils.io import read


def source(case, conditions, anchors=(100, 200)):
    p = test_input_batches.InputBatches()
    p.setUp()
    case.addCleanup(p.doCleanups)
    p.xy[:, 0, :, 0] += np.arange(17) * 0.4
    p.as_test(anchors)
    p.start(*conditions)
    batch = p.batch(list(conditions), p.ref)
    f = test_pad_verify.VerifyPAD()
    f.cfg = p.base / "pad.yaml"
    f.receipt = next(p.base.rglob(fingerprint(batch) + ".json"))
    prior = [c for c in conditions if c != "C7"]
    run = (
        f.predict(f.prepare(*prior, schema="atsr.pad.baseline.v1", purpose="1.2"))
        if prior
        else None
    )
    return f, run


def prepare(f, run, purpose, conditions, blocked=None, **kwargs):
    cfg = f.cfg.parent / "sor.yaml"
    spec = dict(
        schema="atsr.sor.verify.v1",
        scope="synthetic-Verify",
        mode="Verify",
        split="test",
        purpose=purpose,
        conditions=list(conditions),
        **kwargs,
    )
    if run:
        spec["pad_run"] = str(run)
    cfg.write_text(yaml.safe_dump(spec))
    return f.cli(sor_cli.inputs, "--prepare-sor", "--experiment", cfg, blocked=blocked)


def predict(f, ticket, method, name=None, blocked=None):
    return f.cli(
        sor_cli.predict,
        "--sor",
        ticket,
        "--method",
        method,
        "--run-name",
        name or method,
        blocked=blocked,
    )


def score(f, run, *more, stage="offsets", blocked=None):
    pair = ["--pair", *more] if more else []
    return f.cli(
        sor_cli.score,
        "--score-sor",
        run,
        "--stage",
        stage,
        "--binding",
        run.parents[1] / "private.json",
        *pair,
        blocked=blocked,
    )


class Direct(TestCase):
    def test_three_seals(self):
        conditions = ["C4", "C5", "C6"]
        f, run = source(self, conditions)
        t = prepare(f, run, "2.1", conditions)
        methods = ["O0", "O2", "O-FB"]
        runs = [predict(f, t, k) for k in methods]
        with ExitStack() as s:
            for name in (
                "utils.experiment.predict.pad_trace.detect_window",
                "utils.experiment.predict.sor_candidates._context",
            ):
                s.enter_context(patch(name, side_effect=AssertionError))
            answer = read(score(f, *runs))
            self.assertEqual(answer["report"], read(score(f, *runs[::-1]))["report"])
            rows = answer["report"]["rounds"]
            self.assertEqual((answer["actual"], len(rows)), (18, 9))
            for k, path in zip(methods, runs, strict=True):
                one = read(score(f, path))["report"]
                self.assertEqual(
                    [r["D6"][k] for r in rows], [r["D6"][k] for r in one["rounds"]]
                )
            self.assertEqual(
                {h["condition"] for h in answer["report"]["hypotheses"]},
                set(conditions),
            )
            self.assertTrue(all(r["D6"]["O0"]["umr"]["denominator"] > 0 for r in rows))
            self.assertEqual(len(answer["report"]["figure_D5"]), 2)
            other = prepare(f, run, "2.1", ["C4"])
        more = predict(f, other, "O0")
        score(f, runs[1], runs[2], more, blocked="preparation")
        score(f, runs[0], runs[0], runs[2], blocked="Duplicate")
        last = read(runs[2] / "predictions.json")[-1]
        p = runs[2] / (last["token"] + ".npz")
        saved = p.read_bytes()
        p.write_bytes(saved[:-1])
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            score(f, *runs, blocked="digest")
        self.assertEqual(read(score(f, runs[0]))["actual"], 18)
        p.write_bytes(saved)
        self.assertEqual(read(score(f, *runs))["report"], answer["report"])

    def test_purpose(self):
        f, run = source(self, ["C4"], (100,))
        other = prepare(f, run, "2.2B", ["C4"])
        predict(f, other, "O0", blocked="permission")


class Arithmetic(TestCase):
    def fixture(self, end, artificial=False, omit=False):
        x = window()
        x[7:end, 0, 7] = 0
        z = trace(x)
        z["persons"] = np.array([0])
        truth = dict(
            reference=x.copy(),
            reference_observed=z["observed"].copy(),
            offset=np.zeros_like(z["observed"]),
            missing=np.zeros_like(z["observed"]),
        )
        truth["reference"][6, 0, 7] = [100, 100]
        truth["offset"][6, 0, 7] = not omit
        if artificial:
            truth["missing"][7:end, 0, 7] = True
            truth["reference_observed"][7:end, 0, 7] = True
            truth["reference"][7:end, 0, 7] = [100, 100]
        member = dict(video=1, anchor=100, token="t", condition="C5", draw=1, seed=11)
        return report.clip(member, z, truth, direct_offsets(z))

    def test_partition_and_empty(self):
        for injected in (True, False):
            a = self.fixture(11, injected)
            row = report.round_result([a])
            self.assertEqual(row["D5a"]["endpoint"]["n"], 1)
            self.assertEqual(row["D5a"]["all"]["n"], 1)
            self.assertEqual(row["D5b"]["n"], 0)
            self.assertIsNone(row["D5b"]["delta"])
            self.assertEqual(row["overall_delta"], 0)
            self.assertEqual(row["D6"]["O2"]["umr"]["denominator"], 339 - (11 - 7))
        row = report.round_result([self.fixture(12)])
        self.assertEqual(row["D5b"]["n"], 1)
        self.assertEqual(row["fallback_ratio"], 1)
        self.assertAlmostEqual(row["D5b"]["delta"], row["overall_delta"])
        row = report.round_result([self.fixture(11, omit=True)])
        self.assertIsNone(row["overall_delta"])
        self.assertIsNone(row["fallback_ratio"])

    def test_order_and_rounds(self):
        self.assertAlmostEqual(report.restore(5, 100, -0.4), -0.02)
        self.assertAlmostEqual(
            np.mean([report.restore(1, 10, -0.4), report.restore(5, 10, 0.2)]), 0.03
        )
        vals = [
            dict(delta=0.1, key=[1, 100, 4, 10, 1]),
            dict(delta=0.2, key=[1, 100, 4, 9, 17]),
        ]
        self.assertEqual(report.closest(vals), vals[1])


class Boundaries(TestCase):
    def test_unauthorized_read_and_source_replacement(self):
        f, pad = source(self, ["C4", "C5"], (100,))
        ticket = prepare(f, pad, "2.1", ["C4", "C5"])
        private = ticket.parents[1] / "private.json"
        with patch(
            "utils.experiment.predict.sor_stage.compute",
            side_effect=lambda *a: private.read_bytes(),
        ):
            predict(f, ticket, "O0", "no", blocked="outside observable")
        run = predict(f, ticket, "O2")
        path = pad / "predictions.json"
        raw = path.read_bytes()
        try:
            path.write_bytes(raw + b" ")
            score(f, run, blocked="digest")
        finally:
            path.write_bytes(raw)
        self.assertEqual(read(score(f, run))["actual"], 6)

    def test_summary_and_no_side(self):
        a = Arithmetic()
        first = a.fixture(12)
        first["member"].update(condition="C6")
        second = a.fixture(12)
        second["member"].update(condition="C6", draw=2)
        out = report.summary([second, first])
        self.assertEqual(out["figure_D5"][0]["case"]["draw"], 1)
        self.assertEqual(out["hypotheses"][0]["H5b"]["sd"], 0.0)
        empty = report.summary([a.fixture(11, omit=True)])
        self.assertIsNone(empty["figure_D5"][0]["case"])
        self.assertEqual(empty["hypotheses"][0]["H5a"]["n"], 0)

    def test_two_round_identity_and_mean_direction_differ(self):
        clips = []
        for draw, k, d in [(1, 1, -0.4), (2, 5, 0.2)]:
            c = Arithmetic().fixture(12)
            c["member"]["draw"] = draw
            c["points"] = [
                dict(
                    group="fallback" if i < k else "missed",
                    delta=d if i < k else 0,
                    errors={"O0": 1.0, "O2": 1.0, "O-FB": 1.0 + (d if i < k else 0)},
                )
                for i in range(10)
            ]
            clips.append(c)
        tables = report.summary(clips)["conditions"]["C5"]
        self.assertAlmostEqual(tables["D5b"]["delta"]["mean"], -0.1)
        self.assertAlmostEqual(tables["overall_delta"]["mean"], 0.03)
