"""V10 合成验证。一个上游，每个片段只计算一次候选。"""

from unittest import TestCase
from unittest.mock import patch
import numpy as np
from tests import test_input_batches, test_pad_verify
from tests.test_sor_offsets import predict, score
from utils.experiment import sor_cli
import yaml
from tests.test_sor_blce import critical
from tests.test_sor_candidates import window
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict.pad_trace import trace
from utils.experiment.inputs.build import fingerprint
from utils.experiment.predict import sor_sweep as sweep, sor_gates
from utils.experiment.scoring import sor_sweep as audit
from utils.io import read


def prepare(f, pad, purpose, names, split):
    spec = dict(
        mode="Verify",
        schema="atsr.sor.verify.v1",
        purpose=purpose,
        conditions=names,
        split=split,
        scope="synthetic-Verify",
        pad_run=str(pad),
    )
    file = f.cfg.parent / "a2.yaml"
    file.write_text(yaml.safe_dump(spec))
    return f.cli(sor_cli.inputs, "--prepare-sor", "--experiment", file)


def fixture(case):
    b = test_input_batches.InputBatches()
    b.setUp()
    case.addCleanup(b.doCleanups)
    b.xy[:, 0, :, 0] += np.arange(17) * 0.4
    b.register()
    b.start("C0", stage="--missing-manifests")
    clean = b.ref
    b.start("C3", "C4", "C5")
    names = ["C0", "C3", "C4", "C5"]
    batch = b.batch(names, clean, b.ref)
    f = test_pad_verify.VerifyPAD()
    f.cfg = b.base / "pad.yaml"
    f.receipt = next(b.base.rglob(fingerprint(batch) + ".json"))
    pad = f.predict(
        f.prepare(
            *names,
            schema="atsr.pad.baseline.v1",
            purpose="P2-check",
            split="validation",
        )
    )
    return f, pad, names


class Sweep(TestCase):
    def test_thresholds(self):
        z = critical()
        a = full_alarm(z)
        d = sweep.compute(z, a, "O-FB")
        audit.check(z, a, d)
        self.assertEqual(
            d["decision"].tolist(),
            [
                [True, True],
                [True, True],
                [True, False],
                [False, False],
                [False, False],
                [True, True],
            ],
        )
        full = sor_gates.compute(z, a, "full")
        for k in ("accepted", "changed", "after_offsets"):
            np.testing.assert_array_equal(full[k], d[k][2])
        for name in ("decision", "accepted", "after_offsets", "changed"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.check(z, a, dict(d, **{name: d[name][::-1]}))

    def test_zero_and_no_evidence(self):
        x = window()
        x[6, 0, 7, 0] = 100
        x[:, 0, 0, 0] = 130
        x[6, 0, 0, 0] = 90
        for absent in (False, True):
            if absent:
                x[6, 0, 5:7] = 0
            z = trace(x)
            a = full_alarm(z)
            d = sweep.compute(z, a, "O-FB")
            audit.check(z, a, d)
            self.assertEqual(d["decision"][:, 0].tolist(), [absent] * 5 + [True])
            if not absent:
                self.assertEqual(d["ext"][0], 0.0)
            else:
                self.assertTrue(np.isnan(d["ext"][0]))

    def test_verify(self):
        f, pad, names = fixture(self)
        ticket = prepare(f, pad, "2.3A2", names, split="validation")
        run = predict(f, ticket, "sweep")
        with patch(
            "utils.experiment.predict.sor_candidates.candidate_rows",
            side_effect=AssertionError,
        ):
            result = read(score(f, run, stage="sweep"))
            self.assertEqual(result["actual"], 10)
            rep = result["report"]
            self.assertEqual(len(rep["rounds"]), 10)
            self.assertEqual(len(rep["D7_1"]), 6)
            self.assertNotIn("C0", rep["D7_1"][0]["nmeoff"])
            self.assertEqual(len(rep["figure_D7"]["curve"]), 5)
            self.assertEqual(rep["figure_D7"]["separate"]["method"], "G0")
            self.assertEqual(rep, read(score(f, run, stage="sweep"))["report"])
            p = next(run.glob("*.npz"))
            data = p.read_bytes()
            p.write_bytes(data[:-1])
            with patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ):
                score(f, run, stage="sweep", blocked="digest")
            p.write_bytes(data)
        one = prepare(f, pad, "2.3A2", ["C4"], split="validation")
        predict(f, one, "sweep", blocked="permission")
        predict(f, ticket, "full", blocked="permission")
