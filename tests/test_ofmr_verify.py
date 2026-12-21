"""三入口在独立合成 P0 登记及完整 2.3 B 交接上的验收。"""

from pathlib import Path
import unittest
from unittest.mock import patch

import yaml

from tests.test_sor_writeback import upstream
from tests.test_sor_offsets import prepare, predict
from utils.experiment import ofmr_cli
from utils.experiment.inputs import ofmr_input
from utils.experiment.predict import ofmr_upstream
from utils.experiment.scoring import ofmr_upstream as review
from utils.io import sha, read


class Verify(unittest.TestCase):
    def test_plan(self):
        spec = dict(
            schema="atsr.ofmr.plan.v1", mode="Verify", adapter="volleyball_hrnet"
        )
        q = ofmr_input.plan(spec)
        self.assertEqual(
            q["counts"],
            dict(experiment31=15, experiment32=10, shared=6, union=19, p3=10, new=9),
        )
        self.assertEqual(q["expected_records"], 25403)
        self.assertEqual(q["special"]["quantitative"], 0)
        self.assertEqual(q["special"]["expected_records"], 2319)
        r = ofmr_input.plan(
            dict(spec, experiments=["3.2"], conditions=["C2", "C0"], draws=[3])
        )
        self.assertEqual(
            r["requests"],
            [dict(condition="C0", draw=None), dict(condition="C2", draw=3)],
        )
        bad: list[dict] = [
            dict(conditions=["C0"], draws=[1]),
            dict(draws=[True]),
            dict(draws=[]),
            dict(experiments=["3.1"], conditions=["C14"]),
            dict(mode="Formal"),
            dict(conditions=["C2", "C2"]),
            dict(adapter="wrong"),
        ]
        for changes in bad:
            with self.assertRaises((KeyError, ValueError)):
                ofmr_input.plan({**spec, **dict(changes)})

    def source(self):
        f, prior, c7 = upstream(self)
        self.f = f
        self.request = dict(
            schema="atsr.ofmr.verify.v1",
            mode="Verify",
            scope="synthetic-Verify",
            adapter="volleyball_hrnet",
            split="test",
            experiments=["3.1", "3.2"],
            batch_receipt=str(f.receipt.resolve()),
            batch_sha256=sha(f.receipt),
            conditions=["C0", "C5", "C7"],
            draws=[1],
        )
        return prior, c7

    def stage(self, blocked=None, **changes):
        cfg = self.f.cfg.with_name("ofmr.yaml")
        cfg.write_text(yaml.safe_dump(dict(self.request, **changes)))
        return self.f.cli(
            ofmr_cli.inputs, "--prepare-ofmr", "--experiment", cfg, blocked=blocked
        )

    def issue(self, ticket, name="run", blocked=None):
        return self.f.cli(
            ofmr_cli.predict, "--ofmr", ticket, "--run-name", name, blocked=blocked
        )

    def rescore(self, run, blocked=None, binding=None):
        p = binding or run.parents[1] / "private.json"
        return self.f.cli(
            ofmr_cli.score, "--score-ofmr", run, "--binding", p, blocked=blocked
        )

    def test_registered_writeback_and_subset(self):
        prior, c7 = self.source()
        old = predict(
            self.f,
            prepare(
                self.f, prior, "2.3B", ["C0", "C5", "C7"], draws=[1], c7_run=str(c7)
            ),
            "writeback",
        )
        ticket = self.stage(writeback_run=str(old))
        with (
            patch.object(ofmr_upstream.pad_trace, "trace", side_effect=AssertionError),
            patch.object(
                ofmr_upstream.sor_gates, "compute", side_effect=AssertionError
            ),
        ):
            run = self.issue(ticket)
            report = read(self.rescore(run))
        self.assertEqual(
            (report["expected"], report["actual"], report["reused"]), (6, 6, 6)
        )
        solo = self.issue(self.stage(conditions=["C7"], experiments=["3.1"]))
        subset = read(self.rescore(solo))
        self.assertEqual(subset["reused"], 0)
        self.assertEqual(len(subset["members"]), 2)
        both = {m["token"]: m["result_id"] for m in report["members"]}
        for m in subset["members"]:
            self.assertEqual(m["result_id"], both[m["token"]])
        self.rescore(solo, blocked="binding", binding=run.parents[1] / "private.json")
        self.stage(blocked="Verify", scope="registered-Verify")
        self.stage(blocked="purpose", experiments=["3.2"])
        self.stage(blocked="digest", batch_sha256="0" * 64)

    def test_anonymous_isolation_and_faults(self):
        self.source()
        t = self.stage(conditions=["C7", "C0", "C5"])
        self.assertEqual(read(t), read(self.stage()))
        private = t.parents[1] / "private.json"
        for field in (
            "draw",
            "seed",
            "condition",
            "video",
            "weights",
            "truth",
            "private",
        ):
            self.assertNotIn(field, t.read_text())
        normal = ofmr_upstream.pad_trace.trace

        def probe(*args, **kwargs):
            private.read_bytes()
            return normal(*args, **kwargs)

        with patch.object(ofmr_upstream.pad_trace, "trace", probe):
            self.issue(t, "illegal", blocked="outside observable")
        root = t.parents[1]
        self.assertFalse((root / "seals/illegal.ref").exists())
        run = self.issue(t)
        frozen = read(run / "predictions.json")
        self.assertEqual(len(frozen), 6)
        a, b = [run / (m["token"] + ".npz") for m in frozen[:2]]
        before = a.read_bytes()
        a.write_bytes(b.read_bytes())
        with patch.object(review, "rebind", side_effect=AssertionError):
            self.rescore(run, blocked="digest")
        a.write_bytes(before)
        with patch.object(ofmr_upstream.pad_trace, "trace", side_effect=AssertionError):
            self.assertTrue(read(self.rescore(run))["ok"])
        ref = Path(read(self.f.receipt)["batch"]["path"]).with_suffix(".ref")
        saved = ref.read_bytes()
        ref.unlink()
        self.rescore(run, blocked="No such file")
        ref.write_bytes(saved)
        self.assertEqual(read(self.rescore(run))["actual"], 6)

    def test_current_p0_projections_and_independent_weights(self):
        from tests import test_input_batches, test_pad_verify
        from utils.experiment.inputs.build import fingerprint
        from utils.experiment.inputs import acceptance
        from utils.experiment.ofmr_contract import recovery_args
        import numpy as np

        b = test_input_batches.InputBatches()
        b.setUp()
        self.addCleanup(b.doCleanups)
        b.as_test((100,))
        b.start("C0", "C1", "C2", stage="--missing-manifests")
        missing = b.ref
        b.start("C14", stage="--missing-manifests")
        whole = b.ref
        b.start("C5", "C6", "C7")
        batch = b.batch(["3.1", "3.2"], missing, whole, b.ref)
        self.f = test_pad_verify.VerifyPAD()
        self.f.cfg = b.cfg
        path = next(b.base.rglob(fingerprint(batch) + ".json")).resolve()
        self.request = dict(
            schema="atsr.ofmr.verify.v1",
            mode="Verify",
            scope="synthetic-Verify",
            adapter="volleyball_hrnet",
            split="test",
            batch_receipt=str(path),
            batch_sha256=sha(path),
        )
        ticket = self.stage()
        run = self.issue(ticket)
        report = read(self.rescore(run))
        self.assertEqual(report["actual"], 19)
        row = next(
            x for x in read(batch["batch"]["path"])["inputs"] if x["condition"] == "C5"
        )
        root = Path(batch["batch"]["path"]).parents[2]
        src = root / row["observable"]
        with np.load(src) as z:
            data = dict(z)
        old = src.read_bytes()
        for name in ("ball", "persons", "frames", "observed"):
            bad = data[name].copy()
            bad.flat[0] = not bad.flat[0] if name == "observed" else bad.flat[0] + 1
            np.savez_compressed(src, **dict(data, **{name: bad}))
            self.stage(blocked="digest", conditions=["C5"])
        src.write_bytes(old)
        off = acceptance.sparse_path(root, "off_id", row["off_id"], "Verify")
        back = off.read_bytes()
        off.unlink()
        self.rescore(run, blocked="No such file")
        off.write_bytes(back)
        weight = b.base / "weights.json"
        original = weight.read_bytes()
        weight.unlink()
        self.stage(conditions=["C7"], blocked="No such file")
        solo = self.issue(self.stage(conditions=["C0", "C1", "C14"]))
        self.assertEqual(read(self.rescore(solo))["actual"], 7)
        weight.write_bytes(original)
        self.assertEqual(read(self.rescore(run))["actual"], 19)
        member = report["members"][0]
        file = member["token"] + ".npz"
        with np.load(ticket.parent / file) as z, np.load(run / file) as result:
            raw, xoff, accepted = recovery_args(dict(z), dict(result))
            np.testing.assert_array_equal(raw["raw"], z["xy"])
            np.testing.assert_array_equal(xoff[~accepted], z["xy"][~accepted])
            broken = dict(result)
            broken["pad_temporary"][0, 0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "temporary"):
                review.inspect(dict(z), broken)
            with self.assertRaisesRegex(ValueError, "fields"):
                review.inspect(dict(z), dict(result, sor_private=np.array(1)))

    def test_purpose_and_version(self):
        from utils.io import save
        from utils.experiment import ofmr_contract as contract

        self.source()
        ticket = self.stage(experiments=["3.1"], conditions=["C5"])
        base = ticket.parents[1]
        run = self.issue(ticket)
        with patch.object(contract, "version", return_value={}):
            self.issue(ticket, "stale", blocked="version")
            self.rescore(run, blocked="version")
        private = base / "private.json"
        doc = read(private)
        doc["config"]["experiments"] = ["3.2"]
        save(private, doc)
        reg = base / "prepared.json"
        save(reg, dict(read(reg), private_sha256=sha(private)))
        (base / "prepared.ref").write_text(sha(reg))
        with patch.object(review, "rebind", side_effect=AssertionError):
            self.rescore(run, blocked="prepared registration")
