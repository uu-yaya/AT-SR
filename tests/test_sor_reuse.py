"""V15。只读复评分、候选身份与稀疏登记。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests import test_sor_inputs
from tests.test_sor_candidates import window
from utils.experiment.inputs import dependencies
from utils.experiment.predict.pad_trace import trace
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict import sor_stage as producer
from utils.experiment.scoring import sor, sor_stage


class Integrity(TestCase):
    def test_matching_candidate_and_write_tampering(self):
        for method, end in (("O0", 7), ("O2", 11), ("O-FB", 11), ("O-FB", 12)):
            x = window()
            x[7:end, 0, 7] = 0
            z = trace(x)
            alarm = full_alarm(z)
            d = {k: v.copy() for k, v in producer.compute(z, alarm, method).items()}
            i = int(np.flatnonzero(d["available"])[0])
            self.assertEqual(
                d["source"][i], 4 if end == 12 else 1 if method == "O0" else 3
            )
            with (
                self.subTest(method=method, end=end),
                patch.object(producer, "compute", side_effect=AssertionError),
            ):
                sor_stage.validate(z, alarm, dict(d), method)
                at = tuple(d["idx"][i, 1:])
                d["candidate_xy"][i, 0] += 4.75
                d["after_offsets"][at] = d["candidate_xy"][i]
                d["changed"][at] = (
                    np.linalg.norm(d["after_offsets"][at] - z["raw"][at]) > 1e-6
                )
                with self.assertRaisesRegex(ValueError, "candidate_xy"):
                    sor_stage.validate(z, alarm, d, method)

    def test_alarm_binding_projection(self):
        f = test_sor_inputs.Handoff()
        f.setUp()
        self.addCleanup(f.doCleanups)
        both = f.predict(f.prepare())
        clean = f.predict(f.prepare(conditions=["C0"]))

        def verify(run):
            return sor.verify(run, run.parents[1] / "private.json")[0]

        digest = verify(both)
        isolated = verify(clean)
        original = dependencies.read

        def missing(path):
            if "/missing/bindings/" in str(path):
                raise FileNotFoundError("missing binding")
            return original(path)

        with patch.object(dependencies, "read", missing):
            with self.assertRaisesRegex(FileNotFoundError, "missing binding"):
                verify(both)
            self.assertEqual(verify(clean), isolated)
        self.assertEqual(verify(both), digest)


class Scope(TestCase):
    def test_only_grouped_public_tickets_require_c7(self):
        from utils.experiment.predict import (
            sor_blce,
            sor_gates,
            sor_sweep,
            sor_writeback,
        )

        extra = {
            "utils/experiment/predict/sor_extra.py",
            "utils/experiment/inputs/sor_extra.py",
            "utils/experiment/inputs/sor_joint.py",
        }
        for version in (sor_blce.version, sor_writeback.version):
            plain = version()["implementation"]
            self.assertFalse(plain.keys() & extra)
            self.assertEqual(
                version(True)["implementation"].keys() - plain.keys(), extra
            )
        for v in (sor_gates.version("full"), sor_sweep.version()):
            self.assertFalse(v["implementation"].keys() & extra)
            self.assertIn("utils/experiment/sor_evidence.py", v["implementation"])

    def test_scoring_is_not_a_topk_producer(self):
        from utils.experiment import sor_topk

        self.assertFalse(any(k.startswith("scoring/") for k in sor_topk.version()))
        self.assertIn("predict/sor_topk", sor_topk.version())


class ScoreVerification(TestCase):
    def test_compare_report_details_and_error_files(self):
        from tests.test_sor_offsets import predict
        from tests.test_sor_sweep import fixture, prepare
        from utils.experiment import sor_cli
        from utils.io import sha, read

        f, pad, conditions = fixture(self)
        run = predict(f, prepare(f, pad, "2.3A2", conditions, "validation"), "sweep")
        root = f.cfg.parent / "external"

        def call(*args, blocked=None):
            return f.cli(
                sor_cli.score,
                "--score-sor",
                run,
                "--stage",
                "sweep",
                "--binding",
                run.parents[1] / "private.json",
                "--output-root",
                root,
                *args,
                blocked=blocked,
            )

        report = call()
        self.assertFalse((run.parents[1] / "scores").exists())
        digest = sha(report)
        args = ("--compare-score", report)
        self.assertEqual(read(call(*args))["compared_sha256"], digest)
        ref = root / "Verify/score-seals" / (report.parent.name + ".ref")
        original = ref.read_bytes()
        ref.unlink()
        call(*args, blocked="No such file")
        self.assertEqual(read(call(*args, "--score-sha256", digest))["actual"], 10)
        ref.write_bytes(original)
        for path in (
            report,
            report.parent / "clips.json",
            next((report.parent / "errors").glob("*.npz")),
        ):
            data = path.read_bytes()
            try:
                path.write_bytes(data[:-1])
                call(*args, blocked="digest")
            finally:
                path.write_bytes(data)
        self.assertEqual(read(call(*args))["report"], read(report)["report"])
        self.assertEqual(len(list(root.rglob("verification.json"))), 4)
