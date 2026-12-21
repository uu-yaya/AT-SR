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
    def test_relocated_prediction_and_equal_count_swap(self):
        from shutil import copytree
        from tests.test_sor_offsets import predict
        from tests.test_sor_sweep import fixture, prepare
        from utils.experiment import sor_cli
        from utils.io import read

        f, pad, conditions = fixture(self)
        r = predict(f, prepare(f, pad, "2.3A2", conditions, "validation"), "sweep")
        root = f.cfg.parent / "external"

        def check(run, *args, blocked=None):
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

        report = check(r)
        base = copytree(r.parents[1], f.cfg.parent / "copy" / "Verify" / "moved")
        moved = base.resolve() / "runs" / r.name
        args = ("--compare-score", report)
        self.assertEqual(read(check(moved, *args))["report"], read(report)["report"])
        p, q, *_ = sorted(moved.glob("*.npz"))
        first, second = p.read_bytes(), q.read_bytes()
        p.write_bytes(second)
        q.write_bytes(first)
        check(moved, *args, blocked="digest")
        p.write_bytes(first)
        q.write_bytes(second)
        self.assertEqual(
            read(check(moved, *args))["details_sha256"], read(report)["details_sha256"]
        )

    def test_only_seal_locations_are_portable(self):
        from utils.experiment.scoring.sor_receipt import identity

        def evidence(root, name="six", digest="a"):
            return dict(
                seals={"O-FB": dict(run=root + "/runs/" + name, sha256=digest)},
                config=dict(pad_run="/fixed/runs/pad"),
            )

        for field in ("seals", "comparisons", "writeback"):

            def proof(v):
                return identity(
                    field,
                    [v]
                    if field == "comparisons"
                    else v["seals"]
                    if field == "seals"
                    else v,
                )

            expected = proof(evidence("/old"))
            self.assertEqual(expected, proof(evidence("/copy")))
            self.assertNotEqual(expected, proof(evidence("/copy", digest="b")))
            self.assertNotEqual(expected, proof(evidence("/copy", name="seven")))
        self.assertNotEqual(
            identity("config", dict(pad_run="/a/runs/pad")),
            identity("config", dict(pad_run="/b/runs/pad")),
        )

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


class Handoff(TestCase):
    def test_b_projection_without_prediction_or_score(self):
        from tests.test_sor_writeback import upstream
        from tests.test_sor_offsets import prepare, predict, score
        from utils.experiment.inputs.sor_handoff import read_xoff
        from utils.io import read

        f, pad, c7 = upstream(self)
        for conditions in (["C4"], ["C0", "C7"]):
            kw = {"c7_run": str(c7)} if "C7" in conditions else {}
            ticket = prepare(f, pad, "2.3B", conditions, draws=[1], **kw)
            run = predict(f, ticket, "writeback")
            with patch.object(producer, "compute", side_effect=AssertionError):
                projections = list(read_xoff(run))
            self.assertEqual(len(projections), len(conditions) * 2)
            self.assertFalse((ticket.parents[1] / "scores").exists())
            details = read(read(score(f, run, stage="writeback"))["details"])
            ids = {c["token"]: c["full_id"] for c in details}
            self.assertEqual({x.token: x.full_id for x in projections}, ids)
            for x in projections:
                with np.load(run / (x.token + ".npz")) as d:
                    np.testing.assert_equal(x.xoff, d["after_offsets"])
                    for k in ("observed", "occupied", "accepted", "changed"):
                        np.testing.assert_equal(getattr(x, k), d[k])
                with np.load(ticket.parent / (x.token + ".npz")) as z:
                    np.testing.assert_equal(x.persons, z["persons"])
                    np.testing.assert_equal(x.source_frames, z["source_frames"])
                    np.testing.assert_equal(x.xoff[~x.observed], z["raw"][~x.observed])
                self.assertFalse(x.xoff.flags.writeable)
                self.assertFalse(x.accepted.flags.writeable)
            last = run / (projections[-1].token + ".npz")
            before = last.read_bytes()
            last.write_bytes(b"wrong member")
            with self.assertRaises(ValueError):
                next(read_xoff(run))
            last.write_bytes(before)
            self.assertEqual(
                [x.full_id for x in read_xoff(run)], [x.full_id for x in projections]
            )

    def test_accepted_without_movement_is_preserved(self):
        from utils.experiment.inputs.sor_handoff import project

        obs = np.ones((20, 1, 17), bool)
        d = dict(
            observed=obs,
            occupied=np.ones(1, bool),
            accepted=obs.copy(),
            changed=np.zeros_like(obs),
            after_offsets=np.zeros((*obs.shape, 2)),
        )
        z = dict(
            persons=np.array([7]),
            source_frames=np.arange(90, 110),
            anchor=np.array(100),
        )
        m = dict(token="a" * 64, sha256="b" * 64, group="c" * 64, position=0)
        x = project(m, z, d)
        self.assertTrue(x.accepted.all())
        self.assertFalse(x.changed.any())
        self.assertEqual(x.persons.tolist(), [7])
        z["source_frames"] = z["source_frames"].copy()
        z["source_frames"][8] += 1
        with self.assertRaises(ValueError):
            project(m, z, d)
