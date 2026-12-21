"""训练用途、分位数及封存回执。"""

from unittest import TestCase

import numpy as np


class Calibration(TestCase):
    def test_linear_quantile_and_peak_only_calibration(self):
        from utils.experiment.predict.calibration import calibrate

        score = np.array([[4.0], [3.0], [np.nan]])
        can = np.array([[True], [True], [False]])
        peak = np.array([[True], [False], [False]])
        for filtered, tau in [(True, 3.98), (False, 3.995)]:
            out = calibrate(score, can, peak, 0.005, filtered=filtered)
            self.assertEqual(
                (out["threshold"], out["included"], out["alarms"]), (tau, 2, 1)
            )
        self.assertEqual(score[1, 0], 3.0)
        score[0, 0] = 1.0
        self.assertEqual(calibrate(score, can, peak, 0.005)["threshold"], 0.995)
        peak[0, 0] = False
        self.assertEqual(calibrate(score, can, peak, 0.005)["threshold"], 0.0)
        self.assertIsNone(calibrate(score, can & False, peak, 0.005)["threshold"])


class Training(TestCase):
    def setUp(self):
        from tests.test_weight_review import ReviewCLI
        from tests.test_pad_verify import VerifyPAD

        self.p = ReviewCLI()
        self.p.setUp()
        self.addCleanup(self.p.doCleanups)
        # P0 原始夹具含整窗无端点，先补实一个槽位以便验收非空标定。
        import pickle

        self.p.pose[:, 2, 10, :2] = [10, 20]
        (self.p.raw / "joints/1/100.pickle").write_bytes(
            pickle.dumps(dict(enumerate(self.p.pose, 90)))
        )
        self.p.training()
        self.cli = VerifyPAD().cli

    def ticket(self, blocked=None, **options):
        import yaml
        from utils.io import sha
        from utils.experiment import pad_cli

        cfg = self.p.root / "train.yaml"
        spec = dict(
            schema="atsr.pad.calibration.v1",
            mode="Verify",
            scope="synthetic-Verify",
            split="train",
            purpose="calibration",
            table21_receipt=str(self.p.table),
            table21_sha256=sha(self.p.table),
        )
        cfg.write_text(yaml.safe_dump(dict(spec, **options)))
        return self.cli(
            pad_cli.inputs,
            "--prepare-calibration",
            "--experiment",
            cfg,
            blocked=blocked,
        )

    def test_training_only_preparation(self):
        from utils.io import read
        from utils.experiment import pad_cli

        pub = self.ticket()
        public = read(pub)
        self.assertEqual(len(public["inputs"]), 31)
        self.assertEqual(set(public["inputs"][0]), {"token", "sha256"})
        self.assertNotIn("table21", str(public))
        self.cli(
            pad_cli.predict,
            "--pad",
            pub,
            "--run-name",
            "as-pad",
            blocked="public ticket",
        )
        self.ticket(split="validation", blocked="training")
        self.ticket(mode="Formal", blocked="training")
        self.ticket(conditions=["C3"], blocked="training")
        self.ticket(scope="registered-Verify", blocked="scope")

    def test_calibrate_seal_and_reuse_without_source(self):
        from utils.io import read
        from utils.experiment import pad_cli
        from unittest.mock import patch

        ticket = self.ticket()
        run = self.cli(
            pad_cli.predict, "--calibrate-pad", ticket, "--run-name", "train"
        )
        sealed = read(run / "calibration.json")
        self.assertEqual(len(sealed["global"]), 5)
        self.assertEqual(len(sealed["joints"]), 17)
        self.assertEqual(sealed["scope"], "synthetic-Verify")
        self.assertEqual(sealed["actual"], 31)
        with patch(
            "utils.readers.volleyball_audit.VolleyballSource.human_record",
            side_effect=AssertionError,
        ):
            for strategy, n in (("G", 5), ("J", 17)):
                path = self.cli(
                    pad_cli.predict, "--verify-calibration", run, "--strategy", strategy
                )
                doc = read(path)
                self.assertEqual(len(doc["thresholds"]), n)
                self.assertNotIn("members", doc)
        changed = next(run.glob("*.npz"))
        changed.write_bytes(b"substitute")
        self.cli(
            pad_cli.predict,
            "--verify-calibration",
            run,
            "--strategy",
            "G",
            blocked="digest",
        )

    def test_training_c0_from_sealed_scores_only(self):
        from utils.io import read, sha
        from utils.experiment import pad_cli
        from unittest.mock import patch

        t = self.ticket()
        run = self.cli(pad_cli.predict, "--calibrate-pad", t, "--run-name", "c0")
        path = run / "calibration.json"
        before = sha(path)
        with (
            patch("utils.experiment.predict.pad.one", side_effect=AssertionError),
            patch(
                "utils.experiment.predict.calibration.thresholds",
                side_effect=AssertionError,
            ),
        ):
            out = read(self.cli(pad_cli.score, "--score-calibration", run))
            repeat = read(
                self.cli(pad_cli.score, "--score-calibration", run, "--rescore")
            )
        self.assertEqual(out["metrics"], repeat["metrics"])
        self.assertEqual(sha(path), before)
        self.assertEqual(set(out["metrics"]), {"cov", "uar"})
        m = out["metrics"]
        self.assertGreater(m["uar"]["denominator"], m["cov"]["numerator"])
        self.assertEqual(m["uar"]["denominator"], m["cov"]["denominator"])
        self.assertEqual(m["uar"]["numerator"], read(path)["global"][2]["alarms"])

    def test_private_read_during_fit_fails_without_seal(self):
        from utils.io import read
        from utils.experiment import pad_cli
        from unittest.mock import patch

        pub = self.ticket()
        folder = pub.parents[1]
        with patch(
            "utils.experiment.predict.pad_trace.detect_window",
            side_effect=lambda *a, **kw: (folder / "private.json").read_bytes(),
        ):
            fail = self.cli(
                pad_cli.predict,
                "--calibrate-pad",
                pub,
                "--run-name",
                "leak",
                blocked="outside observable",
            )
        self.assertFalse(read(fail)["ok"])
        self.assertFalse((folder / "seals/leak.ref").exists())

    def test_registry_and_parameter_mutations(self):
        from utils.io import read, save, sha
        from utils.experiment import pad_cli

        ticket = self.ticket()
        root = ticket.parents[1]
        run = self.cli(
            pad_cli.predict, "--calibrate-pad", ticket, "--run-name", "guards"
        )
        for filename, change in [
            ("G.json", lambda x: x.update(unit="pixels")),
            ("J.json", lambda x: x["thresholds"].pop()),
            ("calibration.json", lambda x: x["joints"].reverse()),
        ]:
            path = run / filename
            old = path.read_bytes()
            altered = read(path)
            change(altered)
            save(path, altered)
            self.cli(
                pad_cli.predict,
                "--verify-calibration",
                run,
                "--strategy",
                filename[0] if filename[0] in "GJ" else "G",
                blocked="digest",
            )
            path.write_bytes(old)
        private = read(root / "private.json")
        private["origin"]["videos"].pop()
        save(root / "private.json", private)
        reg = read(root / "prepared.json")
        reg["private"] = sha(root / "private.json")
        save(root / "prepared.json", reg)
        self.cli(pad_cli.score, "--score-calibration", run, blocked="digest")


class Gates(TestCase):
    def test_each_strategy_pauses_without_borrowing_thresholds(self):
        from utils.experiment.predict.calibration import reference_check, thresholds
        from utils.readers.pad_training import calibration_profile

        p = calibration_profile("volleyball_hrnet")
        x = np.arange(34, dtype=float).reshape(2, 17)
        valid = x >= 0

        def check(mask, gap_g=0, gap_j=0):
            g, j = thresholds(x, mask, mask, p)
            expected = [r["threshold"] for r in j]
            expected[0] += gap_j
            return reference_check(
                g, j, p, "registered-Verify", g[2]["threshold"] + gap_g, expected
            )

        self.assertEqual(check(valid)["J"], "verified")
        a = check(valid, gap_g=1)
        self.assertEqual((a["G"], a["J"]), ("blocked", "verified"))
        b = check(valid, gap_j=1)
        self.assertEqual(
            (b["G"], b["J"], b["joint_mismatch"]), ("verified", "blocked", [0])
        )
        valid[:, 10] = False
        empty = check(valid)
        self.assertEqual(
            (empty["G"], empty["J"], empty["empty_joints"]),
            ("verified", "blocked", [10]),
        )
        g, j = thresholds(x, valid, valid, p)
        with self.assertRaisesRegex(ValueError, "order"):
            reference_check(g, j[::-1], p, "registered-Verify", 1.0, [1.0] * 17)

    def test_only_documented_interpolation_from_the_same_samples_can_explain_difference(
        self,
    ):
        from utils.experiment.predict.calibration import reference_check, thresholds
        from utils.readers.pad_training import calibration_profile

        p = calibration_profile("volleyball_hrnet")
        values = np.tile([[0.1], [0.4]], (1, 17))
        g, j = thresholds(values, values > 0, values > 0, p)
        alternate = 0.1 + (0.4 - 0.1) * 0.995
        baseline = g[2]["threshold"]
        current = j[0]["threshold"]
        self.assertNotEqual(alternate, current)
        ref = [alternate] * 17
        self.assertEqual(
            reference_check(g, j, p, "registered-Verify", baseline, ref)["J"], "blocked"
        )
        # 受控参照，明确给出产生参照值的算式。真实配置没有该依据时继续阻断。
        documented = dict(p, reference_interpolation="lower+fraction*(upper-lower)")
        checks = reference_check(g, j, documented, "registered-Verify", baseline, ref)
        self.assertEqual(checks["J"], "verified")
        self.assertEqual(checks["explained_joints"], list(range(17)))
        self.assertEqual(j[0]["threshold"], current)
        ref[0] = float(np.nextafter(alternate, 1.0))
        self.assertEqual(
            reference_check(g, j, documented, "registered-Verify", alternate, ref)["J"],
            "blocked",
        )
        self.assertEqual(
            reference_check(g, j, documented, "registered-Verify", alternate, ref)["G"],
            "blocked",
        )

    def test_strict_alarm_and_training_denominators(self):
        from utils.experiment.predict.calibration import alarms
        from utils.experiment.scoring.detection import detection_metrics
        from atsr.pad import get_parameters

        score = np.array([1.0, 1.25, 1.5, 1.75, 1.25])
        peak = np.array([True] * 4 + [False])
        lo = alarms(score, peak, 1.0)
        hi = alarms(score, peak, 1.5)
        self.assertEqual(np.flatnonzero(lo & ~hi).tolist(), [1, 2])
        self.assertFalse((lo & ~alarms(score, peak, 1.0)).any())
        j = np.array(get_parameters("PAD-J").threshold)
        for cut, expected in [
            (get_parameters("PAD-G").threshold, [True, True]),
            (j[[5, 10]], [True, False]),
        ]:
            self.assertEqual(
                alarms(np.full(2, 1.5), np.ones(2, dtype=bool), cut).tolist(), expected
            )
        observed = np.zeros((20, 1, 10), dtype=bool)
        observed[2:12] = True
        can = observed[2:18].copy()
        can[8:] = False
        alarm = np.zeros_like(can)
        alarm[0, 0, :4] = True
        empty = np.zeros_like(observed)
        rates = detection_metrics(
            frames=np.arange(2, 18),
            detection_domain=observed,
            can=can,
            alarm=alarm,
            reference_observed=observed,
            missing=empty,
            offset=empty,
        )
        self.assertEqual(alarm.sum() / rates["cov"]["numerator"], 0.05)
        self.assertEqual(rates["uar"]["value"], 0.04)


class TrainingBinding(TestCase):
    def setUp(self):
        self.f = Training()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.ticket = self.f.ticket()
        self.base = self.ticket.parents[1]

    def fit(self, name, ticket=None, blocked=None):
        from utils.experiment import pad_cli

        run = self.f.cli(
            pad_cli.predict,
            "--calibrate-pad",
            ticket or self.ticket,
            "--run-name",
            name,
            blocked=blocked,
        )
        self.assertEqual(
            (self.base / "seals" / (name + ".ref")).exists(), blocked is None
        )
        return run

    def test_registration_is_checked_before_first_observation(self):
        from utils.io import read, save, sha
        from utils.experiment.inputs.build import fingerprint
        from unittest.mock import patch

        anchor = self.base / "training.ref"
        reg = read(anchor)
        prepared = self.base / "prepared.json"
        binding = read(prepared)

        def update_outer_digest():
            (self.base / "training.sha256").write_text(sha(anchor) + "\n")

        with patch("utils.experiment.predict.pad.one", side_effect=AssertionError):
            for kind in ("subset", "same-count"):
                doc = read(self.ticket)
                if kind == "subset":
                    doc["inputs"] = doc["inputs"][:1]
                else:
                    doc["inputs"][-1]["token"] = "a" * 64
                changed = self.ticket.with_name(fingerprint(doc) + ".json")
                save(changed, doc)
                save(anchor, dict(reg, public=sha(changed)))
                self.fit(kind, changed, blocked="registration")
                update_outer_digest()
                self.fit(kind + "-outer", changed, blocked="prepared registration")
            save(anchor, dict(reg, private={"extra": "private"}))
            update_outer_digest()
            self.fit("extra", blocked="registration fields")
            save(prepared, dict(binding, member={"sample": "private"}))
            save(anchor, dict(reg, preparation=sha(prepared)))
            update_outer_digest()
            self.fit("extra2", blocked="registration fields")

    def test_reuse_checks_all_digests_without_reading_private_or_input(self):
        from utils.experiment import pad_cli

        run = self.fit("fit")

        def verify(blocked=None):
            for k in ("G", "J"):
                self.f.cli(
                    pad_cli.predict,
                    "--verify-calibration",
                    run,
                    "--strategy",
                    k,
                    blocked=blocked,
                )

        private = self.base / "private.json"
        private.unlink()
        next(self.ticket.parent.glob("*.npz")).unlink()
        verify()
        for path in [
            self.base / "prepared.json",
            self.base / "training.ref",
            self.ticket,
        ]:
            original = path.read_bytes()
            try:
                path.write_bytes(original + b" ")
                verify("digest")
            finally:
                path.write_bytes(original)
        verify()

    def test_pure_calibration_callbacks_cannot_read_private(self):
        from unittest.mock import patch
        from utils.experiment import pad_cli

        def attempt(*args, **kwargs):
            (self.base / "private.json").read_bytes()
            raise AssertionError("read escaped guard")

        for name in ("reference_check", "alarms"):
            with patch(
                "utils.experiment.predict.calibration." + name, side_effect=attempt
            ):
                self.fit(name, blocked="outside observable")
                for strategy in ("G", "J"):
                    self.assertFalse(
                        (
                            self.base / "calibration" / name / (strategy + ".json")
                        ).exists()
                    )
        run = self.fit("valid")
        with patch(
            "utils.experiment.predict.calibration.reference_check", side_effect=attempt
        ):
            self.f.cli(
                pad_cli.predict,
                "--verify-calibration",
                run,
                "--strategy",
                "G",
                blocked="outside observable",
            )
            self.f.cli(
                pad_cli.score, "--score-calibration", run, blocked="outside observable"
            )
        self.assertTrue((self.base / "private.json").is_file())
