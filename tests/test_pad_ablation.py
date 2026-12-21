"""实验 1.2 同点比较、真实分母与独立分组。"""

from unittest import TestCase
import numpy as np


class Ablation(TestCase):
    def test_v06_score_median_and_background_denominators(self):
        from utils.experiment.scoring.pad_ablation import medsub

        ok = np.array([True, True, False, False])
        full = np.array([0.1, 0.4, np.nan, np.nan])
        alt = np.array([0.5, 0.2, np.nan, np.nan])
        values, counts = medsub(
            np.ones(4, bool),
            ok,
            full,
            alt,
            np.array([False, True, False, False]),
            np.zeros(4, bool),
        )
        self.assertAlmostEqual(float(np.median(values)), -0.1)
        self.assertEqual(counts, dict(background=4, common=2, full=1, removed=0))

    def test_separate_seals_and_optional_groups(self):
        from tests.test_pad_calibration import Training
        from tests.test_pad_verify import VerifyPAD
        from tests.test_input_batches import InputBatches
        from utils.experiment import pad_cli
        from utils.experiment.inputs.build import fingerprint
        from utils.io import read
        from unittest.mock import patch

        p = InputBatches()
        p.setUp()
        self.addCleanup(p.doCleanups)
        p.as_test((100, 200))
        p.start("C0", stage="--missing-manifests")
        clean = p.ref
        p.start("C3", "C4", "C5", "C6")
        r = p.batch(["1.2"], clean, p.ref)
        f = VerifyPAD()
        f.receipt = next(p.base.rglob(fingerprint(r) + ".json"))
        f.cfg = p.base / "test.yaml"
        ticket = f.prepare(
            "C0", "C3", "C4", "C5", "C6", schema="atsr.pad.baseline.v1", purpose="1.2"
        )
        base = f.predict(ticket)
        t = Training()
        t.setUp()
        self.addCleanup(t.doCleanups)
        train = t.ticket()
        g = f.cli(pad_cli.predict, "--calibrate-pad", train, "--run-name", "complete")
        labels = ["MedSub", "ScaleNorm", "PeakFilter"]
        comp = f.cli(
            pad_cli.predict,
            "--calibrate-pad",
            train,
            "--run-name",
            "c",
            *[
                v
                for s in [*labels, "reference_norm", "reference_scale"]
                for v in ("--component", s)
            ],
        )

        def derive(rule):
            return f.cli(
                pad_cli.predict,
                "--derive-pad",
                base,
                "--rule",
                rule,
                "--run-name",
                rule,
                "--calibration-run",
                g if rule == "Full" else comp,
            )

        private = ticket.parents[1] / "private.json"
        hidden = private.rename(private.with_suffix(".saved"))
        full, med, scale, peak = map(derive, ["Full", *labels])
        hidden.rename(private)

        def score(*runs, group=False, blocked=None):
            extra = ["--group-run", comp] if group else []
            return read(
                f.cli(
                    pad_cli.score,
                    "--score-pad-decisions",
                    *runs,
                    "--pad",
                    private,
                    *extra,
                    blocked=blocked,
                )
            )

        report = score(full, med, scale, peak)["report"]
        self.assertEqual(len(report["table_D2"]), 20)
        self.assertEqual(len(report["figure_D2"]), 16)
        self.assertEqual(len(report["paired"]), 15)
        self.assertNotIn("table_A", report)
        self.assertTrue(score(scale)["ok"])
        self.assertEqual(len(score(full, scale, group=True)["report"]["table_B"]), 2)
        path = comp / "reference_scale" / "parameter.json"
        old = path.rename(path.with_suffix(".backup"))
        self.assertEqual(len(score(full, med, group=True)["report"]["table_A"]), 3)
        self.assertEqual(report, score(full, med, scale, peak)["report"])
        score(full, scale, group=True, blocked="No such file")
        old.rename(path)
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            (scale / "alarm.npz").write_bytes(b"bad")
            score(full, med, scale, peak, blocked="digest")
        self.assertTrue(score(med)["ok"])

    def test_same_count_eligibility_and_tied_pixel(self):
        from utils.experiment.predict.pad_decisions import decide
        from utils.experiment.predict import pad_components
        from utils.experiment.predict.pad_trace import trace
        from unittest.mock import patch

        xy = np.ones((20, 1, 17, 2))
        xy[:, :, 5:7, 1] += 40
        xy[7, 0, 10, 0] += 54
        xy[10, 0, 0] = 0
        z = trace(xy)
        policy = dict(
            rule="ScaleNorm", threshold=54.0, full_threshold=1.330834063894972
        )
        self.assertFalse(decide(z, policy)[5, 0, 10])
        copy = pad_components.variant(z, "ScaleNorm")
        changed = copy["can"].copy()
        changed[0, 0, 1], changed[8, 0, 0] = False, True
        self.assertEqual(changed.sum(), copy["can"].sum())
        with patch.object(
            pad_components, "variant", return_value=dict(copy, can=changed)
        ):
            with self.assertRaisesRegex(ValueError, "eligibility"):
                decide(z, policy)

    def test_gap_can_shrink_through_loss(self):
        from utils.experiment.scoring.pad_ablation import scale_table

        def item(label):
            n, h, r = {"small": (10, 4, 4), "large": (10, 5, 9), "invalid": (0, 0, 0)}[
                label
            ]
            return dict(
                offsets=n,
                background=0,
                Full_hits=h,
                Full_alerts=0,
                ScaleNorm_hits=r,
                ScaleNorm_alerts=0,
            )

        m = dict(
            condition="C3",
            draw=1,
            detail=dict(groups={k: item(k) for k in ("small", "large", "invalid")}),
        )
        result = scale_table([m])[0]
        self.assertTrue(result["rounds"][0]["narrowed_with_large_drop"])
        self.assertEqual(result["gap_delta_pp"]["mean"], -40)
        self.assertIsNone(result["groups"]["invalid"]["rec"]["delta_pp"]["mean"])
        self.assertTrue(result["mean_gap_shrank_with_large_drop"])
