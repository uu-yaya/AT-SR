"""阶段 B 的分档依据、部位贡献及跨幅度配对。"""

from unittest import TestCase

import numpy as np


class Policies(TestCase):
    def test_reference_v09_and_interval(self):
        from atsr.pad import get_parameters
        from utils.experiment.predict.pad_policies import apply

        gate = get_parameters("PAD-G").threshold
        joint = get_parameters("PAD-J").threshold
        score = np.full((1, 1, 17), 1.5)
        peak = np.ones_like(score, bool)
        g = apply(score, peak, gate)
        j = apply(score, peak, joint)
        self.assertEqual(g[0, 0, [5, 10]].tolist(), [True, True])
        self.assertEqual(j[0, 0, [5, 10]].tolist(), [True, False])
        x = np.array([1.0, 1.25, 1.5, 1.75, 1.25])
        ok = np.array([True] * 4 + [False])
        self.assertEqual(
            np.flatnonzero(apply(x, ok, 1.0) ^ apply(x, ok, 1.5)).tolist(), [1, 2]
        )

    def test_v10_integer_contributions(self):
        from utils.experiment.scoring.pad_policies import groups
        from utils.readers.anatomy import COCO

        counts = np.zeros((17, 7), int)
        counts[5, :3] = [2, 2, 1]
        counts[9, :3] = [8, 4, 5]
        parts = groups(counts, list(COCO))
        self.assertEqual([p["contribution_pp"] for p in parts], [0, 10, 0, 0, -10])
        self.assertIsNone(parts[0]["rec_G"])
        counts[:] = 0
        self.assertTrue(
            all(p["contribution_pp"] is None for p in groups(counts, list(COCO)))
        )
        counts[0, :3] = [1, 1, 0]
        self.assertEqual(groups(counts, list(COCO))[0]["contribution_pp"], 100)
        with self.assertRaisesRegex(ValueError, "order"):
            groups(counts, list(COCO)[::-1])

    def test_common_rounds_v11(self):
        from utils.experiment.scoring.pad_policies import cross

        values = {
            ("C3", 1): (10, 0, 3),
            ("C3", 2): (10, 1, 0),
            ("C3", 3): (0, 0, 0),
            ("C4", 1): (10, 1, 0),
            ("C4", 2): (10, 4, 4),
            ("C4", 3): (0, 0, 0),
        }
        out = cross(values, "C3", "C4")
        self.assertEqual(out["delta_pp"]["mean"], 15)
        self.assertEqual(out["delta_pp"]["valid"], 2)
        self.assertEqual(out["absolute_gap_pp"], [10, 5])
        self.assertTrue(out["reversal"])
        self.assertEqual([v["delta_pp"] for v in out["draws"]], [40, -10, None])
        values["C4", 3] = (1, 0, 0)
        with self.assertRaisesRegex(ValueError, "denominator"):
            cross(values, "C3", "C4")
        del values["C4", 3]
        with self.assertRaisesRegex(ValueError, "round"):
            cross(values, "C3", "C4")

    def test_two_seals_all_conditions_and_mismatched_calibration(self):
        from unittest.mock import patch

        from tests import test_input_batches, test_pad_calibration, test_pad_verify
        from utils.experiment import pad_cli
        from utils.experiment.inputs.build import fingerprint
        from utils.io import read

        p = test_input_batches.InputBatches()
        p.setUp()
        self.addCleanup(p.doCleanups)
        p.as_test((100, 200))
        p.start("C0", stage="--missing-manifests")
        clean = p.ref
        p.start("C3", "C4", "C5", "C6")
        report = p.batch(["1.3B"], clean, p.ref)
        f = test_pad_verify.VerifyPAD()
        f.receipt = next(p.base.rglob(fingerprint(report) + ".json"))
        f.cfg = p.base / "test.yaml"
        ticket = f.prepare(
            "C0", "C3", "C4", "C5", "C6", schema="atsr.pad.baseline.v1", purpose="1.3B"
        )
        full = f.predict(ticket)
        t = test_pad_calibration.Training()
        t.setUp()
        self.addCleanup(t.doCleanups)
        train = t.ticket()

        def fit(name):
            return f.cli(pad_cli.predict, "--calibrate-pad", train, "--run-name", name)

        calibrated = fit("one")

        def make(rule, path, name, blocked=None):
            return f.cli(
                pad_cli.predict,
                "--derive-pad",
                full,
                "--rule",
                rule,
                "--run-name",
                name,
                "--calibration-run",
                path,
                blocked=blocked,
            )

        private = ticket.parents[1] / "private.json"

        def score(*dirs, blocked=None):
            return f.cli(
                pad_cli.score,
                "--score-pad-decisions",
                *dirs,
                "--pad",
                private,
                blocked=blocked,
            )

        g = make("G", calibrated, "global")
        j = make("J", calibrated, "joint")
        result = read(score(g, j))
        # 合成样本的训练预设档得到 0，不能用它代替冻结 G 比较跨划分 UAR。
        score(g, j, "--transfer", blocked="global threshold")
        score(g, "--transfer", blocked="G and J")
        self.assertEqual(len(result["report"]["table_D3"]), 10)
        self.assertEqual(len(result["report"]["by_round"]), 12)
        self.assertEqual(set(result["report"]["differences"]), {"C3", "C4", "C5", "C6"})
        self.assertEqual(
            set(result["report"]["paired"]),
            {"C4_minus_C3", "C5_minus_C4", "C6_minus_C4"},
        )
        self.assertEqual(len(result["rounds"]), 13)
        self.assertEqual(result["actual"], 26)
        for row in result["report"]["table_D3"]:
            if row["condition"] == "C0":
                self.assertEqual(set(row["metrics"]), {"cov", "uar"})
        mixed = make("J", fit("other"), "other")
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            score(g, mixed, blocked="calibration")
        ref = calibrated.parents[1] / "seals/one.ref"
        old = ref.rename(ref.with_suffix(".old"))
        ref.symlink_to(old)
        make("G", calibrated, "linked", blocked="location")
        ref.unlink()
        old.rename(ref)
        (calibrated / "J.json").write_text("{}")
        score(g, j, blocked="digest")
        self.assertTrue(read(score(g))["ok"])

    def test_single_condition_round_difference_statistics(self):
        from utils.experiment.scoring.pad_policies import strategy_summary
        from utils.readers.anatomy import COCO

        def row(draw, n, g, j):
            return dict(
                condition="C3",
                draw=draw,
                offsets=n,
                hits_G=g,
                hits_J=j,
                parts=[dict(contribution_pp=None if not n else 0) for _ in range(5)],
            )

        data = [row(1, 0, 0, 0)]

        def result():
            return strategy_summary(data, list(COCO))["C3"]["delta_pp"]

        self.assertEqual(result()["reason"], "zero_denominator")
        self.assertEqual(result()["valid"], 0)
        data.append(row(2, 10, 0, 3))
        self.assertEqual(result()["mean"], -30)
        self.assertIsNone(result()["sd"])
        data.append(row(3, 20, 2, 0))
        self.assertEqual(result()["mean"], -10)
        self.assertEqual(result()["valid"], 2)
        self.assertAlmostEqual(result()["sd"], 800**0.5)
