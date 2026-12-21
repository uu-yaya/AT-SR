"""V09 的相等阈值、半开区间及同数不同点。"""

from unittest import TestCase

import numpy as np


class Sweep(TestCase):
    def test_v09(self):
        from utils.experiment.scoring.pad_sweep import additions

        x = np.array([1.0, 1.25, 1.5, 1.75, 1.25])
        peak = np.array([1, 1, 1, 1, 0], bool)
        a = np.array([0, 0, 0, 1, 0], bool)
        b = np.array([0, 1, 1, 1, 0], bool)
        self.assertEqual(
            np.where(additions(x, peak, 1.5, 1.0, a, b))[0].tolist(), [1, 2]
        )
        self.assertFalse(additions(x, peak, 1.5, 1.5, a, a).any())
        with self.assertRaisesRegex(ValueError, "nested"):
            additions(x, peak, 1.5, 1.0, a, np.array([1, 1, 1, 0, 0], bool))
        with self.assertRaisesRegex(ValueError, "interval"):
            additions(x, peak, 1.5, 1.0, a, np.array([1, 0, 1, 1, 0], bool))

    def test_five_seals_and_independent_replay(self):
        from unittest.mock import patch

        from tests.test_pad_calibration import Training
        from tests.test_pad_p2 import Baseline
        from utils.experiment import pad_cli
        from utils.io import read

        t = Training()
        t.setUp()
        self.addCleanup(t.doCleanups)
        b = Baseline()
        b.setUp()
        self.addCleanup(b.doCleanups)
        f = b.f
        train = t.ticket()
        fit = f.cli(pad_cli.predict, "--calibrate-pad", train, "--run-name", "fit")
        (fit / "J.json").unlink()
        ticket = b.prepare("C0", "C3", "C4")
        run = f.predict(ticket)

        def derive(n):
            return f.cli(
                pad_cli.predict,
                "--derive-pad",
                run,
                "--rule",
                f"sweep-{n}",
                "--run-name",
                f"s{n}",
                "--calibration-run",
                fit,
            )

        runs = [derive(i) for i in range(1, 6)]
        private = ticket.parents[1] / "private.json"

        def score(*paths, blocked=None):
            return read(
                f.cli(
                    pad_cli.score,
                    "--score-pad-decisions",
                    *paths,
                    "--pad",
                    private,
                    blocked=blocked,
                )
            )

        report = score(*runs)["report"]
        self.assertEqual(report["combinations"], 35)
        self.assertEqual(report["log_axis_pct"], [0.1, 0.2, 0.5, 1.0, 2.0])
        self.assertEqual(report["preset_pct"], 0.5)
        self.assertEqual(len(report["intervals"]), 12)
        self.assertEqual(len(report["paired_intervals"]), 4)
        self.assertEqual(len(report["figure_D3"]["rec"]), 10)
        self.assertEqual(len(report["figure_D3"]["uar"]), 15)
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            score(*reversed(runs), blocked="order")
            last = runs[-1] / "alarm.npz"
            raw = last.read_bytes()
            last.write_bytes(b"bad")
            score(*runs, blocked="digest")
        self.assertTrue(score(runs[1])["ok"])
        last.write_bytes(raw)
        self.assertEqual(report, score(*runs)["report"])
