"""D.2 场景 E 以及固定全局阈值对照。"""

from unittest import TestCase
import numpy as np


def scene(multiplier):
    from utils.experiment.predict.pad_trace import trace

    x = np.ones((20, 1, 17, 2)) * 110
    x[:, :, 5:7, 1] += 40
    t = np.arange(20)
    x[:, 0, 10, 0] = 160 + 5 * t + 2 * np.maximum(t - 8, 0)
    x[6, 0, 10, 0] += 40 * multiplier
    x[8, 0, 10] += (
        40 * multiplier * np.array([np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10))])
    )
    return trace(x)


class Cost(TestCase):
    def test_scene_e(self):
        from utils.experiment.scoring.pad_peak_cost import clip, summary

        tau = 1.330834063894972
        for amplitude, expected in [(2, (2, 2, 1)), (1, (2, 0, 0))]:
            z = scene(amplitude)
            off = z["can"] & (z["score"] > tau)
            on = z["alarm"]
            mask = np.zeros_like(off)
            mask[[4, 6], 0, 10] = True
            row = clip(mask, np.ones_like(mask) & ~mask, z["can"], off, on)
            result = summary([row])
            self.assertEqual(tuple(result["total"][k] for k in "NKD"), expected)
            self.assertEqual(result["total"]["loss_pp"], 50 if amplitude == 2 else 0)
            self.assertEqual(
                result["total"]["removed_pct"], 50 if amplitude == 2 else None
            )
            self.assertEqual([v[0] for v in row["neighbors"]], [5, 7, 9])
            if amplitude == 2:
                np.testing.assert_allclose(
                    z["score"][[5, 6], 0, 10], [1.9924, 1.9754], atol=0.00005
                )
                self.assertEqual((np.where(off)[0] + 2).tolist(), [6, 7, 8])
                self.assertEqual((np.where(on)[0] + 2).tolist(), [6])

    def test_edges_two_sided_and_no_neighbors(self):
        from utils.experiment.scoring.pad_peak_cost import clip, summary

        y = np.zeros((16, 1, 1), bool)
        y[[0, 2, 4, 15]] = True
        no = np.zeros_like(y)
        out = summary([clip(y, ~y, no, no, no)])
        self.assertEqual(out["apart2"]["N"], 3)
        self.assertEqual(out["isolated"]["N"], 1)
        self.assertIsNone(out["neighbors"]["off_rate"])
        row = clip(y, ~y, ~no, no, no)
        self.assertEqual([v[0] for v in row["neighbors"]], [3, 5, 7, 16])
        with self.assertRaises(ValueError):
            clip(y, ~y, ~no, no, y)

    def test_public_branch_recovery_and_private_isolation(self):
        from tests import test_pad_p2
        from utils.experiment import pad_cli
        from utils.io import read
        from unittest.mock import patch

        v = test_pad_p2.Baseline()
        v.setUp()
        self.addCleanup(v.doCleanups)
        f = v.f
        ticket = f.prepare(
            "C4", schema="atsr.pad.baseline.v1", purpose="P2-check", split="validation"
        )
        run = f.predict(ticket)
        private = ticket.parents[1] / "private.json"

        def decide(rule):
            return f.cli(
                pad_cli.predict, "--derive-pad", run, "--rule", rule, "--run-name", rule
            )

        def score(*args, blocked=None):
            return f.cli(
                pad_cli.score,
                "--score-pad-decisions",
                *args,
                "--pad",
                private,
                blocked=blocked,
            )

        hidden = private.rename(private.with_suffix(".hide"))
        off, on = decide("peak-off"), decide("peak-on")
        hidden.rename(private)
        first = read(score(off, on))
        self.assertEqual(len(first["report"]["rounds"]), 3)
        self.assertEqual(first["report"], read(score(off, on, "--rescore"))["report"])
        score(on, off, blocked="order")
        ref = on.parents[1] / "decision_seals/peak-on.ref"
        old = ref.rename(ref.with_suffix(".old"))
        ref.symlink_to(old)
        score(off, on, blocked="location")
        ref.unlink()
        old.rename(ref)
        path = on / "alarm.npz"
        original = path.read_bytes()
        path.write_bytes(b"broken")
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            score(off, on, blocked="digest")
        self.assertTrue(read(score(off))["ok"])
        path.write_bytes(original)
        self.assertEqual(first["report"], read(score(off, on))["report"])
