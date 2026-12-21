"""实验 1.4 A 四个互斥去向与同位置换档。"""

from unittest import TestCase

LEVELS = "C8 C9 C3 C10 C11 C12 C4".split()


class Amplitude(TestCase):
    def test_v13_non_peak_strict_loss(self):
        from utils.experiment.scoring.pad_amplitude import classify, population, curves

        gate = 1.3
        data = (
            [(None, False, False), (1.5, True, False), (gate, True, False)]
            + [(gate, True, True)] * 3
            + [(2.0, True, True)] * 4
        )
        states = [classify(*d, gate) for d in data]
        full = population(states, 4)
        self.assertEqual(full["counts"], [1, 2, 3, 4])
        self.assertEqual(full["above_nonpeak"], 1)
        self.assertEqual(full["rec"], 0.4)
        with self.assertRaisesRegex(ValueError, "Rec"):
            population(states, 5)
        low = population([classify(1.0, True, True, gate)] * 10, 0)
        empty = population([], 0)
        report = curves(
            LEVELS,
            {
                c: [v, v, empty]
                for c, v in zip(
                    LEVELS, [full, low, full, low, full, low, empty], strict=True
                )
            },
        )
        self.assertEqual(len(report["increments"]), 6)
        self.assertEqual(report["increments"][0]["summary_pp"][3]["mean"], -40)
        self.assertEqual(report["increments"][1]["summary_pp"][3]["sd"], 0)
        self.assertEqual(report["increments"][-1]["summary_pp"][0]["valid"], 0)
        self.assertEqual(report["figure"][1]["summary_pct"][0]["mean"], 0)
        self.assertEqual(
            curves(["C3", "C4"], {"C3": [full] * 3, "C4": [low] * 3})["increments"], []
        )

    def test_joint_inventory(self):
        from utils.experiment import pad_cli
        from utils.io import read

        f, fit, runs = prepared(self, LEVELS)
        args = ("--score-pad-offsets", "A", "--calibration-run", fit, "--runs")

        def score(*paths, blocked=None):
            return read(f.cli(pad_cli.score, *args, *paths, blocked=blocked))

        report = score(*runs)
        self.assertEqual(report["actual"], 42)
        self.assertEqual(len(report["result"]["increments"]), 6)
        self.assertFalse(score(*runs, runs[0], blocked="Duplicate")["ok"])
        self.assertFalse(score(*runs[:-1], blocked="Missing")["ok"])
        file = next(runs[-1].glob("*.npz"))
        data = file.read_bytes()
        file.write_bytes(data[:-1])
        from unittest.mock import patch

        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            self.assertFalse(score(*runs, blocked="PAD Verify")["ok"])
        file.write_bytes(data)
        self.assertEqual(score(*reversed(runs))["result"], report["result"])

    def test_position_faults_keep_count(self):
        from utils.experiment import pad_cli
        from utils.experiment.scoring import pad_offsets as offsets
        from utils.io import read
        from unittest.mock import patch

        f, fit, runs = prepared(self, LEVELS)
        load = offsets.load
        identify = offsets.identities
        for field, expected in (
            ("persons", "original slots"),
            ("source_frames", "source frames"),
            ("direction", "direction"),
            ("scale", "reference scale"),
            ("coordinate", "coordinate"),
        ):

            def wrong(e):
                z = load(e)
                if field in ("persons", "source_frames"):
                    z[field] = z[field][::-1]
                if field == "coordinate":
                    z["raw"] = z["raw"] + 1
                return z

            def shifted(entries):
                points = identify(entries)
                if points and field == "direction":
                    points[0]["unit"][0] += 1
                if points and field == "scale":
                    points[0]["scale"] += 1
                return points

            with (
                self.subTest(field=field),
                patch.object(offsets, "load", side_effect=wrong),
                patch.object(offsets, "identities", side_effect=shifted),
            ):
                failure = f.cli(
                    pad_cli.score,
                    "--score-pad-offsets",
                    "A",
                    "--runs",
                    *runs,
                    "--calibration-run",
                    fit,
                    blocked=expected,
                )
                self.assertFalse(read(failure)["ok"])

    def test_different_source_same_clip(self):
        check_overlap(self, LEVELS, "A")


def check_overlap(case, conditions, study):
    from utils.experiment import pad_cli
    from utils.io import read

    f, fit, runs = prepared(case, conditions)
    _, _, altered = prepared(case, conditions, shift=True)

    def score(items, block=None):
        return read(
            f.cli(
                pad_cli.score,
                "--score-pad-offsets",
                study,
                "--runs",
                *items,
                "--calibration-run",
                fit,
                blocked=block,
            )
        )

    before = score(runs)
    case.assertFalse(score(runs + altered, "source roster")["ok"])
    case.assertEqual(before["members_sha256"], score(runs)["members_sha256"])


def prepared(case, conditions, shift=False):
    from tests.test_pad_calibration import Training
    from tests.test_pad_verify import VerifyPAD
    from tests.test_input_batches import InputBatches
    from utils.experiment import pad_cli
    from utils.experiment.inputs.build import fingerprint

    p = InputBatches()
    p.setUp()
    case.addCleanup(p.doCleanups)
    if shift:
        p.xy[:, 7, 8, 0] += 1
    p.as_test((100, 200))
    p.start(*conditions)
    r = p.batch(["1.4A"] if conditions == LEVELS else ["1.4B"], p.ref)
    f = VerifyPAD()
    f.receipt = next(p.base.rglob(fingerprint(r) + ".json"))
    f.cfg = p.base / "test.yaml"
    purpose = "1.4A" if conditions == LEVELS else "1.4B"
    runs = [
        f.predict(f.prepare(*cs, schema="atsr.pad.baseline.v1", purpose=purpose))
        for cs in [conditions[:-1], conditions[-1:]]
    ]
    t = Training()
    t.setUp()
    case.addCleanup(t.doCleanups)
    fit = f.cli(pad_cli.predict, "--calibrate-pad", t.ticket(), "--run-name", "fit")
    return f, fit, runs
