"""实验 1.2 训练分界与分数标定的独立预期。"""

from unittest import TestCase
import numpy as np


class Components(TestCase):
    def test_pixel_peak_switch_and_count_v07(self):
        from utils.experiment.predict.pad_components import scale_peaks

        y = 108.00000000000001
        for r, expected in [([0, 108, y, 0], [6]), ([0, y, 108, y, 0], [5, 7])]:
            can = np.ones((len(r) - 2, 1, 1), bool)
            full, pixel = scale_peaks(np.array(r)[:, None, None], np.array([40.0]), can)
            for (score, peak), frames in [(full, [5]), (pixel, expected)]:
                self.assertEqual((np.flatnonzero(peak) + 5).tolist(), frames)
                self.assertFalse((peak & (score[1:-1] > score.max())).any())
            self.assertEqual(
                np.where(full[1], full[0][1:-1], 0).flatten().tolist(),
                [1.35] + [0.0] * (len(r) - 3),
            )
            self.assertEqual(pixel[0][r.index(y), 0, 0], 54.00000000000001)
        with self.assertRaisesRegex(ValueError, "scale"):
            scale_peaks(np.array(r)[:, None, None], np.array([0.0]), can)

    def test_median_units_v06_v07(self):
        from utils.experiment.predict.pad_components import boundary, group_samples

        s = np.array([0.0, 4.0, 20.0, 40.0])
        d = boundary("reference_scale", s)
        self.assertEqual(
            (d["threshold"], d["included"], d["below"], d["at_or_above"]),
            (20.0, 3, 1, 2),
        )
        ref = boundary("reference_norm", np.array([0.0, 2.0, 4.0]))
        self.assertEqual(
            (ref["threshold"], ref["below"], ref["at_or_above"]), (2.0, 1, 2)
        )
        z = dict(
            occupied=np.array([True, False]),
            reject=0,
            reference_vector=np.zeros((18, 2, 2)),
        )
        values, excluded = group_samples(z, "reference_norm", [])
        self.assertEqual(np.isfinite(values).sum(), 16)
        self.assertEqual(excluded["unoccupied"], 16)
        z["reject"] = 1
        self.assertEqual(group_samples(z, "reference_norm", [])[1]["rejected"], 16)

    def test_three_independent_ablations(self):
        from utils.experiment.predict.pad_components import variant
        from utils.experiment.predict.pad_trace import trace

        xy = np.ones((20, 1, 17, 2))
        xy[:, :, 5:7, 1] = 41
        xy[5, :, :, 0] += 70
        xy[7, :, 10, 0] += 60
        z = trace(xy)
        med = variant(z, "MedSub")
        self.assertEqual(med["scores"][4, 0, 10], 1.75)
        self.assertEqual(z["score"][3, 0, 10], 0.0)
        pixel = variant(z, "ScaleNorm")
        self.assertEqual(pixel["scores"][6, 0, 10], 60.0)
        off = variant(z, "PeakFilter")
        np.testing.assert_equal(off["selected"], z["can"])
        z["peak"] = z["peak"].copy()
        z["peak"][5, 0, 10] = False
        with self.assertRaisesRegex(ValueError, "peak"):
            variant(z, "ScaleNorm")

    def test_separate_component_seals(self):
        from tests import test_pad_calibration
        from utils.experiment import pad_cli
        from utils.io import read

        f = test_pad_calibration.Training()
        f.setUp()
        self.addCleanup(f.doCleanups)
        ticket = f.ticket()
        labels = [
            "ScaleNorm",
            "MedSub",
            "PeakFilter",
            "reference_norm",
            "reference_scale",
        ]

        def fit(name, items):
            return f.cli(
                pad_cli.predict,
                "--calibrate-pad",
                ticket,
                "--run-name",
                name,
                *[a for v in items for a in ["--component", v]],
            )

        def reuse(path, kind, blocked=None):
            return f.cli(
                pad_cli.predict,
                "--verify-calibration",
                path,
                "--strategy",
                kind,
                blocked=blocked,
            )

        run = fit("all", labels)
        solo = fit("one", ["ScaleNorm"])
        for label in labels:
            proof = read(run / label / "receipt.json")
            self.assertTrue(proof["ok"])
            self.assertEqual(
                proof["unit"],
                "torso_length" if label in ["PeakFilter", "MedSub"] else "pixel",
            )
            self.assertGreater(proof["result"]["included"], 0)
            self.assertEqual(read(reuse(run, label))["component"], label)
        self.assertEqual(read(reuse(run, "ScaleNorm")), read(reuse(solo, "ScaleNorm")))
        (run / "ScaleNorm" / "samples.npz").write_bytes(b"wrong")
        reuse(run, "ScaleNorm", "digest")
        reuse(run, "MedSub")
        reuse(solo, "reference_norm", "No such file")
