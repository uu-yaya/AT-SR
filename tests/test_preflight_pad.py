"""F05 纯合成跨阶段核验。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from utils.experiment import preflight_pad as pad


class PAD(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit, cls.fit_pin = pad.fit.seal_calibration(
            pad.synthetic_view("calibrate", "train")
        )
        cls.batches = {}
        for split in ("test", "validation"):
            public, private, anchor = pad.prepare_pad(split)
            seal, pin = pad.seal_pad(public, anchor, cls.fit, cls.fit_pin)
            cls.batches[split] = public, private, anchor, seal, pin

    def test_handoff(self):
        from utils.experiment.predict.sor import TRACE_KEYS, full_alarm

        for split in self.batches:
            public, private, anchor, seal, pin = self.batches[split]
            traces = pad.verify_full_pad(seal, pin)
            self.assertEqual(len(traces), 43 if split == "test" else 10)
            self.assertEqual(anchor["manifest_pin"], pad.digest(private["manifest"]))
            for row in public["rows"]:
                trace = traces[row["token"]]
                self.assertEqual(set(trace), TRACE_KEYS)
                self.assertEqual(full_alarm(trace).shape, (20, 12, 17))

    def test_offline_matrix(self):
        for split in self.batches:
            public, private, anchor, seal, pin = self.batches[split]
            with (
                patch.object(pad.pad_trace, "trace", side_effect=AssertionError),
                patch.object(pad.pad_baseline, "baseline", side_effect=AssertionError),
                patch.object(pad.fit, "_compute", side_effect=AssertionError),
            ):
                report = pad.score_pad(
                    seal, pin, lambda: private, load_calibration=lambda: self.fit
                )
                count = {k: len(v) for k, v in report["matrix"].items()}
                if split == "test":
                    self.assertEqual(
                        count, {"1.1": 16, "1.2": 13, "1.3B": 13, "1.4": 27}
                    )
                    self.assertEqual(report["p2_test_groups"], 28)
                    self.assertEqual(len(report["paired"]), 3)
                    for pair in report["paired"]:
                        self.assertEqual(len(pair["levels"]), 7)
                else:
                    self.assertEqual(count, {"1.3A": 7})
                pad.verify_report(
                    report,
                    seal,
                    pin,
                    lambda: private,
                    load_calibration=lambda: self.fit,
                )
                report["versions"][0]["metrics"]["B"]["uar"]["denominator"] += 1
                with self.assertRaisesRegex(ValueError, "denominators"):
                    pad.verify_report(
                        report,
                        seal,
                        pin,
                        lambda: private,
                        load_calibration=lambda: self.fit,
                    )

    def test_all_nine_transitions(self):
        from utils.experiment.preflight_pad_score import transitions

        def branch(codes):
            return dict(can=codes > 0, alarm=codes == 2)

        a, b = np.indices((3, 3))
        grid = transitions(branch(a), branch(b), np.ones_like(a, dtype=bool))
        self.assertEqual(grid["counts"], [[1, 1, 1]] * 3)
        self.assertEqual(grid["loss"], 2)
        self.assertEqual(grid["recovered_missed"], 1)
        self.assertEqual(grid["persistent_miss"], 1)
        bad = branch(b)
        bad["alarm"][0, 0] = True
        with self.assertRaises(ValueError):
            transitions(branch(a), bad, np.ones_like(a, dtype=bool))

    def test_refuse_before_truth(self):
        public, private, anchor, seal, pin = self.batches["test"]
        loader = Mock(side_effect=AssertionError)
        with self.assertRaises(ValueError):
            pad.score_pad(seal, None, loader)
        with self.assertRaises(ValueError):
            pad.seal_pad(public, anchor | dict(version="other"), self.fit, self.fit_pin)
        broken = deepcopy(seal)
        broken["rows"][0]["B"]["can"][0, 0, 0] ^= True
        for bad_pin in (pin, pad._pin(broken)):
            with self.assertRaises(ValueError):
                pad.score_pad(broken, bad_pin, loader)
        loader.assert_not_called()
        switches = private["evaluation"][::-1]
        with self.assertRaises(ValueError):
            pad.score_pad(
                seal,
                pin,
                lambda: private | dict(evaluation=switches),
                load_calibration=lambda: self.fit,
            )
        result = pad.score_pad(
            seal, pin, lambda: private, load_calibration=lambda: self.fit
        )
        self.assertIn("reference_scale", result["grouping"])
        full = next(v for v in result["versions"] if v["condition"] == "C4")
        self.assertIn("large", full["members"][0]["groups"])
        self.assertIn("neighbors", full["fixed_peak"])
        for v in result["versions"]:
            if v["condition"] not in {"C0", "C3", "C4"}:
                self.assertIsNone(v["members"][0].get("groups"))
                continue
            groups = v["members"][0]["groups"]
            self.assertEqual(
                sum(x["background"] for x in groups.values()),
                v["metrics"]["B"]["uar"]["denominator"],
            )
            if v["condition"] != "C0":
                self.assertEqual(
                    sum(x["offsets"] for x in groups.values()),
                    v["metrics"]["B"]["rec"]["denominator"],
                )
        with self.assertRaisesRegex(ValueError, "grouping"):
            pad.score_pad(seal, pin, lambda: private)
        self.assertEqual(pad._pin(seal), pin)
