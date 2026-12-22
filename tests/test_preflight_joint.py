"""F14。同一批次只建立一次内存证据，所有回放禁止重新封存及推理。"""

from contextlib import ExitStack
import json
import sys
import unittest
from unittest.mock import patch

from utils.experiment import preflight_joint as f
from utils.experiment.preflight import digest


def denied(*args, **kwargs):
    raise AssertionError("Unexpected producer, clock or inference during replay")


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        events = []
        register = f.presentation.register_presentation
        prepare = f.pad.prepare_pad

        def rules():
            events.append("registration")
            return register()

        def windows(split, **kwargs):
            events.append(split)
            return prepare(split, **kwargs)

        with (
            patch.dict(sys.modules, {"torch": None, "mpgcn": None}),
            patch.object(f.presentation, "register_presentation", rules),
            patch.object(f.pad, "prepare_pad", windows),
        ):
            cls.a, cls.pins = f.build_joint()
        cls.events = events

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for module, names in (
            (f, "synthetic_view build_joint"),
            (f.pad, "prepare_pad seal_pad"),
            (f.pad.fit, "seal_calibration"),
            (f.sor, "seal_sor"),
            (f.features, "seal_features"),
            (f.train, "rehearse"),
            (f.selection, "seal_validation"),
            (
                f.recognition,
                "run_piece RecognitionStub seal_recognition prepare_recognition",
            ),
            (f.scoring, "score_recognition"),
            (f.timing, "simulate_timing"),
            (f.timing.timing_events, "simulate capture"),
        ):
            for name in names.split():
                stack.enter_context(patch.object(module, name, denied))

    def test_same_batch(self):
        self.assertEqual(self.events[:3], ["registration", "validation", "test"])
        report = f.replay_joint(self.a, self.pins)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["root"], self.pins["root"])
        self.assertEqual(report["stops"], {"training": True, "formal": True})
        self.assertEqual(report["verified"], [f"F{i:02d}" for i in range(1, 14)])
        for key in ("execution", "formal_eligible", "measured"):
            self.assertIs(report[key], False)
        self.assertIsNone(report["resources"]["peak_memory_bytes"])
        self.assertEqual(report["resources"]["full_run_reserve_gib"], 150)
        self.assertEqual(
            report["counts"],
            dict(
                validation_groups=10,
                test_groups=43,
                validation_inputs=7730,
                test_inputs=57491,
                validation_windows=10,
                test_windows=43,
                training_batches=11050,
                actual_updates=0,
                validation_batches=3185,
                validation_records=50245,
                selected_epoch=3,
                prediction_pieces=99,
                prediction_records=132363,
                actual_records=99,
                symbolic_records=132264,
                interval_pieces=48,
                intervals=12,
                resamples=10000,
                figures=17,
                tables=20,
                timing_batches=252,
                timing_windows=1008,
            ),
        )

    def test_faults(self):
        result = f.check_faults(self.a, self.pins)
        self.assertTrue(result["restored"])
        self.assertEqual(result["root"], self.pins["root"])
        cases = result["cases"]
        self.assertEqual(
            set(cases),
            {
                "wrong_version",
                "wrong_member",
                "partial",
                "damaged_source",
                "unauthorized",
            },
        )
        self.assertEqual(cases["partial"]["unaffected"], ["intervals", "F13"])
        for row in cases.values():
            self.assertTrue(row["blocked"] and row["restored"] and row["reason"])
            self.assertEqual(len(row["restored_pin"]), 64)

    def test_missing_and_extra_receipts_before_scoring(self):
        with patch.object(f.selection, "review", denied):
            for k in self.a:
                broken = dict(self.a)
                del broken[k]
                with self.subTest(k=k), self.assertRaisesRegex(ValueError, k):
                    f.replay_joint(broken, self.pins)
            for wrong in (dict(self.a, approved=True), dict(self.a, timing=None)):
                with self.assertRaises(ValueError):
                    f.replay_joint(wrong, self.pins)

    def test_reject_bad_bindings(self):
        with self.assertRaisesRegex(ValueError, "external pins"):
            f.replay_joint(self.a, dict(self.pins, scoring=digest("other")))
        with self.assertRaisesRegex(ValueError, "version or purpose"):
            f.replay_joint(
                dict(self.a, meta=dict(self.a["meta"], execution=True)), self.pins
            )
        with self.assertRaisesRegex(ValueError, "damaged series"):
            f.replay_joint(
                dict(self.a, series=dict(self.a["series"], epochs=[])), self.pins
            )
        damaged = dict(self.a["recognition"]["pieces"])
        damaged.pop("AT-SR:C13:1")
        partial = dict(self.a["recognition"], pieces=damaged)
        with self.assertRaisesRegex(ValueError, "missing or extra prediction"):
            f.replay_joint(dict(self.a, recognition=partial), self.pins)

    def test_declared_sources_cannot_be_replaced_or_recomputed(self):
        src = self.a["test_private"]
        truth = list(src["evaluation"])
        truth[0] = truth[1]
        damaged = dict(src, evaluation=truth)
        with patch.object(f.selection, "review", denied):
            with self.assertRaisesRegex(ValueError, "F03"):
                f.replay_joint(dict(self.a, test_private=damaged), self.pins)
            with self.assertRaisesRegex(ValueError, "timing"):
                f.replay_joint(
                    dict(self.a, timing=dict(self.a["timing"], measured=True)),
                    self.pins,
                )
            with self.assertRaisesRegex(ValueError, "scoring"):
                f.replay_joint(
                    dict(self.a, scoring=dict(self.a["scoring"], intervals=[])),
                    self.pins,
                )
            with self.assertRaisesRegex(ValueError, "F14"):
                f.replay_joint(dict(self.a, validation_private={}), self.pins)

    def test_ticket_and_predictions_are_independently_checked(self):
        key = "AT-SR:C5:1"
        ticket = self.a["ticket"]
        cases = dict(ticket["cases"])
        cases[key] = []
        r = self.a["recognition"]
        pieces = dict(r["pieces"])
        scores = pieces[key]["scores"].copy()
        scores[0, 0] += 20
        pieces[key] = dict(pieces[key], scores=scores)
        with patch.object(f.selection, "review", denied):
            with self.assertRaisesRegex(ValueError, "ticket"):
                f.replay_joint(
                    dict(self.a, ticket=dict(ticket, cases=cases)), self.pins
                )
            with self.assertRaisesRegex(ValueError, key):
                f.replay_joint(
                    dict(self.a, recognition=dict(r, pieces=pieces)), self.pins
                )


class Stops(unittest.TestCase):
    def test_forbidden_size(self):
        for n in (True, False, 0, 4, 1.0, "1"):
            with self.assertRaises(ValueError):
                f.build_joint(n)

    def test_accidental_fallthrough_fails(self):
        with patch.object(f.faults.ofmr_cli, "predict", lambda: None):
            with self.assertRaisesRegex(ValueError, "Execution stop missing"):
                f.faults.stops()
