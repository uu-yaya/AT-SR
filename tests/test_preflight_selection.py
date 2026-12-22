"""F09。F02 和 F08 的完整合成接续、封存先后次序及下游隔离。"""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from utils.experiment import preflight_selection as sel
from utils.experiment import preflight_sources as sources
from utils.experiment.preflight import digest
from utils.experiment.preflight_train_events import BatchRecorder, rehearse


class ValidationSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_id = "fixture-01"
        cls.training = rehearse(
            sources.synthetic_view("train", "train"),
            run_id=cls.run_id,
            stub=BatchRecorder(),
        )
        cls.view = sources.synthetic_view("validate", "validation")
        cls.calls = []
        with (
            patch.object(sources, "synthetic_private", side_effect=AssertionError),
            patch.object(sources, "score", side_effect=AssertionError),
            patch.dict(sys.modules, {"torch": None, "mpgcn": None}),
        ):
            cls.validation = sel.seal_validation(
                cls.view, *cls.training, run_id=cls.run_id, stub=sel.ValidationStub()
            )

        def labels(split):
            cls.calls.append(split)
            return sources.synthetic_private(split)

        cls.report, cls.pin = sel.select(
            *cls.validation, *cls.training, run_id=cls.run_id, load_private=labels
        )

    def test_65_seals_and_tail(self):
        members = [r["member"] for r in self.view["rows"]]
        series, pin = self.validation
        self.assertEqual(self.calls, ["validation"])
        self.assertEqual(digest(series), pin)
        self.assertEqual(len(series["epochs"]), 65)
        for i, row in enumerate(series["epochs"]):
            self.assertEqual(row["state"]["epoch"], i + 1)
            self.assertEqual(
                row["state"]["model"], self.training[0]["boundaries"][i]["model"]
            )
            self.assertEqual(
                row["state"]["buffers"], self.training[0]["boundaries"][i]["buffers"]
            )
            self.assertEqual([b["size"] for b in row["batches"]], [16] * 48 + [5])
            self.assertEqual(
                [b["start"] for b in row["batches"]], list(range(0, 773, 16))
            )
            predictions = row["seal"]["predictions"]
            self.assertEqual([p["member"] for p in predictions], members)
            self.assertTrue(
                all(
                    set(p) == {"member", "scores"} and len(p["scores"]) == 8
                    for p in predictions
                )
            )
            self.assertEqual(digest(row["seal"]), row["seal_sha256"])
            for j, batch in enumerate(row["batches"]):
                self.assertEqual(
                    batch["sha256"], digest(predictions[j * 16 : (j + 1) * 16])
                )
        self.assertEqual(
            (self.report["validation_events"], self.report["validation_batches"]),
            (50245, 3185),
        )

    def test_integer_counts_first_tie_and_distinct_tail_weight(self):
        labels = sources.synthetic_private("validation")
        net = []
        for i, row in enumerate(self.validation[0]["epochs"]):
            values = [p["scores"] for p in row["seal"]["predictions"]]
            matches = [
                s.index(max(s)) == y["label"]
                for s, y in zip(values, labels, strict=True)
            ]
            net.append(sum(matches))
            self.assertEqual(self.report["ledger"][i]["correct"], sum(matches))
            self.assertEqual(
                self.report["ledger"][i]["batch_correct"],
                [sum(matches[j : j + 16]) for j in range(0, 773, 16)],
            )
        self.assertEqual(net[:8], [169, 24, 170, 24, 169, 25, 168, 24])
        self.assertEqual(self.report["ties"], [3, 11, 19, 27, 35, 43, 51, 59])
        self.assertEqual(self.report["epoch"], net.index(max(net)) + 1)
        # 如果每批等权，会错误选第 7 轮。以 80 为分母，整批权数 5，尾批 16。
        wrong = [
            sum(row["batch_correct"][:-1]) * 5 + row["batch_correct"][-1] * 16
            for row in self.report["ledger"]
        ]
        self.assertEqual(wrong.index(max(wrong)) + 1, 7)
        self.assertEqual(self.report["reloaded_members"], 773)
        chosen = self.training[0]["boundaries"][2]
        for key in ("state_sha256", "epoch", "steps", "model", "buffers"):
            self.assertEqual(self.report["identity"][key], chosen[key])

    def test_reject_changed_seals_before_any_label_callback(self):
        series, pin = self.validation

        def denied(bad, external):
            with self.assertRaises(ValueError):
                sel.select(
                    bad,
                    external,
                    *self.training,
                    run_id=self.run_id,
                    load_private=lambda s: self.fail("premature labels"),
                )

        denied(series, "0" * 64)
        denied(
            series | {"epochs": series["epochs"][:-1]},
            digest(series | {"epochs": series["epochs"][:-1]}),
        )
        for fault in (
            "tail",
            "label",
            "test",
            "member",
            "score",
            "different-state",
            "batch",
        ):
            with self.subTest(fault=fault):
                idx = 64 if fault == "tail" else 0
                rows = series["epochs"][:]
                row = rows[idx] = deepcopy(rows[idx])
                preds = row["seal"]["predictions"]
                if fault == "tail":
                    del preds[-5:]
                    row["batches"].pop()
                elif fault == "label":
                    preds[0]["label"] = 0
                elif fault == "test":
                    row["seal"]["split"] = "test"
                elif fault == "member":
                    preds[0]["member"] = preds[1]["member"]
                elif fault == "score":
                    preds[0]["scores"][1] += 0.125
                    row["batches"][0]["sha256"] = digest(preds[:16])
                elif fault == "batch":
                    row["batches"][-1]["size"] = 16
                else:
                    row["state"] = rows[1]["state"]
                row["seal_sha256"] = digest(row["seal"])
                changed = series | {"epochs": rows}
                denied(changed, digest(changed))
        self.assertEqual(digest(series), pin)

    def test_bad_labels_and_reload_change(self):
        labels = sources.synthetic_private("validation")
        labels[0]["label"] = (labels[0]["label"] + 1) % 8
        with self.assertRaisesRegex(ValueError, "label"):
            sel.select(
                *self.validation,
                *self.training,
                run_id=self.run_id,
                load_private=lambda _: labels,
            )
        training = deepcopy(self.training[0])

        def replace_buffer(split):
            training["boundaries"][2]["buffers"] = "0" * 64
            return sources.synthetic_private(split)

        with self.assertRaisesRegex(ValueError, "changed during selection"):
            sel.select(
                *self.validation,
                training,
                self.training[1],
                run_id=self.run_id,
                load_private=replace_buffer,
            )

    def test_bad_view_or_wrong_run(self):
        with self.assertRaisesRegex(ValueError, "Wrong run"):
            sel.seal_validation(
                self.view, *self.training, run_id="other", stub=sel.ValidationStub()
            )
        for change in (
            {"split": "test"},
            {"role": "predict"},
            {"labels": []},
            {"mode": "Formal"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                sel.seal_validation(
                    self.view | change,
                    *self.training,
                    run_id=self.run_id,
                    stub=sel.ValidationStub(),
                )
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                sel.seal_validation(
                    self.view, *self.training, run_id=self.run_id, stub=object()
                )
            with self.assertRaises(ValueError):
                sel.verify_identity(None, None, run_id=self.run_id, purpose="Formal")

    def test_review_and_reject_later_tie(self):
        out = sel.review(
            self.report, self.pin, *self.validation, *self.training, run_id=self.run_id
        )
        self.assertEqual(out, (self.report["identity"], self.report["identity_sha256"]))
        changed = self.report | {"epoch": 11}
        with self.assertRaisesRegex(ValueError, "chosen state"):
            sel.review(
                changed,
                digest(changed),
                *self.validation,
                *self.training,
                run_id=self.run_id,
            )

    def test_prediction_role_only_needs_pinned_identity(self):
        identity = self.report["identity"]
        pin = self.report["identity_sha256"]
        with (
            patch.object(sources, "score", side_effect=AssertionError),
            patch.object(sources, "synthetic_private", side_effect=AssertionError),
            patch.object(sel, "verify_for_selection", side_effect=AssertionError),
            patch.object(sel, "ordered_members", side_effect=AssertionError),
            patch.dict(sys.modules, {"torch": None, "mpgcn": None}),
        ):
            checked = sel.verify_identity(identity, pin, run_id=self.run_id)
            self.assertIsNot(checked, identity)
            self.assertIs(checked["formal_eligible"], False)
            self.assertIs(checked["execution"], False)
            self.assertEqual(checked["mode"], "synthetic-Verify")
            with self.assertRaises(ValueError):
                sel.verify_identity(identity, pin, run_id="different")
            with self.assertRaises(ValueError):
                sel.verify_identity(identity, None, run_id=self.run_id)
            for change in (
                {"origin": "historical"},
                {"mode": "Formal"},
                {"formal_eligible": True},
                {"model": "0" * 64},
                {"buffers": "0" * 64},
                {"state_sha256": "1" * 64},
                {"epoch": 11, "steps": 1870},
                {"model": "mpgcn_epoch50"},
            ):
                bad = identity | change
                with self.subTest(change=change), self.assertRaises(ValueError):
                    sel.verify_identity(bad, digest(bad), run_id=self.run_id)
