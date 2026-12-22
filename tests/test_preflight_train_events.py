"""F08。全规模合成事件、断点、验封与来源限制。"""

from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

from utils.experiment.preflight import digest
from utils.experiment import preflight_sources as sources
from utils.experiment import preflight_train_events as ev


class TrainingEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.view = sources.synthetic_view("train", "train")
        cls.run_id = "fixture-01"
        cls.recorder = ev.BatchRecorder()
        cls.receipt, cls.pin = ev.rehearse(
            cls.view, run_id=cls.run_id, stub=cls.recorder
        )

    def test_each_epoch_and_public_handoff(self):
        original = [r["member"] for r in self.view["rows"]]
        events = self.recorder.events
        self.assertEqual(len(events), 11050)
        self.assertEqual(self.receipt["planned_events"], 11050)
        header = self.receipt["header"]
        self.assertEqual(header["seed"], 1)
        self.assertEqual(header["ball_window"], [10, 30])
        self.assertEqual((header["actual_updates"], header["model_calls"]), (0, 0))
        self.assertIs(header["formal_eligible"], False)
        self.assertIs(header["execution"], False)
        self.assertEqual(header["mode"], "synthetic-Verify")
        selected = ev.verify_for_selection(self.receipt, self.pin, run_id=self.run_id)
        self.assertEqual(len(selected), 65)
        for i, state in enumerate(selected):
            segment = events[170 * i : 170 * (i + 1)]
            members = []
            for b, event in enumerate(segment):
                self.assertEqual(
                    (event["epoch"], event["batch"], event["step"]),
                    (i + 1, b + 1, 170 * i + b + 1),
                )
                self.assertEqual(len(event["members"]), 16)
                self.assertNotIn("label", event)
                members.extend(event["members"])
            self.assertCountEqual(members, original)
            row = self.receipt["boundaries"][i]
            self.assertEqual(row["batches"], [digest(e) for e in segment])
            self.assertEqual(state["state_sha256"], row["state_sha256"])
            self.assertEqual((state["epoch"], state["steps"]), (i + 1, 170 * (i + 1)))
            self.assertEqual(
                set(state), {"epoch", "steps", "buffers", "model", "state_sha256"}
            )
        first = list(original)
        random.Random(1).shuffle(first)
        self.assertEqual(first, [m for e in events[:170] for m in e["members"]])
        self.assertEqual(
            len({r["order_sha256"] for r in self.receipt["boundaries"]}), 65
        )

    def test_interrupt_and_restore_all_events(self):
        state = random.getstate()
        recorder = ev.BatchRecorder(interrupt_after=851)
        with self.assertRaises(ev.Interrupted) as fault:
            ev.rehearse(self.view, run_id=self.run_id, stub=recorder)
        saved = fault.exception
        self.assertEqual(saved.receipt["committed_epoch"], 5)
        self.assertEqual(saved.receipt["planned_events"], 850)
        self.assertEqual(saved.receipt["boundaries"], self.receipt["boundaries"][:5])
        # JSON 往返清除对象别名，恢复使用另行持有的摘要。
        prefix = json.loads(json.dumps(saved.receipt))
        with self.assertRaisesRegex(ValueError, "65 complete"):
            ev.verify_for_selection(prefix, saved.pin, run_id=self.run_id)
        resumed = ev.BatchRecorder()
        out = ev.rehearse(
            self.view,
            run_id=self.run_id,
            stub=resumed,
            resume=prefix,
            resume_pin=saved.pin,
        )
        self.assertEqual(out, (self.receipt, self.pin))
        self.assertEqual(len(resumed.events), 10200)
        self.assertEqual(recorder.events[-1], resumed.events[0])
        self.assertEqual(recorder.events[:-1] + resumed.events, self.recorder.events)
        self.assertEqual(prefix, saved.receipt)
        self.assertEqual(random.getstate(), state)

    def test_prior_boundary_only(self):
        for pos in (1, 170, 340):
            with self.subTest(pos=pos), self.assertRaises(ev.Interrupted) as fault:
                ev.rehearse(
                    self.view,
                    run_id=self.run_id,
                    stub=ev.BatchRecorder(interrupt_after=pos),
                )
            exc = fault.exception
            if pos <= 170:
                self.assertIsNone(exc.receipt)
                self.assertIsNone(exc.pin)
            else:
                self.assertEqual(exc.receipt["committed_epoch"], 1)
                self.assertEqual(
                    exc.receipt["boundaries"], self.receipt["boundaries"][:1]
                )

    def test_reject_incomplete_and_forged_boundaries_before_next_event(self):
        start, pin = ev.rehearse(
            self.view, run_id=self.run_id, stub=ev.BatchRecorder(), through=2
        )

        def denied(receipt, external_pin, run=self.run_id):
            recorder = ev.BatchRecorder()
            with self.assertRaises(ValueError):
                ev.rehearse(
                    self.view,
                    run_id=run,
                    stub=recorder,
                    through=3,
                    resume=receipt,
                    resume_pin=external_pin,
                )
            self.assertFalse(recorder.events)

        denied(start, None)
        denied(None, pin)
        denied(start, "0" * 64)
        denied(start, pin, "different-run")
        for field in (
            "sampler",
            "rng",
            "loader",
            "optimizer",
            "scheduler",
            "model",
            "buffers",
            "previous",
            "state_sha256",
        ):
            with self.subTest(missing=field):
                changed = deepcopy(start)
                del changed["boundaries"][1][field]
                denied(changed, digest(changed))
        for field in (
            "backend",
            "precision",
            "device",
            "protocol",
            "members_sha256",
            "inputs_sha256",
            "mode",
            "formal_eligible",
        ):
            with self.subTest(header=field):
                changed = deepcopy(start)
                changed["header"][field] = "other"
                denied(changed, digest(changed))
        for kind in ("tail", "replaced", "extra", "order", "stale-pointer"):
            changed = deepcopy(start)
            last = changed["boundaries"][-1]
            if kind == "tail":
                last["batches"].pop()
            elif kind == "replaced":
                last["batches"][0] = last["batches"][1]
            elif kind == "extra":
                changed["historical"] = True
            elif kind == "order":
                changed["boundaries"].reverse()
            else:
                changed["latest_sha256"] = changed["boundaries"][0]["state_sha256"]
            with self.subTest(kind=kind):
                denied(changed, digest(changed))
        good, _ = ev.rehearse(
            self.view,
            run_id=self.run_id,
            stub=ev.BatchRecorder(),
            through=3,
            resume=start,
            resume_pin=pin,
        )
        self.assertEqual(good["boundaries"], self.receipt["boundaries"][:3])

    def test_forbidden_views_and_nonrecorders(self):
        for patch_row in (
            {"ball": None},
            {"xy": None},
            {"label": True},
            {"repair": True},
            {"perturb": True},
        ):
            rows = list(self.view["rows"])
            rows[0] = rows[0] | patch_row
            stub = ev.BatchRecorder()
            with self.subTest(field=list(patch_row)), self.assertRaises(ValueError):
                ev.rehearse(
                    self.view | {"rows": rows}, run_id=self.run_id, stub=stub, through=1
                )
            self.assertFalse(stub.events)
        for change in (
            {"split": "test"},
            {"role": "predict"},
            {"mode": "Formal"},
            {"formal_eligible": True},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ev.rehearse(
                    self.view | change,
                    run_id=self.run_id,
                    stub=ev.BatchRecorder(),
                    through=1,
                )
        for target in (True, 0, 66):
            with self.assertRaises(ValueError):
                ev.rehearse(
                    self.view,
                    run_id=self.run_id,
                    stub=ev.BatchRecorder(),
                    through=target,
                )
        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            ev.rehearse(
                self.view,
                run_id=self.run_id,
                stub=lambda: self.fail("unexpected callback"),
            )

    def test_static_only_and_handoff_without_training_view(self):
        read = Path.read_bytes
        allowed = {
            "uv.lock",
            "utils/experiment/preflight.py",
            "utils/experiment/preflight_volleyball.py",
            "utils/experiment/preflight_sources.py",
            "utils/experiment/preflight_source_volleyball.py",
            "utils/experiment/preflight_train_events.py",
            "atsr/resources/volleyball/effective_train_mps.yaml",
        }

        def checked(path):
            self.assertIn(str(path.relative_to(ev.ROOT)), allowed)
            return read(path)

        with (
            patch.object(Path, "read_bytes", checked),
            patch.object(Path, "mkdir", side_effect=AssertionError),
            patch.object(Path, "write_bytes", side_effect=AssertionError),
            patch("builtins.open", side_effect=AssertionError),
            patch.dict(
                sys.modules, {"torch": None, "mpgcn": None, "atsr.pipeline": None}
            ),
            patch.object(sources, "synthetic_view", side_effect=AssertionError),
            patch.object(sources, "synthetic_private", side_effect=AssertionError),
        ):
            before = random.getstate()
            probe = ev.BatchRecorder()
            ev.rehearse(self.view, run_id=self.run_id, stub=probe, through=1)
            self.assertEqual(probe.events, self.recorder.events[:170])
            with patch.object(ev, "verify_view", side_effect=AssertionError):
                states = ev.verify_for_selection(
                    self.receipt, self.pin, run_id=self.run_id
                )
            self.assertEqual(len(states), 65)
            self.assertEqual(before, random.getstate())

    def test_reject_unchecked_selection(self):
        with self.assertRaises(ValueError):
            ev.verify_for_selection(self.receipt, "0" * 64, run_id=self.run_id)
        with self.assertRaises(ValueError):
            ev.verify_for_selection(self.receipt, self.pin, run_id="different-run")
        bad = deepcopy(self.receipt)
        bad["boundaries"][0]["model"] = "historical"
        with self.assertRaisesRegex(ValueError, "Epoch 1"):
            ev.verify_for_selection(bad, digest(bad), run_id=self.run_id)
