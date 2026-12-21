"""P3 V01、V02。合成登记从 P0 回放，完整报警仅由原有 P2 入口生成。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml

from tests import test_input_batches as batches, test_pad_verify as pad
from utils.experiment import sor_cli
from utils.experiment.inputs import sor
from utils.experiment.inputs.build import fingerprint
from utils.experiment.predict.sor import full_alarm
from utils.io import read, save, sha


class Scope(TestCase):
    def test_plans(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "plan.yaml"
            p.write_text(
                "schema: atsr.sor.plan.v1\nmode: Verify\nadapter: volleyball_hrnet\n"
            )
            plan = read(
                pad.VerifyPAD().cli(sor_cli.inputs, "--prepare-sor", "--experiment", p)
            )
        self.assertFalse(plan["formal"] or plan["detection"])
        self.assertEqual(
            [plan["plans"][n]["versions"] for n in (*sor.TEST, *sor.VALIDATION)],
            [9, 15, 10, 10, 16, 16, 10],
        )
        for split, count, shared in [("test", 21392, 13), ("validation", 7730, 7)]:
            self.assertEqual(plan["plans"][split]["expected_records"], count)
            self.assertEqual(plan["overlap"][split]["versions"], shared)

    def test_numeric_order_invariant_under_reversal(self):
        rows = [
            dict(video=v, anchor=a, condition="C5", draw=1)
            for v, a in [(10, 100), (2, 1000), (2, 98)]
        ]
        predictions = [dict(token=n, sha256="dummy") for n in ("a", "b", "c")]
        a = sor.groups(rows, predictions, [("C5", 1)], 3)
        self.assertEqual(a, sor.groups(rows[::-1], predictions[::-1], [("C5", 1)], 3))
        self.assertEqual([m["token"] for m in a[0][0]["members"]], ["c", "b", "a"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            sor.groups(rows[:2], predictions[:2], [("C5", 1)], 3)

    def test_frame_map(self):
        alarm = np.zeros((16, 1, 17), bool)
        alarm[[0, 15], 0, 2] = True
        d = dict(
            alarm=alarm,
            peak=alarm,
            can=alarm,
            score=alarm.astype(float),
            observed=np.ones((20, 1, 17), bool),
            frames=np.arange(2, 18),
        )
        self.assertEqual(np.where(full_alarm(d))[0].tolist(), [2, 17])
        for key, value in (("frames", np.arange(1, 17)), ("can", alarm[:15])):
            with self.assertRaisesRegex(ValueError, "PAD"):
                full_alarm(dict(d, **{key: value}))


class Handoff(TestCase):
    def setUp(self):
        batch = batches.InputBatches()
        batch.setUp()
        self.addCleanup(batch.doCleanups)
        batch.as_test((100, 200))
        batch.start("C0", stage="--missing-manifests")
        clean = batch.ref
        batch.start("C4", "C5")
        report = batch.batch(["C0", "C4", "C5"], clean, batch.ref)
        f = self.f = pad.VerifyPAD()
        f.receipt = next(batch.base.rglob(fingerprint(report) + ".json"))
        f.cfg = batch.base / "pad.yaml"
        t = f.prepare("C0", "C4", "C5", schema="atsr.pad.baseline.v1", purpose="1.2")
        self.upstream = f.predict(t)
        self.config = batch.base / "sor.yaml"
        self.spec = dict(
            schema=sor.SCHEMA,
            mode="Verify",
            scope="synthetic-Verify",
            purpose="2.3C",
            split="test",
            conditions=["C5", "C4", "C0"],
            pad_run=str(self.upstream),
        )

    def prepare(self, blocked=None, **patches):
        self.config.write_text(yaml.safe_dump(dict(self.spec, **patches)))
        return self.f.cli(
            sor_cli.inputs,
            "--prepare-sor",
            "--experiment",
            self.config,
            blocked=blocked,
        )

    def predict(self, ticket, name="check", blocked=None):
        return self.f.cli(
            sor_cli.predict, "--sor", ticket, "--run-name", name, blocked=blocked
        )

    def score(self, run, blocked=None):
        return self.f.cli(
            sor_cli.score,
            "--score-sor",
            run,
            "--binding",
            run.parents[1] / "private.json",
            blocked=blocked,
        )

    def test_solo_joint_reversed_and_truth_isolation(self):
        with (
            patch(
                "utils.experiment.predict.pad_trace.detect_window",
                side_effect=AssertionError,
            ),
            patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ),
        ):
            ticket = self.prepare()
            joint = read(ticket)["groups"]
            self.assertEqual(len(joint), 7)
            self.assertTrue(all(g["expected"] == 2 for g in joint))
            for group in joint:
                self.assertEqual(set(group), {"group", "members", "expected"})
                for m in group["members"]:
                    self.assertEqual(set(m), {"position", "token", "sha256"})
            self.assertEqual(
                read(self.prepare(conditions=["C0", "C4", "C5"])), read(ticket)
            )
            one = self.prepare(conditions=["C5"], draws=[3])
            self.assertIn(read(one)["groups"][0], joint)
            private = ticket.parents[1] / "private.json"
            raw = private.read_bytes()
            private.unlink()
            run = self.predict(ticket)
            private.write_bytes(raw)
            output = read(self.score(run))
            self.assertEqual(output["actual"], 14)
            self.assertEqual(len(output["rounds"]), 7)
            self.assertIsNone(output["rounds"][0]["draw"])
            self.assertEqual(output["rounds"], read(self.score(run))["rounds"])
            self.assertEqual(
                output["rounds"][-1], read(self.score(self.predict(one)))["rounds"][0]
            )

    def test_invalid_use(self):
        for change, msg in [
            (dict(mode="Formal"), "Verify"),
            (dict(conditions=["C0"], draws=[1]), "draws"),
            (dict(draws=[True]), "draws"),
            (dict(purpose="2.1"), "conditions"),
            (dict(purpose="2.3A2"), "purpose"),
            (dict(scope="registered-Verify"), "scope"),
            (dict(conditions=["C7"]), "Incomplete"),
            (dict(conditions=["C4", "C4"]), "conditions"),
        ]:
            with self.subTest(change=change):
                self.prepare(blocked=msg, **change)

    def test_wrong_threshold_and_ablation(self):
        seal = self.upstream / "predictions_frozen.json"
        anchor = self.upstream.parents[1] / "seals" / (self.upstream.name + ".ref")
        doc = read(seal)
        doc["detector"]["parameters"]["threshold"] = 1
        save(seal, doc)
        anchor.write_text(sha(seal))
        self.prepare(blocked="detector")
        doc["detector"]["scheme"] = "A"
        save(seal, doc)
        anchor.write_text(sha(seal))
        self.prepare(blocked="complete PAD")

    def test_group_private_and_seal_damage(self):
        ticket = self.prepare()
        run = self.predict(ticket)
        path = run / "predictions.json"
        original = path.read_bytes()
        rows = read(path)
        rows[0], rows[1] = rows[1], rows[0]
        save(path, rows)
        with patch("utils.experiment.inputs.sor.source", side_effect=AssertionError):
            self.score(run, blocked="digest")
        path.write_bytes(original)
        base = ticket.parents[1]
        other = self.prepare(conditions=["C5"])
        (base / "private.json").write_bytes(
            (other.parents[1] / "private.json").read_bytes()
        )
        self.score(run, blocked="digest")

    def test_rebuild_numeric_order_even_if_anonymous_index_is_consistently_rewritten(
        self,
    ):
        ticket = self.prepare()
        base = ticket.parents[1]
        doc = read(ticket)
        g = doc["groups"][0]
        g["members"].reverse()
        for i, m in enumerate(g["members"]):
            m["position"] = i
        g["group"] = fingerprint(g["members"])
        doc["groups"].sort(key=lambda x: x["group"])
        name = fingerprint(doc)
        ticket = ticket.with_name(name + ".json")
        save(ticket, doc)
        private, reg = base / "private.json", base / "prepared.json"
        save(private, dict(read(private), public=name))
        save(reg, dict(read(reg), public=name, private_sha256=sha(private)))
        (base / "prepared.ref").write_text(sha(reg))
        self.score(self.predict(ticket), blocked="group order")

    def test_missing_member_file_substitution_and_private_read(self):
        ticket = self.prepare()
        first, second, *_ = ticket.parent.glob("*.npz")
        before = first.read_bytes()
        first.write_bytes(second.read_bytes())
        self.predict(ticket, "swapped", blocked="digest")
        first.unlink()
        self.predict(ticket, "absent", blocked="No such file")
        first.write_bytes(before)
        with patch(
            "utils.experiment.predict.sor.full_alarm",
            side_effect=lambda data: (ticket.parents[1] / "private.json").read_bytes(),
        ):
            self.predict(ticket, "forbidden", blocked="outside observable")
        self.assertFalse((ticket.parents[1] / "seals").exists())

    def test_registration_and_p0_manifest_remain_required(self):
        ticket = self.prepare()
        run = self.predict(ticket)
        binding = read(self.f.receipt)["batch"]["path"]
        Path(binding).with_suffix(".ref").unlink()
        self.score(run, blocked="No such file")

    def test_anonymous_duplicate_missing_and_out_of_order(self):
        ticket = self.prepare(conditions=["C4"], draws=[2])
        base = ticket.parents[1]
        registration = base / "prepared.json"
        for error in ("duplicate", "missing", "order"):
            doc = read(ticket)
            g = doc["groups"][0]
            members = g["members"]
            if error == "duplicate":
                members[1] = dict(members[0], position=1)
            elif error == "missing":
                members.pop()
            else:
                members.reverse()
            g["group"] = fingerprint(members)
            altered = ticket.with_name(fingerprint(doc) + ".json")
            save(altered, doc)
            save(registration, dict(read(registration), public=altered.stem))
            (base / "prepared.ref").write_text(sha(registration))
            message = "Incomplete" if error == "missing" else "Duplicate or unordered"
            self.predict(altered, error, blocked=message)

    def test_legacy_commands_are_forwarded_without_reparsing(self):
        import sys

        for name in ("inputs", "predict", "score"):
            with (
                patch.object(sys, "argv", ["atsr-" + name, "--help"]),
                patch.object(sor_cli.pad_cli, name) as old,
            ):
                getattr(sor_cli, name)()
                old.assert_called_once_with()
