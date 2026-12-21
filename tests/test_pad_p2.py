"""P2 V01. 同一组 P0 验证成员可独立选取，也可整批核验。"""

from unittest import TestCase
from pathlib import Path
import yaml

from tests import test_pad_verify as fixture
from utils.experiment import pad_cli
from utils.io import read


class Scope(TestCase):
    def test_experiment_union_and_members(self):
        f = fixture.VerifyPAD()
        with self.subTest("matrix"):
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as folder:
                cfg = Path(folder) / "p2.yaml"
                spec = dict(
                    schema="atsr.pad.plan.v1", mode="Verify", adapter="volleyball_hrnet"
                )
                cfg.write_text(yaml.safe_dump(spec))
                plan = read(f.cli(pad_cli.inputs, "--prepare-pad", "--experiment", cfg))
                self.assertEqual(
                    [
                        plan["plans"][key]["versions"]
                        for key in [
                            "1.2",
                            "1.3A",
                            "1.3B",
                            "1.4A",
                            "1.4B",
                            "1.4",
                            "test",
                        ]
                    ],
                    [13, 7, 13, 21, 9, 27, 28],
                )
                self.assertEqual(plan["plans"]["test"]["expected_records"], 37436)
                self.assertEqual(
                    plan["plans"]["1.3A"]["conditions"], ["C0", "C3", "C4"]
                )
                self.assertEqual(plan["p1_overlap"], 3092)
                self.assertFalse(plan["detection"])


class Baseline(TestCase):
    def setUp(self):
        from tests.test_input_batches import InputBatches
        from utils.experiment.inputs.build import fingerprint

        p = InputBatches()
        p.setUp()
        self.addCleanup(p.doCleanups)
        p.start("C0", stage="--missing-manifests")
        clean = p.ref
        p.start("C3", "C4", "C5")
        report = p.batch(["1.3A", "2.3A2"], clean, p.ref)
        f = self.f = fixture.VerifyPAD()
        f.receipt = next(p.base.rglob(fingerprint(report) + ".json"))
        f.cfg = p.base / "baseline.yaml"

    def prepare(self, *conditions, **options):
        return self.f.prepare(
            *conditions,
            schema="atsr.pad.baseline.v1",
            purpose="1.3A",
            split="validation",
            **options,
        )

    def test_c3_joint_solo_round_and_single_scoring(self):
        f = self.f
        single = self.prepare("C3")
        joint = self.prepare("C0", "C3", "C4")
        items = read(single)["inputs"]
        self.assertEqual(len(items), 3)
        self.assertTrue(all(i in read(joint)["inputs"] for i in items))
        one = self.prepare("C3", draws=[2])
        self.assertEqual(read(one)["inputs"], [items[1]])
        f.cli(
            pad_cli.predict,
            "--pad",
            joint,
            "--run-name",
            "bad",
            "--pad-scheme",
            "A",
            blocked="complete PAD",
        )
        out = f.predict(joint)
        first = read(f.score(out))
        again = read(f.score(out, "--rescore"))
        self.assertEqual(first["rounds"], again["rounds"])
        self.assertEqual(first["actual"], 7)
        self.assertEqual(first["purpose"], "1.3A")
        for r in first["rounds"]:
            if r["condition"] == "C0":
                self.assertIsNone(r["draw"])
                self.assertIsNone(r["seed"])
                self.assertEqual(set(r["reported"]), {"cov", "uar"})
            else:
                self.assertEqual(set(r["reported"]), {"cov", "rec", "prec", "uar"})
        self.prepare("C0", "C4", "C5", blocked="condition")
        f.prepare("C3", split="validation", blocked="condition")
        self.prepare("C3", draws=[1, 1], blocked="draw")

    def test_registered_offsets_and_integrity(self):
        from utils.io import save, sha
        from unittest.mock import patch

        f = self.f
        ticket = self.prepare("C3")
        root = ticket.parents[1]
        spec = read(root / "private.json")
        self.assertEqual(len(spec["offsets"]), 3)
        for row in spec["offsets"]:
            self.assertTrue(row["off_id"] and row["direction_id"])
        out = f.predict(ticket)
        info = read(f.score(out))
        self.assertEqual(info["offsets"], spec["offsets"])
        spec["offsets"][0]["direction_id"] = "0" * 64
        save(root / "private.json", spec)
        reg = read(root / "prepared.json")
        reg["private_sha256"] = sha(root / "private.json")
        save(root / "prepared.json", reg)
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            f.score(out, blocked="direction_id")

    def test_staged_restrictions_and_substitution(self):
        from utils.io import save, sha
        from unittest.mock import patch

        f = self.f
        self.prepare("C0", draws=[1], blocked="draw")
        self.prepare("C4", "C4", blocked="duplicate")
        self.prepare("C3", mode="Formal", blocked="Verify")
        f.prepare(
            "C3",
            schema="atsr.pad.baseline.v1",
            purpose="1.3B",
            scope="registered-Verify",
            blocked="restricted",
        )
        f.prepare(
            "C3",
            schema="atsr.pad.baseline.v1",
            purpose="1.3B",
            split="validation",
            blocked="purpose",
        )
        with patch("numpy.random.default_rng", side_effect=AssertionError):
            ticket = self.prepare("C3", draws=[1, 3])
            base = ticket.parents[1]
            run = f.predict(ticket)
            first, third = read(ticket)["inputs"]
            with patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ):
                private = read(base / "private.json")
                reg = read(base / "prepared.json")
                private["config"]["draws"] = [1, 2]
                save(base / "private.json", private)
                save(
                    base / "prepared.json",
                    dict(reg, private_sha256=sha(base / "private.json")),
                )
                f.score(run, blocked="draw")
                private["config"]["draws"] = [1, 3]
                save(base / "private.json", private)
                save(
                    base / "prepared.json",
                    dict(reg, private_sha256=sha(base / "private.json")),
                )
                (run / (first["token"] + ".npz")).write_bytes(
                    (run / (third["token"] + ".npz")).read_bytes()
                )
                f.score(run, blocked="digest")
