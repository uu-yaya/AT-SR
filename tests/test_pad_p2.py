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
            f.score(out, blocked="digest")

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
                f.score(run, blocked="digest")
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

    def test_purpose_cannot_change_after_seal_even_when_both_allow_c3(self):
        from unittest.mock import patch
        from utils.io import save, sha
        from tests.test_input_batches import InputBatches
        from utils.experiment.inputs.build import fingerprint

        p = InputBatches()
        p.setUp()
        self.addCleanup(p.doCleanups)
        p.as_test((100,))
        p.start("C3", "C4", "C5")
        batch = p.batch(["C3", "C4", "C5"], p.ref)
        f = self.f
        f.receipt = next(p.base.rglob(fingerprint(batch) + ".json"))

        def select(use):
            return f.prepare("C3", schema="atsr.pad.baseline.v1", purpose=use)

        ticket = select("1.2")
        other = select("1.3B")
        self.assertEqual(read(ticket), read(other))
        self.assertEqual(read(f.score(f.predict(other)))["purpose"], "1.3B")
        base = ticket.parents[1]
        run = f.predict(ticket)
        self.assertEqual(read(f.score(run))["purpose"], "1.2")
        private = base / "private.json"
        doc = read(private)
        doc["config"]["purpose"] = "1.3B"
        save(private, doc)
        save(
            base / "prepared.json",
            dict(read(base / "prepared.json"), private_sha256=sha(private)),
        )
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            f.score(run, blocked="digest")

    def test_relabel_public_before_prediction_and_late_damage_before_truth(self):
        from utils.io import save
        from utils.experiment.inputs.build import fingerprint
        from unittest.mock import patch

        ticket = self.prepare("C3")
        changed = read(ticket)
        changed["inputs"][-1], changed["inputs"][0] = (
            changed["inputs"][0],
            changed["inputs"][-1],
        )
        wrong = ticket.with_name(fingerprint(changed) + ".json")
        save(wrong, changed)
        with patch("utils.experiment.predict.pad.one", side_effect=AssertionError):
            self.f.predict(wrong, "replaced", blocked="registration")
        self.assertFalse((ticket.parents[1] / "seals/replaced.ref").exists())
        run = self.f.predict(ticket)
        path = run / (read(ticket)["inputs"][-1]["token"] + ".npz")
        path.write_bytes(b"damaged")
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            self.f.score(run, blocked="digest")

    def test_selected_sparse_json_must_match_at_preparation_and_scoring(self):
        from utils.io import save
        from unittest.mock import patch

        f = self.f
        root = Path(read(f.receipt)["batch"]["path"]).parents[2] / "Verify"
        ticket = self.prepare("C3", draws=[1])
        run = f.predict(ticket)
        row = read(ticket.parents[1] / "private.json")["offsets"][0]
        for kind, folder in [
            ("off_id", "offsets/manifests"),
            ("direction_id", "directions/records"),
        ]:
            path = root / folder / (row[kind] + ".json")
            old = path.read_bytes()
            change = read(path)
            points = change["points"]
            points[0], points[1] = points[1], points[0]
            replacements: tuple[dict | None, ...] = (None, {}, change)
            for replacement in replacements:
                with self.subTest(kind=kind, empty=not replacement):
                    try:
                        if replacement is None:
                            path.unlink()
                        else:
                            save(path, replacement)
                        with patch(
                            "utils.experiment.scoring.pad.truth_arrays",
                            side_effect=AssertionError,
                        ):
                            self.prepare("C3", draws=[1], blocked=kind)
                            f.score(run, blocked=kind)
                        self.prepare("C3", draws=[2])
                    finally:
                        path.write_bytes(old)
        self.assertTrue(read(f.score(run, "--rescore"))["ok"])
