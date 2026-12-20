"""V01/V02。用实际 P0 登记的合成成员走完整 PAD 三个入口。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml

from tests import test_input_batches as batches
from utils.experiment import pad_cli
from utils.experiment.inputs.build import fingerprint
from utils.io import read, save, sha


class VerifyPAD(TestCase):
    def setUp(self):
        p = batches.InputBatches()
        p.setUp()
        self.addCleanup(p.doCleanups)
        self.p = p
        p.as_test((100, 200))
        p.start("C0", "C1", "C2", stage="--missing-manifests")
        clean = p.ref
        p.start("C4", "C5", "C6")
        self.report = p.batch(["1.1"], clean, p.ref)
        self.receipt = next(p.base.rglob(fingerprint(self.report) + ".json"))
        self.cfg = p.base / "pad.yaml"

    def cli(self, func, *args, blocked=None):
        with (
            patch.object(sys, "argv", [func.__name__, *map(str, args)]),
            redirect_stdout(StringIO()) as out,
            redirect_stderr(StringIO()) as err,
        ):
            if blocked is None:
                func()
            else:
                with self.assertRaises(SystemExit) as e:
                    func()
                self.assertEqual(e.exception.code, 2)
                self.assertIn(blocked, err.getvalue())
            return Path(out.getvalue().strip())

    def prepare(self, *conditions, blocked=None, **changes):
        spec = dict(
            schema="atsr.pad.verify.v1",
            mode="Verify",
            split="test",
            scope="synthetic-Verify",
            conditions=list(conditions),
            batch_receipt=str(self.receipt),
            batch_sha256=sha(self.receipt),
        )
        spec.update(changes)
        self.cfg.write_text(yaml.safe_dump(spec))
        return self.cli(
            pad_cli.inputs, "--experiment", self.cfg, "--prepare-pad", blocked=blocked
        )

    def predict(self, ticket, name="pad", blocked=None):
        return self.cli(
            pad_cli.predict, "--pad", ticket, "--run-name", name, blocked=blocked
        )

    def score(self, run, *args, blocked=None):
        return self.cli(
            pad_cli.score,
            run,
            "--pad",
            run.parent.parent / "private.json",
            *args,
            blocked=blocked,
        )

    def test_reuse_solo_and_joint_and_rescore(self):
        with patch("numpy.random.default_rng", side_effect=AssertionError):
            solo = self.prepare("C5")
            full = self.prepare("C0", "C1", "C2", "C4", "C5", "C6")
        items = read(solo)["inputs"]
        self.assertEqual(len(items), 6)
        self.assertEqual(len(read(full)["inputs"]), 32)
        for item in items:
            self.assertIn(item, read(full)["inputs"])
            self.assertEqual(set(item), {"token", "sha256"})
            with np.load(solo.parent / (item["token"] + ".npz")) as a:
                self.assertEqual(a.files, sorted(a.files))
                self.assertEqual(
                    set(a.files),
                    {"xy", "observed", "occupied", "frames", "persons", "anchor"},
                )
                np.testing.assert_array_equal(a["persons"], np.arange(12))
                np.testing.assert_array_equal(
                    a["frames"], np.arange(-10, 10) + a["anchor"]
                )
        run = self.predict(full)
        before = {p: sha(p) for p in run.rglob("*") if p.is_file()}
        with patch(
            "utils.experiment.predict.pad_trace.detect_window",
            side_effect=AssertionError,
        ):
            first = self.score(run)
            again = self.score(run, "--rescore")
        self.assertNotEqual(first, again)
        self.assertEqual(before, {p: sha(p) for p in run.rglob("*") if p.is_file()})
        scored = read(first)
        self.assertTrue(scored["ok"])
        self.assertEqual(scored["rounds"], read(again)["rounds"])
        self.assertEqual(len(scored["rounds"]), 16)
        c0 = next(r for r in scored["rounds"] if r["condition"] == "C0")
        self.assertIsNone(c0["draw"])
        self.assertIsNone(c0["metrics"]["rec"]["value"])
        self.assertEqual(c0["metrics"]["cov"]["denominator"], 2 * 16 * 17)
        self.assertNotIn("pairs", scored)

    def test_reject_non_verify_changed_or_incomplete_inputs(self):
        self.prepare("C5", mode="Formal", blocked="Verify")
        self.prepare("C5", batch_sha256="0" * 64, blocked="digest")
        self.prepare("C5", split="validation", blocked="split")
        self.prepare("C3", blocked="condition")
        self.prepare("C5", scope="registered-Verify", blocked="validation")
        self.report["checks"]["independent_replay"] -= 1
        self.receipt = self.p.base / (fingerprint(self.report) + ".json")
        save(self.receipt, self.report)
        fail = self.prepare("C5", blocked="independent_replay")
        self.assertFalse(read(fail)["ok"])

    def test_worker_cannot_read_private_data(self):
        from concurrent.futures import ThreadPoolExecutor

        ticket = self.prepare("C0")
        private = ticket.parent.parent / "private.json"

        def forbidden(*args, **kwargs):
            with ThreadPoolExecutor(1) as pool:
                return pool.submit(private.read_bytes).result()

        with patch("utils.experiment.predict.pad_trace.detect_window", forbidden):
            failure = self.predict(ticket, blocked="outside observable")
        self.assertFalse(read(failure)["ok"])
        self.assertTrue(private.read_bytes())
        self.predict(ticket, "another")

    def test_seal_and_private_binding_checked_before_any_truth(self):
        run = self.predict(self.prepare("C5"))
        private = run.parent.parent / "private.json"
        seal = run / "predictions_frozen.json"
        a, b, *_ = sorted(run.glob("*.npz"))
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            for path, change in [
                (a, None),
                (a, b.read_bytes()),
                (b, b"damaged"),
                (seal, None),
            ]:
                old = path.read_bytes()
                if change is None:
                    path.unlink()
                else:
                    path.write_bytes(change)
                failed = self.score(run, blocked="PAD")
                self.assertFalse(read(failed)["ok"])
                path.write_bytes(old)
            for path, key in [(seal, "mode"), (private, "members")]:
                old = path.read_bytes()
                value = read(path)
                if key == "mode":
                    value[key] = "Formal"
                else:
                    value[key][0]["draw"] = 2
                save(path, value)
                self.score(run, blocked="PAD")
                path.write_bytes(old)
        self.assertTrue(read(self.score(run))["ok"])

    def test_resigned_wrong_round_and_swapped_files_are_not_a_new_seal(self):
        run = self.predict(self.prepare("C5"))
        private = run.parent.parent / "private.json"
        binding = private.with_name("prepared.json")
        entries = read(private)
        info = entries["members"][0]
        info["draw"] = 1 + info["draw"] % 3
        save(private, entries)
        save(binding, dict(read(binding), private_sha256=sha(private)))
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            self.score(run, blocked="private member")
        run = self.predict(self.prepare("C5"), "other")
        index = run / "predictions.json"
        rows = read(index)
        a, b = [run / (r["token"] + ".npz") for r in rows[-2:]]
        b.write_bytes(a.read_bytes())
        rows[-1]["sha256"] = sha(b)
        save(index, rows)
        seal = run / "predictions_frozen.json"
        save(seal, dict(read(seal), sha256=sha(index)))
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            self.score(run, blocked="digest mismatch")

    def test_changed_input_or_truth_blocks_publish(self):
        p0 = read(self.report["batch"]["path"])
        row = next(r for r in p0["inputs"] if r["condition"] == "C5")
        run = self.predict(self.prepare("C5"))
        truth = self.p.root / row["evaluation_only"]
        truth.write_bytes(b"changed")
        failure = self.score(run, blocked="digest mismatch")
        self.assertFalse(read(failure)["ok"])
        obs = self.p.root / row["observable"]
        obs.write_bytes(b"changed")
        self.prepare("C5", blocked="digest mismatch")

    def test_superseded_or_replaced_member_not_silently_accepted(self):
        from utils.experiment.inputs import acceptance

        original = acceptance.consumers

        def missing(folder, *, active):
            consumers = original(folder, active=active)
            for group in consumers.values():
                group["rows"] = [r for r in group["rows"] if r["condition"] != "C5"]
            return consumers

        with patch.object(acceptance, "consumers", missing):
            self.prepare("C5", blocked="Unregistered member")

    def test_controlled_wrists_and_skipped_window_through_all_entries(self):
        from tests.test_pad_trace import wrist

        # 独立合成批次。C0 只保留手工指定的观测，不附加扰动。
        p = self.p
        p.options["artifacts"] = str(p.base / "controlled")
        p.as_test((300, 400, 500))
        path = p.base / "sources.json"
        data = read(path)
        for i, entry in enumerate(data["roster"]["test"]):
            file = p.base / entry["file"]
            with np.load(file) as archive:
                arrays = dict(archive)
            xy = arrays["xy"]
            xy[:, :1] = wrist([1, 5, 0][i])
            if i == 2:
                xy[:, 0, 10] = 0
            arrays["observed"] = (xy != 0).any(-1)
            np.savez(file, **arrays)
            entry["sha256"] = sha(file)
        save(path, data)
        p.start("C0", stage="--missing-manifests")
        r = p.batch(["C0"], p.ref)
        self.receipt = next(p.base.rglob(fingerprint(r) + ".json"))
        run = self.predict(self.prepare("C0"))
        report = read(self.score(run))
        by_frame = {r["anchor"]: r for r in report["members"]}
        for i, frame in enumerate([300, 400, 500]):
            info = by_frame[frame]
            with np.load(run / (info["token"] + ".npz")) as pred:
                if i == 0:
                    np.testing.assert_array_equal(
                        pred["pre_score"][4:7, 0, 10], [1, 1.5, 0]
                    )
                    self.assertTrue(pred["alarm"][4, 0, 10])
                    self.assertFalse(pred["can"][5, 0, 10])
                elif i == 1:
                    self.assertAlmostEqual(pred["score"][4, 0, 10], 7 / 6)
                    self.assertFalse(pred["alarm"][4, 0, 10])
                else:
                    self.assertEqual(info["reject"], 1)
                    self.assertFalse(pred["score_valid"].any())
                    self.assertEqual(info["metrics"]["cov"]["denominator"], 16 * 16)
        cov = report["rounds"][0]["metrics"]["cov"]
        self.assertEqual((cov["numerator"], cov["denominator"]), (538, 794))
