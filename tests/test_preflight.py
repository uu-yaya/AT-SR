"""F01 只读计划和禁行。无模型、无数据、无运行目录。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from utils.experiment import ofmr_cli, train_preflight
from utils.experiment.preflight import plan, digest
from utils.experiment.preflight_volleyball import ROOT, PINS

ENTRY = (ofmr_cli.inputs, ofmr_cli.predict, ofmr_cli.score, train_preflight.main)


class Preflight(unittest.TestCase):
    def test_reads_only_static_files(self):
        read = Path.read_bytes
        static = {
            *PINS,
            "uv.lock",
            "utils/experiment/preflight.py",
            "utils/experiment/preflight_volleyball.py",
        }

        def checked(path):
            self.assertIn(str(path.relative_to(ROOT)), static)
            return read(path)

        for i, invoke in enumerate(ENTRY):
            with (
                patch.object(sys, "argv", ["entry", "--preflight-plan"]),
                patch.object(Path, "read_bytes", checked),
                patch.object(Path, "mkdir", side_effect=AssertionError),
                patch.object(Path, "write_bytes", side_effect=AssertionError),
                patch("builtins.open", side_effect=AssertionError),
                patch.dict(
                    sys.modules, {"torch": None, "filelock": None, "mpgcn": None}
                ),
                redirect_stdout(StringIO()) as out,
            ):
                invoke()
                report = json.loads(out.getvalue())
                self.assertFalse(report["execution"])
                self.assertTrue(report["selected"])
                work = report["workload"]
                self.assertEqual(work["training"]["updates"], 11050)
                self.assertEqual(work["training"]["validation_scores"], 50245)
                if i == 3:
                    self.assertFalse(any("test" in k for k in report["tasks"]))
                    self.assertEqual(work["predictions"], 0)
                else:
                    self.assertEqual(work["input_groups"], dict(test=43, validation=10))
                    self.assertEqual(work["input_records"]["test"], 57491)
                    self.assertEqual(work["prediction_records"], 132363)
                    self.assertEqual(work["budget"]["score_bytes"], 132363 * 32)

    def test_stop_before_dispatch(self):
        for invoke in ENTRY:
            for args in (
                ["--formal"],
                ["--train"],
                ["--mode=Formal"],
                ["--preflight-plan", "--formal"],
            ):
                with (
                    patch.object(sys, "argv", ["entry", *args]),
                    patch.object(Path, "open", side_effect=AssertionError),
                    patch.object(Path, "mkdir", side_effect=AssertionError),
                    patch("builtins.open", side_effect=AssertionError),
                    patch.dict(
                        sys.modules, {"torch": None, "filelock": None, "mpgcn": None}
                    ),
                    self.assertRaises(SystemExit) as error,
                    redirect_stderr(StringIO()),
                ):
                    invoke()
                self.assertEqual(error.exception.code, 2)
        with (
            patch.object(sys, "argv", ["entry", "--prepare-pad"]),
            patch.object(ofmr_cli.sor_cli, "inputs") as legacy,
        ):
            ofmr_cli.inputs()
            legacy.assert_called_once()

    def test_scope(self):
        for scope, count in [(["4.4"], 72), (["4.5"], 43), (["4.5", "4.4", "4.5"], 99)]:
            self.assertEqual(plan("predict", scope)["workload"]["predictions"], count)
        local = plan(
            "score", ["1.1", "1.2", "1.3", "1.4", "2.1", "2.2", "2.3", "3.1", "3.2"]
        )
        self.assertEqual(local["workload"]["input_groups"]["test"], 40)
        self.assertIsNone(local["workload"]["training"])
        self.assertEqual(
            plan("inputs", ["C14-validation"])["workload"]["input_records"][
                "validation"
            ],
            2319,
        )
        for scope in ([], ["C15"], ["4.5", "unknown"]):
            with self.assertRaises(ValueError):
                plan("inputs", scope)

    def test_partial_damage_and_restoration(self):
        scope = ["calibration"]
        before = plan("predict", scope)
        inventory = {}
        for key in before["tasks"]:
            current = plan("predict", scope, inventory)["tasks"][key]
            inventory[key] = dict(
                mode="synthetic-Verify",
                identity=current["identity"],
                complete=True,
                expected_sha256=digest(key),
                observed_sha256=digest(key),
            )
        clean = plan("predict", scope, inventory)
        self.assertEqual(clean["restart_at"], [])
        self.assertFalse(clean["formal_eligible"])
        key = "pose/train"
        for change, status in [
            (dict(mode="Verify"), "ineligible"),
            (dict(mode="historical"), "ineligible"),
            (dict(identity=digest("old")), "wrong_version"),
            (dict(observed_sha256=None), "declared_missing"),
            (dict(observed_sha256=digest("swapped")), "damaged"),
        ]:
            damaged = plan("predict", scope, inventory | {key: inventory[key] | change})
            self.assertEqual(damaged["restart_at"], [key])
            self.assertEqual(damaged["tasks"][key]["status"], status)
            self.assertIn("calibration", damaged["tasks"][key]["invalidates"])
            self.assertNotEqual(damaged["tasks"]["calibration"]["status"], "reusable")
        self.assertEqual(plan("predict", scope, inventory), clean)
