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
                ["--mode", "Formal"],
                ["--mode=train"],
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
        for scope in ([], ["C15"], ["4.5", "unknown"]):
            with self.assertRaises(ValueError):
                plan("inputs", scope)

    def test_check_is_never_a_quantitative_score(self):
        for requests, quantitative in [
            (["C14-validation"], 0),
            (["all", "C14-validation"], 10),
        ]:
            result = plan("score", requests)
            tasks = result["tasks"]
            summary = result["workload"]
            self.assertEqual(summary["input_groups"]["validation"], quantitative)
            self.assertEqual(summary["input_records"]["validation"], quantitative * 773)
            check = summary["special"]["C14-validation"]
            self.assertEqual(
                (check["groups"], check["records"], check["quantitative_versions"]),
                (3, 2319, 0),
            )
            self.assertEqual(len(check["pieces"]), 3)
            self.assertNotIn("score/C14-validation", tasks)
            self.assertNotIn("C14-validation", summary["references"])
            self.assertIn("check/C14-validation", result["selected"])
            self.assertTrue(tasks["check/C14-validation"]["special"])
            for piece in check["pieces"]:
                self.assertEqual(tasks[piece]["invalidates"], ["check/C14-validation"])
                self.assertTrue(tasks[piece]["special"])
            if quantitative:
                self.assertIn("inputs/test/C14/1", summary["references"]["3.2"])
                self.assertEqual(summary["input_groups"]["test"], 43)
            else:
                self.assertNotIn("calibration", tasks)
                self.assertNotIn("pose/train", tasks)

    def test_impact_follows_the_method(self):
        tasks = plan("predict", ["4.4", "4.5"])["tasks"]
        predictions = {k: v for k, v in tasks.items() if k.startswith("recognition/")}
        impacted = tasks["calibration"]["invalidates"]
        self.assertEqual(len(predictions), 99)
        for name, prediction in predictions.items():
            method = prediction["method"]
            self.assertEqual(
                name in impacted,
                method not in {"Clean-Ref", "Unrepaired", "Mask-Only", "Miss-Only"},
                name,
            )
            self.assertIn("selected-model", prediction["depends"])

        def chain(method, condition):
            key = "recognition/" + method + "/inputs/test/" + condition + "/1"
            return {
                k.split("/")[0]
                for k, v in tasks.items()
                if key in v["invalidates"] and v["role"] == "predict"
            }

        self.assertEqual(chain("Miss-Only", "C5"), {"fill-Xin", "RMFM"})
        self.assertEqual(chain("Mask-Only", "C1"), {"RMFM"})
        self.assertEqual(
            chain("AT-SR", "C5"), {"calibration", "PAD", "SOR", "OFMR", "RMFM"}
        )
        self.assertEqual(
            chain("w/o OFMR", "C5"),
            {"calibration", "PAD", "SOR", "input-endpoints", "RMFM"},
        )
        self.assertEqual(
            chain("w/o RMFM", "C14"), {"calibration", "PAD", "SOR", "OFMR"}
        )
        for method in ("w/o SCG", "w/o ITRC", "Naive-Rep"):
            self.assertEqual(
                chain(method, "C5"), {"calibration", "PAD", "variant", "OFMR", "RMFM"}
            )
        self.assertNotIn(
            "recognition/Miss-Only/inputs/test/C5/1",
            tasks["SOR/inputs/test/C5/1"]["invalidates"],
        )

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

    def test_inventory_has_no_origin_or_approval_overrides(self):
        request = ["calibration"]
        key = "pose/train"
        item = dict(
            mode="synthetic-Verify",
            identity=plan("predict", request)["tasks"][key]["identity"],
            complete=True,
            expected_sha256=digest(key),
            observed_sha256=digest(key),
        )
        for extra in (
            {"origin": "historical"},
            {"scope": "real"},
            {"formal_eligible": True},
            {"source": {"mode": "Verify"}},
            {"authorization": "approved"},
        ):
            with self.subTest(extra=extra):
                result = plan("predict", request, {key: item | extra})
                self.assertEqual(result["tasks"][key]["status"], "ineligible")
                self.assertIsNone(result["tasks"][key]["output"])
                self.assertIn(key, result["tasks"]["calibration"]["blocked_by"])
        for omit in item:
            reduced = {k: v for k, v in item.items() if k != omit}
            status = plan("predict", request, {key: reduced})["tasks"][key]["status"]
            self.assertNotIn(status, ("reusable", "declared_missing"))
        for change in (
            dict(complete=1),
            dict(observed_sha256=None, expected_sha256=""),
        ):
            result = plan("predict", request, {key: item | change})
            self.assertEqual(result["tasks"][key]["status"], "damaged")

    def test_validation_labels_only_after_seal(self):
        tasks = plan("train")["tasks"]
        self.assertEqual(tasks["train"]["depends"], ["raw/train", "labels/train"])
        self.assertEqual(
            tasks["validation-seal"]["depends"], ["train", "raw/validation"]
        )
        self.assertEqual(
            tasks["score/validation"]["depends"],
            ["validation-seal", "labels/validation"],
        )
        self.assertEqual(
            tasks["labels/validation"]["invalidates"],
            ["score/validation", "selected-model"],
        )
        self.assertEqual(tasks["selected-model"]["criterion"], "first-maximum")
        self.assertNotIn("B2", tasks)

    def test_b2_rechecks_human_sources_without_ball(self):
        tasks = plan("inputs", ["4.4", "1.4"])["tasks"]
        self.assertCountEqual(
            tasks["B2"]["depends"],
            [
                "roster/train",
                "pose/train",
                "B2/training-evidence",
                "B2/freeze",
                "roster/validation",
                "pose/validation",
                "B2/validation-review",
            ],
        )
        for split in ("train", "validation"):
            self.assertNotIn("B2", tasks["ball/" + split]["invalidates"])
            for kind in ("pose", "roster"):
                self.assertIn("B2", tasks[kind + "/" + split]["invalidates"])
        affected = set(tasks["B2"]["invalidates"])
        self.assertEqual(
            {k for k in affected if k.startswith("inputs/test/")},
            {f"inputs/test/C{c}/{d}" for c in range(3, 13) for d in (1, 2, 3)},
        )
        self.assertTrue(all("C13/" not in k for k in affected))
        self.assertNotIn("ball/train", plan("inputs", ["1.4"])["tasks"])

    def test_exact_interval_sources_and_standalone_request(self):
        # 独立按条件枚举，避免共享完整预测重复计数。
        methods = {
            "C4": ["AT-SR", "w/o SCG"],
            "C14": ["AT-SR", "w/o RMFM"],
        }
        for c in ("C5", "C6"):
            methods[c] = [
                "AT-SR",
                "Naive-Rep",
                "Miss-Only",
                "w/o ITRC",
                "w/o SCG",
                "w/o OFMR",
            ]
        wanted = {
            f"recognition/{m}/inputs/test/{c}/{d}"
            for c, variants in methods.items()
            for m in variants
            for d in (1, 2, 3)
        }
        single = plan("score", ["intervals"])
        self.assertEqual(single["workload"]["predictions"], 48)
        self.assertEqual(single["workload"]["prediction_records"], 64176)
        self.assertEqual(single["workload"]["input_groups"]["test"], 12)
        self.assertNotIn("score/4.4", single["tasks"])
        self.assertNotIn("score/4.5", single["tasks"])
        for report in (single, plan("score", ["4.5", "4.4"]), plan("score")):
            tasks = report["tasks"]
            interval = tasks["intervals"]
            self.assertEqual((interval["comparisons"], interval["draws"]), (12, 10000))
            self.assertCountEqual(
                interval["depends"], wanted | {"labels/test", "resampling-index"}
            )
            self.assertCountEqual(report["workload"]["references"]["intervals"], wanted)
            self.assertEqual(
                interval["identity"], single["tasks"]["intervals"]["identity"]
            )
            for key, row in tasks.items():
                if key.startswith("recognition/"):
                    self.assertEqual(
                        "intervals" in row["invalidates"], key in wanted, key
                    )

    def test_reuse_after_independent_damage(self):
        # 分层补齐合成摘要，再各自损坏一件。检测传播结果，不只核对任务数。
        inventory = {}
        for _ in range(30):
            report = plan("score", ["4.4", "4.5"], inventory)
            if not report["restart_at"]:
                break
            for key in report["restart_at"]:
                inventory[key] = dict(
                    mode="synthetic-Verify",
                    identity=report["tasks"][key]["identity"],
                    complete=True,
                    expected_sha256=digest(key),
                    observed_sha256=digest(key),
                )
        self.assertTrue(
            all(t["status"] == "reusable" for t in report["tasks"].values())
        )
        for key, kept, blocked in [
            ("ball/train", "B2", "selected-model"),
            ("pose/validation", "inputs/test/C13/1", "B2"),
            ("B2/freeze", "inputs/test/C13/1", "inputs/test/C4/1"),
            ("B2/validation-review", "inputs/test/C13/1", "inputs/test/C4/1"),
            ("labels/validation", "validation-seal", "selected-model"),
            ("recognition/AT-SR/inputs/test/C13/1", "intervals", "score/4.4"),
            ("recognition/Clean-Ref/inputs/test/C0", "intervals", "score/4.5"),
            ("recognition/AT-SR/inputs/test/C5/1", "inputs/test/C5/1", "intervals"),
            ("labels/test", "recognition/AT-SR/inputs/test/C5/1", "intervals"),
            ("resampling-index", "score/4.4", "intervals"),
        ]:
            with self.subTest(key=key):
                changed = inventory | {key: inventory[key] | {"observed_sha256": None}}
                tasks = plan("score", ["4.4", "4.5"], changed)["tasks"]
                self.assertEqual(tasks[kept]["status"], "reusable")
                self.assertNotEqual(tasks[blocked]["status"], "reusable")
