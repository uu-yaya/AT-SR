"""P0-01 训练证据。用独立的可手算偏离量复核各级统计。"""

import unittest

import numpy as np

from tests.test_raw_audit import RawFixture
from utils.io import read, save, sha


class WeightEvidence(unittest.TestCase):
    def example(self, b):
        from utils.experiment.inputs.weight_evidence import analyze

        data = {v: np.zeros((17, 2)) for v in range(31)}
        data[0][0] = [3, 2]
        data[1][1, 0] = b
        result, tail = analyze(data)
        self.assertEqual(len(result["levels"]), 6)
        rows = result["leave_one_out"]
        self.assertEqual(len(rows), 186)
        self.assertEqual(len({(r["level"], r["excluded"]) for r in rows}), 186)
        self.assertEqual(result["state"], "awaiting_confirmation")
        return result["levels"][3], [r for r in rows if r["level"] == "P99.9"], tail

    def test_reestimated_threshold_and_complete_signed_differences(self):
        full, rows, tail = self.example(1)
        self.assertEqual(tail["x"].tolist(), [0, 1, 2, 3])
        self.assertEqual(tail["exceed"].tolist(), [3, 2, 1, 0])
        self.assertEqual(full["n"], 1054)
        self.assertAlmostEqual(full["threshold"], 1.947)
        self.assertEqual(full["weights"][:2], [1, 0])
        self.assertEqual(rows[0]["threshold"], 0)
        self.assertEqual(rows[0]["weights"][:2], [0, 1])
        self.assertAlmostEqual(rows[1]["threshold"], 1.962)
        self.assertAlmostEqual(rows[2]["threshold"], 1.981)
        self.assertEqual(rows[0]["delta"], [-1, 1] + [0] * 15)
        self.assertEqual(
            full["stability"],
            dict(valid=31, median=0, maximum=1, videos=[0], invalid=[]),
        )
        self.assertEqual(full["zeroed"][0]["excluded"], 0)
        self.assertEqual(full["zeroed"][0]["joint"], 0)
        self.assertEqual(
            full["sources"][0]["alerts"], ["single_source", "half_or_more"]
        )
        self.assertEqual(full["sources"][1]["alerts"], [])

    def test_undefined_leave_one_out_never_counts_as_zeroing(self):
        full, rows, _ = self.example(0)
        self.assertAlmostEqual(full["threshold"], 1.894)
        self.assertEqual(full["stability"]["valid"], 30)
        self.assertEqual(full["stability"]["videos"], list(range(1, 31)))
        self.assertEqual(full["stability"]["invalid"][0]["excluded"], 0)
        self.assertIsNone(rows[0]["tvd"])
        self.assertIsNone(rows[0]["weights"])
        self.assertEqual(full["zeroed"], [])

    def test_ties_and_normalized_frequencies(self):
        from utils.experiment.inputs.weight_evidence import source_summary, rates

        half = source_summary({0: 20, 1: 20}, 40)
        self.assertEqual(half["alerts"], ["half_or_more"])
        self.assertEqual(half["maximum_videos"], [0, 1])
        self.assertEqual(source_summary(dict.fromkeys(range(5), 3), 15)["alerts"], [])
        with self.assertRaises(ValueError):
            source_summary({0: 2}, 3)
        r = rates([10, 20] + [1] * 15, [2, 2] + [0] * 15)
        np.testing.assert_allclose(r["weights"][:2], [2 / 3, 1 / 3])
        self.assertEqual(r["composition"][:2], [0.5, 0.5])
        r = rates([10, 0] + [1] * 15, [2, 0] + [0] * 15)
        self.assertIsNone(r["weights"])
        self.assertEqual(r["frequencies"][:2], [0.2, None])

    def test_empty_equal_thresholds_and_strict_tail(self):
        from utils.experiment.inputs.weight_evidence import analyze

        for n in [0, 2]:
            data = {v: np.ones((17, n)) for v in range(31)}
            result, tail = analyze(data)
            self.assertEqual(len(result["leave_one_out"]), 186)
            for level in result["levels"]:
                self.assertEqual(level["threshold"], 1 if n else None)
                self.assertIsNone(level["weights"])
                self.assertEqual(level["exceed"], [0] * 17)
                self.assertIsNone(level["stability"]["maximum"])
            self.assertEqual(tail["exceed"].tolist(), [1054, 0] if n else [])


class TrainingCLI(RawFixture):
    def run_stage(self, stage, **overrides):
        from contextlib import redirect_stdout
        from io import StringIO
        import yaml
        from utils.experiment.inputs.build import main

        path = self.root / "experiment.yaml"
        path.write_text(
            yaml.safe_dump(dict(self.cfg, p0={**self.cfg["p0"], **overrides}))
        )
        with redirect_stdout(StringIO()) as out:
            main(["--experiment", str(path), stage])
        return out.getvalue().strip()

    def source_report(self):
        from shutil import copytree

        self.sources["roster"]["train"].append("3-100")
        for folder in self.raw.iterdir():
            copytree(folder / "1", folder / "3")
        self.sources["hashes"] = {
            str(p.relative_to(self.raw)): sha(p)
            for p in self.raw.rglob("*")
            if p.is_file()
        }
        save(self.root / "sources.json", self.sources)
        return self.run_stage("--table21")

    def test_independent_training_only_and_damaged_detail(self):
        ref = self.source_report()
        (self.raw / "volleyball_ball_annotation/1/100.txt").unlink()
        (self.raw / "videos/1/annotations.txt").unlink()
        receipt = self.run_stage("--weight-evidence", table21_receipt=ref)
        output = read(read(receipt)["artifact"])
        self.assertEqual(output["state"], "awaiting_confirmation")
        self.assertEqual(len(output["leave_one_out"]), 12)
        self.assertEqual(output["figure14"]["denominator"], 1594)
        self.assertEqual(output["training"]["videos"], [1, 3])
        for override in (
            dict(splits=["validation"]),
            dict(splits=["train", "test"]),
            dict(freeze=True),
        ):
            with self.assertRaises(SystemExit):
                self.run_stage("--weight-evidence", table21_receipt=ref, **override)
        record = read(read(ref)["artifact"])["records"][0]
        (self.root / "shared" / record["population"]["detail"]).write_bytes(b"bad")
        with self.assertRaises(SystemExit):
            self.run_stage("--weight-evidence", table21_receipt=ref)
