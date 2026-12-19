"""通过训练证据、人工决定与固定阈值复核三个边界验收 B2。"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from copy import deepcopy
import unittest

import numpy as np
import yaml

from tests.test_raw_audit import RawFixture
from utils.io import read, save, sha
from utils.experiment.inputs.build import main


class Feasibility(unittest.TestCase):
    def test_t12_pre_mask_bounds_and_denominators(self):
        from utils.experiment.inputs.feasibility import summarize

        full = np.zeros((20, 12, 17), bool)
        full[2:18] = True
        short = np.zeros_like(full)
        short[2:11, 0, 10] = True
        wrist = [0.0] * 17
        wrist[10] = 1.0
        levels = [
            dict(level="A", weights=wrist),
            dict(level="B", weights=wrist.copy()),
            dict(level="C", weights=None, reason="no_exceedance"),
            dict(level="D", weights=[1 / 17] * 17),
        ]
        rows = summarize([("1-1", 1, full), ("1-2", 1, short)], levels)
        a, b, c, d = rows
        self.assertEqual(a["positive_joints"], [10])
        self.assertEqual(a["positive_plans"], 1)
        self.assertEqual(a["zero_plans"], 1)
        self.assertEqual(a["impossible"], 1)
        self.assertEqual(a["rate"], 1)
        self.assertEqual(a["videos"], [1])
        self.assertEqual(a["max_shortage"], 67)
        self.assertEqual(a["worst"], ["1-1"])
        self.assertEqual(a["details"], b["details"])
        self.assertEqual(
            [a["details"][0][k] for k in ("e", "N", "positive", "upper", "shortage")],
            [3264, 163, 192, 96, 67],
        )
        self.assertEqual(c["state"], "not_applicable")
        self.assertEqual(d["impossible"], 0)
        self.assertEqual(d["details"][0]["state"], "not_ruled_out")
        self.assertIsNone(summarize([("1-2", 1, short)], levels)[0]["rate"])

    def test_gaps_are_not_merged(self):
        from utils.experiment.inputs.feasibility import summarize

        x = np.zeros((20, 12, 17), bool)
        x[[3, 5, 7, 9, 11], :2, 0] = True
        (row,) = summarize(
            [("one", 0, x)], [dict(level="A", weights=[1.0] + [0.0] * 16)]
        )
        self.assertEqual(row["details"][0]["upper"], 10)


class ReviewCLI(RawFixture):
    def stage(self, flag, split="train", **options):
        cfg = dict(self.cfg, p0={**self.cfg["p0"], "splits": [split], **options})
        path = self.root / "review.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with redirect_stdout(StringIO()) as buf:
            main(["--experiment", str(path), flag])
        ref = Path(buf.getvalue().strip())
        return ref, read(read(ref)["artifact"])

    def training(self):
        from shutil import copytree
        import pickle

        self.sources["roster"]["train"] = [f"{v}-100" for v in range(1, 32)]
        for folder in self.raw.iterdir():
            for v in range(2, 32):
                copytree(folder / "1", folder / str(v))
        f = self.raw / "joints/1/100.pickle"
        frames = pickle.loads(f.read_bytes())
        frames[100][0, 10, 0] += 50
        frames[106][0, 8, 0] += 37
        f.write_bytes(pickle.dumps(frames))
        self.sources["hashes"] = {
            str(p.relative_to(self.raw)): sha(p)
            for p in self.raw.rglob("*")
            if p.is_file()
        }
        save(self.root / "sources.json", self.sources)
        self.table, _ = self.stage("--table21")
        self.ref, self.evidence = self.stage(
            "--weight-evidence", table21_receipt=str(self.table)
        )
        self.params = dict(
            weight_receipt=str(self.ref), table21_receipt=str(self.table)
        )

    def decide(self, doc):
        save(self.root / "decision.json", doc)
        return self.stage("--weight-decision", decision="decision.json", **self.params)

    def test_review_waits_then_binds_only_exact_confirmation(self):
        self.training()
        self.assertEqual(len(self.evidence["feasibility"]), 6)
        self.assertEqual(len(self.evidence["leave_one_out"]), 186)
        _, pending = self.stage("--weight-decision", **self.params)
        self.assertEqual(pending["state"], "awaiting_confirmation")
        self.assertNotIn("frozen", pending)
        choice = self.evidence["choices"][0]
        doc = dict(
            action="confirm",
            synthetic=True,
            evidence_sha256=sha(read(self.ref)["artifact"]),
            reviewer="synthetic",
            time="2026-12-19T12:00:00+08:00",
            review="来源集中已复核",
            alternatives="P99.9",
            priority="合成例先看 P99.9 后比较 P99",
            tradeoff="仅核验六档稳定性",
            limitations="仅为合成夹具",
            choice=choice,
        )
        receipt, frozen = self.decide(doc)
        self.assertEqual(frozen["state"], "frozen")
        self.assertEqual(frozen["frozen"], choice)
        original = sha(read(receipt)["artifact"])
        for case in (
            "digest",
            "order",
            "round",
            "omit",
            "person",
            "scope",
            "old",
            "missing",
            "higher",
        ):
            wrong = deepcopy(doc)
            with self.subTest(case=case), self.assertRaises(SystemExit):
                if case == "digest":
                    wrong["choice"]["weights_id"] = "0" * 64
                if case == "order":
                    wrong["choice"]["joints"].reverse()
                if case == "round":
                    wrong["choice"]["frequencies"] = [
                        round(f, 5) for f in choice["frequencies"]
                    ]
                if case == "omit":
                    wrong["choice"]["excluded"] = 1
                if case == "person":
                    wrong["reviewer"] = " "
                if case == "scope":
                    wrong["synthetic"] = False
                if case == "old":
                    wrong["evidence_sha256"] = "a" * 64
                if case == "missing":
                    wrong.pop("time")
                if case == "higher":
                    wrong["choice"] = self.evidence["choices"][-1]
                self.decide(wrong)
        pause = dict(
            action="pause",
            synthetic=True,
            reviewer="synthetic",
            time=doc["time"],
            review="集中",
            videos=[1],
            joints=[10],
            evidence_sha256=doc["evidence_sha256"],
        )
        _, paused = self.decide(pause)
        self.assertEqual(paused["state"], "paused")
        self.assertNotIn("frozen", paused)
        self.assertEqual(sha(read(receipt)["artifact"]), original)

    def test_undefined_only_one_choice_and_fixed_threshold_counts(self):
        from utils.experiment.inputs.weight_review import decide, fixed_statistics

        evidence = dict(synthetic=True, choices=[])
        self.assertEqual(decide(evidence, "version", None)["state"], "paused_undefined")
        evidence["choices"] = [dict(level="P99")]
        self.assertEqual(
            decide(evidence, "version", None)["state"], "awaiting_confirmation"
        )
        vals = {0: [np.array([0, 2, 3]), np.array([2, 4])]}
        frozen = dict(frequencies=[0.25, 0.75], threshold=2)
        stats = fixed_statistics(vals, frozen)
        self.assertEqual(stats["overall"], 0.4)
        self.assertEqual(stats["frequencies"], [1 / 3, 1 / 2])
        self.assertEqual(stats["composition"], [0.5, 0.5])
        self.assertAlmostEqual(stats["change_pp"][0], 100 / 12)
        none = fixed_statistics({0: [np.array([]), np.array([2])]}, frozen)
        self.assertEqual(none["change_pp"], [None, -75.0])
        self.assertEqual(none["composition"], [None, None])

    def test_missing_loo_blocks_confirmation_even_with_new_digest(self):
        from utils.experiment.inputs.build import fingerprint

        self.training()
        self.evidence["leave_one_out"].pop()
        path = Path(read(self.ref)["artifact"]).with_name(
            fingerprint(self.evidence) + ".json"
        )
        save(path, self.evidence)
        receipt = dict(read(self.ref), artifact=str(path), sha256=sha(path))
        ref = self.ref.with_name(fingerprint(receipt) + ".json")
        save(ref, receipt)
        self.params["weight_receipt"] = str(ref)
        with self.assertRaises(SystemExit):
            self.stage("--weight-decision", **self.params)
