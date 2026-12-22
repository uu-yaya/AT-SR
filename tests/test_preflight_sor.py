"""F06 只运行小规模合成 Verify，复核原有 P3 计算与只读评分的边界。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from utils.experiment import preflight_pad as pad, preflight_sor as sr
from utils.experiment.scoring.sor_expectation import judgment


class SOR(TestCase):
    @classmethod
    def setUpClass(cls):
        fit, key = pad.fit.seal_calibration(pad.synthetic_view("calibrate", "train"))
        cls.cases = {}
        for split, n in (("test", 2), ("validation", 1)):
            public, private, anchor = pad.prepare_pad(split, sample_size=n)
            source, pin = pad.seal_pad(public, anchor, fit, key)
            seal, ref = sr.seal_sor(source, pin)
            cls.cases[split] = ((seal, ref, source, pin), private)

    def test_matrix(self):
        args, private = self.cases["test"]
        seal, ref, source, pin = args
        self.assertEqual(seal["counts"], dict(P2=13, C7=3, F07=0, A2=0))
        self.assertEqual(
            [g["meta"]["draw"] for g in seal["groups"] if g["meta"]["source"] == "C7"],
            [1, 2, 3],
        )
        self.assertEqual(seal["pad_pin"], pin)
        self.assertEqual(seal["manifest_pin"], sr.digest(private["manifest"]))
        with (
            patch.object(pad.pad_trace, "trace", side_effect=AssertionError),
            patch.object(sr.sor_writeback, "compute", side_effect=AssertionError),
            patch.object(
                sr.sor_stage.sor_candidates,
                "candidate_rows",
                side_effect=AssertionError,
            ),
            patch.object(sr.sor_topk, "rank", side_effect=AssertionError),
            patch.object(sr.sor_gates, "write", side_effect=AssertionError),
        ):
            report = sr.score_sor(*args, lambda: private)
            tables = report["tables"]
            counts = {k: len(v["rounds"]) for k, v in tables.items()}
            self.assertEqual(
                counts,
                {"2.1": 9, "2.2A": 15, "2.2B": 10, "2.3A1": 10, "2.3B": 16, "2.3C": 16},
            )
            self.assertEqual(set(tables["2.3C"]["H7b"]), {"C3", "C4", "C5", "C6", "C7"})
            self.assertFalse(tables["2.2A"]["write_back"])
            self.assertFalse(report["formal_eligible"])
            sr.verify_report(report, *args, lambda: private)
        self.assertEqual(pad._pin(seal), ref)
        self.assertEqual(pad._pin(source), pin)

    def test_validation(self):
        args, private = self.cases["validation"]
        self.assertEqual(args[0]["counts"], dict(P2=0, C7=0, F07=0, A2=10))
        with self.assertRaises(ValueError):
            sr.seal_sor(*args[2:], supplement=True)
        with self.assertRaises(ValueError):
            sr.sor_handoff(*args)
        with patch.object(sr.sor_sweep, "compute", side_effect=AssertionError):
            report = sr.score_sor(*args, lambda: private)
        self.assertEqual(set(report["tables"]), {"2.3A2"})
        sweep = report["tables"]["2.3A2"]
        self.assertEqual(len(sweep["rounds"]), 10)
        levels = sweep["D7_1"]
        self.assertEqual(
            [r["threshold"] for r in levels],
            [0, 0.091796875, 0.18359375, 0.275390625, 0.3671875, None],
        )
        self.assertEqual([r["method"] for r in levels], ["G2"] * 5 + ["G0"])
        self.assertTrue(
            all(v["levels"][-1]["accepted"] == v["valid"] for v in sweep["rounds"])
        )

    def test_global_budget(self):
        args, private = self.cases["test"]
        rounds = sr.score_sor(*args, lambda: private)["tables"]["2.3C"]["rounds"]
        moved = False
        for group, r in zip(args[0]["groups"], rounds, strict=True):
            n, k, m = (group["budget"][key] for key in ("N", "K", "M"))
            self.assertEqual((n, k, m), (r["N"], r["K"], r["M"]))
            self.assertEqual(r["accepted"], k + m)
            self.assertEqual(len(group["rows"]), 2)
            ranked = []
            fixed = 0
            for pos, row in enumerate(group["rows"]):
                b, top = row["writeback"], row["topk"]
                evidence = b["available"] & b["used"].any(1)
                fallback = b["available"] & ~evidence
                fixed += int(fallback.sum())
                self.assertTrue(b["decision"][fallback].all())
                self.assertTrue(top["decision"][fallback].all())
                self.assertFalse(top["rank"][fallback].any())
                for i in np.flatnonzero(evidence):
                    _, t, p, j = b["idx"][i]
                    ranked.append(
                        (
                            -b["score"][i],
                            pos,
                            p,
                            t,
                            j,
                            top["rank"][i],
                            top["decision"][i],
                        )
                    )
                moved |= int(top["decision"].sum()) != int(b["decision"].sum())
            self.assertEqual(m, fixed)
            self.assertEqual([v[-2] for v in sorted(ranked)], list(range(1, n + 1)))
            self.assertEqual(
                [v[-1] for v in sorted(ranked)], [True] * k + [False] * (n - k)
            )
            self.assertEqual(r["selection"], 0 < k < n)
        self.assertTrue(any(v["M"] > 0 and v["selection"] for v in rounds))
        self.assertTrue(any(v["N"] == 0 for v in rounds))
        self.assertTrue(moved, "The fixture must exercise a different per-clip budget")

    def test_only_nine_new_groups(self):
        args, private = self.cases["test"]
        with (
            patch.object(sr.sor_writeback, "compute", side_effect=AssertionError),
            patch.object(sr, "full_window", wraps=sr.full_window) as full,
        ):
            seal, pin = sr.supplement_sor(*args)
            self.assertEqual(full.call_count, 9 * 2)
            handoff = sr.sor_handoff(seal, pin, *args[2:])
        self.assertEqual(len(handoff), 25 * 2)
        self.assertEqual(seal["counts"]["F07"], 9)
        self.assertEqual(pad._pin(args[0]), args[1])
        self.assertEqual(sr.seal_sor(*args[2:], supplement=True)[1], pin)
        needed = {"C0", "C1", "C2", "C5", "C6", "C7", "C14"}
        selected = [r for r in private["manifest"]["rows"] if r["condition"] in needed]
        self.assertEqual(len(selected), 19 * 2)
        for row in selected:
            item = handoff[row["token"]]
            self.assertEqual(set(item), {"trace", "ball", "full"})
            self.assertEqual(item["trace"]["scheme"].item(), "B")
            self.assertEqual(item["full"]["scheme"].item(), "full")
            self.assertEqual(len(item["ball"]), 41)
            self.assertTrue(
                {
                    "accepted",
                    "changed",
                    "idx",
                    "decision",
                    "candidate_xy",
                    "after_offsets",
                }
                <= item["full"].keys()
            )
            self.assertNotIn("all_accepted", item["full"])
        next(iter(handoff.values()))["full"]["changed"].flat[0] ^= True
        self.assertEqual(pad._pin(seal), pin)
        with self.assertRaises(ValueError):
            sr.supplement_sor(seal, pin, *args[2:])

    def test_reject_mismatch(self):
        args, private = self.cases["test"]
        other, wrong = self.cases["validation"]
        loader = Mock(side_effect=AssertionError)
        for inputs in (
            (args[0], None, *args[2:]),
            (*args[:2], *other[2:]),
            (*args[:3], None),
        ):
            with self.assertRaises(ValueError):
                sr.score_sor(*inputs, loader)
        loader.assert_not_called()
        with self.assertRaises(ValueError):
            sr.score_sor(*args, lambda: wrong)
        with self.assertRaises(ValueError):
            sr.score_sor(
                *args, lambda: private | dict(evaluation=private["evaluation"][::-1])
            )

    def test_refuse_before_truth(self):
        args, _ = self.cases["test"]
        bad = deepcopy(args[0])
        g = next(g for g in bad["groups"] if g["meta"]["condition"] == "C4")
        row = g["rows"][0]
        loader = Mock(side_effect=AssertionError)

        def reject():
            with self.assertRaises(ValueError):
                sr.score_sor(bad, pad._pin(bad), *args[2:], loader)

        original = bad.pop("version")
        bad["version"] = "wrong"
        reject()
        bad["version"] = original
        saved = row.pop("writeback")
        reject()
        row["writeback"] = saved
        g["rows"].reverse()
        reject()
        g["rows"].reverse()
        g["budget"]["K"] += 1
        reject()
        g["budget"]["K"] -= 1
        b = row["writeback"]
        for d, name in (
            (row["direct"]["O2"], "ref_frames"),
            (b, "candidate_xy"),
            (b, "used"),
            (b, "changed"),
            (b, "accepted"),
            (b, "after_offsets"),
            (row["topk"], "rank"),
        ):
            with self.subTest(field=name):
                v = d[name]
                old = v.flat[0]
                v.flat[0] = not old if v.dtype == bool else -99
                reject()
                v.flat[0] = old
        self.assertEqual(pad._pin(bad), args[1])
        loader.assert_not_called()
        sr.verify_sor(bad, *args[1:])

    def test_refuse_report(self):
        args, private = self.cases["test"]
        report = sr.score_sor(*args, lambda: private)
        table = report["tables"]["2.3C"]
        table["rounds"][0]["untouched"] += 1
        with self.assertRaisesRegex(ValueError, "denominators"):
            sr.verify_report(report, *args, lambda: private)
        table["rounds"][0]["untouched"] -= 1
        table["H7b"]["C3"]["topk"]["joint"]["both_means_higher"] = True
        with self.assertRaisesRegex(ValueError, "decisions"):
            sr.verify_report(report, *args, lambda: private)

    def test_joint_and_single(self):
        def draw(i, a, b):
            def rates(x, y):
                return dict(retention_pct=x, rejection_pct=y)

            return dict(
                draw=i,
                selection=True,
                methods=dict(
                    full=rates(a, b), topk=rates(50, 50 if b is not None else None)
                ),
            )

        rows = [draw(1, 70, 45), draw(2, 45, 70), draw(3, 0, None)]
        result = judgment(rows, "topk")
        self.assertEqual(result["single"]["retention_pp"]["draws"], [1, 2, 3])
        self.assertEqual(result["single"]["rejection_pp"]["draws"], [1, 2])
        self.assertEqual(result["joint"]["draws"], [1, 2])
        self.assertTrue(result["joint"]["both_means_higher"])
        self.assertEqual(result["joint"]["both_positive"], 0)
        single = judgment([draw(1, 90, 90), rows[2]], "topk")["joint"]
        self.assertEqual(single["both_positive"], 1)
        self.assertIsNone(single["both_means_higher"])
        tied = judgment([draw(1, 90, 60), draw(2, 10, 90)], "topk")["joint"]
        self.assertFalse(tied["both_means_higher"])
