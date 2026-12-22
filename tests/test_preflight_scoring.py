"""F11。合成 F10 首次封存后，禁用替身与上游生成。"""

from copy import deepcopy
from fractions import Fraction
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from utils.experiment import preflight_scoring as sc, preflight_recognition as rec
from utils.experiment.scoring import recognition_bootstrap as boot


class Scoring(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r, cls.k, context = rec.synthetic_recognition(with_sources=True)
        cls.private = context["private"]
        with (
            patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError),
            patch.object(rec, "prepare_recognition", side_effect=AssertionError),
            patch.object(sc.cases.fv, "build_features", side_effect=AssertionError),
        ):
            cls.report, cls.pin = sc.score_recognition(
                cls.r, cls.k, lambda: cls.private
            )

    def test_tables(self):
        r = self.report
        self.assertEqual(
            [
                len(r[k])
                for k in (
                    "table59a",
                    "table59b",
                    "table60",
                    "table61",
                    "table62",
                    "intervals",
                )
            ],
            [9, 8, 24, 4, 8, 12],
        )
        self.assertEqual(len(r["predictions"]), 99)
        self.assertFalse(r["formal_eligible"])
        self.assertEqual(r["forward_calls"], 0)
        self.assertEqual(len(r["labels"]), 1337)
        self.assertEqual(len(r["figure17"]["raw"]["rounds"]), 3)
        self.assertEqual(len(r["figure18b"]), 6)
        refs = [
            t["references"]
            for group in r["table59b"]
            if group["condition"] in ("C5", "C6")
            for t in group["rounds"]
        ]
        self.assertEqual(sum(e["n"] for e in refs), 16044)
        self.assertTrue(all(e["a"]["input_id"] == e["b"]["input_id"] for e in refs))
        for s in r["table60"]:
            self.assertEqual(sum(s["counts"].values()), 1337)
            self.assertEqual(s["changed"], s["pf"] + s["nf"] + s["wrong_to_wrong"])
            self.assertEqual(s["net"], s["pf"] - s["nf"])
        for row in r["table62"]:
            for t in row["rounds"]:
                self.assertEqual(t["denominators"]["local"], 1)
                self.assertEqual(t["denominators"]["input"], 1)
                self.assertEqual(t["denominators"]["pf"], 1337)
                if row["module"] == "RMFM":
                    self.assertEqual(t["indices"]["local"], t["indices"]["input"])
                if row["module"] == "OFMR":
                    self.assertTrue(t["cases"][0]["figure18a"]["missing"])
        with (
            patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError),
            patch.object(rec, "seal_recognition", side_effect=AssertionError),
        ):
            sc.verify_scoring(r, self.pin, self.r, self.k, lambda: self.private)
            sc.verify_scoring(r, self.pin, self.r, self.k)

    def test_intervals(self):
        # 48 份以外的损坏不能扩散到独立投影。
        subset = dict(self.r, pieces=dict(self.r["pieces"]))
        del subset["pieces"]["Clean-Ref:C0"]
        report, pin = sc.score_intervals(subset, self.k)
        self.assertEqual(report["intervals"], self.report["intervals"])
        self.assertEqual(len(report["predictions"]), 48)
        s = report["sampling"]
        self.assertFalse(s["simultaneous"])
        self.assertEqual(s["indices"].shape, (10000, 16))
        self.assertEqual(s["round_net"].shape, (10000, 12, 3))
        np.testing.assert_array_equal(s["counts"] @ s["video_size"], s["sample_size"])
        np.testing.assert_array_equal(s["clip_net"], s["weighted_net"])
        for j, t in enumerate(report["intervals"]):
            pp = s["difference_pp"][:, j]
            np.testing.assert_allclose(
                t["bounds_pp"], np.quantile(pp, [0.025, 0.975]), atol=1e-12
            )
            self.assertAlmostEqual(t["point_pp"], sum(x["pp"] for x in t["rounds"]) / 3)
        # 同行重数之和仍为 16，只有实际位置发生变化。
        bad = deepcopy(report)
        weights = bad["sampling"]["counts"]
        i = int(weights[0].argmax())
        weights[0, i] -= 1
        weights[0, (i + 1) % 16] += 1
        with self.assertRaisesRegex(ValueError, "Frequency"):
            boot.check(s["indices"], weights, s["columns"], s["columns"])
        with self.assertRaises(ValueError):
            sc.verify_scoring(bad, pin, subset, self.k)

    def test_members_before_supervision(self):
        forbidden = Mock(side_effect=AssertionError)
        bad = dict(self.r, pieces=dict(self.r["pieces"]))
        del bad["pieces"]["AT-SR:C5:3"]
        with self.assertRaises(ValueError):
            sc.score_recognition(bad, self.k, forbidden, load_labels=forbidden)
        with self.assertRaises(ValueError):
            sc.score_intervals(bad, self.k, load_labels=forbidden)
        labels = sc.synthetic_private("test")
        labels[:2] = labels[:2][::-1]
        with self.assertRaises(ValueError):
            sc.score_recognition(
                self.r, self.k, forbidden, load_labels=lambda _: labels
            )
        forbidden.assert_not_called()
        private = dict(
            self.private, evaluation=list(reversed(self.private["evaluation"]))
        )
        with self.assertRaisesRegex(ValueError, "F03"):
            sc.score_recognition(self.r, self.k, lambda: private)

    def test_wrong_round_direction_and_immutable_pin(self):
        for k in ("round", "direction", "group"):
            bad = deepcopy(self.report)
            if k == "round":
                bad["table62"][0]["rounds"].pop()
            elif k == "direction":
                bad["intervals"][0]["direction"] = "reversed"
            else:
                bad["figure20"][0]["corrected"]["selected_indices"] = [1100]
            with self.assertRaisesRegex(ValueError, "Damaged"):
                sc.verify_scoring(bad, self.pin, self.r, self.k)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            sc.verify_scoring(bad, sc._pin(bad), self.r, self.k, lambda: self.private)
        self.assertEqual(sc._pin(self.report), self.pin)

    def test_association_keeps_offset_only(self):
        for r in self.report["association"]:
            item = r["cases"][0]
            b = item["bias"]
            self.assertGreater(b["offset_only"], 0)
            self.assertGreater(sum(g["unchanged"] for g in b["groups"].values()), 0)
            self.assertEqual(b["count"], sum(g["count"] for g in b["groups"].values()))
            self.assertEqual(
                b["offset_only"], sum(g["offset_only"] for g in b["groups"].values())
            )
            nme = item["nme_off"]
            self.assertEqual(nme["count"], len(nme["points"]))
            self.assertAlmostEqual(nme["delta"], nme["after"] - nme["before"])
            for i in nme["local_indices"]:
                point = nme["points"][i]
                self.assertEqual(point["status"], "accepted")
                self.assertGreater(point["gain"], 1e-6)
        for panel in self.report["figure20"]:
            for k in ("corrected", "still_wrong"):
                self.assertTrue(set(panel[k]["evaluable_indices"]) <= {0})


class Arithmetic(TestCase):
    def test_eight_states_and_wrong_change(self):
        original, a, b = [
            np.array([0 if i & bit else 1 for i in range(8)]) for bit in (4, 2, 1)
        ]
        b[0] = 2
        r = sc.tables.states(np.zeros(8, int), original, a, b)
        self.assertEqual(set(r["counts"].values()), {1})
        self.assertEqual(
            (r["pf"], r["nf"], r["wrong_to_wrong"], r["changed"]), (2, 2, 1, 5)
        )
        self.assertEqual(r["recovered"]["rate"], 0.5)

    def test_repeats_and_zero(self):
        a = np.zeros((3, 1, 3), bool)
        b = a.copy()
        a[0] = True
        b[2, 0, 0] = True
        data = boot.both(
            a,
            b,
            [4, 5, 5],
            np.array([[0, 0], [0, 1], [1, 1]]),
            np.array([[2, 0], [1, 1], [0, 2]]),
            [4, 5],
        )
        self.assertEqual(data["sample_size"].tolist(), [2, 3, 4])
        np.testing.assert_allclose(
            data["difference_pp"][:, 0], [-100, -200 / 9, 100 / 6]
        )
        den = np.ones(10000, dtype=int)
        for negative, positive in ((249, 500), (500, 249), (500, 500)):
            net = np.zeros(10000, dtype=int)
            net[:negative] = -1
            net[-positive:] = 1
            lo, hi = boot.endpoints(net, den)
            self.assertEqual(boot.direction(lo, hi), "includes_zero")
        tiny = Fraction(1, 10**12)
        self.assertEqual(boot.direction(tiny, 1), "increase")
        self.assertEqual(boot.direction(-1, -tiny), "decrease")
