"""仅内存合成 Verify。禁止通过该路径读取真实材料或签发正式批次。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from utils.experiment import preflight_pairs as pairs
from utils.experiment.preflight import digest
from utils.experiment.preflight_sources import synthetic_view
from utils.experiment.preflight_pair_contract import pair_request, synthetic_b2


class PairedFixtures(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.view = synthetic_view("prepare", "test")
        cls.b2 = synthetic_b2()
        cls.req = pair_request("test")
        cls.bundle, cls.pin = pairs.prepare_pairs(cls.view, cls.req, cls.b2)

    @classmethod
    def tearDownClass(cls):
        del cls.view, cls.bundle

    def test_plan_separate_from_samples(self):
        p = pairs.pair_plan()
        self.assertEqual(p["records"], {"test": 57491, "validation": 7730})
        self.assertEqual(len(p["local"]), 40)
        self.assertEqual(
            set(p["test"]) - set(p["local"]), {("C13", d) for d in (1, 2, 3)}
        )
        self.assertEqual(
            p["formal_seeds"], dict(perturbation=[None] * 3, video_resampling=None)
        )
        self.assertFalse(p["formal_eligible"])
        self.assertEqual(len(self.bundle["observable"]), 43)
        self.assertEqual(len(p["sensitivity"]), 7)
        self.assertLess(set(p["sensitivity"]), set(p["validation"]))
        self.assertEqual((len(p["special"]), p["special_quantitative"]), (3, 0))
        self.assertFalse(set(p["special"]) & set(p["validation"]))

    def test_validation_separate_special(self):
        view = synthetic_view("prepare", "validation")
        seen = {}
        for cs, special, count in (
            (None, False, 10),
            (["C4", "C0", "C3"], False, 7),
            (None, True, 3),
        ):
            req = pair_request("validation", cs, special=special)
            b2 = None if special else self.b2
            b, pin = pairs.prepare_pairs(view, req, b2)
            out = pairs.replay_pairs(view, req, b, pin, b2)
            self.assertEqual(len(out["rows"]), count)
            for row in b["manifest"]["rows"]:
                k = row["condition"], row["draw"]
                self.assertEqual(row["token"], seen.setdefault(k, row["token"]))
        self.assertEqual(len(seen), 13)

    def test_reconstruct_without_rng_or_generation(self):
        with (
            patch("numpy.random.Generator", side_effect=AssertionError),
            patch("numpy.random.default_rng", side_effect=AssertionError),
            patch.object(pairs, "_generate", side_effect=AssertionError),
        ):
            out = pairs.replay_pairs(
                self.view, self.req, self.bundle, self.pin, self.b2
            )
        self.assertEqual(len(out["rows"]), 43)
        for row in out["rows"]:
            self.assertEqual(
                set(row),
                {
                    "token",
                    "xy",
                    "observed",
                    "occupied",
                    "persons",
                    "frames",
                    "anchor",
                    "ball",
                },
            )
            np.testing.assert_array_equal(row["ball"], self.view["rows"][0]["ball"])
        out["rows"][0]["xy"][:] = -1
        self.assertFalse((self.bundle["observable"][0]["xy"] == -1).any())

    def test_same_masks_and_offsets(self):
        manifest = self.bundle["manifest"]
        groups = {
            (r["condition"], r["draw"]): (r, x, y)
            for r, x, y in zip(
                manifest["rows"],
                self.bundle["observable"],
                self.bundle["evaluation"],
                strict=True,
            )
        }
        clean = groups["C0", None]
        self.assertIsNone(clean[0]["seed"])
        self.assertFalse(clean[2]["missing"].any() or clean[2]["offset"].any())
        self.assertEqual(len({groups["C4", d][0]["seed"] for d in (1, 2, 3)}), 3)
        for d in (1, 2, 3):
            for ns in ((1, 5, 7), (2, 6)):
                row, _, ref = groups[f"C{ns[0]}", d]
                for c in ns[1:]:
                    r, _, t = groups[f"C{c}", d]
                    self.assertEqual(row["miss_id"], r["miss_id"])
                    np.testing.assert_array_equal(t["missing"], ref["missing"])
                    self.assertFalse((t["missing"] & t["offset"]).any())
            # 11 个占用槽位，从 55 个组合取 11 个。按原帧和关节直接核对掩码。
            mask = groups["C2", d][0]["miss_id"]
            regions = manifest["records"]["miss_id"][mask]["regions"]
            self.assertEqual(len(regions), 11)
            self.assertEqual(len({(r["slot"], r["part"]) for r in regions}), 11)
            self.assertTrue(
                all(r["length"] == 5 and 0 <= r["start"] <= 15 for r in regions)
            )
            row4, _, truth4 = groups["C4", d]
            for n, k in zip(
                range(3, 13), (1, 2, 2, 2, 1, 0.5, 0.75, 1.25, 1.5, 1.75), strict=True
            ):
                r, x, t = groups[f"C{n}", d]
                self.assertEqual(r["off_id"], row4["off_id"])
                self.assertEqual(r["direction_id"], row4["direction_id"])
                np.testing.assert_array_equal(t["direction"], truth4["direction"])
                mask = t["offset"]
                # 合成坐标的肩髋差为 (6,42)，直接复算 2L 和七档位移。
                lengths = np.linalg.norm(x["xy"][mask] - t["reference"][mask], axis=-1)
                np.testing.assert_allclose(
                    lengths, k * np.hypot(6, 42), rtol=0, atol=3e-13
                )
            thirteen = groups["C13", d][0]
            weighted, uniform = [
                manifest["records"]["off_id"][r["off_id"]] for r in (row4, thirteen)
            ]
            self.assertEqual(weighted["pool"], uniform["pool"])
            self.assertEqual(weighted["N"], uniform["N"])
            self.assertEqual((weighted["N"], weighted["e"]), (150, 2992))
            self.assertEqual(
                (weighted["purpose"], uniform["purpose"]),
                ("weighted-points", "uniform-points"),
            )
            self.assertNotIn("weights", uniform)
            self.assertNotIn("b2", uniform)
            self.assertEqual(thirteen["multiplier"], 2)

    def test_subset_identity_and_uniform_isolation(self):
        # 禁止 C13 单跑核对 B2。单跑和联合按行核身份，不能仅核总量。
        full = self.bundle["manifest"]["rows"]
        with patch.object(pairs, "validate_b2", side_effect=AssertionError):
            req = pair_request("test", ["C13"])
            b, pin = pairs.prepare_pairs(self.view, req, object())
            pairs.replay_pairs(self.view, req, b, pin)
            self.assertEqual(
                b["manifest"]["rows"], [r for r in full if r["condition"] == "C13"]
            )
        req = pair_request("test", ["C7", "C5", "C3"], draws=[3, 1])
        b, _ = pairs.prepare_pairs(self.view, req, self.b2)
        self.assertEqual(
            b["manifest"]["rows"],
            [r for r in full if [r["condition"], r["draw"]] in req["versions"]],
        )

    def test_forbidden_before_source(self):
        for split, cs in (
            ("test", ["C15"]),
            ("validation", ["C14"]),
            ("train", ["C0"]),
            ("validation", ["C6"]),
        ):
            with self.assertRaises(ValueError):
                pair_request(split, cs)
        with self.assertRaises(ValueError):
            pair_request("test", ["C0"], draws=[1])
        with patch.object(pairs, "verify_view", side_effect=AssertionError):
            for field, value in (
                ("mode", "Formal"),
                ("protocol", "old"),
                ("batch", "old"),
                ("versions", self.req["versions"][::-1]),
                ("formal_eligible", True),
            ):
                with self.assertRaises(ValueError):
                    pairs.prepare_pairs(None, self.req | {field: value})
            for section, field, value in (
                ("streams", "derivation", "old"),
                ("streams", "purpose", "resampling"),
                ("formal_seeds", "perturbation", [412, 45, 975]),
                ("formal_seeds", "video_resampling", 680111),
            ):
                req = deepcopy(self.req)
                req[section][field] = value
                with self.assertRaises(ValueError):
                    pairs.prepare_pairs(None, req)

    def test_b2_proof(self):
        self.assertEqual(self.b2["freeze"]["weights"], [2 / 31] * 14 + [1 / 31] * 3)
        self.assertEqual(self.b2["training"]["estimate"]["total"], 31)
        self.assertEqual(self.b2["review"]["above"], 2)
        req = pair_request("test", ["C4"], draws=[1])
        with self.assertRaisesRegex(ValueError, "B2"):
            pairs.prepare_pairs(self.view, req)
        for section, field, wrong in (
            ("training", "samples", "wrong"),
            ("training", "split", "validation"),
            ("freeze", "level", "P99.8"),
            ("review", "above", 1),
            ("freeze", "weights", self.b2["freeze"]["weights"][:-1]),
        ):
            b2 = deepcopy(self.b2)
            b2[section][field] = wrong
            with self.assertRaisesRegex(ValueError, "B2"):
                pairs.prepare_pairs(self.view, req, b2)
        b2 = deepcopy(self.b2)
        b2["freeze"]["weights"][3] = float(np.nextafter(b2["freeze"]["weights"][3], 1))
        b2["review"]["freeze"] = digest(b2["freeze"])
        with self.assertRaisesRegex(ValueError, "weights"):
            pairs.replay_pairs(self.view, self.req, self.bundle, self.pin, b2)

    def test_substitute_member_or_layer(self):
        req = pair_request("test", ["C5"], draws=[1], sample_size=2)
        b, pin = pairs.prepare_pairs(self.view, req, self.b2)
        original = deepcopy(b)
        for layer, field in (("observable", "xy"), ("evaluation", "missing")):
            broken = deepcopy(b)
            broken[layer][0][field].flat[0] = not broken[layer][0][field].flat[0]
            with self.assertRaisesRegex(ValueError, layer):
                pairs.replay_pairs(self.view, req, broken, pin, self.b2)
        broken = deepcopy(b)
        broken["observable"][0]["reference"] = broken["evaluation"][0]["reference"]
        with self.assertRaisesRegex(ValueError, "field"):
            pairs.replay_pairs(self.view, req, broken, pin, self.b2)
        b["manifest"]["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "pin"):
            pairs.replay_pairs(self.view, req, b, pin, self.b2)
        with self.assertRaisesRegex(ValueError, "anchor|source_id"):
            pairs.replay_pairs(self.view, req, b, digest(b["manifest"]), self.b2)
        wrong_view = self.view | {"rows": self.view["rows"].copy()}
        wrong_view["rows"][-1] = wrong_view["rows"][-2]
        with self.assertRaises(ValueError):
            pairs.prepare_pairs(wrong_view, req, self.b2)
        out = pairs.replay_pairs(self.view, req, original, pin, self.b2)
        self.assertEqual(len(out["rows"]), 2)

    def test_shortage_preserves_order_and_evidence(self):
        req = pair_request("test", ["C4"], draws=[1], sample_size=3)
        original = pairs.selection.select

        def forced(*args, **kw):
            result = original(*args, **kw)
            if args[3]["source_id"] == self.view["rows"][1]["member"]:
                result.update(
                    state="attempts_exhausted", attempt_count=512, points=[], shortage=1
                )
            return result

        _, pin = pairs.prepare_pairs(self.view, req, self.b2)
        with patch.object(pairs.selection, "select", side_effect=forced) as run:
            with self.assertRaises(pairs.PairBlocked) as caught:
                pairs.prepare_pairs(self.view, req, self.b2)
        failure = caught.exception.failure
        self.assertEqual(run.call_count, 2)
        self.assertEqual(failure["source"]["source_id"], self.view["rows"][1]["member"])
        self.assertEqual(failure["detail"]["N"], 150)
        self.assertEqual(failure["detail"]["attempt_count"], 512)
        self.assertEqual(pairs.prepare_pairs(self.view, req, self.b2)[1], pin)

    def test_c14_exhaustion(self):
        req = pair_request("test", ["C14"], draws=[1])
        # 固定组合强制抽中槽位 0 的五个部位。真实重试逻辑每次都应拒绝。
        with patch.object(pairs.whole_window, "research_stream") as stream:
            stream.return_value.choice.return_value = [
                0,
                11,
                22,
                33,
                44,
                1,
                2,
                3,
                4,
                5,
                6,
            ]
            with self.assertRaises(pairs.PairBlocked) as caught:
                pairs.prepare_pairs(self.view, req)
        failure = caught.exception.failure
        self.assertEqual(len(failure["detail"]), 512)
        self.assertEqual(failure["detail"][-1]["lost"], [0])
        b, pin = pairs.prepare_pairs(self.view, req)
        self.assertEqual(len(pairs.replay_pairs(self.view, req, b, pin)["rows"]), 1)

    def test_rejected_direction_keeps_original(self):
        req = pair_request("test", ["C13"], draws=[2])
        _, before = pairs.prepare_pairs(self.view, req)
        # 非法方向被真实方向核查拒绝。不得把不合格落点放入可观测层。
        with patch.object(pairs.direction_records, "random_angle", return_value=-1.0):
            with self.assertRaises(pairs.PairBlocked) as failed:
                pairs.prepare_pairs(self.view, req)
        reason = failed.exception.failure
        self.assertEqual(reason["source"]["draw"], 2)
        self.assertEqual(reason["source"]["source_id"], self.view["rows"][0]["member"])
        self.assertEqual(reason["detail"]["directions"]["failed"], list(range(150)))
        self.assertEqual(before, pairs.prepare_pairs(self.view, req)[1])
