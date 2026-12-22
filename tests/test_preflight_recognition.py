"""F10。只创建一次 F02–F09 夹具，独立核对原件、顺序、实参、替身和故障恢复。"""

from copy import deepcopy
import sys
import unittest
from unittest.mock import patch

import numpy as np

from utils.experiment import preflight_recognition as rec, preflight_pad as pad
from utils.experiment import preflight_recognition_stub as model
from utils.experiment.preflight_source_volleyball import ordered_members
from utils.experiment.preflight import digest


class Recognition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, {"torch": None, "mpgcn": None}):
            cls.seal, cls.pin, cls.context = rec.synthetic_recognition(
                with_sources=True
            )
        cls.identity, cls.identity_pin = cls.context["identity"]
        cls.run_id = cls.context["run_id"]

    def issue(self, scope, previous=None, stub=None):
        return rec.seal_recognition(
            *self.context["ticket"],
            self.identity,
            self.identity_pin,
            run_id=self.run_id,
            scope=scope,
            previous=previous,
            stub=stub or rec.RecognitionStub(self.identity),
        )

    def test_full_inventory_and_independent_projection(self):
        with patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError):
            doc = rec.verify_recognition(self.seal, self.pin)
            self.assertEqual(
                len(
                    rec.verify_recognition(self.seal, self.pin, scope="intervals")[
                        "pieces"
                    ]
                ),
                48,
            )
            plan = rec.timing_plan(self.seal, self.pin)
        self.assertEqual(doc["members"], list(ordered_members("test")))
        self.assertEqual(doc["feature_pin"], self.context["features"][1])
        self.assertEqual(
            doc["manifest_pin"], digest(self.context["private"]["manifest"])
        )
        self.assertEqual(doc["counts"], dict(F07=19, F06=6, C13=3))
        self.assertEqual(
            (self.seal["actual_records"], self.seal["symbolic_records"]), (99, 132264)
        )
        self.assertEqual(self.seal["calls"], 8316)
        self.assertEqual(
            (len(doc["pieces"]), len({p["method"] for p in doc["pieces"].values()})),
            (99, 10),
        )
        for name, p in doc["pieces"].items():
            self.assertEqual(p["scores"].shape, (1337, 8))
            self.assertEqual(len(set(p["inputs"])), 1337)
            self.assertEqual(p["inputs"][0], model.tensor_id(p["cases"][0]["features"]))
            self.assertEqual(p["cases"][0]["member"], doc["members"][0])
            self.assertNotIn("label", p["cases"][0])
            self.assertIn(name.split(":")[0], p["method"])
        self.assertEqual(plan["batch_size"], 16)
        for i, row in enumerate(plan["rounds"], 1):
            key = f"AT-SR:C5:{i}"
            self.assertEqual(
                row,
                dict(
                    piece=key,
                    draw=i,
                    members=doc["members"],
                    input_id=doc["pieces"][key]["input_id"],
                ),
            )

    def test_both_orders_and_zero_hit(self):
        for a, b, n, m in [("4.4", "4.5", 72, 27), ("4.5", "4.4", 43, 56)]:
            with self.subTest(start=a):
                first = self.issue(a)
                self.assertEqual(len(first[0]["new"]), n)
                final = self.issue(b, first)
                self.assertEqual(len(final[0]["new"]), m)
                self.assertEqual(final[0]["calls"], 84 * m)
                self.assertEqual(final[0]["pins"], self.seal["pins"])
                del first, final
        with patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError):
            hit, _ = self.issue("all", (self.seal, self.pin))
        self.assertEqual((hit["calls"], hit["new"], len(hit["reused"])), (0, [], 99))

    def test_physical_windows_and_variants(self):
        pieces = self.seal["pieces"]
        upstream = {
            item["result"]["token"]: item["result"]
            for item in self.context["features"][0]["rows"]
        }
        for name, p in pieces.items():
            case = p["cases"][0]
            self.assertTrue(
                np.array_equal(case["features"], case["built"].astype(np.float32))
            )
            if case["token"] in upstream:
                original = upstream[case["token"]]
                self.assertEqual(case["upstream_sha256"], original["upstream_sha256"])
                if p["method"] in original["features"]:
                    np.testing.assert_array_equal(
                        case["features"], original["features"][p["method"]]
                    )

        def window(method, c="C5"):
            return pieces[f"{method}:{c}:1"]["cases"][0]

        full = window("AT-SR")
        for method in ("w/o ITRC", "w/o SCG", "w/o OFMR"):
            alt = window(method)
            np.testing.assert_array_equal(alt["raw"], full["raw"])
            self.assertTrue((alt["features"] != full["features"]).any())
        # O0 指向相邻两帧。消融后重新计算结构证据和门控。
        adjacent = window("w/o ITRC")
        self.assertNotEqual(adjacent["evidence_sha256"], full["evidence_sha256"])
        at, person, joint = adjacent["candidate_idx"][adjacent["available"], 1:].T
        self.assertTrue(len(at) > 0)
        trace = next(
            row["B"]
            for row in self.context["pad"][0]["rows"]
            if row["token"] == full["token"]
        )
        tmp = trace["temporary"]
        np.testing.assert_array_equal(
            adjacent["candidate_xy"][adjacent["available"]],
            (tmp[at - 1, person, joint] + tmp[at + 1, person, joint]) / 2,
        )
        all_write = window("w/o SCG")
        self.assertEqual(all_write["accepted"].sum(), full["available"].sum())
        ofmr = window("w/o OFMR")
        for key in ("xoff", "endpoints", "weights", "post_valid", "M_remain"):
            np.testing.assert_array_equal(ofmr[key], full[key])
        left, right = window("AT-SR", "C14"), window("w/o RMFM", "C14")
        np.testing.assert_array_equal(left["coordinates"], right["coordinates"])
        self.assertTrue((left["features"] != right["features"]).any())
        self.assertFalse(window("Miss-Only")["accepted"].any())
        self.assertFalse(window("Mask-Only", "C1")["write"].any())
        self.assertFalse(pieces["Clean-Ref:C0"]["cases"][0]["accepted"].any())
        self.assertNotEqual(
            window("AT-SR", "C4")["token"], window("AT-SR", "C13")["token"]
        )
        self.assertNotIn(window("AT-SR", "C13")["token"], upstream)

    def test_wrong_execution_object_or_actual_input(self):
        for field in ("model", "buffers", "state_sha256"):
            stub = rec.RecognitionStub(self.identity)
            setattr(stub, field, "0" * 64)
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "Execution object"),
            ):
                self.issue("timing", stub=stub)
            self.assertEqual(stub.calls, 0)
        with self.assertRaises(ValueError):
            self.issue("timing", stub=object())
        original = rec.RecognitionStub.receive

        def change(stub, batch):
            batch[0].flat[0] += 100
            return original(stub, batch)

        with (
            patch.object(rec.RecognitionStub, "receive", change),
            self.assertRaisesRegex(ValueError, "received"),
        ):
            self.issue("timing")
        self.assertEqual(self.context["ticket"][1], pad._pin(self.context["ticket"][0]))

    def test_damaged_prior_blocks_without_recompute_and_repair(self):
        name = "AT-SR:C13:1"
        original = self.seal["pieces"][name]
        for field in ("inputs", "scores", "method", "cases"):
            changed = deepcopy(original)
            if field == "inputs":
                changed[field][0] = changed[field][1]
            elif field == "scores":
                changed[field][0, 0] += 10
            elif field == "method":
                changed[field] = "Unrepaired"
            else:
                changed[field][0]["token"] = "0" * 64
            prior = self.seal | {"pieces": self.seal["pieces"] | {name: changed}}
            with (
                self.subTest(field=field),
                patch.object(
                    rec.RecognitionStub, "receive", side_effect=AssertionError
                ),
                self.assertRaisesRegex(ValueError, "Damaged prediction"),
            ):
                self.issue("all", (prior, self.pin))
        self.assertEqual(
            len(rec.verify_recognition(prior, self.pin, scope="intervals")["pieces"]),
            48,
        )
        lost = self.seal | {"pieces": self.seal["pieces"].copy()}
        del lost["pieces"][name]
        with self.assertRaises(ValueError):
            rec.verify_recognition(lost, self.pin)
        self.assertEqual(len(rec.verify_recognition(self.seal, self.pin)["pieces"]), 99)

    def test_independent_handoff_snapshots(self):
        name = "AT-SR:C5:1"
        first = self.issue("timing")
        projected = rec.verify_recognition(*first, scope="timing")
        projected["pieces"][name]["scores"][0, 0] += 10
        projected["pieces"][name]["cases"][0]["features"].flat[0] += 10
        projected["members"][0] = "different"
        rec.verify_recognition(*first, scope="timing")
        second, _ = self.issue("timing", first)
        second["pieces"][name]["cases"][0]["weights"].flat[0] += 10
        second["pieces"][name]["scores"][0, 0] += 10
        rec.verify_recognition(*first, scope="timing")
        first[0]["pieces"][name]["cases"][0]["raw"].flat[0] += 10
        self.assertEqual(pad._pin(self.context["ticket"][0]), self.context["ticket"][1])
        self.assertEqual(self.issue("timing")[1], first[1])
        c13 = self.context["ticket"][0]["cases"]["AT-SR:C13:1"][0]
        upstream = next(
            x for x in self.context["pad"][0]["rows"] if x["token"] == c13["token"]
        )
        self.assertFalse(np.shares_memory(c13["ball"], upstream["ball"]))
        self.assertFalse(np.shares_memory(c13["observed"], upstream["B"]["observed"]))

    def test_tiny_flip_requires_independent_cold_evidence(self):
        zero = np.zeros(model.SHAPE, np.float32)
        same = zero.copy()
        values = np.eye(2, 8, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "identical"):
            rec.review_flip(zero, same, values, self.identity_pin)
        for n in range(1, 10):
            tiny = zero.copy()
            tiny.flat[0] = n * 1e-7
            _, scores = rec.RecognitionStub(self.identity).receive([zero, tiny])
            if scores[0].argmax() != scores[1].argmax():
                break
        self.assertNotEqual(scores[0].argmax(), scores[1].argmax())

        def repeat():
            return rec.cold_pair(
                zero,
                tiny,
                self.identity,
                self.identity_pin,
                run_id=self.run_id,
                stub=rec.RecognitionStub(self.identity),
            )

        a, b = repeat(), repeat()
        for bad in (None, True, [a, a], [a, (b[0], "0" * 64)]):
            with self.assertRaises(ValueError):
                rec.review_flip(zero, tiny, scores, self.identity_pin, replay=bad)
        self.assertTrue(
            rec.review_flip(zero, tiny, scores, self.identity_pin, replay=[a, b])
        )
