"""F12 合成同件重合、损坏和双边界反例。"""

import json
import sys
import unittest
from unittest.mock import patch
import numpy as np

with patch.dict(sys.modules, {"torch": None, "mpgcn": None}):
    from utils.experiment import preflight_presentation_overlap as ov
    from utils.experiment import (
        preflight_recognition as rec,
        preflight_features as ft,
        preflight_scoring as sc,
    )


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seal, pin, ctx = rec.synthetic_recognition(with_sources=True)
        cls.rec = rec.verify_recognition(seal, pin)
        cls.features = ctx["features"][0]
        cls.private = ctx["private"]
        cls.report7 = ft.score_features(*ctx["features"], lambda: cls.private)
        cls.report11, _ = sc.score_recognition(seal, pin, lambda: cls.private)

    def check_all(self):
        with (
            patch.dict(sys.modules, {"torch": None, "mpgcn": None}),
            patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError),
            patch.object(ov.fv, "build_features", side_effect=AssertionError),
            patch.object(ov.fv, "reference", side_effect=AssertionError),
        ):
            return ov.crosscheck(
                self.features, self.report7, self.rec, self.report11, self.private
            )

    def test_common_windows(self):
        result = self.check_all()
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["18"]["rounds"]), 6)
        self.assertTrue(
            all(
                r["materialized"] == 1 and r["predictions"] == 1337
                for r in result["18"]["rounds"]
            )
        )
        self.assertEqual(
            [len(result[k]["members"]) for k in ("18", "19a", "19b")], [6, 3, 3]
        )
        self.assertEqual(len(result["19a"]["selected"]["pairs"]), 19)
        self.assertEqual(
            [q["label"] for q in result["19b"]["selected"]["components"]],
            list(ov.PRIORITY),
        )
        pairs = result["19a"]["selected"]["pairs"]
        self.assertIsNotNone(pairs[18]["displacement_px"])
        self.assertEqual(pairs[18]["motion"], {"V_1": None, "M_1": None})
        for x in result["18"]["members"]:
            self.assertEqual(x["artificial"] + x["native"], x["explicit"])
            self.assertLessEqual(x["evaluable"], x["artificial"])
        for x in result["19b"]["members"]:
            self.assertEqual(
                x["d14"]["eligible"], sum(x["d14"]["group_counts"].values())
            )

    def test_same_count_different_point(self):
        def member(c):
            return next(
                r
                for r in self.report7["members"]
                if r["condition"] == c and r["draw"] == 3
            )

        point = member("C6")["points"][0]
        part = next(r for r in self.report11["table62"] if r["module"] == "OFMR")
        gap = part["rounds"][2]["cases"][0]["figure18a"]["missing"][0]
        bias = member("C14")["bias"]
        for target, key, value in [
            (point, "weights", [point["weights"][0] + 0.01, point["weights"][1]]),
            (point, "frame", point["frame"] + 1),
            (gap, "slot", gap["slot"] + 1),
            (bias, "indices", bias["indices"][::-1]),
            (bias, "post", [bias["post"][0] + 0.5, *bias["post"][1:]]),
            (member("C2"), "persons", member("C2")["persons"][::-1]),
            (self.report11, "recognition_pin", "x" * 64),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(target, {key: value}),
                self.assertRaises(ValueError),
            ):
                self.check_all()
        self.assertIsNotNone(self.check_all()["19b"]["selected"])

    def test_later_damage_blocks_all(self):
        for method in (
            "AT-SR:C14:3",
            "w/o RMFM:C14:3",
            "Mask-Only:C2:3",
            "w/o OFMR:C5:3",
        ):
            x = self.rec["pieces"][method]["cases"][0]
            data = x["features"].copy()
            data[0, 0, 0, 0, 0] += 1.0
            with (
                self.subTest(method=method),
                patch.dict(x, features=data),
                self.assertRaises(ValueError),
            ):
                self.check_all()
        x = self.rec["pieces"]["Mask-Only:C2:3"]["cases"][0]
        built = x["built"].copy()
        ij = np.unravel_index(np.argmax(built), built.shape)
        built[ij] = np.nextafter(built[ij], np.inf)
        self.assertTrue(np.array_equal(built.astype(np.float32), x["features"]))
        with patch.dict(x, built=built), self.assertRaises(ValueError):
            self.check_all()
        self.assertIsNotNone(self.check_all()["19a"]["selected"])


class SelectionTests(unittest.TestCase):
    def test_double_boundary(self):
        valid = ov.fv.defined(np.ones(12, bool))
        slots = np.arange(12)[::-1]
        missing = np.zeros((20, 12, 17), bool)
        for j, a in enumerate((1, 13, 0, 14, 2, 13, 3)):
            missing[a : a + (4 if j == 6 else 5), 0, j] = True
        observed = ~missing
        observed[1, 0, 4] = False
        valid[3, 0, 17, 5] = False
        accepted, rejected = ov.boundary_candidates(missing, observed, valid, slots)
        self.assertEqual(accepted, [[11, 0, 1], [11, 1, 13]])
        self.assertEqual(
            [p["reason"] for p in rejected],
            ["boundary_outside_0_17"] * 2
            + ["unobserved_neighbor", "undefined_boundary", "length"],
        )
        valid[1, 0, 0, 0] = False
        self.assertEqual(
            ov.boundary_candidates(missing, observed, valid, slots)[0], [[11, 1, 13]]
        )

    def test_no_example_and_ties(self):
        valid = np.zeros(ov.fv.SHAPE[:-1], bool)
        art = np.zeros((20, 12, 17), bool)
        art[3, 0, 2] = True
        clean = dict(occupied=np.ones(12, bool), persons=np.arange(12))
        sample, rejected = ov._residual(clean, {}, art, valid)
        self.assertIsNone(sample)
        self.assertEqual(rejected, [[0, 2, 3]])
        rows = [
            (
                dict(
                    draw=d,
                    anchor=a,
                    video=v,
                    member=str(i),
                    token=str(i),
                    condition="C14",
                    index=i,
                ),
                None,
            )
            for i, (d, v, a) in enumerate([(2, 1, 0), (1, 2, 3), (1, 1, 5), (1, 1, 3)])
        ]
        empty = ov._finish(rows, "no_evaluable_component")
        self.assertIsNone(empty["selected"])
        self.assertEqual(empty["reason"], "no_evaluable_component")
        self.assertEqual(empty["summary"]["excluded"], 4)
        picks = ov._finish([(x, dict(point=[1, 2, 3])) for x, _ in rows], "empty")
        self.assertEqual(picks["selected"]["token"], "3")

    def test_opposite_endpoints_cancel(self):
        raw = np.zeros((3, 1, 1, 2))
        xoff = raw.copy()
        xoff[:, 0, 0, 0] = [2.0, 0.0, -2.0]
        full = dict(
            raw=raw,
            xoff=xoff,
            idx=np.array([[0, 1, 0, 0]]),
            endpoints=np.array([[0, 2]]),
            weights=np.array([[0.5, 0.5]]),
            coordinates=raw,
            write=np.array([False, True, False])[:, None, None],
            source_frames=np.arange(100, 103),
            persons=np.array([5]),
        )
        control = dict(coordinates=raw)
        truth = dict(missing=full["write"])
        detail = dict(figure18a=ov.cases._endpoints(control, full, truth))
        point = dict(
            index=0,
            t=1,
            slot_index=0,
            joint=0,
            slot=5,
            frame=101,
            written=True,
            changed=False,
            endpoints=[0, 2],
            weights=[0.5, 0.5],
            modified=True,
            A=[0.0, 0.0],
            B=[0.0, 0.0],
            delta=0.0,
        )
        result = ov._figure18([point], full, control, truth, detail)
        self.assertEqual(
            (result["modified_endpoints"], result["used"], result["changed"]), (2, 1, 0)
        )
        self.assertEqual(result["cancelled"], [0])
