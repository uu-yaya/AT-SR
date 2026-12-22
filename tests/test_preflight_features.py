"""F07。仅在 F02–F06 合成件上检查 P4 的端点、分母与精度交接。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from utils.experiment import (
    preflight_features as ft,
    preflight_pad as pad,
    preflight_sor as sr,
)
from utils.experiment import preflight_feature_numpy as fv


class Features(TestCase):
    @classmethod
    def setUpClass(cls):
        receipt, pin = pad.fit.seal_calibration(
            pad.synthetic_view("calibrate", "train")
        )
        public, cls.private, anchor = pad.prepare_pad("test", sample_size=2)
        cls.p, cls.k = pad.seal_pad(public, anchor, receipt, pin)
        cls.src = sr.seal_sor(cls.p, cls.k)
        with patch.object(sr, "full_window", wraps=sr.full_window) as added:
            cls.s, cls.h = sr.supplement_sor(*cls.src, cls.p, cls.k)
            cls.added = added.call_count
        cls.f, cls.l = ft.seal_features(cls.s, cls.h, cls.p, cls.k)

    def test_matrix(self):
        self.assertEqual(self.added, 18)
        with patch.object(fv, "reference", side_effect=AssertionError):
            self.assertEqual(len(ft.feature_handoff(self.f, self.l)), 38)

    def test_scores(self):
        report = ft.score_features(self.f, self.l, lambda: self.private)
        self.assertEqual(len(report["members"]), 38)
        self.assertEqual(len(report["rounds"]), 19)
        self.assertIn("C14", report["D14"])
        self.assertEqual(len(report["D11"]), 5)
        self.assertEqual(len(ft.digest(report)), 64)

    def test_d11_d14_denominators_and_replay(self):
        with (
            patch.object(ft.ofmr, "recover", side_effect=AssertionError),
            patch.object(fv, "build_features", side_effect=AssertionError),
            patch.object(fv, "mask_residual_features", side_effect=AssertionError),
            patch.object(sr, "full_window", side_effect=AssertionError),
        ):
            report = ft.score_features(self.f, self.l, lambda: self.private)
            ft.verify_report(report, self.f, self.l, lambda: self.private)
        members = report["members"]
        self.assertEqual(sum("points" in r for r in members), 30)
        self.assertEqual(sum("endpoints" in r for r in members), 18)
        self.assertEqual(sum("residual" in r for r in members), 20)
        self.assertEqual(sum("bias" in r for r in members), 18)
        self.assertGreater(
            sum(r.get("D11", {}).get("modified", 0) for r in report["rounds"]), 0
        )
        for m in members:
            if m["condition"] == "C0":
                self.assertFalse(m["dependent"])
                self.assertNotIn("bias", m)
            if m["condition"] != "C14":
                continue
            bias = m["bias"]
            self.assertGreater(bias["unchanged"], 0)
            self.assertEqual(
                bias["count"], sum(x["eligible"] for x in m["groups"].values())
            )
            self.assertEqual(
                len(m["dependent"]), sum(x["dependent"] for x in m["groups"].values())
            )
            self.assertEqual(
                len(m["precision"]["float64"]["changed"]),
                sum(x["changed"] for x in m["groups"].values()),
            )
            self.assertGreater(m["residual"]["no_endpoints"], 0)
            self.assertEqual(m["residual"]["no_endpoints"], m["residual"]["remaining"])
        self.assertEqual(
            report["D14_notes"],
            dict(C2="no_evaluable_component", C6="no_evaluable_component"),
        )
        self.assertFalse(report["formal_eligible"])
        report["members"][-1]["bias"]["indices"][0][2] += 1
        with self.assertRaisesRegex(ValueError, "Mismatched P4"):
            ft.verify_report(report, self.f, self.l, lambda: self.private)

    def test_refuse_and_restore(self):
        loader = Mock(side_effect=AssertionError)
        bad = dict(self.f, rows=list(self.f["rows"]))
        bad["rows"][0], bad["rows"][1] = bad["rows"][1], bad["rows"][0]
        for seal, pin in [(bad, self.l), (bad, pad._pin(bad))]:
            with self.assertRaises(ValueError):
                ft.score_features(seal, pin, loader)
        for defect in ("weights", "network", "ordinary", "extra"):
            bad = dict(self.f, rows=list(self.f["rows"]))
            row = bad["rows"][2] = deepcopy(self.f["rows"][2])
            if defect == "weights":
                row["result"]["A"]["weights"][0, 0] += 0.125
            elif defect == "network":
                row["result"]["features"]["w/o OFMR"].flat[0] += 4
            elif defect == "ordinary":
                row["full"]["scheme"] = np.asarray("O-FB")
            else:
                row["result"]["truth"] = True
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                ft.score_features(bad, pad._pin(bad), loader)
        loader.assert_not_called()
        bad = dict(self.private, evaluation=list(self.private["evaluation"]))
        bad["evaluation"][0], bad["evaluation"][1] = (
            bad["evaluation"][1],
            bad["evaluation"][0],
        )
        with self.assertRaisesRegex(ValueError, "private order"):
            ft.score_features(self.f, self.l, lambda: bad)
        self.assertEqual(len(ft.feature_handoff(self.f, self.l)), 38)

    def test_crossings(self):
        from utils.experiment.preflight_feature_score import precision

        p = np.zeros(fv.SHAPE)
        q = p.copy()
        p.flat[:3] = [64, 32.0000018, 0]
        q.flat[:3] = [64.000002, 32.0000022, 1e-6]
        report = precision(p, q)
        self.assertEqual(report["only_float64"], [[0, 0, 0, 0]])
        self.assertEqual(report["only_float32"], [[0, 0, 0, 1]])
        q.flat[0] = np.inf
        with self.assertRaises(ValueError):
            precision(p, q)

    def test_cancellation(self):
        from utils.experiment.preflight_feature_score import _fill, _fill_totals

        c0 = self.f["rows"][0]["trace"]
        x = c0["raw"].astype(float)
        miss = np.zeros(x.shape[:-1], bool)
        miss[6, 0, 0] = True
        y = x.copy()
        y[miss] = 0
        z = pad.pad_trace.trace(
            y, observed=c0["observed"] & ~miss, occupied=c0["occupied"]
        )
        z["alarm"] = z["alarm"].copy()
        z["alarm"][[3, 5], 0, 0] = True
        take = np.zeros_like(miss)
        take[[5, 7], 0, 0] = True
        for right, expected in ((-4, 0), (2, 1)):
            off = y.copy()
            off[[5, 7], 0, 0, 0] += [4, right]
            a, b = [ft.ofmr.recover(z, off, take, k) for k in ("M-A", "M-B")]
            self.assertEqual(a["endpoints"].tolist(), [[5, 7]])
            self.assertEqual(a["weights"].tolist(), [[0.5, 0.5]])
            check = ft.ofmr.compare_recovery(a, b)
            self.assertEqual(check["changed"].tolist(), [bool(expected)])
            points = _fill(
                dict(c0, A=a, B=b), dict(missing=miss, reference=x), np.ones(12)
            )
            counts = _fill_totals(points)
            self.assertEqual((counts["modified"], counts["changed"]), (1, expected))
            self.assertEqual(counts["classes"]["same"], 1 - expected)
        self.assertIsNone(_fill_totals([])["share"])
        self.assertIsNone(_fill_totals([])["local_delta"])

    def test_no_endpoints_native_missing_and_handoff(self):
        from utils.experiment.preflight_feature_score import _bias

        item = self.f["rows"][-1]
        result = item["result"]
        self.assertIsNone(result["A"])
        remaining = result["B"]["M_remain"]
        self.assertTrue((result["B"]["endpoints"] == -1).all())
        self.assertFalse(result["B"]["write"].any())
        dep = fv.dependencies(remaining, result["occupied"])
        self.assertTrue(dep.any())
        truth = deepcopy(self.private["evaluation"][-1])
        truth["reference_observed"][remaining] = False
        truth["reference"][remaining] = 0
        self.assertEqual(_bias(result, truth, dep)["count"], 0)
        truth["missing"][:] = False
        self.assertEqual(_bias(result, truth, dep)["count"], 0)
        with self.assertRaisesRegex(ValueError, "Missing C1"):
            ft.seal_features(*self.src, self.p, self.k)
        item = self.f["rows"][2]
        src = item["result"]
        one = ft.feature_window(item["trace"], src["ball"], item["full"])
        self.assertEqual(pad._pin(one), pad._pin(src))
        self.assertEqual(set(one["features"]), {"AT-SR", "w/o OFMR", "w/o RMFM"})
        self.assertFalse(set(one) & {"evaluation", "reference", "condition", "draw"})
        self.assertTrue(all(v.dtype == np.float32 for v in one["features"].values()))

    def test_moving_f03_rows_are_refused(self):
        private = deepcopy(self.private)
        touched = []

        def changing_truth():
            for row, truth in zip(
                private["manifest"]["rows"], self.private["evaluation"], strict=True
            ):
                yield truth
                if row["condition"] == "C14":
                    row["condition"] = "C0"
                    touched.append(row["token"])

        private["evaluation"] = changing_truth()
        try:
            invalid = ft.score_features(self.f, self.l, lambda: private)
        except ValueError as exc:
            self.assertIn("F03", str(exc))
        else:
            self.fail(
                f"C14 rows changed to C0: {len(touched)}, D14 count: "
                f"{sum(g['count'] for g in invalid['D14']['C14'].values())}"
            )
        self.assertEqual(touched, [])
        for scorer in (
            lambda: pad.score_pad(
                self.p,
                self.k,
                lambda: private,
                load_calibration=lambda: self.p["calibration_receipt"],
            ),
            lambda: sr.score_sor(self.s, self.h, self.p, self.k, lambda: private),
        ):
            with self.assertRaisesRegex(ValueError, "F03"):
                scorer()
        self.assertEqual(touched, [])
        valid = ft.score_features(self.f, self.l, lambda: self.private)
        self.assertGreater(sum(g["count"] for g in valid["D14"]["C14"].values()), 0)

    def test_private_material_has_no_live_alias(self):
        from utils.experiment.preflight_pad_score import snapshot_private

        class MutableRows(list):
            def __iter__(self):
                raise AssertionError("must not consume a custom collection")

        for field in ("evaluation", "observable"):
            with self.assertRaisesRegex(ValueError, "F03"):
                snapshot_private(dict(self.private, **{field: MutableRows()}))
        source = deepcopy(self.private)
        snap = snapshot_private(source)
        source["manifest"]["rows"][-1]["condition"] = "C0"
        source["evaluation"][-1]["missing"].fill(False)
        self.assertEqual(snap["manifest"]["rows"][-1]["condition"], "C14")
        self.assertTrue(snap["evaluation"][-1]["missing"].any())
        self.assertFalse(snap["evaluation"][-1]["missing"].flags.writeable)

    def test_sor_private_callback_cannot_change_verified_prediction(self):
        sor, ref = self.src
        expected = sr.score_sor(sor, ref, self.p, self.k, lambda: self.private)
        source, pose = deepcopy(sor), deepcopy(self.p)

        def change_original():
            source["groups"].clear()
            pose["rows"].clear()
            return self.private

        actual = sr.score_sor(source, ref, pose, self.k, change_original)
        self.assertEqual(ft.digest(actual), ft.digest(expected))
        self.assertFalse(source["groups"])
        self.assertFalse(pose["rows"])
