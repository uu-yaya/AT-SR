"""F12 同批合成来源。预登记在先，禁用前向和检测后验证重放。"""

from copy import deepcopy
import json
import sys
from unittest import TestCase
from unittest.mock import patch

from utils.experiment import preflight_presentation as p
from utils.experiment.preflight import digest
from utils.io import read


class Presentation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = p.register_presentation()
        with patch.dict(sys.modules, {"torch": None, "mpgcn": None}):
            R, K, context = p.recognition.synthetic_recognition(with_sources=True)
            cls.f11 = p.scoring.score_recognition(R, K, lambda: context["private"])
            source = context["pad"][0]
            public, private, anchor = p.pad.prepare_pad("validation")
            pad = p.pad.seal_pad(
                public, anchor, source["calibration_receipt"], source["calibration_pin"]
            )
            validation = dict(pad=pad, sor=p.sor.seal_sor(*pad), private=private)
            cls.args = (*cls.rules, R, K, *cls.f11)
            cls.sources = dict(context=context, validation=validation)
            cls.report, cls.pin = p.build_presentation(*cls.args, **cls.sources)

    def test_catalog_and_evidence(self):
        report = self.report
        self.assertEqual(report["inventory"]["kinds"], {"图": 17, "表": 20})
        self.assertEqual(
            report["inventory"]["groups"], dict(A=3, B=4, C=7, D=12, E=4, F=7)
        )
        self.assertFalse(
            report["rendered"] or report["measured"] or report["formal_eligible"]
        )
        self.assertEqual(set(report["items"]), set(self.rules[0]["catalog"]))
        for uid, row in report["items"].items():
            with self.subTest(uid=uid):
                self.assertTrue(row["values"])
                self.assertEqual(digest(row["values"]), row["value_pin"])
                refs = row["sources"]
                self.assertTrue(refs["pieces"] or refs["windows"] or refs["training"])
                for w in refs["windows"]:
                    self.assertEqual(len(w["members"]), 1)
                for key in refs["pieces"]:
                    self.assertEqual(
                        report["pieces"][key]["members_sha256"],
                        digest(report["members"]),
                    )
        training = report["items"]["weight-stability"]["values"]
        self.assertEqual(len(training["leave_one_out"]), 31 * 6)
        self.assertFalse(training["evidence"]["observed_videos"])
        frozen = report["items"]["joint-sampling"]["values"]["freeze"]
        self.assertEqual(
            next(x["weights"] for x in training["levels"] if x["level"] == "P99.9"),
            frozen["weights"],
        )
        d3 = report["items"]["threshold-transfer"]["values"]
        self.assertEqual(d3["valid_videos"], 1)
        self.assertEqual(sum(bool(v["reason"]) for v in d3["videos"]), 15)
        self.assertIsNone(d3["upper_reference_pct"])

    def test_scope_not_just_counts(self):
        entries = self.report["items"]
        a = entries["amplitude-endpoints"]["sources"]["windows"]
        self.assertEqual(len(a), 27)
        self.assertEqual(
            {x["condition"] for x in a}, set(p.pad._AMPLITUDE) | {"C5", "C6"}
        )
        d14 = entries["residual-error"]["sources"]
        self.assertEqual({x["condition"] for x in d14["windows"]}, {"C2", "C6", "C14"})
        self.assertEqual([x["condition"] for x in d14["references"]], ["C0"])
        expected = {
            "recognition-main": 50,
            "recognition-controls": 45,
            "prediction-states": 49,
            "recognition-ablation": 36,
            "module-scope": 36,
            "confusion-c5": 7,
            "endpoint-predictions": 19,
            "missing-examples": 16,
            "repair-predictions": 13,
        }
        for uid, n in expected.items():
            self.assertEqual(len(entries[uid]["sources"]["pieces"]), n)
        main = entries["recognition-main"]["sources"]["pieces"]
        self.assertEqual(
            {k for k in main if k.endswith(":C0")}, {"AT-SR:C0", "Clean-Ref:C0"}
        )
        self.assertEqual(
            {k.split(":")[1] for k in main}, {f"C{i}" for i in (*range(8), 13)}
        )
        self.assertEqual(
            entries["fill-modified"]["values"]["point_links"],
            digest(entries["endpoint-predictions"]["values"]["geometry"]),
        )
        links = entries["endpoint-predictions"]["values"]["geometry"]["members"]
        c6 = [
            dict(token=r["token"], d14=r["d14"])
            for r in links
            if r["condition"] == "C6"
        ]
        self.assertEqual(len(c6), 3)
        self.assertEqual(
            entries["residual-error"]["values"]["point_links"]["18"], digest(c6)
        )
        for panel in ("19a", "19b"):
            self.assertEqual(
                entries["residual-error"]["values"]["point_links"][panel],
                digest(entries["missing-examples"]["values"][panel]),
            )

    def test_replay_without_generation(self):
        with (
            patch.dict(sys.modules, {"torch": None, "mpgcn": None}),
            patch.object(
                p.recognition.RecognitionStub, "receive", side_effect=AssertionError
            ),
            patch.object(p.pad.pad_trace, "trace", side_effect=AssertionError),
            patch.object(p.pad.fit, "_compute", side_effect=AssertionError),
            patch.object(p.sor.sor_writeback, "compute", side_effect=AssertionError),
            patch.object(p.features, "_render", side_effect=AssertionError),
        ):
            snapshot = json.loads(json.dumps(self.report, allow_nan=False))
            verified = p.verify_presentation(
                snapshot, self.pin, *self.args, **self.sources
            )
            self.assertEqual(digest(verified), self.pin)
            bad = deepcopy(self.report)
            item = bad["items"]["detection-examples"]
            refs = item["sources"]["windows"]
            refs[0]["members"] = refs[1]["members"]
            with self.assertRaisesRegex(ValueError, "Different presentation"):
                p.verify_presentation(bad, digest(bad), *self.args, **self.sources)

    def test_rules_and_scope(self):
        rules = deepcopy(self.rules[0])
        rules["policies"]["C2"]["start"][-1] = 14
        with patch.object(
            p.recognition, "verify_recognition", side_effect=AssertionError
        ):
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                p.build_presentation(
                    rules, digest(rules), *self.args[2:], **self.sources
                )
        with self.assertRaises(ValueError):
            p.verify_presentation(self.report, None, *self.args, **self.sources)
        context = self.sources["context"]
        sources = self.sources | dict(
            context=context | dict(features=(context["features"][0], "mismatch"))
        )
        with self.assertRaisesRegex(ValueError, "Different F10"):
            p.build_presentation(*self.args, **sources)
        with patch.object(p.items, "select_repairs", side_effect=AssertionError):
            report = self.args[4]
            with self.assertRaises(ValueError):
                p.build_presentation(
                    *self.args[:4],
                    report | dict(figure20=report["figure20"][:-1]),
                    self.args[5],
                    **self.sources,
                )

    def test_preview(self):
        args = (self.report, self.pin, *self.rules)
        uid = "prediction-states"
        color = p.preview_change(*args, "color", item=uid)
        self.assertEqual(
            color["reuse_value_pin"], self.report["items"][uid]["value_pin"]
        )
        change = p.preview_change(*args, "denominator")
        self.assertTrue(change["requires_registration"])
        self.assertEqual([r["denominator"] for r in change["original"]], [1337] * 3)
        token = self.report["pieces"]["AT-SR:C5:1"]["tokens"][0]
        affected = p.preview_change(*args, "input", token=token)["affected"]
        self.assertIn("endpoint-predictions", affected)
        self.assertIn("amplitude-endpoints", affected)
        self.assertNotIn("residual-error", affected)
        spec = read(p.pad.ROOT / "experiments/examples/presentation-c5-flips.json")
        proposal = p.preview_change(*args, "addition", extension=spec)
        self.assertEqual(proposal["affected"], ["c5-flips"])
        self.assertEqual(proposal["original"], change["original"])
        spec["additions"][0]["analysis"]["selection"] = "best-net"
        with self.assertRaises(ValueError):
            p.preview_change(*args, "addition", extension=spec)
        self.assertEqual(len(self.report["items"]), 37)


class Selection(TestCase):
    def select(self, groups):
        rows = []
        pools = []
        roster = [[1, 100], [1, 200]]
        for c in ("C5", "C6"):
            for d in (1, 2, 3):
                samples = groups.get((c, d), [("111", 0), ("111", 0)])
                codes = [code for code, _ in samples]
                cases = [
                    dict(
                        index=i,
                        token=str(i),
                        member=str(i),
                        nme_off=dict(delta=x, points=[], local_indices=[]),
                    )
                    for i, (_, x) in enumerate(samples)
                ]
                rows.append(dict(condition=c, draw=d, codes=codes, cases=cases))
                pools.append(
                    dict(
                        condition=c, draw=d, **p.scoring.cases._population(codes, cases)
                    )
                )
        return rows, pools, roster

    def test_density_fallback_and_threshold(self):
        rounds = [
            dict(condition=f"C{c}", draw=d, common=0)
            for c in range(3, 8)
            for d in (1, 2, 3)
        ]
        gate = 0.18359375
        density = dict(samples=[], cases={}, threshold=gate, lines=[-1e-6, 0, 1e-6])
        self.assertEqual(
            p.items._density(density, rounds)["reason"], "no_common_candidates"
        )
        rounds[0]["common"] = 2
        density.update(
            condition="C3",
            samples=[dict(condition="C3", draw=1, ext=gate, gain=g) for g in (-1, 0)],
        )
        result = p.items._density(density, rounds)
        self.assertEqual(result["per_class"], dict(harmful=1, neutral=1))
        self.assertEqual(sum(map(sum, result["counts"])), 2)
        self.assertEqual(result["rejected"], 2)
        with self.assertRaises(ValueError):
            p.items._density(density, rounds[:-1])

    def test_priorities_ties_empty_and_damage(self):
        opt = p.items.select_repairs
        a = [("101", -1), ("001", -3)]
        b = [("100", -1), ("000", 0)]
        both = [("101", -1), ("100", -2)]
        self.assertEqual(
            opt(*self.select({("C5", 2): both, ("C6", 1): both}))["shared_condition"],
            "C5",
        )
        self.assertEqual(
            opt(*self.select({("C5", 1): a, ("C6", 2): both}))["shared_condition"], "C6"
        )
        choice = opt(*self.select({("C5", 1): a, ("C6", 2): b}))
        self.assertIsNone(choice["shared_condition"])
        self.assertEqual(choice["chosen"]["corrected"]["selected"], 0)
        self.assertEqual(choice["chosen"]["still_wrong"]["condition"], "C6")
        empty = opt(*self.select({("C5", 1): [("101", 0), ("100", None)]}))
        self.assertEqual(len(empty["populations"]), 6)
        self.assertTrue(
            all(
                not v["selected"] and v["reason"] == "no_eligible_clip"
                for v in empty["chosen"].values()
            )
        )
        rows, pools, roster = self.select({("C5", 1): both, ("C6", 1): both})
        rows[0]["cases"] = []
        with self.assertRaises(ValueError):
            opt(rows, pools, roster)
