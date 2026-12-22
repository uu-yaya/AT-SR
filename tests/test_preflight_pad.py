"""F05 纯合成跨阶段核验。"""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from utils.experiment import preflight_pad as pad


class PAD(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit, cls.fit_pin = pad.fit.seal_calibration(
            pad.synthetic_view("calibrate", "train")
        )
        cls.batches = {}
        for split in ("test", "validation"):
            public, private, anchor = pad.prepare_pad(split)
            seal, pin = pad.seal_pad(public, anchor, cls.fit, cls.fit_pin)
            cls.batches[split] = public, private, anchor, seal, pin

    def test_handoff(self):
        from utils.experiment.predict.sor import TRACE_KEYS, full_alarm

        for split in self.batches:
            public, private, anchor, seal, pin = self.batches[split]
            traces = pad.verify_full_pad(seal, pin)
            self.assertEqual(len(traces), 43 if split == "test" else 10)
            self.assertEqual(anchor["manifest_pin"], pad.digest(private["manifest"]))
            for row in public["rows"]:
                trace = traces[row["token"]]
                self.assertEqual(set(trace), TRACE_KEYS)
                self.assertEqual(full_alarm(trace).shape, (20, 12, 17))

    def test_offline_matrix(self):
        for split in self.batches:
            public, private, anchor, seal, pin = self.batches[split]
            with (
                patch.object(pad.pad_trace, "trace", side_effect=AssertionError),
                patch.object(pad.pad_baseline, "baseline", side_effect=AssertionError),
                patch.object(pad.fit, "_compute", side_effect=AssertionError),
            ):
                report = pad.score_pad(
                    seal, pin, lambda: private, load_calibration=lambda: self.fit
                )
                count = {k: len(v) for k, v in report["matrix"].items()}
                if split == "test":
                    self.assertEqual(
                        count, {"1.1": 16, "1.2": 13, "1.3B": 13, "1.4": 27}
                    )
                    self.assertEqual(report["p2_test_groups"], 28)
                    self.assertEqual(len(report["paired"]), 3)
                    for pair in report["paired"]:
                        self.assertEqual(len(pair["levels"]), 7)
                else:
                    self.assertEqual(count, {"1.3A": 7})
                pad.verify_report(
                    report,
                    seal,
                    pin,
                    lambda: private,
                    load_calibration=lambda: self.fit,
                )
                report["versions"][0]["metrics"]["B"]["uar"]["denominator"] += 1
                with self.assertRaisesRegex(ValueError, "denominators"):
                    pad.verify_report(
                        report,
                        seal,
                        pin,
                        lambda: private,
                        load_calibration=lambda: self.fit,
                    )

    def test_all_nine_transitions(self):
        from utils.experiment.preflight_pad_score import transitions

        def branch(codes):
            return dict(can=codes > 0, alarm=codes == 2)

        a, b = np.indices((3, 3))
        grid = transitions(branch(a), branch(b), np.ones_like(a, dtype=bool))
        self.assertEqual(grid["counts"], [[1, 1, 1]] * 3)
        self.assertEqual(grid["loss"], 2)
        self.assertEqual(grid["recovered_missed"], 1)
        self.assertEqual(grid["persistent_miss"], 1)
        bad = branch(b)
        bad["alarm"][0, 0] = True
        with self.assertRaises(ValueError):
            transitions(branch(a), bad, np.ones_like(a, dtype=bool))

    def test_refuse_before_truth(self):
        public, private, anchor, seal, pin = self.batches["test"]
        loader = Mock(side_effect=AssertionError)
        with self.assertRaises(ValueError):
            pad.score_pad(seal, None, loader)
        with self.assertRaises(ValueError):
            pad.seal_pad(public, anchor | dict(version="other"), self.fit, self.fit_pin)
        broken = deepcopy(seal)
        broken["rows"][0]["B"]["can"][0, 0, 0] ^= True
        for bad_pin in (pin, pad._pin(broken)):
            with self.assertRaises(ValueError):
                pad.score_pad(broken, bad_pin, loader)
        loader.assert_not_called()
        switches = private["evaluation"][::-1]
        with self.assertRaises(ValueError):
            pad.score_pad(
                seal,
                pin,
                lambda: private | dict(evaluation=switches),
                load_calibration=lambda: self.fit,
            )
        result = pad.score_pad(
            seal, pin, lambda: private, load_calibration=lambda: self.fit
        )
        self.assertIn("reference_scale", result["grouping"])
        full = next(v for v in result["versions"] if v["condition"] == "C4")
        self.assertIn("large", full["members"][0]["groups"])
        self.assertIn("neighbors", full["fixed_peak"])
        for v in result["versions"]:
            if v["condition"] not in {"C0", "C3", "C4"}:
                self.assertIsNone(v["members"][0].get("groups"))
                continue
            groups = v["members"][0]["groups"]
            self.assertEqual(
                sum(x["background"] for x in groups.values()),
                v["metrics"]["B"]["uar"]["denominator"],
            )
            if v["condition"] != "C0":
                self.assertEqual(
                    sum(x["offsets"] for x in groups.values()),
                    v["metrics"]["B"]["rec"]["denominator"],
                )
        with self.assertRaisesRegex(ValueError, "grouping"):
            pad.score_pad(seal, pin, lambda: private)
        self.assertEqual(pad._pin(seal), pin)

    def _reject_resealed(self, bad, reason):
        # 模拟首次生产时即得到错误内容，摘要也与错误副本完全一致。
        forbidden = Mock(side_effect=AssertionError)
        with self.assertRaisesRegex(ValueError, reason):
            pad.score_pad(bad, pad._pin(bad), forbidden, load_calibration=forbidden)
        forbidden.assert_not_called()

    def test_each_original_input(self):
        public, _, _, seal, pin = self.batches["test"]
        bad = deepcopy(seal)
        i = next(i for i, r in enumerate(bad["rows"]) if "A" in r)
        other = deepcopy(public["rows"][i])
        other["xy"][9, 0, 0, 0] += 4
        # 连 A 的全套轨迹和 restricted_id 也重制，保留相同 token。
        bad["rows"][i]["A"] = pad._trace(other, "A")
        self._reject_resealed(bad, "Different A/B source")
        bad["rows"][i]["A"] = deepcopy(seal["rows"][i]["A"])
        for scheme in ("A", "B"):
            z = bad["rows"][i][scheme]
            for field in ("source_frames", "persons", "joints", "restricted_id"):
                with self.subTest(scheme=scheme, field=field):
                    old = z[field]
                    z[field] = (
                        np.asarray("other")
                        if field == "restricted_id"
                        else old[::-1].copy()
                    )
                    self._reject_resealed(bad, "restricted input")
                    z[field] = old
        # B 单独出现时仍受准备侧原观测摘要约束。
        j = next(
            i for i, r in enumerate(bad["rows"]) if "A" not in r and not r["decisions"]
        )
        moved = deepcopy(public["rows"][j])
        moved["frames"] += 1
        bad["rows"][j]["B"] = pad._trace(moved, "B")
        self._reject_resealed(bad, "Source content differs")
        bad["rows"][j]["B"] = deepcopy(seal["rows"][j]["B"])
        pad.verify_pad(bad, pin)

    def test_missing_sweep_and_decisions(self):
        public, _, anchor, seal, pin = self.batches["validation"]
        bad = deepcopy(seal)
        bad["parameters"]["1.3A"] = []
        for rec in bad["rows"]:
            rec["decisions"] = {}
        self._reject_resealed(bad, "PAD parameters 1.3A")
        bad["parameters"]["1.3A"] = deepcopy(seal["parameters"]["1.3A"])
        bad["parameters"]["1.3A"].reverse()
        self._reject_resealed(bad, "PAD parameters 1.3A")
        with patch.object(pad, "_parameters", return_value={"1.3A": []}):
            with self.assertRaisesRegex(ValueError, "PAD parameters 1.3A"):
                pad.seal_pad(public, anchor, self.fit, self.fit_pin)
        pad.verify_pad(seal, pin)

    def test_recheck_embedded_calibration(self):
        _, _, _, seal, pin = self.batches["test"]
        with (
            patch.object(pad.fit, "_compute", side_effect=AssertionError),
            patch.object(pad.pad_components, "variant", side_effect=AssertionError),
            patch.object(pad.pad_trace, "trace", side_effect=AssertionError),
            patch.object(pad.pad_baseline, "baseline", side_effect=AssertionError),
        ):
            bad = deepcopy(seal)
            rec = bad["calibration_receipt"]
            self.assertEqual((len(rec["thresholds"]), len(rec["boundaries"])), (25, 2))
            for section in ("thresholds", "boundaries"):
                with self.subTest(section=section):
                    rec[section][0]["threshold"] += 1
                    self._reject_resealed(bad, "Damaged calibration")
                    rec[section][0] = deepcopy(self.fit[section][0])
            item = rec["thresholds"][0]
            item["threshold"] += 1
            rec["index"][item["key"]] = pad.digest(item)
            bad["calibration_pin"] = pad.digest(
                {k: rec[k] for k in ("contract", "index")}
            )
            self._reject_resealed(bad, "Changed calibration index")
            bad = deepcopy(seal)
            bad["parameters"]["1.2"][0]["threshold"] = 0.0
            self._reject_resealed(bad, "PAD parameters 1.2")
            bad["parameters"] = deepcopy(seal["parameters"])
            bad["parameters"]["1.3B"][1:] = reversed(bad["parameters"]["1.3B"][1:])
            self._reject_resealed(bad, "PAD parameters 1.3B")
            bad["parameters"] = deepcopy(seal["parameters"])
            pad.verify_pad(bad, pin)

    def test_peaks_with_context(self):
        _, _, _, seal, pin = self.batches["test"]
        bad = deepcopy(seal)
        for name in ("MedSub", "ScaleNorm"):
            with self.subTest(name=name):
                records = [
                    r["decisions"][name] for r in bad["rows"] if name in r["decisions"]
                ]
                branch = next(b for b in records if b["alarm"].any())
                saved = deepcopy(branch)
                branch["selected"][:] = False
                branch["alarm"][:] = False
                self._reject_resealed(bad, "ablation peak")
                branch.update(saved)
                for edge in (0, -1):
                    b = next(d for d in records if d["selected"][edge].any())
                    p, j = np.argwhere(b["selected"][edge])[0]
                    prior = b["edge_scores"][edge, p, j]
                    b["edge_scores"][edge, p, j] = b["scores"][edge, p, j] + 1
                    self._reject_resealed(bad, "ablation peak")
                    b["edge_scores"][edge, p, j] = prior
        pad.verify_pad(bad, pin)
