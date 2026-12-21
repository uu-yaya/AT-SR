"""V09 独立手算、合成跨用途复用及逐件故障。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from tests import test_input_batches
from tests import test_pad_verify
from tests.test_sor_blce import critical
from tests.test_sor_candidates import window
from tests.test_sor_offsets import prepare, predict, score
from utils.experiment.inputs.build import fingerprint
from utils.experiment.predict.pad_trace import trace
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict import sor_gates as policy
from utils.experiment.scoring import sor_gates as gates
from utils.io import read


def source(case):
    b = test_input_batches.InputBatches()
    b.setUp()
    case.addCleanup(b.doCleanups)
    b.xy[:, 0, :, 0] += np.arange(17) * 0.4
    b.xy[6, 0, 1, 0] += 60
    b.as_test((1000, 200))
    b.start("C0", stage="--missing-manifests")
    clean = b.ref
    b.start("C4", "C5", "C6")
    names = ["C0", "C4", "C5", "C6"]
    batch = b.batch(names, clean, b.ref)
    f = test_pad_verify.VerifyPAD()
    f.cfg = b.base / "pad.yaml"
    f.receipt = next(b.base.rglob(fingerprint(batch) + ".json"))
    return (
        f,
        f.predict(f.prepare(*names, schema="atsr.pad.baseline.v1", purpose="1.2")),
        names,
    )


class Decisions(TestCase):
    def verify(self, z, method):
        alarm = full_alarm(z)
        data = policy.compute(z, alarm, method)
        gates.check(z, alarm, data, method)
        return data

    def test_strict(self):
        z = critical()
        for method in ("limb", "full", "retain"):
            d = self.verify(z, method)
            self.assertEqual(d["ext"].tolist(), [0.18359375000000006, 0.18359375])
            self.assertEqual(d["decision"].tolist(), [True, False])
            self.assertEqual(d["branch"].tolist(), ["limb", "limb"])
            for field in (
                "decision",
                "accepted",
                "changed",
                "after_offsets",
                "observed",
                "occupied",
                "candidate_xy",
            ):
                a = d[field].copy()
                a.flat[0] = not a.flat[0] if a.dtype == bool else -42.0
                with self.assertRaises(ValueError):
                    gates.check(z, full_alarm(z), dict(d, **{field: a}), method)

    def test_zero_and_empty(self):
        self.assertIsNone(gates.metrics(0, 0, 0, 0, 0, 0, 0)["sec"])
        self.assertEqual(gates.metrics(4, 0, 0, 0, 0, 0, 400)["sec"], 0)
        x = window()
        x[6, 0, 7, 0] = 100
        d = self.verify(trace(x), "full")
        self.assertFalse(d["available"].any())
        x[:, 0, 0, 1] = 90
        x[6, 0, 0, 0] += 120
        z = trace(x)
        a = self.verify(z, "limb")
        b = self.verify(z, "full")
        self.assertEqual(a["branch"].tolist(), ["F1"])
        self.assertEqual(b["branch"].tolist(), ["head_shoulders"])
        x[6, 0, 5:7] = 0
        z = trace(x)
        for method, accept in (("full", True), ("limb", True), ("retain", False)):
            d = self.verify(z, method)
            self.assertEqual(d["decision"].tolist(), [accept])
            self.assertEqual(d["branch"].tolist(), ["F1" if accept else "F2"])

    def test_signed_identity_with_missed_offset(self):
        for fallback in (True, False):
            x = window()
            x[6, 0, 7, 0] = 100
            x[:, 0, 0, 0] = 130
            x[6, 0, 0, 0] = 90
            if fallback:
                x[6, 0, 5:7] = 0
            z = trace(x)
            z["persons"] = np.array([8])
            off = np.zeros_like(z["observed"])
            off[6, 0, 0] = True
            off[1, 0, 2] = True
            origin = x.copy()
            origin[6, 0, 0, 0] = 130
            origin[1, 0, 2, 0] += 8
            truth = dict(
                offset=off,
                reference=origin,
                missing=np.zeros_like(off),
                reference_observed=z["observed"],
            )
            methods = ("retain" if fallback else "limb", "full")
            outputs = {k: self.verify(z, k) for k in methods}
            info = dict(
                token="a",
                pad_sha256="b",
                condition="C4",
                draw=1,
                seed=1,
                group="test",
                video=1,
                anchor=5,
            )
            clip = gates.clip(info, z, truth, np.array([10.0]), outputs)
            r = gates.round_result([clip], methods)
            self.assertEqual(r["offsets"], 2)
            self.assertEqual(r["restoration"]["gain_sum"], 4.0)
            self.assertAlmostEqual(r["delta"]["nmeoff"], -2.0 if fallback else 2.0)
            self.assertEqual(clip["affected"][0]["key"], [1, 5, 8, 0, 6])
            if fallback:
                self.assertEqual(r["no_evidence"], 1)
                self.assertEqual(r["full"]["sec"], 0)
            else:
                self.assertEqual(
                    [r[k] for k in ("added", "rejected", "avoided")], [1, 1, 0]
                )
                self.assertEqual(r["full"]["sec"], 100)
            with self.assertRaises(ValueError):
                clip["affected"][0]["gain"] = -4.0
                gates.round_result([clip], methods)

    def test_rejected_offset_counts_are_cumulative(self):
        # 三轮同一位置各算一次。每轮另有两个未扰动转拒，只有一个实际避免修改。
        clips = []
        for i, (kind, gain) in enumerate(
            [("beneficial", 1.0), ("neutral", 1e-6), ("harmful", -1.0)], 1
        ):
            clips.append(
                dict(
                    condition="C5",
                    draw=i,
                    seed=i,
                    group=str(i),
                    valid=4,
                    offsets=1,
                    untouched=3,
                    methods=dict(
                        limb=dict(evidence=0, accepted=4, modified=1, error_sum=2.0),
                        full=dict(
                            evidence=4, accepted=1, modified=0, error_sum=2.0 + gain
                        ),
                    ),
                    added=[0, 1, 2, 3],
                    rejected=[0, 1, 2],
                    avoided=[1],
                    no_evidence=[],
                    affected=[
                        dict(offset=True, gain=gain, category=kind),
                        dict(offset=False),
                        dict(offset=False),
                    ],
                )
            )
        row = gates.summary(clips, ("limb", "full"))["D8"][0]
        self.assertEqual(
            row["rejected_offset_categories"], dict(beneficial=1, neutral=1, harmful=1)
        )
        self.assertEqual(
            [row[k] for k in ("added", "rejected", "avoided", "rejected_offsets")],
            [12, 9, 3, 3],
        )
        self.assertEqual(
            sum(row["rejected_offset_categories"].values()), row["rejected_offsets"]
        )

    def test_tiny_change(self):
        z = critical()
        d = self.verify(z, "full")
        t, p, j = d["idx"][0, 1:]
        for displacement, changed in ((5e-7, False), (1e-6, False), (1.00001e-6, True)):
            raw = np.zeros_like(z["raw"])
            rows = dict(d, candidate_xy=np.array([[displacement, 0.0], [100.0, 100.0]]))
            result = policy.write(dict(z, raw=raw), rows, "full")
            self.assertTrue(result["accepted"][t, p, j])
            self.assertEqual(result["changed"][t, p, j], changed)
            self.assertEqual(result["after_offsets"][t, p, j, 0], displacement)


class Reuse(TestCase):
    def test_paired(self):
        f, pad, names = source(self)
        b = prepare(f, pad, "2.2B", names[::-1])
        a1 = prepare(f, pad, "2.3A1", names)
        limb = predict(f, b, "limb")
        full = predict(f, b, "full")
        retain = predict(f, a1, "retain")
        again = predict(f, a1, "full")
        predict(f, a1, "limb", blocked="permission")
        predict(f, b, "retain", blocked="permission")
        wrong = predict(f, prepare(f, pad, "2.2B", ["C4"]), "full")
        with (
            patch(
                "utils.experiment.predict.sor_gates.compute", side_effect=AssertionError
            ),
            patch(
                "utils.experiment.predict.sor_candidates.candidate_rows",
                side_effect=AssertionError,
            ),
        ):
            d8 = read(score(f, limb, full, stage="gate"))
            d9 = read(score(f, retain, full, stage="gate"))
            repeated = read(score(f, again, retain, stage="gate"))
            self.assertEqual(d9["report"], repeated["report"])
            self.assertEqual(d8["actual"], 20)
            self.assertEqual(len(d9["report"]["rounds"]), 10)
            self.assertEqual(len(d8["report"]["figure_D6b"]), 4)
            for table in d8["report"]["D8"]:
                subset = [
                    c
                    for c in read(d8["details"])
                    if c["condition"] == table["condition"]
                ]
                points = [p for c in subset for p in c["affected"] if p["offset"]]
                self.assertEqual(table["rejected_offsets"], len(points))
                for label in ("beneficial", "neutral", "harmful"):
                    self.assertEqual(
                        table["rejected_offset_categories"][label],
                        sum(p["category"] == label for p in points),
                    )
                if table["condition"] == "C0":
                    self.assertEqual(table["rejected_offsets"], 0)
                    self.assertIsNone(table["delta"]["nmeoff"]["mean"])
            self.assertIsNone(d8["report"]["rounds"][0]["delta"]["nmeoff"])
            for x, y in zip(
                d8["report"]["rounds"], d9["report"]["rounds"], strict=True
            ):
                self.assertEqual(x["full"], y["full"])
                self.assertEqual(x["full"]["evidence"] + y["no_evidence"], x["valid"])
                self.assertLessEqual(x["delta"]["umr"], 0)
                self.assertGreaterEqual(y["delta"]["umr"], 0)
            a = read(d8["details"])
            self.assertEqual([c["anchor"] for c in a], [200, 1000] * 10)
            self.assertEqual(
                [c["full_id"] for c in a], [c["full_id"] for c in read(d9["details"])]
            )
            self.assertTrue(read(score(f, full, stage="gate"))["ok"])
            score(f, limb, wrong, stage="gate", blocked="group")
            last = next(full.glob("*.npz"))
            saved = last.read_bytes()
            last.write_bytes(saved[:-1])
            with patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ):
                score(f, retain, full, stage="gate", blocked="digest")
            self.assertTrue(read(score(f, retain, stage="gate"))["ok"])
            last.write_bytes(saved)
            self.assertEqual(
                d9["report"], read(score(f, retain, full, stage="gate"))["report"]
            )
