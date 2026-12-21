"""#63 V06。冻结分数、逐段证据、纯计算及验封。"""

from unittest import TestCase
from unittest.mock import patch
import numpy as np
from utils.experiment.scoring.sor_blce import check

from atsr.pipeline import _config
from atsr.sor.bone_length_consistency_evaluation import candidate_evidence
from utils.experiment.predict import sor_blce as blce
from utils.experiment.predict.sor import full_alarm
from utils.experiment.predict.sor_candidates import candidate_rows
from utils.experiment.predict.pad_trace import trace
from utils.experiment.scoring.sor_blce import diagnostics
from utils.io import read
from tests.test_sor_offsets import source, prepare, predict, score
from tests.test_sor_candidates import window


def critical():
    x = np.full((20, 2, 17, 2), 100.0)
    x[:, 0, [5, 7, 9], 0] = [251, 217, 89]
    x[:, :, [11, 12], 1] = 112
    x[:, 0, 11, 0] = 251
    x[6, 0, [5, 7], 0] = [254, 200]
    # 腕部缓入缓出，避免在肘部算例中引入另一报警。
    x[:, 0, 9, 0] = np.minimum(89, 19 + 14 * np.abs(np.arange(20) - 6))
    x[:, 1, [7, 9], 0] = [600, 88]
    x[6, 1, 9, 0] = -6
    return trace(x)


class Evidence(TestCase):
    def check(self, z):
        alarm = full_alarm(z)
        rows = candidate_rows(z)
        expected = candidate_evidence(dict(z, alarm=alarm), rows)
        with patch(
            "utils.experiment.predict.sor_candidates.apply_offsets",
            side_effect=AssertionError,
        ):
            data = blce.compute(z, alarm, "BLCE")
        self.assertFalse(
            {"accepted", "changed", "after_offsets", "write"} & data.keys()
        )
        for name, value in expected.items():
            np.testing.assert_array_equal(data["frozen_" + name], value, strict=True)
        self.assertFalse(
            data["history"][np.arange(len(rows["idx"])), :, rows["idx"][:, 1]].any()
        )
        check(z, alarm, data)
        return data

    def test_zero_and_neighbour_alarm(self):
        x = window()
        missing = self.check(trace(x))
        self.assertEqual(missing["evidence_status"].tolist(), ["no_evidence"])
        self.assertTrue(np.isnan(missing["ext"][0]))
        x[:, 0, 5, 0] = x[:, 0, 9, 0] = 250
        finite = self.check(trace(x))
        self.assertEqual(finite["evidence_status"].tolist(), ["finite"])
        self.assertEqual(finite["ext"].tolist(), [0.0])
        self.assertGreater(finite["abs"][0], 0)
        x[:, 0, 5, 0] = 99
        x[6, 0, 5, 0] = 170
        x[12, 0, 5, 0] = 170
        results = self.check(trace(x))
        i = np.flatnonzero(results["idx"][:, 3] == 7).item()
        self.assertTrue(results["neighbour_alarm"][i, 0])
        self.assertTrue(results["used"][i, 0])
        self.assertTrue(results["history"][i, 0, 12])

    def test_tampered_columns(self):
        z = critical()
        alarm = full_alarm(z)
        d = self.check(z)
        for name in (
            "bilateral",
            "left",
            "ref_frames",
            "frozen_limb_reason",
            "frozen_head_reason",
            "history",
            "reference_lengths",
            "neighbour",
            "ext",
            "score",
        ):
            with self.subTest(name=name):
                bad = d[name].copy()
                bad.flat[0] = not bad.flat[0] if bad.dtype == bool else 99
                with self.assertRaises(ValueError):
                    check(z, alarm, dict(d, **{name: bad}))
        with self.assertRaises(ValueError):
            check(z, alarm, dict(d, after_offsets=z["raw"]))

    def test_critical_pair(self):
        d = self.check(critical())
        self.assertEqual(d["idx"].tolist(), [[0, 6, 0, 7], [0, 6, 1, 9]])
        self.assertEqual(d["reference"][0, :2].tolist(), [34.0, 128.0])
        self.assertEqual(d["before"][0, :2].tolist(), [54.0, 181.0])
        self.assertEqual(d["after"][0, :2].tolist(), [37.0, 198.0])
        self.assertEqual(d["ext"].tolist(), [0.18359375000000006, 0.18359375])
        self.assertEqual(d["alt_ext"].tolist(), [0.18359375, 0.18359375])
        a = diagnostics(d["ext"], d["alt_ext"], _config()["gate"]["threshold"])
        self.assertEqual(
            (a["N"], a["K"], a["new_ties"], a["decision_changes"]), (2, 1, 1, 1)
        )

    def test_references_and_head(self):
        for t in (2, 17):
            x = window()
            x[6] = x[5]
            x[:, 0, 0, 0] = 120
            x[t, 0, 0, 0] = 155
            x[1, 0, 0] = x[1, 0, 5]
            x[0, 0, 6] = 0
            z = trace(x)
            a = self.check(z)
            i = np.flatnonzero(a["idx"][:, 3] == 0).item()
            self.assertTrue(a["used"][i, 2])
            self.assertEqual(a["reference"][i, 2], 20.0)
            self.assertFalse(a["history"][i, 2, :2].any())
            x[t, 0, 5, 0] += 65
            b = self.check(trace(x))
            i = np.flatnonzero(b["idx"][:, 3] == 0).item()
            self.assertFalse(b["used"][i].any())
            self.assertTrue(np.isnan(b["ext"][i]))
            self.assertEqual(b["frozen_head_reason"][i], "G_flagged_shoulder")

    def test_empty_and_missing(self):
        x = window()
        x[:6, 0, 7] = 0
        self.check(trace(x))
        self.check(trace(np.zeros_like(x)))
        rng = np.random.default_rng(311)
        for _ in range(20):
            x = window(2) + rng.normal(0, 5, (20, 2, 17, 2))
            x[rng.random(x.shape[:-1]) < 0.12] = 0
            self.check(trace(x))


class Seals(TestCase):
    def test_independent_scoring(self):
        f, pad = source(self, ["C3", "C4", "C5", "C6"], (100,))
        ticket = prepare(f, pad, "2.2A", ["C3", "C4", "C5", "C6"])
        predict(f, ticket, "O2", blocked="permission")
        with patch(
            "utils.experiment.predict.sor_candidates.apply_offsets",
            side_effect=AssertionError,
        ):
            run = predict(f, ticket, "BLCE")
        with (
            patch(
                "utils.experiment.predict.sor_candidates._context",
                side_effect=AssertionError,
            ),
            patch(
                "utils.experiment.predict.sor_blce.candidate_evidence",
                side_effect=AssertionError,
            ),
        ):
            first = read(score(f, run, stage="blce"))
            self.assertEqual(first["actual"], 12)
            self.assertEqual(
                first["report"], read(score(f, run, stage="blce"))["report"]
            )
        p = next(run.glob("*.npz"))
        raw = p.read_bytes()
        p.write_bytes(raw[:-10])
        score(f, run, stage="blce", blocked="digest")
        p.write_bytes(raw)
        self.assertEqual(first["report"], read(score(f, run, stage="blce"))["report"])


class Supplemental(TestCase):
    def test_synthetic_c7_solo_and_joint(self):
        import yaml
        from utils.experiment import sor_cli
        from utils.io import sha

        conditions = ["C3", "C4", "C5", "C6", "C7"]
        f, pad = source(self, conditions, (100,))
        cfg = f.cfg.with_name("extra.yaml")

        def ticket(**changes):
            spec = dict(
                schema="atsr.sor.extra.v1",
                mode="Verify",
                scope="synthetic-Verify",
                split="test",
                purpose="2.2A",
                conditions=["C7"],
                batch_receipt=str(f.receipt),
                batch_sha256=sha(f.receipt),
            )
            cfg.write_text(yaml.safe_dump(dict(spec, **changes)))
            return f.cli(
                sor_cli.inputs,
                "--prepare-sor-c7",
                "--experiment",
                cfg,
                blocked="Invalid" if changes else None,
            )

        ticket(scope="registered-Verify")
        ticket(purpose="1.2")
        raw = ticket()
        f.predict(raw, blocked="ticket")
        with patch(
            "utils.experiment.predict.pad.trace",
            side_effect=lambda *a, **k: (raw.parents[1] / "private.json").read_bytes(),
        ):
            f.cli(
                sor_cli.predict,
                "--sor-c7",
                raw,
                "--run-name",
                "deny",
                blocked="outside observable",
            )
        c7 = f.cli(sor_cli.predict, "--sor-c7", raw, "--run-name", "frozen")
        _, different = source(self, ["C4"], (300,))
        prepare(
            f, different, "2.2A", ["C4", "C7"], c7_run=str(c7), blocked="joint batch"
        )
        prepare(f, None, "2.1", ["C7"], c7_run=str(c7), blocked="Invalid")
        with patch("utils.experiment.predict.pad.trace", side_effect=AssertionError):
            solo = prepare(f, None, "2.2A", ["C7"], c7_run=str(c7))
            mix = prepare(f, pad, "2.2A", conditions, c7_run=str(c7))
            self.assertEqual(len(read(mix)["groups"]), 15)
            for g in read(solo)["groups"]:
                self.assertIn(g, read(mix)["groups"])
            with patch.object(
                blce,
                "compute",
                side_effect=lambda *a: (mix.parents[1] / "private.json").read_bytes(),
            ):
                predict(f, mix, "BLCE", "deny", blocked="outside observable")
            run = predict(f, mix, "BLCE")
            result = read(score(f, run, stage="blce"))
            self.assertEqual(result["actual"], 15)
            self.assertEqual(
                [r for r in result["report"]["rounds"] if r["condition"] == "C7"],
                read(score(f, predict(f, solo, "BLCE"), stage="blce"))["report"][
                    "rounds"
                ],
            )
            p = next(c7.glob("*.npz"))
            raw_bytes = p.read_bytes()
            p.write_bytes(raw_bytes[:-10])
            score(f, run, stage="blce", blocked="digest")
            p.write_bytes(raw_bytes)
            self.assertEqual(
                read(score(f, run, stage="blce"))["report"], result["report"]
            )


class BeforeSeal(TestCase):
    def test_mirror_and_fallback_before_publish(self):
        from utils.experiment.predict import sor_stage as stages

        f, pad = source(self, ["C4"], (100,))
        tickets = {k: prepare(f, pad, k, ["C4"], draws=[1]) for k in ("2.1", "2.2A")}
        x = window()
        x[7:12, 0, 7] = 0
        fallback = trace(x)
        for method, probe, index in (
            ("O0", critical(), 1),
            ("O2", critical(), 1),
            ("O-FB", fallback, 0),
            ("BLCE", fallback, 0),
            ("BLCE", critical(), 1),
        ):
            module = blce if method == "BLCE" else stages
            ticket = tickets["2.2A" if method == "BLCE" else "2.1"]
            name = f"mismatch-{method}-{index}"
            good = module.compute(probe, full_alarm(probe), method)
            wrong = good["candidate_xy"].copy()
            if index == 1:
                np.testing.assert_array_equal(
                    good["ref_xy"][index], [[88.0, 100.0], [88.0, 100.0]]
                )
                wrong[index] = [1112.0, 100.0]
                self.assertEqual(np.linalg.norm(wrong[index] - [600.0, 100.0]), 512.0)
            else:
                self.assertEqual(good["source"][index], 4)
                wrong[index, 0] = np.nextafter(wrong[index, 0], np.inf)
            with (
                self.subTest(method=method, index=index),
                patch(
                    "utils.experiment.predict.sor.window",
                    return_value=(probe, full_alarm(probe)),
                ),
                patch.object(
                    module, "compute", return_value=dict(good, candidate_xy=wrong)
                ),
            ):
                predict(f, ticket, method, name, blocked="candidate_xy")
                base = ticket.parents[1]
                self.assertFalse((base / "seals" / (name + ".ref")).exists())
                self.assertFalse(
                    (base / "runs" / name / "predictions_frozen.json").exists()
                )
