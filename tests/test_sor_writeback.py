"""V11。独立算例、九态优先级、原始证据及跨用途封存核对。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml
from tests import test_input_batches, test_pad_verify
from tests.test_sor_offsets import prepare, predict, score
from utils.experiment import sor_cli
from utils.experiment.inputs.build import fingerprint
from utils.experiment.scoring import sor_writeback as wb
from utils.io import read, sha


def upstream(case):
    b = test_input_batches.InputBatches()
    b.setUp()
    case.addCleanup(b.doCleanups)
    b.xy[:, 0, :, 0] += np.arange(17) * 0.4
    b.xy[6, 0, 0, 0] += 70
    b.as_test((1000, 200))
    b.start("C0", stage="--missing-manifests")
    clean = b.ref
    names = ["C0", "C3", "C4", "C5", "C6"]
    b.start(*names[1:], "C7")
    batch = b.batch(names + ["C7"], clean, b.ref)
    f = test_pad_verify.VerifyPAD()
    f.cfg = b.base / "pad.yaml"
    f.receipt = next(b.base.rglob(fingerprint(batch) + ".json"))
    prior = f.predict(f.prepare(*names, schema="atsr.pad.baseline.v1", purpose="1.2"))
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
    cfg = b.base / "extra.yaml"
    cfg.write_text(yaml.safe_dump(spec))
    extra = f.cli(sor_cli.inputs, "--prepare-sor-c7", "--experiment", cfg)
    c7 = f.cli(sor_cli.predict, "--sor-c7", extra, "--run-name", "B")
    return f, prior, c7


class Terminal(TestCase):
    def test_c0_and_scoped_c7(self):
        f, prior, c7 = upstream(self)
        c0 = prepare(f, prior, "2.3B", ["C0"])
        c7args = dict(c7_run=str(c7), draws=[1])
        c71 = prepare(f, None, "2.3B", ["C7"], **c7args)
        both = prepare(f, prior, "2.3B", ["C7", "C0"], **c7args)
        self.assertEqual(
            read(both)["groups"],
            sorted(read(c0)["groups"] + read(c71)["groups"], key=lambda g: g["group"]),
        )
        out = predict(f, both, "writeback")
        r = read(score(f, out, stage="writeback"))
        self.assertEqual(
            [(x["condition"], x["draw"]) for x in r["report"]["rounds"]],
            [("C0", None), ("C7", 1)],
        )
        prepare(f, prior, "2.3B", ["C0"], draws=[1], blocked="draws")
        for d in ([], [1, 1], [0], [True]):
            prepare(
                f, prior, "2.3B", ["C0", "C7"], draws=d, c7_run=str(c7), blocked="draws"
            )

    def test_read_only_version_pair(self):
        from utils.experiment.scoring import sor_stage as audit
        from utils.experiment.predict.sor_writeback import version

        current = version()
        self.assertEqual(
            current["implementation"][audit.WRITEBACK_INPUT], audit.SCOPED_INPUT
        )
        current["implementation"][audit.WRITEBACK_INPUT] = audit.LEGACY_INPUT
        audit.writeback_version(current, {})
        current["comparison"] = "other"
        with self.assertRaises(ValueError):
            audit.writeback_version(current, {})
        current["comparison"] = "G0"
        current["implementation"][audit.WRITEBACK_INPUT] = "0" * 64
        with self.assertRaises(ValueError):
            audit.writeback_version(current, {})

    def test_order(self):
        for i in range(9):
            gain = (2e-6, 1e-6, -2e-6)[i - 6] if i >= 6 else None
            self.assertEqual(
                wb.terminal(i > 0, i > 1, i > 2, i > 3, i > 4, i > 5, gain),
                wb.STATES[i],
            )
        self.assertEqual(
            wb.terminal(True, False, True, False, False, False, None), "nonpeak"
        )
        self.assertEqual(
            wb.terminal(True, True, True, True, True, True, -1e-6), "neutral"
        )
        counts = wb.breakdown([dict(state=s, full_error=0.0) for s in wb.STATES])
        self.assertEqual(sum(x["count"] for x in counts.values()), 9)
        for x in counts.values():
            self.assertEqual(x["contribution"], 0.0)
            self.assertIsNone(x["residual_percent"])
        with self.assertRaises(ValueError):
            wb.breakdown([dict(state="bad", full_error=1.0)])

    def test_full_window_and_modification_threshold(self):
        # 以合法全窗的掩码、候选行及实际落点独立测试评分统计，覆盖两端非判定帧。
        raw = np.zeros((20, 1, 17, 2))
        seen = np.ones(raw.shape[:-1], dtype=bool)
        off = np.zeros_like(seen)
        idx = np.array([[0, t, 0, 0] for t in range(3, 7)])
        accepted = off.copy()
        accepted[3:7, 0, 0] = True
        x = raw.copy()
        x[3:7, 0, 0, 0] = [0.0, 5e-7, 1e-6, np.nextafter(1e-6, 1.0)]
        changed = off.copy()
        changed[6, 0, 0] = True
        d = dict(
            idx=idx,
            accepted=accepted,
            all_accepted=accepted,
            changed=changed,
            all_changed=changed,
            after_offsets=x,
            all_after_offsets=x,
            has_evidence=np.zeros(4, bool),
            decision=np.ones(4, bool),
            available=np.ones(4, bool),
            candidate_xy=x[accepted],
        )
        info = dict(token="a", pad_sha256="b")
        truth = dict(reference=raw, reference_observed=seen, offset=off, missing=off)
        clip = wb.clip(info, dict(raw=raw, persons=np.array([9])), truth, np.ones(1), d)
        self.assertEqual((clip["untouched"], clip["valid"], clip["M"]), (340, 4, 4))
        for method in ("all", "full"):
            row = clip["methods"][method]
            self.assertEqual((row["accepted"], row["modified"]), (4, 1))
            self.assertEqual(
                (row["positions"][0]["slot"], row["positions"][0]["frame"]), (9, 6)
            )
        with self.assertRaises(ValueError):
            wb.clip(
                info,
                dict(raw=raw, persons=np.array([9])),
                truth,
                np.ones(1),
                dict(d, all_changed=accepted),
            )

    def test_distances(self):
        def data(i, dist):
            return dict(draw=i, **wb.distances(dist))

        a, b = data(1, [100.0]), data(2, [1.0] * 99)
        for k in ("p50", "p95"):
            self.assertEqual(wb.stats([a, b], lambda row: row[k])["mean"], 50.5)
            self.assertIsNone(wb.distances([])[k])
        self.assertAlmostEqual(wb.distances([1, 3])["p95"], 2.9)
        self.assertEqual(
            wb.changed([0.0, 5e-7, 1e-6, np.nextafter(1e-6, 1.0)]).tolist(),
            [False, False, False, True],
        )

    def test_per_draw_counts_and_distinct_clips(self):
        def item(draw, anchor):
            positions = [dict(distance=1.0), dict(distance=3.0)]
            return dict(
                video=1,
                anchor=anchor,
                condition="C5",
                draw=draw,
                group=str(draw),
                seed=1,
                N=2,
                K=1,
                M=0,
                valid=2,
                untouched=100,
                points=[],
                methods={
                    "all": dict(accepted=2, modified=2, positions=positions),
                    "full": dict(accepted=1, modified=1, positions=positions[:1]),
                },
            )

        r = wb.summary([item(i, j) for i in (1, 2, 3) for j in range(4)])
        for name, total in (("all", 24), ("full", 12)):
            row = r["D10a"]["C5"][name]
            self.assertEqual(row["modified_point_occurrences"], total)
            self.assertEqual(row["modified_clip_occurrences"], 12)
            self.assertEqual(row["distinct_clips"], 4)
            self.assertEqual(row["modified_clips"]["mean"], 4)
        self.assertEqual(r["H7a"]["C5"]["n"], 0)

    def test_tiny_rejected_gain(self):
        # 全写仅有一次低于修改判据的接受，完整写回拒绝。这一点仍产生带符号的 G。
        empty = dict(modified=0, positions=[])
        row = wb.round_result(
            [
                dict(
                    video=1,
                    anchor=100,
                    condition="C5",
                    draw=1,
                    group="g",
                    seed=1,
                    N=1,
                    K=0,
                    M=0,
                    valid=1,
                    untouched=10,
                    points=[
                        dict(
                            state="rejected",
                            no_evidence_direct=False,
                            full_error=1.0,
                            input_error=1.0,
                            all_error=1.0 - 5e-7,
                            gain=5e-7,
                        )
                    ],
                    methods={
                        "all": dict(empty, accepted=1),
                        "full": dict(empty, accepted=0),
                    },
                )
            ]
        )
        self.assertEqual(row["rejected_gain_sum"], 5e-7)
        self.assertAlmostEqual(row["delta"]["nmeoff"], 5e-7, 14)
        self.assertEqual(row["all"]["umr"], 0.0)
        self.assertEqual(row["all"]["modified_clips"], 0)
        self.assertIsNone(row["all"]["p50"])
        self.assertEqual(wb.joint([row])["vs_all_same_modification_higher_error"], 1)

    def test_all(self):
        f, pad, c7 = upstream(self)
        shared = ["C0", "C4", "C5", "C6"]
        b = predict(f, prepare(f, pad, "2.2B", shared), "full")
        a = predict(f, prepare(f, pad, "2.3A1", shared[::-1]), "full")
        ticket = prepare(
            f, pad, "2.3B", ["C7", "C5", "C6", "C3", "C4", "C0"], c7_run=str(c7)
        )
        run = predict(f, ticket, "writeback")
        with (
            patch(
                "utils.experiment.predict.sor_candidates.candidate_rows",
                side_effect=AssertionError,
            ),
            patch(
                "utils.experiment.predict.sor_gates.write", side_effect=AssertionError
            ),
        ):
            first = read(score(f, run, b, a, stage="writeback"))
            self.assertEqual(first["actual"], 32)
            self.assertEqual(first["reused_members"], [20, 20])
            r = first["report"]
            self.assertEqual(len(r["rounds"]), 16)
            self.assertEqual(list(r["figure_D7_1"]), ["C5", "C6"])
            self.assertEqual(r, read(score(f, run, stage="writeback"))["report"])
            for row in r["rounds"]:
                self.assertLessEqual(row["delta"]["umr"], 0)
                self.assertEqual(
                    sum(s["count"] for s in row["states"].values()), row["offsets"]
                )
                if row["offsets"]:
                    self.assertAlmostEqual(
                        row["delta"]["nmeoff"],
                        row["rejected_gain_sum"] / row["offsets"],
                    )
            p = next(a.glob("*.npz"))
            raw = p.read_bytes()
            p.write_bytes(raw[:-1])
            with patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ):
                score(f, run, b, a, stage="writeback", blocked="digest")
            p.write_bytes(raw)
            self.assertEqual(r, read(score(f, run, a, stage="writeback"))["report"])
        sub = prepare(f, pad, "2.3B", ["C0", "C4"])
        self.assertEqual(read(sub)["schema"], "atsr.sor.public.v1")
        clean = predict(f, sub, "writeback")
        projection = read(score(f, clean, b, a, stage="writeback"))
        self.assertEqual(projection["reused_members"], [8, 8])
        self.assertEqual(
            projection["report"]["rounds"],
            [v for v in r["rounds"] if v["condition"] in ("C0", "C4")],
        )
        other = predict(f, prepare(f, pad, "2.2B", shared), "limb")
        score(f, run, other, stage="writeback", blocked="full")
        solo = predict(f, prepare(f, None, "2.3B", ["C7"], c7_run=str(c7)), "writeback")
        self.assertEqual(
            read(score(f, solo, stage="writeback"))["report"]["rounds"],
            [row for row in r["rounds"] if row["condition"] == "C7"],
        )
