"""D9/D7 合成手算、身份冲突和可选的 P3 签收回放。"""

import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from utils.io import read, save, sha
from utils.experiment.scoring import presentation_gate as gate
from utils.experiment.scoring import presentation_gate_plot as plot
from utils.experiment.scoring.presentation_gate_evidence import (
    CONDITIONS,
    FREEZE,
    MULTIPLIERS,
    TEST,
    FIG,
    TABLE,
    decisions,
    inspect,
    config,
)


def example():
    clips = []
    for c in CONDITIONS["sweep"]:
        for draw in [None] if c == "C0" else [1, 2, 3]:
            clips.append(
                dict(
                    condition=c,
                    draw=draw,
                    group=f"{c}-{draw}",
                    seed=draw,
                    valid=4,
                    offsets=0 if not draw else 2,
                    untouched=10 if draw != 3 else 20,
                    modified=[3, 2, 1, 1, 0, 4],
                    accepted=[4, 3, 2, 1, 1, 4],
                    error_sum=[0 if not draw else 2.0] * 6,
                )
            )
    return clips


class Rules(unittest.TestCase):
    def test_zero_and_each_equal_threshold(self):
        x = np.array(MULTIPLIERS) * FREEZE
        used = np.tile([True, False, False], (len(x), 1))
        for v, expect in (
            (x, np.greater.outer(x, x).T),
            (np.nextafter(x, np.inf), np.greater_equal.outer(x, x).T),
        ):
            decision, _ = decisions(np.ones(5, bool), used, v, "O-FB")
            np.testing.assert_array_equal(decision[:5], expect)
            self.assertTrue(decision[5].all())

    def test_no_evidence_unavailable_and_head(self):
        used = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1], [1, 0, 0]], bool)
        args = (
            np.array([True, False, True, True]),
            used,
            np.array([np.nan, np.nan, 0.1, 0.2]),
        )
        retain, _ = decisions(*args, "retain")
        full, branches = decisions(*args, "full")
        self.assertEqual(
            branches.tolist(), ["F1", "unavailable", "head_shoulders", "limb"]
        )
        self.assertEqual((retain ^ full).tolist(), [True, False, False, False])
        self.assertEqual(full.tolist(), [True, False, False, True])
        args[0][2] = False
        with self.assertRaises(ValueError):
            decisions(*args, "full")

    def test_accepted_equal_coordinates_and_wrong_zero(self):
        obs = np.ones((20, 1, 1), bool)
        raw = np.zeros((*obs.shape, 2))
        z = dict(observed=obs, occupied=obs, alarm=obs[2:18].copy(), raw=raw)
        z["alarm"][1:] = False
        used = np.array([[True, False, False]])
        dec, branch = decisions(np.array([True]), used, np.array([0.0]), "O-FB")
        mask = np.zeros((6, *obs.shape), bool)
        mask[-1, 2] = True
        d = dict(
            idx=np.array([[0, 2, 0, 0]]),
            token=np.array("member"),
            method=np.array("O-FB"),
            observed_xy=raw[0, :, 0],
            observed=obs,
            occupied=obs,
            available=np.array([True]),
            reference=np.ones((1, 3)),
            used=used,
            before=np.ones((1, 3)),
            after=np.ones((1, 3)),
            ext=np.array([0.0]),
            segment_reason=np.array([["ok", "skip", "skip"]]),
            candidate_xy=raw[0, :, 0],
            decision=dec,
            branch=branch,
            accepted=mask,
            changed=np.zeros_like(mask),
            after_offsets=np.zeros((*mask.shape, 2)),
        )
        inspect(z, d.copy(), "O-FB", dict(token="member"))
        for key in ("decision", "changed", "idx"):
            altered = copy.deepcopy(d)
            altered[key].flat[0] = 1
            with self.assertRaises(ValueError):
                inspect(z, altered, "O-FB", dict(token="member"))

    def test_wrong_scope_and_split(self):
        cfg = dict(
            schema="atsr.sor.verify.v1",
            scope="synthetic-Verify",
            mode="Verify",
            purpose="2.3A2",
            split="validation",
            conditions=CONDITIONS["sweep"],
        )
        config(cfg, "sweep")
        for changed in (
            dict(split="test"),
            dict(purpose="2.3A1"),
            dict(mode="Formal"),
            dict(scope="registered-Verify"),
        ):
            with self.assertRaises(ValueError):
                config(cfg | changed, "sweep")

    def test_signed_pairs_and_restoration(self):
        for gain in (-1.0, 0.0, 1.0):
            row = dict(valid=2, offsets=1, untouched=4)
            category = {1: "beneficial", 0: "neutral", -1: "harmful"}[gain]
            c = dict(
                methods=dict(
                    retain=dict(accepted=0, modified=0, evidence=0, error_sum=2.0),
                    full=dict(accepted=2, modified=1, evidence=0, error_sum=2.0 - gain),
                ),
                no_evidence=[0, 1],
                direct_modified=[1],
                affected=[dict(offset=True, gain=gain, category=category)],
            )
            gate.gate(row, [c])
            self.assertEqual(row["delta"]["umr"], 25)
            self.assertEqual(row["delta"]["nmeoff"], -gain)
            c["direct_modified"] = []
            with self.assertRaises(ValueError):
                gate.gate(row, [c])

    def test_draw_weight_sign_and_empty_denominator(self):
        d = gate.aggregate("sweep", example())
        cell = d["D7_1"][0]
        self.assertEqual(cell["umr"]["C3"]["mean"], 25)
        self.assertIsNone(cell["umr"]["C0"]["sd"])
        self.assertNotIn("C0", cell["nmeoff"])
        rows = [dict(draw=i, v=v) for i, v in enumerate([0.0, None, -0.001, 0.001])]
        sign = gate.stats(rows, lambda r: r["v"], True)
        self.assertEqual((sign["negative"], sign["positive"], sign["equal"]), (1, 1, 1))
        self.assertEqual(sign["draws"], [0, 2, 3])
        single = gate.stats(rows[:2], lambda r: r["v"])
        self.assertIsNone(single["sd"])
        self.assertIsNone(gate.rate(0, 0))
        self.assertEqual(gate.stats([], lambda r: None)["status"], "undefined")

    def test_reject_terminal_figure_and_changed_draw(self):
        clips = example()
        for fault in ("figure", "member", "frozen"):
            report = gate.aggregate("sweep", clips)
            if fault == "figure":
                report["figure_D7_1"] = report.pop("D7_1")
            elif fault == "member":
                report["rounds"][1]["group"] = report["rounds"][2]["group"]
            else:
                report["figure_D7"]["frozen"] = 0.0
            with (
                patch.object(gate, "evidence", return_value=({}, clips, report)),
                self.assertRaises(ValueError),
            ):
                gate.rebuild(TABLE, "example", "0" * 64)

    def test_table_values_and_standalone_all(self):
        data = dict(query=TABLE, **gate.aggregate("sweep", example()))
        text = plot.tex(data)
        rows = plot.check_table(text, data)["cells"]
        self.assertEqual(
            [r[0] for r in rows], ["0", "0.5", "1（冻结）", "1.5", "2", "全部写回"]
        )
        self.assertEqual(rows[0][1], "30.00")
        with self.assertRaises(ValueError):
            plot.check_table(text.replace("30.00", "31.00", 1), data)
        data["D7_1"][5]["multiplier"] = 2.5
        with self.assertRaises(ValueError):
            plot.check_sweep(data)

    def test_missing_bad_pin_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            p = out / "fake.json"
            with self.assertRaises(FileNotFoundError):
                gate.rebuild(FIG, p, "1" * 64)
            save(p, {})
            with self.assertRaises(ValueError):
                gate.rebuild(FIG, p, "1" * 64)
            (out / TABLE).mkdir()
            save(out / TABLE / "detail.json", {"original": True})
            with (
                patch.object(gate, "rebuild", return_value={}),
                self.assertRaises(FileExistsError),
            ):
                gate.export(out, TABLE, p, sha(p), None, None)
            self.assertTrue(read(out / TABLE / "detail.json")["original"])

    @unittest.skipUnless(
        os.environ.get("ATSR_GATE_TEST") and os.environ.get("ATSR_GATE_VALIDATION"),
        "需指定合成签收",
    )
    def test_signed_archives(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            for split, q in (("TEST", TEST), ("VALIDATION", TABLE)):
                source = Path(os.environ["ATSR_GATE_" + split])
                pin = os.environ["ATSR_GATE_" + split + "_SHA256"]
                info = gate.export(out, q, source, pin, None, None)
                self.assertEqual(info["rounds"], 10)
                self.assertTrue(
                    all(sha(out / k) == digest for k, digest in info["files"].items())
                )
                with self.assertRaises(ValueError):
                    gate.rebuild(FIG if q == TEST else TEST, source, pin)
                if q == TABLE and os.environ.get("ATSR_FONT_DIR"):
                    gate.export(out, FIG, source, pin, None, None)
                    d = read(out / FIG / "detail.json")
                    self.assertEqual(
                        d["rounds"], read(out / TABLE / "detail.json")["rounds"]
                    )
                    visible = read(out / FIG / "visible.json")
                    for gid, points in visible["paths"].items():
                        if "-curve-" in gid:
                            self.assertEqual(len(points), 5)
                            np.testing.assert_allclose(
                                np.diff(np.array(points)[:, 0]),
                                np.diff(np.array(points)[:, 0])[0],
                            )


if __name__ == "__main__":
    unittest.main()
