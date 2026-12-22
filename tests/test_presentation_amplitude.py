"""D4 的人工可算边界与可选的 #58 合成签收集成测试。"""

from collections import defaultdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from utils.io import read, save, sha
from utils.experiment.scoring import presentation_amplitude as a
from utils.experiment.scoring import presentation_amplitude_pairs as p
from utils.experiment.scoring import presentation_amplitude_plot as plot


def point(score, state, reasons=(0, 0, 0)):
    return dict(score=score, state=state, reasons=list(reasons), xy=[1.0, 1.0])


def event(x, y):
    return p.change(x, y, 1.0)


class Amplitude(TestCase):
    def test_peak_and_tie(self):
        for triplet, code, strict in [
            ([1.0, 1.0, 0.0], 1, False),
            ([0.0, 1.0, 1.0], 2, False),
            ([0.0, 2.0, 2.0], 3, False),
            ([3.0, 2.0, 1.0], 1, True),
        ]:
            self.assertEqual(a.classify(triplet, [0, 0, 0], True, 1.0), (code, strict))
        self.assertEqual(a.classify([None, 2.0, 0.0], [2, 0, 0], True, 1.0), (0, False))
        self.assertEqual(a.classify([1.0, 2.0, 0.0], [0, 0, 0], False, 1.0), (0, False))

    def test_different_denominators(self):
        hit = point(2.0, 3)
        rows = [
            event(hit, point(1.0, 2)),
            event(hit, point(None, 0, (0, 2, 0))),
            event(hit, point(None, 0, (0, 4, 0))),
            event(point(2.0, 1), point(1.5, 3)),
            event(point(1.0, 2), point(1.0, 2)),
            event(point(0.5, 1), point(2.0, 3)),
        ]
        r = p.counts(rows)
        self.assertEqual(r["decrease"], [2, 4])
        self.assertEqual(r["crossing"], [1, 2])
        self.assertEqual(r["loss"], [3, 3])
        self.assertEqual(r["destinations"], [2, 0, 1, 0])
        self.assertEqual(r["lost_unpaired_reasons"], {"compound:2": 1, "compound:4": 1})
        self.assertAlmostEqual(r["delta_pp"], -100 / 6)

    def test_neighbor(self):
        r = event(point(2.0, 3), point(0.9, 0, (2, 0, 0)))
        self.assertEqual(r["unpaired"], [])
        self.assertTrue(r["lost"] and r["decreased"] and r["crossed"])
        invalid = event(point(None, 0, (0, 3, 0)), point(None, 0, (0, 5, 0)))
        self.assertIsNone(invalid["score_delta"])
        self.assertEqual(invalid["unpaired"], ["C4:3", "compound:5"])

    def test_empty_single_positive(self):
        empty = p.counts([])
        one = p.counts([event(point(1.0, 1), point(2.0, 3))])
        stats = p.aggregate([empty, one, empty])
        self.assertEqual(stats["loss"]["check_sum"], [0, 0])
        self.assertIsNone(stats["loss"]["mean"])
        self.assertEqual(stats["delta_pp"]["valid"], 1)
        self.assertEqual(plot.displayed(stats["delta_pp"], True), "+100.00")
        self.assertEqual(plot.displayed(stats["base_rec"]), "0.00")
        self.assertEqual(plot.displayed(stats["loss"]), "—")

    def test_weight_by_draw(self):
        hit = event(point(2.0, 3), point(2.0, 3))
        miss = event(point(2.0, 3), point(0.9, 2))
        stats = p.aggregate([p.counts([hit]), p.counts([miss] * 9), p.counts([])])
        self.assertEqual(stats["compound_rec"]["mean"], 50.0)
        self.assertEqual(stats["compound_rec"]["check_sum"], [1, 10])
        self.assertEqual(stats["delta_pp"]["mean"], -50.0)
        self.assertAlmostEqual(stats["delta_pp"]["sd"], 50 * 2**0.5)

    def test_gap_boundary_and_provenance(self):
        obs = np.ones((20, 1, 1), bool)
        obs[[0, 5, 6, 8, 19]] = False
        base = np.ones_like(obs)
        base[8] = False
        z = dict(observed=obs, explicit_missing=~obs)
        for k, col in zip(
            ("left_frame", "right_frame", "gap_kind", "gap_length"),
            [[-1, 4, 4, 7, 18], [1, 7, 7, 9, -1], [2, 3, 3, 3, 1], [1, 2, 2, 1, 1]],
            strict=True,
        ):
            z[k] = np.zeros_like(obs, int)
            z[k][~obs] = col
        pts = [[0, 0, 4], [0, 0, 7], [0, 0, 9]]
        r = p.gap_index(z, base, pts, "test")
        self.assertEqual(r["references"], {"0": [1, 2], "1": [1, 2, 3], "2": [3]})
        self.assertEqual(r["mcti_only"], [2])
        self.assertEqual(r["shared"], [0, 1])
        self.assertEqual(r["endpoint"], [0, 1, 2])
        z["left_frame"][8] = 6
        with self.assertRaisesRegex(ValueError, "端点错误"):
            p.gap_index(z, base, pts, "test")

    def test_cross_group(self):
        x = point(2.0, 3)
        y = point(1.0, 2)
        base = dict(points=[x], draw=1, token="base", video=3, anchor=10)
        members = {"C4": base}
        for c, g in (("C5", "endpoint"), ("C6", "nonendpoint")):
            members[c] = dict(
                token=c,
                points=[dict(**y, group=g, change=event(x, y))],
                gaps=dict(endpoint=[0] if c == "C5" else [], references={}),
            )
        clip = dict(members=members, ordered=[dict(point=[0, 1, 5])])
        found = defaultdict(list)
        p.append_pairs(clip, 1.0, found)
        self.assertEqual(set(found), {("C5", 1, "endpoint"), ("C6", 1, "nonendpoint")})
        members["C6"]["points"][0]["group"] = "endpoint"
        with self.assertRaisesRegex(ValueError, "C6/.*group"):
            p.append_pairs(clip, 1.0, defaultdict(list))

    def test_incomplete(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "d4.json"
            save(
                path,
                dict(
                    schema=a.JOIN,
                    mode="Verify",
                    scope="synthetic-Verify",
                    formal=False,
                    sources={"B": dict(path="B/report.json", sha256="7" * 64)},
                ),
            )
            with self.assertRaisesRegex(FileNotFoundError, "分支 A"):
                a.rebuild(a.FIG, path, sha(path))
            with self.assertRaises(ValueError):
                a.rebuild(a.TAB, path, "0" * 64)
            bad = read(path)
            bad["sources"]["B"]["path"] = "../report.json"
            save(path, bad)
            with self.assertRaisesRegex(ValueError, "签收相对路径"):
                a.rebuild(a.TAB, path, sha(path))
        with self.assertRaisesRegex(ValueError, "conditions"):
            p.fields(dict(conditions=["C3", "C4"]), "A", conditions=a.LEVELS["A"])

    def test_visible(self):
        rows = [
            p.counts([event(point(1.0, 2), point(2.0, 3))]),
            p.counts([]),
            p.counts([]),
        ]
        groups = {g: p.aggregate(rows) for g in p.GROUPS}
        samples = [dict(groups={g: r for g in p.GROUPS}) for r in rows]
        data = dict(
            query=a.TAB,
            B=dict(
                comparisons={
                    c: dict(groups=groups, rounds=samples) for c in p.COMPOUNDS
                }
            ),
        )
        text = plot.tex(data, plot.caption(data))
        self.assertEqual(len(plot.check_table(data, text)), 24)
        with self.assertRaisesRegex(ValueError, "可见读数"):
            plot.check_table(data, text.replace("0/1", "1/1", 1))

    @skipUnless(os.getenv("ATSR_D4_ARCHIVE"), "需明确提供合成 D4 清单和独立摘要")
    def test_signed(self):
        path = Path(os.environ["ATSR_D4_ARCHIVE"])
        digest = os.environ["ATSR_D4_PIN"]
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            report = a.export(out, a.FIG, path, digest, None, None)
            self.assertEqual(report["members"], 54)
            self.assertTrue(
                all(sha(out / name) == pin for name, pin in report["files"].items())
            )
            data = read(out / a.FIG / "detail.json")
            self.assertEqual(len(read(out / a.FIG / "visible.json")["marks"]), 36)
            self.assertEqual(
                sum(r["total"] for rs in data["A"]["rounds"].values() for r in rs), 2268
            )
            self.assertEqual(
                data["B"]["comparisons"]["C5"]["groups"]["endpoint"]["loss"][
                    "check_sum"
                ],
                [11, 68],
            )
            self.assertEqual(
                data["B"]["comparisons"]["C6"]["groups"]["endpoint"]["loss"][
                    "check_sum"
                ],
                [7, 7],
            )
            table = a.export(out, a.TAB, path, digest, None, None)
            self.assertEqual(table["members"], 18)
            self.assertEqual(read(out / a.TAB / "detail.json")["B"], data["B"])
