"""P7 #126 的手算反例，不执行 PAD 或评分阶段。"""

import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.presentation import check_stage
from utils.experiment.scoring import presentation_thresholds as stats
from utils.experiment.scoring import presentation_threshold_tables as tables
from utils.experiment.scoring import presentation_threshold_evidence as ev
from utils.experiment.scoring import presentation_threshold_plot as plot
from utils.io import save, sha


def member(v, c, d, n, k):
    counts = dict(rec=ev.rate(n, k), cov=ev.rate(k, k), uar=ev.rate(n, k))
    return dict(video=v, condition=c, draw=d, seed=d, metrics=dict(G=counts))


class Thresholds(unittest.TestCase):
    def test_video_and_point_denominators(self):
        rows = [member(v, "C0", None, 0, 10) for v in range(16)]
        for d in range(1, 4):
            rows.extend(
                member(v, "C4", d, 1, 1) if v < 8 else member(v, "C4", d, 0, 9) for v in range(16)
            )
        train = [member(90, "C0", None, 4, 100)]
        report = stats.video_report(rows, train, "G")
        self.assertEqual(report["upper_reference_pct"], 50)
        self.assertEqual(report["lower_reference_pct"], 4)
        self.assertEqual(report["pooled"][0]["rec"], ev.rate(8, 80))
        for m in rows:
            if m["video"] == 15 and m["draw"] in (1, 2):
                m["metrics"]["G"]["rec"] = ev.rate(0, 0)
        single = stats.video_report(rows, train, "G")
        self.assertEqual(single["videos"][-1]["rec_pct"]["valid"], 1)
        self.assertIsNone(single["videos"][-1]["rec_pct"]["sd"])
        rows[-1]["metrics"]["G"]["rec"] = ev.rate(0, 0)
        missing = stats.video_report(rows, train, "G")
        self.assertEqual(missing["valid_videos"], "15/16")
        self.assertIsNone(missing["upper_reference_pct"])
        self.assertEqual(missing["lower_reference_pct"], 4)
        with self.assertRaises(ValueError):
            stats.video_report(rows[:-1], train, "G")

    def test_pair_subtracts_before_averaging(self):
        rows = [
            dict(draw=i, metrics=dict(G=dict(rec=ev.rate(n, d)), J=dict(rec=ev.rate(m, d))))
            for i, (n, m, d) in enumerate([(2, 1, 3), (0, 1, 2), (0, 0, 0)], 1)
        ]
        result = stats.pair(rows, "G", "J", ["rec"])
        self.assertEqual(result["delta_pp"]["rec"]["mean"], float(Fraction(-25, 3)))
        self.assertEqual(result["delta_pp"]["rec"]["valid"], 2)
        self.assertGreater(result["rounds"][0]["delta_pp"]["rec"], 0)
        self.assertLess(result["rounds"][1]["delta_pp"]["rec"], 0)
        self.assertIsNone(result["rounds"][2]["delta_pp"]["rec"])

    def test_misaligned_equal_count_masks(self):
        token = "a" * 64
        pred = dict(token=token, restricted_id="b")
        pre = np.zeros((18, 1, 17))
        pre[1, 0, 0] = 3.0
        domain = np.ones((20, 1, 17), bool)
        domain[2, 0, 2] = False
        can = domain[2:18].copy()
        z = dict(
            token=np.array(token),
            restricted_id=np.array("b"),
            joints=np.arange(17),
            frames=np.arange(2, 18),
            pre_score=pre,
            score=pre[1:-1],
            can=can,
            detection_domain=domain,
            peak=pre[1:-1] > 0,
        )
        ev.trace(z, pred)
        for field in ("can", "peak"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ev.trace(dict(z, **{field: np.roll(z[field], 1, axis=-1)}), pred)
        sides = {
            "ScaleNorm": (
                np.zeros_like(can)[None],
                [dict(can=ev.content(np.roll(can, 1, axis=-1)))],
            )
        }
        with self.assertRaises(ValueError):
            ev.check_masks(z, pred, {}, sides, 0)

    def test_source_order_and_missing_draw(self):
        rows = []
        for v in [1, 2]:
            for c, d in [("C0", None), ("C4", 1), ("C4", 2), ("C4", 3)]:
                ident = fp([v, d])
                rows.append(
                    dict(
                        video=v,
                        anchor=2,
                        source_id=fp(v),
                        input_id=ident,
                        observable_id=ident,
                        truth_id=ident,
                        sample=f"{v}-2",
                        split="test",
                        condition=c,
                        draw=d,
                        seed=d,
                        token=fp([["test", v, 2, c, d], ident, ident]),
                    )
                )
        ev.roster(rows, "test", ["C0", "C4"])
        for bad in (
            rows[:-1],
            rows[4:] + rows[:4],
            rows[:4] * 2,
            [dict(rows[0], split="validation"), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                ev.roster(bad, "test", ["C0", "C4"])

    def test_missing_wrong_stage_and_manifest(self):
        with self.assertRaises(FileNotFoundError):
            check_stage(stats.POLICIES, ev.SCHEMA, dict(purpose="1.2"))
        with self.assertRaises(FileNotFoundError):
            check_stage(stats.FIGURE, "atsr.presentation.d4.v1")
        with TemporaryDirectory() as wd:
            path = Path(wd).resolve() / "joint.json"
            src = dict(path="../b.json", sha256="a" * 64)
            save(
                path,
                dict(
                    schema=ev.JOINT,
                    entry="atsr-score",
                    formal=False,
                    sources=dict(validation=src, test=src),
                    **ev.VERIFY,
                ),
            )
            with self.assertRaises(ValueError):
                ev.joined(path, sha(path))
            with self.assertRaises(ValueError):
                ev.joined(path, "3" * 64)

    def test_table_visible_values_and_order(self):
        records = []
        for c in ev.CONDS:
            for d in [None] if c == "C0" else [1, 2, 3]:
                metrics = {k: ev.rate(1, 4) for k in ev.METRICS}
                records.append(
                    dict(draw=d, condition=c, metrics={name: metrics for name in ev.PAIR})
                )
        rows = [
            dict(
                condition=c,
                strategy=a,
                metrics={
                    k: stats.summary([25] * (1 if c == "C0" else 3))
                    for k in (stats.CLEAN if c == "C0" else ev.METRICS)
                },
            )
            for c in ev.CONDS
            for a in ev.PAIR
        ]
        data = dict(query=stats.POLICIES, table=rows, rounds=records)
        title = tables.caption(data["query"])
        tex = tables.render(data, title)
        cells = tables.check(data, title, tex)
        self.assertEqual(len(cells), 40)
        self.assertEqual(cells[1]["reason"], "not_applicable")
        self.assertEqual(tables.number("uar", stats.summary([None, 0, None]), False), "0.000 [1]")
        for bad in (tex.replace("25.00", "29.00", 1), tex.replace("全局", "逐关节", 1)):
            with self.assertRaises(ValueError):
                tables.check(data, title, bad)
        changed = deepcopy(data)
        changed["table"][0]["metrics"]["cov"]["mean"] = 24
        with self.assertRaises(ValueError):
            tables.check(changed, title, tables.render(changed, title))

    def test_reference_line_is_checked(self):
        with TemporaryDirectory() as wd:
            f = Path(wd) / "x.svg"
            f.write_text(
                '<svg width="416.692913pt"><g id="preset"><path d="M 1 2 L 3 4"/></g></svg>'
            )
            points = np.array([[1.0, 2.0], [3.0, 4.0]]) * 25.4 / 72
            audit = dict(scenes=[], texts={}, segments=[dict(id="preset", ends=points)])
            plot.check_svg(f, audit)
            points[1, 1] += 1
            with self.assertRaises(ValueError):
                plot.check_svg(f, audit)
