"""P7 V10。用既有 P0 工具只生成合成夹具。核验和出图不得调用生成函数。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from utils.io import read, save, sha
from utils.experiment.inputs import batch_stats, selection, weight_evidence
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.inputs.population import offset_plan
from utils.experiment.scoring import presentation_sampling as p
from utils.experiment.scoring import presentation_sampling_draws as draws


def generate_draws(frozen, *, empty=False):
    weights = frozen["weights"]
    members, records = [], []
    roster = [[100, 99], [101, 99]]
    for video, anchor in roster:
        obs = np.ones((20, 2, 17), bool)
        scale = [4 if empty else 8, 4]
        clip = dict(video=video, anchor=anchor, observed=obs.tolist(), scale=scale)
        clip.update(source_id=fp(clip), rounds=[])
        members.append(clip)
        h = obs.copy()
        h[:2] = h[18:] = False
        eligible = h & (np.asarray(scale) >= 5)[None, :, None]
        plan = offset_plan(h, eligible)
        for d, seed in enumerate((36, 4, 5), 1):
            masks = np.zeros((2, *h.shape), bool)
            masks[0, d + 2, 0, 0] = True
            masks[1, 4:9, 0, [7, 9]] = True
            common = eligible & ~masks.any(0)
            row = dict(
                draw=d,
                seed=seed,
                screening={
                    name: np.argwhere(mask.transpose(1, 2, 0)).tolist()
                    for name, mask in zip(("Rand", "Part-5f"), masks, strict=True)
                },
            )
            clip["rounds"].append(row)
            for name, group in (("C4", "weighted"), ("C13", "uniform")):
                key = dict(
                    protocol="demo",
                    data="demo",
                    split="test",
                    video=video,
                    anchor=anchor,
                    draw=d,
                    purpose=f"{group}-points",
                )
                w = np.array(weights) if name == "C4" else None
                item = selection.select(eligible, masks, plan, key, seed, w)
                record = dict(
                    condition=name,
                    multiplier=2,
                    pool_sha256=fp(np.argwhere(common.transpose(1, 2, 0)).tolist()),
                    vectors=[[2 * scale[s], 0] for s, j, t in item["points"]],
                    counts=item["selected_by_joint"],
                    **{
                        k: item[k]
                        for k in ("state", "e", "N", "actual", "points", "zero_reason")
                    },
                )
                if name == "C4":
                    record.update(weight_id=fp(weights))
                    item.update(
                        weights=weights,
                        weight_sha256=fp(weights),
                        weight_version="fixture",
                    )
                records.append(dict(**key, **item))
                row[name] = record
    stats = batch_stats.distribution(
        [("test", *x) for x in roster], ["C4", "C13"], records
    )
    return dict(
        mode="Verify",
        scope="synthetic-Verify",
        formal=False,
        split="test",
        members=members,
        roster=roster,
        frozen=frozen,
        distribution=stats,
    )


def fixture(root, seed=71, *, empty=False):
    """自足的训练和测试均为合成数据，独立封存后仅按回执读取。"""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    obs = np.ones((31, 20, 4, 17), bool)
    obs[:, :, 3] = False
    obs[0, 7, 0, 0] = False
    scale = np.tile([7.0, 4.0, 0.0, 0.0], (31, 1))
    xy = np.random.default_rng(seed).normal(20, 1, (*obs.shape, 2))
    xy[~obs] = 0
    xy[:, 3:6, 1, 15] = 19
    xy[::2, 10, 0, 0, 0] += 7
    np.savez_compressed(
        root / "training.npz",
        videos=np.arange(31),
        anchors=np.full(31, 99),
        observed=obs,
        scale=scale,
        xy=xy,
    )
    videos = {}
    for v, x in enumerate(xy):
        # 逐帧按 P0 的平均顺序计算。
        deviation = x[2:18, :2] - (0.5 * x[1:17, :2] + 0.5 * x[3:19, :2])
        d = np.hypot(deviation[..., 0], deviation[..., 1]) / scale[v, :2, None]
        mask = obs[v, 1:17, :2] & obs[v, 2:18, :2] & obs[v, 3:19, :2]
        videos[v] = [d[..., j][mask[..., j]] for j in range(17)]
    evidence, _ = weight_evidence.analyze(videos)
    evidence.update(
        synthetic=True,
        ok=True,
        mode="Verify",
        formal=False,
        training=dict(videos=list(videos), centers=31 * 544 - 3),
    )
    save(root / "evidence.json", evidence)
    frozen = {
        k: evidence["levels"][3][k]
        for k in ("level", "threshold", "weights", "frequencies", "counts", "exceed")
    }
    save(root / "selections.json", generate_draws(frozen, empty=empty))
    refs = {
        path.stem: dict(path=path.name, sha256=sha(path)) for path in root.iterdir()
    }
    doc = root / "synthetic.json"
    save(
        doc,
        dict(
            schema=p.SCHEMA,
            entry="atsr-inputs",
            mode="Verify",
            scope="synthetic-Verify",
            level="P99.9",
            ok=True,
            formal=False,
            sources=refs,
        ),
    )
    digest = sha(doc)
    (root / "synthetic.pin").write_text(digest + "\n")
    return doc, digest


class Sampling(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name).resolve()
        cls.doc, cls.pin = fixture(cls.base / "synthetic")
        cls.records = read(cls.doc.parent / "selections.json")
        cls.frozen = cls.records["frozen"]

    def test_population(self):
        obs = np.ones((20, 4, 17), bool)
        obs[:, 3] = False
        obs[7, 0, 0] = False
        r, mask = p.population(obs, np.array([6, 4, 0, 0]))
        self.assertEqual(
            [
                r[k]
                for k in (
                    "empty_slots",
                    "universe",
                    "observed",
                    "triplets",
                    "centers",
                    "offset_eligible",
                )
            ],
            [1, 816, 815, 813, 541, 271],
        )
        self.assertEqual(
            [r[k] for k in ("missing_center", "missing_neighbor", "invalid_scale")],
            [1, 2, 272],
        )
        self.assertEqual(mask[:, 1].sum(), 272)

    def test_curve(self):
        curve = p.tail(np.array([0.0, 1.0, 1.0, 2.0]))
        self.assertEqual(curve["exceed"].tolist(), [3, 1, 0])
        self.assertEqual(p.verify_tail(curve, 4, [])["zeros"], 1)
        p.verify_tail(p.tail(np.zeros(4)), 4, [])
        tied = p.tail(np.array([0.0, 1.0, 1.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "严格超阈计数"):
            p.verify_tail(tied, 4, [dict(level="P99", threshold=1.0, total=3)])
        for k in curve:
            bad = {**curve, k: curve[k].copy()}
            bad[k][1] = 0
            with self.assertRaises(ValueError):
                p.verify_tail(bad, 4, [])

    def test_independent_minima(self):
        minima = p.source_minima(
            [[1, 1, 1, 0, 0], [0, 0, 0, 2, 2], [1, 0, 1, 0, 1]] + [[1] * 5] * 14
        )
        self.assertEqual(
            minima,
            dict(minimum=3, minimum_joints=[0, 2], min_videos=2, min_video_joints=[1]),
        )
        rows = []
        for name in p.LEVELS:
            full = p.estimate(name, 1.0, [10] * 17, [1] * 17)
            rows.append(dict(**full, **p.source_minima([[1] * 31] * 17)))
        omitted = [p.omission(row, row, v) for row in rows for v in range(31)]
        table = p.compact(rows, omitted, list(range(31)))
        self.assertEqual(table[0]["videos"], list(range(31)))
        with self.assertRaisesRegex(ValueError, "留一视频"):
            p.compact(rows, omitted[1:] + [omitted[-1]], list(range(31)))

    def test_draw_tvd(self):
        result = draws.distribution(
            [x + [0] * 15 for x in [[1, 5], [3, 3], [2, 4]]], [1 / 3, 2 / 3] + [0] * 15
        )
        self.assertAlmostEqual(result["tvd_mean"], 1 / 9)
        self.assertAlmostEqual(result["tvd_sample_sd"], 1 / (6 * 3**0.5))
        self.assertNotIn("tvd_mean", draws.distribution([[0] * 17] * 3, None))

    def test_evidence(self):
        with (
            patch.object(weight_evidence, "analyze", side_effect=AssertionError),
            patch.object(selection, "select", side_effect=AssertionError),
        ):
            t, c = p.rebuild(p.TAIL, self.doc, self.pin)
            w, _ = p.rebuild(p.WEIGHTS, self.doc, self.pin)
            s, _ = p.rebuild(p.SAMPLE, self.doc, self.pin)
        self.assertEqual(t["tail"]["zeros"], 31)
        self.assertEqual(t["tail"]["knots"], len(c["x"]))
        self.assertEqual(len(w["leave_one_out"]), 186)
        self.assertTrue(all(v["valid"] == 31 for v in w["table24"]))
        self.assertEqual(s["frozen"], self.frozen)
        for grp in s["distribution"].values():
            self.assertAlmostEqual(sum(grp["mean_proportions"]), 1)
            self.assertEqual([v["denominator"] for v in grp["rounds"]], [28] * 3)
        self.assertNotEqual(
            s["selections"][0]["rounds"][0]["C4"]["points"],
            s["selections"][0]["rounds"][0]["C13"]["points"],
        )

    def test_uniform(self):
        a, _ = p.rebuild(p.SAMPLE, self.doc, self.pin)
        b, _ = p.rebuild(p.SAMPLE, *fixture(self.base / "changed", 89))
        self.assertNotEqual(a["frozen"]["weights"], b["frozen"]["weights"])
        self.assertNotEqual(a["selection_sha256"]["C4"], b["selection_sha256"]["C4"])
        self.assertEqual(a["selection_sha256"]["C13"], b["selection_sha256"]["C13"])
        self.assertEqual(a["distribution"]["uniform"], b["distribution"]["uniform"])
        empty, _ = p.rebuild(p.SAMPLE, *fixture(self.base / "none", empty=True))
        self.assertIsNone(empty["distribution"]["weighted"]["tvd_mean"])

    def test_damage(self):
        for key, value in (
            ("weight_id", ""),
            ("condition", "C13"),
            ("N", 13),
            ("e", 271),
            ("multiplier", 1),
            ("pool_sha256", ""),
            ("state", "skipped"),
            ("counts", [1] * 17),
        ):
            s = read(self.doc.parent / "selections.json")
            s["members"][0]["rounds"][0]["C4"][key] = value
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "100/99/1/C4"),
            ):
                draws.selections(s, self.frozen, list(range(31)))
        for pos in ([0, 0, 3], [0, 7, 4], [1, 4, 4], [0, 7, 18]):
            s = read(self.doc.parent / "selections.json")
            s["members"][0]["rounds"][0]["C13"]["points"][0] = pos
            with self.subTest(point=pos), self.assertRaisesRegex(ValueError, "可用池"):
                draws.selections(s, self.frozen, list(range(31)))
        s = read(self.doc.parent / "selections.json")
        item = s["members"][0]["rounds"][0]["C13"]
        item["vectors"][0] = [12, 0]
        with self.assertRaisesRegex(ValueError, "并非 2L"):
            draws.selections(s, self.frozen, list(range(31)))
        item["weight_id"] = fp(self.frozen["weights"])
        with self.assertRaisesRegex(ValueError, "不得依赖权重"):
            draws.selections(s, self.frozen, list(range(31)))

    def test_missing(self):
        with self.assertRaises(ValueError):
            p.rebuild(p.SAMPLE, self.doc, "f" * 64)
        source = read(self.doc)
        source["scope"] = "training-summary-Verify"
        bad = self.base / "partial.json"
        save(bad, source)
        for query in (p.SAMPLE, p.TAIL, p.WEIGHTS):
            with self.assertRaises(FileNotFoundError):
                p.rebuild(query, bad, sha(bad))
        source["level"] = "P99.99"
        save(bad, source)
        with self.assertRaisesRegex(ValueError, "P99.9"):
            p.rebuild(p.TAIL, bad, sha(bad))

    def test_display_cap(self):
        from utils.experiment.scoring.presentation_sampling_plot import steps

        c = p.tail(np.array([0.0, 1.0, 1.0, 1.00004, 1.00007, 1.0001, 1.00011]))
        xs, ys, info = steps(c["x"], c["exceed"], 7, 0.0, 1.00011, 0.01, [1.0, 1.00005])
        self.assertEqual(xs[-1], 1.00011)
        self.assertEqual(ys[-1], 1 / 7 * 100)
        self.assertEqual(info["last_positive_index"], len(c["x"]) - 2)
        self.assertTrue(info["zero_endpoint_omitted"])
        self.assertTrue((np.diff(xs) >= 0).all())
        self.assertTrue((np.diff(ys) <= 0).all())
        self.assertEqual(ys[xs.searchsorted(1.0, side="right") - 1], 4 / 7 * 100)
        self.assertTrue((ys > 0).all())

    def test_export_table(self):
        from utils.experiment.scoring.presentation_sampling_plot import (
            check_table,
            NATIVE,
        )

        out = self.base / "tables"
        out.mkdir()
        result = p.export(out, p.WEIGHTS, self.doc, self.pin, None, None)
        root = out / p.WEIGHTS
        audit = read(root / "visible.json")
        self.assertEqual(len(audit["table6.tex"][0]), 6)
        self.assertEqual(len(audit["table.tex"][0]), 7)
        self.assertEqual(result["scope"], "synthetic-Verify")
        bad = (root / "table.tex").read_text().replace("P99 &", "P99.9 &")
        with self.assertRaisesRegex(ValueError, "读数"):
            check_table(bad, read(root / "detail.json"), NATIVE)
        with self.assertRaises(FileExistsError):
            p.export(out, p.WEIGHTS, self.doc, self.pin, None, None)

    def test_exterior(self):
        import os
        from utils.experiment.scoring.presentation_sampling_plot import fonts

        with patch.dict(os.environ, ATSR_FONT_DIR=""):
            with self.assertRaisesRegex(FileNotFoundError, "ATSR_FONT_DIR"):
                fonts()
        if not os.getenv("ATSR_FONT_DIR"):
            self.skipTest("提供 ATSR_FONT_DIR 后检查完整 SVG")
        out = self.base / "plots"
        out.mkdir()
        for query, n in ((p.SAMPLE, 68), (p.TAIL, 12)):
            result = p.export(out, query, self.doc, self.pin, None, None)
            root = out / query
            audit = read(root / "visible.json")
            self.assertEqual(len(audit["marks"]), n)
            self.assertIn("合成演示", (root / "figure.svg").read_text())
            self.assertTrue(all(sha(out / f) == v for f, v in result["files"].items()))
