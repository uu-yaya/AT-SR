import unittest

import numpy as np

from utils.experiment.scoring import recognition_59b as table
from utils.experiment.scoring.recognition_comparison import residuals


class Table(unittest.TestCase):
    def test_true_pair(self):
        # 同一轮 1、9 个成员的视频。按片段汇总，不按视频等权。
        keys = [["synthetic/test", int(i > 0), i] for i in range(10)]
        roster = [str(i) for i in range(10)]
        labels = [0] * 10
        a = [2, 0, 2] + [1] * 7
        left = [a, a, a]
        right = [[0, 0, 3] + [1] * 7, [2, 1, 3] + [1] * 7, [0, 1, 3] + [1] * 7]
        rows = [
            table.round_pair("a", "b", d, labels, p, q, roster, keys)
            for d, (p, q) in enumerate(zip(left, right), 1)
        ]
        self.assertEqual([r["pp"] for r in rows], [10, -10, 0])
        self.assertEqual([r["changed"] for r in rows], [2, 2, 3])
        self.assertEqual([r["wrong_to_wrong"] for r in rows], [1, 1, 1])
        self.assertEqual([v["n"] for v in rows[0]["videos"]], [1, 9])
        self.assertEqual([v["net"] for v in rows[0]["videos"]], [1, 0])
        result = table.summary(rows)
        self.assertEqual((result["pp"]["mean"], result["pp"]["sd"]), (0.0, 10.0))
        self.assertEqual((rows[2]["pf"], rows[2]["nf"]), (1, 1))
        self.assertEqual((rows[0]["a_mca"], rows[0]["b_mca"]), (0.1, 0.2))
        self.assertIsNone(rows[0]["mpca_pp"])
        self.assertIsNone(table.summary(rows[:1])["pp"]["sd"])
        with self.assertRaises(ValueError):
            table.round_pair("a", "b", 1, labels, a[:-1], a, roster, keys)
        with self.assertRaises(ValueError):
            table.round_pair("a", "b", 1, labels, a, a, roster, keys[:-1] + keys[:1])

    def test_residual(self):
        points = [dict(point=[0, j, 4], scale=4) for j in range(4)]
        b = dict(
            windows={"C7/1": [dict(direction_id="r")]},
            records={"direction_id": {"r": dict(points=points)}},
        )
        x = np.zeros((20, 12, 17, 2))
        y = x.copy()
        y[4, 0, :4, 0] = [4.0, 4.0, 4.0, 1.0]
        alarm = np.zeros(x.shape[:-1], bool)
        alarm[4, 0, 1:4] = True
        take = np.zeros_like(alarm)
        take[4, 0, 3] = True
        f = dict(
            trace_xoff=y,
            trace_alarm=alarm,
            trace_sor_accepted=take,
            trace_sor_idx=np.array([[0, 4, 0, j] for j in (1, 2, 3)]),
            trace_sor_available=np.array([False, True, True]),
        )
        rows = residuals(b, 1, [dict(xy=x)], [f])[0]
        self.assertEqual(
            [r["status"] for r in rows],
            ["missed", "unavailable", "rejected", "accepted"],
        )
        self.assertEqual([r["residual"] for r in rows], [1.0, 1.0, 1.0, 0.25])

    def test_compare_order(self):
        groups = table.groups()
        self.assertEqual(len(groups), 12)
        self.assertEqual(len(groups["C5/Miss-Only"]), 6)
        self.assertEqual(len(groups["C0/Naive-Rep"]), 2)
        self.assertEqual(len(groups["C2/mask-vs-raw"]), 6)

    def test_missing_case_isolation_before_labels(self):
        from unittest.mock import patch
        from pathlib import Path
        from utils.experiment.scoring import recognition_comparison as cmp
        from utils.experiment.inputs.build import fingerprint

        jobs = {fingerprint(k): [k] for k in ("a", "b", "c")}
        doc: dict = dict(
            grant=dict(base_generator="x", generator="y"),
            ticket=dict(jobs=jobs),
            cases={k: dict(file=k) for k in "abc"},
        )

        def array(path, pin):
            if pin == "a":
                raise ValueError("Wrong prediction version")
            return pin

        with (
            patch.object(cmp.windows, "document", return_value=doc) as opened,
            patch.object(cmp.cases, "generator", return_value="x"),
            patch.object(cmp, "generator", return_value="y"),
            patch.object(cmp.cc, "header", return_value=dict.fromkeys("abc")),
            patch.object(cmp.ev, "task_ids", side_effect=lambda x: x),
            patch.object(cmp.spec, "arrays", side_effect=array),
            patch.object(cmp.recognition_paths, "check_case") as verify,
            patch.object(cmp, "save") as save,
        ):
            with self.assertRaisesRegex(ValueError, "Failed a"):
                cmp.open_rows(
                    Path("seal.json"),
                    "s",
                    "g",
                    "private",
                    {"x": "ab", "y": "bc"},
                    Path("."),
                )
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(verify.call_count, 2)
            report = save.call_args.args[1]
            self.assertEqual(report["blocked"], ["x"])
            self.assertEqual(report["retry_separately"], ["y"])
            _, data = cmp.verify(
                Path("seal.json"), "s", "g", scopes={"y": "bc"}, out=Path(".")
            )
            self.assertEqual(set(data), {"b", "c"})

    def test_c0_sources_are_alternatives_not_independent_dependencies(self):
        from pathlib import Path
        from unittest.mock import patch
        import json
        from tempfile import TemporaryDirectory
        from utils.experiment.scoring import recognition_comparison as cmp
        from utils.experiment.inputs.build import fingerprint

        c0 = ["Clean-Ref:C0", "Naive-Rep:C0", "AT-SR:C0"]
        jobs = {
            fingerprint(k): dict(inputs=["original" if k in c0 else "other"], id=k)
            for k in c0 + ["other"]
        }
        doc: dict = dict(
            grant=dict(base_generator="x", generator="y"),
            ticket=dict(jobs=jobs),
            cases={
                v["id"]: dict(file=v["id"], input=v["inputs"][0]) for v in jobs.values()
            },
        )
        scopes = {"base": c0, "separate": ["other"]}
        unavailable = set(c0)

        def array(path, pin):
            if pin in unavailable:
                raise FileNotFoundError(pin)
            return doc["cases"][pin]["input"]

        with (
            TemporaryDirectory() as work,
            patch.object(cmp.windows, "document", return_value=doc) as opened,
            patch.object(cmp.cases, "generator", return_value="x"),
            patch.object(cmp, "generator", return_value="y"),
            patch.object(cmp.cc, "header", return_value=doc["cases"]),
            patch.object(cmp.ev, "task_ids", side_effect=lambda x: [x["id"]]),
            patch.object(cmp.ev, "observable", side_effect=lambda x: x),
            patch.object(cmp.spec, "observable", side_effect=lambda x: x),
            patch.object(cmp.spec, "arrays", side_effect=array),
            patch.object(cmp.recognition_paths, "check_case"),
        ):

            def check(rows):
                with self.assertRaises(ValueError):
                    cmp.verify(Path("seal.json"), "s", "g", scopes=rows, out=Path(work))
                return json.loads((Path(work) / "blocked.json").read_bytes())

            report = check(scopes)
            self.assertEqual(report["blocked"], ["base", "separate"])
            self.assertEqual(report["retry_separately"], [])
            self.assertEqual(
                {r["case"] for r in report["shared"][0]["sources"]}, unavailable
            )
            other = {"separate": ["other"]}
            self.assertEqual(check(other)["blocked"], ["separate"])
            unavailable.remove(c0[1])
            self.assertEqual(check(scopes)["retry_separately"], ["separate"])
            _, data = cmp.verify(
                Path("seal.json"), "s", "g", scopes=other, out=Path(work)
            )
            self.assertEqual(data[c0[1]], "original")
            self.assertEqual(opened.call_count, 4)
