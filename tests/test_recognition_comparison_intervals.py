"""V14 在比较封存上复评。计数反例独立于网络，不发放预测凭据。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from utils.io import read, save, sha
from utils.experiment import recognition_contract as rc, recognition_evidence as ev
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.scoring import (
    recognition_bootstrap as boot,
    recognition_comparison as cmp,
    recognition_comparison_intervals as ci,
    recognition_intervals as intervals,
)


class SourceTests(unittest.TestCase):
    def test_joint_order(self):
        scopes = ci.scopes()
        self.assertEqual(
            list(scopes),
            [
                "59b/C5/Miss-Only",
                "59b/C5/Naive-Rep",
                "59b/C6/Miss-Only",
                "59b/C6/Naive-Rep",
                "62/C5/ITRC",
                "62/C6/ITRC",
                "62/C4/SCG",
                "62/C5/SCG",
                "62/C6/SCG",
                "62/C5/OFMR",
                "62/C6/OFMR",
                "62/C14/RMFM",
            ],
        )
        self.assertEqual(len(set().union(*scopes.values())), 48)
        self.assertTrue(all(len(v) == 6 for v in scopes.values()))
        order = rc.comparisons(rc.config())
        order[0], order[1] = order[1], order[0]
        with patch.object(rc, "comparisons", return_value=order):
            with self.assertRaisesRegex(ValueError, "order"):
                ci.scopes()

    def test_only_needed_files_and_before_labels(self):
        jobs = {
            fp(n): dict(inputs=[n], method=r["method"], basis="test")
            for n, r in rc.expand(["all"]).items()
        }
        ids = {ev.task_ids(j)[0]: (j["method"], j["inputs"][0]) for j in jobs.values()}
        doc = dict(
            grant=dict(base_generator="v"),
            ticket=dict(jobs=jobs),
            cases={k: dict(file=k) for k in ids},
        )
        seen = []

        def arrays(path, ident):
            seen.append(ids[ident][1])
            if ids[ident][1] == "AT-SR:C5:1":
                raise ValueError("broken")
            return {}

        with (
            TemporaryDirectory() as tmp,
            patch.object(cmp.windows, "document", return_value=doc) as load,
            patch.object(cmp.cases, "generator", return_value="v"),
            patch.object(cmp.cc, "header", return_value=ids),
            patch.object(cmp.spec, "arrays", side_effect=arrays),
            patch.object(cmp.recognition_paths, "check_case"),
        ):
            with self.assertRaisesRegex(ValueError, "Failed"):
                ci.score(
                    Path("seal.json"),
                    seal_sha256="s",
                    grant_sha256="g",
                    binding=Path("private.json"),
                    out=Path(tmp),
                )
            load.assert_called_once_with(Path("seal.json"), "s")
            self.assertCountEqual(seen, rc.expand(["intervals"]))
            blocked = read(Path(tmp) / "blocked.json")
            self.assertCountEqual(
                blocked["blocked"],
                [k for k, v in ci.scopes().items() if "AT-SR:C5:1" in v],
            )
            self.assertNotIn("retry_separately", blocked)
            self.assertCountEqual(
                blocked["not_directly_affected"],
                [k for k, v in ci.scopes().items() if "AT-SR:C5:1" not in v],
            )
            self.assertTrue(blocked["requires_full_interval_recheck"])
            self.assertFalse((Path(tmp) / "intervals.json").exists())

    def test_same_prediction_different_template(self):
        name = "Miss-Only:C5:1"
        job = dict(
            method="Miss-Only",
            inputs=["first", "other"],
            basis="basis",
            source="source",
        )
        ids = ev.task_ids(job)
        ticket = dict(
            members=list(rc.tokens()),
            assignment=[i % 2 for i in range(1337)],
            jobs={fp(name): job},
        )
        doc = dict(
            ticket=ticket,
            cases={k: dict(prediction=0, call=k) for k in ids},
            before={},
            grant={"ticket_sha256": "ticket"},
            reused=[],
            previous=None,
        )
        plan = {name: dict(method="Miss-Only")}
        data = {k: dict(logits=np.eye(8)[0]) for k in ids}
        sources, classes = ci.recover(doc, data, plan, None)
        self.assertEqual(set(classes[name].values()), {0})
        sources["pieces"][name]["templates"].reverse()
        with patch.object(ci.recognition_62, "references", return_value=sources):
            with self.assertRaisesRegex(ValueError, "template"):
                ci.recover(doc, data, plan, None)

    def test_separate_registered_keys(self):
        a, b = rc.tokens()[:2]
        ticket = {"members": [a, b]}
        items = [
            dict(token=t, key=k, label=i)
            for i, (t, k) in enumerate(zip((a, b), rc.roster()))
        ]
        self.assertEqual(cmp.keyed_labels(dict(members=items[::-1]), ticket), [0, 1])
        for r in (
            items[1],
            dict(items[0], key=items[1]["key"]),
            dict(items[0], label=True),
        ):
            with self.assertRaises(ValueError):
                cmp.keyed_labels(dict(members=[r, items[1]]), ticket)

    def test_reject_other_consistent_index_stream(self):
        videos = sorted(rc.config()["video_sizes"])
        cfg, idx, freq = boot.sample(videos)
        # 即使重数也同步换位，仍须对应原登记种子。
        for bad, counts in ((idx[::-1], freq[::-1]), (idx - 1, freq)):
            with patch.object(boot, "sample", return_value=(cfg, bad, counts)):
                with self.assertRaises(ValueError):
                    ci.registered_sample(videos)


class JointIntervals(unittest.TestCase):
    """手造非退化的逐片段分类，不冒充合成前向结果。"""

    truth: dict
    predictions: dict
    sources: dict
    report: dict
    arrays: dict
    refs: list

    @classmethod
    def setUpClass(cls):
        tokens = rc.tokens()
        cls.truth = {t: i % 8 for i, t in enumerate(tokens)}
        cls.predictions = {}
        cls.sources = dict(assignment=[i % 4 for i in range(len(tokens))], pieces={})
        for j, (name, task) in enumerate(rc.expand(["intervals"]).items()):
            cls.sources["pieces"][name] = dict(
                templates=[fp([name, x]) for x in range(4)]
            )

            # 两个 C5 对照分别全错、全对，完整方案逐轮有不同的正确率。
            def choose(i, task=task, j=j):
                if task["method"] == "Naive-Rep":
                    return i % 8
                if task["method"] == "Miss-Only":
                    return (i + 1) % 8
                return i % 8 if i % 5 < task["draw"] else (i + 1 + j % 7) % 8

            cls.predictions[name] = {t: choose(i) for i, t in enumerate(tokens)}
        with patch.object(intervals, "labels", side_effect=AssertionError):
            cls.report, cls.arrays, cls.refs = intervals.calculate(
                cls.predictions, cls.truth, sample=ci.registered_sample
            )

    def test_rounds_refs_and_nonzero_variation(self):
        report, refs = deepcopy(self.report), deepcopy(self.refs)
        ci.confirm(
            report, self.arrays, refs, self.sources, self.predictions, self.truth
        )
        self.assertEqual(
            [r["direction"] for r in report["comparisons"][:2]],
            ["increase", "decrease"],
        )
        self.assertEqual(
            [r["key"] for r in report["table62a"]["summary"]], list(ci.scopes())[4:]
        )
        self.assertEqual(len(report["table59b"]["rounds"]), 12)
        self.assertEqual(len(refs), 16044)
        self.assertTrue(all(r["round_sd_pp"] > 0 for r in report["comparisons"][:4]))
        self.assertEqual(self.arrays["difference_pp"].shape, (10000, 12))
        self.assertEqual(sum(v["n"] for v in report["rounds"][0]["videos"]), 1337)
        self.assertGreater(np.ptp(self.arrays["difference_pp"][:, 0]), 0)
        self.assertEqual(refs[0]["token"], rc.tokens()[0])
        self.assertEqual(refs[0]["a_prediction"], 1)
        self.assertEqual(refs[0]["b_prediction"], 0)
        self.assertEqual(refs[0]["label"], 0)
        self.assertNotIn("mpca_bounds", report["comparisons"][0])

    def test_same_size_substitutions(self):
        for fault in ("round", "video", "token", "column"):
            with self.subTest(fault=fault):
                report = deepcopy(self.report)
                arrays = self.arrays.copy()
                refs = self.refs.copy()
                if fault == "round":
                    report["rounds"][0]["draw"] = 2
                elif fault == "video":
                    arrays["b_correct"] = arrays["b_correct"].copy()
                    arrays["b_correct"][0, 0, 0] += 1
                elif fault == "token":
                    refs[0] = refs[1]
                else:
                    report["comparison_order"] = report["comparison_order"][::-1]
                with self.assertRaises(ValueError):
                    ci.confirm(
                        report, arrays, refs, self.sources, self.predictions, self.truth
                    )

    def test_replay_compares_matrix_even_when_pinned_report_matches(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            receipt = intervals.publish(
                root, deepcopy(self.report), self.arrays, self.refs
            )
            path = Path(receipt["report"])
            ci.compare(
                path, receipt["report_sha256"], self.report, self.arrays, self.refs
            )
            wrong = dict(self.arrays, indices=self.arrays["indices"][::-1])
            with self.assertRaisesRegex(ValueError, "array indices"):
                ci.compare(
                    path, receipt["report_sha256"], self.report, wrong, self.refs
                )
            doc = read(path)
            doc["comparison_order"].reverse()
            save(path, doc)
            with self.assertRaisesRegex(ValueError, "digest"):
                ci.compare(
                    path, receipt["report_sha256"], self.report, self.arrays, self.refs
                )
            with self.assertRaisesRegex(ValueError, "comparison_order"):
                ci.compare(path, sha(path), self.report, self.arrays, self.refs)
