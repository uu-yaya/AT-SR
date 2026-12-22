"""联合表图交叉核对，不能按行号误接等值列。"""

from copy import deepcopy
import unittest

from utils.experiment import recognition_contract as rc
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.scoring import (
    recognition_59a as base,
    recognition_matrix as matrix,
)


class Matrix(unittest.TestCase):
    def test_baseline_projection(self):
        labels = list(range(8))
        plan = rc.expand(["all"])
        preds = {n: labels.copy() for n in plan}
        preds[rc.name(rc.RAW, "C5", 1)] = [1, *labels[1:]]
        report = dict(
            records={k: [dict(prediction=p) for p in v] for k, v in preds.items()},
            metrics={k: base.measures(labels, v) for k, v in preds.items()},
        )
        matrix.baseline(report, labels)
        self.assertEqual(len(report["table60"]), 24)
        self.assertEqual(report["figure17"]["raw"]["rows"][0][1], 1 / 3)
        self.assertEqual(report["table59a"]["C5"]["rounds"][0]["gain_pp"], 12.5)
        self.assertEqual(
            report["table59a"]["C0"]["rounds"][0]["raw"], rc.name(rc.CLEAN, "C0", None)
        )
        self.assertEqual(sum(r["counts"]["101"] for r in report["table60"]), 1)
        bad = deepcopy(report)
        bad["records"][rc.name(rc.RAW, "C5", 1)][0]["prediction"] = 0
        with self.assertRaises(ValueError):
            matrix.baseline(bad, labels)

    def test_interval_key_and_pair(self):
        item: dict = dict(
            a="A", b="B", draw=2, n=7, left=2, right=3, pf=2, nf=1, pp=100 / 7
        )
        row: dict = dict(
            comparison=0,
            a="A",
            b="B",
            draw=2,
            n=7,
            a_correct=2,
            b_correct=3,
            pf=2,
            nf=1,
            delta_pp=100 / 7,
        )
        refs = [dict(index=i) for i in range(7)]
        original = fp(["A", "B", 2, refs])
        item.update(references=refs, references_sha256=original)
        row["table59b_references_sha256"] = original
        matrix.match(item, row, 0)
        other = [refs[1], refs[0], *refs[2:]]
        for own in (original, fp(["A", "B", 2, other])):
            with self.subTest(own=own), self.assertRaises(ValueError):
                matrix.match(
                    dict(item, references=other, references_sha256=own), row, 0
                )
        for field in row:
            with self.subTest(field=field), self.assertRaises(ValueError):
                matrix.match(item, {**row, field: False}, 0)
