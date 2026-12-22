import unittest
from unittest.mock import patch
import numpy as np
from utils.experiment import recognition_comparison as cc, ofmr_contract as p4
from utils.experiment.inputs.recognition_cases import template
from utils.experiment.predict import (
    recognition_paths as paths,
    recognition_table as base,
)
from utils.experiment.scoring import (
    recognition_ofmr as fig,
    recognition_paths as checks,
)


class Endpoints(unittest.TestCase):
    def test_scope(self):
        plan = cc.pieces(["108"])
        self.assertEqual(len(plan), 19)
        self.assertEqual(len(cc.pieces(["105"])), 72)
        self.assertEqual(len(cc.pieces(["106"])), 13)
        self.assertEqual(len(cc.pieces(list(cc.REQUESTS))), 99)
        self.assertIn("Clean-Ref:C0", plan)
        for condition in ("C5", "C6"):
            for draw in (1, 2, 3):
                for m in ("AT-SR", "Unrepaired", "w/o OFMR"):
                    self.assertIn(f"{m}:{condition}:{draw}", plan)

    def test_subset(self):
        # 正误三态 101、101、100、100、001。四格没有任何局部筛选条件。
        for third, n in ((3, 4), (2, 3)):
            out = fig.subset(
                [1, 1, 1, 1, 2], [2] * 5, [2, 1, 2, 1, 2], [1, 1, third, 2, 1], [1] * 5
            )
            self.assertEqual(out["matrix"], [[1, 1], [1, 1]])
            self.assertEqual(out["members"], [0, 1, 2, 3])
            self.assertEqual((out["pf"], out["nf"]), (1, 1))
            self.assertEqual(
                [out["all"][k] for k in ("pf", "nf", "changed")], [2, 1, n]
            )
            self.assertEqual([out["from_raw"][k] for k in ("pf", "nf")], [3, 0])
        self.assertEqual(
            fig.subset([1], [1], [2], [1], [1])["matrix"], [[0, 0], [0, 0]]
        )

    def test_cancel_and_shared(self):
        # 端点 4 同时服务左右两个缺口，左右端点位移在 t=2 相抵。
        rows = fig.links(
            [[0, 1, 0, 9], [0, 2, 0, 9], [0, 3, 0, 9], [0, 5, 0, 9]],
            [[0, 4], [0, 4], [0, 4], [4, -1]],
            [True] * 4,
            [[True, True], [True, True], [True, True], [True, False]],
            [True, False, True, True],
            np.zeros((20, 12, 17), bool),
        )
        self.assertEqual(
            rows["counts"],
            dict(endpoints=2, missing=4, modified_endpoints=2, used=4, changed=3),
        )
        self.assertEqual(rows["endpoints"][1]["links"], [0, 1, 2, 3])
        self.assertEqual(rows["missing"][1]["modified"], [0, 1])
        self.assertTrue(rows["missing"][1]["native"])
        self.assertFalse(rows["missing"][1]["changed"])

    def test_control(self):
        x = template("spike")
        x["observed"][11:15, 7, 10] = False
        full = base.build("AT-SR", x)
        control = paths.with_input_endpoints(x, p4.unpack(full, "trace_"))
        control["logits"] = np.zeros(8, np.float32)
        with patch.object(paths.ofmr, "recover", side_effect=AssertionError):
            checks.inspect("w/o OFMR", control)
            row = fig.clip(x, control, full)
        self.assertEqual(control["fill_scheme"].item(), "M-A")
        self.assertEqual(full["fill_scheme"].item(), "M-B")
        self.assertTrue(row["counts"]["used"] > 0)
        self.assertTrue(row["counts"]["changed"] > 0)
        control["fill_write"][11, 7, 10] = False
        with self.assertRaisesRegex(ValueError, "write"):
            fig.clip(x, control, full)
        control["fill_write"][11, 7, 10] = True
        control["trace_xoff"][10, 7, 10, 0] += 1
        with self.assertRaises(ValueError):
            fig.clip(x, control, full)
