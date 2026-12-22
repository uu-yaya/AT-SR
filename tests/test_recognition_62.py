import unittest
from copy import deepcopy
from unittest.mock import patch

from utils.experiment import recognition_comparison as cc, recognition_contract as rc
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.scoring import recognition_ablation as ab


class Table62(unittest.TestCase):
    def test_cold_and_incremental(self):
        table, section = cc.pieces(["110"]), cc.pieces(["108", "110"])
        self.assertEqual(table, rc.expand(["62"]))
        self.assertEqual(section, rc.expand(["4.5"]))
        self.assertEqual((len(table), len(section)), (36, 43))
        previous = cc.pieces(["105"])
        self.assertEqual(len(section.keys() - previous.keys()), 27)
        self.assertEqual(len(section.keys() | previous.keys()), 99)
        self.assertEqual(
            {k for k in table if k.startswith("AT-SR") and k not in previous},
            {f"AT-SR:C14:{d}" for d in range(1, 4)},
        )

    def test_projection(self):
        from utils.experiment.scoring.recognition_62 import groups

        self.assertEqual(
            list(groups(None)),
            [
                "C5/ITRC",
                "C6/ITRC",
                "C4/SCG",
                "C5/SCG",
                "C6/SCG",
                "C5/OFMR",
                "C6/OFMR",
                "C14/RMFM",
            ],
        )
        for bad in ([], ["C5/SCG"] * 2, ["C4/RMFM"]):
            with self.assertRaises(ValueError):
                groups(bad)
        self.assertEqual(groups(["C14/RMFM"])["C14/RMFM"], cc.pieces(["109"]))

    def test_independent_sets(self):
        # 局部仅第 0、2、4，实收变化仅第 1–4。第 3 件双错异类。
        rows = [
            dict(
                local=i % 2 == 0,
                positions=[[i]] if i % 2 == 0 else [],
                input=i != 0,
                components=int(i != 0),
                replayed_flip=False,
            )
            for i in range(5)
        ]
        assignment = list(range(5))
        left, right, labels = [1, 2, 1, 2, 3], [1, 1, 2, 3, 1], [1] * 5
        result = ab.locations("SCG", rows, assignment, left, right, labels)
        self.assertEqual(
            result["indices"],
            dict(
                local=[0, 2, 4],
                input=[1, 2, 3, 4],
                prediction=[1, 2, 3, 4],
                pf=[1, 4],
                nf=[2],
            ),
        )
        for name in result["indices"]:
            bad = deepcopy(result)
            bad["indices"][name][0] = 0 if name != "local" else 1
            with self.assertRaisesRegex(ValueError, name):
                ab.check_indices(bad, assignment, left, right, labels)
        self.assertEqual(fp(result["templates"]), fp(rows))

    def test_signed_draws(self):
        keys = [("synthetic", 1 if i == 0 else 2, i) for i in range(8)]
        roster = [fp(k) for k in keys]
        labels = list(range(8))
        full = [0, 1, 2, 3, 4, 5, 6, 0]
        controls = [[7, 1, 2, 3, 4, 5, 6, 1], labels, full]
        with (
            patch.object(rc, "roster", return_value=keys),
            patch.object(rc, "tokens", return_value=roster),
        ):
            rounds = [
                ab.pair("control", "full", i + 1, labels, p, full)
                for i, p in enumerate(controls)
            ]
        result = ab.summary(rounds)
        self.assertEqual([r["net"] for r in rounds], [1, -1, 0])
        self.assertEqual([r["wrong_to_wrong"] for r in rounds], [1, 0, 0])
        self.assertEqual(result["pp"], dict(n=3, mean=0.0, sd=12.5))
        self.assertEqual(result["mpca_pp"], result["pp"])

    def test_video_counts_and_direction(self):
        keys = [
            ["synthetic", 1, 10],
            ["synthetic", 2, 10],
            ["synthetic", 2, 30],
            ["synthetic", 2, 50],
            ["synthetic", 2, 70],
        ]
        roster = [fp(k) for k in keys]
        labels = [1] * 5
        left = [2, 1, 2, 1, 2]
        for third, changed in [(3, 4), (2, 3)]:
            right = [1, 1, third, 2, 1]
            with (
                patch.object(rc, "roster", return_value=keys),
                patch.object(rc, "tokens", return_value=roster),
            ):
                row = ab.pair("x", "y", 1, labels, left, right)
            self.assertEqual(
                (row["left"], row["right"], row["pf"], row["nf"], row["changed"]),
                (2, 3, 2, 1, changed),
            )
            self.assertEqual([v["n"] for v in row["videos"]], [1, 4])
            self.assertEqual([v["net"] for v in row["videos"]], [1, 0])
            self.assertEqual((row["pp"], row["a_mca"], row["b_mca"]), (20, 0.4, 0.6))
            self.assertIsNone(row["mpca_pp"])
