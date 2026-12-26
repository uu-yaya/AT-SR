"""报警比例选择、单因素隔离与汇总校验。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import subprocess
import sys
from utils.experiment import (
    grid_entry as entry,
    grid_select as sel,
    grid_review as review,
    grid_test as stages,
)


def entry_row(bp, hit=10000, c0=750, m=10, n=200):
    return dict(bp=bp, correct=hit, c0_correct=c0, changed=m, observed=n)


class AlarmGridTest(TestCase):
    def test_design(self):
        self.assertEqual(len(sel.VERSIONS), 16)
        self.assertEqual(sel.VERSIONS[0], "C0")
        self.assertEqual(
            set(sel.VERSIONS[1:]), {f"C{i}-{j}" for i in range(3, 8) for j in (1, 2, 3)}
        )
        self.assertEqual(sorted(entry.PLAN["order_bp"]), entry.PLAN["levels_bp"])
        self.assertEqual(entry.PLAN["reference_bp"], 50)
        self.assertEqual(15 * sel.N, 11595)

    def test_priority(self):
        self.assertEqual(
            sel.winner([entry_row(10, 10001, 660, 180), entry_row(50)]), [10]
        )
        self.assertEqual(
            sel.winner([entry_row(70, c0=751, m=150), entry_row(50)]), [70]
        )
        self.assertEqual(sel.winner([entry_row(35, m=19, n=400), entry_row(50)]), [35])
        self.assertEqual(
            sel.winner([entry_row(60), entry_row(35), entry_row(50, m=5, n=100)]),
            [50, 60, 35],
        )

    def test_publication(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "decision"
            h = entry.publish(p, {"arm": 1})
            self.assertEqual(entry.publish(p, {"arm": 1}), h)
            with self.assertRaises(ValueError):
                entry.publish(p, {"arm": 2})
            with patch.object(sel, "WORK", Path(d)):
                with self.assertRaises(FileNotFoundError):
                    sel.locked(Path(d) / "bp050")

    def test_threshold_is_only_override(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
from copy import deepcopy
from utils.experiment.grid_entry import setup
from utils.experiment import formal_pad as fp, formal_recover_rules as fr
from atsr.pipeline import _config
old=deepcopy(_config())
rules=fr.rules()
setup(1.2, .008)
assert fp.G==1.2
old['detector']['threshold']=1.2
rules['threshold']=1.2
assert _config()==old and fr.rules()==rules
""",
            ],
            check=True,
        )

    def test_reject_stale_stage(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "bp050"
            entry.publish(
                p / "stages/pad.json",
                dict(stage="pad", parent="ok", lock="wrong", tau=1, files={}),
            )
            with patch.object(stages, "scope", return_value=(p, 0.005, 1)):
                with self.assertRaises(ValueError):
                    stages._parent(p, "local", "ok")

    def test_pairing_and_units(self):
        a = {"keys": [[1, 10], [1, 20], [2, 50]], "labels": [1, 2, 3], "pred": {}}
        b = {**a, "pred": {}}
        for c in sel.CS:
            for i in (1, 2, 3):
                k = f"AT-SR:{c}:{i}"
                a["pred"][k] = [1, 3, 4]
                b["pred"][k] = [1, 2, 4]
        last = review.contrasts(b, a)[-1]
        self.assertEqual((last["PF"], last["NF"], last["n"]), (15, 0, 45))
        self.assertAlmostEqual(last["delta_pp"], 100 / 3)
        self.assertAlmostEqual(last["low_pp"], 0)
        self.assertAlmostEqual(last["high_pp"], 50)
        with self.assertRaises(ValueError):
            review.contrasts({**b, "keys": a["keys"][::-1]}, a)
