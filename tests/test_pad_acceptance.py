"""实验 1.1 验收。损坏一侧封存后独立复算未受影响的一侧，只重跑受影响的分支。"""

from unittest import TestCase
from unittest.mock import patch

from tests import test_pad_verify as fixtures
from utils.experiment import pad_cli
from utils.io import read, sha


class PADAcceptance(TestCase):
    def test_replace_one_branch_and_reproduce_d1_without_resampling(self):
        f = fixtures.VerifyPAD()
        f.setUp()
        self.addCleanup(f.doCleanups)
        with patch("numpy.random.default_rng", side_effect=AssertionError):
            ticket = f.prepare("C5")
            other = f.prepare("C5")
        a = f.cli(
            pad_cli.predict, "--pad", ticket, "--pad-scheme", "A", "--run-name", "a"
        )
        b = f.predict(other, "b")
        args = ("--pad-report", "metrics", "--pad-report", "cases")
        first = f.score(a, "--pair-with", b, *args, "--display-digits", "3")
        before = read(first)
        self.assertEqual(
            set(before["reports"]), {"metrics", "transitions", "alarms", "cases"}
        )
        original = {first: sha(first)}
        for link in before["reports"].values():
            original[first.parent / link["file"]] = link["sha256"]
        for folder in (ticket.parent, other.parent, a):
            original.update({p: sha(p) for p in folder.iterdir() if p.is_file()})

        # 同一方案的另一轮覆盖目标文件，文件数保持不变。保留失败现场。
        rounds = {m["draw"]: m for m in before["members"] if m["sample"] == "1-100"}
        src, dst = rounds[1], rounds[2]
        self.assertNotEqual(src["predictions"]["B"], dst["predictions"]["B"])
        damaged = b / dst["details"]
        damaged.write_bytes((b / src["details"]).read_bytes())
        original[damaged] = sha(damaged)
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            failure = f.score(a, "--pair-with", b, *args, blocked="digest mismatch")
        error = read(failure)
        self.assertEqual(error["report_state"], "input_error")
        self.assertIn(dst["token"], error["error"])
        self.assertNotIn("reports", error)
        self.assertEqual(list(first.parents[1].glob("*/pairs.json")), [first])

        with patch("numpy.random.default_rng", side_effect=AssertionError):
            with patch("utils.experiment.predict.pad.one", side_effect=AssertionError):
                single = read(f.score(a, "--rescore"))
            self.assertEqual(
                {m["token"]: m["metrics"] for m in single["members"]},
                {m["token"]: m["rates"]["A"] for m in before["members"]},
            )
            replacement = f.predict(other, "b-retry")
            with patch("utils.experiment.predict.pad.one", side_effect=AssertionError):
                again = f.score(
                    a,
                    "--pair-with",
                    replacement,
                    *args,
                    "--rescore",
                    "--display-digits",
                    "6",
                )
        after = read(again)
        self.assertNotEqual(first, again)
        self.assertNotEqual(before["display"], after["display"])
        self.assertNotEqual(before["runs"]["B"]["run"], after["runs"]["B"]["run"])
        self.assertEqual(before["runs"]["A"], after["runs"]["A"])
        for field in ("members", "batch", "rule_id", "reports"):
            self.assertEqual(before[field], after[field])
        for path, digest in original.items():
            self.assertEqual(sha(path), digest)
