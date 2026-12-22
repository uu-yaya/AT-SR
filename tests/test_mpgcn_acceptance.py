"""P5 三入口交接。只用各阶段公开回执和合成材料，不读取真实数据。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys

import torch

from utils.experiment import ofmr_cli
from utils.io import read, sha


class SyntheticAcceptance(TestCase):
    def invoke(self, entry, *args, refusal=None):
        argv = [f"atsr-{entry}", *map(str, args), "--output-root", str(self.root)]
        call = getattr(ofmr_cli, entry)
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()),
        ):
            if refusal is None:
                call()
            else:
                with self.assertRaises(SystemExit) as stop:
                    call()
                self.assertEqual(stop.exception.code, 2)
        path = Path(stdout.getvalue().strip())
        doc = read(path)
        self.assertEqual(doc["entry"], args[0])
        self.assertEqual((doc["mode"], doc["scope"]), ("Verify", "synthetic"))
        self.assertIs(doc["formal"], False)
        self.assertIs(doc["ok"], refusal is None)
        if refusal is not None:
            self.assertIn(refusal, doc["error"])
        return path, doc

    def test_missing_handoff_is_local(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(torch.optim.SGD, "step", side_effect=AssertionError),
            patch.object(torch, "load", side_effect=AssertionError),
        ):
            self.root = Path(tmp).resolve()
            _, inputs = self.invoke("inputs", "--mpgcn-synthetic")
            _, run = self.invoke(
                "predict", "--mpgcn-series", inputs["public"], "--scenario", "tie"
            )
            deps = [
                "--series-sha256",
                run["series_sha256"],
                "--binding",
                inputs["binding"],
            ]
            _, scored = self.invoke(
                "score", "--score-mpgcn-series", run["series"], *deps
            )
            deps.extend(
                ["--series", run["series"], "--ledger-sha256", scored["ledger_sha256"]]
            )
            review = ["--review-mpgcn", scored["ledger"], *deps]
            receipt, selected = self.invoke("score", *review)
            pin = sha(receipt)
            self.assertEqual(selected["entries"], 65 * 773)
            self.assertEqual(selected["ties"], [32, 47])
            _, frozen = self.invoke(
                "score",
                "--freeze-mpgcn",
                receipt,
                "--review-sha256",
                pin,
                "--ledger",
                scored["ledger"],
                *deps,
            )
            self.assertEqual(frozen["model_sha256"], selected["state_sha256"])
            self.assertEqual(frozen["review_sha256"], pin)
            self.assertIs(frozen["formal_eligible"], False)
            identity = Path(frozen["identity"])
            model = identity.with_name("model.json")
            check = [
                "--check-mpgcn-frozen",
                identity,
                "--identity-sha256",
                frozen["identity_sha256"],
            ]
            hidden = model.rename(self.root / "withheld")
            self.invoke(
                "predict", *check, "--require-formal", refusal="No approved Formal"
            )
            self.invoke("predict", *check, refusal="FileNotFoundError")
            self.assertFalse(model.exists())
            _, again = self.invoke("score", *review)
            self.assertEqual(again["correct_by_epoch"], selected["correct_by_epoch"])
            self.assertEqual(sha(receipt), pin)
            self.assertFalse(model.exists())
            hidden.rename(model)
            _, loaded = self.invoke("predict", *check)
            self.assertTrue(loaded["strict_reload"])
            self.assertEqual((loaded["epoch"], loaded["run"]), (32, selected["run"]))
            self.assertEqual(loaded["model_sha256"], selected["state_sha256"])
