"""V03。使用 P5 原三入口，不重做模型登记。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import torch

from tests import test_mpgcn_acceptance
from utils.io import save, sha, read
from utils.experiment.mpgcn_series import Probe
from utils.experiment.inputs import recognition_lineage as gate


class Admission(TestCase):
    def test_controlled(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(torch.optim.SGD, "step", side_effect=AssertionError),
        ):
            self.root = Path(tmp).resolve()
            runner = test_mpgcn_acceptance.SyntheticAcceptance()
            runner.root = self.root
            _, inp = runner.invoke("inputs", "--mpgcn-synthetic")
            _, run = runner.invoke(
                "predict", "--mpgcn-series", inp["public"], "--scenario", "first50"
            )
            series = run["series"]
            deps = [
                "--series-sha256",
                run["series_sha256"],
                "--binding",
                inp["binding"],
            ]
            _, counts = runner.invoke("score", "--score-mpgcn-series", series, *deps)
            ledger = counts["ledger"]
            deps += ["--series", series, "--ledger-sha256", counts["ledger_sha256"]]
            review, _ = runner.invoke("score", "--review-mpgcn", ledger, *deps)
            frozen, package = runner.invoke(
                "score",
                "--freeze-mpgcn",
                review,
                "--review-sha256",
                sha(review),
                "--ledger",
                ledger,
                *deps,
            )
            _, reg = runner.invoke(
                "inputs",
                "--recognition-lineage",
                series,
                "--series-sha256",
                run["series_sha256"],
            )
            args = [
                "--admit-recognition",
                frozen,
                "--freeze-sha256",
                sha(frozen),
                "--identity-sha256",
                package["identity_sha256"],
                "--series",
                series,
                "--ledger",
                ledger,
                "--review",
                review,
                "--binding",
                inp["binding"],
                "--lineage",
                reg["lineage"],
                "--lineage-sha256",
                reg["lineage_sha256"],
            ]
            with patch.object(Probe, "forward", side_effect=AssertionError):
                _, ok = runner.invoke("score", *args)
                self.assertEqual((ok["epoch"], ok["checked_entries"]), (50, 50245))
                runner.invoke("score", *args, "--require-formal", refusal="Formal")
                bad = args.copy()
                bad[5] = "f" * 64
                runner.invoke("score", *bad, refusal="identity pin")
                for field, value in (
                    ("mode", "Formal"),
                    ("origin", "historical"),
                    ("selection", "test"),
                    ("run", "b" * 32),
                ):
                    altered = {**read(reg["lineage"]), field: value}
                    altered_path = self.root / "foreign.json"
                    save(altered_path, altered)
                    runner.invoke(
                        "score",
                        *args[:-3],
                        altered_path,
                        "--lineage-sha256",
                        sha(altered_path),
                        refusal=field,
                    )
                for name in ("rounds", "validation", "train"):
                    altered = read(reg["lineage"])
                    altered[name][2] = altered[name][1]
                    save(altered_path, altered)
                    runner.invoke(
                        "score",
                        *args[:-3],
                        altered_path,
                        "--lineage-sha256",
                        sha(altered_path),
                        refusal=name,
                    )
                modified = read(series)
                modified["rounds"].pop()
                with self.assertRaisesRegex(ValueError, "Missing epoch"):
                    self.bad_series(modified)
                for field in ("graph", "features", "classes", "ball_window"):
                    modified = read(series)
                    modified["header"]["contract"][field] = []
                    with self.assertRaisesRegex(ValueError, "configuration"):
                        self.bad_series(modified)
                model = Path(package["identity"]).with_name("model.json")
                blind = [
                    "--recognition-model",
                    package["identity"],
                    "--identity-sha256",
                    package["identity_sha256"],
                ]
                runner.invoke("predict", *blind)
                runner.invoke("predict", *blind, "--require-formal", refusal="Formal")
                for file in (model, Path(package["identity"])):
                    file.chmod(0o600)
                    try:
                        runner.invoke("score", *args, refusal="read-only")
                        runner.invoke("predict", *blind, refusal="read-only")
                    finally:
                        file.chmod(0o444)
                receipt = read(frozen)
                old = frozen.read_bytes()
                command = receipt["command"].copy()
                command[command.index("--series") + 1] = str(self.root / "other.json")
                for fld, val in (
                    ("selection", "test"),
                    ("origin", "historical"),
                    ("training_executed", True),
                    ("time", None),
                    ("environment", None),
                    ("command", None),
                    ("command", command),
                ):
                    changed = receipt.copy()
                    if val is None:
                        del changed[fld]
                    else:
                        changed[fld] = val
                    save(frozen, changed)
                    try:
                        runner.invoke(
                            "score", *args[:3], sha(frozen), *args[4:], refusal="freeze"
                        )
                    finally:
                        frozen.write_bytes(old)
                original = model.read_bytes()
                model.chmod(0o600)
                model.write_bytes(b"historical epoch50 substitute")
                model.chmod(0o444)
                runner.invoke("score", *args, refusal="digest mismatch")
                model.chmod(0o600)
                model.write_bytes(original)
                model.chmod(0o444)
                runner.invoke("score", *args)

    def bad_series(self, doc):
        p = self.root / "series.json"
        save(p, doc)
        gate.lineage(p, sha(p))
