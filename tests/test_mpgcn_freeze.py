"""V13–14 仅合成模型、标签与历史替身。"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys

import torch

from utils.io import read, save, sha
from utils.experiment import mpgcn_series as spec, ofmr_cli
from utils.experiment.inputs.mpgcn_validation import prepare
from utils.experiment.predict import mpgcn_series as generate, mpgcn_frozen as public
from utils.experiment.scoring import mpgcn_series as scoring, mpgcn_freeze as private


class Freeze(TestCase):
    root: Path
    public_input: Path
    receipt: Path
    args: dict
    package: dict

    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        data = prepare(out=cls.root)
        cls.public_input = Path(data["public"])
        run = cls.root / "run"
        run.mkdir()
        series = generate.issue(Path(data["public"]), scenario="first50", out=run)
        raw = Path(series["series"])
        kwargs = dict(
            series_sha256=series["series_sha256"], binding=Path(data["binding"])
        )
        score = scoring.score(raw, out=run, **kwargs)
        ledger = Path(score["ledger"])
        args = [
            "atsr-score",
            "--review-mpgcn",
            str(ledger),
            "--ledger-sha256",
            score["ledger_sha256"],
            "--series",
            str(raw),
            "--series-sha256",
            series["series_sha256"],
            "--binding",
            data["binding"],
            "--output-root",
            str(cls.root),
        ]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as output:
            ofmr_cli.score()
        cls.receipt = Path(output.getvalue().strip())
        cls.args = dict(
            **kwargs,
            series=raw,
            ledger=ledger,
            ledger_sha256=score["ledger_sha256"],
            review_sha256=sha(cls.receipt),
        )
        with patch.object(
            spec.Probe, "forward", side_effect=AssertionError("scoring is read-only")
        ):
            cls.package = private.freeze(cls.receipt, out=run, **cls.args)

    def test_first50_handoff(self):
        witness = read(self.receipt)
        self.assertEqual(
            (witness["epoch"], witness["ties"], witness["correct"]), (50, [50], 735)
        )
        path = Path(self.package["identity"])
        self.assertEqual(
            {p.name for p in path.parent.iterdir()}, {"identity.json", "model.json"}
        )
        identity = read(path)
        self.assertFalse(identity["formal_eligible"])
        self.assertEqual(sha(path.with_name("model.json")), witness["state_sha256"])
        self.assertTrue(
            all(not p.stat().st_mode & 0o222 for p in path.parent.iterdir())
        )
        with patch.object(scoring, "review", side_effect=AssertionError):
            net = public.load(path, self.package["identity_sha256"], purpose="Verify")
        self.assertFalse(net.training)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        self.assertEqual(net.boundary.item(), 737)

    def test_missing_and_formal_do_not_fall_back(self):
        path = Path(self.package["identity"])
        with (
            patch("torch.load", side_effect=AssertionError),
            patch.object(torch.optim.SGD, "step", side_effect=AssertionError),
        ):
            for name in (path, path.with_name("missing")):
                with self.assertRaisesRegex(ValueError, "Formal"):
                    public.load(name, self.package["identity_sha256"], purpose="Formal")
            with self.assertRaises((OSError, ValueError)):
                public.load(
                    path.with_name("missing"),
                    self.package["identity_sha256"],
                    purpose="Verify",
                )

    def test_registration_mismatch(self):
        raw = read(self.args["series"])
        for field in ("graph", "features", "classes"):
            data = read(self.args["series"])
            contract = data["header"]["contract"]
            if field == "graph":
                contract[field]["name"] = "other"
            else:
                contract[field].reverse()
            path = self.root / "series.json"
            save(path, data)
            with self.subTest(field=field), self.assertRaises(ValueError):
                spec.manifest(path, sha(path))
        self.assertEqual(raw, read(self.args["series"]))

    def test_stale_or_absent_review(self):
        path = self.root / "verification.json"
        for change in (
            {"epoch": 32},
            {"formal_eligible": True},
            {"mode": "Formal"},
            {"run": "0" * 32},
            {"strict_reload": False},
            {"scope": "registered-validation"},
        ):
            save(path, {**read(self.receipt), **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                private.freeze(
                    path, out=self.root, **{**self.args, "review_sha256": sha(path)}
                )
        path.unlink()
        with self.assertRaises((ValueError, OSError)):
            private.freeze(path, out=self.root, **self.args)
        self.assertFalse((self.root / "inference").exists())

    def test_handoff_rejects_wrong_fields_even_with_new_file_digests(self):
        root = self.root / "tampered"
        root.mkdir()
        src = Path(self.package["identity"])
        model = root / "model.json"
        identity = root / "identity.json"

        def check(info, state):
            save(model, state)
            info["model_sha256"] = sha(model)
            save(identity, info)
            with self.assertRaises((ValueError, KeyError)):
                public.load(identity, sha(identity), purpose="Verify")

        for field in ("parameters", "buffers"):
            for key, value in (
                ("dtype", "<f8"),
                ("shape", [1, 1]),
                ("values", [99.0]),
                ("sha256", "0" * 64),
                ("name", "renamed"),
            ):
                state = read(src.with_name("model.json"))
                tensors = state[field]
                name = next(iter(tensors))
                if key == "name":
                    tensors[value] = tensors.pop(name)
                else:
                    tensors[name][key] = value
                with self.subTest(field=field, key=key):
                    check(read(src), state)
        change: dict
        for change in (
            dict(mode="Formal"),
            dict(formal_eligible=True),
            dict(epoch=True),
            dict(optimizer={}),
            dict(labels=[]),
            dict(run="a" * 32),
        ):
            with self.subTest(change=change):
                check({**read(src), **change}, read(src.with_name("model.json")))
        check(read(src), {**read(src.with_name("model.json")), "run": "a" * 32})
        check(read(src), {**read(src.with_name("model.json")), "optimizer": {}})
        info = read(src)
        info["contract"]["classes"].reverse()
        check(info, read(src.with_name("model.json")))

    def test_genuine_other_epoch_cannot_inherit_approval(self):
        series = self.args["series"]
        head, rows = spec.manifest(series, self.args["series_sha256"])
        # 第 49 轮确属这次运行，逐轮旧入口仍可回放。
        other, _ = spec.fetch(series.parent, head, rows[48])
        spec.restore(other, head, 49)
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "identity.json"
            model = path.with_name("model.json")
            model.write_bytes((series.parent / "state-49.json").read_bytes())
            info = read(self.package["identity"])
            save(path, {**info, "epoch": 49, "model_sha256": sha(model)})
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                public.load(path, self.package["identity_sha256"], purpose="Verify")
            # 即使误用副本摘要，原批准记录也不能授权同一运行的另一个状态。
            with self.assertRaisesRegex(ValueError, "approval"):
                public.load(path, sha(path), purpose="Verify")

    def test_detached_reload_never_opens_private_material(self):
        from utils.experiment.mpgcn_validation import ticket
        from utils.experiment.inputs.build import fingerprint

        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "identity.json"
            source = Path(self.package["identity"])
            path.write_bytes(source.read_bytes())
            model = path.with_name("model.json")
            model.write_bytes(source.with_name("model.json").read_bytes())
            with (
                patch.object(scoring.validation, "join", side_effect=AssertionError),
                patch.object(spec, "fetch", side_effect=AssertionError),
            ):
                net = public.load(
                    path, self.package["identity_sha256"], purpose="Verify"
                )
                with torch.inference_mode():
                    rows = generate.predict(
                        net, ticket(), read(self.args["series"])["header"]["sizes"]
                    )
            expected = read(self.args["series"].parent / "round-50.json")
            self.assertEqual(fingerprint(rows["rows"]), fingerprint(expected["rows"]))
            info = read(path)
            info["approval"] = "0" * 64
            save(path, info)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                public.load(path, self.package["identity_sha256"], purpose="Verify")
            path.write_bytes(source.read_bytes())
            model.unlink()
            with self.assertRaises(FileNotFoundError):
                public.load(path, self.package["identity_sha256"], purpose="Verify")

    def test_corrupt_round_or_foreign_ledger(self):
        run = self.args["series"].parent
        for name in (
            "state-50.json",
            "state-63.json",
            "round-01.json",
            "round-65.json",
        ):
            path = run / name
            original = path.read_bytes()
            try:
                path.write_bytes(b"{}")
                with (
                    self.subTest(name=name),
                    patch.object(
                        scoring.validation, "join", side_effect=AssertionError
                    ),
                    self.assertRaises(ValueError),
                ):
                    private.freeze(self.receipt, out=self.root, **self.args)
            finally:
                path.write_bytes(original)
        other = self.root / "foreign"
        other.mkdir()
        second = generate.issue(self.public_input, scenario="first50", out=other)
        claims = scoring.score(
            Path(second["series"]),
            series_sha256=second["series_sha256"],
            binding=self.args["binding"],
            out=other,
        )
        self.assertNotEqual(second["header"]["run"], read(self.receipt)["run"])
        for changed in (
            dict(ledger=Path(claims["ledger"]), ledger_sha256=claims["ledger_sha256"]),
            dict(series=Path(second["series"]), series_sha256=second["series_sha256"]),
        ):
            with self.assertRaises(ValueError):
                private.freeze(self.receipt, out=other, **{**self.args, **changed})
        self.assertFalse((other / "inference").exists())

    def test_historical_loader_rejects_renamed_artifact_and_checks_epoch(self):
        from atsr import recognition as old
        from atsr.recognizers.profiles import default_mpgcn

        path = self.root / "legacy-renamed.pth.tar"
        torch.save({"epoch": 50, "model": {}}, path)
        with (
            patch.object(torch, "load", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            old.load_model(path, device="cpu")
        self.assertEqual(default_mpgcn()["epoch"], 50)
        self.assertEqual(
            default_mpgcn()["weight_sha256"],
            "0f0440aa8373b38d8a69b3f48ad45048cc6b1d70553bb300b85181199e21e74e",
        )
        # 单独隔离历史入口的轮次检查。仅用内存替身跨过前置文件核验。
        with (
            patch.object(old, "verify"),
            patch.object(old.model, "create", return_value=torch.nn.Linear(1, 1)),
            patch.object(torch, "load", return_value={"epoch": 49}),
            self.assertRaisesRegex(ValueError, "检查点轮次"),
        ):
            old.load_model(path, device="cpu")
        info = read(self.package["identity"])
        pretend = self.root / "model.json"
        pretend.write_bytes(path.read_bytes())
        approval = self.root / "identity.json"
        for content in (path.read_bytes(), public.wire({"epoch": 50, "model": {}})):
            pretend.write_bytes(content)
            save(approval, {**info, "model_sha256": sha(pretend)})
            with (
                patch.object(torch, "load", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                public.load(approval, sha(approval), purpose="Verify")
