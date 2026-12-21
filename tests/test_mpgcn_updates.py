"""V05。只使用合成监督与小网络，测试调用边界、梯度和独立复算。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from utils.experiment import mpgcn_updates as fmt
from utils.experiment.predict import mpgcn_updates as train
from utils.experiment.scoring import mpgcn_updates as review


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.locked = torch.nn.Parameter(torch.ones(8), requires_grad=False)
        self.bn = torch.nn.BatchNorm1d(8)
        self.head = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.head(self.bn(x)) + self.locked, None


class Steps(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.x = torch.arange(128, dtype=torch.float32).reshape(16, 8) / 40
        self.y = torch.arange(16) % 8
        self.identity = {"mode": "Verify", "kind": "synthetic", "run": "unit"}

    def exercise(self):
        with fmt.seeded():
            initialized = Tiny()
            return train.two_steps(
                initialized, self.x, self.y, self.identity, self.root
            )

    def test_two_steps(self):
        rng = torch.get_rng_state()
        results = self.exercise()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(results[0]["lr"], 0.0)
        self.assertAlmostEqual(results[1]["lr"], 0.1 / 850, delta=1e-15)
        a, b, c = [
            torch.load(self.root / f"state-{i}.pt", weights_only=True) for i in range(3)
        ]
        self.assertFalse(a["optimizer"]["state"])
        self.assertEqual(b["scheduler"]["last_epoch"], 1)
        self.assertEqual(c["scheduler"]["last_epoch"], 2)
        self.assertTrue(
            torch.equal(a["model"]["head.weight"], b["model"]["head.weight"])
        )
        self.assertFalse(
            torch.equal(c["model"]["head.weight"], b["model"]["head.weight"])
        )
        self.assertEqual(int(c["model"]["bn.num_batches_tracked"]), 2)
        self.assertEqual(len(c["optimizer"]["state"]), 4)
        grad = torch.load(self.root / "step-1.pt", weights_only=True)["gradients"]
        self.assertNotIn("locked", grad)
        self.assertTrue(
            torch.equal(
                grad["bn.weight"].add(a["model"]["bn.weight"], alpha=0.0002),
                b["optimizer"]["state"][1]["momentum_buffer"],
            )
        )
        self.assertTrue(torch.equal(a["model"]["locked"], c["model"]["locked"]))
        with patch.object(Tiny, "forward", side_effect=AssertionError):
            with fmt.seeded():
                checks = review.audit(
                    Tiny(),
                    self.identity,
                    self.x,
                    self.y,
                    lambda name: torch.load(self.root / name, weights_only=True),
                )
            self.assertEqual(checks, results)

    def test_faults(self):
        self.exercise()

        def read(name):
            obj = torch.load(self.root / name, weights_only=True)
            if name == filename:
                change(obj)
            return obj

        for filename, change in (
            ("state-0.pt", lambda d: d["model"]["head.weight"].add_(1)),
            (
                "state-1.pt",
                lambda d: d["optimizer"]["state"][1]["momentum_buffer"].add_(1),
            ),
            ("state-1.pt", lambda d: d["model"]["bn.num_batches_tracked"].zero_()),
            ("state-2.pt", lambda d: d["model"]["locked"].zero_()),
            ("state-2.pt", lambda d: d["model"]["head.weight"].add_(1)),
            ("state-2.pt", lambda d: d["scheduler"].update(last_epoch=3)),
            ("step-1.pt", lambda d: d["gradients"]["head.bias"].add_(0.03)),
            ("step-2.pt", lambda d: d["logits"].mul_(2)),
            ("step-2.pt", lambda d: d["gradients"].pop("bn.weight")),
            ("step-2.pt", lambda d: d.update(lr=0)),
            ("step-2.pt", lambda d: d.update(mode="Formal")),
        ):
            with (
                self.subTest(filename=filename, change=change),
                fmt.seeded(),
                self.assertRaises(ValueError),
            ):
                review.audit(Tiny(), self.identity, self.x, self.y, read)

    def test_nonfinite(self):
        net = Tiny()
        net.head.weight.register_hook(lambda g: g * float("nan"))
        with self.assertRaisesRegex(ValueError, "head.weight"):
            train.two_steps(net, self.x, self.y, self.identity, self.root)
        self.assertFalse((self.root / "state-1.pt").exists())

    def test_bad_input(self):
        for x, y in [
            (self.x[:-1], self.y),
            (self.x * float("nan"), self.y),
            (self.x, self.y + 1),
            (self.x, self.y.float()),
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                train.two_steps(Tiny(), x, y, self.identity, self.root)
        self.assertFalse((self.root / "state-0.pt").exists())


class Guard(TestCase):
    def test_version_and_location(self):
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            ticket = base / "verification.json"
            from utils.io import save, sha

            changes: list[dict] = [
                dict(mode="Formal"),
                dict(formal=True),
                dict(scope="synthetic"),
                dict(entry="--mpgcn-batch"),
                dict(ok=False),
            ]
            for change in changes:
                doc = dict(
                    schema="atsr.mpgcn.verify.v1",
                    mode="Verify",
                    formal=False,
                    scope="registered-train",
                    entry="--mpgcn-two-steps",
                    ok=True,
                )
                doc.update(change)
                save(ticket, doc)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    fmt.receipt(ticket, sha(ticket))

    def test_exclusive(self):
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            train.claim(base / "first")
            with self.assertRaises(FileExistsError):
                train.claim(base / "second")

    def test_no_other_source(self):
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            with patch.object(train, "two_steps", side_effect=AssertionError):
                for other in ("validation", "test", "legacy"):
                    with self.subTest(other=other), self.assertRaises(ValueError):
                        train.verify(
                            base / f"{other}.json", p0=base, annotations=base, out=base
                        )


class EndToEnd(TestCase):
    """替换小网络和名册边界，真实走训练及无前向复核入口。"""

    def test_verify_and_offline(self):
        import sys
        from contextlib import redirect_stdout
        from io import StringIO

        import numpy as np

        from utils.experiment import ofmr_cli as cli
        from utils.experiment.inputs import mpgcn_fixed as fixed
        from utils.io import read, sha

        class Flat(Tiny):
            def forward(self, x):
                return super().forward(x.flatten(1)[:, :8])

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        annotations = root / "annotations"
        video = annotations / "1"
        video.mkdir(parents=True)
        txt = video / "annotations.txt"
        txt.write_text("".join(f"{a}.jpg l-set\n" for a in range(100, 116)))
        rows = [
            dict(split="train", video=1, anchor=a, human="f" * 64, ball="e" * 64)
            for a in range(100, 116)
        ]
        self.enterContext(
            patch.object(
                fixed, "commitments", return_value=[fixed.fingerprint(r) for r in rows]
            )
        )
        self.enterContext(patch.dict(fixed.IDS, train=fixed.fingerprint(rows)))
        self.enterContext(patch.object(fmt.direct, "initialize", Flat))
        self.enterContext(
            patch.object(
                train.mpgcn_supervision,
                "registration",
                return_value=(
                    [(1, r["anchor"], sha(txt)) for r in rows],
                    {"mock": True},
                ),
            )
        )
        ticket = fixed.issue(root, "train", rows)
        x = np.ones((16, 4, 4, 20, 216, 1), np.float32)

        def call(fn, *args):
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "test",
                        *map(str, args),
                        "--p0",
                        str(root),
                        "--output-root",
                        str(root),
                    ],
                ),
                redirect_stdout(StringIO()) as buf,
            ):
                fn()
                return Path(buf.getvalue().strip())

        with patch.object(
            train.mpgcn_batch, "inputs", return_value=(rows, x, x.copy(), [])
        ):
            receipt = call(
                cli.predict, "--mpgcn-two-steps", ticket, "--annotations", annotations
            )
        self.assertFalse(read(receipt)["context"]["settings"]["formal_eligible"])
        digest = sha(receipt)
        txt.unlink()
        with (
            patch.object(Flat, "forward", side_effect=AssertionError),
            patch.object(torch.optim.SGD, "step", side_effect=AssertionError),
            patch.object(train, "two_steps", side_effect=AssertionError),
        ):
            audited = call(
                cli.score, "--check-mpgcn-updates", receipt, "--receipt-sha256", digest
            )
        self.assertEqual(read(audited)["steps"], read(receipt)["steps"])
        (receipt.parent / "training.json").unlink()
        state, ctx = fmt.training_state(receipt, digest)
        self.assertEqual(state["step"], 2)
        self.assertEqual(state["context_sha256"], fixed.fingerprint(ctx))
        with self.assertRaises(ValueError):
            fmt.training_state(receipt, "b" * 64)
        (receipt.parent / "state-2.pt").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            fmt.training_state(receipt, digest)
