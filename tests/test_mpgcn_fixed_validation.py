"""V07 全部测试使用合成窗口和小网络。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from utils.experiment import mpgcn_fixed_validation as pred
from utils.experiment.predict.mpgcn_schedule import optimizer_for
from utils.experiment.scoring import mpgcn_fixed_validation as score
from utils.readers import volleyball_validation as labels
from utils.io import save, sha


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(8)

    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        return self.bn(x), None


def fixture():
    net = Tiny()
    opt, clock = optimizer_for(net.parameters())
    for _ in range(2):
        for p in net.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        clock.step()
    return dict(
        model=net.state_dict(),
        parameters=["bn.weight", "bn.bias"],
        trainable=["bn.weight", "bn.bias"],
        buffers=list(dict(net.named_buffers())),
        optimizer=opt.state_dict(),
        scheduler=clock.state_dict(),
        step=2,
        run="run",
        context_sha256="c" * 64,
    )


class Validation(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.keys = [f"validation/2-{i}" for i in range(16)]
        self.x = torch.zeros(16, 8)
        self.state = fixture()
        self.enterContext(patch.object(pred.direct, "initialize", Tiny))

    def test_repeat_and_tie(self):
        before = deepcopy(self.state)
        a = self.run_pass()
        b = self.run_pass()
        self.assertEqual(a, b)
        self.assertEqual(a["before"], a["after"])
        self.assertEqual(a["rows"][0]["prediction"], 0)
        self.assertEqual(pred.digest(before["model"]), pred.digest(self.state["model"]))

    def run_pass(self):
        return pred.evaluate(deepcopy(self.state), self.keys, self.x)

    def test_forbidden_read_and_mutation(self):
        target = self.root / "private.json"
        target.write_text("[]")
        original = pred.blind

        def read(*args):
            target.read_bytes()
            return original(*args)

        with patch.object(pred, "blind", read), self.assertRaises(PermissionError):
            self.run_pass()

        def change(model, *args):
            model.bn.running_mean.add_(1)
            return original(model, *args)

        with (
            patch.object(pred, "blind", change),
            self.assertRaisesRegex(ValueError, "state"),
        ):
            self.run_pass()
        self.state["model"]["bn.bias"] = torch.ones(8, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "bn.bias"):
            self.run_pass()

    def test_bad_seal_before_roster(self):
        source = self.root / "verification.json"
        save(source, dict(ok=True))
        with (
            patch.object(score.mpgcn_roster, "read_split", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            score.verify(
                source,
                out=self.root,
                training=self.root,
                receipt_sha256="a" * 64,
                p0=self.root,
                annotations=self.root,
                seal_sha256=sha(source),
            )

    def test_exact_pair(self):
        a = self.run_pass()
        for change in ("member", "scores", "prediction", "input", "before"):
            b = deepcopy(a)
            if change == "member":
                b["rows"].reverse()
            if change == "scores":
                b["rows"][4]["scores"][0] += 1e-5
            if change == "prediction":
                b["rows"][4]["prediction"] = True
            if change == "input":
                b["input"]["sha256"] = "0" * 64
            if change == "before":
                b["before"]["step"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                pred.compare([a, b], self.keys, a["before"], a["input"])

    def test_fields(self):
        raw = b"12.jpg \xff\na\n2.jpg r-set \xff\r\n8.jpg l_pass \xff"
        result = labels.fields(raw, 2, [8, 2])
        self.assertEqual([result[i]["target"] for i in (8, 2)], [5, 0])
        for other in (
            b"2.jpg\nr_set",
            b"2.jpg \xff",
            b"2.jpg r_set\n2.jpg l_set",
            b"22.jpg r_set",
        ):
            with self.assertRaises(ValueError):
                labels.fields(other, 2, [2])
        with self.assertRaises(ValueError):
            labels.fields(raw, 2, [True])

    def test_same_count_wrong_validation_key(self):
        rows = [dict(split="validation", video=2, anchor=i) for i in range(16)]
        proof: dict = dict(
            registration={},
            targets=[
                dict(video=2, anchor=i, field="r-set", target=0) for i in range(16)
            ],
        )
        actual = self.run_pass()["rows"]
        self.assertEqual(score.match(proof, {}, rows, actual), 16)
        proof["targets"].reverse()
        with self.assertRaisesRegex(ValueError, "validation/2-0"):
            score.match(proof, {}, rows, actual)

    def test_nonfinite_logits(self):
        self.x[2, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "logits"):
            self.run_pass()

    def test_original_binding_commitment_rejects_same_key_changed_class(self):
        rows = [dict(split="validation", video=2, anchor=i) for i in range(16)]
        proof: dict = dict(
            registration={},
            targets=[
                dict(video=2, anchor=i, field="r-set", target=0) for i in range(16)
            ],
        )
        original = self.root / "activity.json"
        save(original, proof)
        expected = sha(original)
        other = self.root / "copy.json"
        changed = deepcopy(proof)
        changed["targets"][4].update(field="l_set", target=1)
        save(other, changed)
        actual = self.run_pass()["rows"]
        with (
            patch.object(score, "unseal", return_value=(rows, actual)),
            patch.object(score, "registration", return_value={}),
        ):

            def check(path):
                return score.verify(
                    self.root,
                    out=self.root,
                    seal_sha256="0" * 64,
                    training=self.root,
                    receipt_sha256="1" * 64,
                    p0=self.root,
                    binding=path,
                    binding_sha256=expected,
                )

            with self.assertRaisesRegex(ValueError, "File digest mismatch"):
                check(other)
            self.assertEqual(check(original)["correct"], 16)
