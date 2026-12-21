"""合成手算样本验证 V04。真实两批只经独立登记入口读取。"""

from pathlib import Path
import pickle
from hashlib import sha256
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from utils.io import save
from utils.readers import volleyball_batch as reader
from utils.experiment.inputs import mpgcn_fixed as fixed
from utils.experiment.predict import mpgcn_batch as batch
from utils.experiment.predict.mpgcn_direct import fixture


def sample():
    data = fixture()
    raw = {}
    for f, xy in zip(data["frames"], data["xy"], strict=True):
        frame = np.zeros((12, 17, 3))
        frame[:, :, :2] = xy
        frame[:, :, 2] = np.arange(17)
        raw[int(f)] = frame
    balls = "".join(f"{x} {y}\n" for x, y in data["ball"]).encode()
    return raw, balls


class Batch(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.raw, self.balls = sample()
        self.xy = pickle.dumps(self.raw)
        self.rows = [
            dict(
                split="train",
                video=0,
                anchor=i + 100,
                human=sha256(self.xy).hexdigest(),
                ball=sha256(self.balls).hexdigest(),
            )
            for i in range(16)
        ]
        self.digest = fixed.fingerprint(self.rows)
        self.enterContext(
            patch.object(
                fixed,
                "commitments",
                return_value=[fixed.fingerprint(r) for r in self.rows],
            )
        )

    def test_exact_members(self):
        with patch.dict(fixed.IDS, train=self.digest):
            fixed.validate("train", self.rows)
            for change in (
                dict(anchor=100.0),
                dict(video=False),
                dict(label=0),
                dict(split="validation"),
                dict(human="a" * 64),
                dict(ball="d" * 64),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    fixed.validate(
                        "train", [dict(self.rows[0], **change), *self.rows[1:]]
                    )
            for changed in (
                self.rows[::-1],
                self.rows[:-1],
                self.rows[1:] + [self.rows[1]],
            ):
                with self.assertRaises(ValueError):
                    fixed.validate("train", changed)
            with self.assertRaises(ValueError):
                fixed.validate("test", self.rows)

    def test_raw(self):
        data = reader.decode(100, self.xy, self.balls)
        self.assertEqual(data["frames"].tolist(), list(range(90, 110)))
        np.testing.assert_array_equal(data["xy"], fixture()["xy"])
        np.testing.assert_array_equal(data["ball"], fixture()["ball"])
        self.assertFalse(data["occupied"][3])
        self.assertTrue(data["observed"][5, 2, 9])
        for bad in (b"", self.balls + b"1 2\n", self.balls.replace(b"80 ", b"nan ", 1)):
            with self.assertRaises(ValueError):
                reader.decode(100, self.xy, bad)
        for key, index, value in (("xy", (1, 2, 0), np.inf), ("type", (7, 2, 2), 9)):
            bad = self.raw[90].copy()
            bad[index] = value
            with self.assertRaisesRegex(ValueError, "90"):
                reader.decode(100, pickle.dumps({**self.raw, 90: bad}), self.balls)
        with self.assertRaisesRegex(ValueError, "frame"):
            reader.decode(101, self.xy, self.balls)

    def test_changed_source_before_decode(self):
        row = self.rows[0]
        h = self.root / "joints/0/100.pickle"
        b = self.root / "volleyball_ball_annotation/0/100.txt"
        h.parent.mkdir(parents=True)
        b.parent.mkdir(parents=True)
        h.write_bytes(b"wrong")
        b.write_bytes(self.balls)
        with patch.object(pickle, "loads", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "0-100.*human"):
                fixed.get(self.root, row)
        h.write_bytes(self.xy)
        self.assertEqual(fixed.get(self.root, row), (self.xy, self.balls))
        b.unlink()
        b.symlink_to(h)
        with self.assertRaisesRegex(ValueError, "0-100.*ball"):
            fixed.get(self.root, row)

    def test_ticket(self):
        with patch.dict(fixed.IDS, train=self.digest):
            source = fixed.issue(self.root, "train", self.rows)
            self.assertEqual(fixed.open_ticket(source, "train"), self.rows)
            with self.assertRaises(ValueError):
                fixed.open_ticket(source, "validation")
            save(source, dict(fixed.document("train", self.rows), label=0))
            with self.assertRaises(ValueError):
                fixed.open_ticket(source, "train")

    def test_captured_rows(self):
        d = reader.decode(100, self.xy, self.balls)

        class Stub(torch.nn.Module):
            def forward(self, x):
                self.seen = (self.training, torch.is_grad_enabled())
                return torch.zeros(len(x), 8), None

        net = Stub().eval()
        ref = batch.direct.reference(d)
        x = np.stack([ref] * 16)
        self.assertEqual(batch.audit(net, self.rows, x, x)["entries"], 1105920)
        self.assertEqual(net.seen, (False, False))

        def corrupt(module, inputs):
            z = inputs[0].clone()
            z[15, 2, 1, 8, 10, 0] += 1
            return (z,)

        hook = net.register_forward_pre_hook(corrupt)
        try:
            with self.assertRaisesRegex(ValueError, "0-115.*component"):
                batch.audit(net, self.rows, x, x)
        finally:
            hook.remove()
        self.assertFalse(net._forward_pre_hooks)

    def test_independent_reference(self):
        x = reader.decode(100, self.xy, self.balls)
        y = reader.clean_ref(100, self.xy, self.balls)
        batch.check_window(x, y)
        for field in ("frames", "persons", "ball", "xy", "observed", "ball_frames"):
            bad = x[field].copy()
            bad.flat[0] += 1 if bad.dtype != bool else False
            if field == "observed":
                bad.flat[0] = not bad.flat[0]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                batch.check_window(dict(x, **{field: bad}), y)

    def test_first_difference(self):
        # 格式正确但内容变化，逐项承诺仍能定位第 8 件。
        with patch.dict(fixed.IDS, train=self.digest):
            for key, value in (
                ("anchor", 998),
                ("human", "f" * 64),
                ("ball", "0" * 64),
            ):
                wrong = self.rows.copy()
                wrong[7] = dict(wrong[7], **{key: value})
                with self.assertRaisesRegex(ValueError, "train.*8.*0-"):
                    fixed.validate("train", wrong)
            wrong = self.rows.copy()
            wrong[7], wrong[8] = wrong[8], wrong[7]
            with self.assertRaisesRegex(ValueError, "train.*8.*0-108"):
                fixed.validate("train", wrong)
