"""WS-41 无数据预检与独立的小型合成续训测试。"""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.experiment.volleyball_weak.runner import (
    model_support as support,
    training as tr,
)
from utils.io import read, save, sha


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 8)
        self.dropout = torch.nn.Dropout(0.25)

    def forward(self, x):
        return self.layer(self.dropout(x)), None


class ToyInputs:
    def __init__(self, path, stage, enabled):
        assert stage == "train" and enabled is True
        self.stamp = sha(path)
        self.keys = {
            "train": [str(i) for i in range(16)],
            "validation": [str(i) for i in range(16, 33)],
        }

    def reader(self, split):
        def get(k):
            assert k in self.keys[split]
            return (
                np.full((41, 12, 17, 2), int(k) * 0.1),
                np.full((41, 2), int(k) * 0.2),
            )

        return get

    def labels(self, split):
        return np.arange(len(self.keys[split])) % 8


class WeakTraining(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(tr.random.setstate, tr.random.getstate())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_schedule_and_network(self):
        plan = tr.preflight()
        self.assertEqual(
            plan["split"],
            {"train": [31, 2720], "validation": [8, 773], "test": [16, 1337]},
        )
        self.assertEqual(
            (plan["epochs"], plan["seed"], plan["train_steps"]), (65, 1, 170)
        )
        self.assertEqual(plan["validation_batches"], [16] * 48 + [5])
        self.assertEqual(tr.best_epoch([500, 620, 620, 600]), 2)
        for seq in ([], [-1], [774], [True]):
            with self.assertRaises(ValueError):
                tr.best_epoch(seq)
        # 单个合成片段，不执行优化器更新，不依赖活动标签。
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            net = tr.network().eval()
            self.assertEqual(len(net.main_stream[0].att.parts), 12)
            x = torch.randn((1, *tr.STREAM_SHAPE), requires_grad=True)
            logits, _ = net(x)
            self.assertEqual(logits.shape, (1, 8))
            self.assertTrue(torch.isfinite(logits).all())
            logits.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)
            self.assertTrue(torch.isfinite(net.fcn.weight.grad).all())
            path = Path(tmp) / "synthetic.pt"
            tr._torch_save(path, net.state_dict())
            expected = logits.detach()
            del net, logits
            restored = tr.network().eval()
            restored.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            with torch.inference_mode():
                torch.testing.assert_close(
                    restored(x.detach())[0], expected, atol=0, rtol=0
                )

    def test_closed_and_separated(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(support, "register", side_effect=AssertionError),
        ):
            fake = Path(tmp) / "verification.json"
            fake.write_text("{}")
            for stage in ("train", "predict", "score"):
                with self.assertRaises(ValueError):
                    support.Inputs(fake, stage, True)
        with patch.object(support, "register", side_effect=AssertionError):
            for enabled in (False, 1, True):
                with self.assertRaises(ValueError):
                    tr.train(
                        verification=None,
                        output=None,
                        device="cpu",
                        authorize_train=enabled,
                    )
        with (
            patch.object(support, "authorize", return_value="synthetic"),
            patch.object(
                support,
                "register",
                return_value=(
                    {"train": ["0-1"], "validation": ["2-2"], "test": ["4-3"]},
                    {},
                ),
            ),
            patch.object(support, "VIDEOS", {"train": {0}, "validation": {2}}),
            patch.object(support, "TEST", {4}),
            patch.object(
                support,
                "EXPECTED",
                dict.fromkeys(support.SPLITS["train"] + ("test",), (1, 1)),
            ),
        ):
            train = support.Inputs(None, "train", True)
            with self.assertRaises(ValueError):
                train.reader("test")
            with self.assertRaises(ValueError):
                train.reader("train")("2-2")
            with self.assertRaises(ValueError):
                train.labels("test")
            with self.assertRaises(ValueError):
                support.Inputs(None, "predict", True).labels("test")
            with self.assertRaises(ValueError):
                support.Inputs(None, "score", True).reader("test")

    def test_label_order_alias_and_duplicates(self):
        keys = [f"1-{i}" for i in range(8)]
        lines = [
            f"{i}.jpg {label.replace('_', '-')} extras"
            for i, label in enumerate(tr.CLASSES)
        ]
        labels = support._parse_labels(keys, {"1": "\n".join(reversed(lines))})
        np.testing.assert_array_equal(labels, np.arange(8))
        for bad in (lines[:-1], lines + lines[:1], lines + ["10.jpg unknown"]):
            with self.assertRaises(ValueError):
                support._parse_labels(keys, {"1": "\n".join(bad)})

    def test_resume_preserves_exact_cpu_sequence(self):
        # 小型 CPU 线性层，独立的 16/17 条合成数据，不读项目片段或标签。
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            base = Path(tmp)
            grant = base / "synthetic" / "id"
            grant.parent.mkdir()
            grant.write_text("synthetic")
            plan = dict(
                tr.preflight(),
                epochs=2,
                validation_batches=[16, 1],
                cosine=dict(max_epoch=2, warm_up=1),
            )
            stack.enter_context(redirect_stdout(StringIO()))
            stack.enter_context(torch.random.fork_rng(devices=[]))
            stack.enter_context(
                patch.multiple(
                    tr,
                    Inputs=ToyInputs,
                    EPOCHS=2,
                    network=Tiny,
                    EXPECTED={"train": (1, 16), "validation": (1, 17)},
                    preflight=lambda: plan,
                    build_features=lambda xy, ball: np.array(
                        [xy[0, 0, 0, 0], ball[0, 0]]
                    ),
                )
            )
            args = dict(verification=grant, device="cpu", authorize_train=True)
            baseline, resumed = base / "all", base / "resume"
            tr.train(**args, output=baseline)
            update = tr._update

            def pause(net, loader, opt, schedule, device):
                if schedule.last_epoch == 1:
                    raise InterruptedError
                return update(net, loader, opt, schedule, device)

            with (
                patch.object(tr, "_update", pause),
                self.assertRaises(InterruptedError),
            ):
                tr.train(**args, output=resumed)
            self.assertEqual(len(read(resumed / "epochs.json")), 1)
            tr.train(**args, output=resumed, resume=True)
            for name in ("validation-01.npy", "validation-02.npy"):
                self.assertEqual(sha(baseline / name), sha(resumed / name))
            self.assertEqual(
                read(resumed / "trained.json")["model_sha256"],
                read(baseline / "trained.json")["model_sha256"],
            )
            tr.selected(resumed, sha(grant), "cpu")
            with self.assertRaises(ValueError):
                tr.train(**args, output=resumed, resume=True)
            path = resumed / "epochs.json"
            log = read(path)
            log[0]["correct"] += 1
            save(path, log)
            with self.assertRaises(ValueError):
                tr.selected(resumed, sha(grant), "cpu")
