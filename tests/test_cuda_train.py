"""仅 CPU 合成替身的单元测试。不会启动 CUDA 验收、正式训练或读取真实数据。"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from utils.io import read, sha
from utils.experiment import cuda_train as entry
from utils.experiment import cuda_train_core as core
from utils.experiment import cuda_train_formal as formal
from utils.experiment.inputs.build import fingerprint


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 8)
        self.batches = []

    def forward(self, x):
        if not self.training:
            self.batches.append(x.detach().clone())
        return self.layer(x), None


class Runtime(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        threads = torch.get_num_threads()
        stack.callback(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        tmp = stack.enter_context(TemporaryDirectory())
        self.args = SimpleNamespace(out=Path(tmp).resolve())
        self.identity = "a" * 64
        self.keys = [str(i) for i in range(773)]
        self.vx = (
            torch.arange(773, dtype=torch.float32).view(773, 1).expand(773, 4) / 773
        )
        self.x = torch.rand(2720, 4, generator=torch.Generator().manual_seed(123))
        self.y = torch.arange(2720) % 8
        stack.enter_context(patch.object(core, "DEVICE", torch.device("cpu")))
        stack.enter_context(patch.object(core, "SHAPE", (4,)))
        stack.enter_context(patch.object(core.direct, "initialize", Tiny))
        stack.enter_context(patch.object(core, "memory", return_value={"mock": True}))
        stack.enter_context(
            patch.object(torch.cuda, "get_rng_state", return_value=torch.tensor([1]))
        )
        stack.enter_context(patch.object(torch.cuda, "set_rng_state"))
        self.labels = stack.enter_context(
            patch.object(formal, "labels", return_value=torch.arange(773) % 8)
        )

    def advance(self, engine, prior=None, pin=None):
        return formal.advance(
            self.args,
            engine,
            self.x,
            self.y,
            self.keys,
            self.vx,
            self.identity,
            prior,
            pin,
            "synthetic_test",
            lambda **kw: None,
        )

    def test_cpu_never_admitted(self):
        with (
            patch.object(torch.cuda, "is_initialized", return_value=False),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            with self.assertRaisesRegex(ValueError, "T4"):
                core.settings()

    def test_schedule_and_permutation(self):
        engine = core.Engine()
        order, loader = core.batches(2720, engine.sampler, engine.loader)
        self.assertEqual(fingerprint(order), formal.FIRST_PERM)
        self.assertEqual(torch.cat(list(loader)).tolist(), order)
        for i in range(11051):
            engine.check_clock(i)
            if i < 11050:
                engine.opt.step()
                engine.clock.step()
        self.assertEqual(core.rate(11050), 0)

    def test_tail_and_unsealed_rejection(self):
        engine = core.Engine()
        doc = formal.seal(engine.net, self.keys, self.vx, {})
        self.assertEqual([len(x) for x in engine.net.batches], [16] * 49)
        self.assertTrue(
            torch.equal(engine.net.batches[-1][5:], self.vx[-1:].expand(11, 4))
        )
        self.assertTrue(engine.net.training)
        self.assertEqual(len(doc["rows"]), 773)
        formal.check_predictions(doc, {}, self.keys)
        doc["rows"].pop(0)
        pin = formal.store(self.args.out / "validation.json", doc)
        with self.assertRaises(ValueError):
            formal.score(self.args, self.args.out, pin, {}, self.keys)
        self.labels.assert_not_called()

    def test_interruption_reload_and_corruption(self):
        engine = core.Engine()
        first, pin = self.advance(engine)
        with patch.object(formal, "score", side_effect=InterruptedError("score")):
            with self.assertRaises(InterruptedError):
                self.advance(engine, first, pin)
        self.assertEqual(sha(self.args.out / "current.json"), pin)
        self.assertEqual(len(list(self.args.out.glob("*/failure.json"))), 1)
        self.assertEqual(
            formal.audit(self.args, pin, self.identity, self.keys, final=False)[0],
            first,
        )
        with self.assertRaisesRegex(ValueError, "Incomplete 65"):
            formal.audit(self.args, pin, self.identity, self.keys, final=True)
        restored = core.Engine()
        path = self.args.out / first["folder"] / "latest.pt"
        state = core.load_state(path, first["checkpoint_sha256"])
        restored.restore(state, self.identity, 170, first["state"])
        second, pin2 = self.advance(restored, first, pin)
        self.assertEqual(
            second["state"], core.state_summary(engine.snapshot(self.identity))
        )
        with self.assertRaisesRegex(ValueError, "digest"):
            formal.audit(self.args, pin, self.identity, self.keys, final=False)
        with self.assertRaisesRegex(ValueError, "chain"):
            formal.audit(self.args, pin2, "b" * 64, self.keys, final=False)
        latest, best, counts = formal.audit(
            self.args, pin2, self.identity, self.keys, final=False
        )
        self.assertEqual(latest, second)
        self.assertEqual(best["epoch"], counts.index(max(counts)) + 1)
        formal.reload_chosen(self.args.out, best, self.keys, self.vx)
        path.write_bytes(b"incomplete")
        self.labels.reset_mock()
        with self.assertRaisesRegex(ValueError, "digest"):
            formal.audit(self.args, pin2, self.identity, self.keys, final=False)
        self.labels.assert_not_called()

    def test_all_zero_tie_across_complete_series(self):
        class Tie(Tiny):
            def forward(self, x):
                return self.layer(x) * 0, None

        self.labels.return_value = torch.ones(773, dtype=torch.long)
        with patch.object(core.direct, "initialize", Tie):
            engine = core.Engine()
            prior, pin = None, None
            for _ in range(65):
                prior, pin = self.advance(engine, prior, pin)
            latest, winner, counts = formal.audit(
                self.args, pin, self.identity, self.keys, final=True
            )
            self.assertEqual(latest["steps"], 11050)
            self.assertEqual(counts, [0] * 65)
            self.assertEqual(winner["epoch"], 1)
            formal.reload_chosen(self.args.out, winner, self.keys, self.vx)

    def test_input_contract_checked_before_reading(self):
        with patch.object(formal, "data") as read_data:
            with self.assertRaisesRegex(ValueError, "input contract"):
                formal.execute(self.args, {"contract": {}}, "test", lambda **kw: None)
            read_data.assert_not_called()

    def test_synthetic_probe_isolated_and_pinned(self):
        mem = dict(free=6, total=12, peak_allocated=3, peak_reserved=4)
        cfg = {"test_only": True}
        with (
            patch.object(entry, "fixture", return_value=(self.x[:16], self.y[:16])),
            patch.object(entry, "report"),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(core, "memory", return_value=mem),
        ):
            entry.synthetic(self.args.out, cfg)
        self.assertFalse(list(self.args.out.glob("*.pt")))
        doc = read(self.args.out / "gate.json")
        entry.check_gate(doc, cfg)
        with self.assertRaises(ValueError):
            entry.check_gate(doc, {"wrong": True})
        doc["memory"]["free"] = 0
        with self.assertRaises(ValueError):
            entry.check_gate(doc, cfg)
