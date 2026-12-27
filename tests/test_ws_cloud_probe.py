"""云端准入仅走合成输入。替代小网络覆盖封存、恢复和拒绝路径。"""

from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.io import read

probe = import_module("experiments.volleyball-weak.cloud.probe")


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fcn = torch.nn.Linear(4, 8)

    def forward(self, x):
        return self.fcn(x[:, :, 0, 0, 0, 0] / 500), None


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(probe.tr, "Inputs", side_effect=AssertionError))
        self.enterContext(patch.object(probe.tr, "network", Tiny))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.folder / "ack.json"

    def invoke(self, *args):
        argv = ["probe.py", "--device", "cpu", "--output", str(self.output), *args]
        with patch("sys.argv", argv), redirect_stdout(StringIO()):
            probe.main()

    def test_resume_and_identity(self):
        self.invoke()
        self.invoke("--check")
        info = read(self.output)
        self.assertEqual(info["validation_shape"], [5, 8])
        self.assertEqual(info["updates"], 2)
        self.assertEqual(info["max_reload_difference"], 0)
        self.assertEqual(list(self.folder.iterdir()), [self.output])
        with self.assertRaises(ValueError):
            self.invoke()
        spec = probe.identity("cpu")
        for changes in (
            dict(device="cuda"),
            dict(labels=True),
            dict(verification="stale"),
            dict(rng_replayed=False),
            dict(host={}),
            dict(losses=[np.nan, 1.0]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                probe.verify({**info, **changes}, spec)

    def test_no_receipt_after_failed_resume(self):
        with (
            patch.object(probe.tr, "_resume", return_value=None),
            self.assertRaises(AssertionError),
        ):
            self.invoke()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_full_batch_and_tail(self):
        with patch.object(probe, "machine", return_value={"memory": 2**35}):
            spec = probe.identity("cuda")
        self.assertEqual(spec["batch"], 16)
        self.assertEqual(spec["validation"], [16, 5])
        # CPU 张量核查云端的合成批维度和分批，无需真实 CUDA 卡。
        result = probe.exercise({**spec, "device": "cpu"}, self.folder)
        self.assertEqual(result["validation_shape"], [21, 8])
        self.assertTrue(result["rng_replayed"])

    def test_cuda_never_falls_back(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            self.assertRaises(ValueError),
        ):
            probe.machine("cuda")
