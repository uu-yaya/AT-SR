"""V11–12 仅用可独立执行的小型合成探针。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import random
import numpy as np
import torch
from utils.io import read

from utils.io import sha, save
from utils.experiment import mpgcn_boundary as storage, mpgcn_recovery as demo
from utils.experiment.mpgcn_updates import seeded
from utils.experiment.predict.mpgcn_probe import Trial, identity


class Restart(TestCase):
    def setUp(self):
        self.enterContext(seeded())
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.meta = identity("interrupted")
        self.trial = Trial(self.meta)
        self.anchor = storage.advance(self.root, self.trial)
        self.pointer = self.root / "current.json"

    def test_resume(self):
        restored = storage.restart(self.root, self.anchor, self.meta)
        self.assertEqual(restored.epoch, 1)
        self.assertEqual(restored.clock.last_epoch, 170)
        self.assertEqual(restored.ledger, self.trial.ledger)
        self.assertEqual(restored.best["epoch"], 1)
        self.assertFalse(restored.net is self.trial.net)
        prior = sha(self.pointer)
        with self.assertRaises(storage.Interrupted):
            storage.advance(self.root, restored, fault="validation")
        self.assertEqual(prior, sha(self.pointer))
        self.assertEqual(storage.restart(self.root, self.anchor, self.meta).epoch, 1)

    def test_binding_and_digest(self):
        for field in ("mode", "run", "data", "config", "code", "environment"):
            bad = {**self.meta, field: "different"}
            with self.subTest(field=field), self.assertRaises(ValueError):
                storage.restart(self.root, self.anchor, bad)
        original = self.pointer.read_bytes()
        save(self.pointer, dict(epoch=2))
        with self.assertRaisesRegex(ValueError, "digest"):
            storage.restart(self.root, self.anchor, self.meta)
        self.pointer.write_bytes(original)
        storage.restart(self.root, self.anchor, self.meta)

    def test_content(self):
        for name in (
            "rng",
            "step",
            "best",
            "ledger",
            "parameters",
            "optimizer",
            "scheduler",
            "buffers",
        ):
            with self.subTest(name=name):
                demo.reject_corruption(self.root, self.anchor, self.meta, name)
        storage.restart(self.root, self.anchor, self.meta)

    def test_restart_rng_and_sampler(self):
        a = storage.restart(self.root, self.anchor, self.meta)
        first = deepcopy(a.train_epoch())
        b = storage.restart(self.root, self.anchor, self.meta)
        self.assertEqual(first, b.train_epoch())
        self.assertEqual(len(first), 170)
        self.assertEqual(len({i for step in first for i in step["members"]}), 2720)

    def test_drift_after_restart(self):
        pointer = read(self.pointer)
        prior = self.root / pointer["attempt"] / "validation.json"
        saved = prior.read_bytes()
        for case in (
            "sampler",
            "loader",
            "torch",
            "python",
            "numpy",
            "best",
            "run",
            "model",
            "file",
        ):
            trial = storage.restart(self.root, self.anchor, deepcopy(self.meta))
            with self.subTest(case=case):
                if case in ("loader", "sampler"):
                    torch.rand(1, generator=getattr(trial, case))
                elif case == "torch":
                    torch.rand(1)
                elif case == "python":
                    random.random()
                elif case == "numpy":
                    np.random.random()
                elif case == "best":
                    trial.best["model"]["weight"].add_(1)
                elif case == "run":
                    trial.meta["run"] = "changed"
                elif case == "model":
                    trial.net.running.add_(1)
                else:
                    prior.write_bytes(b"{}")
                try:
                    with self.assertRaises(ValueError):
                        storage.advance(self.root, trial)
                    self.assertEqual(sha(self.pointer), self.anchor)
                finally:
                    if case == "file":
                        prior.write_bytes(saved)
        trial = storage.restart(self.root, self.anchor, self.meta)
        storage.advance(self.root, trial)
        self.assertEqual(trial.epoch, 2)

    def test_guard_preserves_all_random_streams(self):
        restored = storage.restart(self.root, self.anchor, self.meta)
        before = storage.digest(restored.rng())
        storage.guard(self.root, restored)
        self.assertEqual(before, storage.digest(restored.rng()))

    def test_failed_next_step_keeps_prior_files(self):
        pointer = read(self.pointer)
        folder = self.root / pointer["attempt"]
        for name in (
            "latest.pt",
            "best.pt",
            "ledger.json",
            "commit.json",
            "train.json",
        ):
            path = folder / name
            saved = path.read_bytes()
            with self.subTest(name=name):
                restored = storage.restart(self.root, self.anchor, self.meta)
                path.write_bytes(b"{}")
                try:
                    with self.assertRaisesRegex(ValueError, "digest"):
                        storage.advance(self.root, restored)
                    self.assertEqual(sha(self.pointer), self.anchor)
                finally:
                    path.write_bytes(saved)
        storage.restart(self.root, self.anchor, self.meta)
