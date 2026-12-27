"""只用合成检查点、预测和标签检验 WS-41 回传，禁止从本机读取真实样本。"""

from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.io import bits, read, save, sha

audit = import_module("experiments.volleyball-weak.cloud.verify_results")
tr, rec = audit.tr, audit.rec


class Returns(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(TemporaryDirectory()))
        self.train = self.base / "train"
        self.pred = self.base / "predict"
        self.score = self.base / "score"
        self.train.mkdir()
        self.labels_opened = []
        self.grant = self.base / "grant" / "verification.json"
        self.grant.parent.mkdir()
        self.grant.write_text("synthetic")
        stamp = sha(self.grant)
        opened = self.labels_opened

        class Fake:
            def __init__(self, path, stage, enabled):
                assert path == audit.protocol.FROZEN and enabled
                self.stage = stage
                self.stamp = stamp
                self.keys = (
                    {
                        "train": [f"90-{i}" for i in range(16)],
                        "validation": [f"91-{i}" for i in range(17)],
                    }
                    if stage == "train"
                    else {"test": [f"{i % 16}-{i}" for i in range(25)]}
                )

            def labels(self, split):
                assert self.stage != "predict" and split in self.keys
                opened.append(split)
                return np.arange(len(self.keys[split])) % 8

        stack.enter_context(torch.random.fork_rng(devices=[]))
        stack.enter_context(patch.object(audit.protocol, "FROZEN", self.grant))
        stack.enter_context(patch.object(audit, "STAMP", stamp))
        stack.enter_context(
            patch.object(audit.freeze, "check", return_value={"verification": stamp})
        )
        stack.enter_context(patch.object(audit.model_support, "Inputs", Fake))
        stack.enter_context(patch.object(rec, "Inputs", Fake))
        stack.enter_context(
            patch.multiple(
                tr,
                network=lambda: torch.nn.Linear(2, 8),
                EXPECTED={"train": (1, 16), "validation": (1, 17)},
                sources=lambda: {"demo": "synthetic"},
                preflight=lambda: {"epochs": 65, "train_steps": 1},
            )
        )
        self.fake = Fake(self.grant, "train", True)
        self.keys = Fake(self.grant, "predict", True).keys["test"]
        self.stamp = stamp

    def training(self):
        folder = self.train
        setup = dict(
            plan=tr.preflight(),
            sources=tr.sources(),
            keys=self.fake.keys,
            verification=self.stamp,
            train_labels=bits(self.fake.labels("train")),
            device="cpu",
        )
        for split, keys in self.fake.keys.items():
            path = folder / (split + ".npy")
            np.save(path, np.zeros((len(keys), 41, 205, 2)))
            setup[split + "_sha256"] = sha(path)
        save(folder / "setup.json", setup)
        digest = sha(folder / "setup.json")
        rows = []
        y = self.fake.labels("validation")
        state = tr.network().state_dict()
        for i in range(1, 66):
            valid = folder / f"validation-{i:02d}.npy"
            ckpt = folder / f"epoch-{i:02d}.pt"
            logits = np.eye(8, dtype=np.float32)[y if i in (2, 4) else (y + 1) % 8]
            np.save(valid, logits)
            state["bias"].fill_(i)
            obj = dict(
                epoch=i,
                setup=digest,
                model=state,
                validation=sha(valid),
                optimizer={"state": {1: 1}, "param_groups": [1]},
                scheduler={"last_epoch": i},
                rng=tr._rng(torch.device("cpu")),
            )
            torch.save(obj, ckpt)
            if i == 2:
                torch.save(state, folder / "model.pt")
            rows.append(
                dict(
                    epoch=i,
                    updates=i,
                    correct=int((logits.argmax(1) == y).sum()),
                    loss=0.1,
                    setup=digest,
                    labels=bits(y),
                    checkpoint_sha256=sha(ckpt),
                    validation_sha256=sha(valid),
                )
            )
        save(folder / "epochs.json", rows)
        save(
            folder / "trained.json",
            dict(
                best_epoch=2,
                verification=self.stamp,
                setup_sha256=digest,
                epochs_sha256=sha(folder / "epochs.json"),
                model_sha256=sha(folder / "model.pt"),
            ),
        )
        self.labels_opened.clear()

    def predictions(self):
        self.pred.mkdir()
        _, versions, pairs = audit.matrix.load()
        rows = rec._comparison_rows(versions, pairs)
        identity = rec._identity(
            self.stamp,
            self.train,
            sha(self.train / "model.pt"),
            self.keys,
            versions,
            rows,
        )
        shape = (len(versions), len(self.keys))
        logits = np.random.default_rng(21).normal(size=(*shape, 8)).astype(np.float32)
        hashes = np.asarray(
            [f"{k:064x}" for k in range(logits.size // 8)], dtype="S64"
        ).reshape(shape)
        changes = np.ones((len(rows), len(self.keys)), bool)
        rec._seal(self.pred, identity, (logits, hashes, changes, ~changes), "cpu")

    def test_earliest_best_and_no_overwrite(self):
        self.training()
        path = self.base / "audit.json"
        result = audit.run(self.train, path)
        self.assertEqual(result["training"]["best_epoch"], 2)
        self.assertEqual(result["training"]["validation_correct"], 17)
        self.assertEqual(self.labels_opened, ["train", "validation"])
        with self.assertRaises(ValueError):
            audit.run(self.train, path)
        with self.assertRaises(ValueError):
            audit.run(self.train, self.train / "bad.json")

    def test_changed_checkpoint_and_cache(self):
        self.training()
        with (self.train / "epoch-44.pt").open("ab") as stream:
            stream.write(b"extra")
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            audit.verify(self.train)
        with (self.train / "validation.npy").open("ab") as stream:
            stream.write(b"extra")
        with self.assertRaisesRegex(ValueError, "Cache"):
            audit.verify(self.train)

    def test_recomputed_winner(self):
        self.training()
        path = self.train / "trained.json"
        save(path, dict(read(path), best_epoch=4))
        with self.assertRaisesRegex(ValueError, "selected epoch"):
            audit.verify(self.train)

    def test_no_test_labels_before_seals(self):
        self.training()
        self.predictions()
        result = audit.verify(self.train, self.pred)
        self.assertEqual(result["predictions"]["comparison_rows"], 351)
        self.assertNotIn("test", self.labels_opened)
        with self.assertRaises(ValueError):
            audit.verify(self.train, self.pred, self.score)
        (self.pred / "scores.npy").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            audit.verify(self.train, self.pred, self.score)
        self.assertNotIn("test", self.labels_opened)

    def test_all_pairs_and_reject_changed_ci(self):
        self.training()
        self.predictions()
        path = rec.score(
            verification=self.grant,
            training_dir=self.train,
            predictions=self.pred,
            output=self.score,
            authorize_score=True,
        )
        self.labels_opened.clear()
        result = audit.verify(self.train, self.pred, self.score)
        self.assertTrue(result["test_labels_opened"])
        self.assertEqual(self.labels_opened, ["train", "validation", "test"])
        self.assertEqual(result["scoring"]["comparisons"], 125)
        data = read(path)
        data["pairs"][-1]["CI95_pp"][1] += 1
        save(path, data)
        with self.assertRaisesRegex(ValueError, "CI95_pp"):
            audit.verify(self.train, self.pred, self.score)
