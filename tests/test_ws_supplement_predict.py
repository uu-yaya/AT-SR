"""独立补充只新增缺失的主组版本，评分必须拒绝错配或改动的回传。"""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from utils.io import read, save

p = import_module("experiments.volleyball-weak.supplement.predict")


class SupplementPredictions(unittest.TestCase):
    def test_exact_difference(self):
        spec, versions, _ = p.matrix.load()
        full = {
            (c, d, m)
            for c in spec["recognition"]
            for d in p.rec._draws(c)
            for m in (("Clean-Ref" if c == "C0" else p.RAW), p.NAIVE, p.FULL)
        }
        self.assertEqual(len(full), 111)
        self.assertEqual(len(p.ADDED), 30)
        self.assertEqual(full - set(versions), set(p.ADDED))
        self.assertEqual({c for c, d, m in p.ADDED if m == p.RAW}, {"C14"})

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.keys = ["1-1", "1-2"]
        shape = (len(p.ADDED), 2)
        self.logits = np.zeros((*shape, 8), np.float32)
        self.hashes = np.full(shape, "a" * 64, dtype="S64")
        self.changed = np.zeros(shape, bool)
        self.equal = np.ones(shape, bool)
        self.base = {(c, d, p.FULL): np.zeros(2, dtype=int) for c, d, m in p.ADDED}
        self.old = {k: self.hashes[0].copy() for k in self.base}

    def seal(self):
        p.rec._seal(
            self.root,
            p.identity(self.keys),
            (self.logits, self.hashes, self.changed, self.equal),
            "cuda",
        )

    def verify(self):
        return p.verify(self.root, self.keys, self.base, self.old)

    def test_seal_order_and_tampering(self):
        self.seal()
        self.assertEqual(set(self.verify()[0]), set(p.ADDED))
        seal = self.root / "seal.json"
        info = read(seal)
        info["keys"].reverse()
        save(seal, info)
        with self.assertRaises(ValueError):
            self.verify()
        self.seal()
        with (self.root / "scores.npy").open("ab") as f:
            f.write(b"bad")
        with self.assertRaises(ValueError):
            self.verify()

    def test_flip_requires_feature_change(self):
        self.logits[1, 0, 4] = 1
        self.seal()
        with self.assertRaises(ValueError):
            self.verify()
        self.hashes[1, 0] = b"b" * 64
        self.equal[1, 0] = False
        self.seal()
        with self.assertRaises(ValueError):
            self.verify()
        self.changed[1, 0] = True
        self.seal()
        self.assertEqual(self.verify()[0][p.ADDED[1]][0], 4)
