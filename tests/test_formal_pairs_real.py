"""仅在操作者给出正式批次目录时，对只读原件的内存副本做拒绝与恢复检查。"""
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from utils.io import read, sha
from utils.experiment import formal_pairs as api
from utils.experiment import formal_pairs_c13 as c13
from utils.experiment import formal_pairs_generate as gen
from utils.experiment import formal_pairs_replay as replay
from utils.experiment import formal_pairs_source as source
from utils.experiment.inputs import reconstruction
from utils.experiment.inputs.build import fingerprint

ROOT = os.environ.get("ATSR_FORMAL_PAIR_ROOT")


@unittest.skipUnless(ROOT, "needs accepted formal input directory")
class RealValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(ROOT)
        cls.src, cls.protocol, cls.b2, cls.roster, _ = gen.context(cls.root, "validation")
        cls.files = read(cls.root / "pins/validation/0000.json")["files"]
        cls.base = cls.root / "validation"
        cls.private = {}
        for group in ("common", "weighted"):
            key = f"private/{group}/0000.json.zlib"
            cls.private[group] = replay.archive(cls.base / key, cls.files[key])
        cls.clip, cls.pop, _ = source.clip_for(cls.src, "validation", cls.roster[0]["name"])
        cls.sparse = {**cls.private["common"][0]["sparse"][0], **cls.private["weighted"][0]["sparse"][0]}
        cls.batch = [r for group in cls.private.values() for r in group[0]["rows"] if r["draw"] == 1]

    def test_regenerate_one_member(self):
        _, actual = gen.generate_member(self.src, self.protocol, self.b2, self.roster[0], {})
        rows = [r for v in self.private.values() for r in v[0]["rows"]]
        self.assertEqual(sorted(r["input_id"] for r in actual["rows"]),
                         sorted(r["input_id"] for r in rows))
        self.assertEqual(len(rows), 13)
        for j, sparse in enumerate(actual["sparse"]):
            expected = {k:v for batch in self.private.values()
                        for k,v in batch[0]["sparse"][j].items()}
            self.assertEqual(fingerprint(sparse), fingerprint(expected))

    def test_weight_precision(self):
        wrong = deepcopy(self.b2)
        wrong["version"]["weights"][0] = np.nextafter(wrong["version"]["weights"][0], 1.).item()
        with self.assertRaisesRegex(ValueError, "P99.9"):
            replay.check_sparse(self.clip, self.pop, self.batch, self.sparse, wrong, {"weighted"})
        replay.check_sparse(self.clip, self.pop, self.batch, self.sparse, self.b2, {"weighted"})

    def test_direction_or_missing_binding(self):
        for field in ("direction_id","miss_id"):
            wrong = deepcopy(self.batch)
            target = next(row for row in wrong if row["condition"] == "C5")
            target[field] = "0"*64
            with self.assertRaisesRegex(ValueError, "paired"):
                replay.check_sparse(self.clip, self.pop, wrong, self.sparse, self.b2, {"weighted"})
        replay.check_sparse(self.clip, self.pop, self.batch, self.sparse, self.b2, {"weighted"})

    def test_changed_public_or_truth(self):
        target = next(row for row in self.batch if row["condition"]=="C4")
        packed = []
        for role, fields in (("public",api.PUBLIC), ("truth",api.TRUTH)):
            key = f"{role}/C4-1/0000.npz"
            packed.append(api.load_arrays(self.base/key, self.files[key], fields))
        for index,field in ((0,"xy"),(1,"reference")):
            wrong = deepcopy(packed)
            wrong[index][field][0,0,0,0,0] += 1
            obs, truth = reconstruction.reconstruct(self.clip, self.pop, target, self.sparse)
            with self.assertRaises(ValueError):
                replay.validate_stored(target, self.pop, obs, truth, wrong, 0)
        obs, truth = reconstruction.reconstruct(self.clip, self.pop, target, self.sparse)
        replay.validate_stored(target, self.pop, obs, truth, packed, 0)

    def test_same_count_swap(self):
        obs = next(api.iter_public(self.root, "validation","C0",None))
        wrong = dict(self.roster[1], name=self.roster[0]["name"])
        with self.assertRaises(ValueError):
            gen.generate_member(self.src, self.protocol, self.b2, wrong, {})
        self.assertEqual(set(obs),api.PUBLIC)
        self.assertEqual(obs["token"], self.private["common"][0]["rows"][0]["input_id"])

    def test_chunk_resume(self):
        pin = self.root/"pins/validation/0000.json"
        initial = sha(pin)
        self.assertEqual(gen.chunk(self.root,"validation",0), (0,"resumed"))
        self.assertEqual(initial, sha(pin))

    def test_public_reader_isolation(self):
        events = []
        active = [True]

        def opened(event, args):
            if event == "open" and active[0] and isinstance(args[0],str):
                events.append(args[0])
        sys.addaudithook(opened)
        try:
            row = next(api.iter_public(self.root,"validation","C4",1))
        finally:
            active[0] = False
        self.assertEqual(set(row), api.PUBLIC)
        self.assertTrue(any("/public/C4-1/" in p for p in events))
        self.assertFalse(any(any(k in p for k in ("/private/", "/truth/", "/source/",
                                                  "annotations.txt", "/joints/")) for p in events))

    @unittest.skipUnless(os.environ.get("ATSR_C13_PIN"), "needs accepted C13 projection")
    def test_c13_isolation(self):
        events = []
        active = [True]

        def opened(event, args):
            if event == "open" and active[0] and isinstance(args[0],str):
                events.append(args[0])
        snap = source.pinned(self.root/"pins/c13.json",os.environ["ATSR_C13_PIN"])
        sys.addaudithook(opened)
        try:
            tokens = c13.replay_chunk(self.root,0,snap["chunks"][0])
        finally:
            active[0] = False
        self.assertEqual(len(tokens),3*api.BATCH)
        self.assertTrue(any("/private/uniform/" in p for p in events))
        self.assertFalse(any(any(k in p for k in ("/private/weighted/", "/private/common/",
                                                  "/source/b2.json", "annotations.txt",
                                                  "/public/C4-", "/truth/C4-")) for p in events))
