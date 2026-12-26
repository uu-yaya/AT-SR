"""验证弱监督独立入口、分区限制、留一重估和原件保护。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from tests.test_volleyball_weak_statistics import clip
from utils.experiment.volleyball_weak.__main__ import protocol
from utils.experiment.volleyball_weak.archive import entries, install
from utils.experiment.volleyball_weak.roster import (
    checked,
    frames,
    roster,
    validate_members,
)
from utils.experiment.volleyball_weak.statistics import aggregate
from utils.experiment.volleyball_weak.study import paired
from utils.experiment.volleyball_weak.verify import verify_window
from utils.io import read


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.zip = self.root / "sample.zip"
        self.src = self.root / "volleyball-weak"

    def test_install_and_recheck_without_overwriting(self):
        with ZipFile(self.zip, "w") as z:
            z.writestr("volleyball-weak/key", b"ok")
        install(self.zip, self.src, self.root / "first")
        install(self.zip, self.src, self.root / "second")
        item = self.src / "key"
        item.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Readback"):
            install(self.zip, self.src, self.root / "third")
        self.assertEqual(item.read_bytes(), b"changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            checked(self.src, "key", {"key": "0" * 64})

    def test_reject_unexpected_paths_before_extracting(self):
        for names in [
            ["../key"],
            ["volleyball-weak/../key"],
            ["volleyball-weak/key", "volleyball-weak/KEY"],
        ]:
            with self.subTest(names=names), ZipFile(self.zip, "w") as z:
                for name in names:
                    z.writestr(name, b"ok")
                with self.assertRaises(ValueError):
                    entries(z)
        with self.assertRaisesRegex(ValueError, "inside source"):
            install(self.zip, self.src, self.src / "import")
        self.assertFalse(self.src.exists())

    def test_roster_checks_all_frames_and_metadata(self):
        inventory = dict.fromkeys(
            [
                "README.txt",
                "volleyball_ball_annotation/README.txt",
                "videos/0/annotations.txt",
                "volleyball_ball_annotation/0/1.txt",
                *frames("0", "1"),
            ],
            "a",
        )
        groups = {"train": ["0-1"]}
        validate_members(groups, inventory, inventory)
        for k in [
            "videos/0/annotations.txt",
            "volleyball_ball_annotation/0/1.txt",
            "extra",
        ]:
            with self.assertRaises(ValueError):
                validate_members(groups, {**inventory, k: "b"}, inventory)
        inventory.pop("joints/0/1/000040")
        with self.assertRaises(ValueError):
            validate_members(groups, inventory, inventory)

    def test_disjoint_splits_and_training_only(self):
        groups = roster()
        self.assertEqual(
            protocol()["split"], {"train": 2720, "validation": 773, "test": 1337}
        )
        videos = [
            {k.split("-")[0] for k in groups[s]}
            for s in ("train", "validation", "test")
        ]
        self.assertEqual([len(s) for s in videos], [31, 8, 16])
        self.assertEqual(len(set.union(*videos)), 55)
        with patch("utils.experiment.volleyball_weak.study.checked") as check:
            for key in (groups["validation"][0], groups["test"][0], "0-999999"):
                with self.assertRaisesRegex(ValueError, "training"):
                    paired(*key.split("-"), {}, {})
            check.assert_not_called()

    def test_video_exclusions_reproduce_direct_estimation(self):
        data = []
        for i, key in enumerate(["0-1", "0-2", "1-3", "2-4"]):
            pose, ids, flag = clip()
            pose[:, 0, :, 0] += np.random.default_rng(i).uniform(0, i + 1, (20, 17))
            data.append((key, pose, ids, flag))
        aggregate(data, self.root / "pool", check_stability=True)
        keys = [d[0] for d in data]
        self.assertEqual(verify_window(self.root / "pool", keys, 20), 18)
        reduced = aggregate(data[2:], self.root / "reduced")
        loo = read(self.root / "pool/leave_one_out.json")
        draws = [r for r in loo["leave_one_out"] if r["excluded"] == 0]
        for draw, tail in zip(draws, reduced["tail_quantiles"], strict=True):
            self.assertEqual(draw["threshold"], tail["threshold_D"])
            self.assertEqual(draw["weights"], tail["weights"])
        with self.assertRaisesRegex(ValueError, "scope"):
            verify_window(self.root / "pool", keys[:-1], 20)
