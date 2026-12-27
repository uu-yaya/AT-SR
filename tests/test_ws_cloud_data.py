"""WS-41 训练包和预测增量包只传已登记的成员。以下使用临时合成文件。"""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

cloud = import_module("experiments.volleyball-weak.cloud.data")


class CloudData(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.item = "data/raw/volleyball-weak/joints/0/102/000000"
        self.path = self.base / self.item
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"[]")
        self.files = {self.item: sha256(b"[]").hexdigest()}

    def test_splits_are_disjoint_and_test_annotation_is_never_requested(self):
        groups = {"train": ["0-102"], "validation": ["1-151"], "test": ["2-201"]}
        entries = {}
        for video, clip in [(0, 102), (1, 151), (2, 201)]:
            for frame in range(41):
                entries[f"joints/{video}/{clip}/{frame:06d}"] = "j"
            entries[f"volleyball_ball_annotation/{video}/{clip}.txt"] = "b"
            if video != 2:
                entries[f"videos/{video}/annotations.txt"] = "l"
        train = dict(cloud._entries(groups, entries, ("train", "validation")))
        predict = dict(cloud._entries(groups, entries, ("test",)))
        self.assertEqual(len(train), 86)
        self.assertEqual(len(predict), 42)
        self.assertFalse(train.keys() & predict.keys())
        self.assertEqual(sum(x.endswith("annotations.txt") for x in train), 2)
        self.assertFalse(any(x.endswith("annotations.txt") for x in predict))

    def test_integrity_and_no_overwrite(self):
        dest = self.base / "output"
        cloud.copy_members(self.base, dest, self.files)
        self.assertEqual(cloud.verify(dest, self.files, staged=True)["bytes"], 2)
        with self.assertRaises(FileExistsError):
            cloud.copy_members(self.base, dest, self.files)
        (dest / self.item).write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "changed"):
            cloud.verify(dest, self.files, staged=True)
        (dest / self.item).unlink()
        with self.assertRaisesRegex(ValueError, "absent"):
            cloud.verify(dest, self.files, staged=True)

    def test_unexpected_label_stopped_before_read(self):
        extra = self.base / "data/raw/volleyball-weak/videos/4/annotations.txt"
        extra.parent.mkdir(parents=True)
        extra.touch()
        (self.base / cloud.META).mkdir(parents=True)
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Unexpected members"):
                cloud.verify(self.base, self.files)

    def test_no_symlinks(self):
        self.path.rename(self.base / "external")
        self.path.symlink_to(self.base / "external")
        with self.assertRaisesRegex(ValueError, "Non-regular"):
            cloud.verify(self.base, self.files, staged=True)
        with self.assertRaisesRegex(ValueError, "Invalid input"):
            cloud.copy_members(self.base, self.base / "out", self.files)
