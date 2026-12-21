"""不打开任何真实标签或样本。"""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from utils.readers import volleyball_roster as v
from utils.experiment.inputs import mpgcn_roster as roster


def record(name):
    video, anchor = map(int, name.split("-"))
    return dict(
        sample=name,
        video=video,
        split="train",
        frames=list(range(anchor - 10, anchor + 10)),
        label_key=name,
        complete=True,
        ready=dict(human=True, ball=True, labels=True, paired=True),
        errors={},
        alignment=dict(human=True, ball=True),
        sources=dict(
            human=source(f"joints/{video}/{anchor}.pickle"),
            ball=source(f"volleyball_ball_annotation/{video}/{anchor}.txt"),
        ),
    )


def source(path):
    return dict(path=path, sha256="a" * 64, expected="a" * 64, status="read")


class Roster(unittest.TestCase):
    def test_keys_and_sources(self):
        video = {0}
        records = [record("0-100"), record("0-200")]
        labels = {"0": source("videos/0/annotations.txt")}

        def inspect(rows):
            return v.index("train", rows, labels, video)

        rows = inspect(records)
        self.assertEqual(inspect(records[::-1]), rows)
        for field, value in [
            ("label_key", "0-200"),
            ("frames", list(range(91, 111))),
            ("frames", list(map(float, range(90, 110)))),
            ("video", 2),
            ("split", "validation"),
            ("complete", False),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "0-100"):
                inspect([dict(records[0], **{field: value}), records[1]])
        for field in ("human", "ball"):
            for attr in ("path", "sha256", "expected"):
                altered = deepcopy(records)
                altered[0]["sources"][field][attr] = "x" * 64
                with self.assertRaisesRegex(ValueError, field):
                    inspect(altered)
        for bad in [[records[0]] * 2, [record("2-100")], []]:
            with self.assertRaises(ValueError):
                inspect(bad)
        with self.assertRaises(ValueError):
            v.index("train", records, {}, video)
        for bad in [records[:1], [records[0], record("0-300")]]:
            with self.assertRaises(ValueError):
                v.compare(rows, inspect(bad))
        self.assertEqual(rows[0]["anchor"], 100)
        v.compare(rows, deepcopy(rows))
        for change in (dict(video=False), dict(anchor=100.0), dict(label="r_pass")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                v.compare(rows, [dict(rows[0], **change), rows[1]])

    def test_label(self):
        for i, c in enumerate(v.CLASSES):
            self.assertEqual(
                v.activity(
                    "validation", 2, 100, f"100.jpg {c.replace('_', '-')} 2 0 action"
                ),
                i,
            )
        for bad in (
            "100.jpg standing r_set",
            "100.jpg 3 r_set",
            "100.jpg",
            "101.jpg r_set",
            "100.jpg r_pass\n100.jpg r_pass",
        ):
            with self.assertRaises(ValueError):
                v.activity("validation", 2, 100, bad)
        with self.assertRaises(ValueError):
            v.activity("train", 2, 100, "100.jpg r_set")
        with self.assertRaises(ValueError):
            v.activity("test", 4, 100, "100.jpg r_set")
        with self.assertRaises(ValueError):
            v.classes(v.CLASSES[::-1])

    def test_isolation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with (
                patch.object(Path, "glob", side_effect=AssertionError),
                patch.object(Path, "iterdir", side_effect=AssertionError),
            ):
                with self.assertRaises(FileNotFoundError):
                    roster.verify(root)
            with self.assertRaises(ValueError):
                roster.read_split(root, "test")
            from utils.experiment.predict.handoff import only

            with only(root / "allowed"):
                with self.assertRaises(PermissionError):
                    (root / "forbidden").read_bytes()

    def test_order(self):
        self.assertEqual(roster.order("validation", 773), list(range(773)))
        indices = roster.order("train", 2720)
        self.assertEqual(sorted(indices), list(range(2720)))
        self.assertEqual(indices, roster.order("train", 2720))
