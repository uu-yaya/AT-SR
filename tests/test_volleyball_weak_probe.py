"""合成片段验证弱监督读取和窗口，原件目录不提供任何类别标注。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mpgcn.dataset.atsr_feeders.volleyball import build_features
from utils.experiment.volleyball_weak.probe import probe
from utils.io import sha


class WeakProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_clip(self, visibility=0.48, jump=0):
        folder = self.root / "joints/0/3596"
        folder.mkdir(parents=True, exist_ok=True)
        ball = self.root / "volleyball_ball_annotation/0/3596.txt"
        ball.parent.mkdir(parents=True, exist_ok=True)
        ball.write_text("".join(f"{i} {i + 2}\n" for i in range(41)))
        for t in range(41):
            x = t + (jump if t >= 30 else 0)
            people = [
                dict(
                    track_id=track,
                    confidence=0.8,
                    keypoints=dict(
                        x=[x + j + track for j in range(17)],
                        y=[x * j + track for j in range(17)],
                        visible=[visibility] * 17,
                    ),
                )
                for track in (1, 13)
            ]
            (folder / f"{t:06d}").write_text(json.dumps(people if t != 2 else []))

    def test_both_windows_and_no_changes_to_sources(self):
        self.write_clip()
        before = {p: sha(p) for p in self.root.rglob("*") if p.is_file()}
        record = probe(self.root, "0", "3596")
        self.assertEqual(
            before, {p: sha(p) for p in self.root.rglob("*") if p.is_file()}
        )
        self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)
        self.assertTrue(record["verified"])
        self.assertFalse(
            record["activity_labels"] or record["official_test"] or record["inference"]
        )
        self.assertEqual(record["input_dims"], 2)
        for n in (20, 41):
            self.assertEqual(record["windows"][f"WS-{n}"]["shape"], [4, 4, n, 216, 1])

    def test_omit_visibility_and_recompute_motion_at_common_boundary(self):
        self.write_clip()
        original = probe(self.root, "0", "3596")["windows"]
        self.write_clip(visibility=0.99)
        self.assertEqual(original, probe(self.root, "0", "3596")["windows"])
        self.write_clip(jump=30)
        changed = probe(self.root, "0", "3596")["windows"]
        self.assertEqual(original["WS-20"], changed["WS-20"])
        self.assertNotEqual(original["WS-41"], changed["WS-41"])

    def test_reject_out_of_scope_before_reading(self):
        with patch("utils.experiment.volleyball_weak.probe.read_clip") as read_clip:
            for video, clip in (
                ("3", "25020"),
                ("4", "3596"),
                ("0", "0"),
                ("0", "../3596"),
            ):
                with (
                    self.subTest(video=video, clip=clip),
                    self.assertRaisesRegex(ValueError, "training"),
                ):
                    probe(self.root, video, clip)
            read_clip.assert_not_called()

    def test_feature_mismatch_fails_closed(self):
        self.write_clip()

        def altered(*args):
            result = build_features(*args)
            result[3, 1, 0, 0, 0] += 1
            return result

        with patch("utils.experiment.volleyball_weak.probe.build_features", altered):
            with self.assertRaisesRegex(ValueError, "WS-20 JVBM"):
                probe(self.root, "0", "3596")
