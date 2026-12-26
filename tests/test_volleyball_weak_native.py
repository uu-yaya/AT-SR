"""只用临时目录中的合成弱监督排球片段。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mpgcn.reader.pose_reassign import read_pose_tracking
from utils.experiment.volleyball_weak.native import read_clip, window


def person(track, x=10.0, confidence=0.9):
    return dict(
        track_id=track,
        confidence=confidence,
        keypoints=dict(x=[x] * 17, y=[12.0] * 17, visible=[0.27] * 17),
    )


class WeakNativeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.joints = self.root / "joints/3/123"
        self.joints.mkdir(parents=True)
        self.ball = self.root / "volleyball_ball_annotation/3/123.txt"
        self.ball.parent.mkdir(parents=True)
        self.ball.write_text("".join(f"{i} {i + 1}\n" for i in range(41)))
        self.frames = [[person(1, x=i)] for i in range(41)]
        self.write_frames()

    def write_frames(self):
        for i, people in enumerate(self.frames):
            (self.joints / f"{i:06d}").write_text(json.dumps(people))

    def read(self):
        return read_clip(self.root, "3", "123")

    def test_native_assignment_and_ambiguous_frames(self):
        self.frames[0] = []
        self.frames[10] = [person(13)]  # 与上一帧同槽，ID 不同。
        self.frames[11][0].pop("track_id")
        self.frames[12].append(person(1, x=222))
        self.frames[13] = [person(i) for i in range(1, 13)] + [
            person(1, confidence=0.0)
        ]
        self.write_frames()
        raw = self.read()
        pose, ids = read_pose_tracking(self.frames, T=41, M=12, V=17, C=3)
        np.testing.assert_array_equal(raw.pose, pose)
        np.testing.assert_array_equal(raw.ids, ids)
        self.assertEqual(raw.pose.dtype, np.float64)
        self.assertEqual(raw.ids.dtype.kind, "i")
        self.assertEqual(raw.ambiguous.dtype, np.bool_)
        self.assertEqual(raw.ball.shape, (41, 2))
        self.assertEqual(raw.ids[0].tolist(), [-1] * 12)
        self.assertEqual(raw.ids[9:11, 0].tolist(), [1, 13])
        self.assertEqual(raw.pose[10, 0, 0, 2], 0.27)
        self.assertEqual(np.flatnonzero(raw.ambiguous).tolist(), [11, 12, 13])
        self.assertEqual(np.flatnonzero(window(raw).ambiguous).tolist(), [1, 2, 3])

    def test_window_is_an_independent_copy(self):
        raw = self.read()
        short = window(raw)
        for k in ("pose", "ids", "ambiguous", "ball"):
            original, cropped = getattr(raw, k), getattr(short, k)
            np.testing.assert_array_equal(cropped, original[10:30])
            self.assertFalse(np.shares_memory(cropped, original))
        np.testing.assert_array_equal(short.pose[:, 0, 0, 0], np.arange(10, 30))
        np.testing.assert_array_equal(short.ball[:, 0], np.arange(10, 30))
        with self.assertRaisesRegex(ValueError, "41-frame"):
            window(short)

    def test_reassign_uses_only_window_for_motion_scores(self):
        # 第 13 人只在窗外大幅运动。全窗分配时入选，窗内重算时由置信度决定。
        self.frames = [
            [person(k) for k in range(1, 13)]
            + [person(13, 10.0 if 10 <= i < 30 else 1000.0, 0.65)]
            for i in range(41)
        ]
        self.write_frames()
        raw = self.read()
        native = window(raw)
        short = window(raw, reassign=True)
        pose, ids = read_pose_tracking(self.frames[10:30], T=20, M=12, V=17, C=3)
        np.testing.assert_array_equal(short.pose, pose)
        np.testing.assert_array_equal(short.ids, ids)
        np.testing.assert_array_equal(short.ball, native.ball)
        self.assertIn(13, native.ids[0])
        self.assertNotIn(13, short.ids)
        np.testing.assert_array_equal(raw.ids[10:30], native.ids)

    def test_wrong_frames_and_unsafe_names(self):
        with self.assertRaisesRegex(ValueError, "decimal"):
            read_clip(self.root, "../3", "123")
        last = self.joints / "000040"
        last.unlink()
        with self.assertRaisesRegex(ValueError, "000040"):
            self.read()
        (self.joints / "000041").write_text("[]")
        with self.assertRaisesRegex(ValueError, "000040"):
            self.read()

    def test_invalid_detection_fails_even_before_slot_selection(self):
        bad = person(4, confidence=0.0)
        bad["keypoints"]["visible"][0] = 1.1
        for value in (
            bad,
            person(2, x=np.nan),
            person(2, confidence=np.inf),
            person("2"),
            dict(confidence=0.8, keypoints={}),
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.frames[4] = [person(k) for k in range(1, 13)] + [value]
                self.write_frames()
                self.read()

    def test_bad_ball_line_or_length(self):
        for last in ("", "1 2 3\n", "1 nan\n", "1 2\n2 3\n"):
            with self.subTest(last=last), self.assertRaises(ValueError):
                self.ball.write_text("1 2\n" * 40 + last)
                self.read()
