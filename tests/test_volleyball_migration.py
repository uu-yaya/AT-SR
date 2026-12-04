import hashlib
import os
import pickle
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from atsr.recognizers.profiles import digest
from evaluation.paired.data import Volleyball
from scripts import prepare_composer_assets as sample_assets
from scripts import prepare_volleyball_archive as archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name) / "project"
        self.history = Path(temp.name) / "history"
        self.data = self.project / "data/volleyball"
        self.raw = self.history / "data/raw/volleyball"
        self.names = {"2-20", "3-20"}
        self.cfg = dict(raw_root="data/volleyball/raw", joint_metadata_root="configured",
                        pose_file="joints/{video}/{clip}.pickle",
                        ball_file="volleyball_ball_annotation/{video}/{clip}.txt",
                        person_ids=list(range(12)), frame_offsets=[-10, 10],
                        ball_first_offset=-20, ball_frame_count=41)
        raw_pins = {}
        annotation_hashes = []
        for video in ("2", "3"):
            joints = self.raw / f"joints/{video}/20.pickle"
            joints.parent.mkdir(parents=True)
            joints.write_bytes(pickle.dumps({i: np.ones((12, 17, 3)) for i in range(10, 30)}))
            ball = self.raw / f"volleyball_ball_annotation/{video}/20.txt"
            ball.parent.mkdir(parents=True)
            np.savetxt(ball, np.zeros((41, 2)), fmt="%d")
            for path in (joints, ball):
                raw_pins.setdefault(path.parent.parent.name, []).append(f"{video}-20 {digest(path)}\n")
            annotation = self.raw / f"videos/{video}/annotations.txt"
            annotation.parent.mkdir(parents=True)
            annotation.write_bytes(f"historical annotation {video}".encode())
            annotation_hashes.append(f"{video} {digest(annotation)}\n")
        self.annotation = self.raw / "videos/3/annotations.txt"
        def fingerprint(lines):
            return hashlib.sha256("".join(lines).encode()).hexdigest()
        self.enterContext(patch.object(archive, "RAW_SHA256", {k: fingerprint(v) for k, v in raw_pins.items()}))
        self.enterContext(patch.object(archive, "ANNOTATIONS_SHA256", fingerprint(annotation_hashes)))
        self.enterContext(patch.object(archive, "DATA", self.data))
        self.enterContext(patch.object(archive, "ROOT", self.project))
        # Use fixture bytes for the two unrelated, already verified tracking artifacts.
        for path in (self.raw / "tracks_normalized_with_person_action_label.pkl",
                     self.data / "raw/tracks_normalized.pkl"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture tracks")
        tracks_sha = hashlib.sha256(b"fixture tracks").hexdigest()
        self.enterContext(patch.object(archive, "TRACKS_SHA256", {name: tracks_sha for name in archive.TRACKS_SHA256}))
        self.enterContext(chdir(self.history))
        self.enterContext(patch.dict(os.environ, {"ATSR_VOLLEYBALL_JOINT_METADATA": "external/meta"}))

    def prepare(self):
        archive.raw_inventory(self.history, self.names, self.cfg)

    def test_preparation_and_replay_share_relative_metadata_override(self):
        self.prepare()
        exp = SimpleNamespace(root=self.project, dataset=self.cfg,
                              models=[{"requires": ["joint_types"]}],
                              spec={"perturbations": [{"source": "frozen"}]})
        clip = Volleyball(exp).read("3-20")
        self.assertIsNone(clip.xy)
        np.testing.assert_array_equal(clip.frames, np.arange(10, 30))
        self.assertTrue((self.project / "external/meta/3/20.npz").exists())

    def test_sample_preparation_resolves_relative_override_from_project(self):
        sample = self.project / self.cfg["raw_root"] / "joints/3/25020.pickle"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(pickle.dumps({t: np.ones((12, 17, 3)) for t in range(25010, 25030)}))
        cfg = dict(self.cfg, boxes_file="boxes.pkl", boxes_sha256="unused")
        with (patch.object(sample_assets, "ROOT", self.project), patch.object(sample_assets, "acquire_zip")):
            sample_assets.prepare_sample_observations(None, cfg)
        self.assertTrue((self.project / "external/meta/3/25020.npz").is_file())
        self.assertFalse((self.history / "external/meta").exists())

    def test_corrupt_annotation_leaves_no_installed_copy_and_retry_succeeds(self):
        good = self.annotation.read_bytes()
        self.annotation.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "annotation fingerprint"):
            self.prepare()
        dest = self.data / "raw/videos/3/annotations.txt"
        self.assertFalse(dest.exists())
        self.assertFalse((self.data / "raw/videos/2/annotations.txt").exists())
        self.annotation.write_bytes(good)
        self.prepare()
        self.assertEqual(dest.read_bytes(), good)
        self.assertEqual((self.data / "raw/videos/2/annotations.txt").read_bytes(), b"historical annotation 2")


class FormalReadTests(unittest.TestCase):
    def test_native_reference_does_not_hide_missing_or_wrong_metadata(self):
        from evaluation.paired.pose_metadata import prepare_metadata
        from scripts.verify_volleyball_inputs import verify_rows
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            anchor = 19915
            frames = range(anchor - 10, anchor + 10)
            pose = root / "source.pkl"
            pose.write_bytes(pickle.dumps({i: np.ones((12, 17, 3)) for i in frames}))
            np.savetxt(root / "ball.txt", np.zeros((41, 2)), fmt="%d")
            tracks = {(2, anchor): {i: np.zeros((12, 4)) for i in frames}}
            boxes = root / "boxes.pkl"
            boxes.write_bytes(pickle.dumps(tracks))
            cfg = dict(raw_root=".", pose_file=pose.name, ball_file="ball.txt", boxes_file=boxes.name,
                       boxes_sha256=digest(boxes), person_ids=list(range(12)), frame_offsets=[-10, 10],
                       ball_first_offset=-20, ball_frame_count=41)
            sample = "2-19915"
            exp = SimpleNamespace(root=root, dataset=cfg, models=[{"requires": ["joint_types", "boxes"]}],
                                  spec=dict(samples=[sample], perturbations=[dict(id="P0", source="frozen")]))
            with patch.dict(os.environ, {"ATSR_VOLLEYBALL_JOINT_METADATA": str(root / "meta")}):
                reader = Volleyball(exp)
            exp.frozen = SimpleNamespace(row=lambda version, name: np.ones((20, 12, 17, 2)))
            with self.assertRaisesRegex(FileNotFoundError, "19915.npz"):
                verify_rows(exp, reader, exp.frozen, {})
            metadata = root / "meta/2/19915.npz"
            prepare_metadata(pose, metadata, frames, 12)
            self.assertEqual(verify_rows(exp, reader, exp.frozen, {}), (1, 20))
            np.savez(metadata, frames=list(frames), joint_types=np.zeros((20, 12, 17)))
            with self.assertRaisesRegex(AssertionError, "2-19915"):
                verify_rows(exp, reader, exp.frozen, {})
