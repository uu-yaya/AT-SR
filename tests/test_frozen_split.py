import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from atsr.recognizers.profiles import digest
from evaluation.paired.frozen import FrozenSplit, read_sample_file


class FrozenSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.roster = self.root / "development.json"
        self.roster.write_text('["3-1","3-2"]')
        self.batch = self.root / "P5_s1.npy"
        np.save(self.batch, np.arange(2*20*12*17*2, dtype="float64").reshape(2,20,12,17,2))
        self.manifest = dict(dataset="volleyball_group", split="development", roster=self.roster.name,
            roster_sha256=digest(self.roster), versions={"P5_s1": dict(path=self.batch.name,
            dtype="float64",shape=[2,20,12,17,2],sha256=digest(self.batch))})
        self.path = self.root / "manifest.json"
        self.path.write_text(json.dumps(self.manifest))
        self.binding = dict(path=self.path.name, sha256=digest(self.path))

    def open(self):
        return FrozenSplit(self.root, "volleyball_group", "development", self.binding)

    def test_reads_by_id_and_retains_order(self):
        frozen = self.open()
        self.assertEqual(list(frozen.samples), ["3-1","3-2"])
        np.testing.assert_array_equal(frozen.row("P5_s1","3-2"), np.load(self.batch)[1])

    def test_extracted_window_matches_only_its_registered_row_and_dtype(self):
        exp = SimpleNamespace(root=self.root, frozen=self.open(), dataset={"id": "volleyball_group"},
                              spec={"split": "development"})
        path = self.root / "window.npy"

        def read_window(sample):
            return read_sample_file(exp, "P5_s1", sample, dict(path=path.name, sha256=digest(path)))

        original = np.load(self.batch)[0]
        np.save(path, original)
        np.testing.assert_array_equal(read_window("3-1"), original)
        with self.assertRaisesRegex(ValueError, "registered row"):
            read_window("3-2")
        for replacement in (original.astype("float32"), original.copy()):
            replacement.flat[0] = -0.0
            np.save(path, replacement)
            with self.assertRaisesRegex(ValueError, "registered row"):
                read_window("3-1")

    def test_rejects_reordered_roster(self):
        self.roster.write_text('["3-2","3-1"]')
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.open()

    def test_rejects_wrong_split_even_with_matching_file_digest(self):
        with self.assertRaisesRegex(ValueError, "split"):
            FrozenSplit(self.root, "volleyball_group", "official_test", self.binding)

    def test_rejects_replaced_array_and_missing_file(self):
        frozen = self.open()
        self.batch.write_bytes(b"wrong split")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            frozen.row("P5_s1","3-1")
        self.batch.unlink()
        with self.assertRaises(FileNotFoundError):
            frozen.row("P5_s1","3-1")


class FrozenObservationTests(unittest.TestCase):
    def test_frozen_only_reads_aligned_frames_and_types_without_clean_xy(self):
        import pickle
        from types import SimpleNamespace
        from evaluation.paired.data import Volleyball
        from evaluation.paired.pose_metadata import prepare_metadata
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = root / "pose.pickle"
            raw = {t: np.full((12,17,3), t, dtype=float) for t in range(10,30)}
            src.write_bytes(pickle.dumps(raw))
            prepare_metadata(src, root/"meta/3/20.npz", range(10,30), 12)
            src.unlink()
            np.savetxt(root/"ball.txt", np.zeros((41,2)), fmt="%d")
            dataset = dict(raw_root=".", pose_file="pose.pickle", ball_file="ball.txt", joint_metadata_root="meta",
                           frame_offsets=[-10,10],person_ids=list(range(12)),ball_first_offset=-20,ball_frame_count=41)
            exp = SimpleNamespace(root=root,dataset=dataset,models=[{"requires":["joint_types"]}],
                                  spec={"perturbations":[{"id":"P5_s1","source":"frozen"}]})
            clip = Volleyball(exp).read("3-20")
            self.assertIsNone(clip.xy)
            self.assertEqual(clip.frames.tolist(), list(range(10,30)))
            np.testing.assert_array_equal(clip.joint_types[4],raw[14][...,2])
