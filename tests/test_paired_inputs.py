"""Regression tests at the registered input-preparation boundary."""

from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from utils.experiment.config import Experiment
from utils.experiment.inputs.build import location, prepare
from utils.experiment.new_experiment import create
from utils.io import bits, sha

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "3-25020"


class InputCases(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = create(self.root / "trial", ROOT, SAMPLE, "official_train")
        self.spec = yaml.safe_load(self.path.read_text())
        self.spec.update(
            dataset="dataset.yaml",
            methods=["input"],
            model_controls={},
            recognizers=[],
            metrics=["coordinates"],
        )
        dataset = yaml.safe_load((ROOT / "config/datasets/volleyball_group.yaml").read_text())
        self.frames = np.arange(25010, 25030)
        self.xy = np.arange(20 * 12 * 17 * 2).reshape(20, 12, 17, 2).astype(float) + 5
        poses = {int(t): np.pad(x, ((0, 0), (0, 0), (0, 1))) for t, x in zip(self.frames, self.xy)}
        (self.root / "pose.pickle").write_bytes(pickle.dumps(poses))
        annotations = self.root / "videos/3"
        annotations.mkdir(parents=True)
        (annotations / "annotations.txt").write_text("25020.jpg l-pass\n")
        dataset.update(
            raw_root=str(self.root),
            pose_file="pose.pickle",
            fields=["human_xy", "observed", "occupied", "frame_ids", "person_ids"],
        )
        dataset.pop("raw_root_env", None)
        (self.path.parent / "dataset.yaml").write_text(yaml.safe_dump(dataset))

    def experiment(self):
        self.path.write_text(yaml.safe_dump(self.spec))
        return Experiment.read(self.path)

    def test_unchanged_marked_offset_is_refused_before_publication(self):
        false = np.zeros(self.xy.shape[:-1], bool)
        off = false.copy()
        off[8, 4, 7] = True
        archive = self.root / "archive.npz"
        np.savez(
            archive,
            sample=SAMPLE,
            version="imported",
            split="official_train",
            adapter="volleyball_hrnet",
            reference_sha256=bits(self.xy),
            frames=self.frames,
            persons=np.arange(12),
            xy=self.xy,
            offset=off,
            missing=false,
        )
        self.spec["conditions"] = [
            dict(id="imported", replay={SAMPLE: dict(path=str(archive), sha256=sha(archive))})
        ]
        exp = self.experiment()
        with self.assertRaisesRegex(ValueError, "3-25020.*8, 4, 7"):
            prepare(exp)
        self.assertFalse(location(exp, self.spec["conditions"][0]).exists())

    def paired(self):
        self.spec["pair_groups"] = {"trial": dict(seed=91, unit="pixels", percent=5, min_gap=2)}
        self.spec["conditions"] = [
            dict(id=f"{name}{draw}", pair_group="trial", draw=draw, magnitude=mag, operations=ops)
            for draw in (1, 2)
            for name, mag, ops in (
                ("clear", 10, {}),
                ("gap", 20, {"missing": dict(mode="point", percent=15)}),
            )
        ]

    def test_paired_draws_keep_the_original_denominator_and_directions(self):
        self.paired()
        exp = self.experiment()
        prepare(exp)
        files = {}
        for c in self.spec["conditions"]:
            folder = location(exp, c)
            with (
                np.load(folder / (SAMPLE + ".npz")) as obs,
                np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as truth,
            ):
                files[c["id"]] = truth["missing"], truth["offset"], obs["xy"] - self.xy
        for draw in (1, 2):
            _, off, delta = files[f"clear{draw}"]
            missing, paired, longer = files[f"gap{draw}"]
            self.assertEqual(int(off.sum()), 163)
            np.testing.assert_array_equal(off, paired)
            self.assertFalse(np.any(missing & off))
            np.testing.assert_allclose(2 * delta[off], longer[off], atol=1e-10)
        self.assertFalse(np.array_equal(files["clear1"][1], files["clear2"][1]))
        first = {c["id"]: location(exp, c) for c in self.spec["conditions"]}
        self.spec["conditions"].reverse()
        exp = self.experiment()
        prepare(exp)
        self.assertEqual(first, {c["id"]: location(exp, c) for c in self.spec["conditions"]})

    def test_insufficient_shared_centres_leave_no_complete_version(self):
        self.paired()
        self.spec["conditions"][1]["operations"]["missing"]["percent"] = 100
        exp = self.experiment()
        with self.assertRaisesRegex(ValueError, "3-25020.*draw 1.*163.*0"):
            prepare(exp)
        self.assertEqual(list(self.path.parent.glob("workdir/inputs/*/manifest.json")), [])

    def test_two_cached_conditions_must_share_the_same_source_revision(self):
        from utils.experiment.inputs.build import prepared_versions

        a, b = [dict(id=name, seed=1, operations={}) for name in ("a", "b")]
        self.spec["conditions"] = [a, b]
        prepare(self.experiment())
        self.spec["conditions"] = [a]
        pose = self.root / "pose.pickle"
        frames = pickle.loads(pose.read_bytes())
        frames[int(self.frames[4])][1, 2, 0] += 1
        pose.write_bytes(pickle.dumps(frames))
        prepare(self.experiment())
        self.spec["conditions"] = [a, b]
        with self.assertRaisesRegex(ValueError, "source.*a.*b"):
            prepared_versions(self.experiment())

    def test_named_datasets_have_independent_default_streams(self):
        self.paired()
        ds_path = self.path.parent / "dataset.yaml"
        dataset = yaml.safe_load(ds_path.read_text())
        masks = []
        for name in ("source-one", "source-two"):
            ds_path.write_text(yaml.safe_dump({**dataset, "id": name}))
            exp = self.experiment()
            prepare(exp)
            folder = location(exp, self.spec["conditions"][0])
            with np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as data:
                masks.append(data["offset"])
        self.assertFalse(np.array_equal(*masks))

    def test_unnamed_datasets_use_their_source_in_the_draw_namespace(self):
        self.paired()
        ds_path = self.path.parent / "dataset.yaml"
        dataset = yaml.safe_load(ds_path.read_text())
        dataset.pop("id", None)
        ds_path.write_text(yaml.safe_dump(dataset))
        pose = self.root / "pose.pickle"
        frames = pickle.loads(pose.read_bytes())
        hashes = []
        for shift in (1, 2):
            frames[int(self.frames[4])][1, 2, 0] += shift
            pose.write_bytes(pickle.dumps(frames))
            exp = self.experiment()
            prepare(exp)
            folder = location(exp, self.spec["conditions"][0])
            with np.load(folder / "evaluation_only" / (SAMPLE + ".npz")) as data:
                hashes.append(bits(data["direction"]))
        self.assertNotEqual(*hashes)

    def test_positive_offset_that_rounds_to_zero_is_not_published(self):
        self.paired()
        self.spec["conditions"][0]["magnitude"] = 1e-20
        with self.assertRaisesRegex(ValueError, "unchanged marked offset"):
            prepare(self.experiment())
        self.assertEqual(list(self.path.parent.glob("workdir/inputs/*/manifest.json")), [])


class ComparisonDeclarations(unittest.TestCase):
    def test_composer_cannot_select_mpgcn_mask_arm(self):
        with TemporaryDirectory() as tmp:
            path = create(Path(tmp) / "trial", ROOT, SAMPLE, "official_train")
            spec = yaml.safe_load(path.read_text())
            spec["comparisons"] = {"composer_original": [{"baseline": "input", "candidate": "repaired_rmfm"}]}
            path.write_text(yaml.safe_dump(spec))
            with self.assertRaisesRegex(ValueError, "composer_original.*repaired_rmfm"):
                Experiment.read(path)

    def test_single_recognizer_must_have_its_requested_pair(self):
        with TemporaryDirectory() as tmp:
            path = create(Path(tmp) / "trial", ROOT, SAMPLE, "official_train")
            spec = yaml.safe_load(path.read_text())
            spec["comparisons"] = {"mpgcn_epoch50": [dict(baseline="input", candidate="repaired_rmfm")]}
            path.write_text(yaml.safe_dump(spec))
            with self.assertRaisesRegex(ValueError, "missing a prediction comparison.*composer_original"):
                Experiment.read(path, ["composer_original"])
            spec.pop("comparisons")
            spec["model_controls"] = {}
            path.write_text(yaml.safe_dump(spec))
            with self.assertRaisesRegex(ValueError, "mpgcn_epoch50.*repaired_rmfm"):
                Experiment.read(path, ["mpgcn_epoch50"])
            self.assertEqual(Experiment.read(path, ["composer_original"]).spec["comparisons"]["composer_original"],
                             [dict(baseline="input", candidate="repaired")])
