"""Exercise the installed atsr-inputs command with a two-player reader and real files."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from atsr import repair_window
from utils.experiment.new_experiment import create
from utils.io import read, sha
from utils.readers.clip import Clip

ROOT = Path(__file__).resolve().parents[1]


class RecordedReader:
    def __init__(self, exp):
        self.path = Path(exp.dataset["raw_root"]) / "pose.npz"

    def samples(self, split, selected):
        return ["sample"]

    def source_hashes(self, sample):
        return {"pose": sha(self.path)}

    def read(self, sample):
        with np.load(self.path) as data:
            return Clip(sample, 10, np.arange(20), np.array([12, 42]), data["xy"],
                        None, None, None, self.source_hashes(sample),
                        data.get("observed"), data.get("occupied"))


class InputProtocol(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        plugin = self.root / "fixture-1.dist-info"
        plugin.mkdir()
        (plugin / "METADATA").write_text("Metadata-Version: 2.1\nName: fixture\nVersion: 1\n")
        (plugin / "entry_points.txt").write_text(
            "[atsr.readers]\nrecorded = tests.test_injection_protocol:RecordedReader\n")
        self.source = self.root / "original"
        self.source.mkdir()
        self.env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [self.root, ROOT]))}

    def run_case(self, tag, *, paired=False, unit="torso_lengths", percent=5, gap=None,
                 source=None, failure=None, min_scale=None, dataset_id=None):
        path = create(self.root / tag, ROOT, "sample", "dev")
        dataset = dict(adapter="recorded", raw_root=str(source or self.source),
                       units="pixels", layout="COCO17", frame_offsets=[-10, 10],
                       fields=["human_xy", "observed", "occupied", "frame_ids", "person_ids"])
        if dataset_id:
            dataset["id"] = dataset_id
        (path.parent / "dataset.yaml").write_text(yaml.safe_dump(dataset))
        spec = yaml.safe_load(path.read_text())
        ops = {"missing": gap} if gap else {}
        spec.update(dataset="dataset.yaml", methods=["input"], model_controls={}, recognizers=[],
                    metrics=["coordinates"])
        if paired:
            rule = dict(unit=unit, seed=91, percent=percent)
            if min_scale is not None:
                rule["min_scale_px"] = min_scale
            spec["pair_groups"] = {"pair": rule}
            spec["conditions"] = [dict(id="control", pair_group="pair", draw=2, magnitude=1),
                                  dict(id="case", pair_group="pair", draw=2, magnitude=2, operations=ops)]
        else:
            ops["offset"] = {"percent": percent, unit: 2}
            spec["conditions"] = [dict(id="case", seed=91, operations=ops)]
        path.write_text(yaml.safe_dump(spec))
        result = subprocess.run([str(Path(sys.executable).parent / "atsr-inputs"), "--experiment", str(path)],
                                cwd=path.parent, env=self.env, capture_output=True, text=True)
        inputs = path.parent / "workdir/inputs"
        if failure:
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stderr, failure)
            self.assertEqual(list(inputs.rglob("*.npz")), [])
            self.assertEqual(list(inputs.rglob("manifest.json")), [])
            self.assertEqual(list((inputs / ".prepared").glob("*.json")), [])
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        folder = next(inputs.glob("case-*"))
        with np.load(folder / "sample.npz") as obs, np.load(folder / "evaluation_only/sample.npz") as truth:
            return dict(obs), dict(truth), read(folder / "manifest.json")["files"]["sample"]

    def test_only_measurable_torsos_contribute_to_the_target(self):
        xy = np.full((20, 2, 17, 2), 100.)
        xy[:, :, [5, 6]] = 0
        xy[:4, 1, [5, 6]] = (0, 70)
        xy[:, 1, [11, 12]] = (0, 100)
        np.savez(self.source / "pose.npz", xy=xy)
        for paired in (False, True):
            with self.subTest(paired=paired):
                obs, truth, row = self.run_case(str(paired), paired=paired)
                off = truth["offset"]
                self.assertEqual(int(off[:, 0].sum()), 0)
                self.assertEqual(int(off[:, 1].sum()), 12)
                np.testing.assert_allclose(np.linalg.norm((obs["xy"] - xy)[off], axis=-1), 60)
                audit = row["injection"]
                self.assertEqual(audit["valid_scale_frames"], [0, 4])
                self.assertEqual(audit["excluded_scale_slots"], [0])
                self.assertEqual(audit["target_denominator"], 244)
                self.assertEqual(audit["available_positions"], 244)

    def test_positive_relative_rate_requires_a_scale_but_pixels_do_not(self):
        xy = np.full((20, 2, 17, 2), 100.)
        xy[:, :, [5, 6]] = 0
        np.savez(self.source / "pose.npz", xy=xy)
        for paired in (False, True):
            for unit in ("pixels", "torso_lengths"):
                with self.subTest(paired=paired, unit=unit):
                    result = self.run_case(f"{paired}-{unit}", paired=paired, unit=unit,
                                           failure="sample.*no eligible torso scale" if unit != "pixels" else None)
                    if result:
                        obs, truth, _ = result
                        self.assertGreater(truth["offset"].sum(), 0)
                        np.testing.assert_allclose(np.linalg.norm((obs["xy"] - xy)[truth["offset"]], axis=-1), 2)
        self.run_case("pixel-floor", paired=True, unit="pixels", min_scale=5,
                      failure="sample.*no eligible torso scale")

    def test_last_observation_needs_explicit_occupancy(self):
        xy = np.zeros((20, 2, 17, 2))
        xy[0, 0, 0] = (100, 100)
        gap = dict(mode="point", percent=100)
        np.savez(self.source / "pose.npz", xy=xy)
        for paired in (False, True):
            with self.subTest(paired=paired):
                self.run_case(str(paired), paired=paired, unit="pixels", percent=0, gap=gap,
                              failure=r"sample/case.*(draw 2|seed 91).*slot.*0.*last observation")
        np.savez(self.source / "pose.npz", xy=xy, occupied=np.array([True, False]))
        obs, truth, _ = self.run_case("explicit", unit="pixels", percent=0, gap=gap)
        self.assertEqual(int(truth["missing"].sum()), 1)
        np.testing.assert_array_equal(obs["occupied"], [True, False])
        repaired = repair_window(obs["xy"], observed=obs["observed"], occupied=obs["occupied"])
        np.testing.assert_array_equal(repaired.pad.explicit_missing.sum(axis=(0, 2)), [340, 0])
        np.testing.assert_array_equal(repaired.M_remain.sum(axis=(0, 2)), [340, 0])
        self.assertTrue(repaired.pad.reject)
        np.savez(self.source / "pose.npz", xy=xy, occupied=np.array([False, False]))
        self.run_case("incompatible", unit="pixels", percent=0, gap=gap, failure="sample.*incompatible occupied")

    def test_copy_and_symlink_preserve_anonymous_draws(self):
        xy = np.arange(20 * 2 * 17 * 2, dtype=float).reshape(20, 2, 17, 2) + 5
        np.savez(self.source / "pose.npz", xy=xy)
        copy = self.root / "other-disk"
        shutil.copytree(self.source, copy)
        link = self.root / "alias"
        link.symlink_to(self.source, target_is_directory=True)
        for paired in (False, True):
            with self.subTest(paired=paired):
                gap = dict(mode="point", percent=10)
                def generate(tag, source):
                    obs, truth, _ = self.run_case(f"{paired}-{tag}", source=source, paired=paired,
                                                  unit="pixels", gap=gap)
                    return obs["xy"], truth["missing"], truth["offset"], truth["direction"]
                original = generate("original", self.source)
                for source in (copy, link):
                    for a, b in zip(original, generate(source.name, source)):
                        np.testing.assert_array_equal(a, b)
                changed_xy = xy.copy()
                changed_xy[0, 0, 0] += 1
                np.savez(copy / "pose.npz", xy=changed_xy)
                changed = generate("changed", copy)
                self.assertFalse(np.array_equal(original[2], changed[2]))
                shutil.copyfile(self.source / "pose.npz", copy / "pose.npz")

    def test_another_observed_joint_keeps_the_inferred_slot(self):
        xy = np.zeros((20, 2, 17, 2))
        xy[0, 0, [0, 2]] = (100, 100)
        np.savez(self.source / "pose.npz", xy=xy)
        obs, truth, _ = self.run_case("retained", unit="pixels", percent=0, dataset_id="two-joints",
                                      gap=dict(mode="point", percent=50))
        self.assertEqual(int(truth["missing"].sum()), 1)
        self.assertEqual(int(obs["observed"].sum()), 1)
        np.testing.assert_array_equal(obs["occupied"], [True, False])

    def test_scale_respects_explicit_observation_mask(self):
        xy = np.full((20, 2, 17, 2), 100.)
        xy[:, :, [5, 6]] = (0, 70)
        xy[:, :, [11, 12]] = (0, 100)
        observed = np.ones(xy.shape[:-1], bool)
        observed[:, 0, 5] = False
        xy[0, 1, 5] = np.nan
        observed[0, 1, 5] = False
        xy[1, 1, [5, 6]] = (0, 100)
        np.savez(self.source / "pose.npz", xy=xy, observed=observed)
        _, truth, record = self.run_case("mask")
        self.assertEqual(record["injection"]["valid_scale_frames"], [0, 18])
        self.assertEqual(int(truth["offset"][:, 0].sum()), 0)
