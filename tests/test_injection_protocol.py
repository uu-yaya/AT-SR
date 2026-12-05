"""Exercise the installed atsr-inputs command with a two-player reader and real files."""

import argparse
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
from utils.io import bits, read, save, sha
from utils.readers.clip import Clip

ROOT = Path(__file__).resolve().parents[1]


class RecordedReader:
    def __init__(self, exp):
        self.path = Path(exp.dataset["raw_root"]) / "pose.npz"
        self.omit_hash = exp.dataset.get("omit_hash", False)

    def samples(self, split, selected):
        return ["sample"]

    def source_hashes(self, sample):
        return {"pose": None if self.omit_hash else sha(self.path)}

    def read(self, sample):
        with np.load(self.path) as data:
            return Clip(sample, 10, np.arange(20), np.array([12, 42]), data["xy"],
                        None, None, None, self.source_hashes(sample),
                        data.get("observed"), data.get("occupied"))


class InputProtocol(unittest.TestCase):
    # Optional persistent run directory for the independent acceptance receipt.
    output: Path | None = None

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        if self.output is not None:
            self.root = self.output / self._testMethodName
            self.root.mkdir()
        self.receipts = {}
        plugin = self.root / "fixture-1.dist-info"
        plugin.mkdir()
        (plugin / "METADATA").write_text("Metadata-Version: 2.1\nName: fixture\nVersion: 1\n")
        (plugin / "entry_points.txt").write_text(
            "[atsr.readers]\nrecorded = tests.test_injection_protocol:RecordedReader\n")
        self.source = self.root / "original"
        self.source.mkdir()
        self.env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [self.root, ROOT]))}

    def run_case(self, tag, *, paired=False, unit="torso_lengths", percent=5, gap=None,
                 source=None, failure=None, min_scale=None, dataset_id=None, weights=None, split_stream=None, omit_hash=False):
        path = create(self.root / tag, ROOT, "sample", "dev")
        dataset = dict(adapter="recorded", raw_root=str(source or self.source),
                       units="pixels", layout="COCO17", frame_offsets=[-10, 10],
                       fields=["human_xy", "observed", "occupied", "frame_ids", "person_ids"])
        if omit_hash:
            dataset["omit_hash"] = True
        if dataset_id:
            dataset["id"] = dataset_id
        (path.parent / "dataset.yaml").write_text(yaml.safe_dump(dataset))
        spec = yaml.safe_load(path.read_text())
        ops = {"missing": gap} if gap else {}
        spec.update(dataset="dataset.yaml", methods=["input"], model_controls={}, recognizers=[],
                    metrics=["coordinates"])
        if paired:
            rule = dict(unit=unit, seed=91, percent=percent)
            if weights is not None:
                rule.update(sampling="weighted", weights=weights)
            if split_stream is not None:
                rule["split_stream"] = split_stream
            if min_scale is not None:
                rule["min_scale_px"] = min_scale
            spec["pair_groups"] = {"pair": rule}
            spec["conditions"] = [dict(id="control", pair_group="pair", draw=2, magnitude=1),
                                  dict(id="case", pair_group="pair", draw=2, magnitude=2, operations=ops)]
        else:
            ops["offset"] = {"percent": percent, unit: 2}
            if weights is not None:
                ops["offset"].update(sampling="weighted", weights=weights)
            spec["conditions"] = [dict(id="case", seed=91, operations=ops)]
        path.write_text(yaml.safe_dump(spec))
        result = subprocess.run([str(Path(sys.executable).parent / "atsr-inputs"), "--experiment", str(path)],
                                cwd=path.parent, env=self.env, capture_output=True, text=True)
        inputs = path.parent / "workdir/inputs"
        receipt = dict(conditions=spec["conditions"], pair_groups=spec.get("pair_groups", {}),
                       seed_source=dataset.get("id", "anonymous"), exit_code=result.returncode)
        self.receipts[tag] = receipt
        if failure:
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stderr, failure)
            self.assertEqual(list(inputs.rglob("*.npz")), [])
            self.assertEqual(list(inputs.rglob("manifest.json")), [])
            self.assertEqual(list((inputs / ".prepared").glob("*.json")), [])
            receipt.update(error=result.stderr.splitlines()[-1], published_versions=0)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        folder = next(inputs.glob("case-*"))
        with np.load(folder / "sample.npz") as obs, np.load(folder / "evaluation_only/sample.npz") as truth:
            record = read(folder / "manifest.json")["files"]["sample"]
            off = truth["offset"]
            lengths = np.linalg.norm((obs["xy"] - truth["reference"])[off], axis=-1)
            receipt.update(occupancy=obs["occupied"].tolist(), observations=int(obs["observed"].sum()),
                           offsets_per_slot=off.sum(axis=(0, 2)).tolist(), missing=int(truth["missing"].sum()),
                           displacement_px_range=[float(lengths.min()), float(lengths.max())] if lengths.size else [],
                           injection=record.get("injection"), sources=record["sources"],
                           arrays_sha256={key: bits(arr) for key, arr in
                                          [("xy", obs["xy"]), *[(k, truth[k]) for k in ("missing", "offset", "direction")]]})
            return dict(obs), dict(truth), record

    def tearDown(self):
        if self.output is not None:
            save(self.root / "cases.json", self.receipts)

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
        self.run_case("both-problems", paired=True, unit="torso_lengths", percent=3, gap=gap,
                      failure="sample/case.*draw 2.*slot.*0.*last observation")
        np.savez(self.source / "pose.npz", xy=xy, occupied=np.array([True, False]))
        obs, truth, _ = self.run_case("explicit", unit="pixels", percent=0, gap=gap)
        self.assertEqual(int(truth["missing"].sum()), 1)
        np.testing.assert_array_equal(obs["occupied"], [True, False])
        repaired = repair_window(obs["xy"], observed=obs["observed"], occupied=obs["occupied"])
        np.testing.assert_array_equal(repaired.pad.explicit_missing.sum(axis=(0, 2)), [340, 0])
        np.testing.assert_array_equal(repaired.M_remain.sum(axis=(0, 2)), [340, 0])
        self.assertTrue(repaired.pad.reject)
        self.receipts["explicit"].update(pad_reject_code=int(repaired.pad.reject),
            explicit_missing=repaired.pad.explicit_missing.sum(axis=(0, 2)).tolist(),
            remaining_missing=repaired.M_remain.sum(axis=(0, 2)).tolist())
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

    def test_zero_weight_joints_are_outside_the_available_position_count(self):
        xy = np.zeros((20, 2, 17, 2))
        xy[:, 0] = 10
        np.savez(self.source / "pose.npz", xy=xy)
        for paired in (True, False):
            _, truth, row = self.run_case(str(paired), paired=paired, unit="pixels", percent=1,
                                          weights=[1] + [0] * 16)
            self.assertEqual(row["injection"]["target_denominator"], 272)
            self.assertEqual(row["injection"]["available_positions_per_slot"], [16, 0])
            self.assertEqual(row["injection"]["available_positions"], 16)
            self.assertEqual(int(truth["offset"].sum()), 3)

    def test_anonymous_split_stream_still_depends_on_source(self):
        xy = np.full((20, 2, 17, 2), 25.)
        offsets = []
        for i in (0, 1):
            xy[0, 0, 0] += i
            np.savez(self.source / "pose.npz", xy=xy)
            _, truth, _ = self.run_case(str(i), paired=True, unit="pixels", split_stream=1)
            offsets.append(truth["offset"])
        self.assertFalse(np.array_equal(*offsets))


    def test_failed_reprepare_retires_the_binding_and_keeps_the_archive(self):
        xy = np.zeros((20, 2, 17, 2))
        xy[0, 0, [0, 2]] = 100
        pose = self.source / "pose.npz"
        np.savez(pose, xy=xy)
        self.run_case("retry", unit="pixels", percent=0, dataset_id="two-joints",
                      gap=dict(mode="point", percent=50))
        path = self.root / "retry/experiment.yaml"
        inputs = path.parent / "workdir/inputs"
        archive, = inputs.glob("case-*/manifest.json")
        before = sha(archive)
        xy[0, 0, 2] = 0
        np.savez(pose, xy=xy)
        result = subprocess.run([str(Path(sys.executable).parent / "atsr-inputs"), "--experiment", str(path)],
                                env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("last observation", result.stderr)
        self.assertFalse(list((inputs / ".prepared").glob("*.json")))
        self.assertEqual(sha(archive), before)
        self.receipts["retry"].update(retry_error=result.stderr.splitlines()[-1],
                                      active_bindings_after_rejection=0, archived_manifest_sha256=before)

    def test_empty_source_digests_cannot_publish_an_anonymous_input(self):
        xy = np.full((20, 2, 17, 2), 100.)
        np.savez(self.source / "pose.npz", xy=xy)
        self.run_case("missing-hash", unit="pixels", omit_hash=True, failure="sample.*source hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    InputProtocol.output = out
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InputProtocol)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    save(out / "synthetic.json", {p.parent.name: read(p) for p in sorted(out.glob("*/cases.json"))})
