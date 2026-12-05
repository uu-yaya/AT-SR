from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from tests.fixture_reader import Reader
from utils.experiment.config import Experiment
from utils.experiment.inputs.build import prepare
from utils.experiment.new_experiment import create
from utils.readers.anatomy import COCO
from utils.readers.volleyball import Volleyball

ROOT = Path(__file__).resolve().parents[1]


class ReaderContractTests(unittest.TestCase):
    def test_whole_split_reports_missing_but_selected_complete_clip_is_usable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "videos/3").mkdir(parents=True)
            (root / "videos/3/annotations.txt").write_text("9.jpg right\n4.jpg left\n")
            cfg = dict(
                raw_root=".", fields=["human_xy"], splits={"dev": [3]}, pose_file="{video}-{clip}.pickle"
            )
            (root / "3-9.pickle").touch()
            reader = Volleyball(SimpleNamespace(root=root, dataset=cfg, models=[]))
            with self.assertRaisesRegex(FileNotFoundError, r"expected 2.*3-4.*3-4.pickle"):
                reader.samples("dev", None)
            self.assertEqual(reader.samples("dev", ["3-9"]), ["3-9"])
            with self.assertRaisesRegex(ValueError, "3-8"):
                reader.samples("dev", ["3-8"])

    def test_prepare_two_versions_in_identical_split_order(self):
        import contextlib
        import io
        import json
        import pickle

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            path = create(base / "experiment", ROOT, None, "official_train")
            cfg = yaml.safe_load((ROOT / "config/datasets/volleyball_group.yaml").read_bytes())
            cfg.update(
                raw_root=str(base),
                splits={"official_train": [3]},
                fields=["human_xy", "observed", "occupied", "frame_ids", "person_ids"],
            )
            (path.parent / "dataset.yaml").write_text(yaml.safe_dump(cfg))
            (base / "videos/3").mkdir(parents=True)
            (base / "videos/3/annotations.txt").write_text("200.jpg a\n100.jpg b\n")
            (base / "joints/3").mkdir(parents=True)
            for anchor in (100, 200):
                joints = {t: np.ones((1, 17, 3)) for t in range(anchor - 10, anchor + 10)}
                (base / f"joints/3/{anchor}.pickle").write_bytes(pickle.dumps(joints))
            spec = yaml.safe_load(path.read_bytes())
            spec.update(dataset="dataset.yaml", recognizers=[], metrics=["coordinates"])
            spec["conditions"].append(
                dict(id="gap", seed=42, operations={"missing": {"mode": "point", "percent": 5}})
            )
            path.write_text(yaml.safe_dump(spec))
            with contextlib.redirect_stdout(io.StringIO()) as log:
                prepare(Experiment.read(path))
            self.assertIn("2 samples", log.getvalue())
            for condition in ("original", "gap"):
                (file,) = path.parent.glob(f"workdir/inputs/{condition}-*/manifest.json")
                record = json.loads(file.read_bytes())
                self.assertEqual(record["request"]["samples"], ["3-100", "3-200"])
                self.assertEqual(set(record["files"]), {"3-100", "3-200"})

    def test_anatomical_order_and_missing_mappings(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("utils.experiment.config.reader_type", return_value=Reader),
            patch("utils.experiment.inputs.build.reader_type", return_value=Reader),
        ):
            outputs = []
            for variant, names in enumerate([list(COCO), list(reversed(COCO))]):
                path = create(Path(temp) / str(variant), ROOT, None, "dev")
                spec = yaml.safe_load(path.read_bytes())
                model_refs = spec["recognizers"]
                spec.update(
                    dataset="dataset.yaml",
                    recognizers=[],
                    metrics=["coordinates"],
                    conditions=[
                        dict(
                            id="mixed",
                            seed=11,
                            operations={
                                "missing": dict(mode="part", length=3, percent=20),
                                "offset": dict(percent=7, torso_lengths=2),
                            },
                        )
                    ],
                )
                path.write_text(yaml.safe_dump(spec))
                dataset = path.parent / "dataset.yaml"
                cfg = dict(
                    adapter="fixture",
                    units="pixels",
                    frame_offsets=[-10, 10],
                    joint_names=names,
                    fields=["human_xy", "observed", "occupied", "frame_ids", "person_ids"],
                )
                dataset.write_text(yaml.safe_dump(cfg))
                prepare(Experiment.read(path))
                (folder,) = path.parent.glob("workdir/inputs/mixed-*")
                with (
                    np.load(folder / "clip_A.npz") as inp,
                    np.load(folder / "evaluation_only/clip_A.npz") as truth,
                ):
                    outputs.append((inp["xy"], truth["missing"], truth["offset"]))
            for left, right in zip(*outputs):
                np.testing.assert_array_equal(left, right)
            self.assertTrue(outputs[0][1].any() and outputs[0][2].any())
            for field, missing, diagnostic in [
                ("missing", "left_wrist", "part"),
                ("offset", "right_hip", "torso"),
            ]:
                trial = dict(
                    spec,
                    conditions=[
                        dict(
                            id="invalid",
                            seed=1,
                            operations={field: spec["conditions"][0]["operations"][field]},
                        )
                    ],
                )
                path.write_text(yaml.safe_dump(trial))
                dataset.write_text(yaml.safe_dump(dict(cfg, joint_names=[n for n in COCO if n != missing])))
                with self.assertRaisesRegex(ValueError, f"invalid.*{diagnostic}.*{missing}"):
                    prepare(Experiment.read(path))
                self.assertFalse(list(path.parent.glob("workdir/inputs/invalid-*")))
            dataset.write_text(yaml.safe_dump(cfg))
            for ref, missing in zip(model_refs, ["ball_xy", "boxes"]):
                path.write_text(yaml.safe_dump(dict(spec, recognizers=[ref])))
                with self.assertRaisesRegex(ValueError, f"{Path(ref).stem}.*{missing}"):
                    Experiment.read(path)
