from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from tests.fixture_reader import Reader
from utils.experiment.config import Experiment
from utils.experiment.inputs.build import prepare, prepared_versions, resolve_prepared_samples
from utils.experiment.new_experiment import create
from utils.readers.anatomy import COCO
from utils.readers.volleyball import Volleyball

ROOT = Path(__file__).resolve().parents[1]


class ReaderContractTests(unittest.TestCase):
    def test_shipped_clip_ids_match_registered_pose_inventory(self):
        import json
        from importlib.resources import files

        inventory = json.loads((ROOT / "docs/migration/volleyball-sha256.json").read_bytes())
        expected = {(int(p.parent.name), int(p.stem)) for key in inventory
                    if key.startswith("joints/") for p in [Path(key)]}
        catalog = json.loads(files("utils.readers").joinpath("volleyball_clips.json").read_bytes())
        actual = [(int(video), clip) for video, clips in catalog.items() for clip in clips]
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(set(actual), expected)

    def test_whole_split_reports_missing_but_selected_complete_clip_is_usable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = dict(
                raw_root=".", fields=["human_xy"], splits={"dev": [3]}, clip_roster={"3": [9, 4]},
                pose_file="{video}-{clip}.pickle"
            )
            (root / "3-9.pickle").touch()
            reader = Volleyball(SimpleNamespace(root=root, dataset=cfg, models=[]))
            with self.assertRaisesRegex(FileNotFoundError, r"expected 2.*3-4.*3-4.pickle"):
                reader.samples("dev", None)
            self.assertEqual(reader.samples("dev", ["3-9"]), ["3-9"])
            with self.assertRaisesRegex(ValueError, "3-8"):
                reader.samples("dev", ["3-8"])

    def test_numeric_and_quoted_video_ids_select_the_same_clips(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for clip in (100, 200):
                (root / f"3-{clip}.pickle").touch()
            for roster in ('{3: [200, 100]}', '{"3": [200, 100]}', '{3: [100], "3": [200]}'):
                with self.subTest(roster=roster):
                    cfg = dict(raw_root=".", fields=["human_xy"], splits={"dev": [3]},
                               pose_file="{video}-{clip}.pickle", clip_roster=yaml.safe_load(roster))
                    reader = Volleyball(SimpleNamespace(root=root, dataset=cfg, models=[]))
                    self.assertEqual(reader.samples("dev", None), ["3-100", "3-200"])
                    self.assertEqual(reader.samples("dev", ["3-200", "3-100"]), ["3-200", "3-100"])

    def test_prepare_two_versions_in_identical_split_order(self):
        import contextlib
        import io
        import pickle

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            path = create(base / "experiment", ROOT, None, "official_train")
            cfg = yaml.safe_load((ROOT / "config/datasets/volleyball_group.yaml").read_bytes())
            cfg.update(
                raw_root=str(base),
                splits={"official_train": [3]},
                clip_roster={3: [100, 200], "3": [200, 300]},
                fields=["human_xy", "observed", "occupied", "frame_ids", "person_ids"],
            )
            (path.parent / "dataset.yaml").write_text(yaml.safe_dump(cfg))
            (base / "joints/3").mkdir(parents=True)
            for anchor in (100, 200, 300):
                joints = {t: np.ones((1, 17, 3)) for t in range(anchor - 10, anchor + 10)}
                (base / f"joints/3/{anchor}.pickle").write_bytes(pickle.dumps(joints))
            spec = yaml.safe_load(path.read_bytes())
            spec.update(dataset="dataset.yaml", recognizers=[], metrics=["coordinates"])
            spec["conditions"].append(
                dict(id="gap", seed=42, operations={"missing": {"mode": "point", "percent": 5}})
            )
            path.write_text(yaml.safe_dump(spec))
            with contextlib.redirect_stdout(io.StringIO()) as log, self.assertWarnsRegex(UserWarning, "3-200"):
                prepare(Experiment.read(path))
            self.assertIn("3 samples", log.getvalue())
            with self.assertWarnsRegex(UserWarning, "3-200"):
                reloaded = Experiment.read(path)
                resolve_prepared_samples(reloaded)
                versions = prepared_versions(reloaded)
            self.assertEqual(set(versions), {"original", "gap"})
            for _, record in versions.values():
                self.assertEqual(record["request"]["samples"], ["3-100", "3-200", "3-300"])
                self.assertEqual(set(record["files"]), {"3-100", "3-200", "3-300"})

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

    def test_integer_pixel_torso_preserves_geometry(self):
        from utils.experiment.inputs.build import perturb

        xy = np.full((20, 1, 17, 2), 50, dtype=np.uint8)
        xy[:, :, [5, 6], 1] = 200
        changed, _, offset = perturb(xy, {"offset": {"torso_lengths": 1, "percent": 5}}, 123)
        self.assertTrue(offset.any())
        np.testing.assert_allclose(np.linalg.norm(changed[offset] - xy[offset], axis=-1), 150)

    def test_pixel_metrics_reject_unconverted_coordinates(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("utils.experiment.config.reader_type", return_value=Reader),
        ):
            path = create(Path(temp) / "trial", ROOT, None, "dev")
            spec = yaml.safe_load(path.read_bytes())
            spec.update(recognizers=[], methods=["input"], metrics=["coordinates"], dataset="dataset.yaml")
            path.write_text(yaml.safe_dump(spec))
            (path.parent / "dataset.yaml").write_text(
                yaml.safe_dump(
                    dict(
                        adapter="fixture",
                        layout="COCO17",
                        units="meters",
                        frame_offsets=[-10, 10],
                        fields=["human_xy", "observed", "occupied", "person_ids", "frame_ids"],
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "pixel"):
                Experiment.read(path)

    def test_missing_model_assets_name_models_and_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "3-9.pickle").touch()
            reader = Volleyball(
                SimpleNamespace(
                    root=root,
                    dataset=dict(
                        raw_root=".",
                        splits={"dev": [3]},
                        clip_roster={"3": [9]},
                        fields=["boxes", "ball_xy"],
                        boxes_file="boxes.pkl",
                        pose_file="{video}-{clip}.pickle",
                        ball_file="{video}-{clip}.txt",
                    ),
                    models=[
                        dict(id="composer_original", requires=["boxes", "ball_xy"]),
                        dict(id="mpgcn_epoch50", requires=["ball_xy"]),
                    ],
                )
            )
            with self.assertRaises(FileNotFoundError) as caught:
                reader.samples("dev", ["3-9"])
            for item in ("3-9", "boxes", "ball_xy", "mpgcn_epoch50", "composer_original"):
                self.assertIn(item, str(caught.exception))

    def test_replay_rejects_another_version_with_the_same_file_hash(self):
        from utils.experiment.inputs.replay import replay_clip
        from utils.io import bits, sha

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            exp = SimpleNamespace(directory=root, dataset={"adapter": "fixture"}, spec={"split": "dev"})
            clip = Reader(exp).read("clip_A")
            path = root / "archive.npz"
            np.savez(
                path,
                sample=clip.name,
                version="P5",
                split="dev",
                adapter="fixture",
                reference_sha256=bits(clip.xy),
            )
            cond = dict(id="P6", replay={clip.name: {"path": path.name, "sha256": sha(path)}})
            with self.assertRaisesRegex(ValueError, "identity.*clip_A/P6"):
                replay_clip(exp, cond, clip, clip.observed)
