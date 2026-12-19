"""通过输入准备入口核验独立登记的小型原包。"""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import pickle
import unittest

import numpy as np
import yaml

from utils.experiment.inputs.build import main
from utils.io import read, save, sha

ROOT = Path(__file__).resolve().parents[1]


class RawFixture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "source"
        self.cfg: dict = dict(
            schema="atsr.experiment.v2",
            project_root=str(ROOT),
            dataset=str(ROOT / "config/datasets/volleyball_group.yaml"),
            p0=dict(
                mode="Verify", artifacts=str(self.root / "shared"), splits=["train"], fixture="sources.json"
            ),
        )
        self.sources: dict = dict(
            version="toy-v1", reader="volleyball-raw-v1", raw_root="source", roster={"train": ["1-100"]}
        )
        self.pose = np.zeros((20, 12, 17, 3))
        self.pose[..., 2] = np.arange(17)
        self.pose[:, :4, :, :2] = [10, 20]
        self.pose[:, :4, 11:13, 1] += np.array([5, 4, 10, 0])[:, None]
        self.pose[7, 1, 10, :2] = 0
        self.pose[:, 2, 10, :2] = 0
        self.ball: list = [[200 + r, 100] for r in range(41)]
        self.ball[17] = [0, 0]
        self.write_clip()

    def write_clip(self, anchor=100, skip=None):
        frames = {anchor - 10 + t: frame for t, frame in enumerate(self.pose) if t != skip}
        for name, data in [
            (f"joints/1/{anchor}.pickle", pickle.dumps(frames)),
            (
                f"volleyball_ball_annotation/1/{anchor}.txt",
                "".join(f"{x} {y}\n" for x, y in self.ball).encode(),
            ),
        ]:
            path = self.raw / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        self.labels = self.raw / "videos/1/annotations.txt"
        self.labels.parent.mkdir(exist_ok=True, parents=True)
        with self.labels.open("a") as stream:
            stream.write(f"{anchor}.jpg l-pass\n")


class RawAudit(RawFixture):
    def audit(self, blocked=False, register=True):
        if register:
            self.sources["hashes"] = {
                str(p.relative_to(self.raw)): sha(p) for p in self.raw.rglob("*") if p.is_file()
            }
            save(self.root / "sources.json", self.sources)
        config = self.root / "experiment.yaml"
        config.write_text(yaml.safe_dump(self.cfg))
        with redirect_stdout(StringIO()) as out:
            args = ["--experiment", str(config), "--audit-raw"]
            if blocked:
                with self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
            else:
                main(args)
        ref = read(out.getvalue().strip())
        self.assertEqual(ref["sha256"], sha(ref["artifact"]))
        return read(ref["artifact"])

    def test_joint_example(self):
        result = self.audit()
        self.assertFalse(result["formal"])
        (record,) = result["records"]
        self.assertEqual(record["frames"], list(range(90, 110)))
        self.assertEqual(record["slots"], [340, 339, 320, 340] + [0] * 8)
        self.assertEqual(record["native"], 21)
        self.assertEqual(record["trajectories"], [1, 1, 66])
        self.assertEqual(record["missing_ball"], [7])
        self.assertEqual(record["ball"][10], [220, 100])
        self.assertEqual(record["alignment"], {"human": True, "ball": True})
        self.assertEqual(record["label_key"], "1-100")

    def test_corrupt_fields_reported_by_position_and_role_without_losing_next_sample(self):
        self.sources["roster"]["train"].append("1-200")
        self.write_clip(200)
        self.pose[2, 0, 0, :2] = [np.nan, np.inf]
        self.pose[2, 9, 1, 1] = np.nan
        self.pose[3, 3, 5, 2] = np.nan
        self.pose[3, 2, 5, 2] = 6
        self.ball[0] = ["bad", 0]
        self.ball[21] = ["nan", "inf"]
        self.labels.unlink()
        self.write_clip()
        with self.labels.open("a") as stream:
            stream.write("200.jpg r_set\n")
        first, second = self.audit(True)["records"]
        self.assertEqual((first["F"], first["empty_F"], first["native"]), (1, 1, 21))
        self.assertEqual(first["errors"]["human"][0]["components"], ["x", "y"])
        self.assertEqual(first["errors"]["human"][0]["frame"], 92)
        self.assertEqual(len(first["errors"]["type"]), 2)
        self.assertEqual([e["row"] for e in first["errors"]["ball"]], [0, 21])
        self.assertTrue(second["ready"]["paired"])

    def test_frame_and_slot_recovery_requires_unique_evidence(self):
        self.labels.unlink()
        self.pose[4, 6] = 0
        self.pose = np.delete(self.pose, 6, axis=1)
        self.ball.pop()
        self.write_clip(skip=2)
        (r,) = self.audit(True)["records"]
        self.assertIn("frames", r["errors"])
        self.assertIn("slots", r["errors"])
        self.assertIn("ball", r["errors"])
        self.labels.unlink()
        self.ball.append([240, 100])
        self.write_clip()
        self.assertIn("slots", self.audit(True)["records"][0]["errors"])
        self.sources["slot_ids"] = {"1-100": {str(f): [*range(6), *range(7, 12)] for f in range(90, 110)}}
        (r,) = self.audit()["records"]
        self.assertEqual(len(r["restored"]), 20)
        self.assertEqual(r["slots"][6], 0)
        self.assertEqual(r["alignment"], {"human": True, "ball": True})
        self.sources["slot_ids"]["1-100"]["90"][0] = 1
        self.assertIn("slots", self.audit(True)["records"][0]["errors"])
        self.pose = self.pose[:, :1]
        self.labels.unlink()
        self.write_clip()
        self.assertIn("slots", self.audit(True)["records"][0]["errors"])

    def test_observations_masks_zero_rows_and_zero_ball(self):
        self.pose[0, 0, :2, :2] = [[-3, 150], [0, 150]]
        self.pose[:, 6] = 0
        self.ball[10:30] = [[0, 0]] * 20
        self.labels.unlink()
        self.write_clip()
        mask = (self.pose[..., :2] != 0).any(-1)
        mask[0, 0, 3] = False
        self.sources["observed"] = {"1-100": mask.tolist()}
        (r,) = self.audit()["records"]
        self.assertEqual(r["observed"], 1338)
        self.assertEqual(r["native"], 22)
        self.assertEqual(r["missing_ball"], list(range(20)))
        mask[7, 1, 10] = True
        self.sources["observed"]["1-100"] = mask.tolist()
        self.assertIn("mask", self.audit(True)["records"][0]["errors"])
        del self.sources["observed"]
        self.pose[:] = 0
        self.ball = [[0, 0]] * 41
        self.labels.unlink()
        self.write_clip()
        (r,) = self.audit()["records"]
        self.assertEqual(r["observed"], 0)
        self.assertIsNone(r["native_rate"])
        self.assertEqual(r["missing_ball"], list(range(20)))

    def test_branch_integrity_restoration_and_duplicate_label(self):
        self.write_clip(200)
        self.sources["roster"]["train"].append("1-200")
        initial = self.audit()
        path = self.raw / "volleyball_ball_annotation/1/100.txt"
        original = path.read_bytes()
        path.unlink()
        r = self.audit(True, register=False)
        self.assertTrue(r["status"]["train"]["human"])
        self.assertFalse(r["status"]["train"]["ball"])
        self.assertEqual(r["records"][0]["sources"]["ball"]["status"], "missing")
        self.assertTrue(r["records"][1]["ready"]["paired"])
        path.write_bytes(b"".join(reversed(original.splitlines(keepends=True))))
        self.assertEqual(self.audit(True, False)["records"][0]["sources"]["ball"]["status"], "changed")
        path.write_bytes(original)
        self.assertEqual(initial, self.audit(register=False))
        self.labels.write_text("100.jpg l-pass\n100.jpg l-pass\n")
        r = self.audit(True)
        self.assertEqual(r["issues"]["train"]["labels"], {"duplicate": ["1-100"], "missing": ["1-200"]})
        self.assertFalse(r["status"]["train"]["paired"])
        self.assertTrue(r["status"]["train"]["human"])

    def test_duplicate_and_overlap_block_affected_splits_before_merge(self):
        self.write_clip(200)
        self.sources["roster"] = {"train": ["1-100", "1-100"], "validation": ["1-200"]}
        r = self.audit(True)
        self.assertEqual(r["issues"]["train"]["cross_video"], [1])
        self.assertEqual(r["issues"]["train"]["duplicate"], ["1-100"])
        self.assertFalse(r["status"]["train"]["human"])
        self.assertEqual(len(r["records"]), 1)

    def test_unparseable_coordinate_does_not_hide_other_bad_fields(self):
        self.pose = self.pose.astype(object)
        self.pose[9, 1, 3, 0] = "oops"
        self.pose[2, 5, 1, 2] = None
        self.labels.unlink()
        self.write_clip()
        (r,) = self.audit(True)["records"]
        self.assertEqual(r["errors"]["human"][0]["components"], ["x"])
        self.assertEqual(r["errors"]["type"][0]["frame"], 92)
        self.assertEqual(r["F"], 1)

    def test_only_differenced_ball_components_using_absent_frame_excluded(self):
        from utils.experiment.scoring.ball import ball_dependency_mask

        (r,) = self.audit()["records"]
        invalid = ball_dependency_mask(r["missing_ball"])
        self.assertEqual(invalid.shape, (4, 4, 20, 216, 1))
        self.assertFalse(invalid[..., :17, :].any())
        self.assertTrue(invalid[0, :, 7, 17::18].all())
        self.assertTrue(invalid[2, :, 7, 17::18].all())
        self.assertEqual(np.flatnonzero(invalid[1, 0, :, 17, 0]).tolist(), [6, 7])
        self.assertEqual(np.flatnonzero(invalid[3, 3, :, 17, 0]).tolist(), [5, 7])
        self.assertFalse(ball_dependency_mask([19])[1, :, 18:].any())

    def test_failed_pose_parse_and_independent_label_status_are_not_published(self):
        (self.raw / "joints/1/100.pickle").write_bytes(b"broken")
        self.write_clip(200)
        self.sources["roster"]["train"].append("1-200")
        self.labels.write_text("100.jpg l-pass\n200.jpg bad-label\n")
        result = self.audit(True)
        self.assertEqual(result["records"][0]["sources"]["human"]["status"], "failed")
        self.assertTrue(result["status"]["train"]["ball"])
        self.assertFalse(result["records"][1]["ready"]["paired"])
        self.assertFalse(result["status"]["train"]["labels"])
        self.assertIn("label_rows", result["issues"]["train"])

    def test_debug_is_separate_and_formal_is_not_available(self):
        self.cfg["p0"]["mode"] = "Debug"
        r = self.audit()
        self.assertEqual(r["coverage"]["train"]["clips"], 1)
        self.assertEqual(r["mode"], "Debug")
        self.assertFalse(r["formal"])
        self.cfg["p0"]["mode"] = "Formal"
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.audit()
        self.assertIn("Formal", err.getvalue())

    def test_equal_size_wrong_members_and_anonymous_extra_video(self):
        self.write_clip(200)
        self.sources["roster"]["train"].append("1-200")
        folder = self.raw / "joints/1"
        (folder / "200.pickle").rename(folder / "201.pickle")
        (self.raw / "joints/70").mkdir()
        (self.raw / "joints/70/111.pickle").touch()
        r = self.audit(True)
        self.assertEqual(r["issues"]["train"]["human"], {"missing": ["1-200"], "extra": ["1-201"]})
        self.assertEqual(r["unassigned"]["human"], ["70-111"])
        self.assertTrue(r["status"]["train"]["ball"])

    def test_reject_incompatible_dataset_and_protocol_overrides_before_scanning(self):
        default = yaml.safe_load(Path(self.cfg["dataset"]).read_bytes())
        config = self.root / "modified.yaml"
        self.cfg["dataset"] = str(config)
        for key, value in [
            ("observation_policy", "unknown"),
            ("units", "metres"),
            ("task", "other"),
            ("classes", list(reversed(default["classes"]))),
            ("fields", ["human_xy"]),
            ("clip_roster", {1: [100, 100]}),
            ("splits", {"official_train": [1]}),
            ("occupancy_policy", "unknown"),
            ("frame_offsets", [-9, 11]),
        ]:
            with self.subTest(key=key), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                config.write_text(yaml.safe_dump({**default, key: value}))
                self.audit()
        config.write_text(yaml.safe_dump(default))
        self.cfg["p0"]["unspecified_key"] = 1
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.audit()
        self.assertIn("unspecified_key", err.getvalue())
        self.assertFalse((self.root / "shared").exists())

    def test_bad_list_component_located_even_if_another_frame_is_missing(self):
        pose = self.raw / "joints/1/100.pickle"
        raw = {t: f.tolist() for t, f in enumerate(self.pose, 90)}
        raw[94][7][10][0] = "oops"
        for partial in [False, True]:
            if partial:
                del raw[108]
            pose.write_bytes(pickle.dumps(raw))
            (r,) = self.audit(True)["records"]
            self.assertEqual(
                r["errors"]["human"], [{"frame": 94, "slot": 7, "joint": 10, "components": ["x"]}]
            )
            self.assertNotIn("type", r["errors"])
            self.assertEqual(r["complete"], not partial)
            if partial:
                self.assertIn("frames", r["errors"])
                self.assertNotIn("observed", r)

    def test_same_second_receipts_are_distinct_and_artifact_is_shared(self):
        from unittest.mock import patch

        with patch("utils.experiment.inputs.research.now", return_value="2026-12-19T12:00:00+08:00"):
            self.assertEqual(self.audit(), self.audit())
        refs = list((self.root / "workdir/inputs/raw").glob("*.json"))
        self.assertEqual(len(refs), 2)
        self.assertEqual(read(refs[0])["artifact"], read(refs[1])["artifact"])

    def test_conflicting_shoulder_order_blocked_but_explicit_coco_valid(self):
        from utils.readers.anatomy import COCO

        cfg = yaml.safe_load(Path(self.cfg["dataset"]).read_bytes())
        dataset = self.root / "layout.yaml"
        self.cfg["dataset"] = str(dataset)
        joints = list(COCO)
        dataset.write_text(yaml.safe_dump(dict(cfg, joint_names=joints)))
        self.assertTrue(self.audit()["ok"])
        joints[5], joints[6] = joints[6], joints[5]
        dataset.write_text(yaml.safe_dump(dict(cfg, joint_names=joints)))
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.audit()
        self.assertIn("joint_names", err.getvalue())
