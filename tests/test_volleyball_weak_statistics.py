"""合成姿态测试。无需原始数据、活动标签或识别模型。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from utils.experiment.volleyball_weak.statistics import aggregate, summarize_clip


def clip(frames=20, slots=1, length=5):
    pose = np.zeros((frames, 12, 17, 3))
    pose[:, :slots] = [10, 10, 0.5]
    pose[:, :slots, 11:13, 1] += length
    ids = np.full((frames, 12), -1)
    ids[:, :slots] = np.arange(slots)
    return pose, ids, np.zeros(frames, bool)


class WeakStatisticsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_occupancy_and_scale_do_not_use_visibility(self):
        pose, ids, ambiguous = clip()
        pose[5, 0, 0, :2] = 0
        pose[12, 0] = 0
        ids[12, 0] = -1
        pose[7, 0, 2] = [0, 5, 0]
        row = summarize_clip(pose, ids, ambiguous)
        json.dumps(row, allow_nan=False)
        self.assertEqual(row["slots_empty"], 11)
        self.assertEqual(row["slots_full"], 0)
        self.assertEqual(row["native"], 18)
        self.assertEqual(row["observed"], 20 * 17 - 18)
        self.assertEqual(row["blank_frames_in_occupied_slots"], 1)
        self.assertEqual(row["native_in_partial_slot_frames"], 1)
        self.assertEqual(row["zero_visibility_observed"], 1)
        self.assertEqual(row["scale_measured_frames"], 19)
        self.assertEqual(row["centers_h"], 16 * 17 - 18)
        self.assertEqual(row["centers_e"], row["centers_h"])
        self.assertEqual(row["centers_d"], 16 * 17 - 3 * 18)
        self.assertEqual(row["observed_adjacent_pairs"], 19 * 17 - 2 * 18)
        self.assertEqual(row["reliable_adjacent_pairs"], 17)

    def test_track_changes_do_not_gate_centers(self):
        for frames in (20, 41):
            pose, ids, ambiguous = clip(frames, length=4)
            ids[10:, 0] = 92
            ambiguous[5] = True
            row = summarize_clip(pose, ids, ambiguous)
            self.assertEqual(row["changed_id_pairs"], 1)
            self.assertEqual(row["reliable_adjacent_pairs"], frames - 3)
            self.assertEqual(row["three_changed"], 2 * 17)
            self.assertEqual(row["three_unclear"], 3 * 17)
            self.assertEqual(row["three_same"], (frames - 4 - 5) * 17)
            self.assertEqual(row["centers_d"], (frames - 4) * 17)
            self.assertEqual(row["zero_deviation"], row["centers_d"])
            self.assertEqual(row["scale_below5_positive"], 1)
            self.assertEqual(row["centers_e"], 0)

    def test_one_pass_pooled_distribution_and_joint_rates(self):
        # 只改横坐标，同一帧所有关节的 x 相同，故肩髋尺度保持 5。
        rng = np.random.default_rng(42)
        reference, groups, joints = [], [], []

        def samples():
            for i in range(36):  # 总中心数跨越一次暂存读取块边界。
                pose, ids, ambiguous = clip(41, slots=12)
                pose[..., 0] += rng.uniform(1, i + 2, (41, 12, 1))
                if i % 2:
                    pose[:, :, 0] = 0
                ids[22:, :] += 101
                ambiguous[10] = True
                # 独立按一阶差分之差复算，全局保留中心 2 至 38。
                d = np.abs(np.diff(pose[..., 0], n=2, axis=0)[1:-1]) / 10
                t, m, j = np.nonzero(pose[2:-2, ..., 0])
                reference.append(d[t, m, j])
                groups.append(
                    np.select(
                        [np.isin(t + 2, [21, 22]), np.isin(t + 2, [9, 10, 11])],
                        [1, 2],
                        0,
                    )
                )
                joints.append(j)
                yield f"s{i}", pose, ids, ambiguous

        out = self.root / "train"
        result = aggregate(samples(), out)
        self.assertEqual(result, json.loads((out / "summary.json").read_text()))
        self.assertIsNone(result["selected_quantile"])
        self.assertEqual(result["clips"], 36)
        self.assertEqual(result["frames_per_clip"], 41)
        self.assertEqual(result["scale_px"]["p50"], 5)
        all_d, group, joint = map(np.concatenate, (reference, groups, joints))
        self.assertEqual(result["D"]["n"], len(all_d))
        self.assertAlmostEqual(result["D"]["p50"], np.median(all_d))
        self.assertEqual(len(result["identity_diagnostic"]), 3)
        for g, r in enumerate(result["identity_diagnostic"]):
            self.assertAlmostEqual(r["p50"], np.median(all_d[group == g]))
        with (out / "clip_summary.csv").open() as stream:
            clips = list(csv.DictReader(stream))
        self.assertEqual(len(clips), 36)
        with (out / "joint_weights.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 6 * 17)
        self.assertEqual(len(result["tail_quantiles"]), 6)
        for q, row in zip(
            [99, 99.5, 99.8, 99.9, 99.95, 99.99], result["tail_quantiles"]
        ):
            limit = np.percentile(all_d, q)
            self.assertAlmostEqual(row["threshold_D"], limit)
            hits = all_d > limit
            self.assertEqual(row["above"], int(hits.sum()))
            self.assertEqual(row["above"], sum(int(c[row["quantile"]]) for c in clips))
            for g, name in enumerate(("same", "changed", "unclear")):
                self.assertEqual(row[name], int((hits & (group == g)).sum()))
            freq = np.bincount(joint[hits], minlength=17) / np.bincount(joint)
            np.testing.assert_allclose(row["weights"], freq / freq.sum())

    def test_empty_centers_ties_and_incomplete_denominators(self):
        for i, reason in enumerate(
            ("no_centers", "no_exceedance", "missing_denominator")
        ):
            pose, ids, amb = clip(length=0 if i == 0 else 10)
            if i == 2:
                pose[:, 0, 0] = 0
                pose[3, 0, 2, 0] += 5
            result = aggregate([("s", pose, ids, amb)], self.root / str(i))
            self.assertEqual(result["counts"]["scale_unavailable"], int(i == 0))
            self.assertIsNone(result["identity_diagnostic"][1]["p50"])
            for row in result["tail_quantiles"]:
                self.assertIsNone(row["weights"])
                self.assertEqual(row["reason"], reason)
                if i == 0:
                    self.assertIsNone(row["threshold_D"])
                if i == 1:
                    self.assertEqual(row["threshold_D"], 0.0)
                    self.assertEqual(row["above"], 0)

    def test_invalid_data_or_roster_fails_without_publishing_summary(self):
        pose, ids, amb = clip()
        pose[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            summarize_clip(pose, ids, amb)
        for i, samples in enumerate(
            ([], [("a", *clip()), ("a", *clip())], [("a", *clip()), ("b", *clip(41))])
        ):
            dest = self.root / str(i)
            with self.assertRaises(ValueError):
                aggregate(samples, dest)
            self.assertFalse((dest / "summary.json").exists())
            self.assertEqual(list(dest.iterdir()), [])
        with self.assertRaises(FileExistsError):
            aggregate([("a", *clip())], self.root)
