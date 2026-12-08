"""通过人工标记的片段核验论文表 2-3 的检测计数。"""
import unittest

import numpy as np

from utils.experiment.scoring.detection import aggregate_detection_metrics, detection_metrics


def example():
    frames = np.arange(2, 18)
    reference = np.zeros((20, 1, 10), dtype=bool)
    reference[2] = True
    offset = np.zeros_like(reference)
    offset[2, 0, [0, 9]] = True
    can = np.zeros((16, 1, 10), dtype=bool)
    can[0, 0, :8] = True
    alarm = np.zeros_like(can)
    alarm[0, 0, [0, 1, 2]] = True
    return dict(frames=frames, detection_domain=reference.copy(), can=can, alarm=alarm,
                reference_observed=reference, offset=offset, missing=np.zeros_like(reference))


def rejected_example():
    rejected = example()
    for key in ("detection_domain", "reference_observed", "offset", "can", "alarm"):
        rejected[key][:] = False
    rejected["reference_observed"][17, 0, :4] = True
    rejected["detection_domain"][17, 0, :4] = True
    rejected["offset"][17, 0, 3] = True
    return rejected


class DetectionScoringTests(unittest.TestCase):
    def assert_metrics(self, actual, **counts):
        self.assertEqual(set(actual), set(counts))
        for name, (numerator, denominator) in counts.items():
            with self.subTest(metric=name):
                self.assertIs(type(actual[name]["numerator"]), int)
                self.assertIs(type(actual[name]["denominator"]), int)
                self.assertEqual(actual[name], dict(numerator=numerator, denominator=denominator,
                                                    value=numerator / denominator if denominator else None))

    def test_hand_counted_window(self):
        self.assert_metrics(detection_metrics(**example()),
                            cov=(8, 10), rec=(1, 2), prec=(1, 3), uar=(2, 8))

    def test_rejected_window_still_contributes_denominators_to_batch(self):
        first = example()
        rejected = rejected_example()

        self.assert_metrics(detection_metrics(**rejected),
                            cov=(0, 4), rec=(0, 1), prec=(0, 0), uar=(0, 3))
        batch = {k: np.stack([a, rejected[k]]) for k, a in first.items() if k != "frames"}
        scores = detection_metrics(**batch, frames=first["frames"])
        self.assert_metrics(scores, cov=(8, 14), rec=(1, 3), prec=(1, 3), uar=(2, 11))
        separate = [detection_metrics(**clip) for clip in (first, rejected)]
        for metric, result in scores.items():
            for field in ("numerator", "denominator"):
                self.assertEqual(result[field], sum(x[metric][field] for x in separate))

    def test_aggregate_uses_only_counts_and_matches_all_masks(self):
        first, rejected = example(), rejected_example()
        good_report = detection_metrics(**first)
        rejected_report = detection_metrics(**rejected)
        batches = [
            {name: {"numerator": row["numerator"], "denominator": row["denominator"]}
             for name, row in report.items()}
            for report in (good_report, rejected_report)
        ]
        self.assertEqual(aggregate_detection_metrics(batches[:1]), good_report)
        self.assertEqual(aggregate_detection_metrics(batches[1:]), rejected_report)

        combined = aggregate_detection_metrics(iter(batches))
        self.assert_metrics(combined, cov=(8, 14), rec=(1, 3), prec=(1, 3), uar=(2, 11))
        masks = {k: np.stack([v, rejected[k]]) for k, v in first.items() if k != "frames"}
        self.assertEqual(combined, detection_metrics(frames=first["frames"], **masks))

        regrouped = aggregate_detection_metrics([combined, rejected_report])
        masks = {k: np.stack([v, rejected[k], rejected[k]]) for k, v in first.items() if k != "frames"}
        self.assertEqual(regrouped, detection_metrics(frames=first["frames"], **masks))
        self.assertEqual(regrouped, aggregate_detection_metrics([*batches, batches[1]]))

    def test_aggregate_keeps_zero_denominators_and_missed_offsets(self):
        no_alarms = detection_metrics(**rejected_example())
        self.assert_metrics(aggregate_detection_metrics([no_alarms, no_alarms]),
                            cov=(0, 8), rec=(0, 2), prec=(0, 0), uar=(0, 6))

    def test_aggregate_preserves_integer_counts(self):
        self.assert_metrics(aggregate_detection_metrics([]), cov=(0, 0), rec=(0, 0), prec=(0, 0), uar=(0, 0))
        # 已落盘的 NumPy 整数也应按整数求和，累加不能在原 dtype 上溢出。
        count = 2 ** 62
        batch = {name: dict(numerator=np.int64(n), denominator=np.int64(d))
                 for name, (n, d) in dict(cov=(count, count), rec=(1, count),
                                          prec=(1, 1), uar=(0, 0)).items()}
        self.assert_metrics(aggregate_detection_metrics([batch, batch]),
                            cov=(2 * count, 2 * count), rec=(2, 2 * count), prec=(2, 2), uar=(0, 0))

    def test_aggregate_rejects_invalid_raw_counts(self):
        for numerator, denominator in ((True, 1), (np.timedelta64(1, "ns"), 2), (1.5, 2), (0, -1), (-1, 2), (2, 1)):
            with self.subTest(numerator=numerator, denominator=denominator):
                batch = detection_metrics(**example())
                batch["cov"] = dict(numerator=numerator, denominator=denominator)
                with self.assertRaisesRegex(ValueError, "cov"):
                    aggregate_detection_metrics([batch])

    def test_empty_denominators_are_distinct_from_zero_rates(self):
        clip = example()
        clip["offset"][:] = False
        self.assert_metrics(detection_metrics(**clip), cov=(8, 10), rec=(0, 0), prec=(0, 3), uar=(3, 10))
        clip["offset"][2] = True
        clip["alarm"][:] = False
        self.assert_metrics(detection_metrics(**clip), cov=(8, 10), rec=(0, 10), prec=(0, 0), uar=(0, 0))
        for name in ("can", "detection_domain", "reference_observed", "offset"):
            clip[name][:] = False
        self.assert_metrics(detection_metrics(**clip), cov=(0, 0), rec=(0, 0), prec=(0, 0), uar=(0, 0))

    def test_centres_read_original_observation_and_use_window_local_frames(self):
        clip = example()
        for name, array in clip.items():
            if name != "frames":
                array[:] = False
        clip["reference_observed"][[1, 2, 17, 18], 0, :3] = True
        clip["missing"][2, 0, 1] = True  # 即使检测时临时填补，仍是人工缺失
        clip["offset"][17, 0, 2] = True
        clip["detection_domain"][[2, 17], 0, :3] = True
        clip["detection_domain"][2, 0, 1] = False
        clip["can"][:] = clip["detection_domain"][2:18]
        clip["alarm"][0, 0, 0] = clip["alarm"][-1, 0, 2] = True
        for array in clip.values():
            array.setflags(write=False)
        for domain in (clip["detection_domain"], clip["detection_domain"][2:18]):
            result = detection_metrics(**(clip | {"detection_domain": domain}))
            self.assert_metrics(result, cov=(5, 5), rec=(1, 1), prec=(1, 2), uar=(1, 4))

    def test_uar_uses_clean_centres_even_when_some_are_outside_input_domain(self):
        clip = example()
        clip["detection_domain"][2, 0, 8] = False  # 该未扰动点在受扰输入中无有效观测
        self.assert_metrics(detection_metrics(**clip), cov=(8, 9), rec=(1, 2), prec=(1, 3), uar=(2, 8))

    def test_rejects_offset_labels_outside_centres(self):
        for frame in (0, 1, 18, 19):
            with self.subTest(frame=frame):
                clip = example()
                clip["reference_observed"][frame, 0, 4] = True
                clip["offset"][frame, 0, 4] = True
                with self.assertRaisesRegex(ValueError, rf"offset.*第 {frame} 帧"):
                    detection_metrics(**clip)

    def test_rejects_originally_unobserved_point_in_detection_domain(self):
        clip = example()
        for name, mask in clip.items():
            if name != "frames":
                mask[:] = False
        clip["detection_domain"][2, 0, 0] = clip["can"][0, 0, 0] = clip["alarm"][0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, "detection_domain.*第 2 帧.*球员槽 0.*关节 0"):
            detection_metrics(**clip)

    def test_invalid_batched_domain_reports_window_frame_and_point(self):
        clip = example()
        batch = {k: np.stack([v, v]) for k, v in clip.items() if k != "frames"}
        batch["detection_domain"] = batch["detection_domain"][:, 2:18]
        batch["detection_domain"][1, -1, 0, 7] = True
        with self.assertRaisesRegex(ValueError, "片段 1.*第 17 帧.*球员槽 0.*关节 7"):
            detection_metrics(frames=clip["frames"], **batch)

    def test_rejects_misaligned_axes_frames_and_non_boolean_masks(self):
        base = example()
        cases = [
            ("frames", base["frames"][:-1]), ("frames", base["frames"][::-1]),
            ("frames", np.arange(1, 17)), ("frames", base["frames"].astype(float)),
            ("reference_observed", base["reference_observed"][1:]),
            ("offset", base["offset"][:, :, :1]), ("missing", base["missing"][None]),
            ("can", base["can"][:-1]), ("can", base["can"].swapaxes(1, 2)),
            ("alarm", base["alarm"][:, :, :1]), ("detection_domain", base["detection_domain"][1:]),
            ("alarm", base["alarm"].astype(np.int8)),
        ]
        for field, value in cases:
            with self.subTest(field=field, shape=value.shape), self.assertRaisesRegex(ValueError, field):
                detection_metrics(**(base | {field: value}))

    def test_rejects_contradictory_masks(self):
        for field, index, value, error in (
            ("alarm", (0, 0, 9), True, "alarm"),
            ("detection_domain", (2, 0, 7), False, "can"),
            ("detection_domain", (1, 0, 0), True, "detection_domain"),
            ("missing", (2, 0, 4), True, "missing"),
            ("missing", (2, 0, 9), True, "offset"),
            ("offset", (16, 0, 0), True, "reference_observed"),
        ):
            with self.subTest(field=field, index=index), self.assertRaisesRegex(ValueError, error):
                clip = example()
                clip[field][index] = value
                detection_metrics(**clip)
