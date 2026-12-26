"""只构造合成片段，复核 WS-41 整窗缺失、重抽和清单复播。"""

import json
from importlib import import_module
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from utils.experiment.inputs import streams
from utils.experiment.inputs.whole_window import Exhausted, LIMIT, whole_window
from utils.io import observed

ws = import_module("experiments.volleyball-weak.recovery.whole41")


def fixture():
    xy = np.full((41, 12, 17, 2), 25.0)
    xy[:, [2, 6, 9]] = 0
    xy[3:8, :, :] = 0
    xy[13:19, 0, 8] = 0
    xy[9, 1, :, 0] = 0
    return xy


class Whole41Tests(unittest.TestCase):
    def test_reference_replay(self):
        x = fixture()
        obs = observed(x)
        clip = SimpleNamespace(observed=obs, occupied=obs.any(axis=(0, 2)))
        x.setflags(write=False)
        ids = set()
        for draw, seed in enumerate((656422696, 1670989958, 1479325634), 1):
            y, mask, record = ws.prepare(x, "2-14075", draw)
            key = dict(
                protocol="atsr.ws41.pad.validation.v1",
                data="volleyball-weak-native41-v1",
                split="validation",
                video="2",
                anchor=14075,
                draw=draw,
                purpose="Part-41f",
            )
            # 只在本测试中给原入口增加用途，检查与其逐位等价。
            with patch.object(
                streams,
                "RESEARCH_PURPOSES",
                (*streams.RESEARCH_PURPOSES, key["purpose"]),
            ):
                reference, expected = whole_window(clip, key, seed)
            del reference["added"]
            self.assertEqual(record, reference)
            self.assertTrue(np.array_equal(mask, expected))
            self.assertFalse((mask & ~obs).any())
            self.assertTrue((y[mask] == 0).all())
            np.testing.assert_array_equal(y[~mask], x[~mask])
            np.testing.assert_array_equal(observed(y).any((0, 2)), clip.occupied)
            self.assertFalse((mask.any(0) & observed(y).any(0)).any())
            self.assertEqual(
                sum(part["added"] for part in record["regions"]), mask.sum()
            )
            ws.verify_mask(x, mask, json.loads(json.dumps(record, allow_nan=False)))
            ids.add(record["miss_id"])
        self.assertEqual(len(ids), 3)

    def test_reject_full_group_and_retry(self):
        x = np.zeros_like(fixture())
        x[2, 0, 0] = 3
        x[:, 7] = 2
        # 首组清空 0 号人物且遮挡 7 号头部。次组只遮挡 7 号双臂。
        with patch.object(ws, "_choice", side_effect=([0, 1], [3, 5]) * 2):
            y, mask, record = ws.prepare(x, "2-14075", 1)
            self.assertEqual(record["retries"], 1)
            self.assertEqual([a["lost"] for a in record["attempts"]], [[0], []])
            self.assertEqual(mask.sum(), 6 * 41)
            self.assertTrue((y[2, 0, 0] == 3).all())
            self.assertTrue((y[:, 7, :5] == 2).all())
            ws.verify_mask(x, mask, record)

    def test_retry_limit(self):
        x = np.zeros_like(fixture())
        x[1, 5, 0] = 5
        with (
            patch.object(ws, "_choice", return_value=[0]),
            self.assertRaises(Exhausted) as exc,
        ):
            ws.prepare(x, "2-14075", 3)
        self.assertEqual(len(exc.exception.attempts), LIMIT)
        self.assertEqual(LIMIT, 512)
        self.assertTrue(all(a["lost"] == [5] for a in exc.exception.attempts))

    def test_empty(self):
        x = np.zeros_like(fixture())
        y, mask, record = ws.prepare(x, "2-14075", 1)
        self.assertTrue(record["skipped"])
        self.assertEqual(record["attempt_count"], 0)
        self.assertFalse(mask.any() or y.any())
        ws.verify_mask(x, mask, record)

    def test_reject_edits(self):
        x = fixture()
        _, mask, record = ws.prepare(x, "2-14075", 2)
        altered = json.loads(json.dumps(record))
        altered["attempts"][0]["regions"][0]["added"] += 1
        for bad in [
            altered,
            dict(record, split="train"),
            dict(record, seed=123),
            dict(record, miss_id="0" * 64),
            dict(record, draw=True),
            dict(record, purpose="Part-5f"),
            dict(record, retries=512),
        ]:
            with self.assertRaises(ValueError):
                ws.verify_mask(x, mask, bad)
        for invalid in (mask.astype(np.uint8), mask[1:], ~mask):
            with self.assertRaises(ValueError):
                ws.verify_mask(x, invalid, record)

    def test_reject_source(self):
        x = fixture()
        for draw in (0, 4, True, 1.0):
            with self.assertRaises(ValueError):
                ws.prepare(x, "2-14075", draw)
        with self.assertRaises(ValueError):
            ws.prepare(x[:20], "2-14075", 1)
        with self.assertRaises(ValueError):
            ws.prepare(x, "2-14075-test", 1)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            ws.prepare(x, "2-14075", 1)
