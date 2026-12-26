"""仅用内存合成的 NBA 72 帧片段验证 C14、OFMR 和特征统计。"""

from copy import deepcopy
import json
from unittest import TestCase

import numpy as np

from mpgcn.dataset.atsr_feeders.nba import build_features, nba_graph
from mpgcn.dataset.utils import multi_input
from utils.experiment.inputs.build import fingerprint
from utils.experiment.nba import c14
from utils.experiment.nba.repair import features, repair


def skeleton():
    # 只有第 8 号槽位有人，躯干长 10，左前臂长 128。
    xy = np.zeros((72, 12, 17, 2))
    xy[:, 8] = 100
    xy[:, 8, [11, 12], 1] = 110
    xy[:, 8, 9, 0] = 228
    return xy, (xy != 0).any(-1).astype(float)


class C14Window(TestCase):
    def setUp(self):
        self.x, self.v = skeleton()
        self.x[:, 2, :5], self.v[:, 2, :5] = 11, 1
        self.x[7, 8], self.v[7, 8] = 0, 0
        self.x.flags.writeable = self.v.flags.writeable = False

    def prepare(self):
        return c14.prepare(self.x, self.v, split="validation", sample_id="42-0", draw=1)

    def test_redraw_full_region_and_rebuild_identity(self):
        y, v, mask, manifest = self.prepare()
        self.assertEqual(manifest["slots"], [2, 8])
        self.assertEqual([a["lost"] for a in manifest["attempts"]], [[2], []])
        self.assertEqual((manifest["attempt_count"], manifest["retries"]), (2, 1))
        self.assertEqual(
            [r["part"] for r in manifest["regions"]], ["left_arm", "right_leg"]
        )
        expected = np.zeros_like(mask)
        expected[:, 8, [5, 7, 9, 12, 14, 16]] = True
        expected[7] = False
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(y, np.where(expected[..., None], 0, self.x))
        np.testing.assert_array_equal(v, np.where(expected, 0, self.v))
        self.assertNotIn("added", manifest)
        c14.verify_mask(self.x, mask, json.loads(json.dumps(manifest)))
        self.assertEqual(manifest, self.prepare()[-1])

    def test_reject_changed_points_identity_and_rehashed_metadata(self):
        _, _, mask, record = self.prepare()
        bad = mask.copy()
        bad[7, 8, 5] = True
        with self.assertRaisesRegex(ValueError, "point mismatch"):
            c14.verify_mask(self.x, bad, record)
        for field, value in (("anchor", 1), ("miss_id", "0" * 64)):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "fingerprint"),
            ):
                c14.verify_mask(self.x, mask, {**record, field: value})
        for field, value in (
            ("seed", 0),
            ("retries", 0),
            ("attempt_count", 1),
            ("draw", 2),
            ("skipped", True),
            ("observations", 0),
            ("protocol", "old"),
            ("lost", []),
            ("length", 20),
            ("added", 0),
            ("excess", 513),
        ):
            altered = deepcopy(record)
            if field == "excess":
                fail, passed = altered["attempts"]
                altered["attempts"] = [dict(fail, attempt=i) for i in range(1, value)]
                altered["attempts"].append(dict(passed, attempt=value))
                altered.update(retries=value - 1, attempt_count=value)
            elif field == "lost":
                altered["attempts"][0][field] = value
            elif field in ("length", "added"):
                altered["attempts"][0]["regions"][0][field] = value
            else:
                altered[field] = value
            del altered["miss_id"]
            altered["miss_id"] = fingerprint(
                dict(altered, added=np.argwhere(mask.transpose(1, 2, 0)).tolist())
            )
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "metadata|manifest|region|redraw"),
            ):
                c14.verify_mask(self.x, mask, altered)

    def test_empty_clip_skips_draw(self):
        x, v = np.zeros_like(self.x), np.zeros_like(self.v)
        _, _, mask, m = c14.prepare(x, v, split="validation", sample_id="4-1", draw=3)
        self.assertTrue(m["skipped"])
        self.assertFalse(mask.any() or m["attempts"])
        c14.verify_mask(x, mask, m)


class NBARepair(TestCase):
    def test_pad_rejection_does_not_prevent_ofmr_or_visibility_b(self):
        x, v = skeleton()
        x[:, 8, 10], v[:, 8, 10] = 0, 0
        x[40, 8, 9, 0] += 60  # 即使另一条轨迹有突跳，拒绝检测时也不改。
        x[41:59, 8, 9], v[41:59, 8, 9] = 0, 0
        v[[40, 59], 8, 9] = [0.12, 0.88]
        x[[0, 71], 8, 5], v[[0, 71], 8, 5] = 0, 0
        v[[1, 70], 8, 5] = [0.7, 0.3]
        rec = repair(x, v)
        self.assertEqual(rec["reject"], 1)
        self.assertFalse(rec["alarm"].any() or rec["accepted"].any())
        self.assertEqual(rec["written"].sum(), 20)
        self.assertEqual(rec["M_remain"].sum(), 72)
        self.assertTrue(rec["M_remain"][:, 8, 10].all())
        held = rec["idx"][:, 3] == 10
        for side in ("left", "right"):
            np.testing.assert_array_equal(rec[side][held], -1)
        np.testing.assert_array_equal(rec["visible"][:, 8, 10], 0)
        np.testing.assert_array_equal(rec["coordinates"][:, 8, 10], 0)
        np.testing.assert_allclose(rec["visible"][[0, 71], 8, 5], [0.7, 0.3])
        np.testing.assert_allclose(
            rec["visible"][40:60, 8, 9], np.linspace(0.12, 0.88, 20)
        )
        np.testing.assert_allclose(
            rec["coordinates"][40:60, 8, 9, 0], np.linspace(288, 228, 20)
        )

    def test_reference_span_and_endpoint_sources(self):
        x, v = skeleton()
        x[50, 8, 9, 0] += 60
        x[51:55, 8, 9], v[51:55, 8, 9] = 0, 0
        # 两侧未报警观测是 49 和 55。移除 ITRC 后读取包含自身的临时邻帧。
        for method, expected in (
            ("AT-SR-N", [228, 228]),
            ("w/o ITRC", [252, 247.2]),
            ("w/o OFMR", [228, 276]),
            ("Naive-Rep-N", [252, 276]),
            ("Miss-Only", [288, 276]),
        ):
            with self.subTest(method=method):
                rec = repair(x, v, method)
                np.testing.assert_allclose(rec["coordinates"][50:52, 8, 9, 0], expected)
        x[55, 8, 9], v[55, 8, 9] = 0, 0
        # 跨度 7 帧，触发 O0 回退。
        self.assertEqual(repair(x, v)["coordinates"][50, 8, 9, 0], 253)

    def test_scg_strict_threshold_and_no_evidence_fallback(self):
        x, v = skeleton()
        x[50, 8, 9, 0] += 23.5  # 23.5 / 128 = 0.18359375
        self.assertTrue(repair(x, v)["alarm"][50, 8, 9])
        self.assertFalse(repair(x, v)["accepted"].any())
        self.assertTrue(repair(x, v, "w/o SCG")["accepted"][50, 8, 9])
        x[50, 8, 9, 0] += 0.25
        self.assertTrue(repair(x, v)["accepted"][50, 8, 9])
        x[50, 8, 9, 0] -= 0.5
        x[50, 8, 7], v[50, 8, 7] = 0, 0
        self.assertTrue(repair(x, v)["accepted"][50, 8, 9])


def propagated(joints, invalid_objects):
    # 让官方特征计算直接传播 NaN，独立于 scope 和 dependency_mask。
    nodes = np.zeros((72, 12, 19, 3))
    nodes[:, :, :17][joints] = np.nan
    nodes[:, :, 17:][np.broadcast_to(invalid_objects[:, None], (72, 12, 2))] = np.nan
    g = nba_graph()
    raw = nodes.reshape(72, 228, 3).transpose(2, 0, 1)[..., None]
    return np.isnan(multi_input(raw, g.connect_joint, "JVBM", g.center)[..., 0])


class C14Counts(TestCase):
    def test_d13_d14_scalar_domains_against_native_features(self):
        x, v = skeleton()
        obj = np.full((72, 2, 3), [20, 30, 0.7])
        obj[10, 0, 2] = 0
        obj[71, 1, :2] = 0
        x[:, 8, 8], v[:, 8, 8] = 0, 0  # 原生整窗缺失
        x[3, 8, 0], v[3, 8, 0] = 0, 0
        artificial = np.zeros_like(v, bool)
        artificial[:, 8, [0, 10]] = True
        artificial[3, 8, 0] = False
        y, w = x.copy(), v.copy()
        y[artificial], w[artificial] = 0, 0
        rem = repair(y, w)["M_remain"]
        clean = build_features(x, v, obj)
        pre = features(y, w, obj, "w/o RMFM")
        post = features(y, w, obj, "AT-SR-N")
        stats = c14.summarize(c14.counts(x, obj, artificial, rem, clean, pre, post))

        no_invalid = np.zeros((72, 2), bool)
        invalid = no_invalid.copy()
        invalid[10, 0] = invalid[71, 1] = True
        dependent = propagated(rem, no_invalid)
        eligible = propagated(artificial, no_invalid) & ~propagated(
            (x == 0).all(-1), invalid
        )
        self.assertEqual(len(stats), 15)
        self.assertEqual(stats["J_absolute_v"]["dependent"], 3 * 72)
        self.assertEqual(stats["J_absolute_v"]["eligible"], 2 * 72 - 1)
        self.assertEqual(stats["J_absolute_v"]["changed"], 0)
        self.assertEqual(stats["B_angle"]["unit"], "rad")
        for name, _, stream, channels in c14.GROUPS:
            with self.subTest(group=name):
                r = stats[name]
                q = (stream, channels)
                a, b, c = (f[..., 0][q] for f in (pre, post, clean))
                width = channels.stop - channels.start
                self.assertEqual(
                    r["defined"], (70 if stream in (1, 3) else 72) * 19 * width
                )
                self.assertEqual(r["dependent"], dependent[q].sum())
                self.assertEqual(r["changed"], (np.abs(a - b) > 1e-6).sum())
                valid = eligible[q]
                self.assertEqual(r["eligible"], valid.sum())
                for label, arr in [("pre", a), ("post", b)]:
                    self.assertAlmostEqual(
                        r["mae_" + label], np.abs(arr[valid] - c[valid]).mean()
                    )
        empty = c14.summarize(
            c14.counts(x, obj, np.zeros_like(rem), rem, clean, pre, post)
        )
        self.assertTrue(
            all(
                r["mae_pre"] is r["mae_post"] is r["delta"] is None
                for r in empty.values()
            )
        )
        post[1, 3, 70, 8 * 19, 0] = 1
        with self.assertRaisesRegex(ValueError, "mask mismatch"):
            c14.counts(x, obj, artificial, rem, clean, pre, post)
