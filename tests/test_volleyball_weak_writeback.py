"""WS-41 SOR 验证。仅合成数据，验证窗口内独立性、门控和全窗计数。"""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from atsr.pipeline import repair_window, _config

BASE = Path(__file__).resolve().parents[1] / "experiments/volleyball-weak"
with patch.object(
    sys, "path", [str(BASE / f) for f in ("writeback", "validation", "pad")] + sys.path
):
    from ws_sor import candidates
    from ws_trace import trace
    from seal import predict
    from evaluate import measure, build, paired, summarize
    from prepare import one


def example():
    x = np.zeros((41, 12, 17, 2))
    x[:, 0, :, 0] = 100 + np.arange(17)
    x[:, 0, :, 1] = 50
    x[:, 0, [11, 12], 1] = 65
    x[9:12, 0, 10] = 0
    x[4, 0, 9, 0] += 30
    x[15, 0, 1, 0] += 30
    x[38, 0, 16, 0] += 30
    return x


def exercise(xy, cuts):
    states = [trace(x) for x in xy]
    scores, can, peak = [
        np.stack([s[k] for s in states]) for k in ("score", "can", "peak")
    ]
    flags = peak[None] & (scores[None] > cuts[:, None, None, None, :])
    return flags, predict(xy, flags, scores, can, cuts)


class WeakWriteback(unittest.TestCase):
    def test_native20_matches_frozen_pipeline(self):
        x = example()[:20]
        z = trace(x)
        ref = repair_window(x)
        alarm = np.zeros_like(z["observed"])
        alarm[2:-2] = ref.pad.alarm
        out = candidates(z, alarm, np.full(17, _config()["detector"]["threshold"]))
        self.assertGreater(len(out["idx"]), 0)
        np.testing.assert_array_equal(out["idx"], ref.candidates["idx"][:, 1:])
        np.testing.assert_array_equal(out["candidate"], ref.candidates["candidate_xy"])
        np.testing.assert_array_equal(out["accepted"], ref.offset_accepted[alarm])
        restored = x.copy()
        restored[tuple(out["idx"][out["accepted"]].T)] = out["candidate"][
            out["accepted"]
        ]
        np.testing.assert_array_equal(restored, ref.after_offsets)

    def test_only_within_each_slot_and_version(self):
        x = example()
        y = np.roll(x, 1, axis=1)
        y[:, 1, :, 0] *= 2
        cuts = np.full((4, 17), 0.4)
        cuts[1, 9] = 5
        flags, out = exercise(np.stack([x, y]), cuts)
        self.assertTrue(flags[0, 0, 2, 0, 9])
        self.assertFalse(flags[1, 0, 2, 0, 9])
        self.assertTrue(flags[0, 0, -1, 0, 16])
        for q, item in enumerate((x, y)):
            _, single = exercise(np.stack([item]), cuts)
            mask = out["idx"][:, 1] == q
            np.testing.assert_array_equal(out["idx"][mask, 2:], single["idx"][:, 2:])
            for k in ("candidate", "accepted", "available", "gain", "branch", "ref"):
                np.testing.assert_array_equal(out[k][mask], single[k])

    def test_endpoint_policy_and_structure(self):
        x = example()
        x[:10, 0, 7] = 0
        x[17:21, 0, 9] = 0
        x[22:26, 0, 9] = 0
        z = trace(x)
        alarm = np.zeros_like(z["observed"])
        alarm[10, 0, 7] = alarm[21, 0, 9] = True
        alarm[15, 0, [1, 5]] = True
        rec = candidates(z, alarm, np.ones(17))
        self.assertFalse(rec["available"][0])
        self.assertFalse(rec["accepted"][0])
        self.assertEqual(rec["branch"][1], 3)
        self.assertTrue(rec["accepted"][1])
        self.assertEqual(rec["source"][-1], 4)
        np.testing.assert_array_equal(rec["ref"][-1], [20, 22])

    def test_repair_costs_and_denominators(self):
        params = dict(seeds=[3, 6, 9], schema="fixture", domain="unit")
        w = dict(weights=[1 / 17] * 17)
        xy, d, _ = one(example(), "2-1", params, dict(ws_p999=w, fs_p999=w))
        cuts = np.full((4, 17), 0.4)
        cuts[2:] = 100
        flags, pred = exercise(xy, cuts)
        stat, key, dist = measure(
            xy,
            d["truth"],
            d["scale"],
            flags,
            pred,
            dict(threshold=0.18359375, changed_above_px=1e-6),
        )
        raw = build({"video": (stat, [key], [dist])})
        self.assertIsNone(raw[0]["nme_off"])
        self.assertEqual(raw[0]["unperturbed"], 41 * 17 - 3)
        self.assertEqual(len(raw), 76)
        self.assertEqual(len(list(summarize(paired(raw)))), 28)
        self.assertIsNone(raw[-1]["p95_px"])
        self.assertAlmostEqual(raw[-1]["nme_off"], 2)
        self.assertAlmostEqual(raw[-2]["nme_off"], 1)
        self.assertEqual(raw[-1]["umr"], 0)
        for pos, r in enumerate(raw):
            q, v = pos // 19, r["version"]
            post = xy[v].copy()
            a, version, t, p, j = pred["idx"].T
            sel = (a == q) & (version == v) & pred["accepted"]
            post[t[sel], p[sel], j[sel]] = pred["candidate"][sel]
            distance = np.linalg.norm(post - xy[0], axis=-1)
            bg = np.any(xy[0] != 0, axis=-1)
            bg[2:-2] &= ~d["truth"][v]
            self.assertEqual(r["unperturbed"], int(bg.sum()))
            self.assertEqual(r["modified"], int((distance[bg] > 1e-6).sum()))
            if v:
                actual = distance[2:-2][d["truth"][v]] / np.hypot(6, 15)
                self.assertAlmostEqual(r["nme_off"], actual.mean())

    def test_unknown_or_missing_inputs(self):
        x = example()
        z = trace(x)
        flags = np.zeros_like(z["observed"])
        flags[9, 0, 10] = True
        with self.assertRaises(ValueError):
            candidates(z, flags, np.ones(17))
        flags[:] = False
        self.assertEqual(len(candidates(z, flags, np.ones(17))["idx"]), 0)
