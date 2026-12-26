"""Paired NBA input tests on synthetic in-memory arrays, without disk datasets."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from utils.experiment.inputs import direction_records, streams
from utils.experiment.nba import perturb as p
from utils.experiment.nba.perturb_verify import check_arm, check_regions


class TestNBAPerturbations(unittest.TestCase):
    def setUp(self):
        self.xy = np.zeros((72, 12, 17, 2))
        self.v = np.zeros((72, 12, 17))
        self.xy[:, 1:4] = (300., 400.)
        self.xy[:, 1:4, 11:13, 1] += 30.
        self.v[:, 1:4] = .95
        self.xy[27, 1, 4] = 0  # Native missing with nonzero confidence.
        self.xy[10, 2, 7, 0] = 0  # One zero axis is still observed.
        self.args = dict(sample_id="21800909-17", split="validation", draw=1)
        self.plan = p.prepare(self.xy, self.v, **self.args)

    def test_seven_amplitudes_same_centers_and_directions(self):
        off = self.plan.offsets("weighted")
        t, m, j = off.index
        self.assertTrue(np.all((2 <= t) & (t <= 69)))
        for k, c in zip((.5, .75, 1., 1.25, 1.5, 1.75, 2.), [8, 9, 3, 10, 11, 12, 4]):
            x, v = self.plan.observable(f"C{c}")
            expected = self.xy.copy()
            expected[t, m, j] += (30 * k) * off.unit
            np.testing.assert_array_equal(x, expected)
            np.testing.assert_array_equal(v, self.v)

    def test_three_arms_and_long_share_plan_count(self):
        chosen = [check_arm(self.plan, name) for name in p.WEIGHTS]
        self.assertEqual(len({m.tobytes() for m in chosen}), 4)
        for a in ("uniform", "transfer"):
            self.assertEqual(self.plan.offsets(a).pool, self.plan.offsets("weighted").pool)
        self.assertFalse(np.any(chosen[-1] & self.plan.masks["long"]))
        self.assertTrue(any(np.any(m & self.plan.masks["long"]) for m in chosen[:-1]))
        self.assertEqual(self.plan.plan["N"], round((3 * 68 * 17 - 1) * .05))

    def test_short_and_long_masks_preserve_slots_and_native_visibility(self):
        self.assertTrue(self.plan.observed[10, 2, 7])
        for frames, group, names in [(5, "part", ("C2", "C6")),
                                     (18, "long", ("NBA-S1", "NBA-S2"))]:
            check_regions(self.plan, group, frames)
            self.assertEqual(len(self.plan.regions[group]), 3)
            tmax = self.plan.regions[group][:, 2].max()
            self.assertTrue(tmax + frames <= 72)
            mask = self.plan.masks[group]
            for c in names:
                x, v = self.plan.observable(c)
                np.testing.assert_array_equal((x != 0).any(-1), self.plan.observed & ~mask)
                np.testing.assert_array_equal(v, np.where(mask, 0, self.v))
                self.assertEqual(v[27, 1, 4], .95)

    def test_independent_random_domains(self):
        args = dict(self.args, draw=2)
        a = p.prepare(self.xy, self.v, **args)
        b = p.prepare(self.xy, self.v, **self.args)
        b.observable("NBA-S2")
        self.assertFalse(np.array_equal(a.masks["long"], b.masks["long"]))
        for name in ("C13", "C4", "NBA-VB", "NBA-S2"):
            x, v = self.plan.observable(name)
            y, w = b.observable(name)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(v, w)
        with self.assertRaises(ValueError):
            streams.research_stream(1, dict(self.plan.key, data="volleyball", purpose="Part-18f"))

    def test_direction_precision_matches_original_implementation(self):
        clip = SimpleNamespace(xy=self.xy, frames=np.arange(72))
        for arm in p.WEIGHTS:
            off = self.plan.offsets(arm)
            key = dict(self.plan.key, seed=self.plan.seed, purpose=arm + "-directions")
            points = dict(points=off.points.tolist()[:7])
            original = direction_records.create(clip, points, key, self.plan.scale)
            self.assertFalse(original["failed"])
            np.testing.assert_array_equal([r["unit"] for r in original["points"]], off.unit[:7])
            np.testing.assert_array_equal([r["angle"] for r in original["points"]], off.angles[:7])

    def test_direction_guard_at_other_amplitudes(self):
        # First angle reaches the origin only at 0.5L. All seven must still redraw.
        self.xy[17, 1, 5] = (-15., 0.)
        with patch.object(direction_records, "random_angle",
                          side_effect=lambda k, pt, attempt: 0.0 if attempt == 1 else math.pi / 2):
            a, _, retries = p._angles(self.xy, self.plan.scale, np.array([[1, 5, 17]]), {})
        self.assertEqual(a[0], math.pi / 2)
        self.assertEqual(retries[0]["attempts"][0]["rejected"], [.5])

    def test_empty_clip_and_no_scale(self):
        for x in (np.zeros_like(self.xy), np.full_like(self.xy, 30.)):
            plan = p.prepare(x, self.v, **self.args)
            for arm in p.WEIGHTS:
                self.assertEqual(len(plan.offsets(arm).points), 0)
            self.assertEqual(plan.plan["N"], 0)
            for c in ("C3", "NBA-VB", "C13"):
                y, v = plan.observable(c)
                np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(self.v, v)

    def test_no_hidden_reference_or_mutation(self):
        xy, v = p.observable(self.xy, self.v, **dict(self.args, draw=0), condition="C0")
        xy.fill(0)
        v.fill(.1)
        self.assertEqual(self.xy[0, 1, 0, 0], 300)
        self.assertEqual(self.v[0, 1, 0], .95)
        x1, _ = self.plan.observable("C1")
        x1.fill(0)
        for c in ("C5", "C7"):
            x, v = self.plan.observable(c)
            self.assertTrue(np.all(x[self.plan.masks["rand"]] == 0))
            np.testing.assert_array_equal(v, np.where(self.plan.masks["rand"], 0, self.v))

    def test_invalid_input_rejected(self):
        for field, bad in (("sample_id", "a-1"), ("draw", 0), ("draw", True), ("split", "all")):
            with self.assertRaises(ValueError):
                p.prepare(self.xy, self.v, **dict(self.args, **{field: bad}))
        for c in ("C0", "C14", "NBA-S3"):
            with self.assertRaises(ValueError):
                self.plan.observable(c)
        self.v[0, 0, 0] = 1.1
        with self.assertRaises(ValueError):
            p.prepare(self.xy, self.v, **self.args)

    def test_conditional_probabilities_after_neighbor_exclusion(self):
        for arm, weights in p.WEIGHTS.items():
            off = self.plan.offsets(arm)
            mask = "long" if arm == "long" else "part"
            available = self.plan.eligible & ~(self.plan.masks["rand"] | self.plan.masks[mask])
            w = np.asarray(weights) if weights is not None else np.ones(17)
            for pos, prob in zip(off.points, off.conditional, strict=True):
                m, j, t = pos
                self.assertTrue(available[t,m,j])
                den = np.broadcast_to(w, available.shape)[available].sum()
                self.assertAlmostEqual(prob, w[j] / den, places=15)
                available[t-1:t+2,m,j] = False

    def test_clean_uses_draw_zero_with_bound_keys(self):
        with self.assertRaises(ValueError):
            p.observable(self.xy, self.v, condition="C0", **self.args)
        with self.assertRaises(ValueError):
            p.observable(self.xy, self.v, condition="C0", **dict(self.args, draw=0, split="all"))

    def test_mismatch_detection(self):
        self.plan.offsets("uniform").points[1] = self.plan.offsets("uniform").points[0]
        with self.assertRaises(ValueError):
            check_arm(self.plan, "uniform")
        self.plan.regions["long"][0, 2] = 55
        with self.assertRaises(ValueError):
            check_regions(self.plan, "long", 18)


if __name__ == "__main__":
    unittest.main()
