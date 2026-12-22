import unittest

import numpy as np

from utils.experiment.scoring import recognition_association as assoc
from utils.experiment.scoring import rmfm


class Association(unittest.TestCase):
    def test_common_includes_unchanged(self):
        mask = np.zeros(rmfm.SHAPE, bool)
        mask[0, :2, 1, 0] = True
        zeros = np.zeros((*mask.shape, 1))
        raw = zeros.copy()
        raw[0, 0, 1, 0] = 2.0
        result = assoc.bias(mask, zeros, raw, zeros)
        j = result["groups"]["J_absolute"]
        self.assertEqual(
            (j["count"], j["sum_pre"], j["sum_post"], j["delta"]), (2, 2.0, 0.0, -1.0)
        )
        self.assertIsNone(result["groups"]["M_2"]["delta"])
        ref = zeros.copy()
        ref[0, 0, 1, 0] = np.nan
        result = assoc.bias(mask, ref, raw, zeros)
        self.assertEqual(result["groups"]["J_absolute"]["count"], 1)
        self.assertTrue(assoc.changed(raw.astype("f"), zeros.astype("f")).any())

    def test_points(self):
        shape = (20, 12, 17)
        ref = np.ones((*shape, 2))
        obs = np.ones(shape, bool)
        obs[1, 0, 0] = False
        filled = np.zeros_like(obs)
        filled[1, 0, 0] = filled[0, 0, 0] = filled[0, 1, 1] = True
        missing = [[0, 0, 0], [1, 1, 0], [0, 2, 0]]
        seen = obs.copy()
        for m, j, t in missing:
            seen[t, m, j] = False
        off = [[0, j, 4] for j in range(4)]
        x = ref.copy()
        x[4, 0, :4, 0] += 4
        y = x.copy()
        y[4, 0, 3, 0] -= 3.0
        y[0, 0, 0, 0] += 4
        y[19, 0, 0, 0] += 2
        alarm = np.zeros_like(obs)
        alarm[4, 0, 1:4] = True
        take = np.zeros_like(obs)
        take[4, 0, 3] = True
        full = dict(
            trace_sor_accepted=take,
            trace_alarm=alarm,
            trace_sor_idx=np.array([[0, 4, 0, j] for j in (1, 2, 3)]),
            trace_sor_available=np.array([False, True, True]),
            fill_write=filled,
            fill_coordinates=y,
        )
        original = dict(xy=ref, observed=obs, frames=np.arange(90, 110))
        raw = dict(xy=x, observed=seen)
        scales = np.array([4.0, 0.0] + [1.0] * 10)
        row = assoc.coordinates(original, raw, full, scales, off, missing)
        nme = row["nme_off"]
        self.assertEqual(
            [p["status"] for p in nme["points"]],
            ["missed", "unavailable", "rejected", "accepted"],
        )
        self.assertEqual(
            (nme["count"], nme["before"], nme["after"], nme["delta"]),
            (4, 1.0, 0.8125, -0.1875),
        )
        self.assertEqual(nme["local_indices"], [3])
        self.assertEqual(row["gfr"]["rate"], 2 / 3)
        self.assertEqual(row["filled"], 3)
        self.assertEqual(
            (
                row["nme_miss"]["mean"],
                row["nme_miss"]["invalid_scale"],
                row["nme_miss"]["unfilled"],
            ),
            (1.0, 1, 1),
        )
        self.assertEqual(row["umr"]["denominator"], np.prod(shape) - 8)
        self.assertEqual(row["modified_distances_px"], [2.0])
        y[4, 0, 3, 0] = np.nextafter(5.0, 0.0)
        nme = assoc.coordinates(original, raw, full, scales, off, missing)["nme_off"]
        self.assertLess(nme["delta"], 0.0)
        self.assertEqual(nme["local_indices"], [])

    def test_mother_sets(self):
        codes = ["101", "001", "100", "000", "111", "000", "101", "011"]
        result = assoc.population(
            codes, [-1e-12, 0.0, None, -0.2, -1.0, 0.1, None, -1.0]
        )
        a, b = result["corrected"], result["still_wrong"]
        self.assertEqual(
            (a["total"], a["evaluable"], a["lower"], a["selected_indices"]),
            (3, 2, 1, [0]),
        )
        self.assertEqual(
            (b["total"], b["evaluable"], b["lower"], b["selected_indices"]),
            (3, 2, 1, [3]),
        )
        self.assertEqual(assoc.population(["010"], [None])["corrected"]["total"], 0)
        with self.assertRaises(ValueError):
            assoc.population(["000"], [])
        with self.assertRaises(ValueError):
            assoc.population(["000"], [np.nan])

    def test_margin_tie(self):
        from utils.experiment.scoring.recognition_scores import assess

        for score, margin in [(2.1, -0.9), (2.6, -0.4)]:
            r = assess([score, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0)
            self.assertFalse(r["correct"])
            self.assertEqual(r["competitor"], 1)
            self.assertAlmostEqual(r["margin"], margin)
