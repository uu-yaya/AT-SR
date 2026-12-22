"""P7 V08 手算反例，仅在内存使用合成数组。"""

import unittest
from unittest.mock import patch

import numpy as np

from utils.experiment.scoring import presentation_residual as v
from utils.experiment.scoring import presentation_residual_evidence as e
from utils.experiment.scoring import presentation_residual_tables as tables


class Missing(unittest.TestCase):
    def setUp(self):
        self.occ = np.arange(12) == 0
        self.mask = np.zeros(e.POINT_SHAPE, bool)
        self.mask[2, 0, 4] = True
        self.layout = {"center": (np.arange(216) // 18 * 18).tolist(), "parent": list(range(216))}
        self.layout["parent"][4] = 0
        self.layout["parent"][17] = 4

    def test_one_scalar_even_when_two_inputs_missing(self):
        self.mask[2, 0, 0] = True
        self.mask[3, 0, 4] = True
        dep = e.dependencies(self.mask, self.occ, self.layout)
        # 鼻和腕同时缺失，同一时刻 18 个相对位置的 x、y 各计一次。
        self.assertEqual(int(dep[0, 2:, 2].sum()), 36)
        self.assertEqual(int(dep[2, :, 2, 4].sum()), 4)
        self.assertEqual(int(dep[1, :2, :, 4].sum()), 6)
        self.assertEqual(int(dep[3, :2, :, 4].sum()), 6)
        self.assertFalse(dep[:, :, :, 18:].any())
        np.testing.assert_array_equal(e.unpack(e.packed(dep), e.SHAPE), dep)
        with self.assertRaises(ValueError):
            e.unpack(e.packed(dep), e.POINT_SHAPE)

    def test_fixed_differences_never_defined(self):
        self.mask[19, 0, 4] = True
        dep = e.dependencies(self.mask, self.occ, self.layout)
        self.assertTrue(dep[1, 2:, 17, 4].all())
        self.assertFalse(dep[1, :2, 17, 4].any())
        self.assertFalse(e.defined(self.occ)[[1, 3], :, 18:].any())
        self.assertFalse(e.defined(np.zeros(12, bool)).any())

    def test_missing_reference_nose_and_ball(self):
        observed = np.ones_like(self.mask)
        observed[2, 0, 0] = False
        ball = np.ones((20, 2))
        ball[2] = 0
        keep = e.eligible(self.mask, self.occ, self.layout, observed, ball)
        self.assertTrue(keep[0, :2, 2, 4].all())
        self.assertFalse(keep[0, 2:, 2, 4].any())
        self.assertFalse(keep[2, :, 2, (4, 17)].any())
        ball[2] = [np.nan, 1.0]
        self.assertFalse(
            e.eligible(self.mask, self.occ, self.layout, observed, ball)[2, :, 2, 17].any()
        )

    def test_bad_source_coordinate_even_if_observed(self):
        raw = np.ones((*self.mask.shape, 2))
        raw[2, 0, 0] = 0
        raw[3, 0, 4] = [1, np.nan]
        ref, observed = e.reference(
            dict(raw=raw, ball=np.ones((20, 2)), observed=np.ones_like(self.mask)), self.layout
        )
        self.assertFalse(observed[2, 0, 0] or observed[3, 0, 4])
        self.assertTrue(np.isfinite(ref).all())
        self.assertEqual(ref.dtype, np.float64)

    def test_changed_uses_float64_and_strict_threshold(self):
        before = np.zeros((*e.SHAPE, 1))
        after = before.copy()
        after[0, 0, 2, 4, 0] = e.TOL
        after[0, 1, 2, 4, 0] = np.nextafter(e.TOL, np.inf)
        dep = e.dependencies(self.mask, self.occ, self.layout)
        audit = dict(
            ok=True,
            table57_ok=True,
            occupied=self.occ.tolist(),
            dependent_bits=e.packed(dep),
            remaining_bits=e.packed(self.mask),
            dependent=dep.reshape(4, 2, -1).sum(-1).tolist(),
            defined=e.defined(self.occ).reshape(4, 2, -1).sum(-1).tolist(),
            changed=[[1, 0], [0, 0], [0, 0], [0, 0]],
        )
        m = dict(token="case", audit=audit)
        out = dict(pre=before, post=after)
        inp = dict(remaining=self.mask, occupied=self.occ)
        with patch.object(e, "take", return_value=(inp, out)):
            result = e.feature_rows(m, self.layout, None)
            self.assertEqual(
                np.argwhere(e.unpack(result["changed_bits"], e.SHAPE)).tolist(), [[0, 1, 2, 4]]
            )
            out["pre"] = before.astype(np.float32)
            with self.assertRaisesRegex(ValueError, "精度"):
                e.feature_rows(m, self.layout, None)
            out["pre"] = before
            after[0, 0, 0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "无关变化"):
                e.feature_rows(m, self.layout, None)


class Draws(unittest.TestCase):
    @staticmethod
    def clip(token, n):
        return dict(
            {k: 0 for k in v.NUMBERS},
            token=token,
            remaining=n,
            native_remaining=n,
            ofmr_rows=n,
            pad_skipped=False,
        )

    def test_clean_artificial_is_zero_even_with_native_points(self):
        x, y = self.clip("x", 3), self.clip("y", 0)
        summary, tokens = v.point_round([x, y], "C0")
        self.assertEqual((summary["remaining"], tokens, summary["ratio"]), (3, ["x"], 0.5))
        self.assertEqual(summary["artificial_remaining"], 0)
        with self.assertRaisesRegex(ValueError, "重复"):
            v.point_round([x, x], "C0")
        with self.assertRaisesRegex(ValueError, "C0"):
            v.point_round([dict(x, native_remaining=2, artificial_remaining=1)], "C0")

    def test_duplicate_location_blocked(self):
        a = np.zeros(e.POINT_SHAPE, bool)
        a[1, 1, 1] = a[2, 2, 2] = True
        clean = dict(observed=~a)
        inp = dict(**clean, explicit_missing=a, reject=False)
        out = dict(
            scheme=np.array("M-B"), write=a & False, M_remain=a, idx=np.array([[0, 1, 1, 1]] * 2)
        )
        with self.assertRaisesRegex(ValueError, "去重"):
            e.points(self.clip("a", 2), clean, inp, out)

    def test_undefined_dependency_share(self):
        audit = {k: np.zeros((4, 2), int).tolist() for k in v.FIELDS}
        g = v.combine_counts([audit])["B_angle"]
        self.assertIsNone(g["ratio"])
        self.assertEqual(g["undefined"], "no_defined_component")
        audit["changed"][0][0] = 1
        with self.assertRaises(ValueError):
            v.combine_counts([audit])

    def test_zero_errors_are_kept_and_count_weighted_within_draw(self):
        first = v.pool([v.errors(3, 0, 0), v.errors(1, 8, 4)])
        self.assertEqual((first["mae_pre"], first["mae_post"], first["delta"]), (2, 1, -1))
        second = v.errors(1, 0, 4)
        zero = v.errors(1, 0, 0)
        rows = [
            dict(draw=i, groups=dict(B_angle=g)) for i, g in enumerate([first, second, zero], 1)
        ]
        bias = v.bias_summary(rows, "B_angle")
        self.assertEqual((bias["unit"], bias["count"], bias["delta"]["mean"]), ("rad", 6, 1))
        self.assertEqual([bias["delta"][k] for k in ("positive", "negative", "equal")], [1, 1, 1])
        self.assertEqual(v.errors(0, 0, 0)["undefined"], "empty_denominator")
        with self.assertRaises(ValueError):
            v.errors(0, 1, 0)

    def test_whole_groups_and_exclusions(self):
        rows = [
            dict(condition=c, draw=d, clips=1, groups={k: v.errors(0, 0, 0) for k in e.LABELS})
            for c in ("C14", "C2", "C6")
            for d in (1, 2, 3)
        ]
        rows[-1]["groups"]["J_relative"] = v.errors(2, 1, 3)
        table, excluded = v.summarize(e.BIAS, rows)
        self.assertEqual(list(table), ["C14", "C6"])
        self.assertEqual(list(excluded), ["C2"])
        self.assertEqual([len(t) for t in table.values()], [8, 8])
        with self.assertRaisesRegex(ValueError, "缺轮"):
            v.summarize(e.BIAS, rows[:-1])
        data = dict(query=e.BIAS, table=table, order=list(table), excluded=excluded, rounds=rows)
        title = tables.caption(data)
        tex = tables.render(data, title)
        cells = tables.check(data, title, tex)
        self.assertEqual(cells["C14/B_angle"][1]["displayed"], "—")
        self.assertEqual(cells["C6/J_relative"][3]["displayed"], "+1.000")
        with self.assertRaises(ValueError):
            tables.check(data, title, tex.replace("rad", "px"))
        data["table"]["C6"]["J_relative"]["delta"]["mean"] = 2
        with self.assertRaisesRegex(ValueError, "第 4 列"):
            tables.check(data, title, tables.render(data, title))


if __name__ == "__main__":
    unittest.main()
