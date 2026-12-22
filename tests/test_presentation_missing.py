"""图 19 只在手算掩码、位置和分量上核验。无需权重、预测或真实标签。"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utils.io import read
from utils.experiment import presentation as view
from utils.experiment.scoring import (
    presentation_missing as missing,
    presentation_missing_plot as plot,
    presentation_missing_values as values,
    presentation_residual_evidence as ev,
)


class Boundaries(unittest.TestCase):
    def track(self, start, length=5):
        mask = np.zeros(ev.POINT_SHAPE, bool)
        mask[start : start + length, 0, 3] = True
        ok = ev.defined(np.ones(12, bool))
        return mask, ~mask, ok, list(range(12))

    def test_13_vs_14_and_last_displacement(self):
        self.assertEqual(values.gaps(*self.track(13))[0], [[0, 3, 13]])
        mask, obs, ok, slots = self.track(14)
        good, rejected = values.gaps(mask, obs, ok, slots)
        self.assertFalse(good)
        self.assertEqual(rejected[0]["reason"], "boundary_outside_0_17")
        self.assertTrue(mask[18, 0, 3] and obs[19, 0, 3])
        self.assertTrue(ok[1, 0, 17, 3])
        self.assertFalse(ok[1, 0, 18, 3] or ok[3, 0, 18, 3])

    def test_exact_length_and_both_horizontal_streams(self):
        for start, length in [(0, 5), (4, 4), (5, 6), (15, 5)]:
            self.assertFalse(values.gaps(*self.track(start, length))[0])
        for lane in (1, 3):
            for boundary in (0, 5):
                mask, obs, ok, slots = self.track(1)
                ok[lane, 0, boundary, 3] = False
                self.assertFalse(values.gaps(mask, obs, ok, slots)[0])
        mask, obs, ok, slots = self.track(1)
        obs[6, 0, 3] = False
        self.assertFalse(values.gaps(mask, obs, ok, slots)[0])

    def test_order_by_original_slot_then_joint_not_time(self):
        mask, obs, ok, slots = self.track(1)
        slots[0], slots[1] = 1, 0
        mask[11:16, 1, 4] = mask[9:14, 1, 5] = True
        self.assertEqual(values.gaps(mask, ~mask, ok, slots)[0], [[0, 4, 11], [0, 5, 9], [1, 3, 1]])

    def test_valid_zero_motion_and_no_last_motion(self):
        mask, obs, ok, slots = self.track(7)
        x = np.ones((*ev.POINT_SHAPE, 2))
        lab = np.ones(ev.POINT_SHAPE, bool)
        xyz = dict(xy=x, observed=lab)
        raw = dict(xy=x, observed=obs)
        full = dict(fill_coordinates=x, fill_post_valid=lab)
        groups = {}
        for key, take in (
            ("enter", obs[:-1] & ~obs[1:]),
            ("inside", ~obs[:-1] & ~obs[1:]),
            ("leave", ~obs[:-1] & obs[1:]),
            ("other", obs[:-1] & obs[1:]),
        ):
            idx = np.argwhere(take).tolist()
            d = np.linalg.norm(np.diff(np.where(obs[..., None], x, 0.0), axis=0), axis=-1)
            groups[key] = dict(
                indices=idx,
                n=len(idx),
                remaining=[],
                unfilled=0,
                displacement_px=dict(
                    clean=[0.0] * len(idx), raw=d[take].tolist(), full=[0.0] * len(idx)
                ),
            )
        pairs, dist = values.pairs(xyz, raw, full, dict(total=int(lab[:-1].sum()), groups=groups))
        self.assertTrue(pairs[18, 0, 3])
        self.assertEqual(dist["clean"][18, 0, 3], 0.0)
        self.assertFalse(ok[1, 0, 18, 3])
        self.assertGreater(plot.limit(0), 0)


class Components(unittest.TestCase):
    def setUp(self):
        self.valid = np.zeros(ev.SHAPE, bool)
        self.point = (0, 0, 11)
        self.occupied = np.ones(12, bool)
        self.graph = values.layout()

    def select(self):
        return values.choose_components(self.valid, self.point, self.occupied, self.graph)

    def test_priority_fallback_and_unrelated(self):
        x = self.valid
        x[0, 2, 0, 11] = x[1, 1, 0, 11] = x[3, 0, 0, 13] = True
        x[0, 0, 0, 11] = x[2, 0, 0, 11] = x[0, 0, 0, 5] = True
        self.assertEqual(self.select(), [(0, 2, 0, 11), (1, 1, 0, 11), (3, 0, 0, 13)])
        x[1] = x[3] = False
        self.assertEqual(self.select(), [(0, 2, 0, 11), (0, 0, 0, 11), (2, 0, 0, 11)])
        x[:] = False
        x[0, 0, 0, 5] = True
        self.assertFalse(self.select())

    def test_node_before_frame_before_channel_ball_last(self):
        self.point = (1, 0, 10)
        self.valid[3, 0, 0, 17] = True
        self.valid[3, 0, 1, 10] = True
        self.valid[3, 1, 0, 10] = True
        self.assertEqual(self.select(), [(3, 1, 0, 10)])
        self.valid[3, 0, 0, 10] = True
        self.assertEqual(self.select(), [(3, 0, 0, 10)])
        self.valid[3, :, :, 10] = False
        self.assertEqual(self.select(), [(3, 0, 0, 17)])

    def test_same_value_retained_and_manual_reference(self):
        pts = np.ones((*ev.POINT_SHAPE, 2))
        m = np.zeros(ev.POINT_SHAPE, bool)
        m[self.point] = True
        full = dict(
            fill_post_valid=~m,
            fill_M_remain=m,
            fill_coordinates=np.where(m[..., None], 0.0, pts),
            pre=np.zeros((*ev.SHAPE, 1)),
            post=np.zeros((*ev.SHAPE, 1)),
        )
        clean = dict(xy=pts, frames=np.arange(90, 110), persons=np.arange(12))
        idx = (1, 0, 0, 11)
        ref = np.zeros(ev.SHAPE)
        ref[idx] = -2.0
        row = values.component(idx, clean, full, m, ref, self.graph)
        self.assertFalse(row["changed"])
        self.assertEqual(
            [row["pre"], row["post"], row["ae_pre"], row["ae_post"]], [0.0, 0.0, 2.0, 2.0]
        )
        self.assertEqual(row["source_frames"], [90, 91])
        self.assertTrue(row["human"][0]["remaining"])


class Scope(unittest.TestCase):
    def test_first_round_and_location(self):
        roster = [["synthetic", 5, 100], ["synthetic", 4, 110], ["synthetic", 4, 100]]
        hit = dict(candidate=dict(point=[0, 2, 3]))
        miss = dict(candidate=None)
        rounds = [
            dict(draw=d, templates=r)
            for d, r in enumerate([[miss, miss], [hit, miss], [hit, hit]], 1)
        ]
        chosen = missing.choose(rounds, roster, [0, 0, 1])
        self.assertEqual((chosen["draw"], chosen["member"]), (2, 1))
        self.assertEqual([r["qualified"] for r in rounds], [0, 2, 3])

    def test_legal_omission_and_corruption(self):
        def sample(panel, *args):
            return dict(
                selected={"point": [0, 3, 1]} if panel == "19a" else None,
                reason=None if panel == "19a" else "no_evaluable_component",
                source={},
                pieces={},
                cases={},
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(missing, "rebuild", side_effect=sample),
            patch.object(plot, "draw", return_value={}) as draw,
        ):
            result = missing.export(Path(tmp), missing.QUERY, None, None, None, None)
            self.assertEqual(result["panels"]["19b"]["status"], "omitted")
            self.assertEqual(list(draw.call_args.args[1]), ["19a"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(missing, "rebuild", side_effect=[sample("19a"), ValueError("坏件")]),
            patch.object(plot, "draw") as draw,
        ):
            with self.assertRaisesRegex(ValueError, "19b"):
                missing.export(Path(tmp), missing.QUERY, None, None, None, None)
            self.assertFalse(draw.called)
            self.assertEqual(list(read(Path(tmp) / missing.QUERY / "detail.json")), ["19a"])

    def test_fixed_single_panel_and_scopes(self):
        self.assertEqual(
            [len(missing.rc.expand(names)) for names in missing.NAMES.values()], [10, 7]
        )
        with tempfile.TemporaryDirectory() as tmp:
            for uid in ("all", view.MAIN):
                with self.assertRaisesRegex(ValueError, "panel"):
                    view.export(Path(tmp), uid, panel="19a")
            out = Path(tmp)
            with (
                patch.object(view, "available", return_value=True),
                patch.object(view, "dependencies", return_value=set()),
                patch.object(view, "generate", return_value=dict(scope="training-summary-Verify")),
            ):
                view.export(out, "motion-tail", receipt=Path("x"), receipt_sha256="a" * 64)
                self.assertEqual(read(out / "index.json")["mode"], "training-summary-Verify")
        with self.assertRaises(FileNotFoundError):
            view.check_stage("missing-examples", "atsr.pad.verify.v1")
