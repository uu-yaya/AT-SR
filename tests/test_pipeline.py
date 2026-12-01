"""Portable acceptance tests. They run on constructed observations alone."""
import inspect
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from atsr import recognition_features, repair_window
from tests.frozen_features import four_streams
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph as _graph
from atsr.sor.selective_candidate_gate import gate


def skeleton(players=1):
    joint = np.arange(17, dtype=np.float64)
    pose = np.stack((100 + 3 * joint, 160 + 4 * joint), axis=-1)
    return np.broadcast_to(pose, (20, players, 17, 2)).copy()


class ReleaseTests(unittest.TestCase):
    def test_int_input_static_empty_slot_and_shapes(self):
        x = skeleton(2).astype(np.int32)
        x[:, 1] = 0
        before = x.copy()
        out = repair_window(x)
        np.testing.assert_array_equal(out.coordinates, before)
        np.testing.assert_array_equal(x, before)
        self.assertEqual(out.coordinates.dtype, np.float64)
        self.assertFalse(np.shares_memory(out.coordinates, x))
        self.assertFalse(out.offset_accepted.any() or out.M_remain.any())
        self.assertFalse(out.post_valid[:, 1].any())
        self.assertEqual(out.pad.parameters.threshold, 1.330834063894972)

    def test_selective_offset_then_same_endpoint_for_missing(self):
        x = skeleton()
        original = x[10, 0, 9].copy()
        x[10, 0, 9] += [2000, 0]
        x[11, 0, 9] = 0
        before = x.copy()
        out = repair_window(x)
        self.assertTrue(out.offset_accepted[10, 0, 9] and out.offset_changed[10, 0, 9])
        self.assertTrue(out.missing_recovered[11, 0, 9])
        self.assertEqual(out.missing_endpoints['left'].tolist(), [10])
        self.assertEqual(out.missing_endpoints['right'].tolist(), [12])
        np.testing.assert_array_equal(out.coordinates[[10, 11], 0, 9], np.tile(original, (2, 1)))
        self.assertFalse(np.array_equal(out.pad.temporary[11, 0, 9], original))
        np.testing.assert_array_equal(x, before)

    def test_observation_mask_edge_and_empty_occupied_trajectory(self):
        x = skeleton(2)
        valid = np.ones(x.shape[:-1], dtype=bool)
        valid[[0, 19], 0, 7] = False
        valid[:, 1, 8] = False
        result = repair_window(x, observed=valid, occupied=np.ones(2, dtype=bool))
        self.assertGreater(result.pad.reject, 0)
        self.assertFalse(result.offset_accepted.any())
        self.assertTrue(result.missing_recovered[[0, 19], 0, 7].all())
        self.assertTrue(result.M_remain[:, 1, 8].all())
        np.testing.assert_array_equal(result.post_valid, valid | result.missing_recovered)

    def test_nonfinite_preserved_and_other_track_can_recover(self):
        x = skeleton()
        x[3,0,4,0] = np.nan
        x[4,0,4] = 0
        x[7,0,8] = 0
        out = repair_window(x)
        self.assertEqual(out.pad.reject, 3)
        self.assertTrue(out.M_remain[4,0,4] and out.missing_recovered[7,0,8])
        self.assertFalse(out.post_valid[3,0,4] or out.offset_accepted.any())
        self.assertTrue(np.isnan(out.coordinates[3,0,4,0]))

    def test_finite_recovered_origin_is_valid(self):
        x = skeleton()
        x[8:11, 0, 9] = [[-10, 7], [0, 0], [10, -7]]
        x[:, 0, 3] = 0    # whole-track absence rejects offset detection
        out = repair_window(x)
        np.testing.assert_array_equal(out.coordinates[9,0,9], [0, 0])
        self.assertTrue(out.post_valid[9,0,9] and not out.M_remain[9,0,9])
        self.assertTrue(out.M_remain[:,0,3].all())

    def test_gate_cut_is_strict_and_uses_f3_then_f1(self):
        cut = 0.18359375
        ev = dict(available=np.array([1,1,1,1,1,0], bool),
                  limb_ext=np.array([cut,np.nextafter(cut,np.inf),np.nan,np.nan,np.nan,np.nan]),
                  head_ext=np.array([np.nan,np.nan,cut,1.,np.nan,np.nan]))
        accept, branch = gate(ev, 'G2', cut, 'F3', 'F1')
        np.testing.assert_array_equal(accept, [False,True,False,True,True,False])
        self.assertEqual(branch.tolist(), ['limb','limb','head_shoulders','head_shoulders','F1','unavailable'])

    def test_features_remaining_and_ball(self):
        x = skeleton(12)
        ball = np.arange(40, dtype=float).reshape(20, 2) + 1
        original_ball = ball.copy()
        complete = repair_window(x)
        actual = recognition_features(complete, ball)
        np.testing.assert_array_equal(actual, four_streams(x[None], ball[None], None, _graph())[0])
        self.assertEqual(actual.shape, (4, 4, 20, 216, 1))
        x[:, 0, 10] = 0
        partial = repair_window(x)
        masked = recognition_features(partial, ball)
        self.assertTrue(partial.M_remain[:, 0, 10].all())
        np.testing.assert_array_equal(masked[2, :2, :, 17, 0], 0)  # ball bone uses right wrist
        np.testing.assert_array_equal(masked[0, :2, :, 17, 0], ball.T)
        np.testing.assert_array_equal(ball, original_ball)

    def test_input_contract(self):
        self.assertEqual(list(inspect.signature(repair_window).parameters), ['coordinates','observed','occupied'])
        with self.assertRaises(ValueError):
            repair_window(skeleton()[:-1])
        with self.assertRaises(ValueError):
            repair_window(skeleton(), observed=np.ones((20,1,17), dtype=int))
        with self.assertRaises(ValueError):
            repair_window(skeleton(), occupied=np.zeros(1, dtype=bool))
        with self.assertRaises(ValueError):
            recognition_features(repair_window(skeleton()), np.ones((20,2)))

    def test_new_input_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = (Path(tmp) / name for name in ('window.npy', 'out.npz'))
            x = skeleton()
            x[10, 0, 9, 0] += 2000
            np.save(src, x)
            proc = subprocess.run([sys.executable, '-B', '-m', 'atsr', str(src), str(dst)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with np.load(dst, allow_pickle=False) as out:
                np.testing.assert_array_equal(out['coordinates'], repair_window(x).coordinates)
                self.assertEqual(str(out['version']), '1.0.0')
