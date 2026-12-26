"""不需要下载数据或模型权重的 NBA 特征回归测试。"""
import unittest

import numpy as np

from mpgcn.dataset.atsr_feeders.nba import build_features, nba_graph
from mpgcn.dataset.atsr_feeders.nba_rmfm import dependency_mask
from mpgcn.dataset.atsr_feeders.nba_visibility import recover_visibility
from mpgcn.dataset.nba_feeder import NBA_Feeder


class NBAFeatures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261226)
        self.pose = rng.random((72, 12, 17, 3))
        self.pose[..., :2] *= 500
        self.objects = rng.random((72, 2, 3))
        self.remain = np.zeros((72, 12, 17), bool)
        self.g = nba_graph()

    def native(self, pose):
        # 只调用作者的取样方法。内存中放一份合成输入，不打开标签文件。
        f = NBA_Feeder.__new__(NBA_Feeder)
        f.graph, f.conn, f.center = self.g.graph, self.g.connect_joint, self.g.center
        f.num_node, f.num_person, f.M = 228, 12, 12
        f.inputs, f.input_dims, f.processing, f.window = 'JVBM', 3, 'default', [0, 72]
        f.ball = f.net = True
        f.datashape = f.get_datashape()
        f.data, f.object_data, f.label = pose[None], self.objects[None], [(None, None)]
        return f[0][0]

    def build(self, remaining=None):
        return build_features(self.pose[..., :2], self.pose[..., 2], self.objects, remaining)

    def test_empty_slot_and_valid_zero_do_not_trigger_masking(self):
        self.pose[:, 3] = 0
        self.pose[3, 4, 8] = 0
        self.pose[8, 5, 0, 2] = 0
        expected = self.native(self.pose)
        np.testing.assert_array_equal(self.build(), expected)
        np.testing.assert_array_equal(self.build(self.remain), expected)

    def test_dependency_oracle_including_objects_and_last_two_frames(self):
        m = self.remain
        m[0, 0, 0] = m[35, 2, 10] = m[69:, 6, 8] = m[71, 7, 4] = True
        m[:, 3, 1] = True
        self.pose[m] = 0
        marked = self.pose.copy()
        marked[m] = np.nan
        expected = self.native(marked)
        dep = dependency_mask(m, self.g.center, self.g.connect_joint)
        np.testing.assert_array_equal(dep, np.isnan(expected))
        self.assertFalse(dep[[1, 3], :, 70:].any())
        self.assertTrue(dep[0, 3:, 0, 17:19].all())
        self.assertTrue(dep[2, :, 35, 2*19+17].all())
        self.assertFalse(dep[2, :, 35, 2*19+18].any())
        self.assertFalse(dep[0, :3, :, 17::19].any())
        self.assertFalse(dep[0, :3, :, 18::19].any())
        expected[dep] = 0
        expected[2, 3:][dep[2, 3:]] = np.pi/2
        np.testing.assert_array_equal(self.build(m), expected)

    def test_missing_wrist_affects_score_differences_not_ball_observations(self):
        self.remain[35, 0, 10] = True
        self.pose[35, 0, 10] = 0
        pre, post = self.build(), self.build(self.remain)
        for i in [(0, 5, 35, 10), (1, 2, 34, 10), (1, 5, 33, 10),
                  (2, 2, 35, 17), (3, 2, 35, 17), (3, 5, 33, 17)]:
            self.assertNotEqual(pre[i + (0,)], 0)
            self.assertEqual(post[i + (0,)], 0)
        np.testing.assert_array_equal(post[2, 3:, 35, 17], np.pi/2)
        np.testing.assert_array_equal(post[0, :3, :, 17:19, 0], self.objects.transpose(2, 0, 1))
        np.testing.assert_array_equal(post[:, :, :, 19:], pre[:, :, :, 19:])

    def test_scheme_b_observations_only_and_no_endpoint(self):
        observed = np.ones_like(self.remain)
        observed[[0, 3, 4, 71], 0, 7] = False
        observed[:, 0, 8] = False
        observed[:, 1] = False
        self.remain[:, 0, 8] = True
        valid = observed.copy()
        valid[:, 0, 7] = True
        # 一份仅含写回行的模拟端点记录，未写回和空槽均不得读回分数。
        status = dict(observed=observed, post_valid=valid, M_remain=self.remain,
                      idx=np.array([[0, t, 0, 7] for t in (0, 3, 4, 71)]),
                      written=np.ones(4, bool), left=np.array([-1, 2, 2, 70]),
                      right=np.array([1, 5, 5, -1]))
        v = self.pose[..., 2].copy()
        v[[1, 2, 5, 70], 0, 7] = [.1, .2, .8, .9]
        scores = recover_visibility(v, status)
        np.testing.assert_allclose(scores[[0, 3, 4, 71], 0, 7], [.1, .4, .6, .9])
        np.testing.assert_array_equal(scores[observed], v[observed])
        np.testing.assert_array_equal(scores[~valid], 0)
        v[~observed] = 0
        np.testing.assert_array_equal(scores, recover_visibility(v, status))
        status['left'][2] = 3
        with self.assertRaises(ValueError):
            recover_visibility(v, status)

    def test_bad_input_rejected(self):
        for bad in (self.remain[:20], self.remain.astype(int)):
            with self.assertRaises(ValueError):
                self.build(bad)
        for invalid in (-.1, 1.001, np.nan):
            self.pose[0, 0, 0, 2] = invalid
            with self.assertRaises(ValueError):
                self.build()
