import hashlib
from importlib.resources import files
import unittest

from atsr.pad import get_parameters
from experiments.f1.config import arms, protocol
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph


class FrozenConfigurationTests(unittest.TestCase):
    def test_detector_profiles_and_topology(self):
        self.assertEqual(get_parameters("PAD-G").threshold,1.330834063894972)
        self.assertEqual(get_parameters("PAD-G-High").threshold,0.9406527705749415)
        self.assertEqual(len(get_parameters("PAD-J").threshold),17)
        graph=volleyball_graph()
        self.assertEqual((len(graph.center),len(graph.connect_joint)),(216,216))

    def test_registered_splits_and_arm_counts(self):
        config,matrix,_=protocol()
        train=set(config["official_eval"]["training_video_ids"])
        test=set(config["official_eval"]["evaluation_video_ids"])
        self.assertEqual((len(train),len(test),len(train & test)),(39,16,0))
        self.assertTrue(set(config["historical_r2"]["development"]["videos"]) <= train)
        self.assertEqual(sum(len(r["primary_methods"].split("|")) for r in matrix.values()),98)
        self.assertEqual(sum(len(r["c3_ablations"].split("|")) for r in matrix.values()),66)
        self.assertEqual([k for k,r in matrix.items() if "P0_Ref" in arms(r)],["P0"])
