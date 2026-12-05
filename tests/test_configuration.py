import unittest

from atsr.pad import get_parameters
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph


class FrozenConfigurationTests(unittest.TestCase):
    def test_detector_profiles_and_topology(self):
        self.assertEqual(get_parameters("PAD-G").threshold,1.330834063894972)
        self.assertEqual(get_parameters("PAD-G-High").threshold,0.9406527705749415)
        self.assertEqual(len(get_parameters("PAD-J").threshold),17)
        graph=volleyball_graph()
        self.assertEqual((len(graph.center),len(graph.connect_joint)),(216,216))
