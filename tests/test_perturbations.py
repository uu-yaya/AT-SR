from pathlib import Path
import tempfile
import unittest

import numpy as np
from evaluation.io import mapped, read
from experiments.f1.generate_inputs import generate


class PairedInputTests(unittest.TestCase):
    def test_shared_positions_directions_and_gap_masks(self):
        examples=Path(__file__).resolve().parents[1]/"examples/volleyball"
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"trial"
            generate(run,examples/"development_clean.npy",examples/"development_ball.npy",
                     examples/"development_roster.json","development")
            seal=read(run/"receipts/inputs_frozen.json")
            self.assertEqual(len(seal["versions"]),22)
            self.assertEqual(seal["seed"],27001)
            self.assertEqual(sum(map(len,seal["failures"].values())),0)
            inp=run/"inputs"; raw=mapped(inp/"P0.npy")
            for draw in (1,2,3):
                def case(n):return mapped(inp/f"P{n}_s{draw}.npy")
                with np.load(run/"evaluation_only"/f"s{draw}.npz") as truth:
                    hit=truth["weighted"].any(axis=-1)
                    self.assertFalse((hit & (truth["S10"]|truth["P20"])).any())
                    np.testing.assert_array_equal(case(3)[hit],case(7)[hit])
                    np.testing.assert_array_equal(case(4)[hit],case(5)[hit])
                    np.testing.assert_array_equal(case(4)[hit],case(6)[hit])
                    np.testing.assert_allclose(case(4)[hit]-raw[hit],2*(case(3)[hit]-raw[hit]),atol=1e-12)
                    np.testing.assert_array_equal(case(1)[truth["S10"]],0.)
            with self.assertRaisesRegex(ValueError,"空的运行目录"):
                generate(run,examples/"development_clean.npy",examples/"development_ball.npy",
                         examples/"development_roster.json","development")
