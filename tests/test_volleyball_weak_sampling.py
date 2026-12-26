"""弱监督方案只核对已封存统计和策略，不需要人体帧、识别标签或原始数据包。"""

from copy import deepcopy
from fractions import Fraction
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml


policy = import_module("experiments.volleyball-weak.sampling.policy")


def synthetic():
    counts = list(range(100, 117))
    rates = [Fraction(1, c) for c in counts]
    return dict(counts=counts, exceed=[1] * 17, frequencies=list(map(float, rates)),
                weights=[float(f / sum(rates)) for f in rates])


class WeakSamplingTest(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((policy.HERE / "selection.yaml").read_bytes())

    def test_choice_and_uniform_isolation(self):
        policy.check_selection(self.config)
        for key, value in (("selected_quantile", "P99.8"), ("target", "WS-20"),
                           ("population", "train_same_id"), ("same_id", "sampling")):
            with self.assertRaises(ValueError):
                policy.check_selection({**self.config, key: value})
        for arm in ("position_uniform", "fs_p999"):
            bad = deepcopy(self.config)
            bad["arms"][arm]["weights"] = [1.0 / 17] * 17
            with self.assertRaises(ValueError):
                policy.check_selection(bad)

    def test_frequencies_are_not_raw_hit_shares(self):
        source = synthetic()
        weights = policy.exact(source)
        self.assertEqual(sum(weights), 1)
        self.assertGreater(weights[0], weights[-1])
        with self.assertRaises(ValueError):
            policy.exact({**source, "weights": [1.0 / 17] * 17})
        for field in ("counts", "exceed"):
            bad = deepcopy(source)
            bad[field][0] = 0
            with self.assertRaises(ValueError):
                policy.exact(bad)

    def test_replay_rejects_altered_export(self):
        ws = dict(synthetic(), threshold_D=10, above=17, same=1, changed=16, unclear=0)
        fs = dict(synthetic(), threshold=1, weights_id="test")
        src = (self.config, ws, fs, {})
        with patch.object(policy, "sources", return_value=src), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, data in policy.build().items():
                (folder / name).write_bytes(data)
            policy.verify(folder)
            path = folder / "policy.json"
            arms = json.loads(path.read_bytes())["arms"]
            self.assertEqual(arms["position_uniform"], {"method": "position_uniform"})
            self.assertNotIn("threshold", arms["fs_p999"])
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Output changed"):
                policy.verify(folder)

    @unittest.skipUnless((policy.FS / "registration.json").exists(), "Local FS training evidence")
    def test_sealed_training_replay(self):
        config, ws, fs, hashes = policy.sources()
        self.assertEqual(sum(ws["counts"]), 15929506)
        self.assertEqual((ws["same"], ws["changed"], ws["unclear"]), (0, 15929, 1))
        self.assertEqual(sum(fs["exceed"]), 8821)
        self.assertEqual(len(policy.exact(fs)), 17)
        self.assertFalse(any("validation" in name or "test" in name for name in hashes))
        self.assertEqual(config["selected_quantile"], "P99.9")
        policy.verify(policy.DEST)
