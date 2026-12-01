import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml
from importlib.resources import files
from mpgcn import dataset
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from atsr import repair_window


class VolleyballFeederTests(unittest.TestCase):
    def test_registered_official_and_repaired_inputs(self):
        spec = yaml.safe_load(files("atsr.resources.volleyball").joinpath("effective_train_mps.yaml").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(19)
            xy = rng.normal(300, 40, size=(1,41,12,17,3))
            xy[:,17,0,3,:2] = 0
            ball = rng.normal(150,20,size=(1,41,1,3))
            for phase in ("train","eval"):
                np.save(root/f"{phase}_data.npy",xy)
                np.save(root/f"{phase}_object_data.npy",ball)
                with (root/f"{phase}_label.pkl").open("wb") as stream:
                    pickle.dump([(2,"development")],stream)
            cfg = dict(spec["dataset_args"],root_folder=tmp,object_folder=tmp,debug=False)
            orig = xy[0,10:30,:,:,:2]
            result = repair_window(orig)
            track = ball[0,10:30,0,:2]
            for mode in ("official","atsr"):
                feeders, shape, classes, *_ = dataset.create("volleyball", **cfg, pose_preprocessing=mode)
                value,y,name = feeders["eval"][0]
                expected = build_features(orig,track) if mode=="official" else build_features(result.coordinates,track,result.M_remain)
                np.testing.assert_array_equal(value,expected)
                self.assertEqual((list(value.shape),classes,y,name),(shape,8,2,"development"))

    def test_weak_window_not_advertised_as_supported(self):
        from mpgcn.dataset.atsr_feeders.volleyball import ATSRVolleyballFeeder, volleyball_graph
        with self.assertRaisesRegex(ValueError,"20 帧"):
            ATSRVolleyballFeeder(graph=volleyball_graph(),window=[0,41],inputs="JVBM",ball=True)
