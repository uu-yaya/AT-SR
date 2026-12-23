"""通过实际验证片段核对 B、完整 SCG、OFMR 和正式特征构建。"""
from pathlib import Path
import os
import unittest
import numpy as np

from utils.experiment import formal_recover as rec
from utils.experiment.formal_pairs import iter_public
from atsr.pipeline import repair_window
from utils.io import bits

def upstream(obs):
    paired = repair_window(obs["xy"],observed=obs["observed"],occupied=obs["occupied"])
    z = dict(vars(paired.pad), token=np.asarray(obs["token"]), scheme=np.asarray("B"),
             source_frames=obs["frames"], persons=obs["persons"])
    full = dict(token=obs["token"],xoff=paired.after_offsets,accepted=paired.offset_accepted)
    return paired,z,full


@unittest.skipUnless(os.environ.get("ATSR_FORMAL_PAIR_ROOT"),"requires verified validation")
class Recovery(unittest.TestCase):
    def observation(self,c):
        return next(iter_public(Path(os.environ["ATSR_FORMAL_PAIR_ROOT"]),"validation",c,
                                1 if c!="C0" else None))

    def test_real_windows(self):
        for c in ("C0","C5","C14"):
            obs=self.observation(c)
            expected,z,full=upstream(obs)
            r=rec.predict_window(obs,z,full,c=="C5")
            self.assertEqual(set(r),rec.fields(c))
            self.assertTrue(np.array_equal(r["B"],expected.coordinates))
            self.assertTrue(np.array_equal(r["remaining"],expected.M_remain))
            data,_,_=rec.render(r,obs)
            self.assertEqual(bits(data["pre"]),r["feature_hashes"][0,0])
            if c=="C14":
                self.assertTrue(r["skip"])
                self.assertTrue(r["remaining"].any())

    def test_reject_drift(self):
        obs=self.observation("C5")
        expected,z,full=upstream(obs)
        with self.assertRaises(ValueError):
            rec.predict_window(obs,z,dict(full,token="wrong"),True)
        r=rec.predict_window(obs,z,full,True)
        r["feature_hashes"][0,0]="bad"
        with self.assertRaises(ValueError):
            rec.render(r,obs)
        with self.assertRaises(ValueError):
            next(rec.iter_recovered(Path("."),"C4",1))

    def test_endpoint_cancellation(self):
        from atsr.pad import detect_window
        obs=self.observation("C0")
        x=obs["xy"].copy()
        x[7:12,0,10]=0.
        x[6,0,10]=[180.,20.]
        x[12,0,10]=[50.,20.]
        z=dict(vars(detect_window(x)))
        z["alarm"]=np.zeros_like(z["alarm"])
        z["alarm"][[4,10],0,10]=True
        xoff=x.copy()
        xoff[[6,12],0,10,0]=[126.66666666666667,103.33333333333333]
        accepted=rec.full_alarm(z)
        a,b=[rec.ofmr.recover(z,xoff,accepted,m) for m in ("M-A","M-B")]
        check=rec.ofmr.compare_recovery(a,b)
        self.assertEqual(int(check["used_modified"].sum()),5)
        self.assertEqual(int(check["changed"].sum()),4)
        self.assertEqual(a["coordinates"][9,0,10,0],b["coordinates"][9,0,10,0])
