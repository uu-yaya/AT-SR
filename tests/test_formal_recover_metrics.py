"""只读验证集的端点与掩码回归测试。"""
import os
from pathlib import Path
import unittest
import numpy as np
from tests.test_formal_recover import upstream
from utils.experiment import formal_recover as rec
from utils.experiment import formal_recover_metrics as metrics
from utils.experiment import formal_recover_score as score
from utils.experiment import formal_pairs as pairs
from utils.experiment.formal_pairs_replay import archive
from utils.experiment.formal_pairs_source import pinned
from utils.experiment.formal_recover_rules import VALIDATION


class Definitions(unittest.TestCase):
    def test_no_reference_scale(self):
        missing=np.zeros((3,1,1),bool)
        missing[1]=True
        observed=np.zeros((*missing.shape,2))
        p=observed.copy()
        p[0,0,0,0]=3
        end=np.full(missing.shape,-1)
        data=dict(left=np.where(missing,0,-1),right=end,write=missing,remaining=~missing & False,
                  xoff=p,A=p.copy(),B=p.copy())
        counts,arrays=metrics.gap_metrics(dict(xy=observed),data,
            dict(reference=observed,missing=missing,scale=np.array([0.])))
        agg=metrics.gap_totals([counts])
        self.assertEqual((agg["common"],agg["modified"],agg["excluded"],agg["share"]),(1,1,1,1.0))
        self.assertIsNone(agg["local_delta"])
        self.assertIsNone(agg["delta"])
        self.assertIsNone(agg["same_rate"])
        self.assertTrue(np.isnan(arrays["errors"]).all())
        self.assertIsNone(metrics.divide(0,0))
        self.assertEqual(metrics.divide(0,1),0)

    def test_median_order(self):
        data=[dict(token="a",draw=1,video=1,anchor=1,persons=[8,2])]
        arr=dict(idx=np.array([0,2]),point=np.array([[4,0,3],[5,1,4]]),
                 flags=np.ones((2,8),bool),errors=np.array([[1,2,1],[1,4,3]]),
                 endpoint_moves=np.ones((2,2)))
        self.assertEqual(score.index_gap(data,arr)["higher"]["point"],[2,4,5])


@unittest.skipUnless(os.environ.get("ATSR_FORMAL_PAIR_ROOT"),"requires verified validation")
class Validation(unittest.TestCase):
    def test_readouts(self):
        path=Path(os.environ["ATSR_FORMAL_PAIR_ROOT"])
        pin=pinned(path/"pins/validation.json",VALIDATION)
        gen=pinned(path/"pins/validation-generated.json",pin["generated"])
        batch=pinned(path/"pins/validation/0000.json",gen["chunks"][0])
        for c in ("C0","C5","C14"):
            d=None if c=="C0" else 1
            obs=next(pairs.iter_public(path,"validation",c,d))
            y=next(pairs.iter_truth(path,"validation",c,d))
            expected,z,gate=upstream(obs)
            r=rec.predict_window(obs,z,gate,True)
            if c!="C0":
                rel="private/"+("common" if c=="C14" else "weighted")+"/0000.json.zlib"
                item=archive(path/"validation"/rel,batch["files"][rel])[0]
                row,=[x for x in item["rows"] if x["input_id"]==obs["token"]]
                sparse=item["sparse"][0]
            counts,arr=metrics.gap_metrics(obs,r,y)
            metrics.gap_totals([counts])
            metrics.link18(obs,r,y,counts)
            if c=="C5":
                ordered=sparse["off_id"][row["off_id"]]["points"]
                matches=metrics.endpoint_metrics(obs,r,y,ordered)
                metrics.endpoint_totals([matches])
            elif c=="C14":
                metrics.mask_c14(obs,r,y,sparse["miss_id"][row["miss_id"]])
            data,_,_=rec.render(r,obs)
            f=dict(pre=data["pre"],post=data["post"],token=obs["token"])
            detail,packed=metrics.features(obs,r,y,f,c)
            self.assertEqual(len(packed["eligible"]),8640)
            score.to_bytes([dict(feature=detail,counts=counts)])
            agg=metrics.feature_totals([detail])
            if c=="C14":
                self.assertGreater(agg["artificial"],0)
            if c=="C0":
                self.assertEqual(agg["artificial"],0)
            if c=="C5":
                from utils.experiment.predict.rmfm import features
                x=features(obs["xy"],obs["observed"],~obs["observed"] & obs["occupied"][None,:,None],
                           obs["occupied"],obs["ball"][10:30])
                for k,v in (("raw","pre"),("mask","post")):
                    f[k]=x[v][[1,3],0,:18,:,0]
                sample,_=metrics.features(obs,r,y,f,"C2")
                b=sample["case"]
                if b["candidates"]:
                    self.assertEqual(len(b["series"]),19)
                    self.assertIsNone(b["series"][-1]["V_1"])
