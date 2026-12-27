"""局部口径、跨阶段实测索引与端点独立重算。全程不用活动类别。"""
from math import fsum
import os
from pathlib import Path
import unittest
import numpy as np

from utils.experiment import formal_local as api
from utils.experiment import formal_local_metrics as m
from utils.experiment import formal_local_source as source
from utils.io import sha


def mask():
    return np.zeros((20,12,17),bool)


def visible():
    x=mask()
    x[:,0]=True
    return x


def occ():
    return np.arange(12)==0


class LocalMetrics(unittest.TestCase):
    def test_reference_ball_and_time_boundaries(self):
        seen=visible()
        seen[9,0,12]=False
        ball=np.arange(20)!=17
        valid=m.verify_scope(seen,occ(),ball)
        self.assertFalse(valid[:, :, :, 18:].any())
        self.assertFalse(valid[[1,3],:,18:].any())
        self.assertTrue(valid[1,0,17,12])
        self.assertFalse(valid[1,2,7,12])
        self.assertTrue(valid[1,0,7,12])
        self.assertFalse(valid[0,0,17,17])
        self.assertFalse(valid[1,0,16,17])
        self.assertFalse(valid[1,2,15,17])
        self.assertTrue(valid[1,2,16,17])
        self.assertTrue(valid[1,0,16,0])

    def test_mask_overlap(self):
        y=dict(reference_observed=visible(),missing=mask(),offset=mask())
        y['offset'][4,0,5]=True
        y['missing'][5,0,5]=True
        obs=dict(occupied=occ(),ball=np.ones((41,2)))
        ft={key:np.zeros(api.SHAPE,float) for key in (api.CLEAN,api.RAW,api.FULL)}
        ft[api.RAW][1,0,4,5]=2.
        ft[api.FULL][1,0,4,5]=1.
        detail,data=m.bias_states(ft,obs,y,'C5')
        hit=api.unpack(data['hit_bits'])
        off=api.unpack(data['offset_only_bits'])
        self.assertFalse(np.any(hit&off))
        self.assertTrue(hit[1,0,4,5])
        self.assertFalse(off[1,0,4,5])
        self.assertTrue(off[1,2,4,5])
        self.assertEqual(detail['groups']['V_1']['sum_pre'],2.)
        self.assertEqual(detail['groups']['V_1']['offset_only_sum_pre'],0.)
        self.assertEqual(detail['unchanged'],detail['count']-1)

    def test_pairs_keep_last_self_and_zero(self):
        seen=visible()
        shown=seen.copy()
        shown[16:19,0,0]=False
        xy=np.zeros((*seen.shape,2))
        xy[:,0,:,0]=5
        y=dict(reference=xy,reference_observed=seen)
        r=dict(B=xy,post_valid=seen)
        row,arr=m.pairs(dict(xy=xy,observed=shown),y,r)
        self.assertEqual(row['total'],19*17)
        self.assertEqual(arr['pair_status'][15:,0,0].tolist(),[0,1,1,2])
        self.assertEqual(arr['pair_displacements'][1,15:,0,0].tolist(),[5,0,0,5])
        self.assertEqual(row['groups']['leave']['displacement']['full'],0.)

    def test_observed_changed_strict(self):
        ok=visible()
        x=np.zeros((*ok.shape,2))
        y=x.copy()
        y[:2,0,0,0]=[api.EPS,1.1*api.EPS]
        accepted=mask()
        accepted[:2,0,0]=True
        a=m.observed_cost(x,ok,(y,accepted,y,mask()))
        self.assertEqual(a["modified"],[[1,0,0]])
        self.assertEqual(a["unchanged"],[[0,0,0]])
        self.assertEqual(a["n"],340)

    def test_fp32_and_nonfinite(self):
        y=np.array([api.EPS/2],np.float32)
        x=np.zeros_like(y)
        info=dict(changed=0,different=True,maxdiff=float(y.max()))
        result,change=m.component_change(x,y,info)
        self.assertFalse(result["input"])
        self.assertTrue(result["sub_tolerance_only"])
        self.assertFalse(change.any())
        with self.assertRaises(ValueError):
            m.component_change(x.astype(float),y.astype(float),info)
        with self.assertRaises(ValueError):
            m.component_change(x,np.array([np.nan],np.float32),info)

    def test_candidate_visibility_independent_of_feature(self):
        ids=np.array([[0,2,0,1],[0,4,0,1],[0,5,0,1]])
        a=dict(idx=ids,available=np.array([True,True,False]),
               candidate_xy=np.array([[2.,0],[1.,0],[np.nan,np.nan]]))
        b=dict(idx=ids,available=np.array([False,True,True]),
               candidate_xy=np.array([[np.nan,np.nan],[2.,0],[0.,0]]))
        row=m.movement(api.ITRC,dict(local=ids[:,1:].tolist()),np.array([False]),{},a,b,None)
        self.assertEqual([row[k] for k in ("only_adjacent","only_independent","coordinate")],[1,1,1])
        self.assertEqual(row["count"],3)

    def test_opposite_endpoints_cancel(self):
        shown=visible()
        shown[9,0,1]=False
        xy=np.zeros((*shown.shape,2))
        corrected=xy.copy()
        corrected[[8,10],0,1,0]=[2,-2]
        l,r,w=(np.zeros_like(shown,dtype=t) for t in (int,int,float))
        l[9,0,1],r[9,0,1],w[9,0,1]=8,10,.5
        missing=visible()&~shown
        rec=dict(A=xy,B=xy,xoff=corrected,write=missing,left=l,right=r,right_weight=w)
        obs=dict(occupied=occ(),observed=shown,xy=xy)
        row,data=m.endpoints(obs,dict(missing=missing),rec,
                             dict(flags=np.array([[True,True,True,False]])))
        self.assertEqual(row["modified_endpoints"],2)
        self.assertEqual(row["used"],1)
        self.assertEqual(row["changed"],0)
        self.assertEqual(row["both_changed_unchanged"],1)
        self.assertEqual(data["gap_weights"].tolist(),[[.5,.5]])

    def test_point_states_invalid_and_clip_sign(self):
        off=mask()
        points=[[0,0,i] for i in (0,1,2,4,3)]
        off[:5,0,0]=True
        xy=np.zeros((*off.shape,2))
        xin=xy.copy()
        xin[:5,0,0,0]=2
        xrep=xin.copy()
        xrep[3:5,0,0,0]=[.5,1.5]
        y=dict(reference=xy,scale=np.ones(12),offset=off)
        scg=dict(idx=np.array([[0,j,0,0] for j in range(1,5)]),
                 available=np.array([False,True,True,True]))
        rec=dict(accepted=mask(),alarm=mask(),B=xrep)
        rec["alarm"][1:5,0,0]=True
        rec["accepted"][3:5,0,0]=True
        row,data=m.offsets(dict(xy=xin),y,scg,rec,({},points))
        self.assertEqual(row['states'],dict(missed=1,unavailable=1,rejected=1,accepted=2))
        self.assertEqual(row['delta'],-.4)
        self.assertEqual(row['local_indices'],[3,4])
        self.assertEqual(row['selected'],4)
        self.assertEqual(data['off_position'][:,0].tolist(),[0,1,2,4,3])
        y["scale"][0]=0
        row,data=m.offsets(dict(xy=xin),y,scg,rec,({},points))
        self.assertIsNone(row['delta'])
        self.assertIsNone(row['selected'])
        self.assertEqual(row['invalid_scale'],5)


@unittest.skipUnless(os.environ.get("ATSR_LOCAL_ROOT"),"需挂载已封存的正式记录")
class FormalRead(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ["ATSR_LOCAL_ROOT"])
        self.digest="d8a39a751d746faba480210f77f83da5b6e71167bff15526994dc340074ca80c"
        self.summary=api.summary(self.root,self.digest)

    def test_tables_and_all_branches(self):
        with self.assertRaises(ValueError):
            api.summary(self.root,"0"*64)
        for name,pin in self.summary["files"].items():
            self.assertEqual(sha(self.root/"tables"/name),pin)
        methods=0
        for key,v in self.summary["versions"].items():
            c,d=v['condition'],v['draw']
            raw=api.raw_rows(self.root,c,d,self.digest)
            self.assertEqual(len(raw),1337)
            data=api.detail(self.root,c,d,1336,digest=self.digest)
            for branch in v["methods"]:
                r=api.project(raw[-1],branch)
                self.assertEqual(r["index"],1336)
                if "mask_field" in r:
                    self.assertEqual(api.unpack(data[r["mask_field"]]).sum(),r["changed_count"])
                methods+=1
            for name,counts in v["ablations"].items():
                items=[r['ablations'][name] for r in raw]
                for attr in ("local","input"):
                    self.assertEqual([i for i,x in enumerate(items) if x[attr]],counts["indices"][attr])
        self.assertEqual(methods,99)

    def test_per_point_bindings(self):
        for c in ("C5","C6"):
            for d in (1,2,3):
                picked=next(api.iter_rows(self.root,c,d,api.FULL,digest=self.digest))
                details=api.detail(self.root,c,d,picked["index"],digest=self.digest)
                rows=list(api.offset_rows(picked,details))
                nme=picked["nme_off"]
                self.assertEqual(len(rows),nme["count"])
                self.assertEqual(fsum(-r["gain"] for r in rows)/len(rows),nme["delta"])
                self.assertEqual([r["order"] for r in rows if r["status"]=="accepted"
                    and r["gain"]>api.EPS and r["displacement_px"]>api.EPS],nme["local_indices"])
                self.assertEqual(len(details["gap_A"]),picked["gfr"]["numerator"])


if __name__=="__main__":
    unittest.main()
