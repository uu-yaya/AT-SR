"""不调用识别器的实际局部指标。FP64 计算特征偏差，逐字节核对过的 FP32 统计输入变化。"""
from math import fsum
from collections import Counter
import numpy as np

from utils.io import bits,need
from .formal_local_source import (fv,EPS,GAP,MIX,OFFSET,FULL,RAW,CLEAN,NAIVE,MASK,MISS,
                                  ITRC,SCG,OFMR,RMFM)
from utils.readers.anatomy import torso_scales, COCO

PAIR_NAMES=("enter","inside","leave","other")
MOTION={"V_1","V_2","M_1","M_2"}
STATES={"clean":CLEAN,"raw":RAW,"mask":MASK,"full":FULL}
STATUS=("missed","unavailable","rejected","accepted")


def divide(a,b):
    return float(a)/b if b else None


def rate(a,b):
    n,m=int(a),int(b)
    need(0<=n<=m,"Count or denominator")
    return dict(numerator=n,denominator=m,rate=divide(n,m))


def distance(a,b):
    d=np.linalg.norm(a-b,axis=-1)
    need(np.isfinite(d).all(),"Nonfinite position")
    return d


def distribution(values):
    if not len(values):
        return None
    x=np.asarray(values,dtype=float)
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),
                p95=float(np.quantile(x,.95,method="linear")),max=float(x.max()))


def pack(x):
    return np.packbits(x,bitorder="little")


def observed_cost(x,visible,pose):
    source,accepted,final,write=pose
    d=distance(final,x)
    changed=(d>EPS)&visible
    need(not (changed&~accepted).any() and not (write&visible).any()
         and np.array_equal(source[visible],final[visible]),"Clean cost")
    return dict(n=int(visible.sum()),modified=np.argwhere(changed).tolist(),
                changed=int(changed.sum()),umr=divide(int(changed.sum()),int(visible.sum())),
                unchanged=np.argwhere(accepted & visible & ~changed).tolist(),
                distances=d[changed].tolist(),distance_px=distribution(d[changed]),
                local=bool(changed.any()),accepted=int((visible & accepted).sum()))


def component_change(x,y,proof):
    need(x.dtype==y.dtype==np.float32 and x.shape==y.shape,"FP32 comparison required")
    d=np.abs(x.astype(float)-y.astype(float))
    nonfinite=~np.isfinite(d)
    need(not nonfinite.any(),"Nonfinite input")
    changed=d>EPS
    any_change=bool(d.any())
    n=int(changed.sum())
    need((n,any_change,float(d.max()))==(proof["changed"],proof["different"],proof["maxdiff"]),
         "Compared feature discrepancy")
    return dict(input=bool(n),changed_count=n,nonfinite=int(nonfinite.sum()),maxdiff=float(d.max()),
                different=any_change,sub_tolerance_only=bool(any_change and not n),
                sub_tolerance_count=int(np.count_nonzero((d>0)&~changed))), changed


def movement(method,proof,changed,poses,scg,adj,r):
    info={}
    if method==ITRC:
        need(np.array_equal(scg["idx"],adj["idx"]),"Different ITRC indices")
        a,b=adj["available"],scg["available"]
        valid=a&b
        diff=a^b
        coord=distance(adj["candidate_xy"][valid],scg["candidate_xy"][valid])>EPS
        diff[valid]=coord
        idx=scg["idx"][diff,1:].tolist()
        need(idx==proof["local"],"ITRC positions")
        info.update(both_available=int(valid.sum()),coordinate=int(coord.sum()),
                    only_adjacent=int((a&~b).sum()),only_independent=int((b&~a).sum()))
    elif method==SCG:
        diff=distance(poses[method][0],poses[FULL][0])>EPS
        idx=np.argwhere(diff).tolist()
        need(np.flatnonzero(diff).tolist()==proof["local"],"SCG positions")
    elif method==OFMR:
        w0,w1=poses[method][-1],poses[FULL][-1]
        diff=(w0^w1)|((w0&w1)&(distance(poses[method][2],poses[FULL][2])>EPS))
        idx=np.argwhere(diff).tolist()
        need(np.flatnonzero(diff).tolist()==proof["local"],"OFMR positions")
        info["status_differences"]=int((w0^w1).sum())
    else:
        need(method==RMFM and np.array_equal(poses[method][2],poses[FULL][2]) and
             int(changed.sum())==r["changed_narrow"]==proof["local_count"],"RMFM positions")
        return dict(local=bool(changed.any()),count=int(changed.sum()),positions="changed_bits")
    return dict(local=bool(idx),count=len(idx),positions=idx,**info)


def offsets(obs,y,scg,rec,original):
    """以 P0 实际抽样顺序保留点级证据。先逐点作差再求均值，保留未检出和无候选。"""
    row,points=original
    loc=tuple(np.asarray(points,dtype=int).reshape(-1,3).T[[2,0,1]])
    offset=np.zeros_like(y["offset"])
    offset[loc]=True
    need(offset.sum()==len(points) and np.array_equal(offset,y["offset"]),"Offset membership")
    status=np.zeros_like(offset,dtype=np.int8)
    k=tuple(scg["idx"][:,1:].T)
    status[k]=np.where(scg["available"],2,1)
    status[rec["accepted"]]=3
    need(np.array_equal(status>0,rec["alarm"]) and not np.any((status==3)&~rec["accepted"]),
         "Offset status")
    s=status[loc]
    reference=y["reference"][loc]
    xin=obs["xy"][loc]
    xrep=rec["B"][loc]
    scale=y["scale"][loc[1]]
    valid=np.isfinite(scale)&(scale>0)
    moved=distance(xrep,xin)
    # 和 F11 的逐点二元范数运算顺序一致。避免均值舍入影响选例。
    values=np.full((len(s),3),np.nan)
    for i in np.flatnonzero(valid):
        before=float(np.linalg.norm(xin[i]-reference[i])/float(scale[i]))
        after=float(np.linalg.norm(xrep[i]-reference[i])/float(scale[i]))
        values[i]=before,after,before-after
    member=valid&(s==3)&(moved>EPS)&(values[:,2]>EPS)
    index=np.flatnonzero(member).tolist()
    if index:
        median=float(np.median(values[member,2]))
        selected=min(index,key=lambda i:(abs(values[i,2]-median),*points[i]))
    else:
        median=selected=None
    count=int(valid.sum())
    total=len(points)
    row=dict(total=total,count=count,invalid_scale=total-count,
             before=divide(fsum(values[valid,0]),count),after=divide(fsum(values[valid,1]),count),
             delta=divide(fsum(-values[valid,2]),count),local_indices=index,
             local_median=median,selected=selected,reason=None if count else "no evaluable offset",
             states=dict(zip(STATUS,np.bincount(s,minlength=4).tolist(),strict=True)),
             residual={k:float(fsum(values[valid&(s==i),1])) for i,k in enumerate(STATUS)})
    data=dict(off_position=np.column_stack(loc).astype(np.int16),off_state=s,
              off_reference=reference,off_xin=xin,off_xrep=xrep,off_scale=scale,
              off_distance=moved,off_errors=values)
    return row,data


def coordinate(base,obs,y,rec,scg,sparse,link):
    scales,_=torso_scales(y["reference"],y["reference_observed"],COCO)
    need(np.array_equal(scales,y["scale"]),"Reference scale")
    unperturbed=y["reference_observed"]&~(y["missing"]|y["offset"])
    moved=distance(rec["B"],obs["xy"])
    observed=obs["observed"]
    modified=(moved>EPS)&observed
    need(not np.any(modified&~rec["accepted"]),"Invalid observed write")
    use=modified&unperturbed
    mask=y["missing"]&rec["write"]
    valid=mask&(np.isfinite(scales)&(scales>0))[None,:,None]
    error=distance(rec["B"][valid],y["reference"][valid])/scales[np.nonzero(valid)[1]]
    off,data=offsets(obs,y,scg,rec,sparse)
    miss=dict(count=len(error),mean=divide(fsum(error),len(error)),unfilled=int((y["missing"]&~mask).sum()),
              invalid_scale=int((mask&~valid).sum()))
    identity={k:sparse[0][k] for k in ("miss_id","off_id","direction_id")}
    core=dict(nme_off=off,gfr=rate(mask.sum(),y["missing"].sum()),nme_miss=miss,
              umr=rate(use.sum(),unperturbed.sum()),modified_indices=np.argwhere(use).tolist(),
              modified_distances_px=moved[use].tolist(),distance_px=distribution(moved[use]),
              modified=int(modified.sum()),filled=int(rec["write"].sum()),
              native_filled=int((rec["write"]&~y["missing"]).sum()),
              local=bool(modified.any() or rec["write"].any()),**identity)
    loc=tuple(link["point"].T)
    need(np.array_equal(link["point"],np.argwhere(y["missing"])) and
         np.array_equal(link["flags"][:,0],mask[loc]) and np.array_equal(link["flags"][:,1],valid[loc])
         and np.allclose(error,link["errors"][link["flags"][:,1],1],rtol=0,atol=1e-13),
         "D11/P6 position or NME")
    data.update(miss_position=np.argwhere(valid).astype(np.int16),miss_errors=error)
    return core,data


def endpoints(obs,y,rec,link):
    """按原始观测重新定位两侧端点，保留每条边、去重后的反查索引与插值权重。"""
    all_missing=obs["occupied"][None,:,None]&~obs["observed"]
    loc=np.nonzero(all_missing)
    t,m,j=loc
    f=np.arange(20)[:,None]
    seen=obs["observed"][:,m,j]
    left=np.where(seen&(f<t),f,-1).max(0)
    right=np.where(seen&(f>t),f,20).min(0)
    right[right==20]=-1
    sides=np.column_stack([left,right])
    present=sides>=0
    both=present.all(1)
    written=present.any(1)
    w=present.astype(float)
    w[both,1]=(t[both]-left[both])/(right[both]-left[both])
    w[both,0]=1.-w[both,1]
    need(np.array_equal(rec["left"][loc],left) and np.array_equal(rec["right"][loc],right)
         and np.array_equal(w[:,1],rec["right_weight"][loc]) and
         np.array_equal(written,rec["write"][loc]),"OFMR endpoints and weights")
    i,k=np.nonzero(present)
    reverse=np.full_like(sides,-1,dtype=np.int32)
    flat=np.ravel_multi_index((sides[i,k],m[i],j[i]),all_missing.shape)
    unique,inv=np.unique(flat,return_inverse=True)
    ids=np.column_stack(np.unravel_index(unique,all_missing.shape))
    reverse[i,k]=inv.reshape(-1)
    moved=distance(rec["xoff"],obs["xy"])>EPS
    modified=moved[tuple(ids.T)]
    hit=np.zeros_like(present)
    hit[i,k]=modified[reverse[i,k]]
    used=hit.any(1)&written
    moved_fill=distance(rec["B"][loc],rec["A"][loc])>EPS
    change=written&moved_fill
    delta=np.zeros((len(t),2,2))
    point=sides[i,k],m[i],j[i]
    delta[i,k]=rec["xoff"][point]-obs["xy"][point]
    need(np.allclose((delta*w[...,None]).sum(1),rec["B"][loc]-rec["A"][loc],atol=1e-10,rtol=1e-12)
         and not (change&~used).any(),"Interpolation linear identity")
    art=y["missing"][loc]
    need(np.array_equal(used[art],link["flags"][:,2]) and np.array_equal(change[art],link["flags"][:,3]),
         "D11/Figure 18 point mismatch")
    counts=dict(endpoints=len(ids),missing=len(t),modified_endpoints=int(modified.sum()),used=int(used.sum()),
                changed=int(change.sum()),written=int(written.sum()),native=int((~art).sum()),
                artificial_used=int(used[art].sum()),artificial_changed=int(change[art].sum()),
                both_changed_unchanged=int((hit.all(1)&written&~change).sum()))
    data=dict(endpoint_position=ids.astype(np.int16),endpoint_modified=modified,
              gap_position=np.column_stack(loc).astype(np.int16),gap_links=reverse,
              gap_status=np.column_stack((~art,written,used,change)),gap_weights=w,
              gap_A=rec["A"][loc],gap_B=rec["B"][loc])
    return counts,data


def pairs(obs,y,r):
    """编码位移保留 0→1 至 18→19 全部 19 对，恢复后沿用受扰时的分组。"""
    seen=y["reference_observed"]
    valid=seen[:-1]&seen[1:]
    x=obs["observed"]
    a,b=x[:-1],x[1:]
    groups=(a&~b,~a&~b,~a&b,a&b)
    code=np.full_like(valid,-1,dtype=np.int8)
    for n,select in enumerate(groups):
        code[valid&select]=n
    remaining=~(r["post_valid"][:-1]&r["post_valid"][1:])
    values=[]
    for xy,ok in ((y["reference"],seen),(obs["xy"],x),(r["B"],r["post_valid"])):
        values.append(np.linalg.norm(np.diff(np.where(ok[...,None],xy,0.),axis=0),axis=-1))
    data=dict(pair_status=code,pair_residual=pack(remaining&valid),pair_displacements=np.stack(values))
    counts=dict(total=int(valid.sum()),groups={})
    for n,name in enumerate(PAIR_NAMES):
        use=code==n
        counts["groups"][name]=dict(n=int(use.sum()),unfilled=int((use&remaining).sum()),
            displacement={k:float(v[use].sum()) for k,v in zip(("clean","raw","full"),values,strict=True)})
    need(sum(g["n"] for g in counts["groups"].values())==counts["total"],"Pair partition")
    return counts,data


def verify_scope(seen,occupied,valid_ball):
    """从原始节点有效性直接构造可评价标量集合，不调用屏蔽或识别实现。"""
    layout=fv.layout()
    nodes=np.concatenate((seen,np.broadcast_to(valid_ball[:,None,None],(20,12,1))),axis=2).reshape(20,216)
    segment=nodes&nodes[:,layout["connect_joint"]]
    valid=np.zeros(fv.SHAPE[:-1],bool)
    valid[0,:2]=nodes
    valid[0,2:]=nodes&nodes[:,layout["center"]]
    valid[2]=segment
    for stream,info in ((1,nodes),(3,segment)):
        valid[stream,:2,:18]=info[:18]&info[1:19]
        valid[stream,2:,:18]=info[:18]&info[2:20]
    return valid & np.repeat(occupied,18)


def bias_states(features,obs,y,c):
    """C1/2 看受人工缺失影响的分量。C5/6 的误差覆盖所有共同可比分量。"""
    occupied=obs["occupied"]
    seen=y["reference_observed"]
    ball=obs["ball"][10:30]
    valid_ball=(ball!=0).any(1)&np.isfinite(ball).all(1)
    good=fv.defined(occupied)&~fv.dependencies(~seen,occupied,~valid_ball)
    need(np.array_equal(good,verify_scope(seen,occupied,valid_ball)),"Reference or ball exclusion")
    for method in (CLEAN,RAW,FULL,MASK) if c in GAP else (CLEAN,RAW,FULL):
        good &= np.isfinite(features[method])
    hit=good&fv.dependencies(y["missing"],occupied)
    off=good&~hit&fv.dependencies(y["offset"],occupied)
    unchanged=good&(np.abs(features[FULL]-features[RAW])<=EPS)
    data=dict(eligible_bits=pack(good),offset_only_bits=pack(off),hit_bits=pack(hit),unchanged_bits=pack(unchanged))
    result=dict(count=int(good.sum()),offset_only=int(off.sum()),unchanged=int(unchanged.sum()),groups={})
    for i,name in enumerate(fv.LABELS):
        s,h=divmod(i,2)
        if c in GAP and name not in MOTION:
            continue
        loc=s,slice(2*h,2*h+2)
        pair=good[loc]
        selected=hit[loc]
        ref=features[CLEAN][loc]
        state={k:features[m][loc] for k,m in STATES.items() if m in features}
        row=dict(count=int(pair.sum()),hit=int(selected.sum()),offset_only=int(off[loc].sum()),
                 unchanged=int(unchanged[loc].sum()),unit="rad" if name=="B_angle" else "px")
        if c in MIX:
            for key,state_name in (("pre","raw"),("post","full")):
                error=np.abs(state[state_name]-ref)
                row["sum_"+key]=fsum(error[pair])
                row["mae_"+key]=divide(row["sum_"+key],row["count"])
                row["offset_only_sum_"+key]=fsum(error[off[loc]])
            row["delta"]=row["mae_post"]-row["mae_pre"] if row["count"] else None
        if c in GAP:
            row["states"]={}
            for key,values in state.items():
                e=np.abs(values-ref)
                sq=values*values
                row["states"][key]={}
                for part,mask in (("pair",pair),("hit",selected)):
                    n=int(mask.sum())
                    row["states"][key][part]=dict(n=n,square=float(sq[mask].sum()),
                                                   absolute=float(e[mask].sum()))
            if h==0:
                data["horizontal_"+name]=np.stack([v[0,:18] for v in state.values()])
        result["groups"][name]=row
    return result,data


def residual_check(features,obs,y,r,d14):
    """按原始依赖和球帧重建 D14 的共同评价范围，核对逐片段误差和。"""
    ball=obs["ball"][10:30]
    occ=obs["occupied"]
    valid=fv.defined(occ)&~fv.dependencies(~y["reference_observed"],occ,
              ~((ball!=0).any(1)&np.isfinite(ball).all(1)))
    include=valid&fv.dependencies(r["remaining"]&y["missing"],occ)
    src=d14["feature"]
    need(src["reference_hash"]==bits(features[CLEAN]) and src["remaining_hash"]==bits(r["remaining"]),
         "P4 reference")
    for i,name in enumerate(fv.LABELS):
        s,g=divmod(i,2)
        loc=s,slice(2*g,2*g+2)
        mask=include[loc]
        v=src["groups"][i]
        need(v["label"]==name and v["eligible"]==int(mask.sum()),"D14 count")
        for key,branch in (("sum_pre",RMFM),("sum_post",FULL)):
            val=fsum(np.abs(features[branch][loc][mask]-features[CLEAN][loc][mask]))
            need(val==v[key],"D14 error")
    return pack(include)
