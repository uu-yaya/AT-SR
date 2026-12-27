"""D11–D14 只读逐片段统计，不运行检测、恢复、写回或识别。"""
from math import fsum

import numpy as np

from utils.io import need, bits
from .formal_recover_rules import EPS, ORDER
from .scoring import rmfm, rmfm_bias, rmfm_case
from .scoring.presentation_missing_values import gaps


def nme(x,y,scale):
    return np.linalg.norm(x-y,axis=-1)/scale


def divide(a,b):
    return a/b if b else None


def gap_metrics(obs,r,y):
    missing, reference = y["missing"],y["reference"]
    t,m,j=np.nonzero(missing)
    loc=(t,m,j)
    use=r["write"][loc]
    scale=y["scale"][m]
    valid=use & np.isfinite(scale) & (scale>0)
    ends=np.column_stack([r[k][loc] for k in ("left","right")])
    moves=np.zeros_like(ends,dtype=float)
    pos,side=np.nonzero(ends>=0)
    at=(ends[pos,side],m[pos],j[pos])
    moves[pos,side]=np.linalg.norm(r["xoff"][at]-obs["xy"][at],axis=-1)
    affected=(moves>EPS).any(1) & use
    local=affected & valid
    changed=use & (np.linalg.norm(r["B"][loc]-r["A"][loc],axis=1)>EPS)
    need(not np.any(changed & ~affected),"Fill moved without endpoint")
    need(np.array_equal(r["A"][~r["write"]],r["B"][~r["write"]]) and
         np.array_equal(use | r["remaining"][loc],np.ones_like(use))
         and not np.any(use & r["remaining"][loc]),"D11 write partition")
    ea,eb=[np.full(len(t),np.nan) for _ in range(2)]
    for method,out in (("A",ea),("B",eb)):
        out[valid]=nme(r[method][loc][valid],reference[loc][valid],scale[valid])
    delta=eb-ea
    low,stable,high=[mask&local for mask in (delta < -EPS,abs(delta)<=EPS,delta > EPS)]
    need(np.array_equal(low|stable|high,local),"Error class count")
    counts=dict(missing=len(t),common=int(use.sum()),common_valid=int(valid.sum()),
                excluded=int((use&~valid).sum()),modified=int(affected.sum()),changed=int(changed.sum()),
                local_valid=int(local.sum()),local_excluded=int((affected&~valid).sum()),
                both_moved=int(((moves>EPS).all(1)&use).sum()),
                both_moved_no_change=int(((moves>EPS).all(1)&use&~changed).sum()),
                lower=int(low.sum()),same=int(stable.sum()),higher=int(high.sum()),
                sum_a=fsum(ea[valid]),sum_b=fsum(eb[valid]),sum_delta=fsum(delta[valid]),
                local_a=fsum(ea[local]),local_b=fsum(eb[local]),local_diff=fsum(delta[local]))
    # t,m,j 与所属 token、片段、版本一同构成唯一位置。left/right/权重可由验封件回查。
    arrays=dict(point=np.column_stack([t,m,j]).astype(np.int16),
                flags=np.column_stack([use,valid,affected,changed,local,low,stable,high]),
                errors=np.column_stack([ea,eb,delta]),endpoint_moves=moves)
    return counts,arrays


def gap_totals(data):
    out={k:(fsum(r[k] for r in data) if type(data[0][k]) is float else sum(r[k] for r in data))
         for k in data[0]}
    need(out["common_valid"]+out["excluded"]==out["common"] and
         out["local_valid"]+out["local_excluded"]==out["modified"] and
         sum(out[k] for k in ("lower","higher","same"))==out["local_valid"],"D11 denominators")
    n=out["common_valid"]
    local=out["local_valid"]
    out.update(nme_a=divide(out["sum_a"],n),nme_b=divide(out["sum_b"],n),
               delta=(out['sum_b']/n-out['sum_a']/n) if n else None,share=divide(out["modified"],out["common"]),
               local_delta=(out['local_b']/local-out['local_a']/local) if local else None)
    for k in ("lower","same","higher"):
        out[k+"_rate"]=divide(out[k],local)
    return out


def endpoint_metrics(obs,r,y,ordered):
    """分别从人工缺失与临时填补取两组端点，保留每条关联及选点序号。"""
    missing=y["missing"]
    sorted_ids=np.zeros_like(missing,dtype=np.int32)-1
    if ordered:
        p,j,t=np.asarray(ordered,dtype=np.int32).T
        sorted_ids[t,p,j]=np.arange(len(t))
    need(np.array_equal(sorted_ids>=0,y["offset"]),"P0 ordinal")
    loc=np.nonzero(missing)
    _,m,j=loc
    links=[]
    group14=set()
    for key in ("left","right"):
        f=r[key][loc]
        which=np.flatnonzero(f>=0)
        ids=sorted_ids[f[which],m[which],j[which]]
        links.extend((int(q),int(i)) for q,i in zip(ids,which,strict=True) if q>=0)
        pos=np.nonzero(r["filled"]&(r[key]>=0))
        refs=sorted_ids[r[key][pos],pos[1],pos[2]]
        group14.update(map(int,refs[refs>=0]))
    indexed={}
    for q,i in links:
        indexed.setdefault(q,[]).append(i)
    endpoints=[]
    for q in sorted(indexed):
        p,j,t=ordered[q]
        pt=(t,p,j)
        base=y["reference"][pt]
        a=obs["xy"][pt]
        b=r["xoff"][pt]
        L=y["scale"][p]
        detected=bool(r["alarm"][pt])
        modified=bool(np.linalg.norm(a-b)>EPS)
        need(L>=5 and (detected or not modified),"D12 detection")
        endpoints.append(dict(point=[t,p,j],order=q,links=sorted(indexed[q]),detected=detected,
                              accepted=bool(r["accepted"][pt]),modified=modified,
                              input_error=float(nme(a,base,L)),output_error=float(nme(b,base,L))))
    keys=set(indexed)
    return dict(points=endpoints,shared=sorted(group14&keys),mcti_only=sorted(group14-keys),
                artificial_only=sorted(keys-group14),associated=len({i for _,i in links}))


def endpoint_totals(data):
    points=[p for r in data for p in r["points"]]
    n=len(points)
    detected=sum(p["detected"] for p in points)
    modified=sum(p["modified"] for p in points)
    need(modified<=detected<=n,"D12 states")
    return dict(n=n,detected=detected,modified=modified,missed=n-detected,unchanged=detected-modified,
                recall=divide(detected,n),modify_rate=divide(modified,n),
                associated=sum(x["associated"] for x in data),
                **{k:sum(len(r[k]) for r in data) for k in ("shared","mcti_only","artificial_only")},
                **{k:divide(fsum(p[k] for p in points),n) for k in ("input_error","output_error")})


def mask_c14(obs,r,y,item):
    slots=int(obs["occupied"].sum())
    need(len(item["regions"])==slots,"C14 n")
    n=int(y["missing"].sum())
    need(n==len(item["added"]) and not (r["write"]&y["missing"]).any(),"C14 failed endpoint chain")
    return dict(eligible=5*slots,selected=slots,positive=sum(a["added"]>0 for a in item["regions"]),
                affected_slot_frames=int(y["missing"].any(-1).sum()),observed=int(y["reference_observed"].sum()),
                added=n,retries=item["retries"],pad_skipped=int(r["skip"]))


def boundary(obs,r,y,f,clean,ok):
    selected,rejected=gaps(y["missing"],obs["observed"],ok,obs["persons"].tolist())
    case=dict(candidates=selected,rejected=rejected)
    if selected:
        slot,j,start=selected[0]
        m=obs['persons'].tolist().index(slot)
        node=18*m+j
        touch=rmfm.dependencies(y["missing"],obs["occupied"])
        series=[]
        for t in range(19):
            row=dict(t=t,mid=t+.5,first=int(obs["frames"][t]),last=int(obs["frames"][t+1]))
            row["displacement_px"]=None
            if y["reference_observed"][t:t+2,m,j].all():
                row["displacement_px"]={k:float(np.linalg.norm(x[t,m,j]-x[t+1,m,j]))
                    for k,x in (("clean",y["reference"]),("raw",obs["xy"]),("full",r["B"]))}
            
            for channel,stream in enumerate((1,3)):
                label=("V_1","M_1")[channel]
                loc=stream,0,t,node
                if t>=18 or not ok[loc]:
                    row[label]=None
                    continue
                values=dict(clean=float(clean[loc+(0,)]),full=float(f["post"][loc+(0,)]),
                            raw=float(f["raw"][channel,t,node]),mask=float(f["mask"][channel,t,node]))
                row[label]=dict(index=list(loc),hit=bool(touch[loc]),values=values,
                                errors={k:abs(values[k]-values["clean"]) for k in ("raw","mask","full")})
            series.append(row)
        case.update(point=selected[0],slot_index=m,window_frames=[start-1,start,start+2,start+4,start+5],
                    boundaries=[start-1,start+4],mask=y["missing"][:,m,j].astype(int).tolist(),series=series)
    return case


def features(obs,r,y,f,c):
    """仅重建原始参照。pre/post 取自验封的无损记录。"""
    need(obs["token"]==f["token"] and all(bits(f[k])==r["feature_hashes"][i,0]
         for i,k in enumerate(("pre","post"))),"D14 feature identity")
    rem=r["remaining"]
    data=dict(pre=f["pre"], post=f["post"],xrep=r["B"], remaining=rem,
              human=np.where(r["post_valid"][...,None],r["B"],0.),
              occupied=obs["occupied"],ball=obs["ball"][10:30])
    clean=rmfm_bias.reference(y,data["ball"])
    use=rmfm_bias.eligible(data,y,clean)
    need(c!="C0" or not use.any(),"No artificial missing expected")
    detail=dict(remaining=int(rem.sum()),artificial=int((rem&y["missing"]).sum()),
                native=int((rem&~y["missing"]).sum()),affected=bool(rem.any()),
                available=bits(r["post_valid"]),remaining_hash=bits(rem),write_hash=bits(r["write"]),
                missing_hash=bits(y["missing"]),observed_hash=bits(obs["observed"]),
                left_hash=bits(r["left"]),right_hash=bits(r["right"]),
                weights_hash=bits(r["right_weight"]),
                narrow_changed=r["changed_narrow"],wide_changed=r["changed_wide"],
                only_wide=r["only_wide"],only_narrow=r["only_narrow"],checks=r["table57"].tolist(),
                reference_hash=bits(clean))
    changed=np.abs(f["pre"][...,0]-f["post"][...,0])>EPS
    dependent=rmfm.dependencies(rem,obs["occupied"])
    scope=rmfm.defined(obs["occupied"])
    narrow=np.abs(f["pre"].astype(np.float32).astype(float)[...,0]-
                  f["post"].astype(np.float32).astype(float)[...,0])>EPS
    need(not np.any(use & ~dependent) and not np.any(changed & ~dependent)
         and int(narrow.sum())==r["changed_narrow"],"D13/14 scope")
    groups=[]
    for i,name in enumerate(ORDER):
        k,g=divmod(i,2)
        loc=k,slice(2*g,2*g+2)
        mask=use[loc]
        ref=clean[...,0][loc][mask]
        count,dep,chg=[int(x[loc].sum()) for x in (scope,dependent,changed)]
        need([count,dep,chg]==r["counts"][:,i].tolist() and 0<=chg<=dep<=count and
             len(ref)<=dep,"D13 consistency")
        sums=[fsum(np.abs(f[key][...,0][loc][mask]-ref)) for key in ("pre","post")]
        invalid=scope[loc]&~(np.isfinite(clean[...,0][loc])&np.isfinite(f["pre"][...,0][loc])
                              &np.isfinite(f["post"][...,0][loc]))
        groups.append(dict(label=name,invalid=int(invalid.sum()),defined=count,dependent=dep,changed=chg,
                           eligible=len(ref),unchanged=int((mask&~changed[loc]).sum()),
                           sum_pre=sums[0],sum_post=sums[1]))
    detail["groups"]=groups
    if c=="C14":
        context=dict(source_frames=obs["frames"],persons=obs["persons"])
        detail["case"]=rmfm_case.candidate(context,y,data,clean,use)
    elif c=="C2":
        ok=rmfm.available(rmfm_bias.observed(y),obs["occupied"],data["ball"])
        need(all(np.isfinite(v).all() for v in (clean,f["raw"],f["mask"],f["post"])),"Nonfinite comparison")
        detail["case"]=boundary(obs,r,y,f,clean,ok)
    return detail,dict(eligible=np.packbits(use),changed=np.packbits(changed),narrow=np.packbits(narrow),
                       dependent=np.packbits(dependent))


def feature_totals(data):
    totals={k:sum(d[k] for d in data) for k in ("remaining","artificial","native","affected",
             "wide_changed","narrow_changed","only_wide","only_narrow")}
    totals["clips"]=len(data)
    totals["ratio"]=totals["affected"]/len(data)
    totals["checks"]=np.sum([d["checks"] for d in data],axis=0).tolist()
    totals["groups"]={}
    for i,name in enumerate(ORDER):
        rows=[d["groups"][i] for d in data]
        out={k:sum(x[k] for x in rows) for k in ("defined","dependent","changed","eligible","unchanged","invalid")}
        out.update({k:fsum(x[k] for x in rows) for k in ("sum_pre","sum_post")})
        out["ratio"]=divide(out["dependent"],out["defined"])
        for key in ("pre","post"):
            out["mae_"+key]=divide(out["sum_"+key],out["eligible"])
        out["delta"]=out["mae_post"]-out["mae_pre"] if out["eligible"] else None
        totals["groups"][name]=out
    return totals


def link18(obs,r,y,counts):
    """全部共同填补位置。按人工缺失、原生缺失与并集检查端点和坐标。"""
    write=r["write"]
    native=write&~y["missing"]
    off=np.linalg.norm(r["xoff"]-obs["xy"],axis=-1)>EPS
    delta=np.linalg.norm(r["A"]-r["B"],axis=-1)>EPS
    need(not (delta&~write).any() and not (off&~r["accepted"]).any(),"OFMR or SCG scope")
    info={}
    for name,mask in (("artificial",y["missing"]&write),("native",native),("all",write)):
        loc=np.nonzero(mask)
        _,m,j=loc
        ends=np.column_stack([r[k][loc] for k in ("left","right")])
        i,k=np.nonzero(ends>=0)
        links=ends[i,k],m[i],j[i]
        changed=off[links]
        affected=np.zeros_like(ends,dtype=bool)
        affected[i,k]=changed
        altered=affected.any(1)
        moved=delta[loc]
        unique=np.zeros_like(mask)
        unique[links]=True
        need(not (moved&~altered).any(),"Position changed with no modified endpoint")
        row=dict(written=len(m),endpoints=int(unique.sum()),modified_endpoints=int((unique&off).sum()),
                 modified_artificial_offsets=int((unique&off&y["offset"]).sum()),
                 modified_unperturbed=int((unique&off&~y["offset"]).sum()),
                 modified_links=int(changed.sum()),using_modified=int(altered.sum()),
                 changed=int(moved.sum()),used_no_change=int((altered&~moved).sum()))
        info.update({name+"_"+k:v for k,v in row.items()})
    need((info["artificial_written"],info["artificial_using_modified"],info["artificial_changed"])==
         (counts["common"],counts["modified"],counts["changed"]),"Figure 18 / D11")
    info.update(write_status_differences=0,local_change=bool(delta.any()),
                remaining_hash=bits(r["remaining"]),write_hash=bits(r["write"]),
                post_valid_hash=bits(r["post_valid"]),xrep_A=bits(r["A"]),xrep_B=bits(r["B"]),
                fp64_A=str(r["feature_hashes"][2,0]),fp64_B=str(r["feature_hashes"][1,0]),
                fp32_A=str(r["feature_hashes"][2,1]),fp32_B=str(r["feature_hashes"][1,1]))
    return info
