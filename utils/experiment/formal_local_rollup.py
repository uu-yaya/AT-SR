"""测试集 4.4 与 4.5 的非识别量。片段不抽样，每项独立计入。"""
import argparse
from collections import defaultdict
from math import fsum,isclose
from pathlib import Path
from statistics import mean,stdev
import sys
import numpy as np

from utils.io import sha,need,now,bits
from . import formal_local_source as src
from . import formal_local as api
from . import formal_local_metrics as m
from . import formal_local_runner as runner
from .formal_local_source import (N,EPS,GROUPS,MASK,FULL,RAW,NAIVE,CLEAN,OFMR,ITRC,SCG,RMFM,
                                  GAP,MIX,OFFSET,SHAPE,fv,fs)
from .formal_pairs_summary import write_csv
from .inputs.build import fingerprint

COLUMNS=("nonfinite","sub_tolerance_only","input","changed_count")
CONTROL={ITRC:("C5","C6"),SCG:("C4","C5","C6"),OFMR:("C5","C6"),RMFM:("C14",)}


def summary_values(rows,fields):
    result={}
    for field in fields:
        values=[x[field] for x in rows if x[field] is not None]
        result[field+"_n"]=len(values)
        result[field+"_mean"]=mean(values) if values else None
        result[field+"_sd"]=stdev(values) if len(values)>1 else None
    return result


def selections(rows,fields=("local","input")):
    target={k:[i for i,x in enumerate(rows) if x[k]] for k in fields}
    return dict(indices=target,counts={k:len(v) for k,v in target.items()},
                denominators={k:N for k in fields})


def ordinary(proof,method,c):
    return method in proof


def c0(rows,branch):
    measures=[r["cost"][branch] for r in rows]
    clips=[i for i,e in enumerate(measures) if e["changed"]]
    distances=[x for e in measures for x in e["distances"]]
    n=sum(r["n"] for r in measures)
    unchanged=sum(len(r["unchanged"]) for r in measures)
    need(len(distances)+unchanged==sum(r["accepted"] for r in measures),"C0 accepted partition")
    return dict(n=n,changed=len(distances),accepted_unchanged=unchanged,
                umr=m.divide(len(distances),n),distance_px=m.distribution(distances),clips=clips,
                clip_count=len(clips),input_count=sum(r["input"] for r in measures))


def gaps(rows,c,d,tables):
    unit=dict(condition=c,draw=d)
    pair={}
    total=sum(r["pairs"]["total"] for r in rows)
    for group in m.PAIR_NAMES:
        parts=[r["pairs"]["groups"][group] for r in rows]
        n=sum(r["n"] for r in parts)
        distance={k:m.divide(fsum(r["displacement"][k] for r in parts),n)
                  for k in ("clean","raw","full")}
        pair[group]=dict(n=n,proportion=m.divide(n,total),unfilled=sum(r["unfilled"] for r in parts),
                         **{k+"_mean_px":v for k,v in distance.items()})
        tables["frame_pairs"].append(dict(unit,group=group,total=total,**pair[group]))
    count=pair["enter"]["n"]+pair["leave"]["n"]
    need(sum(x["n"] for x in pair.values())==total,"Pair aggregation")
    motion={}
    for g in ("V_1","V_2","M_1","M_2"):
        group=motion[g]={}
        for state in m.STATES:
            values={}
            for key in ("pair","hit"):
                parts=[r["bias"]["groups"][g]["states"][state][key] for r in rows]
                n=sum(v["n"] for v in parts)
                sq=fsum(v["square"] for v in parts)
                ae=fsum(v["absolute"] for v in parts)
                values[key]=dict(n=n,square=sq,absolute=ae,mae=m.divide(ae,n))
            a,b=values["hit"],values["pair"]
            info=group[state]=dict(**values,affected=m.divide(a["n"],b["n"]),
                                   energy=m.divide(a["square"],b["square"]))
            tables["motion"].append(dict(unit,group=g,state=state,affected=info["affected"],
                energy=info["energy"],**{k+"_"+p:v for k in ("pair","hit") for p,v in info[k].items()}))
    out=dict(total=total,groups=pair,boundary_count=count,boundaries=m.divide(count,total),
             motion=motion,mask_only=sum(r["mask_only"]["input"] for r in rows))
    tables["boundary"].append(dict(unit,total=total,enter=pair["enter"]["n"],leave=pair["leave"]["n"],
                                   count=count,proportion=out["boundaries"],mask_only=out["mask_only"]))
    return out


def coord(rows,c,d,round_ref,tables):
    points=[r["coordinates"] for r in rows]
    off=[x["nme_off"] for x in points]
    miss=[x["nme_miss"] for x in points]
    n=sum(v["count"] for v in off)
    nm=sum(v["count"] for v in miss)
    nme={k:m.divide(fsum(v[k]*v["count"] for v in off if v[k] is not None),n)
         for k in ("before","after","delta")}
    nme_miss=m.divide(fsum(v["count"]*v["mean"] for v in miss if v["count"]),nm)
    need(nm==round_ref["D11"]["common_valid"] and isclose(nme_miss,round_ref["D11"]["nme_b"],
         rel_tol=1e-13,abs_tol=1e-13),"D11 NME cross-check")
    take={k:m.rate(sum(r[k]["numerator"] for r in points),sum(r[k]["denominator"] for r in points))
          for k in ("umr","gfr")}
    modified=[d for row in points for d in row["modified_distances_px"]]
    by_state={}
    for state in m.STATUS:
        number=sum(v["states"][state] for v in off)
        residual=fsum(v["residual"][state] for v in off)
        by_state[state]=dict(count=number,proportion=m.divide(number,n),residual=residual,
                             residual_share=m.divide(residual,nme["after"]*n if n else 0))
        tables["offset_status"].append(dict(condition=c,draw=d,state=state,**by_state[state]))
    need(sum(v["count"] for v in by_state.values())==n==sum(x["total"] for x in off),"Offset activity")
    result=dict(nme_off=dict(nme,count=n,states=by_state),nme_miss=dict(count=nm,mean=nme_miss),
        distance_px=m.distribution(modified),**take,
        **selections([api.project(r,FULL) for r in rows]))
    common=dict(condition=c,draw=d)
    tables["coord_rounds"].append(dict(common,**result["counts"],nme_off_raw=nme["before"],
        nme_off_full=nme["after"],nme_off_delta=nme["delta"],offset_count=n,missing_count=nm,nme_miss=nme_miss,
        **{q+"_"+k:v for q in ("umr","gfr") for k,v in take[q].items()},
        distance_mean_px=result["distance_px"]["mean"] if modified else None))
    if c in MIX:
        for g in fv.LABELS:
            parts=[r["bias"]["groups"][g] for r in rows]
            field={k:sum(r[k] for r in parts) for k in ("count","hit","offset_only","unchanged")}
            for name in ("pre","post"):
                for prefix,n_field in (("","count"),("offset_only_","offset_only")):
                    err=fsum(r[prefix+"sum_"+name] for r in parts)
                    field[prefix+"sum_"+name]=err
                    field[prefix+"mae_"+name]=m.divide(err,field[n_field])
            field["delta"]=(field["mae_post"]-field["mae_pre"]) if field["count"] else None
            result.setdefault("bias",{})[g]=field
            tables["bias"].append(dict(common,group=g,unit=parts[0]["unit"],**field))
        for i,r in enumerate(rows):
            info=api.project(r,FULL)
            a=info["nme_off"]
            tables["association"].append(dict(common,index=i,token=r["token"],video=r["video"],
               anchor=r["anchor"],local=info["local"],input=info["input"],changed_count=info["changed_count"],
               nme_off_before=a["before"],nme_off_after=a["after"],delta=a["delta"],evaluable=a["count"],
               improved=a["delta"] is not None and a["delta"]<0,local_candidates=len(a["local_indices"]),
               gfr=info["gfr"]["rate"],nme_miss=info["nme_miss"]["mean"],umr=info["umr"]["rate"],
               unperturbed_moves=info["umr"]["numerator"],preserved=info["bias"]["unchanged"],
               offset_only=info["bias"]["offset_only"],pair_count=info["bias"]["count"]))
    return result


def ablate(rows,method,c,d,tables):
    name=api.MODULES[method]
    records=[row["ablations"][name] for row in rows]
    result=selections(records)
    result.update(nonfinite=sum(r["nonfinite"] for r in records),
                  local_positions=sum(r["count"] for r in records),
                  changed_components=sum(r["changed_count"] for r in records),
                  nonzero_small=[i for i,r in enumerate(records) if r["sub_tolerance_only"]])
    if method==RMFM:
        need(result["indices"]["local"]==result["indices"]["input"],"C14 clipping")
    if method==OFMR:
        values=[r["figure18a"]["counts"] for r in records]
        totals={k:sum(x[k] for x in values) for k in values[0]}
        members={k:[j for j,v in enumerate(values) if v[k]] for k in values[0]}
        result["figure18a"]=dict(counts=totals,members=members)
        need(members["changed"]==result["indices"]["local"],"Figure 18(a) members")
        tables["figure18a"].append(dict(condition=c,draw=d,**totals,
            changed_clips=len(members["changed"]),feature_clips=result["counts"]["input"]))
    tables["module_scope"].append(dict(condition=c,draw=d,module=name,**result["counts"],
        denominator=N,nonfinite=result["nonfinite"],tiny_only=len(result["nonzero_small"]),
        local_positions=result["local_positions"],changed_components=result["changed_components"]))
    return result


def audit_row(row,data):
    c=row["condition"]
    for method,info in row["comparison"].items():
        mask=api.unpack(data[info["mask_field"]])
        need(mask.sum()==info["changed_count"] and mask.any()==info["input"],"Change bitset")
    if c in OFFSET:
        points=row["coordinates"]["nme_off"]
        val=data["off_errors"]
        n=points["count"]
        need(len(val)==n and np.isfinite(val).all() and
             points["delta"]==m.divide(fsum(val[:,1]-val[:,0]),n),"Full offset evidence")
        local=(val[:,2]>EPS)&(data["off_distance"]>EPS)&(data["off_state"]==3)
        need(np.flatnonzero(local).tolist()==points["local_indices"],"Offset selection")
    if c in MIX:
        bias=row["bias"]
        valid=api.unpack(data["eligible_bits"])
        only=api.unpack(data["offset_only_bits"])
        hit=api.unpack(data["hit_bits"])
        need(int(valid.sum())==bias["count"] and int(only.sum())==bias["offset_only"]
             and not (only & (~valid | hit)).any(),"Incorrect bias scope")
        ends=data["gap_links"]
        have=ends>=0
        i,j=np.nonzero(have)
        target=ends[i,j]
        affected=np.zeros_like(have)
        affected[i,j]=data["endpoint_modified"][target]
        counts=row["ablations"]["OFMR"]["figure18a"]["counts"]
        _,write,use,changed=data["gap_status"].T
        need(len(np.unique(target))==counts["endpoints"] and
             np.array_equal(use,affected.any(1)&write) and changed.sum()==counts["changed"] and
             np.array_equal(changed,(m.distance(data["gap_B"],data["gap_A"])>EPS)&write),
             "Figure 18(a) links")
    if c in GAP:
        codes=data["pair_status"]
        need(codes.shape==(19,12,17) and (codes>=0).sum()==row["pairs"]["total"],"Pair bitset")
        scope=api.unpack(data["eligible_bits"])
        for s,name in ((1,"V_1"),(3,"M_1")):
            valid=scope[s,0,:18]
            arr=data["horizontal_"+name]
            need(arr.shape==(4,18,216) and np.isfinite(arr[:,valid]).all(),"Motion evidence")


def version(root,key,receipt,p4,tables):
    c,d=GROUPS[key]
    doc=api.seal(root,key,receipt)
    rows=api.load_rows(root,key,doc)
    count=0
    for batch in range((N+doc["step"]-1)//doc["step"]):
        for data in api.blocks(root,key,doc,batch):
            audit_row(rows[count],data)
            count+=1
    need(count==N,"Detail rows")
    main=dict(condition=c,draw=d,clips=N,methods=sorted(rows[0]["methods"]),tokens=doc["tokens"],
              roster=doc["roster"],cases19=[r["case19"] for r in rows if "case19" in r],ablations={})
    for branch in rows[0]["comparison"]:
        changes=[r["comparison"][branch] for r in rows]
        values={field:sum(x[field] for x in changes) for field in COLUMNS}
        values["different"]=sum(x["different"] for x in changes)
        tables["input_comparison"].append(dict(condition=c,draw=d,control=branch,full=FULL,**values))
        main.setdefault("comparison",{})[branch]=values
    if c=="C0":
        main["cost"]={}
        for method in (NAIVE,FULL):
            cost=main["cost"][method]=c0(rows,method)
            tables["unperturbed"].append(dict(method=method,**{k:cost[k] for k in
                ("n","changed","accepted_unchanged","umr","clip_count","input_count")},
                **{k+"_px":v for k,v in cost["distance_px"].items()}))
    if c in GAP:
        main["gap"]=gaps(rows,c,d,tables)
    if c in OFFSET:
        main["association"]=coord(rows,c,d,p4["steps"][key],tables)
    for method,conditions in CONTROL.items():
        if c in conditions:
            main["ablations"][api.MODULES[method]]=ablate(rows,method,c,d,tables)
    return main


def average(rows,groups,fields,totals=()):
    by=defaultdict(list)
    for row in rows:
        by[tuple(row[k] for k in groups)].append(row)
    return [dict(zip(groups,keys,strict=True),**summary_values(items,fields),
                 **{k+"_total":sum(v[k] for v in items) for k in totals})
            for keys,items in by.items()]


def aggregate(root,pin):
    index,p4,score=src.binding(root.parent)
    receipt=fs.pinned(root/"index.json",pin)
    need(receipt["network"]==src.PIN and receipt["code"]==runner.implementation() and
         set(receipt["pins"])==set(GROUPS) and not receipt["activity_labels"] and
         not receipt["recognition_forward"],"Wrong score dependency")
    tables=defaultdict(list)
    versions={}
    for key in GROUPS:
        versions[key]=version(root,key,receipt,p4,tables)
        print(now(),key,"verified",flush=True)
    need(len({v["roster"] for v in versions.values()})==1,"Unpaired members")
    need(sum(len(v["methods"]) for v in versions.values())==99 and
         sum(len(v["ablations"]) for v in versions.values())==24 and
         sum(len(v["cases19"]) for v in versions.values())==2,"Matrix coverage")
    aggregation=dict(
        module_scope=average(tables["module_scope"],["module","condition"],["local","input"]),
        association=average(tables["coord_rounds"],["condition"],
            ["local","input","nme_off_raw","nme_off_full","nme_off_delta","gfr_rate","umr_rate",
             "distance_mean_px","nme_miss"],["offset_count","missing_count"]),
        bias=average(tables["bias"],["condition","group","unit"],
            ["mae_pre","mae_post","delta","offset_only_mae_pre","offset_only_mae_post"],
            ["count","offset_only","hit","unchanged"]),
        frame_pairs=average(tables["frame_pairs"],["condition","group"],
            ["proportion","clean_mean_px","raw_mean_px","full_mean_px"],["n","unfilled"]),
        boundary=average(tables["boundary"],["condition"],["proportion","mask_only"],["count","total"]),
        motion=average(tables["motion"],["condition","group","state"],
            ["affected","energy","pair_mae","hit_mae"],["pair_n","hit_n"]))
    need(len(aggregation["module_scope"])==8 and len(tables["association"])==6*N,"Local rows")
    main=dict(schema="atsr.formal.local.summary.v1",n=N,network=src.PIN,freeze=src.FREEZE,
              p4=src.REPORT,index=pin,versions=versions,aggregate=aggregation,
              rollup=sha(__file__),reader=sha(api.__file__),files={})
    for filename,entries in {**tables,**{k+"_means":v for k,v in aggregation.items()}}.items():
        path=root/"tables"/(filename+".csv")
        main["files"][path.name]=write_csv(path,entries)
    digest=fs.freeze(root/"receipt.json",main)
    fs.freeze_file(root/"receipt.sha256",lambda f:f.write((digest+"\n").encode()))
    print(now(),"receipt",digest,flush=True)


if __name__=="__main__":
    aggregate(Path(sys.argv[1]),sys.argv[2])
