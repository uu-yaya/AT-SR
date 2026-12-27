"""逐轮汇总已封存评分，保留分母、有效轮、误差和、依赖计数、选例与来源。"""
from pathlib import Path
from statistics import mean,stdev
import csv
import sys
from collections import defaultdict
from .formal_recover_score import FREEZE, NAMES, authorize, fs, metrics, write_csv
from .formal_recover_rules import C31,C32,ORDER
from utils.io import sha, need, now

A=("C1","C2","C7","C5","C6")
B=("C0","C2","C6","C14")
FEATURE_KEYS=("defined","dependent","changed")


def summarize(rows,counts,fields,**identity):
    res=dict(**identity)
    for key in counts.split():
        res[key]=sum(x[key] for x in rows)
    for key in fields.split():
        valid=[x[key] for x in rows if x[key] is not None]
        res[key+"_mean"]=mean(valid) if valid else None
        res[key+"_sd"]=stdev(valid) if len(valid)>1 else None
        res[key+"_n"]=len(valid)
    return res


def sign(x):
    return None if x is None else ("lower" if x<0 else "higher" if x>0 else "same")


def combine(root,index):
    sealed=authorize(root)
    score=root/"score"
    out=root/"tables"
    parts=fs.pinned(score/"index.json",index)
    need(parts["freeze"]==FREEZE and parts["sealed"]==sealed and set(parts["parts"])==set(NAMES),
         "Scoring source")
    result=dict(index=index,freeze=FREEZE,sealed=sealed,code=sha(__file__),steps={},files={},
                H8={},H9={},figure19={},trajectory={},D14_excluded={})
    grouped=defaultdict(list)
    tables=defaultdict(list)
    clips18=[]
    for k,(c,d) in NAMES.items():
        folder=score/k
        r=fs.pinned(folder/"summary.json",parts["parts"][k])
        need(r["key"]==k and r["condition"]==c and r["draw"]==d and r["clips"]==1337
             and r["code"]==parts["code"] and r["metrics"]==parts["metrics"] and r["sealed"]==sealed,
             "Per-round drift")
        for file,digest in r["files"].items():
            need(sha(folder/file)==digest,"Member drift")
        if "figure18" in r:
            with (folder/"figure18.csv").open(encoding="utf-8-sig") as f:
                clips=list(csv.DictReader(f))
            check=r["figure18"]
            need(len(clips)==1337 and len({x["token"] for x in clips})==1337 and
                 sum(x["local_change"]=="True" for x in clips)==check["local_change"] and
                 all(int(x["artificial_changed"])+int(x["native_changed"])==int(x["all_changed"])
                    and (int(x["all_changed"])>0)==(x["local_change"]=="True")
                    and int(x["write_status_differences"])==0 for x in clips),"Figure 18")
            need(check["artificial_using_modified"]==r["D11"]["modified"] and
                 check["artificial_changed"]==r["D11"]["changed"] and
                 check["artificial_modified_artificial_offsets"]==r["D12"]["modified"],"D11-12 link")
            clips18.extend(clips)
            tables["figure18_rounds"].append(dict(condition=c,draw=d,**check))
        if "feature" in r:
            g=r["feature"]
            need(all(a[1:]==[0,0] for a in g["checks"]) and sum(a[0] for a in g["checks"])==
                 sum(v["defined"] for v in g["groups"].values()),"Table 57")
            tables["audit57"].append(dict(condition=c,draw=d,**{k:g[k] for k in
                ("wide_changed","narrow_changed","only_wide","only_narrow")},
                **{kind+"_"+label:g["checks"][i][j] for i,kind in enumerate(("independent","angle","pixel"))
                   for j,label in enumerate(("total","violations","unavailable"))}))
        grouped[c].append(r)
        result["steps"][k]=r
    need(len({r["roster"] for r in result["steps"].values()})==1,"Different rosters")
    tables["figure18_members"]=clips18
    for a,b in zip(grouped["C2"],grouped["C6"],strict=True):
        need(a["draw"]==b["draw"] and a["cross"]==b["cross"] and
            all(a["feature"]["groups"][j]["dependent"]==b["feature"]["groups"][j]["dependent"]
                for j in ORDER),"C2/C6 mask, endpoint or dependency drift")
    for c in A:
        rows=grouped[c]
        all_gap=[r["D11"] for r in rows]
        for r in rows:
            tables["D11_rounds"].append(dict(condition=c,draw=r["draw"],**r["D11"]))
        t=summarize(all_gap,"missing common common_valid excluded","nme_a nme_b delta",condition=c)
        tables["D11a"].append(t)
        if c in ("C7","C5","C6"):
            result["H8"][c]=dict(mean=sign(t["delta_mean"]),rounds=[sign(x["delta"]) for x in all_gap])
        local=summarize(all_gap,"modified local_valid local_excluded changed lower same higher both_moved both_moved_no_change",
                        "share local_delta lower_rate same_rate higher_rate",condition=c)
        need(local["lower"]+local["same"]+local["higher"]==local["local_valid"],"D11 classes")
        tables["D11b"].append(local)
        result["trajectory"][c]={key:next((x["trajectory"][key] for x in rows if x["trajectory"][key]),None)
                                 for key in ("lower","same","higher")}
        if "D12" in rows[0]:
            for r in rows:
                tables["D12_rounds"].append(dict(condition=c,draw=r["draw"],**r["D12"]))
            tables["D12"].append(summarize([r["D12"] for r in rows],
                "n detected missed modified unchanged associated shared mcti_only artificial_only",
                "recall modify_rate input_error output_error",condition=c))
    for c in B:
        rows=grouped[c]
        f=[r["feature"] for r in rows]
        tables["D13a"].append(summarize(f,"remaining artificial native","affected ratio",condition=c))
        for r in rows:
            g=r["feature"]
            tables["D13a_rounds"].append(dict(condition=c,draw=r["draw"],
                **{k:g[k] for k in ("remaining","artificial","native","clips","affected","ratio")}))
            if c=="C14":
                tables["C14_rounds"].append(dict(condition=c,draw=r["draw"],**r["C14"]))
        if c in ("C2","C14"):
            candidates=[x["figure19"]["first"] for x in rows if x["figure19"]["first"]]
            result["figure19"][c]=dict(selected=candidates[0] if candidates else None,
                clips=sum(x["figure19"]["clips"] for x in rows),
                reason=None if candidates else "no eligible case")
            if candidates:
                q=candidates[0]
                tables["figure19a_edges" if c=="C2" else "figure19b_features"]=[]
                if c=="C2":
                    for v in q["series"]:
                        row={k:v[k] for k in ("t","first","last","mid")}
                        for group in ("V_1","M_1"):
                            current=v[group]
                            row[group+"_hit"]=current["hit"] if current else None
                            for key in ("clean","raw","full","mask"):
                                row[group+"_"+key]=current["values"][key] if current else None
                                if key!="clean":
                                    row[group+"_ae_"+key]=current["errors"][key] if current else None
                        tables["figure19a_edges"].append(row)
                else:
                    for v in q["components"]:
                        tables["figure19b_features"].append({k:v[k] for k in
                              ("label","stream","node","channel","axis","source_frames","unit","clean",
                               "pre","post","ae_pre","ae_post","changed")})
        if c!="C0":
            result["H9"][c]={}
        for stream in "JVBM":
            part=[]
            for g in f:
                counts={k:sum(v[k] for name,v in g["groups"].items() if name.startswith(stream))
                        for k in FEATURE_KEYS}
                part.append(dict(counts,ratio=metrics.divide(counts["dependent"],counts["defined"])))
            tables["D13_streams"].append(summarize(part,"defined dependent changed","ratio",condition=c,stream=stream))
        available=any(g["eligible"] for x in f for g in x["groups"].values())
        if c!="C14" and not available:
            result["D14_excluded"][c]="no eligible component" if c!="C0" else "unperturbed"
        for name in ORDER:
            meta=dict(condition=c,stream=name[0],group=name,unit="rad" if name=="B_angle" else "px")
            detail=[v["groups"][name] for v in f]
            for r,g in zip(rows,detail,strict=True):
                tables["D13b_D14_rounds"].append(dict(meta,draw=r["draw"],**g))
            tables["D13b"].append(summarize(detail,"defined dependent changed invalid","ratio",**meta))
            t=summarize(detail,"eligible unchanged","mae_pre mae_post delta",**meta)
            if c!="C0" and name in ("J_relative","B_vector"):
                result["H9"][c][name]=dict(mean=sign(t["delta_mean"]),rounds=[sign(v["delta"]) for v in detail])
            if c=="C14" or available:
                tables["D14"].append(t)
    for name,rows in tables.items():
        result["files"][name+".csv"]=write_csv(out/(name+".csv"),rows)
    result["files"]["figure19.json"]=fs.freeze(out/"figure19.json",result["figure19"])
    result["files"]["trajectory.json"]=fs.freeze(out/"trajectory.json",result["trajectory"])
    print(now(),"P4 tables",fs.freeze(out/"report.json",result),flush=True)
    print(result["H8"],result["H9"])


if __name__=="__main__":
    combine(Path(sys.argv[1]).resolve(strict=True),sys.argv[2])
