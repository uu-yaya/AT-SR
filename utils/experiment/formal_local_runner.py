"""4.4 / 4.5 局部评分。禁止读取类别与模型预测。按网络输入版次逐件核账。"""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import islice
from pathlib import Path
import argparse
import csv
import json
import shutil
import sys
from time import monotonic
import zlib
from filelock import FileLock
import numpy as np

from . import formal_local_metrics as m
from . import formal_local_source as src
from .formal_local_source import (N,CLEAN,RAW,FULL,MASK,MISS,NAIVE,ITRC,SCG,OFMR,RMFM,
                                  GAP,MIX,OFFSET,EXTRA,GROUPS,EPS,SHAPE)
from . import formal_pairs_source as fs
from .inputs.build import fingerprint
from utils.io import need,sha,now

NSTEP=12
VARIABLE=("gap_","endpoint_","off_","miss_")
ABLATIONS={ITRC:"ITRC",SCG:"SCG",OFMR:"OFMR",RMFM:"RMFM"}


def implementation():
    modules=(src,m,src.fv,src.network,src.pairs,src.recover,fs)
    return {"formal_local_runner.py":sha(__file__),**{Path(x.__file__).name:sha(x.__file__) for x in modules}}


def checked(path,expected):
    need(not path.is_symlink() and sha(path)==expected,"Score material changed")
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def p4_inputs(x,key,p4,score):
    c,d=GROUPS[key]
    if key not in p4["steps"]:
        return None
    root=x/"recover/score"/key
    doc=fs.pinned(root/"summary.json",score["parts"][key])
    need(doc==p4["steps"][key] and doc["clips"]==N,"P4 per-round record")
    files=doc["files"]
    output={}
    where=root/"members.json.zlib"
    need(sha(where)==files[where.name],"P4 members")
    output["members"]=json.loads(zlib.decompress(where.read_bytes()))
    if c in OFFSET:
        output["gaps"]=checked(root/"gaps.npz",files["gaps.npz"])
    if c in MIX:
        where=root/"figure18.csv"
        need(sha(where)==files[where.name],"Wrong figure 18 ledger")
        with where.open(encoding="utf-8-sig") as f:
            output["links"]=list(csv.DictReader(f))
    if c in ("C2","C6","C14"):
        output["masks"]=checked(root/"packed.npz",files["packed.npz"])
    return output


def prior(ledgers,i,tok):
    link,member,counts,masks=None,None,None,None
    if ledgers:
        member=ledgers["members"][i]
        need(member["token"]==tok and member["index"]==i,"P4 identity")
        if "gaps" in ledgers:
            a=ledgers["gaps"]
            start,end=a["idx"][i:i+2]
            link={k:a[k][start:end] for k in ("point","flags","errors")}
        if "links" in ledgers:
            counts=ledgers["links"][i]
            need(int(counts["index"])==i and counts["token"]==tok,"Figure 18 order")
        if "masks" in ledgers:
            masks={k:v[i] for k,v in ledgers["masks"].items()}
    return link,member,counts,masks


def validate_d18(counts,record,identity):
    labels=dict(endpoints="all_endpoints",modified_endpoints="all_modified_endpoints",
                written="all_written",used="all_using_modified",changed="all_changed",
                artificial_used="artificial_using_modified",artificial_changed="artificial_changed")
    need(all(counts[k]==int(record[v]) for k,v in labels.items()) and
         all(record[k]==identity["methods"][branch][q] for k,branch,q in (
             ("fp32_A",OFMR,"features"),("fp32_B",FULL,"features"),("fp64_A",OFMR,"fp64"),
             ("fp64_B",FULL,"fp64"),("xrep_A",OFMR,"final"),("xrep_B",FULL,"final"))),
         "D11 and figure 18 readouts differ")


def validate_case(y,obs,rec,wide,mat,case):
    c=case["condition"]
    need(case["token"]==obs["token"] and case["frames"]==obs["frames"].tolist()
         and case["persons"]==obs["persons"].tolist(),"Case index")
    slot,j,t=case["point"]
    person=case["slot_index"]
    need(obs["persons"][person]==slot and y["missing"][t,person,j],"Case target")
    if c=="C2":
        need(1<=t<=13 and case["mask"]==y["missing"][:,person,j].astype(int).tolist()
             and case["boundaries"]==[t-1,t+4] and case["window_frames"]==[t-1,t,t+2,t+4,t+5]
             and y["missing"][t:t+5,person,j].all(),"C2 gap")
        supported=np.unpackbits(mat["eligible_bits"],bitorder="little").reshape(SHAPE).astype(bool)
        influenced=np.unpackbits(mat["hit_bits"],bitorder="little").reshape(SHAPE).astype(bool)
        for row in case["series"]:
            step=row["t"]
            for s,name in ((1,"V_1"),(3,"M_1")):
                loc=s,0,step,18*person+j
                v=row[name]
                if step>=18 or not supported[loc]:
                    need(v is None,"C2 structural zero is undefined")
                    continue
                need(v["index"]==list(loc) and v["hit"]==bool(influenced[loc]),"C2 dependence")
                for alias,key in m.STATES.items():
                    value=float(wide[key][loc])
                    need(value==v["values"][alias],"C2 value")
                    if key!=CLEAN:
                        need(abs(value-wide[CLEAN][loc])==v["errors"][alias],"C2 error")
        need(all(case["series"][n][group] is not None for n in case["boundaries"]
                 for group in ("V_1","M_1")),"Bad boundary")
    elif c=="C14":
        need(rec["remaining"][t,person,j] and 0<len(case["components"])<=3,"C14 residual")
        supported=np.unpackbits(mat["residual_bits"],bitorder="little").reshape(SHAPE).astype(bool)
        for comp in case["components"]:
            index=tuple(comp["index"])
            one=np.zeros_like(y["missing"])
            one[t,person,j]=True
            need(supported[index] and src.fv.dependencies(one,obs["occupied"])[index],
                 "C14 reference")
            for alias,key in (("clean",CLEAN),("pre",RMFM),("post",FULL)):
                need(float(wide[key][index])==comp[alias],"C14 scalar")
                if key!=CLEAN:
                    need(abs(wide[key][index]-wide[CLEAN][index])==comp["ae_"+alias],"C14 AE")
    return dict(condition=c,index=case["index"],token=obs["token"],point=case["point"],
                evidence=fingerprint(case),verified=True)


def score_clip(packet,ledgers,cases):
    base,obs,y,r,z,scg,adj,sparse,trace,ref,arrays,saved=packet
    i,c,d=base["index"],base["condition"],base["draw"]
    link,member,record,masks=prior(ledgers,i,obs["token"])
    wide,poses=src.features_checked(z,r,scg,adj,obs,y,trace,ref,arrays,saved)
    result=dict(base,source_frames=obs["frames"].tolist(),persons=obs["persons"].tolist(),
                methods={},comparison={},ablations={})
    data={}
    for branch,actual in arrays.items():
        origin=trace["methods"][branch]
        result["methods"][branch]={k:origin[k] for k in ("features","fp64","final","xoff","accepted","moved","filled")}
        if branch==FULL:
            continue
        change,diff=m.component_change(actual,arrays[FULL],origin)
        info=result["comparison"][branch]=change
        bits_name="changed_"+branch.replace("w/o ","without_").replace("-","_")
        data[bits_name]=m.pack(diff)
        info["mask_field"]=bits_name
        if abs(info["maxdiff"])>0 and not info["input"]:
            value=arrays[FULL].astype(float)-actual.astype(float)
            info["small_delta"]=dict(indices=np.argwhere(value!=0).tolist(),values=value[value!=0].tolist())
        if branch in ABLATIONS:
            ablation=m.movement(branch,origin,diff,poses,scg,adj,r)
            module=ABLATIONS[branch]
            result["ablations"][module]=dict(ablation,**info)
            if branch==RMFM:
                need(np.array_equal(np.packbits(diff),masks["narrow"]),"C14 FP32 difference bits")
    if c=="C0":
        result["cost"]={}
        for branch in (FULL,NAIVE):
            cost=m.observed_cost(obs["xy"],obs["observed"],poses[branch])
            change=result["comparison"][CLEAN] if branch==FULL else None
            if change is None:
                raw=arrays[CLEAN].astype(float)
                dist=np.abs(raw-arrays[branch].astype(float))
                change=dict(input=bool((dist>EPS).any()),changed_count=int((dist>EPS).sum()),
                            maxdiff=float(dist.max()),different=bool(dist.any()),nonfinite=0,
                            mask_field="changed_clean_naive")
                data["changed_clean_naive"]=m.pack(dist>EPS)
            result["cost"][branch]=dict(cost,**change)
    if c in GAP:
        result["pairs"],p=m.pairs(obs,y,r)
        data.update(p)
        need(np.array_equal(poses[RAW][2],poses[MASK][2]),"Baseline and mask-only positions")
        dist=np.abs(arrays[RAW].astype(float)-arrays[MASK].astype(float))
        data["mask_only_change"]=m.pack(dist>EPS)
        result["mask_only"]=dict(components=int((dist>EPS).sum()),input=bool((dist>EPS).any()))
    if c in GAP+MIX:
        result["bias"],extra=m.bias_states(wide,obs,y,c)
        data.update(extra)
    if c in OFFSET:
        result["coordinates"],extra=m.coordinate(base,obs,y,r,scg,sparse,link)
        data.update(extra)
    if c in MIX:
        counts,extra=m.endpoints(obs,y,r,link)
        validate_d18(counts,record,trace)
        data.update(extra)
        result["ablations"]["OFMR"]["figure18a"]=dict(counts=counts)
        need(result["ablations"]["OFMR"]["local"]==(counts["changed"]>0),"Local criterion")
    if c=="C14":
        data["residual_bits"]=m.residual_check(wide,obs,y,r,member)
        x=np.unpackbits(data["residual_bits"],bitorder="little")
        need(np.array_equal(np.packbits(x),masks["eligible"]),"D14 eligibility bits")
    if c in ("C2","C14"):
        requested=cases[c]["selected"]
        if requested and (d,i)==(requested["draw"],requested["index"]):
            result["case19"]=validate_case(y,obs,r,wide,data,requested)
    return result,data


def encode(blocks):
    variable={name:[] for name in VARIABLE}
    cols={}
    for k in sorted(blocks[0]):
        group=next((prefix for prefix in VARIABLE if k.startswith(prefix)),None)
        if group is None:
            cols[k]=np.stack([b[k] for b in blocks])
        else:
            sizes=[len(b[k]) for b in blocks]
            need(not variable[group] or variable[group]==sizes,"Record axis")
            variable[group]=sizes
            cols[k]=np.concatenate([b[k] for b in blocks])
    for group,sizes in variable.items():
        if sizes:
            cols[group+"idx"]=np.cumsum([0]+sizes)
    buffer=BytesIO()
    np.savez(buffer,**cols)
    return zlib.compress(buffer.getbuffer(),1)


def commit(root,key):
    start=monotonic()
    x=root.parent
    index,p4,memo=src.binding(x)
    ledger=p4_inputs(x,key,p4,memo)
    target=root/"rounds"/key
    pins=target/"seal.json"
    code=implementation()
    with FileLock(str(root/(key+".lock")),timeout=0):
        if pins.is_file():
            doc=json.loads(pins.read_bytes())
            need(doc["code"]==code and doc["network"]==src.PIN and doc["key"]==key and
                 all(sha(target/fn)==digest for fn,digest in doc["files"].items()),"Resume mismatch")
            print(now(),key,"verified prior round",sha(pins),flush=True)
            return sha(pins)
        need(shutil.disk_usage(root).free>3*2**30,"Low disk")
        rows=[]
        files={}
        gen=src.packets(x,index,key)
        while batch:=list(islice(gen,NSTEP)):
            index_batch=len(rows)//NSTEP
            data=[]
            for packet in batch:
                item,detail=score_clip(packet,ledger,p4["figure19"])
                rows.append(item)
                data.append(detail)
            name=f"{index_batch:04d}.npz.z"
            payload=encode(data)
            files[name]=fs.freeze_file(target/name,lambda f:f.write(payload))
        need(len(rows)==N and len({r["token"] for r in rows})==N and implementation()==code,"Round coverage")
        payload=zlib.compress(json.dumps(rows,ensure_ascii=False,sort_keys=True,allow_nan=False,
                                       separators=(",",":")).encode(),1)
        name="rows.json.z"
        files[name]=fs.freeze_file(target/name,lambda f:f.write(payload))
        c,d=GROUPS[key]
        meta=dict(schema="atsr.formal.local.round.v1",code=code,network=src.PIN,feature=index["pins"][key],
            rules=src.FREEZE,p4=src.REPORT,condition=c,draw=d,key=key,count=N,step=NSTEP,
            tokens=fingerprint([r["token"] for r in rows]),
            roster=fingerprint([(r["video"],r["anchor"]) for r in rows]),
            arrays=sorted(data[0]),files=files)
        pin=fs.freeze(pins,meta)
        print(now(),key,pin,round(monotonic()-start,2),flush=True)
        return pin


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    parser.add_argument("--probe",action="store_true")
    options=parser.parse_args()
    root=options.root.resolve(strict=True)
    x=root.parent
    index,p4,memo=src.binding(x)
    print(now(),sys.argv,src.PIN,flush=True)
    need("torch" not in sys.modules,"Unexpected training runtime")
    if options.probe:
        for k in GROUPS:
            prior=p4_inputs(x,k,p4,memo)
            packet=next(src.packets(x,index,k))
            row,details=score_clip(packet,prior,p4["figure19"])
            print(k,len(encode([details])),len(json.dumps(row,allow_nan=False)),flush=True)
        return
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        jobs={k:pool.submit(commit,root,k) for k in sorted(GROUPS,key=lambda k:(
              "C5","C6","C14","C0","C4","C2","C1","C7","C3","C13").index(GROUPS[k][0]))}
        pins={k:v.result() for k,v in jobs.items()}
    receipt=dict(schema="atsr.formal.local.v1",rules=src.FREEZE,network=src.PIN,
       p4=src.REPORT,pins=pins,code=implementation(),groups=len(pins),members=N*len(pins),
       inputs=N*len(index["allocation"]["all"]),activity_labels=False,recognition_forward=False)
    print(now(),"Local evidence",fs.freeze(root/"index.json",receipt),flush=True)


if __name__=="__main__":
    main()
