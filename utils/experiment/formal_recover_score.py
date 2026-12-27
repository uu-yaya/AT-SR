"""本地 OFMR 与 RMFM 评分。只联接已验封的实际预测、输入和人工扰动记录。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import repeat
import json
from pathlib import Path
import sys
from time import monotonic
import zlib
from filelock import FileLock
import numpy as np
from . import formal_recover as rec
from . import formal_recover_metrics as metrics
from . import formal_recover_archive as arch
from . import formal_pairs as pairs
from . import formal_pairs_source as fs
from .formal_pairs_replay import archive
from .formal_pairs_summary import write_csv
from .formal_recover_rules import C31, C32, NAMES, TEST, REGISTRATION_PIN
from .inputs.build import fingerprint
from utils.io import need, now, sha

N = pairs.SIZES["test"]
COMPOSITE={"C5","C6","C7"}


def sparse(pairs_root,c,d):
    if c not in COMPOSITE|{"C14"}:
        yield from repeat((None,None),N)
        return
    token=fs.pinned(pairs_root/"pins/test.json",TEST)
    gen=fs.pinned(pairs_root/"pins/test-generated.json",token["generated"])
    group="common" if c=="C14" else "weighted"
    for n,h in enumerate(gen["chunks"]):
        batch=fs.pinned(pairs_root/"pins/test"/f"{n:04d}.json",h)
        rel=f"private/{group}/{n:04d}.json.zlib"
        for item in archive(pairs_root/"test"/rel,batch["files"][rel]):
            row,=[r for r in item["rows"] if r["condition"]==c and r["draw"]==d]
            grid=item["sparse"][d-1]
            detail=grid["miss_id"][row["miss_id"]] if c=="C14" else grid["off_id"][row["off_id"]]["points"]
            yield row["input_id"],detail


def workers(root,key,sealed):
    start=monotonic()
    c,d=NAMES[key]
    all_data=fs.pinned(root/"ready.json",sealed)
    docs=fs.pinned(root/"sealed.json",all_data["aggregate"])
    need(docs["rules"]==all_data["rules"]==rec.RULE_PIN and all_data["pairs"]==docs["pairs"]==TEST
         and docs["state"]==all_data["state"]=="sealed" and docs["registration"]==REGISTRATION_PIN
         and set(docs["versions"])==set(NAMES),"Wrong experiment or sealed inputs")
    fs.pinned(root/"pins"/f"{key}.json",docs["versions"][key])
    fs.pinned(root/"rules.json",rec.RULE_PIN)
    if c in C32:
        fs.pinned(root/"features"/f"{key}.json",all_data["features"][key])
    path=root.parent/"pairs"
    fs.pinned(path/"pins/test.json",TEST)
    people=[]
    extra={}
    gaps=[]
    packed=[]
    figs=[]
    representative=None
    feature=arch.iter_features(root,c,d) if c in C32 else repeat(None,N)
    stream=zip(pairs.iter_public(path,"test",c,d),rec.iter_recovered(root,c,d),
        pairs.iter_truth(path,"test",c,d),sparse(path,c,d),feature,strict=True)
    for i,(obs,r,y,(token,more),f) in enumerate(stream):
        need(obs["token"]==r["token"]==y["token"] and token in (None,r["token"]),"Join mismatch")
        entry=dict(condition=c,draw=d,video=int(y["video"]),anchor=int(y["anchor"]),token=y["token"],index=i)
        row=dict(**entry,persons=obs["persons"].tolist())
        if c in C31:
            row["gap"],arrays=metrics.gap_metrics(obs,r,y)
            gaps.append(arrays)
        if c in COMPOSITE:
            row["endpoints"]=metrics.endpoint_metrics(obs,r,y,more)
        if c in ("C5","C6"):
            figs.append(dict(entry,**metrics.link18(obs,r,y,row["gap"])))
        if c=="C14":
            row["mask"]=metrics.mask_c14(obs,r,y,more)
        if c in C32:
            detail,data=metrics.features(obs,r,y,f,c)
            packed.append(data)
            row["feature"]=detail
            if c in C31:
                need(row["gap"]["common"]+detail["artificial"]==row["gap"]["missing"],"D11/D13 partition")
            case=detail.get("case")
            if case and case.get("point") is not None and representative is None:
                representative=dict(entry,**case,persons=row["persons"],frames=obs["frames"].tolist())
                extra={k:obs[k].copy() for k in ("observed","xy","ball","ball_frames","occupied","persons","frames")}
                extra.update({k:r[k].copy() for k in ("B","post_valid","remaining","write","left","right","right_weight")})
                extra.update({k:y[k].copy() for k in ("missing","reference","reference_observed")})
        people.append(row)
    keys=[(x["video"],x["anchor"]) for x in people]
    need(keys==sorted(set(keys)) and len(keys)==N,"Roster order")
    return people, extra, gaps, packed, figs, representative, time_elapsed(start)


def time_elapsed(start):
    return round(monotonic()-start,3)


def index_gap(people,arr):
    """选例只取第一轮有命中的版本，由汇总器跨轮裁决。"""
    out={}
    for i,name in enumerate(("lower","same","higher")):
        ids=np.flatnonzero(arr["flags"][:,5+i])
        if not len(ids):
            out[name]=None
            continue
        values=arr["errors"][ids,2]
        med=float(np.median(values))
        gap=abs(values-med)
        ties=ids[gap==gap.min()]
        def order(q):
            member=int(np.searchsorted(arr["idx"],q,side="right")-1)
            t,m,j=arr["point"][q].tolist()
            item=people[member]
            return member,item["persons"][m],j,t
        p=int(min(ties,key=order))
        n,slot,j,t=order(p)
        item=people[n]
        out[name]=dict(draw=item["draw"],video=item["video"],anchor=item["anchor"],token=item["token"],
                       point=[slot,j,t],gap_index=p,median=med,count=len(ids),ties=len(ties),
                       errors=arr["errors"][p].tolist(),endpoint_moves=arr["endpoint_moves"][p].tolist())
    return out


def arrays_file(file,data):
    def writer(handle):
        np.savez_compressed(handle,**data)
    return fs.freeze_file(file,writer)


def to_bytes(people):
    return zlib.compress(json.dumps(people,ensure_ascii=False,allow_nan=False,
                         separators=(",",":"),sort_keys=True,default=lambda x:x.item()).encode(),1)


def score(root,key,sealed):
    dest=root/"score"/key
    c,d=NAMES[key]
    start=monotonic()
    with FileLock(str(root/f"score-{key}.lock"),timeout=0):
        people,extra,gaps,packed,figs,rep,seconds=workers(root,key,sealed)
        summary=dict(key=key,condition=c,draw=d,clips=len(people),sealed=sealed,
                     code=sha(__file__),metrics=sha(metrics.__file__),src=sha(arch.__file__),
                     roster=fingerprint([(x["video"],x["anchor"]) for x in people]))
        files=summary["files"]={}
        if gaps:
            counts=[x["gap"] for x in people]
            summary["D11"]=metrics.gap_totals(counts)
            arr={k:np.concatenate([row[k] for row in gaps]) for k in gaps[0]}
            arr["idx"]=np.cumsum([0]+[r["missing"] for r in counts])
            need(arr["idx"][-1]==len(arr["point"]),"D11 row index")
            summary["trajectory"]=index_gap(people,arr)
            files["gaps.npz"]=arrays_file(dest/"gaps.npz",arr)
            del gaps,arr
        if c in COMPOSITE:
            summary["D12"]=metrics.endpoint_totals([r["endpoints"] for r in people])
        if figs:
            files["figure18.csv"]=write_csv(dest/"figure18.csv",figs)
            summary["figure18"]={k:sum(int(r[k]) for r in figs) for k,v in figs[0].items()
                                 if isinstance(v,int) and k not in ("draw","index","video","anchor")}
            summary["figure18"]["used_clips"]=sum(x["all_using_modified"]>0 for x in figs)
        if packed:
            columns={k:np.stack([row[k] for row in packed]) for k in packed[0]}
            files["packed.npz"]=arrays_file(dest/"packed.npz",columns)
            del columns,packed
            summary["feature"]=metrics.feature_totals([r["feature"] for r in people])
            cross=("missing_hash","observed_hash","remaining_hash","available","write_hash","left_hash",
                   "right_hash","weights_hash","reference_hash")
            summary["cross"]={k:fingerprint([r["feature"][k] for r in people]) for k in cross}
            if c in ("C2","C14"):
                info=summary["figure19"]=dict(first=rep)
                cases=[r["feature"]["case"] for r in people]
                info["clips"]=sum(bool(x and x.get("point")) for x in cases)
                if c=="C2":
                    info["candidates"]=sum(len(case["candidates"]) for case in cases)
                    info["exclusions"]=dict(Counter(x["reason"] for case in cases for x in case["rejected"]))
                if extra:
                    files["figure19.npz"]=arrays_file(dest/"figure19.npz",extra)
            if c=="C14":
                masks=summary["C14"]={k:sum(x["mask"][k] for x in people) for k in people[0]["mask"]}
                masks.update(selection_ratio=metrics.divide(masks["selected"],masks["eligible"]),
                             deletion_ratio=metrics.divide(masks["added"],masks["observed"]))
        payload=to_bytes(people)
        files["members.json.zlib"]=fs.freeze_file(dest/"members.json.zlib",lambda f:f.write(payload))
        pin=fs.freeze(dest/"summary.json",summary)
        print(now(),key,pin,"compute",seconds,"total",time_elapsed(start),flush=True)
        return pin


FREEZE="922c1c7e146bafc41f81971c21f37d0d47e60fdfb276a4b624980671a4009eab"


def authorize(root):
    frozen=fs.pinned(root.parent/"analysis-freeze.json",FREEZE)
    for name in ("recover/ready.json","recover/rules.json","recover/sealed.json",
                 "registration.json","pairs/pins/test.json","sor/test.index.json","pad/test-seal.json"):
        fs.pinned(root.parent/name,frozen["pins"][name])
    return frozen["pins"]["recover/ready.json"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    args=p.parse_args()
    root=args.root.resolve(strict=True)
    print(now(),sys.argv,FREEZE,flush=True)
    sealed=authorize(root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks={k:pool.submit(score,root,k,sealed) for k in sorted(NAMES,key=lambda k:
                ("C5","C6","C2","C14","C7","C1","C0").index(NAMES[k][0]))}
        refs={k:t.result() for k,t in tasks.items()}
    need(sealed==authorize(root),"Envelope changed during scoring")
    report=dict(schema="atsr.formal.recover.scored.v1",freeze=FREEZE,parts=refs,
               sealed=sealed,code=sha(__file__),metrics=sha(metrics.__file__),
               dependencies={Path(x.__file__).name:sha(x.__file__) for x in
                             (metrics.rmfm_bias,metrics.rmfm_case,metrics.rmfm,arch,rec,pairs)})
    print(now(),"score",fs.freeze(root/"score/index.json",report),flush=True)


if __name__=="__main__":
    main()
