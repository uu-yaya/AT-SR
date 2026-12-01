"""Freeze label-blind predictions for all registered method/version combinations."""
from pathlib import Path
import os

import numpy as np
import torch
from atsr.recognition import load_model, forward
from mpgcn.dataset.atsr_feeders import volleyball as volleyball_module
from mpgcn.dataset.atsr_feeders.volleyball import build_features, volleyball_graph
from .context import CFG, COORD, INPUT, MATRIX, N, PRED, RAW_METHODS, RECEIPT, STATE_SHAPE
from .context import arms, bits, bound, mapped, need, now, raw, read, save, sha

def predict(v,graph,net,device,model,balls,material):
    home=PRED/v
    home.mkdir(exist_ok=True)
    ready=home/"READY.json"
    if ready.exists():
        receipt=read(ready)
        need(all(sha(home/p)==h for p,h in receipt["files"].items()) and receipt["model"]==model,"Restart prediction receipt")
        return
    sources=COORD/v
    receipt=read(sources/"READY.json")
    need(receipt["input_sha256"]==material["files"][v+".npy"]==sha(INPUT/(v+".npy")) and
         all(sha(sources/p)==h for p,h in receipt["files"].items()),"Input and coordinate parity")
    raw_xy=raw(v)
    obs,exp,remain,valid=[mapped(sources/(p+".npy")) for p in ("observed","explicit","remain","valid")]
    methods=arms(v)
    human={m:raw_xy if m in RAW_METHODS else mapped(sources/(m+".npy")) for m in methods}
    logits=np.full((len(methods),N,8),np.nan,np.float32)
    valid=np.asarray(valid) & np.isfinite(balls).all(axis=(1,2))
    zero=np.zeros(STATE_SHAPE[1:],bool)
    provenance=np.full((len(methods),N,4),b"",dtype="S64")
    source_method=np.full((len(methods),N),-1,np.int8)
    unique_count=0
    num_batches=0
    for start in range(0,N,16):
        ids=[i for i in range(start,min(start+16,N)) if valid[i]]
        if not ids: continue
        unique={}
        tasks=[]
        for mi,m in enumerate(methods):
            for i in ids:
                original_mask=exp[i] if m in RAW_METHODS else remain[i]
                effective_mask=zero if m in ("P0_Ref","U") else original_mask
                h=human[m][i]
                key=(i,bits(h),bits(original_mask),bits(effective_mask))
                if key not in unique:
                    unique[key]=len(tasks)
                    tasks.append([i,h,effective_mask,mi,[]])
                idx=unique[key]
                tasks[idx][4].append((mi,i))
                source_method[mi,i]=tasks[idx][3]
                provenance[mi,i,0:3]=key[1:]
        for first in range(0,len(tasks),16):
            batch=tasks[first:first+16]
            h=np.stack([t[1] for t in batch])
            b=np.stack([balls[t[0]] for t in batch])
            e=np.stack([t[2] for t in batch])
            feats=np.stack([build_features(x, ball, mask) for x, ball, mask in zip(h, b, e, strict=True)]).astype(np.float32)
            if start==0 and first==0:
                for row,t in enumerate(batch):
                    m=methods[t[3]]
                    ref=None if m in ("P0_Ref","U") else e[row:row+1]
                    native=build_features(h[row], b[row], None if ref is None else ref[0]).astype(np.float32)
                    need(np.array_equal(feats[row],native),"Native features by method")
            y=forward(net,device,feats)
            for feat,result,t in zip(feats,y,batch):
                fhash=bits(feat)
                for mi,i in t[4]:
                    logits[mi,i]=result
                    provenance[mi,i,3]=fhash
            num_batches+=1
        unique_count+=len(tasks)
        if start and start%320==0:
            print(now(),v,"blind rows",min(start+16,N),flush=True)
    frozen_files={}
    for mi,m in enumerate(methods):
        out=home/m
        out.mkdir(exist_ok=True)
        y=logits[mi]
        need(np.isfinite(y[valid]).all() and np.isnan(y[~valid]).all(),"Prediction coverage")
        p=np.full(N,-1,np.int8)
        p[valid]=np.argmax(y[valid],axis=1)
        for k,arr in (("logits",y),("pred",p),("valid",valid)):
            path=out/(k+".npy")
            np.save(path,arr)
            frozen_files[str(path.relative_to(home))]=sha(path)
    np.savez_compressed(home/"provenance.npz",hashes=provenance,reused_from_arm=source_method)
    frozen_files["provenance.npz"]=sha(home/"provenance.npz")
    save(ready,{"version":v,"methods":methods,"files":frozen_files,"n":N,"valid":int(valid.sum()),
         "unique_forwarded":unique_count,"logical_valid":int(valid.sum())*len(methods),"batches":num_batches,
         "source_coordinate_receipt":sha(sources/"READY.json"),"model":model,"device":device,
         "input":receipt["input_sha256"],"ball":material["files"]["ball.npy"],"original_observed":receipt["files"]["observed.npy"],
         "original_explicit_missing":receipt["files"]["explicit.npy"],"order":material["files"]["roster.json"],
         "provenance_columns":["final_human_f64","post_missing","feature_mask","four_stream_model_f32"],
         "input_reuse":"within same version and row, identical coordinates and masks, original state, ball, feature builder and model/config; same feature hash retained for every logical arm",
         "code":sha(Path(__file__)),"at":now()})
    print(now(),"SEALED VERSION",v,len(methods)*N,"logical rows;",unique_count,"forwarded",flush=True)

def run():
    bound("predict")
    weights = Path(os.environ["ATSR_WEIGHTS"])
    net, device = load_model(weights, os.environ.get("ATSR_DEVICE"))
    graph = volleyball_graph()
    model = {"weight": sha(weights), "config": CFG["model"]["effective_config_sha256"],
             "code_commit": CFG["model"]["official_commit"], "torch": str(torch.__version__), "numpy": str(np.__version__)}
    need(not net.training,"Model eval mode")
    model.update(epoch=50,batch=16,device=device,feature_code=sha(Path(volleyball_module.__file__)),class_order=CFG["model"]["class_order"])
    material=read(RECEIPT/"inputs_frozen.json")
    coordinate_seal = read(RECEIPT/"coordinates_frozen.json")
    need(list(material["versions"]) == list(MATRIX) and set(coordinate_seal["versions"]) == set(MATRIX), "冻结版本不全")
    for name, expected in coordinate_seal["versions"].items():
        need(sha(COORD/name/"READY.json") == expected, "坐标回执已改变")
    need(all(sha(INPUT/p)==material["files"][p] for p in ("roster.json","ball.npy")),"Ball and sample order")
    balls=mapped(INPUT/"ball.npy")
    for v in MATRIX:
        need((COORD/v/"READY.json").is_file(), "请先完成坐标阶段")
        predict(v,graph,net,device,model,balls,material)
    seals={}
    rows=0
    forwarded=0
    for v in MATRIX:
        receipt=read(PRED/v/"READY.json")
        need(receipt["methods"]==arms(v) and all(sha(PRED/v/p)==h for p,h in receipt["files"].items()),"Logical matrix completeness")
        for m in arms(v):
            folder=PRED/v/m
            y,p,valid=(mapped(folder/(k+".npy")) for k in ("logits","pred","valid"))
            need(y.shape==(N,8) and p.shape==valid.shape==(N,) and
                 np.array_equal(p[valid],y[valid].argmax(1)) and (p[~valid]==-1).all(),"Argmax/count closure")
            rows+=len(p)
        seals[v]=sha(PRED/v/"READY.json")
        forwarded+=receipt["unique_forwarded"]
    need(rows==164*N,"164 registered arms")
    for src in ("inputs_frozen","coordinates_frozen"):
        need((RECEIPT/(src+".json")).is_file(),"Missing "+src)
    seal=PRED/"predictions_frozen.json"
    save(seal,{"protocol":CFG["protocol_version"],"at":now(),"model":model,"logical_arms":164,"logical_rows":rows,
         "unique_forwarded":forwarded,"versions":seals,"inputs":sha(RECEIPT/"inputs_frozen.json"),
         "coordinates":sha(RECEIPT/"coordinates_frozen.json"),"provenance":sha(RECEIPT/"inputs_frozen.json"),
         "code":{p:sha(Path(__file__).parent/p) for p in ("context.py","generate_inputs.py","coordinates.py","predict.py","methods.py")}})
    (PRED/"predictions_frozen.sha256").write_text(sha(seal)+"  predictions_frozen.json\n")
    print(now(),"ALL PREDICTIONS FROZEN",sha(seal),flush=True)
