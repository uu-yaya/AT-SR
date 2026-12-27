"""正式无活动标签的局部评分接口。按已核对的测试集顺序读取同一批片段。"""
import json
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import zlib
import numpy as np

from utils.io import need
from .formal_pairs import version_key
from .formal_pairs_source import pinned
from .formal_local_source import (FREEZE,PIN,REPORT,N,GROUPS,FULL,RAW,NAIVE,CLEAN,EXTRA,
                                  ITRC,SCG,OFMR,RMFM,EPS,SHAPE)
from .inputs.build import fingerprint

MODULES={ITRC:"ITRC",SCG:"SCG",OFMR:"OFMR",RMFM:"RMFM"}


def summary(root,digest=None):
    """读取聚合结果。默认核对同目录外置摘要，调用者可传递已登记的独立摘要。"""
    root=Path(root)
    if digest is None:
        digest=(root/"receipt.sha256").read_text().strip()
    doc=pinned(root/"receipt.json",digest)
    need(doc["schema"]=="atsr.formal.local.summary.v1" and
         (doc["freeze"],doc["network"],doc["p4"])==(FREEZE,PIN,REPORT)
         and set(doc["versions"])==set(GROUPS) and doc["n"]==N,"Unexpected local receipt")
    return doc


def seal(root,key,envelope):
    doc=pinned(root/"rounds"/key/"seal.json",envelope["pins"][key])
    need(doc["network"]==PIN and doc["rules"]==FREEZE and doc["p4"]==REPORT
         and doc["code"]==envelope["code"] and (doc["condition"],doc["draw"])==GROUPS[key]
         and doc["key"]==key and doc["count"]==N,"Version mismatch")
    return doc


def digest_bytes(path,expected):
    value=path.read_bytes()
    need(not path.is_symlink() and sha256(value).hexdigest()==expected,"Altered local sidecar")
    return zlib.decompress(value)


def load_rows(root,key,doc):
    rows=json.loads(digest_bytes(root/"rounds"/key/"rows.json.z",doc["files"]["rows.json.z"]))
    need(len(rows)==N and all(x["index"]==i and (x["condition"],x["draw"])==GROUPS[key]
         for i,x in enumerate(rows)) and len(set(x["token"] for x in rows))==N
         and fingerprint([x["token"] for x in rows])==doc["tokens"]
         and fingerprint([(x["video"],x["anchor"]) for x in rows])==doc["roster"],"Member identity")
    return rows


def blocks(root,key,doc,n):
    fn=f"{n:04d}.npz.z"
    data=digest_bytes(root/"rounds"/key/fn,doc["files"][fn])
    with np.load(BytesIO(data),allow_pickle=False) as f:
        values={k:f[k] for k in f.files}
    prefix={k[:-3]:v for k,v in values.items() if k.endswith("_idx")}
    size=min(doc["step"],N-n*doc["step"])
    need(set(doc["arrays"])==set(values)-{k+"idx" for k in prefix}
         and all(len(v)==size+1 and v[0]==0 and (np.diff(v)>=0).all() for v in prefix.values()),
         "Local detail offsets")
    for i in range(size):
        row={}
        for k in doc["arrays"]:
            p=next((group for group in prefix if k.startswith(group)),None)
            arr=values[k]
            if p:
                need(len(arr)==prefix[p][-1],"Truncated ragged array")
                start,end=prefix[p][i:i+2]
                row[k]=arr[start:end]
            else:
                need(len(arr)==size,"Truncated dense array")
                row[k]=arr[i]
        yield row


def open_version(root,c,d,digest):
    root=Path(root)
    key=version_key(c,d)
    need(key in GROUPS and (c,d)==GROUPS[key] and (d is None or type(d) is int),"Invalid condition")
    report=summary(root,digest)
    envelope=pinned(root/"index.json",report["index"])
    doc=seal(root,key,envelope)
    return root,key,doc


def raw_rows(root,condition,draw,digest=None):
    root,key,doc=open_version(root,condition,draw,digest)
    return load_rows(root,key,doc)


def project(entry,branch):
    if branch is None:
        return entry
    need(branch in entry["methods"],"Unrequested branch")
    base={k:entry[k] for k in ("index","token","video","anchor","clean_token","condition","draw","source_frames","persons")}
    base.update(branch=branch,receipt=entry["methods"][branch])
    if branch in MODULES:
        return dict(base,**entry["ablations"][MODULES[branch]])
    if branch in entry.get("cost",{}):
        return dict(base,**entry["cost"][branch])
    if branch==FULL:
        if RAW in entry["comparison"]:
            base.update(entry["comparison"][RAW])
        for key in ("bias","pairs","mask_only","case19"):
            if key in entry:
                base[key]=entry[key]
        return dict(base,**entry.get("coordinates",{}))
    return dict(base,**entry["comparison"][branch])


def iter_rows(root,condition,draw,branch=None,*,digest=None):
    """None 读取整个片段。AT-SR 取完整相对受扰，w/o ... 取该模块的局部与实际输入变化。"""
    for row in raw_rows(root,condition,draw,digest):
        yield project(row,branch)


def detail(root,condition,draw,index,*,digest=None):
    """按版次和片段序号读取点、边、帧对与标量位图。位图为小端，流按 J/V/B/M 排列。"""
    need(type(index) is int and 0<=index<N,"Bad clip index")
    root,key,doc=open_version(root,condition,draw,digest)
    batch,i=divmod(index,doc["step"])
    return next(row for j,row in enumerate(blocks(root,key,doc,batch)) if i==j)


def unpack(packed,shape=SHAPE):
    n=int(np.prod(shape))
    need(packed.dtype==np.uint8 and packed.size==(n+7)//8,"Bit length")
    return np.unpackbits(packed,bitorder="little")[:n].reshape(shape).astype(bool)


def offset_rows(entry,data):
    """按 P0 的原始次序，给图 20 接入点级坐标、三态误差和写回状态。"""
    status=("missed","unavailable","rejected","accepted")
    for n,(t,p,j) in enumerate(data["off_position"].tolist()):
        a,b,gain=data["off_errors"][n]
        scale=float(data["off_scale"][n])
        ok=np.isfinite(scale) and scale>0
        yield dict(order=n,point=[p,j,t],joint=j,slot=int(entry["persons"][p]),window_frame=t,
                   frame=int(entry["source_frames"][t]),status=status[data["off_state"][n]],
                   reference=data["off_reference"][n].tolist(),xin=data["off_xin"][n].tolist(),
                   xrep=data["off_xrep"][n].tolist(),scale=scale if ok else None,
                   displacement_px=float(data["off_distance"][n]),before=float(a) if ok else None,
                   after=float(b) if ok else None,gain=float(gain) if ok else None)
