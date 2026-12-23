"""正式识别前的坐标和特征核查。只消费已有实际封存，不载入识别权重或类别。"""
from contextlib import ExitStack
from hashlib import sha256
from itertools import repeat
from pathlib import Path
import gzip
import json
import numpy as np

from utils.io import bits,need,read,sha
from . import formal_features as network
from . import formal_pairs as pairs
from . import formal_pairs_source as fs
from .formal_pairs_replay import archive
from . import formal_recover as recover
from io import BytesIO
import zlib
from .formal_recover_rules import TEST
from . import preflight_feature_numpy as fv
from .inputs.build import fingerprint

FREEZE=network.FREEZE
PIN="b733ef7b878b709c222fe77692ca0587e23a6b92c54eb1f9ba7dd3318ee9c42d"
REPORT="a436196377e4d83947bba264d08d98d3b8f5b743470a22cdce5ae33f3cdac2a3"
SCORE="cd3779521807a3447664ce970b165f2f544d235eb26efbc90bef27d0988d8ba9"
D4_LINK="4f2df24773fc71f14ea031b539275d8e18f646dd70fc848e67e0adee48d5c252"
N=network.N
EPS=network.EPS
SHAPE=fv.SHAPE[:-1]
NBYTES=4*int(np.prod(fv.SHAPE))
RAW="Unrepaired"
CLEAN="Clean-Ref"
FULL="AT-SR"
NAIVE="Naive-Rep"
MASK="Mask-Only"
MISS="Miss-Only"
OFMR="w/o OFMR"
RMFM="w/o RMFM"
SCG="w/o SCG"
ITRC="w/o ITRC"
GAP=("C1","C2")
MIX=("C5","C6")
EXTRA=("C3","C13")
OFFSET=("C5","C6","C7")
GROUPS={pairs.version_key(c,d):(c,d) for c,d in pairs.versions("test")
        if c in ("C0","C1","C2","C3","C4","C5","C6","C7","C13","C14")}


def binding(x):
    root=x/"network-input"
    reg=fs.pinned(x/"analysis-freeze.json",FREEZE)
    index=fs.pinned(root/"index.json",PIN)
    need(index["protocol"]==FREEZE and index["allocation"]==reg["matrix"] and
         set(index["pins"])==set(GROUPS) and index["count"]==99*N,"Recognition allocation")
    p4=fs.pinned(x/"recover/tables/report.json",REPORT)
    need(p4["freeze"]==FREEZE and p4["index"]==SCORE and p4["sealed"]==reg["pins"]["recover/ready.json"]
         and reg["pins"]["pairs/pins/test.json"]==TEST and sha(x/"pairs/pins/test.json")==TEST
         and sha(x/"recover/joins/receipt.json")==D4_LINK,"P4 or pairs binding")
    score=fs.pinned(x/"recover/score/index.json",SCORE)
    return index,p4,score


def sealed(x,index,key):
    c,d=GROUPS[key]
    base=x/"network-input"/key
    pin=index["pins"][key]
    doc=fs.pinned(base/"seal.json",pin)
    expected={k:m for k,(m,s,r) in index["allocation"]["all"].items() if (s,r)==(c,d)}
    need(set(doc["methods"])==set(expected) and doc["protocol"]==FREEZE
         and doc["code"]==network.implementation() and doc["key"]==key
         and doc["parents"]==network.held(x,c,d)
         and len(set(doc["tokens"]))==len(doc["tokens"])==N
         and sha(base/"trace.jsonl.gz")==doc["trace"],"Bad network origin")
    return base,doc,expected


def records(base,doc,expected):
    with gzip.open(base/"trace.jsonl.gz","rt") as stream:
        for line,token in zip(stream,doc["tokens"],strict=True):
            row=json.loads(line)
            need(row["token"]==token and set(row["methods"])==set(expected.values()),"Network order")
            yield row
    need(sha(base/"trace.jsonl.gz")==doc["trace"],"Trace changed while reading")


def real_inputs(base,doc,expected):
    """按片段流式检查全部网络输入。尾部还要核整文件长度与分支摘要。"""
    with ExitStack() as stack:
        files={}
        for name,method in expected.items():
            item=doc["methods"][name]
            path=base/item["file"]
            need(item["file"]==fingerprint(name)+".raw" and not path.is_symlink()
                 and path.stat().st_size==N*NBYTES,"Feature size")
            files[method]=stack.enter_context(path.open("rb")),sha256(),item["sha256"]
        for trace in records(base,doc,expected):
            arrays={}
            for method,(stream,filehash,_) in files.items():
                b=stream.read(NBYTES)
                filehash.update(b)
                need(len(b)==NBYTES and sha256(b).hexdigest()==trace["methods"][method]["features"],
                     "Network record digest")
                values=np.frombuffer(b,dtype=np.float32).reshape(SHAPE)
                need(np.isfinite(values).all(),"Nonfinite FP32 network input")
                arrays[method]=values
            yield trace,arrays
        for stream,filehash,pin in files.values():
            need(stream.read(1)==b"" and filehash.hexdigest()==pin,"Whole network digest")


def sparse(x,c,d):
    if c not in OFFSET:
        yield from repeat(None,N)
        return
    path=x/"pairs"
    source=fs.pinned(path/"pins/test.json",TEST)
    gen=fs.pinned(path/"pins/test-generated.json",source["generated"])
    for n,h in enumerate(gen["chunks"]):
        batch=fs.pinned(path/"pins/test"/f"{n:04d}.json",h)
        rel=f"private/weighted/{n:04d}.json.zlib"
        for item in archive(path/"test"/rel,batch["files"][rel]):
            row,=[r for r in item["rows"] if (r["condition"],r["draw"])==(c,d)]
            detail=item["sparse"][d-1]
            points=detail["off_id"][row["off_id"]]["points"]
            need(points==[p["point"] for p in detail["direction_id"][row["direction_id"]]["points"]],
                 "Original offset order")
            yield row,points


def archive_features(x,key):
    """独立读取双精度归档。避免为读取数组导入识别器或训练框架。"""
    base=x/"recover"
    reg=fs.pinned(x/"analysis-freeze.json",FREEZE)
    archive=fs.pinned(base/"ready.json",reg["pins"]["recover/ready.json"])
    data=fs.pinned(base/"features"/f"{key}.json",archive["features"][key])
    need(data["state"]=="sealed" and data["code"]==archive["code"]
         and data["prediction"]==sha(base/"pins"/f"{key}.json"),"P4 feature authorization")
    for i,h in enumerate(data["chunks"]):
        path=base/"features"/key/f"{i:04d}.npz.z"
        b=path.read_bytes()
        need(sha256(b).hexdigest()==h,"P4 digest")
        with np.load(BytesIO(zlib.decompress(b)),allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        for j in range(len(arrays["token"])):
            d={k:v[j] for k,v in arrays.items()}
            d["post"]=(d["pre"].view(np.uint64)^d.pop("post_bits")).view(np.float64)
            yield d


def packets(x,index,key):
    c,d=GROUPS[key]
    info=sealed(x,index,key)
    net=real_inputs(*info)
    original=records(*sealed(x,index,"C0"))
    truth=pairs.iter_truth(x/"pairs","test",c,d)
    sealed_pre=archive_features(x,key) if c in ("C2","C6","C14") else repeat(None,N)
    members=network.streams(x,c,d) if c not in EXTRA else (
        (a,None,None,None,None) for a in pairs.iter_public(x/"pairs","test",c,d))
    for i,((trace,arrays),ref,src,y,saved,raw) in enumerate(
            zip(net,original,members,truth,sealed_pre,sparse(x,c,d),strict=True)):
        obs,pad,w,r,adj=src
        need(obs["token"]==y["token"]==trace["token"] and (saved is None or saved["token"]==obs["token"])
             and (raw is None or raw[0]["input_id"]==obs["token"])
             and obs["anchor"]==y["anchor"] and bits(obs["xy"])==trace["window"]
             and bits(obs["observed"])==trace["observed"] and bits(y["reference"])==ref["window"]
             and bits(y["reference_observed"])==ref["observed"]
             and bits(obs["ball"][10:30])==trace["ball"]==ref["ball"]
             and np.array_equal(obs["observed"],y["reference_observed"] & ~y["missing"]),
             "Wrong recovery / original identity")
        z=network.aligned(*src) if pad is not None else None
        scg=w.get("writeback",w.get("full")) if w is not None else None
        if scg is not None and r is not None:
            need(np.array_equal(scg["after_offsets"],r["xoff"]) and
                 np.array_equal(scg["accepted"],r["accepted"]),"SOR / P4 mismatch")
        base=dict(index=i,video=int(y["video"]),anchor=int(y["anchor"]),token=obs["token"],
            clean_token=ref["token"],condition=c,draw=d)
        yield base,obs,y,r,z,scg,adj,raw,trace,ref,arrays,saved


def fill(z,source,read_from):
    """仅按存下来的左右帧号复核写回坐标，缺侧从另一侧取值。"""
    loc=np.nonzero(z["explicit_missing"])
    t,m,j=loc
    a=z["left_frame"][loc]
    b=z["right_frame"][loc]
    both=(a>=0)&(b>=0)
    one=(a>=0)^(b>=0)
    use=both|one
    out=source.copy()
    write=np.zeros_like(z["observed"])
    write[loc]=use
    if one.any():
        out[t[one],m[one],j[one]]=read_from[np.maximum(a,b)[one],m[one],j[one]]
    if both.any():
        l=read_from[a[both],m[both],j[both]]
        h=read_from[b[both],m[both],j[both]]
        out[t[both],m[both],j[both]]=l+(h-l)/(b[both]-a[both])[:,None]*(t[both]-a[both])[:,None]
    return out,write


def naive(z,r,scg):
    # 相邻帧仅依赖预先封存的 PAD 检测副本，严查读出的结果与入网时 Xoff 哈希一致。
    raw=z["raw"]
    t,m,j=np.nonzero(r["alarm"])
    valid=z["observed"]|z["filled"]
    have=valid[t-1,m,j]&valid[t+1,m,j]
    temp=z["temporary"]
    xy=.5*(temp[t-1,m,j]+temp[t+1,m,j])
    have &= np.isfinite(xy).all(1)
    take=np.zeros_like(valid)
    take[t,m,j]=have
    out=raw.copy()
    out[take]=xy[have]
    need(np.array_equal(scg["idx"][:,1:],np.argwhere(r["alarm"])) and
         np.array_equal(have,scg["o0_available"]),"O0 eligibility")
    return out,take


def states(method,z,r,scg,adj):
    x=z["raw"]
    blank=np.zeros_like(z["observed"])
    if method in (RAW,CLEAN,MASK):
        return x,blank,x,blank
    if method==FULL:
        source,accepted=scg["after_offsets"],scg["accepted"]
    elif method==SCG:
        source,accepted=scg["all_after_offsets"],scg["all_accepted"]
    elif method==ITRC:
        source,accepted=adj["after_offsets"],adj["accepted"]
    elif method==NAIVE:
        source,accepted=naive(z,r,scg)
    elif method==MISS:
        source,accepted=x,blank
    elif method in (OFMR,RMFM):
        source,accepted=r["xoff"],r["accepted"]
    else:
        raise ValueError(method)
    final,write=fill(z,source,x if method in (OFMR,NAIVE,MISS) else source)
    if r is not None:
        need(np.array_equal(write,r["write"]),"Write coverage")
        if method in (FULL,RMFM,OFMR):
            need(np.array_equal(final,r["A" if method==OFMR else "B"]),"P4 final mismatch")
    return source,accepted,final,write


def build(x,ok,occupied,ball,apply_mask):
    feat=fv.reference(x,ok,ball)
    if apply_mask:
        remaining=occupied[None,:,None]&~ok
        if remaining.any():
            dep=fv.dependencies(remaining,occupied)
            v=feat[...,0]
            v[dep]=0.
            v[2,2:][dep[2,2:]]=np.pi/2
    return feat[...,0]


def features_checked(z,r,scg,adj,obs,y,trace,ref,arrays,saved):
    occ,ball=obs["occupied"],obs["ball"][10:30]
    clean=build(y["reference"],y["reference_observed"],occ,ball,False)
    need(bits(clean)==ref["methods"][CLEAN]["fp64"] and
         bits(clean.astype(np.float32))==ref["methods"][CLEAN]["features"],"Reference trace")
    wide={CLEAN:clean}
    poses={}
    for method,actual in arrays.items():
        if z is None and method==FULL:
            continue
        if z is None:
            blank=np.zeros_like(obs["observed"])
            source,accept,final,written=obs["xy"],blank,obs["xy"],blank
        else:
            source,accept,final,written=states(method,z,r,scg,adj)
        poses[method]=source,accept,final,written
        target=trace["methods"][method]
        valid=obs["observed"]|written
        built=build(final,valid,occ,ball,method not in (RAW,CLEAN,RMFM))
        need(bits(final)==target["final"] and bits(source)==target["xoff"] and bits(built)==target["fp64"]
             and int(accept.sum())==target["accepted"] and int(written.sum())==target["filled"]
             and int((obs["observed"] & network.delta(source,obs["xy"])).sum())==target["moved"]
             and np.array_equal(built.astype(np.float32),actual),"Local replay or precision: "+method)
        if saved is not None and method in (FULL,RMFM):
            need(np.array_equal(built,saved["post" if method==FULL else "pre"][...,0]),"P4 residual values")
        if saved is not None and "raw" in saved and method in (RAW,MASK):
            key="raw" if method==RAW else "mask"
            need(np.array_equal(built[[1,3],0,:18],saved[key]),"P4 horizontal values")
        wide[method]=built
    return wide,poses
