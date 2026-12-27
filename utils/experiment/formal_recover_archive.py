"""3.2 盲预测特征分片。双精度原值无损保存，屏蔽前后相同的位只保留一份。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
import sys
from time import monotonic
import zlib

import numpy as np
from filelock import FileLock
from utils.io import bits, need, now, read, sha
from . import formal_pairs as pairs
from . import formal_pairs_source as fs
from . import formal_recover as rec
from . import formal_recover_predict as blind
from .formal_recover_rules import C32, NAMES, TEST
from .predict import rmfm


def records(root,c,d):
    public=pairs.iter_public(root.parent/"pairs","test",c,d)
    for obs,r in zip(public,rec.iter_recovered(root,c,d),strict=True):
        data,_,_=rec.render(r,obs)
        result=dict(token=obs["token"],pre=data["pre"],
                    post_bits=data["pre"].view(np.uint64)^data["post"].view(np.uint64))
        if c=="C2":
            explicit=obs["occupied"][None,:,None] & ~obs["observed"]
            mask=rmfm.features(obs["xy"],obs["observed"],explicit,obs["occupied"],obs["ball"][10:30])
            # 图 19(a) 只需要 V 和 M 的横向一步差分。含其全部有效起始帧。
            for k,v in (("raw","pre"),("mask","post")):
                result[k]=mask[v][[1,3],0,:18,:,0].copy()
        yield result


def unpack(f,digest,c):
    payload=f.read_bytes()
    need(sha256(payload).hexdigest()==digest and not f.is_symlink(),f"Feature drift {f}")
    with np.load(BytesIO(zlib.decompress(payload)),allow_pickle=False) as archive:
        need(set(archive.files)==({"token","pre","post_bits"} | ({"raw","mask"} if c=="C2" else set())),
             "Feature record fields")
        return {k:archive[k] for k in archive.files}


def iter_features(root,c,d):
    need(c in C32 and (c,d) in rec.MATRIX,"Unknown feature group")
    key=pairs.version_key(c,d)
    receipt=read(root/"features"/f"{key}.json")
    need(receipt["key"]==key and receipt["state"]=="sealed" and receipt["pairs"]==TEST
         and receipt["code"]==sha(__file__) and receipt["prediction"]==sha(root/"pins"/f"{key}.json"),
         "Invalid feature pin")
    seen=set()
    for i,digest in enumerate(receipt["chunks"]):
        data=unpack(root/"features"/key/f"{i:04d}.npz.z",digest,c)
        n=min(pairs.BATCH,pairs.SIZES["test"]-i*pairs.BATCH)
        need(n>0 and all(len(x)==n for x in data.values()),"Feature length")
        for k in range(n):
            row={key:v[k] for key,v in data.items()}
            row["token"]=str(row["token"])
            need(row["token"] not in seen,"Duplicate feature token")
            seen.add(row["token"])
            row["post"]=(row["pre"].view(np.uint64)^row.pop("post_bits")).view(np.float64)
            yield row
    need(len(seen)==pairs.SIZES["test"],"Incomplete features")


def archive(root,key):
    c,d=NAMES[key]
    need(c in C32,"3.2 scope")
    with FileLock(str(root/f"features-{key}.lock"),timeout=0):
        start=monotonic()
        pred=blind.verify(root,key)
        gen=records(root,c,d)
        chunks=[]
        while rows:=list(islice(gen,pairs.BATCH)):
            data={k:np.stack([row[k] for row in rows]) for k in sorted(rows[0])}
            buf=BytesIO()
            np.savez(buf,**data)
            payload=zlib.compress(buf.getbuffer(),1)
            f=root/"features"/key/f"{len(chunks):04d}.npz.z"
            digest=fs.freeze_file(f,lambda stream:stream.write(payload))
            checked=unpack(f,digest,c)
            need(all(np.array_equal(v,checked[k]) for k,v in data.items()),"Feature serialization")
            chunks.append(digest)
        value=dict(schema="atsr.formal.recover.features.v1",state="sealed",pairs=TEST,prediction=pred,
                   key=key,chunks=chunks,code=sha(__file__))
        pin=fs.freeze(root/"features"/f"{key}.json",value)
        return key,pin,round(monotonic()-start,3)


def run(root,key):
    name,ref,seconds=blind.seal(root,key)
    print(now(),name,"predicted",ref,seconds,flush=True)
    if NAMES[key][0] in C32:
        print(now(),name,"archived",archive(root,key),flush=True)


def finish(root):
    hashes={}
    for key,(c,d) in NAMES.items():
        if c not in C32:
            continue
        for r,f in zip(rec.iter_recovered(root,c,d),iter_features(root,c,d),strict=True):
            need(r["token"]==f["token"], "Projection order")
            for index,k in enumerate(("pre","post")):
                need(bits(f[k])==r["feature_hashes"][index,0] and
                     bits(f[k].astype(np.float32))==r["feature_hashes"][index,1],"Network precision drift")
        hashes[key]=sha(root/"features"/f"{key}.json")
        print(now(),"verified",key,flush=True)
    blind.final(root)
    control=dict(state="sealed",aggregate=sha(root/"sealed.json"),features=hashes,code=sha(__file__),
                 pairs=TEST,rules=rec.RULE_PIN,groups=19,clips=1337,records=25403)
    print(now(),"P4",fs.freeze(root/"ready.json",control),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ready",action="store_true")
    g.add_argument("--finish",action="store_true")
    g.add_argument("--version",nargs="+",choices=list(NAMES))
    p.add_argument("--workers",type=int,choices=[1,2],default=2)
    opt=p.parse_args()
    root=opt.root.resolve(strict=True)
    print(now(),sys.argv,flush=True)
    if opt.finish:
        finish(root)
    else:
        ready=[k for k,(c,d) in NAMES.items() if (root.parent/"sor/pins/test"/f"{k}.json").is_file()
               and not (root/("features" if c in C32 else "pins")/f"{k}.json").is_file()]
        work=opt.version or ready
        print(now(),"ready",work,flush=True)
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            tasks=[pool.submit(run,root,k) for k in work]
            for task in tasks:
                task.result()
