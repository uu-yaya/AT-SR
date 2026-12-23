"""正式 3.1/3.2 盲预测，逐版验封。只读观测、PAD-G 和完整 SCG。"""
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import argparse
from pathlib import Path
import shutil
import sys
from time import monotonic

from filelock import FileLock
import numpy as np

from . import formal_recover as rec
from . import formal_pad as pad
from . import formal_sor as sor
from . import formal_pairs as pairs
from . import formal_pairs_source as fs
from .formal_recover_rules import NAMES, C31, TEST, REGISTRATION_PIN, rules, version_key
from .inputs.build import fingerprint
from .inputs.acceptance import compare
from .predict import ofmr, rmfm
from .scoring import rmfm_counts, rmfm as audit
from utils.readers.volleyball_features import feature_versions
from utils.io import need, sha, read, now


def inputs(root,key):
    c,d=NAMES[key]
    x=root.parent
    common=fs.pinned(root/"rules.json",rec.RULE_PIN)
    compare("settings",common["settings"],rules())
    need(sha(x/"registration.json")==REGISTRATION_PIN and sha(x/"pairs/pins/test.json")==TEST,
         "Formal pairing version")
    pm=pad.manifest(x/"pad","test",c,d)
    _, sm=sor.checked(x/"sor","test",c,d)
    need(sm["meta"]["pairs"]==pm["pairs"]==TEST and "full" in sm["files"],"Missing full SCG")
    return dict(schema="atsr.formal.recover.v1",version=key,registration=REGISTRATION_PIN,
                pairs=TEST,rules=rec.RULE_PIN,reader=sha(rec.__file__),runtime=sha(__file__),
                pad=sha(x/"pad/pins/test"/(key+".json")),sor=sha(x/"sor/pins/test"/(key+".json")),
                sor_group=sm["group"],full=sm["files"]["full"],
                implementation={p.name:sha(p) for p in map(Path,(ofmr.__file__,rmfm.__file__,
                                                                rmfm_counts.__file__))},
                audit=sha(audit.__file__),features=feature_versions(),numpy=np.__version__)


def windows(x,c,d):
    public=pairs.iter_public(x/"pairs","test",c,d)
    traces=pad.iter_pad(x/"pad","test",c,d)
    gates=sor.iter_full(x/"sor","test",c,d)
    for obs,z,full in zip(public,traces,gates,strict=True):
        need(z["token"]==obs["token"]==full["token"] and np.array_equal(z["ball"],obs["ball"]),
             "PAD/SOR/paired input mismatch")
        yield rec.predict_window(obs,z["B"],full,c in C31)


def verify(root,key,expected=None):
    receipt=read(root/"pins"/(key+".json"))
    if expected is not None:
        need(sha(root/"pins"/(key+".json"))==expected, "P4 pin mismatch")
    current=inputs(root,key)
    compare("upstream", {k:receipt[k] for k in current},current)
    c,d=NAMES[key]
    members=[]
    for item, obs in zip(rec.iter_recovered(root,c,d),pairs.iter_public(root.parent/"pairs","test",c,d),
                         strict=True):
        need(item["token"]==obs["token"],"Wrong member")
        members.append(item["token"])
    compare("SCG order", fingerprint(members),receipt["sor_group"])
    return sha(root/"pins"/(key+".json"))


def seal(root,key):
    with FileLock(str(root/f"{key}.lock"),timeout=0):
        pin=root/"pins"/f"{key}.json"
        if pin.exists():
            return key,verify(root,key),"resumed"
        start=monotonic()
        need(shutil.disk_usage(root).free>4*2**30,"Low disk space")
        meta=inputs(root,key)
        c,d=NAMES[key]
        rows=windows(root.parent,c,d)
        chunks, tokens=[],[]
        while batch:=list(islice(rows,pairs.BATCH)):
            need(all(r.keys()==rec.fields(c) for r in batch), "Wrong field projection")
            values={k:np.stack([r[k] for r in batch]) for k in sorted(rec.fields(c))}
            index=len(chunks)
            f=root/"sealed"/key/f"{index:04d}.npz"
            digest=fs.freeze_file(f,lambda s:np.savez(s,**values))
            arrays=pairs.load_arrays(f,digest,rec.fields(c))
            need(all(np.array_equal(values[k],v) for k,v in arrays.items()), "Invalid P4 write")
            tokens.extend(arrays["token"].tolist())
            chunks.append(digest)
        need(len(set(tokens))==len(tokens)==pairs.SIZES["test"],"P4 count")
        compare("order", fingerprint(tokens),meta["sor_group"])
        compare("post-run versions", inputs(root,key), meta)
        receipt=dict(meta,state="sealed",chunks=chunks,count=len(tokens),tokens=fingerprint(sorted(tokens)))
        digest=fs.freeze(pin,receipt)
        return key,digest,round(monotonic()-start,3)


def final(root):
    hashes={}
    for key in NAMES:
        hashes[key]=verify(root,key)
    value=dict(schema="atsr.formal.recover.all.v1", versions=hashes, rules=rec.RULE_PIN, pairs=TEST,
               state="sealed", registration=REGISTRATION_PIN, count=len(hashes)*pairs.SIZES["test"])
    print(now(),"aggregate",fs.freeze(root/"sealed.json",value),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ready",action="store_true")
    g.add_argument("--version",nargs="+",choices=list(NAMES))
    g.add_argument("--seal-all",action="store_true")
    p.add_argument("--workers",type=int,default=2,choices=[1,2])
    args=p.parse_args()
    root=args.root.resolve(strict=True)
    print(now(),sys.argv,flush=True)
    if args.seal_all:
        final(root)
        return
    ready=[key for key in NAMES if (root.parent/"sor/pins/test"/f"{key}.json").is_file()
           and not (root/"pins"/f"{key}.json").exists()]
    work=ready if args.ready else args.version
    print(now(),"ready",work,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[pool.submit(seal,root,key) for key in work]
        for t in tasks:
            print(now(),*t.result(),flush=True)


if __name__=="__main__":
    main()
