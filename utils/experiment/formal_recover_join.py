"""跨实验 1.4B 与 3.1 的去重端点，核对两份独立评分证据。"""
import gzip
import json
from pathlib import Path
import sys
import zlib
import numpy as np
from . import formal_pairs_source as fs
from .formal_pairs_summary import write_csv
from .formal_recover_score import authorize
from .inputs.build import fingerprint
from utils.io import sha,need,now

D4="d41d3052a67699d29e2bac3f10d2874d7f467a8b7ac6f7fe58b75385e3af5308"
D12="a436196377e4d83947bba264d08d98d3b8f5b743470a22cdce5ae33f3cdac2a3"


def check(root):
    authorize(root)
    base=root.parent/"pad/evaluation/test/D4"
    pad=fs.pinned(base/"report.json",D4)
    recovery=fs.pinned(root/"tables/report.json",D12)
    output=[]
    for c in ("C5","C6"):
        for d in (1,2,3):
            key=f"{c}-{d}"
            rec=recovery["steps"][key]
            for suffix in (".npz",".jsonl.gz"):
                need(sha(base/(key+suffix))==pad["files"][key+suffix],"D4 record")
            p=root/"score"/key/"members.json.zlib"
            need(sha(p)==rec["files"][p.name],"D12 record")
            members=json.loads(zlib.decompress(p.read_bytes()))
            with gzip.open(base/(key+".jsonl.gz"),"rt") as f:
                for a,s in zip(members,f,strict=True):
                    b=json.loads(s)
                    need(all(a[k]==b[k] for k in ("condition","draw","video","anchor","token")),"D4/12 key")
            with np.load(base/(key+".npz"),allow_pickle=False) as data:
                points=data["points"]
            def packed(mask):
                take=points[points[mask]]
                cols=[take[k].tolist() for k in ("member","frame","slot","joint")]
                out=set(zip(*cols,strict=True))
                need(len(out)==len(take),"Duplicate D4 endpoint")
                return out
            pre=packed("endpoint")
            artificial=packed("artificial_endpoint")
            gap={(m["index"],*q["point"]) for m in members for q in m["endpoints"]["points"]}
            need(artificial==gap and len(gap)==rec["D12"]["n"] and
                 len(pre&gap)==rec["D12"]["shared"] and len(pre-gap)==rec["D12"]["mcti_only"]
                 and len(gap-pre)==rec["D12"]["artificial_only"],"D4/12 cross-check")
            output.append(dict(condition=c,draw=d,clips=len(members),D4=len(pre),D12=len(gap),
                intersection=len(pre&gap),only_D4=len(pre-gap),only_D12=len(gap-pre),
                identities=fingerprint([m["token"] for m in members]),
                D4_keys=fingerprint(sorted(pre)),D12_keys=fingerprint(sorted(gap))))
    digest=write_csv(root/"joins/D4_D12.csv",output)
    print(now(),fs.freeze(root/"joins/receipt.json",dict(D4=D4,D12=D12,code=sha(__file__),
        records=sum(r["clips"] for r in output),endpoints=sum(r["intersection"] for r in output),
        table=digest)),flush=True)


if __name__=="__main__":
    check(Path(sys.argv[1]))
