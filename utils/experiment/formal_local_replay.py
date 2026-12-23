"""仅以当前的封存为依赖，从正式输入逐条重算无标签指标并核对既有记录。"""
from pathlib import Path
from itertools import islice
import sys
import numpy as np

from utils.io import sha,need,now
from . import formal_local as api
from . import formal_local_source as src
from . import formal_local_runner as runner
from . import formal_local_rollup as rollup


def replay(folder,pin):
    root=Path(folder).resolve(strict=True)
    summary=api.summary(root,pin)
    receipt=src.fs.pinned(root/"index.json",summary["index"])
    source,p4,memo=src.binding(root.parent)
    need(summary["reader"]==sha(api.__file__) and summary["rollup"]==sha(rollup.__file__) and
         receipt["code"]==runner.implementation() and not receipt["activity_labels"] and
         not receipt["recognition_forward"] and "torch" not in sys.modules,"Code or protocol changed")
    for k,h in summary["files"].items():
        need(sha(root/"tables"/k)==h,"Altered table")
    nr=0
    for key in src.GROUPS:
        seal=api.seal(root,key,receipt)
        need(seal["feature"]==source["pins"][key],"Feature source")
        recorded=api.load_rows(root,key,seal)
        packets=src.packets(root.parent,source,key)
        ledger=runner.p4_inputs(root.parent,key,p4,memo)
        n=0
        for b in range((src.N+seal["step"]-1)//seal["step"]):
            clip=api.blocks(root,key,seal,b)
            for packet,arrays in zip(islice(packets,seal["step"]),clip,strict=True):
                row,detail=runner.score_clip(packet,ledger,p4["figure19"])
                need(row==recorded[n] and set(detail)==set(arrays),"Member record changed")
                for field,value in detail.items():
                    expect=arrays[field]
                    need(value.shape==expect.shape and value.dtype==expect.dtype
                         and np.array_equal(value,expect,equal_nan=True),f"Detail changed {field}")
                rollup.audit_row(row,arrays)
                n+=1
                nr+=len(row["methods"])
        need(n==src.N and next(packets,None) is None,"Unconsumed input")
        print(now(),key,n,nr,flush=True)
    need(nr==receipt["inputs"]==132363 and "torch" not in sys.modules,"Unexpected execution")
    print(now(),"Matched",pin,nr,flush=True)


if __name__=="__main__":
    replay(sys.argv[1],sys.argv[2])
