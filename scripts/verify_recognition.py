"""Compare newly generated development inputs and all arm predictions with frozen C2/C3 rows."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.io import mapped, need, read, save, sha, verify_files
from experiments.f1.config import arms, protocol


def verify(reference, run):
    config, matrix, _ = protocol()
    names = read(run/"inputs/roster.json")
    legacy_inputs = reference.parent/"PAD-Pilot/runs/e1_v1/inputs"
    id_map = {name:i for i,name in enumerate(read(legacy_inputs/"samples.json"))}
    ids = [id_map[n] for n in names]
    histories = {label:reference/f"runs/r2_{label}_v1" for label in ("c2","c3")}
    seals = {key:read(folder/"predictions_frozen.json") for key,folder in histories.items()}
    alias = {"U":"V0", "Mask":"V1", "Basic-Frozen":"V2", "Full":"V4"}
    freeze_path = run/"predictions/predictions_frozen.json"
    need(sha(freeze_path) == (run/"predictions/predictions_frozen.sha256").read_text().split()[0], "预测封存")
    freeze = read(freeze_path)
    largest = 0.
    records = []
    for version, row in matrix.items():
        a = mapped(run/"inputs"/(version+".npy"))
        b = mapped(legacy_inputs/"observations"/(version+".npy"))[ids]
        need(a.dtype == b.dtype and np.array_equal(a,b,equal_nan=True), "扰动重放不一致 "+version)
        current = run/"predictions"/version
        need(sha(current/"READY.json") == freeze["versions"][version], "版本预测封存不一致")
        verify_files(current, read(current/"READY.json")["files"])
        for name in arms(row):
            label = "c3" if name.startswith("wo_") else "c2"
            parent = alias.get(name,name)
            entry = histories[label]/"predictions"/version/parent
            need(sha(entry/"receipt.json") == seals[label]["entries"][version+"/"+parent], "历史方法回执不同")
            historic = read(entry/"receipt.json")["files"]
            for key in ("logits.npy","pred.npy","valid.npy"):
                need(sha(entry/key)==historic[key], "历史预测指纹不符")
            valid = mapped(current/name/"valid.npy")
            need(np.array_equal(valid,mapped(entry/"valid.npy")[ids]), "样本有效性不一致")
            logits, expected = mapped(current/name/"logits.npy"), mapped(entry/"logits.npy")[ids]
            diff = float(np.abs(logits[valid] - expected[valid]).max(initial=0.0))
            predicted = mapped(current/name/"pred.npy")
            need(np.array_equal(predicted,mapped(entry/"pred.npy")[ids]) and diff <= 0.0002, f"{version}/{name} logits")
            largest = max(largest, diff)
            records.append({"version":version,"method":name,"n":len(names),"max_abs_logit":diff,"all_argmax_equal":True})
    return dict(success=True,development_sample_ids=names, versions=len(matrix), conditions=8,
                method_versions=len(records),logical_predictions=sum(r["n"] for r in records),max_abs_logit=largest,
                same_reconstructed_inputs=len(names)*len(matrix), tolerance=0.0002,
                model=freeze["model"], predicted_before_scoring=True, comparisons=records)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=verify(args.reference.resolve(),args.run.resolve())
    save(args.out,report)
    print(json.dumps({k:report[k] for k in ("logical_predictions","max_abs_logit","same_reconstructed_inputs")}))
