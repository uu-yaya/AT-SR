"""Recompute all F1 tables from the sealed run in a separate destination."""
import gzip
import hashlib
import zipfile
from pathlib import Path

import numpy as np

from evaluation.io import need, read, save, sha, verify_files

DELIVERY_SHA = "2a522dab0ddfc0579cd717dd343ea554e4739ff2b55a029f2efecf266ec973dd"


def audit_source(run):
    receipt = run / "receipts/delivery_validation.json"
    need(sha(receipt) == DELIVERY_SHA, "F1 验收回执与登记值不同")
    record = read(receipt)
    seal = run / "predictions/predictions_frozen.json"
    need(record["official_eval_complete"] and record["frozen_before_label_join"] and
         sha(seal) == record["predictions_sha256"], "F1 预测封存指纹不同")
    for version, digest in read(seal)["versions"].items():
        vdir = run / "predictions" / version
        need(sha(vdir/"READY.json") == digest, "版本封存指纹不同")
        verify_files(vdir, read(vdir/"READY.json")["files"])
    for sub, key in (("receipts", "checks_sha256"),
                     ("scores", "scores_sha256"), ("reports", "reports_sha256")):
        verify_files(run / sub, record[key])
    if (run/"implementation").is_dir():
        verify_files(run/"implementation", record["run_code_sha256"])
    else:
        with zipfile.ZipFile(run/"executed_source.zip") as archive:
            need(set(archive.namelist()) == set(record["run_code_sha256"]), "执行快照文件不完整")
            for name, digest in record["run_code_sha256"].items():
                need(hashlib.sha256(archive.read(name)).hexdigest() == digest, f"执行快照已改变 {name}")
    return record


def compare(run, output, record, *, recognition_only=False):
    source = run / "scores"
    entries = {}
    for name in record["scores_sha256"]:
        if recognition_only and name.startswith(("coordinate_", "missing_common_")):
            continue
        a, b = source / name, output/"scores"/name
        if name == "label_join.json":
            original, fresh = read(a), read(b)
            fields = ("freeze_sha256", "official_common_valid", "class_order", "roster_sha256", "excluded")
            ok = all(original[k] == fresh[k] for k in fields)
        elif name == "bootstrap_design.json":
            old, new = read(a), read(b)
            ok = {k:v for k,v in old.items() if k != "at"} == {k:v for k,v in new.items() if k != "at"}
        elif name.endswith(".gz"):
            with gzip.open(a,"rb") as left, gzip.open(b,"rb") as right:
                ok = left.read() == right.read()
        elif name.endswith(".npz"):
            with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
                ok = set(left.files) == set(right.files) and all(np.array_equal(left[k],right[k]) for k in left.files)
        else:
            ok = sha(a) == sha(b)
        entries[name] = {"source_sha256":sha(a), "recomputed_sha256":sha(b), "content_equal":bool(ok)}
        need(ok, f"F1 复算差异 {name}")
    freeze = read(run/"predictions/predictions_frozen.json")
    save(output/"receipts/f1_replay.json", dict(success=True, recognition_only=recognition_only, delivery_sha256=DELIVERY_SHA,
         frozen_prediction_sha256=record["predictions_sha256"], versions=len(freeze["versions"]),
         logical_arms=freeze["logical_arms"], logical_rows=freeze["logical_rows"],
         common_valid=record["common_valid"], new_official_forwards=0,
         historical_implementation_files=len(record["run_code_sha256"]), comparison=entries,
         equality="CSV and NPY bytewise; compressed content and arrays after decoding; join provenance and bootstrap timestamps separately"))
