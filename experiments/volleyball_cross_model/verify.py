"""Compare a sealed development run with C2/V4 and a separate author-native inference."""
import argparse
import csv
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from atsr.access import install_blind_guard
from atsr.recognizers.profiles import artifact, digest, resource, verify
from evaluation.io import bits, need, read, save
from evaluation.paired.config import Experiment

SAMPLE = "3-25020"
VERSION = "P5_s1"


def reference_module(name, file):
    spec = importlib.util.spec_from_file_location(name,file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(left, right, tol=0.0):
    x,y = np.asarray(left),np.asarray(right)
    need(x.shape == y.shape and x.size > 0, "Reference shape mismatch")
    error = float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))
    need(error <= tol, f"Maximum absolute difference {error} exceeds {tol}")
    return dict(shape=list(x.shape),max_abs=error,actual_sha256=bits(x),reference_sha256=bits(y),tolerance=tol)


def row(rows, version, model, arm):
    hits = [r for r in rows if (r["sample"],r["version"],r["model"],r["method"]) == (SAMPLE,version,model,arm)]
    need(len(hits)==1,"Missing or duplicate prediction")
    return hits[0]


def mpgcn_check(exp, run, hist, rows):
    provenance = read(exp.root/"examples/volleyball/provenance.json")["single_window"]
    pred = hist/"runs/r2_c2_v1/predictions"/VERSION/"V4"
    coord = hist/"runs/r2_c2_v1/coordinates"/VERSION
    files = {}
    def check(path, expected):
        files[str(path.relative_to(hist))] = verify(path,expected)
    check(pred/"receipt.json",provenance["reference_prediction_receipt_sha256"])
    reference = read(pred/"receipt.json")
    check(coord/"receipt.json",reference["sources"]["coordinate_receipt_sha256"])
    for home, receipt, names in ((pred,reference,("input_and_alias.csv.gz","logits.npy")),
                                  (coord,read(coord/"receipt.json"),("V4.npy","masks.npz"))):
        for name in names:
            check(home/name,receipt["files"][name])
    with gzip.open(pred/"input_and_alias.csv.gz","rt",encoding="utf-8-sig") as f:
        roster = list(csv.DictReader(f))
    selected = [r for r in roster if r["sample_id"]==SAMPLE]
    need(len(selected)==1,"Missing C2 sample")
    i = int(selected[0]["row"])
    expected = np.load(coord/"V4.npy",mmap_mode="r")[i]
    with np.load(coord/"masks.npz") as masks:
        remain = np.unpackbits(masks["V4_remain"][i],axis=-1,count=17).astype(bool)
    case = run/SAMPLE/VERSION
    with np.load(case/"coordinates.npz") as current:
        xy = compare(current["repaired"],expected)
        mask = compare(current["remaining"],remain)
    native = hist/"atsr/_r0.py"
    check(native,"5f64d6d5ebe434dc25f667bdeec9d74337ade95722ee12dad77ba16196739c85")
    check(hist/"atsr/graph.json","6b0a0033bb4b6ed09c92bcbe8a04bc301fb6049068440007a198641f26abf1f5")
    graph = SimpleNamespace(**read(hist/"atsr/graph.json"))
    ball = np.load(exp.root/"examples/volleyball/ball.npy",allow_pickle=False)
    need(bits(ball)==selected[0]["ball_sha256"],"Historical ball differs")
    streams = reference_module("c4_original_features",native).four_streams(expected[None],ball[None],remain[None],graph)[0].astype(np.float32)
    need(bits(streams)==selected[0]["features_sha256"],"Historical input feature digest differs")
    with np.load(case/"mpgcn_epoch50_repaired_rmfm.npz") as calculated:
        features = {key:compare(calculated[key],v) for key,v in zip("JVBM",streams,strict=True)}
    logits = np.load(pred/"logits.npy",mmap_mode="r")[i]
    actual = np.array(row(rows,VERSION,"mpgcn_epoch50","repaired_rmfm")["logits"],dtype=np.float32)
    need(actual.argmax()==logits.argmax(),"Historical prediction differs")
    return dict(row=i,sample=SAMPLE,coordinates=xy,remaining=mask,streams=features,
                frozen_features_sha256=bits(streams),logits=compare(actual,logits,2e-4),
                actual_logits=actual.tolist(),reference_logits=logits.tolist(),source_sha256=files)


def native_composer(exp, run, rows):
    spec = next(m for m in exp.models if m["adapter"]=="composer_volleyball")
    source = artifact(exp.root,spec,"source")
    for rel,sha in spec["source_hashes"].items():
        verify(source/rel,sha)
    cfg_path = source/spec["model_config"]
    verify(cfg_path,spec["model_config_sha256"])
    args = SimpleNamespace(**yaml.safe_load(cfg_path.read_bytes()))
    raw = artifact(exp.root,exp.dataset,"raw_root")
    video,anchor = map(int,SAMPLE.split("-"))
    pose = raw/exp.dataset["pose_file"].format(video=video,clip=anchor)
    ball = raw/exp.dataset["ball_file"].format(video=video,clip=anchor)
    vp = source/"datasets/volleyball.py"
    reader_type = reference_module("native_author_volleyball",vp).Volleyball
    native = reader_type.__new__(reader_type)
    native.args,native.split = args,"test"
    native.clip_joints_paths,native.clip_ball_paths,native.clips = [pose],[ball],[(str(video),str(anchor))]
    # These two fields are only returned by the native dataset and are discarded before forward.
    native.annotations = [-1]
    import pickle
    with pose.open("rb") as handle:
        frames = sorted(pickle.load(handle))
    native.annotations_each_person = [{f:np.full((args.N,1),-1) for f in frames}]
    boxes = exp.root/exp.dataset["boxes_file"]
    verify(boxes,exp.dataset["boxes_sha256"])
    with boxes.open("rb") as handle:
        native.tdata = {(video,anchor):pickle.load(handle,encoding="latin1")[video,anchor]}
    stats = resource(spec["stats"])
    verify(stats,spec["stats_sha256"])
    native.stats = json.loads(stats.read_bytes())["stats"]
    joints,_,_,_,_,ball_tensor = native[0]
    frozen = row(rows,"P0",spec["id"],"input")
    selected = frames[args.frame_start_idx:args.frame_end_idx+1:args.frame_sampling]
    need(selected==frozen["frames"],"Author reader frame IDs differ")
    with np.load(run/SAMPLE/"P0"/(spec["id"]+"_input.npz")) as actual:
        inputs = {name:compare(actual[name],value.numpy()) for name,value in zip(spec["features"],(joints,ball_tensor),strict=True)}
    w = artifact(exp.root,spec,"weight")
    verify(w,spec["weight_sha256"])
    # This verifier runs in its own process, directly importing the unedited author files.
    sys.path.insert(0,str(source))
    device = torch.device(spec["device"])
    cwd = Path.cwd()
    try:
        os.chdir(source)
        from models.composer import COMPOSER
        net = COMPOSER(args)
        net.load_state_dict(torch.load(w,map_location="cpu",weights_only=False)["state_dict"],strict=True)
        net.to(device).eval()
        with torch.inference_mode(), patch.object(torch.Tensor,"cuda", lambda t,*a,**kw: t.to(device)):
            logits = net(joints[None].to(device),ball_tensor[None].to(device))[0][-1][-1][0].cpu().numpy()
    finally:
        os.chdir(cwd)
    actual = np.asarray(frozen["logits"],dtype=np.float32)
    need(actual.argmax()==logits.argmax(),"Native COMPOSER argmax differs")
    return dict(sample=SAMPLE,frames=selected,person_ids=frozen["persons"],features=inputs,
                logits=compare(actual,logits,1e-5),actual_logits=actual.tolist(),native_logits=logits.tolist(),
                weight_sha256=spec["weight_sha256"],source_commit=spec["commit"],stats_sha256=spec["stats_sha256"],
                reference="author Volleyball.__getitem__ and COMPOSER.forward; CPU tensor placement; inert return labels",
                stats_origin="39 training videos; author stage-1 statistics procedure; fixed local seed 1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--history",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--recognizer",action="append")
    opts = parser.parse_args()
    run = opts.run_dir.resolve()
    install_blind_guard()
    exp = Experiment.read(opts.experiment,opts.recognizer)
    frozen = read(run/"predictions_frozen.json")
    for f,sha in frozen["files"].items():
        verify(run/f,sha)
    actual_setup = read(run/"run.json")
    need(actual_setup["config_sha256"]==exp.fingerprints and
         [m["profile"]["id"] for m in actual_setup["recognizers"]]==[m["id"] for m in exp.models],
         "Experiment fingerprint or selected recognizers differ")
    rows = read(run/"predictions.json")["rows"]
    checks = dict(mpgcn=mpgcn_check(exp,run,opts.history.resolve(),rows))
    if any(m["adapter"]=="composer_volleyball" for m in exp.models):
        checks["composer"] = native_composer(exp,run,rows)
        for version in exp.spec["perturbations"]:
            for arm in exp.spec["methods"]:
                x = row(rows,version["id"],"mpgcn_epoch50",arm)
                y = row(rows,version["id"],"composer_original",arm)
                need(x["coordinate_sha256"]==y["coordinate_sha256"],"Models saw different coordinates")
    if opts.output.exists():
        raise FileExistsError(opts.output)
    save(opts.output,dict(passed=True,checks=checks,prediction_receipt_sha256=digest(run/"predictions_frozen.json")))
    print(opts.output)


if __name__ == "__main__":
    main()
