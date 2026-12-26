"""C14 正式局部评价。先按冻结名册生成输入，再仅从受扰坐标与球轨迹封存。"""

import argparse
import csv
from pathlib import Path

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball_weak import apply_rmfm, build_features
from utils.experiment.inputs.build import fingerprint
from utils.experiment.volleyball_weak import freeze
from utils.experiment.volleyball_weak.archive import ROOT, DATA, EXPERIMENT
from utils.experiment.volleyball_weak.native import read_clip
from utils.experiment.volleyball_weak.roster import register, roster
from utils.experiment.volleyball_weak.runner import perturb, repair
from utils.experiment.volleyball_weak.runner.model_support import IMPORT
from utils.io import bits, need, now, read, save, sha, verify_files

RUN = "ws-c14-local-v1"
WORK = EXPERIMENT / "workdir" / RUN
OUT = EXPERIMENT / "results" / RUN
FROZEN = EXPERIMENT / "frozen"
STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
DRAWS = (1, 2, 3)
SCOPE = dict(
    batch=RUN,
    condition="C14",
    split="test",
    videos=16,
    clips=1337,
    versions=4011,
    seeds=list(perturb.SEEDS),
    verification=STAMP,
    formal=True,
    labels=False,
    training=False,
    recognition=False,
)


def frozen():
    check = freeze.check(installed=True)
    cfg = read(FROZEN / "protocol.json")
    keys = roster()["test"]
    need(
        check["verification"] == STAMP
        and cfg["rng"]["protocol"] == perturb.PROTOCOL
        and cfg["rng"]["data"] == perturb.DATA
        and cfg["rng"]["numpy"] == np.__version__
        and cfg["seeds"] == SCOPE["seeds"]
        and cfg["controls"]["recognition"]["C14"] == ["w/o RMFM", "AT-SR-W"]
        and cfg["controls"]["part_frames"]["C14"] == 41
        and len(keys) == 1337
        and freeze.partition(keys) == read(FROZEN / "split.json")["parts"]["test"],
        "C14 scope differs from the approved WS-41 protocol",
    )
    return keys


def hashes(paths):
    return {str(p.resolve().relative_to(ROOT)): sha(p) for p in paths}


def table(path, values):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def prepare(keys):
    groups, members = register(IMPORT)
    need(groups["test"] == keys, "Changed WS-41 test roster")
    public, private = WORK / "public", WORK / "private"
    public.mkdir(parents=True, exist_ok=False)
    private.mkdir()
    inputs = []
    for i, key in enumerate(keys):
        clip = read_clip(DATA, *key.split("-"), hashes=members)
        xy = np.ascontiguousarray(clip.pose[..., :2], dtype=np.float64)
        raw, manifests = [], []
        for draw in DRAWS:
            plan = perturb.prepare(xy, split="test", sample_id=key, draw=draw)
            raw.append(plan.observable("C14"))
            manifests.append(plan.whole[1])
        name = f"{i:04d}.npz"
        np.savez(public / name, raw=np.stack(raw), ball=clip.ball)
        np.savez(private / name, xy=xy, manifest=fingerprint(manifests))
        inputs.append(
            dict(
                sample=key,
                public=sha(public / name),
                private=sha(private / name),
                ball=bits(clip.ball),
            )
        )
        if (i + 1) % 200 == 0:
            print(now(), "prepared", i + 1, flush=True)
    table(WORK / "inputs.csv", inputs)


def batches(keys):
    for i, (key, row) in enumerate(zip(keys, rows(WORK / "inputs.csv"), strict=True)):
        f = WORK / f"public/{i:04d}.npz"
        need(
            key == row["sample"] and sha(f) == row["public"], "Changed C14 public input"
        )
        with np.load(f, allow_pickle=False) as data:
            raw, ball = data["raw"], data["ball"]
        need(
            bits(ball) == row["ball"] and raw.shape == (3, 41, 12, 17, 2),
            "C14 ball or shape mismatch",
        )
        yield i, row, raw, ball


def infer(raw, ball):
    """两组只共享可观测输入，固定最终骨架及剩余缺失掩码。"""
    state = repair.repair(raw, "AT-SR-W")
    before = build_features(state["coordinates"], ball)
    after = apply_rmfm(before.copy(), state["M_remain"])
    output = fingerprint({k: bits(np.asarray(v)) for k, v in state.items()})
    return (
        dict(raw=bits(raw), state=output, before=bits(before), after=bits(after)),
        state,
        before,
        after,
    )


def seal(*, authorize_local=False):
    need(authorize_local is True, "Explicit local C14 authorization required")
    keys = frozen()
    need(not OUT.exists() and not WORK.exists(), "Existing C14 run")
    source = hashes([Path(__file__)])
    prepare(keys)
    index = sha(WORK / "inputs.csv")
    results = []
    for i, row, raw, ball in batches(keys):
        for d, data in zip(DRAWS, raw, strict=True):
            digest, *_ = infer(data, ball)
            results.append(dict(sample=row["sample"], draw=d, **digest))
        if (i + 1) % 200 == 0:
            print(now(), "sealed", i + 1, flush=True)
    need(
        len(results) == SCOPE["versions"]
        and index == sha(WORK / "inputs.csv")
        and frozen() == keys,
        "Inconsistent C14 seal",
    )
    verify_files(ROOT, source)
    table(WORK / "sealed.csv", results)
    OUT.mkdir(exist_ok=False)
    save(
        OUT / "seal.json",
        dict(
            **SCOPE,
            schema="atsr.ws41.local.c14.seal.v1",
            time=now(),
            numpy=np.__version__,
            sources=source,
            inputs=index,
            sealed=sha(WORK / "sealed.csv"),
            methods=["w/o RMFM", "AT-SR-W"],
        ),
    )
    print(now(), "C14 seal", sha(OUT / "seal.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--authorize-local", required=True, action="store_true")
    seal(**vars(parser.parse_args()))
