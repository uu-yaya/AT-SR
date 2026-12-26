"""Seal coordinates, endpoint decisions and recognition inputs without scoring masks."""

import hashlib

import numpy as np

from mpgcn.dataset.atsr_feeders.volleyball_weak import build_features, apply_rmfm
from ws_inputs import ROOT, HERE, OUT, WORK, VERSIONS, batches, c14_reject
from ws_ofmr import restore_batch
from ws_trace import table
from utils.io import bits, need, now, sha, save


def sources():
    paths = [
        HERE / file
        for file in ("ws_seal.py", "ws_ofmr.py", "ws_inputs.py", "whole41.py")
    ]
    paths.extend(
        ROOT / p
        for p in [
            "models/mpgcn/dataset/atsr_feeders/volleyball_weak.py",
            "models/mpgcn/dataset/atsr_feeders/volleyball.py",
            "models/mpgcn/dataset/utils.py",
            "atsr/pad/gap_endpoint_indexer.py",
            "atsr/ofmr/boundary_aware_linear_interpolator.py",
            "atsr/ofmr/residual_missing_tagger.py",
            "utils/io.py",
        ]
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def seal_one(i, raw, ball, flags, corrected, rej):
    reject = np.r_[rej, [c14_reject(x) for x in raw[len(rej) :]]]
    result = restore_batch(raw, corrected, flags)
    need(
        len(raw) == len(VERSIONS) == len(reject) and not flags[reject].any(),
        "version mismatch",
    )
    # Hash the exact tensors per clip. Keep only this clip in RAM during replay.
    digest = hashlib.sha256()
    features = []
    for xy, remaining in zip(result["coordinates"], result["remaining"], strict=True):
        before = build_features(xy, ball)
        after = apply_rmfm(before.copy(), remaining)
        for feat in (before, after):
            digest.update(np.ascontiguousarray(feat).view("u1"))
        features.append((before, after))
    entry = dict(
        index=i,
        input_xy=bits(raw),
        ball=bits(ball),
        accepted=bits(flags),
        corrected=bits(corrected),
        rejected=bits(reject),
        features=digest.hexdigest(),
        **{k: bits(a) for k, a in result.items()},
    )
    return entry, reject, result, features


def seal():
    index = WORK / "sealed.csv"
    need(
        not index.exists() and not (OUT / "seal.json").exists(), "batch already sealed"
    )
    sources_before = sources()
    records = []
    for args in batches():
        records.append(seal_one(*args)[0])
        if len(records) % 100 == 0:
            print(now(), len(records))
    need(
        len(records) == 773 and sources_before == sources(),
        "incomplete or changed code",
    )
    table(index, records)
    save(
        OUT / "seal.json",
        dict(
            time=now(),
            clips=len(records),
            versions=len(records) * len(VERSIONS),
            inputs=sha(OUT / "inputs.json"),
            index=sha(index),
            sources=sources_before,
            labels=False,
            test=False,
            training=False,
            tensors="SHA256 of pre then post, float64 C-order by condition and draw. Per clip, JVBM shape (4,4,41,216,1)",
        ),
    )


if __name__ == "__main__":
    seal()
