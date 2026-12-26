"""每个验证视频固定首段，逐版本核对输入和消融控制，不读取活动标签。"""

import argparse
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import numpy as np

from utils.io import bits, need, read, save, sha, verify_files
from ..archive import ROOT, DATA, EXPERIMENT
from ..native import read_clip
from ..roster import register
from . import matrix, perturb, repair

TARGET = EXPERIMENT / "results/ws-matrix-20261227"


def compare_variants(raw, method):
    w = repair.repair(raw)
    alternative = repair.repair(raw, method)
    need(np.array_equal(alternative["alarm"], w["alarm"]), "Different PAD")
    for name in ("idx", "left", "right", "written", "M_remain"):
        need(np.array_equal(alternative[name], w[name]), f"Different {name}")
    if method == "w/o SCG":
        need(not (w["accepted"] & ~alternative["accepted"]).any(), "Missing G0 writes")
        selected = w["accepted"]
        need(
            np.array_equal(
                w["coordinates"][selected], alternative["coordinates"][selected]
            ),
            "G0 changed candidate",
        )
    if method in ("w/o OFMR", "w/o RMFM"):
        for key in ("accepted", "after_offsets"):
            need(np.array_equal(w[key], alternative[key]), "Offset state changed")
        ref = w if method == "w/o RMFM" else repair.repair(raw, "Miss-Only")
        check = (
            np.ones_like(w["observed"])
            if method == "w/o RMFM"
            else w["explicit_missing"]
        )
        need(
            np.array_equal(
                alternative["coordinates"][check], ref["coordinates"][check]
            ),
            "Wrong endpoint or mask control",
        )


def check():
    spec, plan, pairs = matrix.load()
    groups, members = register(EXPERIMENT / "workdir/ws-verify-20261226/import")
    first = [
        next(items)
        for _, items in groupby(groups["validation"], key=lambda k: k.partition("-")[0])
    ]
    need(len(first) == 8 and len(set(first)) == 8, "Expected eight validation videos")
    sources = {
        str(p.relative_to(ROOT)): sha(p)
        for p in (
            matrix.SPEC,
            Path(__file__),
            Path(perturb.__file__),
            Path(repair.__file__),
            Path(matrix.__file__),
            ROOT / "models/mpgcn/dataset/atsr_feeders/volleyball_weak.py",
            perturb.POLICY,
        )
    }
    fingerprints = {}
    for key in first:
        clip = read_clip(DATA, *key.split("-"), hashes=members)
        xy = np.ascontiguousarray(clip.pose[..., :2], dtype=np.float64)
        xy.flags.writeable = clip.ball.flags.writeable = False

        def native(s):
            need(s == key, "Cross-clip read")
            return xy, clip.ball

        make = matrix.provider(native, "validation")
        plans = {
            d: perturb.prepare(xy, split="validation", sample_id=key, draw=d)
            for d in (1, 2, 3)
        }
        before = bits(xy), bits(clip.ball)
        digest = sha256()
        for c, d, method in plan:
            feat = make(key, c, d, method)
            need(
                feat.shape == (4, 4, 41, 216, 1) and np.isfinite(feat).all(),
                "Bad WS-41 JVBM",
            )
            raw = xy if c == "C0" else plans[d].observable(c)
            if method in matrix.REMOVALS:
                compare_variants(raw, method)
            if method == "Miss-Only":
                miss = repair.repair(raw, method)
                need(
                    not miss["accepted"].any()
                    and not miss["alarm"].any()
                    and np.array_equal(miss["after_offsets"], raw),
                    "Miss-Only changed observation",
                )
            if method in ("AT-SR-V", "AT-SR-R", "AT-SR-W", "w/o RMFM"):
                need(
                    np.array_equal(repair.features(raw, clip.ball, method), feat),
                    "Provider mismatch",
                )
            digest.update(np.ascontiguousarray(feat).view("u1"))
        need(before == (bits(xy), bits(clip.ball)), "Modified original input")
        fingerprints[key] = digest.hexdigest()
    verify_files(ROOT, sources)
    return dict(
        split="validation",
        selection="first_clip_per_video",
        videos=len(first),
        versions=len(plan),
        features=len(first) * len(plan),
        comparisons=len(pairs),
        per_draw_comparisons=sum(1 if c == "C0" else 3 for c, _, _ in pairs),
        ablations=[[c, m] for m, cs in matrix.REMOVALS.items() for c in cs],
        inputs=fingerprints,
        sources=sources,
        labels=False,
        training=False,
        test=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = check()
    if args.verify:
        need(read(TARGET / "receipt.json") == result, "WS-41 matrix replay differs")
    else:
        TARGET.mkdir(exist_ok=False)
        save(TARGET / "receipt.json", result)
    print(result)
