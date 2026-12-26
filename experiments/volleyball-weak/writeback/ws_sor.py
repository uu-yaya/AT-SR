"""WS-41 原生时间窗。每个版本和每个阈值组合独立构建参考与骨段证据。"""

from pathlib import Path
import argparse
import re
import numpy as np
import yaml
from atsr.pipeline import _config
from atsr.point_indices import idxs
from atsr.sor.reference_features import trace_neighbors
from atsr.sor.independent_temporal_reference_construction import (
    OffsetContext,
    offset_candidates,
)
from atsr.sor.selective_candidate_gate import gate
from utils.experiment.sor_evidence import segments, reductions
from utils.experiment.volleyball_weak.archive import ROOT, EXPERIMENT
from utils.io import need, read, sha
from ws_validation import verify_protocol
from ws_trace import rows

HERE = Path(__file__).resolve().parent
PLAN = HERE / "protocol.yaml"
ARMS = ("G004", "J004", "G005", "J005")
BASE = EXPERIMENT / "workdir/ws-validation-20261226"
BRANCH = ("unavailable", "limb", "head_shoulders", "F1")


def paths():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    name = p.parse_args().run
    need(
        re.fullmatch("ws-writeback-[a-zA-Z0-9_-]+", name),
        "Use a fresh WS-41 writeback run",
    )
    work, out = [EXPERIMENT / k / name for k in ("workdir", "results")]
    need(work.resolve() == work and out.resolve() == out, "Unexpected link")
    return work, out


def sources():
    files = [
        PLAN,
        HERE / "ws_sor.py",
        HERE / "seal.py",
        ROOT / "atsr/pipeline.py",
        ROOT / "atsr/point_indices.py",
        ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml",
        ROOT / "utils/experiment/sor_evidence.py",
        *(ROOT / "atsr/sor").glob("*.py"),
    ]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def setup():
    need(
        sha(PLAN) == "fe3f9200cce135867e8687f8debeb4d6a8c487b3dd98536d76614eeec3f7d84b",
        "Changed design",
    )
    plan = yaml.safe_load(PLAN.read_bytes())
    cfg = verify_protocol(BASE)
    need(
        BASE.name == plan["upstream"]
        and cfg["split"] == plan["split"] == "validation"
        and cfg["clips"] == plan["clips"] == 773
        and tuple(plan["arms"]) == ARMS,
        "Scope mismatch",
    )
    a, b = _config()["offset"], _config()["gate"]
    for k in ("independent_reference", "max_span"):
        need(a[k] == plan[k], "Invalid reference policy")
    for k in ("threshold", "fallback", "no_virtual"):
        need(b[k] == plan[k], "Invalid gate policy")
    need(
        (a["method"], b["method"]) == (plan["candidate"], plan["gate"]),
        "Wrong SOR policy",
    )
    seal = read(BASE / "seal.json")
    extra = read(BASE / "sensitivity/seal.json")
    inputs = read(BASE / "inputs.json")
    need(
        sha(BASE / "seal.json") == extra["original_seal"] == plan["input_seal"]
        and sha(BASE / "sensitivity/seal.json") == plan["extra_seal"]
        and sha(BASE / "inputs.json") == seal["input_sha256"]
        and sha(BASE / "protocol.json") == seal["protocol_sha256"]
        and sha(BASE / "public.csv") == inputs["files"]["public.csv"]
        and sha(BASE / "sealed.csv") == seal["sealed_sha256"]
        and sha(BASE / "sensitivity/index.csv") == extra["index"]
        and not seal["rejected"]
        and not seal["private_read"]
        and not seal["labels_used"]
        and extra["training_only_fit"],
        "Invalid upstream evidence",
    )
    ref = []
    for name in ARMS:
        source = extra if name.endswith("4") else cfg
        ((idx, arm),) = [
            (i, r)
            for i, r in enumerate(source["arms"])
            if r["method"] == name[0] and r["alpha"] == int(name[1:]) / 1000
        ]
        ref.append(
            dict(
                arm=name,
                column=idx,
                origin="extra" if source is extra else "planned",
                **arm,
            )
        )
    return dict(
        **plan,
        grid=ref,
        versions=cfg["versions"],
        seeds=cfg["seeds"],
        sources=sources(),
        design=sha(PLAN),
    )


def public_index():
    simple = [
        rows(BASE / k) for k in ("public.csv", "sealed.csv", "sensitivity/index.csv")
    ]
    for records in simple:
        need(
            [int(r["index"]) for r in records] == list(range(773)),
            "Invalid public index",
        )
    return list(zip(*simple, strict=True))


def load_public(i, index, grid):
    paths = [
        BASE / f"{folder}/{i:04d}.{ext}"
        for folder, ext in (
            ("public", "npy"),
            ("sealed", "npz"),
            ("sensitivity", "npy"),
        )
    ]
    need(
        all(sha(p) == r["sha256"] for p, r in zip(paths, index, strict=True)),
        "Changed inputs",
    )
    xy = np.load(paths[0], allow_pickle=False)
    with np.load(paths[1], allow_pickle=False) as f:
        peak, score, can, bits = [f[k] for k in ("peak", "score", "can", "alarm_bits")]
        need(not f["reject"].any(), "Rejected PAD window")
    extra = np.load(paths[2], allow_pickle=False)
    need(
        int(index[-1]["peaks"]) == peak.sum() and not (peak & ~can).any(),
        "Invalid PAD peaks",
    )
    cuts = np.array([np.broadcast_to(r["threshold"], 17) for r in grid])
    alarms = peak[None] & (score[None] > cuts[:, None, None, None, :])
    for k, r in enumerate(grid):
        generated = (
            alarms[k][peak] if r["origin"] == "extra" else alarms[k].reshape(19, -1)
        )
        recorded = (extra if r["origin"] == "extra" else bits)[r["column"]]
        need(
            np.array_equal(
                np.packbits(generated, axis=-1, bitorder="little"), recorded
            ),
            "PAD decision differs from seal",
        )
    return xy, alarms, score, can, cuts


def candidates(z, alarm, cuts):
    """仅在独立的人物槽位轴拼批。时序参考和骨段邻域均限同一槽位。"""
    raw = z["raw"]
    obs = z["observed"]
    need(
        alarm.shape == obs.shape
        and not (alarm & ~obs).any()
        and not alarm[:2].any()
        and not alarm[-2:].any()
        and not (alarm[2:-2] & ~z["can"]).any(),
        "Alarm out of domain",
    )
    states = np.zeros_like(obs, dtype=np.int8)
    states[z["explicit_missing"]] = 1
    states[obs] = 2
    states[2:-2][obs[2:-2]] = 3
    states[2:-2][z["can"]] = 4
    states[alarm] = 5
    t, p, j = np.nonzero(alarm)
    tmp = z["temporary"]
    usable = obs | z["filled"]
    both = usable[t - 1, p, j] & usable[t + 1, p, j]
    near = (tmp[t - 1, p, j] + tmp[t + 1, p, j]) * 0.5
    ok = both & np.isfinite(near).all(1)
    near[~ok] = np.nan
    old = trace_neighbors(z, t, p, j, states, ok)
    score = z["score"][t - 2, p, j]
    threshold = cuts[j]
    old.update(
        idx=idxs(0, t, p, j),
        observed_xy=raw[t, p, j],
        candidate_xy=near,
        available=ok,
        reason=np.where(~both, 2, np.where(ok, 0, 4)),
        L_obs=z["scale"][p],
        score=score,
        ratio=score / threshold,
        threshold=threshold,
        selection_threshold=threshold,
        is_g=np.full(len(j), np.all(cuts == cuts[0]), bool),
        is_high_only=np.zeros(len(j), bool),
    )
    spec, rule = _config()["offset"], _config()["gate"]
    records = offset_candidates(
        OffsetContext(raw, old),
        spec["method"],
        max_span=spec["max_span"],
        base=spec["independent_reference"],
    )
    evidence = segments(z, alarm, records)
    gain = reductions(evidence)["ext"]
    need(
        not (evidence["segment_reason"] == "nonfinite").any()
        and np.array_equal(evidence["used"].any(1), np.isfinite(gain)),
        "Invalid BLCE calculation",
    )
    selected, branch = gate(
        dict(
            available=records["available"],
            limb_ext=np.where(j > 4, gain, np.nan),
            head_ext=np.where(j <= 4, gain, np.nan),
        ),
        rule["method"],
        rule["threshold"],
        rule["fallback"],
        rule["no_virtual"],
    )
    code = np.full(len(j), 255, np.uint8)
    for k, label in enumerate(BRANCH):
        code[branch == label] = k
    need(
        (code < 4).all() and not (selected & ~records["available"]).any(),
        "Unknown gate decision",
    )
    return dict(
        idx=records["idx"][:, 1:],
        candidate=records["candidate_xy"],
        accepted=selected,
        available=records["available"],
        source=records["source"],
        reason=records["reason"],
        branch=code,
        gain=gain,
        ref=records["ref_frames"],
    )
