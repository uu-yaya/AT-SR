"""F06 只读评分。按已核对的 F05 身份连接 F03，不另选点或构造候选。"""

from collections import Counter
from math import fsum

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from .preflight_pad_score import _members
from .predict import sor
from .scoring import (
    sor_gates,
    sor_matched,
    sor_offsets,
    sor_quality,
    sor_ranking,
    sor_selection,
    sor_stage,
    sor_sweep,
    sor_writeback,
)


def _ranking(info, z, truth, scales, b):
    # sor_ranking.summarize 的内存入口。D7 只取有证据且可评价的命中点。
    off = truth["offset"]
    hit = off[tuple(b["idx"][:, 1:].T)]
    count = Counter(b["evidence_status"][hit])
    points = []
    for i, delta in sor_quality.gains(z, truth, scales, b).items():
        if b["evidence_status"][i] == "no_evidence":
            continue
        t, p, j = map(int, b["idx"][i, 1:])
        scores = {
            s: float(b["score" if s == "pad" else s][i]) for s in sor_ranking.SCORES
        }
        need(all(np.isfinite(v) for v in scores.values()), "Invalid D7 score")
        points.append(
            dict(
                token=info["token"],
                condition=info["condition"],
                draw=info["draw"],
                key=[info["video"], info["anchor"], int(z["persons"][p]), j, t],
                alarm_index=i,
                **delta,
                **scores,
            )
        )
    need(len(points) == count["finite"], "D7 common set differs")
    return dict(
        info,
        points=points,
        offsets=int(off.sum()),
        missed=int(off.sum() - hit.sum()),
        no_candidate=count["no_candidate"],
        no_evidence=count["no_evidence"],
    )


def _sweep(info, z, truth, scales, d):
    # 与 sor_sweep.clip 同口径。仅保留内存计数和逐点误差和，不写 npz。
    off = truth["offset"]
    obs = truth["reference_observed"] & ~off & ~truth["missing"]
    ref = truth["reference"]
    _, p, _ = np.nonzero(off)
    err = np.linalg.norm(d["after_offsets"][:, off] - ref[off], axis=-1) / scales[p]
    modified = d["changed"][:, obs]
    need(
        np.isfinite(err).all()
        and np.array_equal(z["raw"][obs], ref[obs])
        and not (modified[1:-1] & ~modified[:-2]).any(),
        "Invalid sweep truth or modification",
    )
    return dict(
        info,
        offsets=int(off.sum()),
        untouched=int(obs.sum()),
        valid=int(d["available"].sum()),
        accepted=d["decision"].sum(axis=1).tolist(),
        modified=modified.sum(axis=1).tolist(),
        error_sum=[fsum(row) for row in err],
    )


def _matched(info, z, truth, scales, b, top, full_id):
    member = dict(
        token=info["token"],
        sha256=info["pad_sha256"],
        full_id=full_id,
        ranks=top["rank"].tolist(),
        full_rows=np.flatnonzero(b["decision"]).tolist(),
        topk_rows=np.flatnonzero(top["decision"]).tolist(),
        full_changes=int(b["changed"].sum()),
        topk_changes=int(top["changed"].sum()),
    )
    clip = sor_matched.contributions(member, info, z, truth, scales, b, top)
    sor_matched.verify_points(clip, z, truth, scales, b, top)
    return clip


def _group(group):
    budget = group["budget"]
    rows = group["rows"]
    return dict(
        group["meta"],
        **budget,
        accepted=budget["K"] + budget["M"],
        modified=sum(int(r["topk"]["changed"].sum()) for r in rows),
        full_changes=sum(int(r["writeback"]["changed"].sum()) for r in rows),
    )


def evaluate(seal, pin, pad_seal, request, private):
    registry = {
        src["token"]: (rec["B"], src, truth)
        for rec, src, truth in _members(pad_seal, request, private)
    }
    tables = {}
    direct, ranking, sweep, writes, matched, groups = [], [], [], [], [], []
    controls = {"limb": [], "retain": []}
    for g in seal["groups"]:
        meta = g["meta"]
        if meta["source"] == "F07":
            continue
        if meta["source"] != "A2":
            groups.append(_group(g))
        for pos, row in enumerate(g["rows"]):
            z, src, truth = registry[row["token"]]
            scales, _ = torso_scales(
                truth["reference"], truth["reference_observed"], COCO
            )
            info = {
                k: src[k]
                for k in ("token", "video", "anchor", "condition", "draw", "seed")
            }
            info.update(position=pos, group=meta["group"], pad_sha256=row["pad_sha256"])
            if meta["source"] == "A2":
                sweep.append(_sweep(info, z, truth, scales, row["sweep"]))
                continue
            b = row["writeback"]
            write = sor_writeback.clip(info, z, truth, scales, b)
            writes.append(write)
            matched.append(
                _matched(info, z, truth, scales, b, row["topk"], write["full_id"])
            )
            if "direct" in row:
                outputs = {
                    m: sor_stage.validate(z, sor.full_alarm(z), dict(d), m)
                    for m, d in row["direct"].items()
                }
                direct.append(sor_offsets.clip(info, z, truth, outputs))
            if src["condition"] != "C0":
                ranking.append(_ranking(info, z, truth, scales, b))
            if "limb" in row:
                full = sor_writeback.full_result(b)
                for name, clips in controls.items():
                    alternative = sor_gates._evidence(full) | row[name]
                    clip = sor_gates.clip(
                        info, z, truth, scales, {name: alternative, "full": full}
                    )
                    need(
                        clip["full_id"] == write["full_id"], "Inconsistent SCG decision"
                    )
                    clips.append(clip)
    if request["split"] == "validation":
        tables["2.3A2"] = sor_sweep.summary(sweep)
    else:
        tables["2.1"] = sor_offsets.summary(direct)
        tables["2.2A"] = sor_ranking.summary(ranking)
        tables["2.2B"] = sor_gates.summary(controls["limb"], ["limb", "full"])
        tables["2.3A1"] = sor_gates.summary(controls["retain"], ["retain", "full"])
        tables["2.3B"] = sor_writeback.summary(writes)
        tables["2.3C"] = sor_selection.report(groups, matched)
    return dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        split=request["split"],
        counts=dict(seal["counts"]),
        sor_pin=pin,
        pad_pin=seal["pad_pin"],
        manifest_pin=seal["manifest_pin"],
        tables=tables,
    )
