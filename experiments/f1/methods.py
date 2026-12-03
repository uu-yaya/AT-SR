"""Registered F1 comparators on one blind observation window."""
import numpy as np
from atsr import repair_window
from atsr.pipeline import _config
from atsr.sor.independent_temporal_reference_construction import offset_candidates, prepare_offsets, apply_offsets
from atsr.sor.bone_length_consistency_evaluation import candidate_evidence
from atsr.sor.selective_candidate_gate import gate
from atsr.ofmr.post_offset_endpoint_sampler import restore_missing
from evaluation.io import need
from .config import ALL, MA, O0

KEYS = ("raw","temporary","observed","explicit_missing","filled","gap_kind","gap_length",
        "left_frame","right_frame","score","scale","can","reject")

def window(xy, include_m0, audit=False):
    full = repair_window(xy)
    state = {k:getattr(full.pad,k) for k in KEYS}
    alarm = np.zeros_like(full.pad.observed)
    alarm[full.pad.frames] = full.pad.alarm
    state["alarm"] = alarm
    rows=full.candidates
    context=prepare_offsets(state)
    o0=offset_candidates(context,"O0")
    settings = _config()
    rule = settings["gate"]
    take, _ = gate(candidate_evidence(state, o0), rule["method"], rule["threshold"],
                   rule["fallback"], rule["no_virtual"])
    xy_out={"Full":full.coordinates}
    index=tuple(rows["idx"][:,1:].T)
    accepted=full.offset_accepted[index]
    def generate(r,mask,method):
        centre=np.zeros_like(alarm)
        centre[tuple(r["idx"][mask,1:].T)]=True
        post=apply_offsets(xy,r,accepted=mask)
        val=restore_missing(state,post,centre,method)
        need(np.array_equal(val["M_remain"],full.M_remain),"Per-method final missing mask mismatch")
        for field in ("idx","left","right","written"):
            need(np.array_equal(val[field],full.missing_endpoints[field]),"Changed gap identity/endpoint: "+field)
        return val["coordinates"]
    xy_out[ALL]=generate(rows,rows["available"],"M-B")
    xy_out[MA]=generate(rows,accepted,"M-A")
    xy_out[O0]=generate(o0,take,"M-B")
    xy_out["Basic-Frozen"]=generate(o0,o0["available"],"M-A")
    if include_m0:
        xy_out["M0-only"]=generate(o0,np.zeros_like(take),"M-A")
    if audit:
        spec = settings["offset"]
        re = offset_candidates(context, spec["method"], max_span=spec["max_span"], base=spec["independent_reference"])
        for k in rows:
            need((np.array_equal(rows[k], re[k], equal_nan=True) if rows[k].dtype.kind == "f" else np.array_equal(rows[k], re[k])), "O-FB release/candidate reconstruction: "+k)
    need(np.array_equal(xy,state["raw"],equal_nan=True),"Modified input")
    return xy_out,full,(int(alarm.sum()),int(rows["available"].sum()),int(accepted.sum()),
                        int(rows["fallback_used"].sum()),int(take.sum()),int(full.pad.reject))
