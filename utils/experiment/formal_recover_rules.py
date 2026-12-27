"""P4 正式运行。训练值、验证专项和图 19 选例规则在测试评分前固定。"""
from collections import Counter
from pathlib import Path
from . import formal_pad
from .formal_pairs_source import ROOT, pinned, freeze
from .formal_pairs import versions, version_key
from .formal_pairs_generate import REGISTRATION_PIN, AUDIT_PIN
from utils.io import need, sha, now
from .inputs.build import fingerprint

VALIDATION = "52420d6998def013791013b4a41a3655556fa1c786b2cf77fb52256c1ea49982"
TEST = "ca54f931e826cecc1c8aba2dcecbf6e2045a273ad257c99ba7a3cb88536f46c1"
C31 = frozenset(("C1", "C2", "C5", "C6", "C7"))
C32 = frozenset(("C0", "C2", "C6", "C14"))
ORDER = ("J_absolute", "J_relative", "V_1", "V_2", "B_vector", "B_angle", "M_1", "M_2")
MATRIX = tuple((c,d) for c,d in versions("test") if c in C31 | C32)
NAMES = {version_key(c,d):(c,d) for c,d in MATRIX}
EPS = 1e-6


def rules():
    return dict(versions=list(NAMES), scope31=sorted(C31), scope32=sorted(C32),
                draws=[1,2,3], profile="PAD-G", threshold=formal_pad.G,
                gate="full SCG", gate_cutoff=0.18359375, max_span=6,
                modified_pixels_gt=EPS, changed_pixels_gt=EPS, err_class_tolerance=EPS,
                changed_scalar_gt=EPS, reference="HRNet before perturbation; positive finite scale",
                construction="binary64", network="binary32", groups=list(ORDER),
                cases=dict(first_available=["draw","video","anchor"],
                           trajectories=["abs(signed_delta - median(signed_delta))",
                                         "video","anchor","slot","joint","t"],
                           recovery_groups=["lower","same","higher"],
                           recovery_pool="D11b evaluable, per condition, per error class",
                           C2=dict(length=5,start_inclusive=[1,13],
                                   require="V1-x, M1-x valid on both entering and leaving edges",
                                   order=["slot","joint","t"]),
                           C14=dict(point=["slot","joint","t"], priority=["J_relative","V_1","M_1"],
                                    backup=list(ORDER), order=["node","t","channel"], maximum=3),
                           missing="keep eligibility count and reason, omit empty panel",
                           view="same raw image coordinates and frame indices, gaps discontinuous",
                           bars="equal-weight valid rounds, sample SD for n>=2, no clipping"),
                aggregate="sum counts except affected clips; per-round ratios/errors, then equal weight",
                direction="B-A, post-pre", zero="null for zero denominator; count remains zero")


def register(root):
    pairs = root.parent / "pairs"
    reg = pinned(root.parent/"registration.json", REGISTRATION_PIN)
    data = pinned(pairs/"source/audit.json", AUDIT_PIN)
    val = pinned(pairs/"pins/validation.json", VALIDATION)
    need(val["state"]=="accepted" and val["c14_checked"] == 2319 and
         val["registration"] == REGISTRATION_PIN and data["splits"]["train"]["clips"] == 2720,
         "Expected P0 train and C14 gate")
    doc = "docs/AT-SR_研究问题与实验设计.docx"
    need(reg["frozen_dependencies"][doc]==sha(ROOT/doc), "Research master changed")
    receipts, totals, seen = [], {d:Counter() for d in (1,2,3)}, set()
    for i, digest in enumerate(val["chunks"]):
        row = pinned(pairs/"review/validation"/f"{i:04d}.json",digest)
        file = pairs/"review/validation"/f"{i:04d}-c14.npz"
        need(sha(file)==row["traces"], "C14 trace mismatch")
        receipts.append(row["traces"])
        for r in row["c14"]:
            need(r["token"] not in seen and r["explicit"]==r["written"]+r["remaining"]
                 and r["no_endpoints"] <= r["remaining"]
                 and (not r["no_endpoints"] or r["pad_skipped"]), "C14 gate")
            seen.add(r["token"])
            totals[r["draw"]].update(clips=1,pad_skipped=int(r["pad_skipped"]),
                                     no_endpoints=r["no_endpoints"], remaining=r["remaining"])
    need(all(t["clips"] == 773 for t in totals.values()) and len(seen)==2319, "Missing C14")
    scope = dict(schema="atsr.formal.recover.rules.v1", registration=REGISTRATION_PIN,
                 document=sha(ROOT/doc), basis=["3.6.4","4.3.1","4.3.2","C.2","D.8","D.9"],
                 train_roster=data["splits"]["train"]["roster"], validation=VALIDATION,
                 c14_trace=fingerprint(receipts), c14=totals, settings=rules(), implementation=sha(__file__))
    print(now(), "rules", freeze(root/"rules.json", scope), totals, flush=True)


if __name__=="__main__":
    import sys
    register(Path(sys.argv[1]))
