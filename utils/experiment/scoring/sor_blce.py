"""核验封存的逐段证据和浮点运算顺序。此处不做候选质量评价。"""

from collections import Counter
import numpy as np

from atsr.pipeline import _config
from utils.io import need
from .. import sor_evidence as blce
from . import sor_references


def check(z, alarm, d, *, reference="O-FB"):
    need(
        not ({"after_offsets", "accepted", "changed", "write"} & set(d)),
        "Unexpected write-back",
    )
    need(reference in ("O-FB", "O0"), "Bad BLCE reference")
    sor_references.verify(z, alarm, d, reference)
    valid = d["available"]
    with np.errstate(invalid="ignore", over="ignore"):
        proof = blce.segments(z, alarm, d)
        values = blce.reductions(proof)
    used = proof["used"]
    need(
        not (used.any(1) & ~valid).any()
        and not (proof["segment_reason"] == "nonfinite").any(),
        "BLCE eligibility differs",
    )
    face = proof["face"]
    t, p, _ = d["idx"][:, 1:].T
    nbr = proof["neighbour"]
    seen = (nbr >= 0) & z["observed"][t[:, None], p[:, None], np.maximum(0, nbr)]
    # 冻结实现对每个报警点分别编码四肢和头肩的排除原因。
    limb = np.select(
        [
            ~(nbr >= 0).any(1),
            ~valid,
            ~seen.any(1),
            ~(seen & np.isfinite(proof["reference"][:, :2])).any(1),
            ~used[:, :2].any(1),
        ],
        [1, 2, 3, 4, 5],
        default=0,
    ).astype(np.uint8)
    head = np.select(
        [
            ~face,
            ~valid,
            ~proof["shoulder_observed"].all(1),
            proof["shoulder_alarm"].any(1),
            ~np.isfinite(proof["reference"][:, 2]),
            ~used[:, 2],
        ],
        [
            "outside_face",
            "no_candidate",
            "invalid_shoulders",
            "G_flagged_shoulder",
            "no_positive_reference",
            "nonfinite_length",
        ],
        default="ok",
    ).astype("U24")
    frozen = dict(
        frozen_limb_reason=limb,
        frozen_head_reason=head,
        frozen_available=valid,
        frozen_score=d["score"],
        frozen_limb_n=used[:, :2].sum(1, dtype=np.int8),
        frozen_head_reference_n=proof["history"][:, 2].sum(1, dtype=np.int16),
    )
    for metric in ("ext", "abs"):
        frozen["frozen_head_" + metric] = np.where(face, values[metric], np.nan)
        frozen["frozen_limb_" + metric] = np.where(face, np.nan, values[metric])
    for name, expected in {**proof, **values, **frozen}.items():
        need(
            name in d
            and d[name].dtype == expected.dtype
            and np.array_equal(d[name], expected, equal_nan=expected.dtype.kind == "f"),
            f"Evidence differs: {name}",
        )
    need(
        np.array_equal(
            d["evidence_status"],
            np.where(
                valid, np.where(used.any(1), "finite", "no_evidence"), "no_candidate"
            ),
        ),
        "Wrong BLCE status",
    )


def diagnostics(scores, alternative, threshold):
    """在一轮的共同有限点上计数同分对，避免枚举全部二元组。"""

    def ties(seq):
        return sum(v * (v - 1) // 2 for v in Counter(seq).values())

    common = ties(zip(scores, alternative, strict=True))
    a = scores > threshold
    b = alternative > threshold
    return dict(
        N=len(scores),
        K=int(a.sum()),
        alternative_K=int(b.sum()),
        changed=int(np.count_nonzero(scores != alternative)),
        decision_changes=int(np.count_nonzero(a != b)),
        new_ties=ties(alternative) - common,
        lost_ties=ties(scores) - common,
        common_ties=common,
        zero=int(np.count_nonzero(scores == 0)),
    )


def summarize(prepared, members, runs, load, rec):
    run, outputs = runs["BLCE"]
    threshold = _config()["gate"]["threshold"]
    details = []
    rounds = []
    for group in prepared["source"]["groups"]:
        totals: Counter[str] = Counter()
        parts = []
        for member in members:
            if member["group"] != group["group"]:
                continue
            token = member["token"]
            rec["current"] = token
            data = load(run, member, "BLCE", outputs[token])
            totals.update(data["evidence_status"].tolist())
            mask = data["evidence_status"] == "finite"
            parts.append(
                np.stack(
                    [data[name][mask] for name in ("ext", "alt_ext", "abs", "alt_abs")]
                )
            )
            affected = {}
            for metric in ("ext", "abs"):
                delta = mask & (data[metric] != data["alt_" + metric])
                affected[metric] = np.flatnonzero(delta).tolist()
            details.append(
                dict(
                    member,
                    sha256_output=outputs[token],
                    affected=affected,
                    alarms=len(mask),
                    no_candidate=int((~data["available"]).sum()),
                    finite=int(mask.sum()),
                )
            )
        a, b, c, d = np.concatenate(parts, axis=1)
        rounds.append(
            dict(
                group,
                clips=len(parts),
                alarms=sum(totals.values()),
                no_candidate=totals["no_candidate"],
                no_evidence=totals["no_evidence"],
                finite=totals["finite"],
                ext=diagnostics(a, b, threshold),
                abs=diagnostics(c, d, threshold),
            )
        )
    rec.pop("current")
    return details, dict(
        rounds=rounds, threshold_diagnostic=threshold, write_back=False
    )
