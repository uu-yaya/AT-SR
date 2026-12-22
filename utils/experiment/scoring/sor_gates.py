"""验封后比对骨段、决定与 Xoff。复评不调用候选构造、门控或写回函数。"""

from math import fsum, isclose

import numpy as np
from atsr.pipeline import _config
from utils.io import need
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..inputs.sor_gates import METHODS
from ..inputs.sor_stage import check_source
from ..pad_contract import arrays_id
from . import sor, sor_blce
from .sor_offsets import stats, direction
from .sor_quality import evaluation, gains

WRITTEN = frozenset(
    (
        "scheme",
        "has_evidence",
        "decision",
        "branch",
        "after_offsets",
        "accepted",
        "changed",
        "observed",
        "occupied",
    )
)


def _evidence(d):
    return {k: v for k, v in d.items() if k not in WRITTEN}


def check(z, alarm, d, method, *, reference="O-FB"):
    need(
        WRITTEN <= d.keys() and d["scheme"].item() == method,
        "Missing or wrong write-back evidence",
    )
    sor_blce.check(z, alarm, _evidence(d), reference=reference)
    valid = d["available"]
    limb = valid & d["used"][:, :2].any(1)
    head = valid & ~limb & d["used"][:, 2] & (method != "limb")
    present = limb | head
    remaining = valid & ~present
    expected = np.select(
        [limb, head, remaining],
        ["limb", "head_shoulders", "F2" if method == "retain" else "F1"],
        default="unavailable",
    )
    decision = (present & (d["ext"] > _config()["gate"]["threshold"])) | (
        remaining & (method != "retain")
    )
    loc = tuple(d["idx"][:, 1:].T)
    mask = d["accepted"]
    x = d["after_offsets"]
    need(
        d["has_evidence"].dtype == bool
        and np.array_equal(d["has_evidence"], present)
        and np.array_equal(d["branch"], expected)
        and d["decision"].dtype == bool
        and np.array_equal(d["decision"], decision)
        and mask.dtype == bool
        and mask.shape == alarm.shape
        and not mask[~alarm].any()
        and np.array_equal(mask[loc], decision),
        "Incorrect gate decisions",
    )
    need(
        x.shape == z["raw"].shape
        and x.dtype == np.float64
        and np.array_equal(x[~mask], z["raw"][~mask], equal_nan=True)
        and np.array_equal(x[mask], d["candidate_xy"][decision])
        and not (mask & ~z["observed"]).any()
        and all(
            d[k].dtype == bool and np.array_equal(d[k], z[k])
            for k in ("observed", "occupied")
        ),
        "Incorrect gate Xoff or observation",
    )
    with np.errstate(invalid="ignore"):
        distance = np.linalg.norm(x - z["raw"], axis=-1)
    need(
        d["changed"].dtype == bool
        and np.isfinite(distance[mask]).all()
        and np.array_equal(d["changed"], distance > 1e-6),
        "Incorrect actual modification",
    )


def pair(prepared, verified, rec):
    """联合时允许完整封存覆盖更多组。两侧均先验全封，再按完整组核准复用。"""
    purpose = prepared["config"]["purpose"]
    allowed = METHODS[purpose]
    primary = verified[0]
    runs = dict(primary[3])
    need(set(runs) <= set(allowed), "Incorrect primary method for purpose")
    if len(verified) == 1:
        return runs
    groups, reg, _, other = verified[1]
    method = next(iter(other))
    run = other[method][0]
    peer = sor.bind(run.parents[1] / "private.json", groups, reg)
    check_source(peer["source"])
    peer_purpose = peer["config"]["purpose"]
    rec["peer"] = dict(
        config=peer["config"],
        config_sha256=peer["config_sha256"],
        public=reg["public"],
        source=peer["source"],
    )
    need(
        method in METHODS[peer_purpose]
        and (peer_purpose == purpose or method == "full")
        and method not in runs
        and method in allowed,
        "Wrong pair or purpose",
    )
    by_id = {g["group"]: g for g in groups}
    src, alt = prepared["source"], peer["source"]
    for k in ("matrix", "weights", "pad_seal"):
        compare("paired " + k, src[k], alt[k])
    compare("paired batch", src["batch"]["sha256"], alt["batch"]["sha256"])
    labels = {g["group"]: g for g in alt["groups"]}
    for g in primary[0]:
        compare("paired group", g, by_id.get(g["group"]))
    for name in src["groups"]:
        compare("paired condition and draw", name, labels.get(name["group"]))
    runs.update(other)
    return {k: runs[k] for k in allowed}


def metrics(valid, evidence, accepted, modified, error, offsets, untouched):
    need(
        0 <= evidence <= valid
        and 0 <= modified <= accepted <= valid
        and modified <= untouched,
        "Bad candidate or modification counts",
    )
    return dict(
        valid=valid,
        evidence=evidence,
        accepted=accepted,
        modified=modified,
        error_sum=error,
        sec=100 * evidence / valid if valid else None,
        umr=100 * modified / untouched if untouched else None,
        nmeoff=error / offsets if offsets else None,
    )


def clip(info, z, truth, scales, outputs):
    d = next(iter(outputs.values()))
    before = arrays_id(_evidence(d))
    off = truth["offset"]
    obs = truth["reference_observed"] & ~off & ~truth["missing"]
    valid = d["available"]
    loc = tuple(d["idx"][:, 1:].T)
    per_method = {}
    for name, out in outputs.items():
        compare("shared candidates and scores", arrays_id(_evidence(out)), before)
        x = out["after_offsets"]
        dist = np.linalg.norm(x - truth["reference"], axis=-1)
        need(
            np.isfinite(dist[off | obs]).all()
            and np.array_equal(out["changed"][obs], dist[obs] > 1e-6),
            "Unperturbed or reference distance mismatch",
        )
        modified = obs & out["changed"]
        per_method[name] = dict(
            evidence=int(out["has_evidence"].sum()),
            accepted=int(out["decision"].sum()),
            modified=int(modified.sum()),
            modified_index=np.flatnonzero(modified[loc]).tolist(),
            error_sum=fsum(dist[off] / scales[np.nonzero(off)[1]]),
            decision_id=fingerprint(
                [info["token"], info["pad_sha256"], arrays_id(out)]
            ),
        )
    result = dict(
        info,
        methods=per_method,
        valid=int(valid.sum()),
        offsets=int(off.sum()),
        untouched=int(obs.sum()),
        full_id=per_method.get("full", {}).get("decision_id"),
    )
    if len(outputs) == 1:
        return result
    a = outputs["limb" if "limb" in outputs else "retain"]
    b = outputs["full"]
    no_evidence = valid & (b["branch"] == "F1")
    added = b["branch"] == "head_shoulders"
    rejected = added & ~b["decision"]
    avoid = (
        rejected & obs[loc] & a["changed"][loc]
        if "limb" in outputs
        else np.zeros_like(valid)
    )
    direct = no_evidence & obs[loc] & b["changed"][loc]
    if "limb" in outputs:
        need(
            np.array_equal(a["decision"] ^ b["decision"], rejected)
            and np.array_equal(added, (a["branch"] == "F1") & ~no_evidence)
            and np.all(a["decision"][rejected]),
            "D8 limb or rejection mismatch",
        )
        affected = rejected
    else:
        need(
            np.array_equal(a["decision"] ^ b["decision"], no_evidence)
            and np.all(b["decision"][no_evidence]),
            "D9 changed outside fallback",
        )
        affected = no_evidence
    delta = gains(z, truth, scales, b)
    points = []
    for i in np.flatnonzero(affected):
        t, p, j = map(int, d["idx"][i, 1:])
        points.append(
            dict(
                alarm_index=int(i),
                key=[info["video"], info["anchor"], int(z["persons"][p]), j, t],
                offset=bool(off[t, p, j]),
                changed=bool(a["changed"][t, p, j] or b["changed"][t, p, j]),
                **delta.get(int(i), {}),
            )
        )
    need(
        all(p["offset"] == ("gain" in p) for p in points),
        "Missing affected offset",
    )
    result.update(affected=points, no_evidence=np.flatnonzero(no_evidence).tolist())
    if "limb" in outputs:
        result.update(
            added=np.flatnonzero(added).tolist(),
            rejected=np.flatnonzero(rejected).tolist(),
            avoided=np.flatnonzero(avoid).tolist(),
        )
    else:
        result.update(direct_modified=np.flatnonzero(direct).tolist())
    return result


def round_result(clips, names):
    first = clips[0]
    r = {key: first[key] for key in ("condition", "draw", "seed", "group")}
    r.update({k: sum(c[k] for c in clips) for k in ("offsets", "valid", "untouched")})
    for name in names:
        data = [c["methods"][name] for c in clips]
        r[name] = metrics(
            r["valid"],
            sum(v["evidence"] for v in data),
            sum(v["accepted"] for v in data),
            sum(v["modified"] for v in data),
            fsum(v["error_sum"] for v in data),
            r["offsets"],
            r["untouched"],
        )
    r["undefined"] = [
        reason
        for k, reason in (
            ("valid", "no valid candidates"),
            ("offsets", "no offsets"),
            ("untouched", "no unperturbed observations"),
        )
        if not r[k]
    ]
    if len(names) == 1:
        return r
    a, b = (r[k] for k in names)
    limb = "limb" in names
    for k in (
        ("no_evidence", "added", "rejected", "avoided")
        if limb
        else ("no_evidence", "direct_modified")
    ):
        r[k] = sum(len(c[k]) for c in clips)
    need(r["no_evidence"] == r["valid"] - b["evidence"], "D8/D9 complement mismatch")
    diff: dict = {
        k: b[k] - a[k] if b[k] is not None else None
        for k in ("valid", "evidence", "accepted", "modified", "sec", "umr", "nmeoff")
    }
    if limb:
        need(
            diff["evidence"] == r["added"]
            and -diff["accepted"] == r["rejected"]
            and -diff["modified"] == r["avoided"],
            "D8 transition count mismatch",
        )
    else:
        need(
            diff["evidence"] == 0
            and diff["accepted"] == r["no_evidence"]
            and diff["modified"] == r["direct_modified"],
            "D9 transition count mismatch",
        )
    altered = [p for c in clips for p in c["affected"] if p["offset"]]
    total = fsum(p["gain"] for p in altered)
    coef = 1 if limb else -1
    predicted = coef * total / r["offsets"] if r["offsets"] else None
    if predicted is not None:
        need(
            isclose(predicted, diff["nmeoff"], rel_tol=1e-12, abs_tol=1e-12),
            "G does not restore paired NMEoff",
        )
    groups = {}
    for category in ("beneficial", "neutral", "harmful"):
        values = [p["gain"] for p in altered if p["category"] == category]
        groups[category] = dict(n=len(values), gain_sum=fsum(values))
    need(
        sum(v["n"] for v in groups.values()) == len(altered),
        "Affected offset categories do not partition this draw",
    )
    r.update(
        delta=diff,
        restoration=dict(
            offset_candidates=len(altered),
            categories=groups,
            gain_sum=total,
            coefficient=coef,
            nmeoff=predicted,
        ),
    )
    return r


def summary(clips, names):
    groups: dict[tuple, list] = {}
    for c in clips:
        groups.setdefault((c["condition"], c["draw"]), []).append(c)
    rounds = [round_result(groups[k], names) for k in sorted(groups)]
    result = dict(rounds=rounds, methods=list(names))
    paired = len(names) == 2
    coverage = paired and "limb" in names
    tables = []
    for condition in sorted({r["condition"] for r in rounds}):
        rows = [r for r in rounds if r["condition"] == condition]
        table = dict(condition=condition)
        for k in (
            "valid",
            "untouched",
            "offsets",
            "added",
            "avoided",
            "rejected",
            "no_evidence",
            "direct_modified",
        ):
            if k in rows[0]:
                table[k] = sum(r[k] for r in rows)
        for method in [*names, *(["delta"] if paired else [])]:
            cells = {
                k: sum(r[method][k] for r in rows)
                for k in ("valid", "evidence", "accepted", "modified")
            }
            for k in ("sec", "umr", "nmeoff"):
                cells[k] = (direction if method == "delta" else stats)(
                    rows, lambda r: r[method][k]
                )
            table[method] = cells
        if coverage:
            totals = {
                kind: sum(r["restoration"]["categories"][kind]["n"] for r in rows)
                for kind in ("beneficial", "neutral", "harmful")
            }
            offsets = sum(r["restoration"]["offset_candidates"] for r in rows)
            need(
                sum(totals.values()) == offsets <= table["offsets"]
                and offsets + table["avoided"] <= table["rejected"] <= table["added"],
                "D8 rejected offset counts disagree",
            )
            table.update(rejected_offsets=offsets, rejected_offset_categories=totals)
            common = [r["delta"] for r in rows if r["valid"] and r["untouched"]]
            table["H6b"] = dict(
                sec_increase=direction(rows, lambda r: r["delta"]["sec"]),
                umr_decrease=direction(
                    rows, lambda r: -r["delta"]["umr"] if r["untouched"] else None
                ),
                n=len(common),
                both=sum(d["sec"] > 0 and d["umr"] < 0 for d in common),
            )
        tables.append(table)
    result[("D8" if coverage else "D9") if paired else "single"] = tables
    if coverage:
        result["figure_D6b"] = [
            dict(
                condition=t["condition"],
                points={m: t[m]["sec"] for m in (*names, "delta")},
                rounds=[
                    dict(draw=r["draw"], **{m: r[m]["sec"] for m in (*names, "delta")})
                    for r in rounds
                    if r["condition"] == t["condition"]
                ],
            )
            for t in tables
        ]
    return result


def summarize(base, prepared, members, runs, output, rec):
    clips = []
    for m, info, z, truth, scales in evaluation(base, prepared, members, rec):
        outputs = {
            k: output(run, m, k, index[m["token"]]) for k, (run, index) in runs.items()
        }
        clips.append(
            clip(
                dict(info, position=m["position"], pad_sha256=m["sha256"]),
                z,
                truth,
                scales,
                outputs,
            )
        )
    return clips, summary(clips, tuple(runs))
