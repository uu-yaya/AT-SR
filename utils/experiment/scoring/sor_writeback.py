"""V11。逐点核对 G0 与完整 SCG，评分只消费已封存的决定和坐标。"""

from math import fsum, isclose

import numpy as np
from atsr.pipeline import _config
from utils.io import need
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import arrays_id
from ..predict.sor_writeback import ALL_KEYS
from . import sor_gates
from .sor_quality import category, gains, evaluation
from .sor_offsets import stats, direction

STATES = (
    "undecidable",
    "nonpeak",
    "below_threshold",
    "no_candidate",
    "rejected",
    "unchanged",
    "beneficial",
    "neutral",
    "harmful",
)
METHODS = ("all", "full")


def changed(distance):
    return np.asarray(distance) > 1e-6


def full_result(d):
    return {k: v for k, v in d.items() if k not in ALL_KEYS}


def check(z, alarm, d):
    need(ALL_KEYS <= d.keys(), "Missing G0 record")
    sor_gates.check(z, alarm, full_result(d), "full")
    mask = d["all_accepted"]
    x = d["all_after_offsets"]
    need(
        mask.dtype == bool
        and mask.shape == alarm.shape
        and not mask[~alarm].any()
        and np.array_equal(mask[alarm], d["available"])
        and x.shape == z["raw"].shape
        and x.dtype == np.float64
        and np.array_equal(x[mask], d["candidate_xy"][d["available"]])
        and np.array_equal(x[~mask], z["raw"][~mask], equal_nan=True),
        "Inconsistent G0 targets",
    )
    with np.errstate(invalid="ignore"):
        distances = np.linalg.norm(x - z["raw"], axis=-1)
    need(
        np.isfinite(distances[mask]).all()
        and d["all_changed"].dtype == bool
        and np.array_equal(changed(distances), d["all_changed"])
        and not (d["changed"] & ~d["all_changed"]).any(),
        "Inconsistent G0 modifications",
    )


def terminal(can, peak, above, available, accepted, modified, g):
    for key, ok in zip(
        STATES[:6], (can, peak, above, available, accepted, modified), strict=True
    ):
        if not ok:
            return key
    return category(g)


def distances(values):
    if not values:
        return dict(p50=None, p95=None)
    need(
        np.isfinite(values).all() and changed(values).all(), "Invalid modified distance"
    )
    p50, p95 = np.quantile(values, [0.5, 0.95], method="linear")
    return dict(p50=float(p50), p95=float(p95))


def breakdown(points):
    total = fsum(p["full_error"] for p in points)
    n = len(points)
    cells: dict[str, dict] = {}
    for state in STATES:
        values = [p["full_error"] for p in points if p["state"] == state]
        residual = fsum(values)
        cells[state] = dict(
            count=len(values),
            error_sum=residual,
            point_percent=100 * len(values) / n if n else None,
            residual_percent=100 * residual / total if total else None,
            contribution=residual / n if n else None,
        )
    need(
        sum(c["count"] for c in cells.values()) == n
        and isclose(total, fsum(c["error_sum"] for c in cells.values())),
        "Incomplete terminal partition",
    )
    return cells


def positions(z, truth, scales, d):
    off = truth["offset"]
    coords = np.argwhere(off)
    ref = truth["reference"][off]
    per_scale = scales[coords[:, 1]]
    errors = {}
    for k, x in (
        ("input", z["raw"]),
        ("all", d["all_after_offsets"]),
        ("full", d["after_offsets"]),
    ):
        errors[k] = np.linalg.norm(x[off] - ref, axis=-1) / per_scale
        need(np.isfinite(errors[k]).all(), "Invalid offset distance")
    hit = {tuple(idx): i for i, idx in enumerate(d["idx"][:, 1:].tolist())}
    quality = gains(z, truth, scales, d)
    threshold = _config()["detector"]["threshold"]
    points = []
    for i, (t, p, j) in enumerate(coords.tolist()):
        a = hit.get((t, p, j))
        centre = (t - 2, p, j)
        can = 2 <= t <= 17 and bool(z["can"][centre])
        peak = can and bool(z["peak"][centre])
        above = can and bool(z["score"][centre] > threshold)
        need((a is not None) == (peak and above), "Wrong PAD mapping")
        valid = a in quality
        accepted = bool(d["accepted"][t, p, j])
        modified = bool(d["changed"][t, p, j])
        na = valid and not bool(d["has_evidence"][a])
        g = quality[a]["gain"] if valid else None
        state = terminal(can, peak, above, valid, accepted, modified, g)
        need(
            (not na or accepted)
            and (not valid or errors["all"][i] == quality[a]["candidate_error"]),
            "Wrong direct write",
        )
        points.append(
            dict(
                key=[int(z["persons"][p]), j, t],
                alarm_index=a,
                state=state,
                no_evidence_direct=na,
                accepted=accepted,
                modified=modified,
                gain=g,
                scale=float(per_scale[i]),
                **{k + "_error": float(v[i]) for k, v in errors.items()},
            )
        )
    return points


def clip(info, z, truth, scales, d):
    obs = truth["reference_observed"] & ~truth["offset"] & ~truth["missing"]
    need(
        np.array_equal(z["raw"][obs], truth["reference"][obs]),
        "Unperturbed input differs",
    )
    loc = tuple(d["idx"][:, 1:].T)
    methods = {}
    for method, prefix in (("all", "all_"), ("full", "")):
        mask = d[prefix + "accepted"]
        dist = np.linalg.norm(
            d[prefix + "after_offsets"][obs] - truth["reference"][obs], axis=-1
        )
        need(
            np.isfinite(dist).all()
            and np.array_equal(changed(dist), d[prefix + "changed"][obs]),
            "Modified locations differ",
        )
        indexes = np.flatnonzero(obs[loc] & d[prefix + "changed"][loc])
        modifications = []
        for i in indexes.tolist():
            t, p, j = map(int, d["idx"][i, 1:])
            distance = float(
                np.linalg.norm(
                    d[prefix + "after_offsets"][t, p, j] - truth["reference"][t, p, j],
                    axis=-1,
                )
            )
            modifications.append(
                dict(
                    alarm_index=i,
                    slot=int(z["persons"][p]),
                    frame=t,
                    joint=j,
                    distance=distance,
                )
            )
        need(len(modifications) == int(changed(dist).sum()), "Modified count differs")
        methods[method] = dict(
            accepted=int(mask.sum()),
            modified=len(modifications),
            positions=modifications,
        )
    n = int(d["has_evidence"].sum())
    k = int((d["has_evidence"] & d["decision"]).sum())
    m = int((d["available"] & ~d["has_evidence"]).sum())
    need(
        n + m == methods["all"]["accepted"] and k + m == methods["full"]["accepted"],
        "N, K or M mismatch",
    )
    return dict(
        info,
        full_id=fingerprint(
            [info["token"], info["pad_sha256"], arrays_id(full_result(d))]
        ),
        untouched=int(obs.sum()),
        N=n,
        K=k,
        M=m,
        valid=n + m,
        points=positions(z, truth, scales, d),
        methods=methods,
    )


def round_result(clips):
    r = {k: clips[0][k] for k in ("condition", "draw", "group", "seed")}
    r.update(
        {k: sum(c[k] for c in clips) for k in ("N", "K", "M", "valid", "untouched")}
    )
    points = [p for c in clips for p in c["points"]]
    n = len(points)
    r.update(
        offsets=n,
        states=breakdown(points),
        no_evidence_direct=sum(p["no_evidence_direct"] for p in points),
        input=fsum(p["input_error"] for p in points) / n if n else None,
    )
    u = r["untouched"]
    for name in METHODS:
        accepted = sum(c["methods"][name]["accepted"] for c in clips)
        values = [p["distance"] for c in clips for p in c["methods"][name]["positions"]]
        ids = sorted(
            {(c["video"], c["anchor"]) for c in clips if c["methods"][name]["modified"]}
        )
        need(len(values) <= accepted <= r["valid"], "Excess changes")
        error = fsum(p[name + "_error"] for p in points)
        r[name] = dict(
            accepted=accepted,
            modified=len(values),
            modified_clips=len(ids),
            clips=ids,
            **distances(values),
            umr=100 * len(values) / u if u else None,
            error_sum=error,
            nmeoff=error / n if n else None,
        )
    a, b = r["all"], r["full"]
    need(
        b["modified"] <= a["modified"]
        and sum(v["count"] for v in r["states"].values()) == n,
        "Invalid paired population",
    )
    r["delta"] = dict(
        umr=b["umr"] - a["umr"] if u else None,
        nmeoff=b["nmeoff"] - a["nmeoff"] if n else None,
        full_input=b["nmeoff"] - r["input"] if n else None,
        all_input=a["nmeoff"] - r["input"] if n else None,
    )
    r["rejected_gain_sum"] = fsum(p["gain"] for p in points if p["state"] == "rejected")
    if n:
        need(
            isclose(
                r["delta"]["full_input"] - r["delta"]["all_input"],
                r["delta"]["nmeoff"],
                abs_tol=1e-12,
            ),
            "Input deltas disagree",
        )
        need(
            isclose(
                r["rejected_gain_sum"] / n,
                r["delta"]["nmeoff"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            and isclose(
                fsum(c["contribution"] for c in r["states"].values()),
                b["nmeoff"],
                abs_tol=1e-12,
            ),
            "Terminal or rejected G restoration differs",
        )
    r["undefined"] = [
        why
        for why, skip in (
            ("empty offsets", not n),
            ("zero residual", n and not b["error_sum"]),
            ("empty unperturbed set", not u),
        )
        if skip
    ]
    for name in METHODS:
        if not r[name]["modified"]:
            r["undefined"].append(name + " no modification")
    return r


def joint(rows):
    valid = [r["delta"] for r in rows if None not in r["delta"].values()]
    return dict(
        n=len(valid),
        lower_umr_vs_all_and_lower_nmeoff_vs_input=sum(
            d["umr"] < 0 and d["full_input"] < 0 for d in valid
        ),
        vs_all_both_lower=sum(d["umr"] < 0 and d["nmeoff"] < 0 for d in valid),
        vs_all_less_modification_same_error=sum(
            d["umr"] < 0 and d["nmeoff"] == 0 for d in valid
        ),
        vs_all_less_modification_higher_error=sum(
            d["umr"] < 0 and d["nmeoff"] > 0 for d in valid
        ),
        vs_all_same_modification_lower_error=sum(
            d["umr"] == 0 and d["nmeoff"] < 0 for d in valid
        ),
        vs_all_same_modification_higher_error=sum(
            d["umr"] == 0 and d["nmeoff"] > 0 for d in valid
        ),
        vs_all_both_equal=sum(d["umr"] == 0 and d["nmeoff"] == 0 for d in valid),
    )


def summary(clips):
    grouped: dict[tuple, list] = {}
    for c in clips:
        grouped.setdefault((c["condition"], c["draw"]), []).append(c)
    rounds = [round_result(grouped[k]) for k in sorted(grouped)]
    a, b, figure, joints = {}, {}, {}, {}
    for condition in sorted({r["condition"] for r in rounds}):
        rows = [r for r in rounds if r["condition"] == condition]
        a[condition] = {"input": stats(rows, lambda r: r["input"])}
        for name in METHODS:
            cell = {
                k: stats(rows, lambda r: r[name][k])
                for k in (
                    "umr",
                    "nmeoff",
                    "p50",
                    "p95",
                    "modified",
                    "modified_clips",
                    "accepted",
                )
            }
            ids = {i for r in rows for i in r[name]["clips"]}
            a[condition][name] = dict(
                cell,
                modified_point_occurrences=sum(r[name]["modified"] for r in rows),
                modified_clip_occurrences=sum(r[name]["modified_clips"] for r in rows),
                distinct_clips=len(ids),
                clips=sorted(ids),
            )
        b[condition] = {
            k: direction(rows, lambda r: r["delta"][k]) for k in rows[0]["delta"]
        }
        joints[condition] = joint(rows)
        if condition in ("C5", "C6"):
            figure[condition] = {
                s: {
                    k: stats(rows, lambda r: r["states"][s][k])
                    for k in ("point_percent", "residual_percent", "contribution")
                }
                for s in STATES
            }
    return dict(
        rounds=rounds,
        D10a=a,
        D10b=b,
        H7a=joints,
        state_order=list(STATES),
        figure_D7_1=figure,
    )


def comparisons(prepared, groups, verified, rec):
    """复用 D8/D9 时，核对两侧完整封存，仅投影 B 请求的共同条件和轮次。"""
    from . import sor
    from ..inputs.sor_stage import check_source

    src = prepared["source"]
    expected = {
        g["group"]: g
        for g in src["groups"]
        if g["condition"] in ("C0", "C4", "C5", "C6")
    }
    peers = []
    purposes = set()
    for i, (public, reg, _, runs) in enumerate(verified):
        need(
            set(runs) == {"full"} and expected, "Expected full SCG on shared conditions"
        )
        run, index = runs["full"]
        other = sor.bind(run.parents[1] / "private.json", public, reg)
        alt = other["source"]
        check_source(alt)
        purpose = other["config"]["purpose"]
        need(
            purpose in ("2.2B", "2.3A1") and purpose not in purposes,
            "Wrong or duplicate full SCG purpose",
        )
        purposes.add(purpose)
        for k in ("matrix", "weights", "pad_seal"):
            compare("paired " + k, src[k], alt[k])
        compare("batch", src["batch"]["sha256"], alt["batch"]["sha256"])
        refs = {g["group"]: g for g in alt["groups"]}
        by_id = {g["group"]: g for g in public}
        for g in groups:
            key = g["group"]
            if key in expected:
                compare("condition and draw", refs.get(key), expected[key])
                compare("ordered members", by_id.get(key), g)
        rec["comparisons"][i].update(
            purpose=purpose,
            config_sha256=other["config_sha256"],
            public=reg["public"],
            source=alt,
        )
        peers.append((run, index))
    return expected, peers


def summarize(base, prepared, members, runs, output, rec, shared):
    run, index = runs["O-FB"]
    expected, peers = shared
    clips = []
    counts = [0] * len(peers)
    for m, info, z, truth, scales in evaluation(base, prepared, members, rec):
        info.update(position=m["position"], pad_sha256=m["sha256"])
        k = m["token"]
        d = output(run, m, "O-FB", index[k])
        result = clip(info, z, truth, scales, d)
        if m["group"] in expected:
            for i, (other, idx) in enumerate(peers):
                peer = output(other, m, "full", idx[k])
                # 摘要范围包括候选、证据、决定、观测、实际修改掩码和全部 Xoff。
                compare("full write-back", arrays_id(full_result(d)), arrays_id(peer))
                prev = sor_gates.clip(info, z, truth, scales, {"full": peer})
                for field in ("full_id", "valid", "untouched"):
                    compare("shared " + field, prev[field], result[field])
                compare("offsets", prev["offsets"], len(result["points"]))
                metrics = prev["methods"]["full"]
                full = result["methods"]["full"]
                for field in ("accepted", "modified"):
                    compare(field, metrics[field], full[field])
                compare("evidence", metrics["evidence"], result["N"])
                compare(
                    "modifications",
                    metrics["modified_index"],
                    [p["alarm_index"] for p in full["positions"]],
                )
                compare(
                    "offset error",
                    metrics["error_sum"],
                    fsum(p["full_error"] for p in result["points"]),
                )
                counts[i] += 1
        clips.append(result)
    rec["reused_members"] = counts
    return clips, summary(clips)
