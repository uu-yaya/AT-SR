"""D12 只依赖完整 PAD、SOR 和 P0 登记。所有索引在本片段和本轮内解释。"""

from collections import defaultdict
from math import fsum, isfinite
from uuid import uuid4
import numpy as np
from utils.io import need, sha, save
from ..inputs import ofmr_recovery as source
from ..inputs.acceptance import compare
from ..pad_contract import attempt
from ..predict.ofmr import endpoints
from ..predict.sor import full_alarm
from . import ofmr_windows, pad_endpoints, pad_transitions
from .ofmr_windows import evaluation
from . import sor_offsets

ORDER = ("C7", "C5", "C6")


def compare_sets(d12, pad):
    return dict(
        shared=sorted(d12 & pad),
        d12_only=sorted(d12 - pad),
        pad_only=sorted(pad - d12),
        d12_n=len(d12),
        pad_n=len(pad),
    )


def clip(z, truth, scales, ordered, condition):
    """按原观测选端点。i 是 P0 原清单中的偏移序号，links 指向当前片段的 missing 行。"""
    need(condition in ORDER, "Not a D12 condition")
    loc, sides, _, _ = endpoints(z)
    miss = truth["missing"]
    need(not np.any(miss & ~z["explicit_missing"]), "Artificial point is not missing")
    index = {tuple(point): i for i, point in enumerate(ordered)}
    actual = {(p, j, t) for t, p, j in np.argwhere(truth["offset"]).tolist()}
    need(
        len(index) == len(ordered) and actual == index.keys(),
        "Invalid D12 offset inventory",
    )
    refs: dict = defaultdict(list)
    gaps: dict = defaultdict(list)
    missing: list[dict] = []
    for n in np.flatnonzero(miss[loc]).tolist():
        t, p, j = (int(v[n]) for v in loc)
        left, right = sides[n].tolist()
        links = []
        for frame in (left, right):
            i = index.get((p, j, frame))
            if frame >= 0 and i is not None:
                refs[i].append(len(missing))
                gaps[i].append(n)
                links.append(i)
        missing.append(
            dict(
                slot=int(z["persons"][p]),
                joint=j,
                frame=int(z["source_frames"][t]),
                t=t,
                gap_index=n,
                left=left,
                right=right,
                offset_indices=links,
            )
        )
    need(len(missing) == int(miss.sum()), "Incomplete artificial gap inventory")
    # 同轮、同一有序清单回查 1.4 B，包含实际临时填补用到的原生缺口端点。
    comparison = None
    pad_positions = []
    if condition in ("C5", "C6"):
        record: dict = {}
        pad_endpoints.bind(record, z, truth, ordered, None)
        trace = record["gaps"]
        compare(
            "all artificial associations", dict(gaps), trace["artificial_references"]
        )
        comparison = compare_sets(set(refs), set(trace["endpoint"]))
        for i in trace["endpoint"]:
            p, j, t = ordered[i]
            pad_positions.append(
                dict(
                    index=i,
                    slot=int(z["persons"][p]),
                    joint=j,
                    frame=int(z["source_frames"][t]),
                    used_by_frames=[
                        int(z["source_frames"][trace["gaps"][n][2]])
                        for n in trace["references"][i]
                    ],
                )
            )
    alarm = full_alarm(z)
    points = []
    for i in sorted(refs):
        p, j, t = ordered[i]
        key = t, p, j
        scale = float(scales[p])
        need(isfinite(scale) and scale >= 5, "Review P0 offset eligibility")
        before, after, ref = z["raw"][key], z["xoff"][key], truth["reference"][key]
        detected = bool(alarm[key])
        accepted = bool(z["accepted"][key])
        modified = bool(np.linalg.norm(after - before) > 1e-6)
        need(
            (not modified or accepted) and (not accepted or detected),
            "Unexplained endpoint modification",
        )
        errors = [
            float(np.linalg.norm(value - ref) / scale) for value in (before, after)
        ]
        need(all(map(isfinite, errors)), "Nonfinite D12 error")
        points.append(
            dict(
                index=i,
                slot=int(z["persons"][p]),
                joint=j,
                frame=int(z["source_frames"][t]),
                t=t,
                detected=detected,
                accepted=accepted,
                changed=modified,
                state="modified"
                if modified
                else "detected_unchanged"
                if detected
                else "missed",
                links=refs[i],
                scale=scale,
                xin=before.tolist(),
                xoff=after.tolist(),
                reference=ref.tolist(),
                input_error=errors[0],
                output_error=errors[1],
            )
        )
    return dict(
        missing=missing,
        endpoints=points,
        comparison=comparison,
        pad_endpoints=pad_positions,
    )


def counts(clips):
    points = [e for c in clips for e in c["endpoints"]]
    n = len(points)
    detected = sum(p["detected"] for p in points)
    modified = sum(p["changed"] for p in points)
    associated = sum(bool(g["offset_indices"]) for c in clips for g in c["missing"])
    a = fsum(p["input_error"] for p in points)
    b = fsum(p["output_error"] for p in points)
    return dict(
        n=n,
        associated=associated,
        detected=detected,
        modified=modified,
        missed=n - detected,
        detected_unchanged=detected - modified,
        input_sum=a,
        output_sum=b,
        detection_rate=detected / n if n else None,
        modification_rate=modified / n if n else None,
        input_nme=a / n if n else None,
        output_nme=b / n if n else None,
        undefined=None if n else "no_artificial_offset_endpoint",
    )


def summary(members, groups):
    """同片段同位置跨轮分别计数。位置数累加，比例和误差按有效轮等权。"""
    result = []
    for c in ORDER:
        rounds = []
        for g in groups:
            if g["condition"] != c:
                continue
            clips = [r for r in members if r["group"] == g["group"]]
            need(
                clips and len({(v["video"], v["anchor"]) for v in clips}) == len(clips),
                "Duplicate or missing D12 members",
            )
            values = counts(clips)
            if c != "C7":
                matches = {
                    name: sum(len(r["comparison"][name]) for r in clips)
                    for name in ("shared", "pad_only", "d12_only")
                }
                pad_n = sum(len(r["pad_endpoints"]) for r in clips)
                need(
                    matches["shared"] + matches["d12_only"] == values["n"]
                    and matches["shared"] + matches["pad_only"] == pad_n,
                    "Wrong D12 intersection",
                )
                values["comparison"] = dict(matches, d12_n=values["n"], pad_n=pad_n)
            rounds.append(dict(g, clips=len(clips), **values))
        if rounds:
            totals = {
                k: sum(r[k] for r in rounds)
                for k in (
                    "n",
                    "associated",
                    "detected",
                    "modified",
                    "missed",
                    "detected_unchanged",
                )
            }
            rates = {
                k: sor_offsets.stats(rounds, lambda row: row[k])
                for k in (
                    "detection_rate",
                    "modification_rate",
                    "input_nme",
                    "output_nme",
                )
            }
            result.append(dict(condition=c, rounds=rounds, **totals, **rates))
    return result


def score(run, binding, output_root=None):
    run = run.absolute()
    dest = (output_root or run.parents[1] / "scores") / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema="atsr.ofmr.D12.v1",
            scope="synthetic-Verify",
            formal=False,
            upstream={},
            verifier=sha(__file__),
            windows=sha(ofmr_windows.__file__),
            aggregate=sha(sor_offsets.__file__),
            projection=sha(source.__file__),
            pad_index=sha(pad_endpoints.__file__),
            pad_mask=sha(pad_transitions.__file__),
        )
        _, src, cfg, rows = source.verified(run, binding, rec["upstream"])
        groups = [g for g in src["groups"] if g["condition"] in ORDER]
        need(
            "3.1" in src["plan"]["experiments"] and groups,
            "D12 requires 3.1 compound conditions",
        )
        selected = {m["token"] for m in src["members"] if m["condition"] in ORDER}
        rec.update(batch=src["batch"], expected=len(selected))
        members = []
        for info, truth, scales, points in evaluation(src, cfg, rec, selected):
            m = rows[info["token"]]
            z = source.load(run, m)
            need(
                np.array_equal(
                    z["observed"], truth["reference_observed"] & ~truth["missing"]
                ),
                "Mismatched D12 observations",
            )
            detail = clip(z, truth, scales, points, info["condition"])
            members.append(
                dict(
                    info,
                    group=m["group"],
                    position=m["position"],
                    result_id=m["result_id"],
                    **detail,
                )
            )
        need(
            len(members) == len(selected) and selected == {m["token"] for m in members},
            "Incomplete D12 membership",
        )
        rec.update(
            D12=summary(members, groups), members=members, ok=True, actual=len(members)
        )
        save(dest / "verification.json", rec)
    return dest / "verification.json"
