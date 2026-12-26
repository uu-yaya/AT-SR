"""Predefined dual-amplitude check, within-policy ranking and sensitivity checks."""

from collections import defaultdict
from statistics import mean, stdev
import numpy as np
from branch import ANCHOR, WORK, OUT
from calibrate import FIELDS, REAL, VERSIONS
from ws_trace import table, rows
from utils.io import need, read, sha, save, now

BY_COND = [[h for h, (c, d) in enumerate(VERSIONS) if c == i] for i in range(8)]
KEYS = (
    "nme_off",
    "umr",
    "modified",
    "harmful",
    "beneficial",
    "bg_move_Lref",
    "bg_px_per_1000",
    "rejected_clips",
    "rejected_targets",
)


def round_data(a, arms):
    result = []
    for i, arm in enumerate(arms):
        for h, (cid, d) in enumerate(VERSIONS):
            r = {
                k: (float(s) if k in REAL else int(s))
                for k, s in zip(FIELDS, a[h, i], strict=True)
            }
            r.update(
                umr=r["modified"] / r["background"],
                nme_off=r["after_sum"] / r["targets"] if r["targets"] else None,
                bg_px_per_1000=1000 * r["bg_move_px"] / r["background"],
            )
            result.append(dict(**arm, condition="C" + str(cid), draw=d, **r))
    return result


def classify(a, arms):
    z = {k: a[..., i] for i, k in enumerate(FIELDS)}
    need((z["background"] > 0).all() and (z["targets"][7:] > 0).all(), "empty")

    def ratio(f, den):
        u = z[f] / np.maximum(z[den], 1)
        return np.stack([u[ids].mean(0) for ids in BY_COND])

    e = ratio("after_sum", "targets")
    b = ratio("before_sum", "targets")
    u = ratio("modified", "background")
    result = []
    for i, arm in enumerate(arms):
        r = dict(
            **arm,
            umr=float(u[:, i].mean()),
            harmful=int(z["harmful"][:, i].sum()),
            nme_off=float(e[3:, i].mean()),
            bg_move_Lref=float(z["bg_move_Lref"][:, i].sum()),
            c0_umr=float(u[0, i]),
        )
        for amp, ids in [("1L", [3, 7]), ("2L", [4, 5, 6])]:
            orig, ref, actual = [
                float(arr.mean()) for arr in (b[ids, 0], e[ids, 0], e[ids, i])
            ]
            g0 = orig - ref
            limit = (
                orig - 0.95 * g0
                if g0 >= 0.05
                else min(orig, ref + 0.01)
                if g0 > 0
                else orig
            )
            r["input_" + amp] = orig
            r["nme_" + amp] = actual
            r["limit_" + amp] = limit
            r["retained_" + amp] = (orig - actual) / g0 if g0 > 0 else None
            r["pass_" + amp] = int(
                (orig - actual >= 0.95 * g0) if g0 >= 0.05 else (actual <= limit)
            )
        r["pass_both"] = r["pass_1L"] * r["pass_2L"]
        r["rank"] = None
        result.append(r)
    for f in ("F1", "F2"):
        rr = [r for r in result if r["policy"] == f]
        need((np.diff([r["umr"] for r in rr]) <= 0).all(), "non-monotone modification")
        ok = [r for r in rr if r["pass_both"] and r["threshold"] >= 0]
        order = sorted(
            ok,
            key=lambda r: (
                r["umr"],
                r["harmful"],
                r["nme_off"],
                r["bg_move_Lref"],
                r["threshold"],
            ),
        )
        for rank, r in enumerate(order, 1):
            r["rank"] = rank
    return result


def summarize(rr):
    groups = defaultdict(list)
    for r in rr:
        groups[r["arm"], r["condition"]].append(r)
    out = []
    for items in groups.values():
        first = items[0]
        r = {k: first[k] for k in ("arm", "policy", "threshold", "condition")}
        r["draws"] = len(items)
        for k in KEYS:
            v = [q[k] for q in items if q[k] is not None]
            r[k] = mean(v) if v else None
            r[k + "_sd"] = stdev(v) if len(v) > 1 else None
        out.append(r)
    return out


def run():
    cfg = read(OUT / "score.json")
    need(
        cfg["gate"] == sha(OUT / "gate.json")
        and cfg["by_video"] == sha(WORK / "by_video.npz"),
        "unsealed score",
    )
    arms = read(OUT / "gate.json")["arms"]
    with np.load(WORK / "by_video.npz") as f:
        arr, vid = f["values"], f["videos"]
        need(
            list(f["fields"]) == list(FIELDS)
            and arr.shape == (8, 22, len(arms), len(FIELDS)),
            "shape",
        )
    a = arr.sum(0)
    rr = round_data(a, arms)
    results = classify(a, arms)
    summary = summarize(rr)
    old = {
        (r["policy"], r["condition"], int(r["draw"])): r
        for r in rows(OUT / "branch_rounds.csv")
        if r["sampling"] in ("clean", "ws_p999")
    }
    matched = 0
    for r in rr:
        key = r["policy"], r["condition"], r["draw"]
        if r["threshold"] == ANCHOR and key in old:
            need(
                all(
                    abs(float(old[key][k]) - r[k]) < 1e-9
                    for k in (
                        "targets",
                        "background",
                        "modified",
                        "harmful",
                        "beneficial",
                        "accepted",
                        "umr",
                        "nme_off",
                    )
                    if r[k] is not None
                ),
                "anchor check",
            )
            matched += 1
    need(matched == 14, "anchor coverage")
    checks = []
    for i, video in enumerate(vid):
        for r in classify(arr[np.arange(8) != i].sum(0), arms):
            checks.append(dict(excluded_video=int(video), **r))
    short = [
        r
        for r in results
        if r["policy"] == "G0" or r["threshold"] in (0.0, ANCHOR) or r["rank"] == 1
    ]
    names = {r["arm"] for r in short}
    audit = []
    for r in short:
        s = [q for q in checks if r["arm"] == q["arm"]]
        audit.append(
            dict(
                **r,
                leave_one_pass=sum(q["pass_both"] for q in s),
                leave_one_first=sum(q["rank"] == 1 for q in s),
                worst_ratio_1L=min(
                    [q["retained_1L"] for q in s if q["retained_1L"] is not None],
                    default=None,
                ),
                worst_ratio_2L=min(
                    [q["retained_2L"] for q in s if q["retained_2L"] is not None],
                    default=None,
                ),
            )
        )
    table(OUT / "rounds.csv", rr)
    table(OUT / "ranking.csv", results)
    table(OUT / "conditions.csv", summary)
    table(OUT / "leave_video_out.csv", checks)
    table(OUT / "shortlist.csv", audit)
    table(OUT / "shortlist_conditions.csv", [r for r in summary if r["arm"] in names])
    save(
        OUT / "selection.json",
        dict(
            time=now(),
            code=sha(__file__),
            score=sha(OUT / "score.json"),
            anchor_checks=matched,
            first={
                f: next(
                    (
                        r["threshold"]
                        for r in results
                        if r["policy"] == f and r["rank"] == 1
                    ),
                    None,
                )
                for f in ("F1", "F2")
            },
            frozen=False,
            auto_select=False,
            official_test=False,
        ),
    )
    for r in audit:
        print(
            *(
                r[k]
                for k in (
                    "arm",
                    "threshold",
                    "umr",
                    "nme_1L",
                    "nme_2L",
                    "retained_1L",
                    "retained_2L",
                    "rank",
                    "leave_one_pass",
                )
            )
        )


if __name__ == "__main__":
    run()
