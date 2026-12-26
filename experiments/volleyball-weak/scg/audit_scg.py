"""WS-5 只读复核。逐点重放写回，再从逐轮明细独立复核两种策略的门槛与顺序。"""

import csv
import hashlib
import io
import json
import math
import os
from fractions import Fraction
from pathlib import Path
from statistics import mean

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[var] = "1"

import numpy as np  # noqa: E402  Limit BLAS threads before loading NumPy.

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "workdir/ws-scg-20261227"
OUT = ROOT / "results" / WORK.name
PREV = ROOT / "workdir/ws-validation-20261226"
VERSIONS = [(0, 0)] + [(c, d) for c in range(1, 8) for d in (1, 2, 3)]
SIZE = len(VERSIONS)
ANCHOR = 0.18359375
PAD = 0.8524561386391806
EPS = 1e-6
REAL = {"before_sum", "after_sum", "bg_move_Lref", "bg_move_px"}


def check(ok, *context):
    if not ok:
        raise ValueError(context)


def same(value, ref, *where):
    if ref is None:
        check(value in ("", None), *where, value, "expected blank")
    else:
        check(
            math.isclose(float(value), float(ref), rel_tol=2e-11, abs_tol=1e-12),
            *where,
            value,
            ref,
        )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    check(digest(data) == expected, "sha256", path)
    return data


def array_sha(a):
    return digest(np.ascontiguousarray(a).tobytes())


def table(path, expected=None):
    buf = path.read_bytes() if expected is None else verified(path, expected)
    return list(csv.DictReader(io.StringIO(buf.decode("utf-8-sig"))))


def version(r):
    return int(r["condition"].removeprefix("C")), int(r["draw"])


def metadata():
    old = json.loads(
        verified(
            PREV / "inputs.json",
            "c1657fda7a841d069b703bfcb7b6aaf6f50e667d727df67808d7afbc7c639036",
        )
    )
    seal = json.loads(
        verified(
            OUT / "seal.json",
            "2ba917a1ebf96893bbbceed22dfff92bf9322bf6ecd394dc84b90fe9730a320d",
        )
    )
    prep = json.loads(verified(WORK / "prepared.json", seal["prepared"]))
    choice = json.loads(verified(OUT / "choice.json", prep["choice"]))
    check(
        not any(seal[k] for k in ("test", "labels", "truth_in_predict"))
        and not old["labels"]
        and not choice["test"]
        and not choice["labels"]
        and choice["split"] == "validation"
        and choice["span"] == 6
        and choice["pad"]["arm"] == "G004"
        and choice["pad"]["threshold"] == PAD
        and choice["gate"] == "G2/F3"
        and choice["anchor"] == ANCHOR
        and prep["rule"] == seal["rule"]
        and list(map(tuple, seal["rule"]["versions"])) == VERSIONS,
        "protocol",
    )
    gate = json.loads((OUT / "gate.json").read_bytes())
    verified(OUT / "seal.json", gate["prior"])
    tr = json.loads(verified(WORK / "train/receipt.json", gate["receipt"]))
    cfg = json.loads(verified(WORK / "train/grid.json", gate["grid"]))
    cuts = cfg["thresholds"]
    check(
        tr["verified"]
        and tr["inputs"] == 2720 * SIZE
        and tr["files"]["grid.json"] == gate["grid"]
        and cfg["training_only"]
        and cfg["pad_threshold"] == PAD
        and cfg["reference"] == ANCHOR
        and cuts == sorted(set(cuts))
        and 0.0 in cuts
        and ANCHOR in cuts
        and np.isfinite(cuts).all(),
        "training grid",
    )
    arms = {"G0": ("G0", None)}
    for policy in ("F1", "F2"):
        arms.update({f"{policy}_{i:02d}": (policy, t) for i, t in enumerate(cuts)})
    check(
        [(r["arm"], (r["policy"], r["threshold"])) for r in gate["arms"]]
        == list(arms.items()),
        "grid registration",
    )
    indexes = [table(PREV / f, old["files"][f]) for f in ("public.csv", "private.csv")]
    indexes.extend(
        [
            table(WORK / "prepared.csv", prep["index"]),
            table(WORK / "sealed.csv", seal["index"]),
            table(WORK / "gate.csv", gate["seal"]),
        ]
    )
    check(all(len(t) == 773 for t in indexes) and seal["clips"] == 773, "clip count")
    return arms, cuts, indexes, seal


def load_clip(i, refs):
    pub, prv, prep, sealed, gates = refs
    check(all(int(r["index"]) == i for r in refs), "index", i)
    x = np.load(
        io.BytesIO(verified(PREV / f"public/{i:04d}.npy", pub["sha256"])),
        allow_pickle=False,
    )[:7]
    check(x.shape == (7, 41, 12, 17, 2) and array_sha(x) == prep["public"], "public", i)
    with np.load(
        io.BytesIO(verified(PREV / f"truth/{i:04d}.npz", prv["sha256"])),
        allow_pickle=False,
    ) as truth:
        masks = {
            f"{a}{d}": truth[f"{a}{d}"] for a in ("rand", "part") for d in range(1, 4)
        }
        scale = truth["scale"]
        known = truth["truth"][:7]
    # 先由实际坐标差恢复偏移，再与 WS-3 封存标记核对。
    orig = x[0]
    changed = (x != orig).any(-1)
    check(
        np.array_equal(changed[:, 2:-2], known)
        and not changed[:, [0, 1, -2, -1]].any()
        and np.array_equal(changed[1::2], changed[2::2]),
        "paired truth",
        i,
    )
    src = [0 if c < 3 else 2 * d - (c in (3, 7)) for c, d in VERSIONS]
    xy, off = x[src], changed[src]
    missing = np.zeros_like(off)
    for v, (c, d) in enumerate(VERSIONS):
        if c in (1, 2, 5, 6, 7):
            missing[v] = masks[("part" if c in (2, 6) else "rand") + str(d)]
    xy[missing] = 0
    check(array_sha(xy) == prep["xy"], "reconstructed input", i)
    with np.load(
        io.BytesIO(verified(WORK / f"sealed/{i:04d}.npz", sealed["sha256"])),
        allow_pickle=False,
    ) as archive:
        p = {
            k: archive[k]
            for k in (
                "idx",
                "candidate",
                "gain",
                "branch",
                "available",
                "accepted",
                "rejected",
            )
        }
    check(
        len(p["idx"]) == int(sealed["alarms"])
        and p["rejected"].sum() == int(sealed["rejects"]),
        "seal totals",
        i,
    )
    return xy, off, missing, scale, p, gates["decisions"]


def replay(xy, off, missing, scale, p, stamp, cuts, selected):
    orig = xy[0]
    observed = np.any(orig != 0, axis=-1) & np.isfinite(orig).all(-1)
    check(
        not (missing & off).any() and not ((missing | off) & ~observed).any(), "masks"
    )
    v, t, m, j = p["idx"].astype(np.intp).T
    fail = p["rejected"]
    pos = np.ravel_multi_index((v, t, m, j), off.shape)
    check(
        len(np.unique(pos)) == len(pos)
        and not fail[v].any()
        and ((2 <= t) & (t < 39)).all()
        and observed[t, m, j].all()
        and not missing[v, t, m, j].any()
        and (scale[m] > 0).all(),
        "alarm positions",
    )
    a, g, dest = p["available"], p["gain"], p["candidate"]
    evidence = np.isfinite(g)
    unknown = a & ~evidence
    check(
        np.array_equal(a, np.isfinite(dest).all(1))
        and not (evidence & ~a).any()
        and np.array_equal(p["branch"], np.select([~a, unknown, j < 5], [0, 3, 2], 1)),
        "candidate evidence",
    )
    # 对每个阈值直接比较，核对所有档位决策，包含等于阈值的拒绝情形。
    passed = evidence[None] & (g[None] > np.asarray(cuts)[:, None])
    counts = passed.sum(0, dtype=np.uint8)
    check(
        array_sha(
            np.stack((np.where(unknown, len(cuts), counts), counts)).astype(np.uint8)
        )
        == stamp
        and np.array_equal(p["accepted"], passed[cuts.index(ANCHOR)] | unknown),
        "gate decisions",
    )
    tv, tt, tm, tj = np.nonzero(off)
    base = np.hypot(*(xy[off] - orig[tt, tm, tj]).T) / scale[tm]
    amp = np.array([1 if c in (3, 7) else 2 for c, _ in VERSIONS])
    check(np.allclose(base, amp[tv], atol=1e-10, rtol=0), "amplitude")
    # 将每个接受的候选投回全体偏移点，未报警、不可用、拒绝的点保留原始误差。
    lookup = np.full(off.shape, -1, dtype=np.int32)
    lookup[off] = np.arange(len(tv))
    loc = lookup[v, t, m, j]
    hit = loc >= 0
    movement = np.hypot(*(dest - xy[v, t, m, j]).T)
    error = np.hypot(*(dest - orig[t, m, j]).T) / scale[m]
    targets = np.bincount(tv, minlength=SIZE)

    def hist(mask, weight=None):
        return np.bincount(
            v[mask], weights=None if weight is None else weight[mask], minlength=SIZE
        )

    fixed = dict(
        targets=targets,
        missing=missing.sum((1, 2, 3)),
        background=observed.sum() - targets - missing.sum((1, 2, 3)),
        alarms=np.bincount(v, minlength=SIZE),
        hits=hist(hit),
        available=hist(a),
        rejected_clips=fail.astype(int),
        rejected_targets=fail * targets,
        no_evidence=hist(unknown),
        no_evidence_off=hist(unknown & hit),
        before_sum=np.bincount(tv, weights=base, minlength=SIZE),
    )
    for arm, (policy, cut) in selected.items():
        use = (
            a
            if policy == "G0"
            else passed[cuts.index(cut)] | (unknown & (policy == "F1"))
        )
        on = hit & use
        mod = use & ~hit & (movement > EPS)
        err = base.copy()
        err[loc[on]] = error[on]
        delta = np.zeros(len(v))
        delta[on] = error[on] - base[loc[on]]
        worse = (delta > EPS) & (movement > EPS)
        better = (delta < -EPS) & (movement > EPS)
        yield (
            arm,
            dict(
                **fixed,
                accepted=hist(use),
                accepted_off=hist(on),
                modified=hist(mod),
                harmful=hist(worse),
                beneficial=hist(better),
                modified_noev=hist(mod & unknown),
                harmful_noev=hist(worse & unknown),
                after_sum=np.bincount(tv, weights=err, minlength=SIZE),
                bg_move_Lref=hist(mod, movement / scale[m]),
                bg_move_px=hist(mod, movement),
            ),
        )


def verify_tables(arms):
    # 独立以原始分子分母求比值，逐条件等权，避免将 C0 的一轮稀释为 1/22。
    rr, ranking = {}, {}
    for name, target in (("rounds", rr), ("ranking", ranking)):
        for r in table(OUT / (name + ".csv")):
            a = r["arm"]
            key = (a, version(r)) if name == "rounds" else a
            check(
                key not in target
                and arms[a]
                == (r["policy"], float(r["threshold"]) if r["threshold"] else None),
                "arm mismatch",
                key,
            )
            target[key] = r
    check(
        set(ranking) == set(arms)
        and set(rr) == {(a, v) for a in arms for v in VERSIONS},
        "incomplete tables",
    )
    scores = {}
    for a in arms:
        per = [rr[a, v] for v in VERSIONS]
        for v, r in zip(VERSIONS, per, strict=True):
            n, b = int(r["targets"]), int(r["background"])
            check((n > 0) == (v[0] >= 3) and b > 0, "denominators", a, v)
            same(r["umr"], int(r["modified"]) / b, a, v, "umr")
            same(
                r["nme_off"], float(r["after_sum"]) / n if n else None, a, v, "nme_off"
            )
            same(r["bg_px_per_1000"], 1000 * float(r["bg_move_px"]) / b, a, v, "bg_px")
            for k in (
                "targets",
                "background",
                "missing",
                "alarms",
                "hits",
                "available",
                "rejected_clips",
                "rejected_targets",
                "no_evidence",
                "no_evidence_off",
                "before_sum",
            ):
                check(r[k] == rr["G0", v][k], "changed population", a, v, k)

        def average(field, denominator, conditions):
            return mean(
                mean(
                    Fraction(r[field]) / int(r[denominator])
                    for r in per
                    if version(r)[0] == c
                )
                for c in conditions
            )

        s = scores[a] = dict(
            umr=average("modified", "background", range(8)),
            c0_umr=average("modified", "background", [0]),
            harmful=sum(int(r["harmful"]) for r in per),
            nme_off=average("after_sum", "targets", range(3, 8)),
            bg_move_Lref=sum(Fraction(r["bg_move_Lref"]) for r in per),
        )
        for amp, group in (("1L", [3, 7]), ("2L", [4, 5, 6])):
            before = s["input_" + amp] = average("before_sum", "targets", group)
            after = s["nme_" + amp] = average("after_sum", "targets", group)
            ref = scores["G0"]["nme_" + amp]
            gain = before - ref
            if gain >= Fraction(1, 20):
                limit = ref + gain / 20
            elif gain > 0:
                limit = min(before, ref + Fraction(1, 100))
            else:
                limit = before
            s["limit_" + amp] = limit
            s["pass_" + amp] = int(after <= limit)
            s["retained_" + amp] = (before - after) / gain if gain > 0 else None
        s["pass_both"] = s["pass_1L"] * s["pass_2L"]
        for k, value in s.items():
            same(ranking[a][k], value, "ranking", a, k)
    eligible, ranks = {}, {}
    for f in ("F1", "F2"):
        keys = ("umr", "harmful", "nme_off", "bg_move_Lref")
        ok = [
            a
            for a, (policy, t) in arms.items()
            if policy == f and t >= 0 and scores[a]["pass_both"]
        ]
        eligible[f] = sorted(
            ok, key=lambda a: (*(scores[a][k] for k in keys), arms[a][1])
        )
        ranks.update({a: i for i, a in enumerate(eligible[f], start=1)})
    for a in arms:
        same(ranking[a]["rank"], ranks.get(a), "rank", a)
    # 按视频原始表汇总后检查所有档位的逐轮字段。
    score = json.loads((OUT / "score.json").read_bytes())
    verified(OUT / "gate.json", score["gate"])
    with np.load(
        io.BytesIO(verified(WORK / "by_video.npz", score["by_video"])),
        allow_pickle=False,
    ) as z:
        fields, raw = z["fields"].tolist(), z["values"]
        check(
            raw.shape == (8, SIZE, len(arms), len(fields))
            and len(set(z["videos"])) == 8,
            "video blocks",
        )
        summed = raw.sum(0)
    for i, a in enumerate(arms):
        for h, v in enumerate(VERSIONS):
            for k, x in zip(fields, summed[h, i], strict=True):
                same(rr[a, v][k], x, "video sum", a, v, k)
    return rr, eligible


def audit():
    arms, cuts, indexes, seal = metadata()
    rr, eligible = verify_tables(arms)
    top = {p: names[0] if names else None for p, names in eligible.items()}
    selected = {
        a: spec
        for a, spec in arms.items()
        if spec[1] in (None, 0, ANCHOR) or a in top.values()
    }
    totals = {a: {} for a in selected}
    for i, refs in enumerate(zip(*indexes, strict=True)):
        for a, block in replay(*load_clip(i, refs), cuts, selected):
            for k, values in block.items():
                totals[a][k] = totals[a].get(k, 0) + values
    check(
        totals["G0"]["alarms"].sum() == seal["alarms"]
        and totals["G0"]["rejected_clips"].sum() == seal["rejected"],
        "seal counts",
    )
    maxdiff = {k: 0.0 for k in REAL}
    for arm, block in totals.items():
        for h, v in enumerate(VERSIONS):
            for k, x in block.items():
                value = rr[arm, v][k]
                if k in REAL:
                    same(value, x[h], "point replay", arm, v, k)
                    maxdiff[k] = max(maxdiff[k], abs(float(value) - float(x[h])))
                else:
                    check(int(value) == x[h], "point replay", arm, v, k, value, x[h])
    return dict(
        verified=True,
        clips=seal["clips"],
        versions=SIZE,
        alarms=seal["alarms"],
        rejected=seal["rejected"],
        policies=["F1", "F2"],
        thresholds=len(cuts),
        round_rows=len(rr),
        ranked_and_unranked=len(arms),
        eligible={p: len(names) for p, names in eligible.items()},
        first=top,
        point_replay=list(selected),
        max_abs_error=maxdiff,
        sha256={
            f: digest((OUT / f).read_bytes())
            for f in (
                "seal.json",
                "gate.json",
                "score.json",
                "rounds.csv",
                "ranking.csv",
            )
        },
    )


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True))
