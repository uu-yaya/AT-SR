"""Verify the WS-6 seal, then evaluate on hidden validation masks only."""

from collections import Counter
from statistics import mean, stdev
import numpy as np
import endpoint_check
from feature_check import GROUPS, measure
from ws_seal import seal_one, build_features, sources
from ws_inputs import WORK, BASE, OUT, ROOT, HERE, VERSIONS, batches
from ws_trace import table, rows
from utils.io import observed, need, verify_files, sha, bits, read, now, save
from whole41 import verify_mask

EPS = 1e-6


def get_masks(i, row, ident, raw):
    path = BASE / f"truth/{i:04d}.npz"
    extra = WORK / f"private/{i:04d}.json"
    need(
        int(row["index"]) == i == int(ident["index"])
        and bits(raw[0]) == row["xy_sha256"]
        and sha(path) == row["sha256"]
        and sha(extra) == ident["private"],
        "unpaired input",
    )
    manifests = read(extra)
    obs = observed(raw[0])
    native = ~obs & obs.any(axis=(0, 2))[None, :, None]
    masks = np.zeros(raw.shape[:-1], bool)
    retries = np.zeros(len(masks), int)
    with np.load(path) as z:
        scale = z["scale"]
        for h, (c, d) in enumerate(VERSIONS):
            if c in (1, 5, 7):
                masks[h] = z[f"rand{d}"]
            if c in (2, 6):
                masks[h] = z[f"part{d}"]
            if c == 14:
                masks[h] = obs & ~observed(raw[h])
                hi = manifests[d - 1]
                verify_mask(raw[0], masks[h], hi)
                need(hi["draw"] == d and not hi["skipped"], "misassigned C14 draw")
                retries[h] = hi["retries"]
    need(
        not (masks & ~obs).any() and np.array_equal(observed(raw), obs & ~masks),
        "changed missingness",
    )
    return scale, native, masks, retries


def tally(
    state, h, q, base, raw, corrected, flag, native, mask, scale, rejected, retries
):
    filled = state["written"][h]
    left = state["left"][h]
    right = state["right"][h]
    remain = state["remaining"][h]
    dual = (left >= 0) & (right >= 0)
    need(
        np.array_equal(state["explicit_missing"][h], native | mask)
        and np.array_equal(filled | remain, native | mask)
        and not (filled & remain).any(),
        "invalid gap accounting",
    )
    q.update(
        clips=1,
        pad_skipped=int(rejected),
        sor_accepted=int(flag.sum()),
        retries=int(retries),
        residual_clips=int(remain.any()),
        dual=int(dual.sum()),
        single=int((filled & ~dual).sum()),
        long_dual=int((dual & (right - left > 6)).sum()),
        native=int(native.sum()),
        native_filled=int((native & filled).sum()),
        native_remaining=int((native & remain).sum()),
        artificial=int(mask.sum()),
        artificial_filled=int((mask & filled).sum()),
        artificial_remaining=int((mask & remain).sum()),
        residual_tracks=int(remain.any(0).sum()),
    )
    a, b = state["input_fill"][h], state["coordinates"][h]
    t, p, j = np.nonzero(filled)
    lo, hi = left[t, p, j], right[t, p, j]
    moved = np.linalg.norm(corrected - raw, axis=-1) > EPS
    affected = ((lo >= 0) & moved[lo, p, j]) | ((hi >= 0) & moved[hi, p, j])
    changed = np.linalg.norm(a[t, p, j] - b[t, p, j], axis=1) > EPS
    art = mask[t, p, j]
    q.update(
        art_endpoint_changed=int((art & affected).sum()),
        art_fill_changed=int((art & changed).sum()),
        native_endpoint_changed=int((~art & affected).sum()),
        native_fill_changed=int((~art & changed).sum()),
        changed_clips=int(np.any(art & changed)),
    )
    valid = art & np.isfinite(scale[p]) & (scale[p] > 0)
    index = t[valid], p[valid], j[valid]
    old, new = [
        np.linalg.norm(x[index] - base[index], axis=-1) / scale[index[1]]
        for x in (a, b)
    ]
    need(np.isfinite(old).all() and np.isfinite(new).all(), "nonfinite error")
    q.update(
        evaluable=int(valid.sum()),
        sum_old=float(old.sum()),
        sum_new=float(new.sum()),
        better=int((new < old - EPS).sum()),
        worse=int((new > old + EPS).sum()),
    )


def div(num, den):
    return num / den if den else None


def group_summary(items, metrics):
    out = []
    for cond in dict.fromkeys(x["condition"] for x in items):
        records = [x for x in items if x["condition"] == cond]
        line = dict(condition=cond, draws=len(records))
        for m in metrics:
            seq = [x[m] for x in records if x[m] is not None]
            line[m + "_n"] = len(seq)
            line[m + "_mean"] = mean(seq) if seq else None
            line[m + "_sd"] = stdev(seq) if len(seq) > 1 else None
        out.append(line)
    return out


def score():
    seal = read(OUT / "seal.json")
    verify_files(ROOT, seal["sources"])
    need(
        sha(OUT / "inputs.json") == seal["inputs"]
        and sources() == seal["sources"]
        and sha(WORK / "sealed.csv") == seal["index"],
        "bad seal",
    )
    code = {
        str((HERE / f).relative_to(ROOT)): sha(HERE / f)
        for f in ("ws_score.py", "endpoint_check.py", "feature_check.py")
    }
    accum = [Counter() for _ in VERSIONS]
    errors = [{name: Counter() for name in GROUPS} for _ in VERSIONS]
    maxerr = 0.0
    absent = 0
    clips = 0
    for args, expected, truth, ident in zip(
        batches(),
        rows(WORK / "sealed.csv"),
        rows(BASE / "private.csv"),
        rows(WORK / "inputs.csv"),
        strict=True,
    ):
        i, raw, ball, flags, corrected, _ = args
        digest, reject, state, features = seal_one(*args)
        need({k: str(v) for k, v in digest.items()} == expected, "replay mismatch")
        maxerr = max(maxerr, endpoint_check.check(raw, corrected, flags, state))
        scale, native, masks, retries = get_masks(i, truth, ident, raw)
        absent += int((~np.any(ball != 0, axis=1)).sum())
        baseline = build_features(raw[0], ball)
        for h, (before, after) in enumerate(features):
            tally(
                state,
                h,
                accum[h],
                raw[0],
                raw[h],
                corrected[h],
                flags[h],
                native,
                masks[h],
                scale,
                reject[h],
                retries[h],
            )
            stats = measure(
                before,
                after,
                baseline,
                state["remaining"][h],
                masks[h],
                native,
                ball=ball,
            )
            for name, z in stats.items():
                errors[h][name].update(z)
        clips += 1
        if clips % 100 == 0:
            print(now(), clips)
    need(
        clips == 773 and clips * len(VERSIONS) == seal["versions"],
        "incomplete validation",
    )
    verify_files(ROOT, code)
    scores = []
    channels = []
    for (c, d), q, e in zip(VERSIONS, accum, errors, strict=True):
        case = dict(condition=f"C{c}", draw=d)
        need(
            q["native_filled"] + q["artificial_filled"] == q["dual"] + q["single"]
            and q["native_remaining"] + q["artificial_remaining"]
            == q["residual_tracks"] * 41,
            "denominator mismatch",
        )
        if c == 14:
            need(
                q["artificial"] > 0
                and q["pad_skipped"] == clips
                and q["artificial_filled"] == 0,
                "whole window",
            )
        n = q["evaluable"]
        scores.append(
            dict(
                **case,
                **q,
                GFR_pct=div(100 * q["artificial_filled"], q["artificial"]),
                NME_miss_input=div(q["sum_old"], n),
                NME_miss=div(q["sum_new"], n),
                difference=div(q["sum_new"] - q["sum_old"], n),
            )
        )
        for name, v in e.items():
            need(
                v["changed"] <= v["dependent"] <= v["defined"]
                and v["eligible"] <= v["dependent"],
                "dependency mismatch",
            )
            n = v["eligible"]
            channels.append(
                dict(
                    **case,
                    group=name,
                    unit="rad" if name == "B_angle" else "px",
                    **v,
                    MAE_before=div(v["sum_abs_pre"], n),
                    MAE_after=div(v["sum_abs_post"], n),
                    delta_MAE=div(v["sum_abs_post"] - v["sum_abs_pre"], n),
                )
            )
    summary = group_summary(
        scores, ("GFR_pct", "NME_miss_input", "NME_miss", "difference")
    )
    means = [
        dict(group=g, unit="rad" if g == "B_angle" else "px", **s)
        for g in GROUPS
        for s in group_summary(
            [v for v in channels if v["group"] == g],
            ("MAE_before", "MAE_after", "delta_MAE"),
        )
    ]
    files = {
        "ofmr_rounds.csv": scores,
        "ofmr_summary.csv": summary,
        "rmfm_rounds.csv": channels,
        "rmfm_summary.csv": means,
    }
    for name, values in files.items():
        table(OUT / name, values)
    save(
        OUT / "receipt.json",
        dict(
            time=now(),
            batch=WORK.name,
            split="validation",
            clips=clips,
            versions=clips * len(VERSIONS),
            ball_dual_zero_frames=absent,
            max_abs_endpoint_replay_px=maxerr,
            sources=code,
            files={f: sha(OUT / f) for f in [*files, "seal.json", "inputs.json"]},
            labels=False,
            training=False,
            test=False,
            epsilon=EPS,
            summary="within round pooled, across rounds equal weight and sample SD. Empty cell means undefined.",
        ),
    )


if __name__ == "__main__":
    score()
