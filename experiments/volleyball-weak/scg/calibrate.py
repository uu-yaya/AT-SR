"""Lock both SCG policies, score every WS-41 validation version by video."""

import shutil
from collections import defaultdict
import numpy as np
from utils.io import sha, need, save, read, now, observed, verify_files, bits
from ws_trace import rows, table
from validation_candidates import VERSIONS, MASK, compose
import validation_candidates
from branch import EPS, WORK, OUT, ANCHOR, CUT, inputs, check, decisions

TRAIN = WORK / "train"
N = len(VERSIONS)
REAL = ("after_sum", "before_sum", "bg_move_Lref", "bg_move_px")
FIELDS = (
    "targets",
    "background",
    "missing",
    "alarms",
    "hits",
    "available",
    "accepted",
    "accepted_off",
    "modified",
    "harmful",
    "beneficial",
    "rejected_clips",
    "rejected_targets",
    "no_evidence",
    "no_evidence_off",
    "modified_noev",
    "harmful_noev",
    *REAL,
)


def register():
    check()
    seal = read(OUT / "seal.json")
    need(
        sha(WORK / "sealed.csv") == seal["index"]
        and sha(WORK / "prepared.json") == seal["prepared"]
        and seal["code"] == sha(validation_candidates.__file__),
        "invalid prior seal",
    )
    tr = read(TRAIN / "receipt.json")
    need(tr["verified"] and tr["inputs"] == 2720 * 22, "wrong training population")
    verify_files(TRAIN, tr["files"])
    cfg = read(TRAIN / "grid.json")
    cuts = np.asarray(cfg["thresholds"])
    need(
        cfg["training_only"]
        and cfg["pad_threshold"] == CUT
        and cfg["reference"] == ANCHOR
        and set([0.0, ANCHOR]) <= set(cuts)
        and np.isfinite(cuts).all()
        and (np.diff(cuts) > 0).all()
        and len(cuts) < 255,
        "bad thresholds",
    )
    arms = [dict(arm="G0", policy="G0", threshold=None)]
    for f in ("F1", "F2"):
        arms.extend(
            dict(arm=f + "_" + str(i).zfill(2), policy=f, threshold=float(c))
            for i, c in enumerate(cuts)
        )
    return arms, cuts


def lock(cuts, arms):
    """How many successive thresholds pass for each candidate? G0 is separate."""
    stamps = []
    for i, r in enumerate(rows(WORK / "sealed.csv")):
        p = WORK / f"sealed/{i:04d}.npz"
        need(sha(p) == r["sha256"] and int(r["index"]) == i, "file changed")
        with np.load(p) as z:
            a, g, br = z["available"], z["gain"], z["branch"]
            need(
                np.array_equal(a, br != 0)
                and np.array_equal(a & ~np.isfinite(g), br == 3)
                and np.array_equal(np.isfinite(g), np.isin(br, [1, 2])),
                "gate states",
            )
            k = np.searchsorted(cuts, g, side="left")
            count = np.stack([np.where(a, k, 0), np.where(a & (br != 3), k, 0)]).astype(
                np.uint8
            )
            j = z["idx"][:, -1]
            for x in (0.0, ANCHOR):
                chosen = count > np.searchsorted(cuts, x)
                need(np.array_equal(decisions(a, g, j, x), chosen), "gate mismatch")
                if x == ANCHOR:
                    need(
                        np.array_equal(chosen[0], z["accepted"]),
                        "prior decision mismatch",
                    )
            stamps.append(dict(index=i, decisions=bits(count)))
            np.save(WORK / f"decisions/{i:04d}.npy", count)
    need(len(stamps) == 773, "incomplete")
    table(WORK / "gate.csv", stamps)
    save(
        OUT / "gate.json",
        dict(
            time=now(),
            grid=sha(TRAIN / "grid.json"),
            receipt=sha(TRAIN / "receipt.json"),
            prior=sha(OUT / "seal.json"),
            seal=sha(WORK / "gate.csv"),
            code=sha(__file__),
            arms=arms,
            method="G0 or G2/F3, strict >, F1 accept and F2 keep, all candidates locked before scoring",
        ),
    )


def tally(x, y, p, counts, n):
    """Aggregate by version, then by number of passing thresholds. No point duplication."""
    v, t, m, j = p["idx"].astype(np.int64).T
    avail, br, xy = p["available"], p["branch"], p["candidate"]
    rej = p["rejected"]
    need(
        not rej[v].any()
        and np.array_equal(avail, np.isfinite(xy).all(1))
        and len(v)
        == len(np.unique(np.ravel_multi_index((v, t, m, j), (22, 41, 12, 17)))),
        "alarms",
    )
    masks = {a + str(d): y[a + str(d)] for a in ("rand", "part") for d in (1, 2, 3)}
    orig = x[0]
    obs = observed(orig)
    scale = y["scale"]
    truth = y["truth"]
    packed = compose(x, masks)
    off = np.zeros(packed.shape[:-1], bool)
    missing = np.zeros_like(off)
    for h, (c, d) in enumerate(VERSIONS):
        if c >= 3:
            off[h, 2:-2] = truth[2 * d]
        if MASK[c]:
            missing[h] = masks[MASK[c] + str(d)]
    bg = obs[None] & ~missing & ~off
    need(
        not (off & missing).any()
        and np.array_equal(observed(packed), bg | off)
        and (bg | off)[v, t, m, j].all(),
        "population",
    )
    a, b, slot, k = np.nonzero(off)
    inp = np.linalg.norm(packed[a, b, slot, k] - orig[b, slot, k], axis=1) / scale[slot]
    amps = np.array([1 if c in (3, 7) else 2 for c, _ in VERSIONS])
    need(
        np.allclose(inp, amps[a], atol=1e-10, rtol=0) and (scale[m] > 0).all(),
        "reference scale",
    )
    targets = np.bincount(a, minlength=N)
    on = off[v, t, m, j]
    noev = br == 3
    pre = packed[v, t, m, j]
    dest = np.where(avail[:, None], xy, pre)
    move = np.linalg.norm(dest - pre, axis=1)
    changed = move > EPS
    mod = ~on & changed
    delta = (
        np.linalg.norm(dest - orig[t, m, j], axis=1)
        - np.linalg.norm(pre - orig[t, m, j], axis=1)
    ) / scale[m]
    harm = on & changed & (delta > EPS)
    good = on & changed & (delta < -EPS)
    width = 1 + 2 * n

    def fixed(values):
        return np.broadcast_to(values[:, None], (N, width))

    def freq(mask):
        return fixed(np.bincount(v[mask], minlength=N))

    # 0 means no threshold passed. Bin i is counted at cut indices below i.
    keys = [v * (n + 1) + w for w in counts]

    def acc(mask, wt=None):
        need(not (mask & ~avail).any(), "invalid candidate")
        w = None if wt is None else wt[mask]
        allw = np.bincount(v[mask], weights=w, minlength=N)
        cols = [allw[:, None]]
        for key in keys:
            mat = np.bincount(key[mask], weights=w, minlength=N * (n + 1)).reshape(
                N, n + 1
            )
            cols.append(mat[:, n:0:-1].cumsum(1)[:, ::-1])
        return np.concatenate(cols, axis=1)

    before = fixed(np.bincount(a, weights=inp, minlength=N))
    vals = dict(
        targets=fixed(targets),
        background=fixed(bg.sum(axis=(1, 2, 3))),
        missing=fixed(missing.sum(axis=(1, 2, 3))),
        alarms=freq(slice(None)),
        hits=freq(on),
        available=freq(avail),
        accepted=acc(avail),
        accepted_off=acc(on & avail),
        modified=acc(mod),
        harmful=acc(harm),
        beneficial=acc(good),
        rejected_clips=fixed(rej),
        rejected_targets=fixed(rej * targets),
        no_evidence=freq(noev),
        no_evidence_off=freq(noev & on),
        modified_noev=acc(mod & noev),
        harmful_noev=acc(harm & noev),
        before_sum=before,
        after_sum=before + acc(on & avail, delta),
        bg_move_Lref=acc(mod, move / scale[m]),
        bg_move_px=acc(mod, move),
    )
    return np.stack([vals[k] for k in FIELDS], axis=-1)


def collect():
    gate = read(OUT / "gate.json")
    need(
        gate["code"] == sha(__file__)
        and gate["seal"] == sha(WORK / "gate.csv")
        and gate["prior"] == sha(OUT / "seal.json")
        and read(OUT / "seal.json")["index"] == sha(WORK / "sealed.csv"),
        "changed",
    )
    idx, reg = rows(WORK / "sealed.csv"), rows(WORK / "gate.csv")
    n = len(gate["arms"]) // 2
    blocks = defaultdict(lambda: np.zeros((N, 1 + 2 * n, len(FIELDS))))
    for i, vid, x, y in inputs():
        path = WORK / f"sealed/{i:04d}.npz"
        counts = np.load(WORK / f"decisions/{i:04d}.npy")
        need(
            bits(counts) == reg[i]["decisions"] and sha(path) == idx[i]["sha256"],
            "checksum error",
        )
        with np.load(path) as p:
            blocks[vid] += tally(x, y, p, counts, n)
    mat = np.stack(list(blocks.values()))
    need(
        len(blocks) == 8
        and np.isfinite(mat).all()
        and mat[:, :, 0, FIELDS.index("rejected_clips")].sum()
        == read(OUT / "seal.json")["rejected"],
        "totals",
    )
    np.savez_compressed(
        WORK / "by_video.npz", values=mat, videos=list(blocks), fields=FIELDS
    )
    for key in (
        "grid.json",
        "receipt.json",
        "manifest.json",
        "versions.csv",
        "histogram.npz",
    ):
        shutil.copyfile(TRAIN / key, OUT / ("training_" + key))
    save(
        OUT / "score.json",
        dict(
            time=now(),
            gate=sha(OUT / "gate.json"),
            by_video=sha(WORK / "by_video.npz"),
            code=sha(__file__),
        ),
    )


if __name__ == "__main__":
    arms, cuts = register()
    (WORK / "decisions").mkdir(exist_ok=False)
    lock(cuts, arms)
    print(now(), "locked", len(arms))
    collect()
    print(now(), "scored")
