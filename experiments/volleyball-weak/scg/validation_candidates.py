"""Prepare the paired WS-41 inputs, then seal sparse gate evidence using only XY."""

import sys
import numpy as np
from ws_sor import candidates
from ws_trace import trace, rows, table
from utils.io import read, need, save, sha, bits, observed, now
from branch import WORK, OUT, SW, BASE, CUT, ANCHOR, check, inputs

VERSIONS = [(0, 0)] + [(c, d) for c in range(1, 8) for d in range(1, 4)]
ORIGINAL = [0] + [VERSIONS.index((c, d)) for d in (1, 2, 3) for c in (3, 4)]
MASK = ["", "rand", "part", "", "", "rand", "part", "rand"]
KEYS = (
    "raw",
    "observed",
    "explicit_missing",
    "temporary",
    "left_frame",
    "right_frame",
    "filled",
    "can",
    "score",
    "peak",
)
RULE = dict(
    validation="WS-41/ws_p999",
    threshold=CUT,
    anchor=ANCHOR,
    policy=["F1", "F2"],
    reference="G0",
    selection="C0-C7 by condition, UMR/harmful/NMEoff/background Lref",
    tests={"1L": [3, 7], "2L": [4, 5, 6]},
    min_gain=0.05,
    keep=0.95,
    margin=0.01,
    versions=VERSIONS,
    lower_bound=0,
    ignore_missing=True,
)


def compose(x, masks):
    paired = []
    for c, d in VERSIONS:
        k = 0 if c < 3 else 2 * d - int(c in (3, 7))
        y = x[k].copy()
        if MASK[c]:
            y[masks[MASK[c] + str(d)]] = 0
        paired.append(y)
    return np.stack(paired)


def prepare():
    cfg = check()
    need(
        sha(OUT / "choice.json") and read(OUT / "choice.json")["pad"] == cfg["grid"][0],
        "PAD not fixed",
    )
    (WORK / "masks").mkdir(exist_ok=False)
    records = []
    for i, _, x, y in inputs():
        m = {a + str(d): y[a + str(d)] for a in ("rand", "part") for d in (1, 2, 3)}
        obs = observed(x[0])
        truth = y["truth"]
        for d in (1, 2, 3):
            off = truth[2 * d]
            need(np.array_equal(off, truth[2 * d - 1]), "offset pairing")
            for a in ("rand", "part"):
                mask = m[a + str(d)]
                need(
                    mask.dtype == bool
                    and not (mask & ~obs).any()
                    and not (mask[2:-2] & off).any(),
                    "overlap",
                )
        p = WORK / f"masks/{i:04d}.npz"
        np.savez(p, **m)
        packed = compose(x, m)
        need(np.array_equal(packed[ORIGINAL], x[:7]), "anchor inputs")
        records.append(dict(index=i, public=bits(x[:7]), masks=sha(p), xy=bits(packed)))
    table(WORK / "prepared.csv", records)
    save(
        WORK / "prepared.json",
        dict(
            rule=RULE,
            choice=sha(OUT / "choice.json"),
            code=sha(__file__),
            index=sha(WORK / "prepared.csv"),
            clips=len(records),
            time=now(),
        ),
    )


def predict(xy):
    fields = {k: [] for k in (*KEYS, "scale")}
    rejected = []
    for item in xy:
        z = trace(item)
        if z["reject"]:
            need(
                not z["can"].any()
                and not z["peak"].any()
                and (z["occupied"][:, None] & ~z["observed"].any(axis=0)).any(),
                "unexpected rejection",
            )
        rejected.append(bool(z["reject"]))
        for key in fields:
            fields[key].append(z[key])
    state = {k: np.concatenate(fields[k], axis=1) for k in KEYS}
    state["scale"] = np.concatenate(fields["scale"])
    alarm = np.zeros_like(state["observed"])
    alarm[2:-2] = state["peak"] & (state["score"] > CUT)
    r = candidates(state, alarm, np.full(17, CUT))
    t, p, j = r["idx"].T
    r["idx"] = np.column_stack([p // 12, t, p % 12, j]).astype(np.int16)
    need(len(t) == int(alarm.sum()), "lost alarms")
    return r, np.array(rejected)


def sort_key(idx):
    return np.argsort(np.ravel_multi_index(idx.astype(int).T, (22, 41, 12, 17)))


def replay(r, p):
    with np.load(p) as z:
        old = z["idx"]
        s0 = (old[:, 0] == 0) & (old[:, 1] < 7)
        ids = old[s0, 1:].copy()
        ids[:, 0] = np.array(ORIGINAL)[ids[:, 0]]
        s1 = np.isin(r["idx"][:, 0], ORIGINAL)
        a, b = sort_key(ids), sort_key(r["idx"][s1])
        for key in r:
            ref = ids if key == "idx" else z[key][s0]
            need(
                np.array_equal(ref[a], r[key][s1][b], equal_nan=True),
                "prior mismatch " + key,
            )


def seal():
    check()
    meta = read(WORK / "prepared.json")
    need(
        meta["code"] == sha(__file__)
        and meta["index"] == sha(WORK / "prepared.csv")
        and meta["choice"] == sha(OUT / "choice.json"),
        "stale",
    )
    old = rows(SW / "sealed.csv")
    raw = rows(BASE / "public.csv")
    (WORK / "sealed").mkdir(exist_ok=False)
    index = []
    for i, record in enumerate(rows(WORK / "prepared.csv")):
        pub = BASE / f"public/{i:04d}.npy"
        p = WORK / f"masks/{i:04d}.npz"
        need(
            int(record["index"]) == i
            and sha(pub) == raw[i]["sha256"]
            and sha(p) == record["masks"],
            "input checksum",
        )
        x = np.load(pub)[:7]
        with np.load(p) as m:
            xy = compose(x, m)
        need(bits(x) == record["public"] and bits(xy) == record["xy"], "input mismatch")
        pred, rejected = predict(xy)
        orig = SW / f"sealed/{i:04d}.npz"
        need(sha(orig) == old[i]["sha256"], "old seal")
        replay(pred, orig)
        path = WORK / f"sealed/{i:04d}.npz"
        np.savez(path, rejected=rejected, **pred)
        index.append(
            dict(
                index=i,
                sha256=sha(path),
                alarms=len(pred["idx"]),
                rejects=int(rejected.sum()),
            )
        )
        if i % 100 == 0:
            print(now(), i + 1)
    need(len(index) == 773, "incomplete")
    table(WORK / "sealed.csv", index)
    save(
        OUT / "seal.json",
        dict(
            time=now(),
            prepared=sha(WORK / "prepared.json"),
            index=sha(WORK / "sealed.csv"),
            code=sha(__file__),
            clips=len(index),
            alarms=sum(n["alarms"] for n in index),
            prior_versions_verified=len(ORIGINAL),
            rejected=sum(r["rejects"] for r in index),
            test=False,
            labels=False,
            truth_in_predict=False,
            rule=RULE,
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "seal": seal}[sys.argv[1]]()
