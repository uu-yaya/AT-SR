"""WS-5. Lock the PAD choice, replay two no-evidence policies and verify WS-4."""

from pathlib import Path
from collections import defaultdict
import numpy as np
from atsr.sor.selective_candidate_gate import gate
from utils.io import need, now, read, save, sha, observed, verify_files
from ws_trace import rows, table
from ws_sor import EXPERIMENT, BASE, setup

HERE = Path(__file__).resolve().parent
SW = EXPERIMENT / "workdir/ws-writeback-20261227"
SO = EXPERIMENT / "results" / SW.name
RUN = "ws-scg-20261227"
WORK, OUT = [EXPERIMENT / p / RUN for p in ("workdir", "results")]
CUT = 0.8524561386391806
ANCHOR = 0.18359375
H = 19
EPS = 1e-6


def check():
    cfg = setup()
    need(
        sha(SO / "receipt.json")
        == "d69dcc8d2d8d6e705742d52646ee8d96c966d15542f91816d4fc5972460ee4bc",
        "prior receipt",
    )
    verify_files(SO, read(SO / "receipt.json")["files"])
    verify_files(BASE, read(BASE / "inputs.json")["files"])
    need(
        read(SW / "protocol.json") == cfg
        and sha(SW / "seal.json") == sha(SO / "seal.json")
        and sha(SW / "sealed.csv") == read(SW / "seal.json")["files"],
        "chain",
    )
    a = cfg["grid"][0]
    need(
        (
            a["method"],
            a["alpha"],
            a["threshold"],
            cfg["threshold"],
            cfg["changed_above_px"],
        )
        == ("G", 0.004, CUT, ANCHOR, EPS),
        "arm",
    )
    return cfg


def decisions(a, g, j, delta):
    ev = dict(
        available=a,
        limb_ext=np.where(j > 4, g, np.nan),
        head_ext=np.where(j <= 4, g, np.nan),
    )
    return np.stack([gate(ev, "G2", delta, "F3", f)[0] for f in ("F1", "F2")])


def lock():
    cfg = check()
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    reg = []
    for i, r in enumerate(rows(SW / "sealed.csv")):
        p = SW / f"sealed/{i:04}.npz"
        need(i == int(r["index"]) and sha(p) == r["sha256"], "stale ws4")
        with np.load(p) as z:
            idx = z["idx"]
            use = idx[:, 0] == 0
            v, t, b, j = idx[use, 1:].T
            av, g, br = [z[k][use] for k in ("available", "gain", "branch")]
            ar = decisions(av, g, j, ANCHOR)
            need(
                np.array_equal(ar[0], z["accepted"][use])
                and np.array_equal(ar[0] ^ ar[1], br == 3)
                and np.array_equal(av & ~np.isfinite(g), br == 3),
                "branch mismatch",
            )
            from utils.io import bits

            reg.append(
                dict(
                    index=i,
                    direct=bits(ar[0]),
                    retain=bits(ar[1]),
                    different=int((br == 3).sum()),
                )
            )
    need(len(reg) == 773, "index size")
    table(WORK / "branch_index.csv", reg)
    save(
        OUT / "choice.json",
        dict(
            time=now(),
            split="validation",
            pad=cfg["grid"][0],
            anchor=ANCHOR,
            span=6,
            policies=["F1", "F2"],
            gate="G2/F3",
            source=sha(SO / "receipt.json"),
            predictions=sha(WORK / "branch_index.csv"),
            rule=sha(__file__),
            test=False,
            auto_freeze=False,
            labels=False,
        ),
    )


def inputs():
    ids = rows(BASE / "private.csv")
    pubs = rows(BASE / "public.csv")
    need(len(ids) == len(pubs) == 773, "size")
    for i, (r, s) in enumerate(zip(ids, pubs, strict=True)):
        path = BASE / f"public/{i:04d}.npy"
        target = BASE / f"truth/{i:04d}.npz"
        need(
            i == int(r["index"]) == int(s["index"])
            and sha(path) == s["sha256"]
            and sha(target) == r["sha256"],
            "upstream changed",
        )
        with np.load(target) as info:
            yield i, int(r["sample_id"].split("-")[0]), np.load(path), info


def compare():
    from utils.io import bits

    cfg = check()
    choice = read(OUT / "choice.json")
    need(
        choice["predictions"] == sha(WORK / "branch_index.csv")
        and choice["rule"] == sha(__file__),
        "seal changed",
    )
    stamps = rows(WORK / "branch_index.csv")
    prior = rows(SW / "sealed.csv")
    sums = defaultdict(lambda: defaultdict(lambda: np.zeros((2, H))))
    moves = defaultdict(list)
    for i, video, x, y in inputs():
        q = SW / f"sealed/{i:04d}.npz"
        need(sha(q) == prior[i]["sha256"], "changed prediction")
        with np.load(q) as z:
            idx = z["idx"].astype(np.int64)
            use = idx[:, 0] == 0
            v, t, b, j = idx[use, 1:].T
            av, g, c = [z[k][use] for k in ("available", "gain", "candidate")]
        ar = decisions(av, g, j, ANCHOR)
        need(
            [bits(a) for a in ar] == [stamps[i][k] for k in ("direct", "retain")],
            "seal mismatch",
        )
        truth = y["truth"]
        off = truth[v, t - 2, b, j]
        orig = x[0, t, b, j]
        inp = x[v, t, b, j]
        d = np.linalg.norm(c - inp, axis=1)
        scale = y["scale"]
        delta = np.zeros(len(v))
        delta[off] = (
            np.linalg.norm(c[off] - orig[off], axis=1)
            - np.linalg.norm(inp[off] - orig[off], axis=1)
        ) / scale[b[off]]
        targets = truth.sum(axis=(1, 2, 3))
        stats = sums[video]
        stats["targets"] += targets
        stats["background"] += observed(x[0]).sum() - targets
        for k, accept in enumerate(ar):
            mod = accept & ~off & (d > EPS)
            mask = accept & off
            for col, inc, weight in [
                ("accepted", accept, None),
                ("offset_accepted", mask, None),
                ("delta", mask, delta[mask]),
                ("harmful", mask & (delta > EPS), None),
                ("beneficial", mask & (delta < -EPS), None),
                ("modified", mod, None),
                ("distance", mod, d[mod]),
            ]:
                stats[col][k] += np.bincount(v[inc], weights=weight, minlength=H)
            for h in np.unique(v[mod]):
                moves[k, h].append(d[mod & (v == h)])
    prev = [r for r in rows(SO / "rounds.csv") if r["arm"] == "G004"]
    total = {
        key: sum(s[key] for s in sums.values()) for key in next(iter(sums.values()))
    }
    result = []
    need(len(prev) == H and len(sums) == 8, "rows")
    for k, method in enumerate(("F1", "F2")):
        for h, (group, cond, draw) in enumerate(cfg["versions"]):
            r = {
                key: float(value[k, h])
                if key in ("delta", "distance")
                else int(value[k, h])
                for key, value in total.items()
            }
            e = prev[h]
            ds = np.concatenate(moves[k, h])
            r.update(
                nme_off=(float(e["before_sum"]) + r["delta"]) / r["targets"]
                if r["targets"]
                else None,
                umr=r["modified"] / r["background"],
                median_px=float(np.median(ds)),
                p95_px=float(np.quantile(ds, 0.95)),
                mean_px=float(ds.mean()),
                background_px_per_1000=1000 * r["distance"] / r["background"],
            )
            if not k:
                need(
                    int(e["version"]) == h
                    and all(
                        abs(float(e[col]) - val) < 1e-9
                        for col, val in r.items()
                        if col in e and val is not None
                    )
                    and r["background"] == int(e["unperturbed"]),
                    "WS4 mismatch",
                )
            result.append(
                dict(
                    policy=method,
                    version=h,
                    sampling=group,
                    condition=cond,
                    draw=draw,
                    **r,
                )
            )
    table(OUT / "branch_rounds.csv", result)
    table(
        OUT / "branch_video.csv",
        [
            dict(
                video=vid,
                policy=method,
                version=h,
                **{col: float(vals[k, h]) for col, vals in s.items()},
            )
            for vid, s in sums.items()
            for k, method in enumerate(("F1", "F2"))
            for h in range(H)
        ],
    )
    for r in result[:3] + result[19:22]:
        print(r)


if __name__ == "__main__":
    lock()
    compare()
