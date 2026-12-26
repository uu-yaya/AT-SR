"""原定网格之外的验证集探索。按 0.1 个百分点补齐 0.1% 至 2.0%，原结果只读。"""

from pathlib import Path
import numpy as np

from fit import validate, collect, curves
from ws_validation import paths, verify_protocol, EXPERIMENT, VERSIONS
from ws_trace import table, rows
from utils.io import sha, need, read, save, verify_files, now
from score import aggregate, summarize, differences
import audit_scores


def extra(cfg):
    src = EXPERIMENT / "workdir/ws-pad-20261226"
    vs, totals = validate(src)
    samples, joints, domains, _ = collect(src, vs, totals, "PAD")
    joint = [
        curves(samples[joints == i], range(1, 21), int(domains[i])) for i in range(17)
    ]
    global_rows = curves(samples, range(1, 21), totals["domain"])
    existing = {(r["method"], r["alpha"]): r["threshold"] for r in cfg["arms"]}
    result = []
    for i, r in enumerate(global_rows):
        for method, t in (
            ("G", r["threshold"]),
            ("J", [x[i]["threshold"] for x in joint]),
        ):
            key = method, r["alpha"]
            if key in existing:
                need(t == existing[key], "Training reference mismatch")
            else:
                result.append(dict(method=method, alpha=r["alpha"], threshold=t))
    need(len(result) == 14, "Unexpected supplementary candidates")
    return result


def replay(work, root, arms, cuts):
    # 按已经封存的峰位顺序存储额外 14 套判定。全部完成后才能对照真值。
    entries = rows(work / "sealed.csv")
    need(len(entries) == 773, "Missing prediction")
    index = []
    for i, r in enumerate(entries):
        p = work / "sealed" / f"{i:04d}.npz"
        need(sha(p) == r["sha256"] and int(r["index"]) == i, "Changed sealed input")
        with np.load(p, allow_pickle=False) as z:
            v, t, m, j = np.nonzero(z["peak"])
            flags = z["score"][v, t, m, j] > cuts[:, j]
        dst = root / f"{i:04d}.npy"
        with dst.open("xb") as f:
            np.save(
                f, np.packbits(flags, axis=1, bitorder="little"), allow_pickle=False
            )
        index.append(dict(index=i, peaks=len(v), sha256=sha(dst)))
    table(root / "index.csv", index)
    save(
        root / "seal.json",
        dict(
            arms=arms,
            index=sha(root / "index.csv"),
            time=now(),
            original_seal=sha(work / "seal.json"),
            training_only_fit=True,
            exploratory=True,
        ),
    )
    return index


def measure(work, root, index):
    clips = rows(work / "private.csv")
    videos = {}
    for i, (meta, r) in enumerate(zip(clips, index, strict=True)):
        vid = meta["sample_id"].split("-")[0]
        p = work / "truth" / f"{i:04d}.npz"
        flags = root / f"{i:04d}.npy"
        need(
            sha(p) == meta["sha256"] and sha(flags) == r["sha256"],
            "Changed supplementary decision",
        )
        with np.load(p, allow_pickle=False) as z:
            domain, truth = z["domain"], z["truth"]
        with np.load(work / "sealed" / f"{i:04d}.npz", allow_pickle=False) as z:
            peak, can = z["peak"], z["can"]
        v, t, m, j = np.nonzero(peak)
        need(len(v) == r["peaks"], "Wrong peak count")
        mask = np.unpackbits(
            np.load(flags, allow_pickle=False), axis=1, count=len(v), bitorder="little"
        )
        a, k = np.nonzero(mask)
        idx = (a * len(VERSIONS) + v[k]) * 17 + j[k]

        def hist(q):
            return np.bincount(q, minlength=14 * 19 * 17).reshape(14, 19, 17)

        if vid not in videos:
            videos[vid] = np.zeros((14, 19, 17, 7), dtype=np.int64)
        block = videos[vid]
        block[..., 0] += domain.sum(axis=(0, 1))
        block[..., 1] += can.sum(axis=(1, 2))
        block[..., 2] += truth.sum(axis=(1, 2))
        block[..., 3] += hist(idx[truth[v[k], t[k], m[k], j[k]]])
        block[..., 4] += hist(idx)
        block[..., 5] += (truth & ~can).sum(axis=(1, 2))
        block[..., 6] += (truth & can & ~peak).sum(axis=(1, 2))
    return videos


def run(work, out):
    cfg = verify_protocol(work)
    check = read(out / "scored.json")
    verify_files(out, check["hashes"])
    need(
        check["seal"] == sha(work / "seal.json")
        and read(work / "seal.json")["sealed_sha256"] == sha(work / "sealed.csv"),
        "Missing or changed original seal",
    )
    verify_files(work, read(work / "inputs.json")["files"])
    arms = extra(cfg)
    cuts = np.array([np.broadcast_to(arm["threshold"], 17) for arm in arms])
    root = work / "sensitivity"
    root.mkdir()
    dest = out / "sensitivity"
    dest.mkdir()
    save(
        dest / "grid.json",
        dict(
            extra=arms,
            exploratory=True,
            training="ws-pad-20261226",
            original_protocol=sha(work / "protocol.json"),
            fit_source=sha(Path(__file__)),
        ),
    )
    index = replay(work, root, arms, cuts)
    print(now(), "supplementary seal complete", flush=True)
    videos = measure(work, root, index)
    draws, joints, vids = aggregate(dict(arms=arms), videos)
    keys = ["sampling", "condition", "method", "alpha"]
    # J 0.1%、0.2% 对照组使用原网格 G 的同档结果。
    prior = [
        {
            **r,
            "alpha": float(r["alpha"]),
            "draw": int(r["draw"]),
            **{k: float(r[k]) if r[k] else None for k in ("rec", "prec", "cov", "uar")},
            "domain": int(r["domain"]),
            "targets": int(r["targets"]),
        }
        for r in rows(out / "rounds.csv")
        if r["method"] == "G" and r["alpha"] in ("0.001", "0.002")
    ]
    for name, records in (
        ("rounds", draws),
        ("videos", vids),
        ("summary", list(summarize(draws, keys))),
        ("joints", list(summarize(joints, keys + ["joint"]))),
        (
            "J_minus_G",
            list(
                summarize(
                    differences(draws + prior), ["sampling", "condition", "alpha"]
                )
            ),
        ),
    ):
        table(dest / (name + ".csv"), records)
    raw = audit_scores._counts(work, cuts, 773)
    expected = audit_scores._metrics(raw, [(r["method"], r["alpha"]) for r in arms])
    errors = [
        audit_scores._compare(
            (dest / (name + ".csv")).read_bytes(), ref, rounds=name == "rounds"
        )
        for name, ref in zip(("rounds", "summary"), expected, strict=True)
    ]
    save(
        dest / "receipt.json",
        dict(
            verified=True,
            auto_select=False,
            exploratory=True,
            max_errors=errors,
            rows_checked=[len(x) for x in expected],
            audit_code=sha(audit_scores.__file__),
            decision_seal=sha(root / "seal.json"),
            files={f.name: sha(f) for f in dest.iterdir()},
        ),
    )
    print(now(), errors)


if __name__ == "__main__":
    run(*paths())
