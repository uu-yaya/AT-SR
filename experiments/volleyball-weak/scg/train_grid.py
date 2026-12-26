"""WS-41 SCG 候选网格。只读训练名册，将每个视频的 22 个版本流式汇集成分箱。"""

import argparse
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from atsr.pipeline import _config
from utils.experiment.inputs import manifests
from utils.experiment.inputs.population import population, offset_plan
from utils.experiment.volleyball_weak.archive import DATA, ROOT, EXPERIMENT
from utils.experiment.volleyball_weak.native import read_clip
from utils.io import bits, need, now, observed, read, save, sha
from utils.readers.anatomy import COCO
from prepare import part, positions
from ws_sor import candidates
from ws_trace import registered, trace, rows, table, plan, sources
from ws_validation import protocol, POLICY

OUT = EXPERIMENT / "workdir/ws-scg-20261227/train"
PAD = 0.8524561386391806
BASE = 0.18359375
LEVELS = (5, 10, 15, 25, 50, 75)
MULT = (
    [1 / 64, 1 / 32]
    + [k / 16 for k in range(1, 33)]
    + [2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 16]
)
VERSIONS = [("C0", 0)] + [(f"C{c}", d) for d in (1, 2, 3) for c in range(1, 8)]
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
)
COLS = (
    "clips",
    "observed_centres",
    "can",
    "rejected",
    "alarms",
    "unavailable",
    "limb",
    "head",
    "no_evidence",
    "zero",
)
SIGN = 1 << 63


def inputs():
    cfg = protocol()
    pairs, members, counts = registered()
    ws0 = EXPERIMENT / "workdir" / plan()["input_run"] / "train"
    meta = rows(ws0 / "WS-41/clip_summary.csv")
    need(
        len(pairs) == len(meta) == 2720
        and cfg["primary"] == "ws_p999"
        and cfg["seeds"] == [656422696, 1670989958, 1479325634],
        "Wrong training protocol",
    )
    videos = {}
    for pair, summary in zip(pairs, meta, strict=True):
        sid = pair["sample_id"]
        need(sid == summary["sample_id"], "WS-0 roster mismatch")
        videos.setdefault(sid.split("-")[0], []).append((pair, summary))
    need(
        len(videos) == 31
        and _config()["offset"]["max_span"] == 6
        and _config()["offset"]["independent_reference"] == "O2"
        and _config()["offset"]["method"] == "O-FB",
        "Wrong training population or candidate",
    )
    paths = [
        Path(__file__).resolve(),
        POLICY,
        ws0 / "WS-41/clip_summary.csv",
        ws0 / "pairing.csv",
        EXPERIMENT / "validation/prepare.py",
        EXPERIMENT / "validation/ws_validation.py",
        EXPERIMENT / "validation/protocol.yaml",
        EXPERIMENT / "writeback/ws_sor.py",
        ROOT / "atsr/pipeline.py",
        ROOT / "atsr/point_indices.py",
        ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml",
        ROOT / "utils/experiment/sor_evidence.py",
        ROOT / "utils/experiment/nba/perturb.py",
        ROOT / "utils/readers/anatomy.py",
        ROOT / "models/mpgcn/reader/pose_reassign.py",
        *(ROOT / "atsr/sor").glob("*.py"),
        *(ROOT / "utils/experiment/inputs").glob("*.py"),
        *(ROOT / "utils/experiment/volleyball_weak").glob("*.py"),
    ]
    src = {**sources(), **{str(p.relative_to(ROOT)): sha(p) for p in paths}}
    spec = dict(
        training_only=True,
        split="train",
        labels=False,
        test=False,
        validation=False,
        formal=False,
        frames=41,
        videos=31,
        clips=2720,
        versions=VERSIONS,
        inputs=2720 * 22,
        schema=cfg["schema"],
        domain=cfg["domain"],
        seeds=cfg["seeds"],
        numpy=np.__version__,
        python=platform.python_version(),
        train_receipt=plan()["training_receipt"],
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        sampling="ws_p999",
        sampling_sha256=sha(POLICY),
        pad_threshold=PAD,
        pad_alpha=0.004,
        offset=_config()["offset"],
        unit="dimensionless_unilateral_limb_reduction",
        training_counts=counts,
        sources=src,
    )
    return videos, members, read(POLICY)["arms"], spec


def make_inputs(xy, sid, pop, spec, weights):
    v, a = sid.split("-")
    clip = SimpleNamespace(xy=xy, observed=observed(xy), name=sid)
    clip.occupied = clip.observed.any(axis=(0, 2))
    target = offset_plan(pop["H"], pop["E"])
    seq = [xy]
    pairs = []
    for d, seed in enumerate(spec["seeds"], 1):
        key = dict(
            protocol=spec["schema"],
            data=spec["domain"],
            video=v,
            anchor=int(a),
            split="train",
            draw=d,
        )
        _, rand = manifests.manifest(clip, dict(key, purpose="Rand"), seed)
        region, _ = part(clip, key, seed)
        pts, units, _, _, retry = positions(
            clip, pop, target, key, seed, "ws_p999", weights, [rand, region]
        )
        p, j, t = pts.T
        length = pop["scale"][p, None]
        mask = np.zeros_like(clip.observed)
        mask[t, p, j] = True
        need(
            mask.sum() == target["N"]
            and not (mask & (rand | region | ~pop["E"])).any()
            and (length >= 5).all()
            and np.isfinite(length).all(),
            "Bad training offsets",
        )
        for k, gap in (
            (0, rand),
            (0, region),
            (1, None),
            (2, None),
            (2, rand),
            (2, region),
            (1, rand),
        ):
            x = xy.copy()
            if k:
                x[t, p, j] += (k * length) * units
                need(
                    np.allclose(
                        np.linalg.norm(x[t, p, j] - xy[t, p, j], axis=1) / length[:, 0],
                        k,
                        atol=1e-10,
                        rtol=0,
                    ),
                    "Wrong offset length",
                )
            if gap is not None:
                x[gap] = 0
            need(
                np.array_equal(
                    observed(x), clip.observed if gap is None else clip.observed & ~gap
                ),
                "Unexpected missing observation",
            )
            seq.append(x)
        pairs.append(
            dict(
                sample_id=sid,
                draw=d,
                seed=seed,
                eligible=target["e"],
                offsets=len(pts),
                scale=bits(pop["scale"]),
                rand=bits(rand),
                part=bits(region),
                points=bits(pts),
                directions=bits(units),
                retries=len(retry),
                inputs=bits(np.stack(seq[-7:])),
            )
        )
    return seq, pairs


def buckets(x):
    a = np.asarray(x, np.float64).copy()
    need(np.isfinite(a).all(), "Nonfinite limb score")
    a[a == 0] = 0.0
    u = a.view(np.uint64)
    sign = np.uint64(SIGN)
    return (np.where((u & sign) != 0, ~u, u ^ sign) >> np.uint64(44)).astype(np.uint32)


def measure(seq, parity):
    states = [trace(a) for a in seq]
    z = {k: np.concatenate([s[k] for s in states], axis=1) for k in KEYS}
    z["scale"] = np.concatenate([s["scale"] for s in states])
    alarm = np.zeros_like(z["observed"])
    alarm[2:-2] = np.concatenate([s["peak"] for s in states], axis=1) & (
        z["score"] > PAD
    )
    cuts = np.full(17, PAD)
    r = candidates(z, alarm, cuts)
    t, p, j = r["idx"].T
    version = p // 12
    good = r["available"] & (j > 4) & np.isfinite(r["gain"])
    need(
        np.array_equal(good, r["branch"] == 1)
        and alarm[t, p, j].all()
        and alarm.sum() == len(t),
        "Invalid limb evidence",
    )
    counts = []
    hist = []
    for i, s in enumerate(states):
        group = version == i
        vals = r["gain"][group & good]
        b = np.bincount(r["branch"][group], minlength=4)
        need(
            not s["reject"] or not s["can"].any(), "Rejected window retained positions"
        )
        counts.append(
            (
                1,
                s["observed"][2:-2].sum(),
                s["can"].sum(),
                s["reject"],
                int(b.sum()),
                *b,
                (vals == 0).sum(),
            )
        )
        hist.append(buckets(vals))
        if parity:
            other = candidates(s, alarm[:, 12 * i : 12 * (i + 1)], cuts)
            index = r["idx"][group].copy()
            index[:, 1] %= 12
            need(
                np.array_equal(index, other["idx"])
                and all(
                    np.array_equal(r[k][group], other[k], equal_nan=True)
                    for k in ("candidate", "gain", "available", "branch", "ref")
                ),
                "Cross-window mismatch",
            )
    return np.asarray(counts, np.int64), hist


def video_run(video, clips, members, spec, weights):
    totals = np.zeros((22, len(COLS)), np.int64)
    blocks = [[] for _ in VERSIONS]
    records = []
    for i, (pair, summary) in enumerate(clips):
        sid = pair["sample_id"]
        raw = read_clip(DATA, *sid.split("-"), hashes=members)
        need(
            all(
                bits(getattr(raw, k)) == pair[k + "_sha256"]
                for k in ("pose", "ids", "ball")
            ),
            "Changed raw training clip " + sid,
        )
        xy = raw.pose[..., :2].astype(np.float64)
        obs = observed(xy)
        pop = population(xy, obs, COCO)
        need(
            obs.sum() == int(summary["observed"])
            and pop["H"].sum() == int(summary["centers_h"])
            and pop["E"].sum() == int(summary["centers_e"])
            and (pop["scale"] >= 5).sum() == int(summary["scale_at_least5"]),
            "WS-0 scope/scale mismatch " + sid,
        )
        seq, rows0 = make_inputs(xy, sid, pop, spec, weights)
        counts, hist = measure(seq, i == 0)
        totals += counts
        records.extend(rows0)
        for a, b in zip(blocks, hist, strict=True):
            a.append(b)
    bins = []
    freq = []
    ptr = [0]
    for parts in blocks:
        idx, n = np.unique(np.concatenate(parts), return_counts=True)
        bins.append(idx)
        freq.append(n)
        ptr.append(ptr[-1] + len(idx))
    folder = OUT / "videos"
    table(folder / f"{video}.csv", records)
    with (folder / f"{video}.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            ptr=ptr,
            bins=np.concatenate(bins),
            freq=np.concatenate(freq),
            counts=totals,
        )
    return len(clips), int(totals[:, 6].sum())


def reduce(videos, spec):
    hist = np.zeros(1 << 20, np.int64)
    counts = np.zeros((22, len(COLS)), np.int64)
    records = []
    files = {}
    for video, group in videos.items():
        prefix = OUT / "videos" / video
        csv = prefix.with_suffix(".csv")
        npz = prefix.with_suffix(".npz")
        need(
            [(r["sample_id"], int(r["draw"])) for r in rows(csv)]
            == [(r["sample_id"], i) for r, _ in group for i in (1, 2, 3)],
            "Wrong pair roster",
        )
        with np.load(npz, allow_pickle=False) as z:
            c, b, n, ptr = [z[k] for k in ("counts", "bins", "freq", "ptr")]
        need(
            (c[:, 0] == len(group)).all()
            and np.array_equal(c[:, 4], c[:, 5:9].sum(1))
            and (c[:, 4] <= c[:, 2]).all()
            and (c[:, 2] <= c[:, 1]).all()
            and (n > 0).all()
            and ptr[0] == 0
            and ptr[-1] == len(n) == len(b),
            "Invalid video totals",
        )
        counts += c
        for i, (condition, draw) in enumerate(VERSIONS):
            sl = slice(ptr[i], ptr[i + 1])
            need(
                n[sl].sum() == c[i, 6] and np.all(np.diff(b[sl].astype(np.int64)) > 0),
                "Histogram mismatch",
            )
            hist[b[sl]] += n[sl]
            records.append(
                dict(
                    video=video, condition=condition, draw=draw, **dict(zip(COLS, c[i]))
                )
            )
        for p in (csv, npz):
            files[str(p.relative_to(OUT))] = sha(p)
    need(
        int(counts[:, 0].sum()) == spec["inputs"]
        and counts[0, 1] == spec["training_counts"]["centers_h"],
        "Incomplete population",
    )
    table(OUT / "by_video.csv", records)
    table(
        OUT / "versions.csv",
        [
            dict(condition=cond, draw=d, **dict(zip(COLS, row)))
            for (cond, d), row in zip(VERSIONS, counts, strict=True)
        ],
    )
    index = np.flatnonzero(hist)
    with (OUT / "histogram.npz").open("xb") as stream:
        np.savez_compressed(stream, bins=index, freq=hist[index])
    with np.load(OUT / "histogram.npz", allow_pickle=False) as z:
        need(
            np.array_equal(z["bins"], index) and np.array_equal(z["freq"], hist[index]),
            "Histogram readback failed",
        )
    cdf = hist.cumsum()
    total = int(cdf[-1])
    need(total == counts[:, 6].sum() and total > 0, "Incomplete histogram")
    cuts = []
    for percent in LEVELS:
        rank = (total * percent + 99) // 100
        i = int(np.searchsorted(cdf, rank))
        edge = i << 44
        raw = edge ^ SIGN if edge & SIGN else (~edge & ((1 << 64) - 1))
        value = float(max(np.uint64(raw).view(np.float64), -np.finfo(np.float64).max))
        cuts.append(dict(quantile=percent / 100, rank=rank, bucket=i, cut=value))
    thresholds = sorted({0.0, *(x["cut"] for x in cuts), *(m * BASE for m in MULT)})
    grid = dict(
        thresholds=thresholds,
        quantiles=cuts,
        population=total,
        reference=BASE,
        multipliers=MULT,
        histogram_bits=20,
        method="ordered binary64 prefix lower edge, nearest rank",
        training_only=True,
        negative_diagnostic_only=True,
        G0="all available candidates, separate comparator",
        pad_threshold=PAD,
        selected=None,
        manifest_sha256=sha(OUT / "manifest.json"),
        histogram_sha256=sha(OUT / "histogram.npz"),
    )
    save(OUT / "grid.json", grid)
    for name in (
        "manifest.json",
        "by_video.csv",
        "versions.csv",
        "histogram.npz",
        "grid.json",
    ):
        files[name] = sha(OUT / name)
    save(
        OUT / "receipt.json",
        dict(
            verified=True,
            time=now(),
            clips=2720,
            versions=22,
            inputs=spec["inputs"],
            rejected=int(counts[:, 3].sum()),
            limb=total,
            isolated_windows_checked=31 * 22,
            files=files,
        ),
    )
    print(now(), "Training grid ready", total, cuts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--odd", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    start = time.monotonic()
    videos, members, weights, spec = inputs()
    if not args.odd:
        OUT.mkdir()
        (OUT / "videos").mkdir()
        save(OUT / "manifest.json", spec)
        child = subprocess.Popen(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--odd"]
        )
    else:
        need(
            read(OUT / "manifest.json")["sources"] == spec["sources"],
            "Worker source mismatch",
        )
    done = 0
    try:
        for i, (video, group) in enumerate(
            sorted(videos.items(), key=lambda v: -len(v[1]))
        ):
            if i % 2 == args.odd:
                n, limb = video_run(video, group, members, spec, weights)
                done += n
                print(
                    now(),
                    "worker",
                    int(args.odd),
                    "video",
                    video,
                    "clips",
                    n,
                    "limb",
                    limb,
                    "done",
                    done,
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        if not args.odd:
            need(child.wait() == 0, "Training worker failed")
            need(inputs()[3] == spec, "Source changed during training")
            reduce(videos, spec)
    finally:
        if not args.odd and child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    main()
