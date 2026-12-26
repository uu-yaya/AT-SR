"""在全部公开输入封存完成后关联偏移位置。按点汇集、按轮等权，原输入只统计一次。"""

from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path
import numpy as np

from utils.io import read, save, need, bits, sha, verify_files, observed, now
from utils.readers.anatomy import COCO
from utils.experiment.volleyball_weak.roster import roster
from utils.experiment.inputs.population import population, offset_plan
from ws_trace import rows, table
from ws_validation import ROOT, SAMPLING, VERSIONS, paths, verify_protocol

METRICS = ("cov", "rec", "prec", "uar")
KEYS = ("domain", "included", "targets", "tp", "alarms", "undecidable", "nonpeak")


def counts(values):
    d, c, n, t, a, u, b = map(int, values)
    fp = a - t
    need(
        0 <= t <= n <= d
        and 0 <= t <= a <= c <= d
        and 0 <= fp <= d - n
        and u + b <= n - t,
        "Inconsistent confusion counts",
    )
    return dict(
        zip(KEYS, map(int, values)),
        fp=fp,
        fn=n - t,
        low_peak=n - t - u - b,
        cov=c / d if d else None,
        rec=t / n if n else None,
        prec=t / a if n and a else None,
        uar=fp / (d - n) if d > n else None,
    )


def summarize(data, keys):
    groups = defaultdict(list)
    for r in data:
        groups[tuple(r[k] for k in keys)].append(r)
    for k, rr in groups.items():
        result = dict(zip(keys, k), draws=len(rr))
        need(
            [x["draw"] for x in rr]
            == ([0] if result["condition"] == "C0" else [1, 2, 3]),
            "Wrong draw set",
        )
        for name in METRICS:
            vals = [x[name] for x in rr if x[name] is not None]
            result[name] = mean(vals) if vals else None
            result[name + "_sd"] = stdev(vals) if len(vals) > 1 else None
            result[name + "_n"] = len(vals)
        yield result


def check_match(xy, data, pairs):
    raw = xy[0]
    obs = observed(raw)
    pop = population(raw, obs, COCO)
    n = offset_plan(pop["H"], pop["E"])["N"]
    truth = data["truth"]
    need(
        not truth[0].any()
        and np.array_equal(data["domain"], obs[2:-2])
        and np.array_equal(pop["scale"], data["scale"], equal_nan=True),
        "Invalid domain",
    )
    for i, (s, c, r) in enumerate(VERSIONS[1:], 1):
        if c == "C4":
            continue
        pair = pairs[s, r]
        eligible = pop["E"] & ~(data[f"rand{r}"] | data[f"part{r}"])
        pts = data[f"{s}_{r}_points"]
        unit = data[f"{s}_{r}_unit"]
        m, j, t = pts.T
        mask = truth[i]
        need(
            n == int(pair["planned"]) == len(pts) == int(pair["actual"]) == mask.sum()
            and bits(eligible) == pair["pool_sha256"]
            and int(eligible.sum()) == int(pair["pool"])
            and bits(pts) == pair["points_sha256"]
            and bits(unit) == pair["directions_sha256"]
            and np.array_equal(mask, truth[i + 1])
            and mask[t - 2, m, j].all()
            and eligible[t, m, j].all()
            and not (mask[1:] & mask[:-1]).any(),
            "Mismatched offsets",
        )
        for factor in (1, 2):
            out = xy[i + factor - 1]
            delta = out[t, m, j] - raw[t, m, j]
            expected = factor * pop["scale"][m, None] * unit
            need(
                np.array_equal(out[t, m, j], raw[t, m, j] + expected)
                and np.count_nonzero((out != raw).any(-1)) == n
                and np.allclose(
                    np.linalg.norm(delta, axis=-1),
                    factor * pop["scale"][m],
                    rtol=1e-12,
                    atol=1e-12,
                )
                and np.array_equal(observed(out), obs),
                "Invalid displacement",
            )
    return truth


def tally(z, domain, target):
    can, peak = z["can"], z["peak"]
    need(
        can.shape == target.shape == (19, 37, 12, 17)
        and not (can & ~domain).any()
        and not (target & ~domain).any()
        and not (peak & ~can).any(),
        "Out-of-domain flags",
    )
    packed = z["alarm_bits"]
    need(
        packed.shape == (27, 19, 944) and not (packed[:, :, -1] & 240).any(),
        "Nonzero padding or bad shape",
    )
    alarms = np.unpackbits(packed, axis=-1, bitorder="little", count=7548).reshape(
        27, 19, 37, 12, 17
    )
    a, v, t, m, j = np.nonzero(alarms)
    need(peak[v, t, m, j].all(), "Alarm outside eligible peaks")
    key = (a * 19 + v) * 17 + j

    def by_joint(index):
        return np.bincount(index, minlength=27 * 19 * 17).reshape(27, 19, 17)

    stats = np.empty((27, 19, 17, len(KEYS)), dtype=np.int64)
    stats[..., 0] = domain.sum(axis=(0, 1))
    stats[..., 1] = can.sum(axis=(1, 2))
    stats[..., 2] = target.sum(axis=(1, 2))
    stats[..., 3] = by_joint(key[target[v, t, m, j]])
    stats[..., 4] = by_joint(key)
    stats[..., 5] = (target & ~can).sum(axis=(1, 2))
    stats[..., 6] = (target & can & ~peak).sum(axis=(1, 2))
    return stats


def validate(work):
    cfg = verify_protocol(work)
    seal = read(work / "seal.json")
    inputs = read(work / "inputs.json")
    need(
        seal["input_sha256"] == sha(work / "inputs.json")
        and seal["sealed_sha256"] == sha(work / "sealed.csv")
        and seal["protocol_sha256"] == sha(work / "protocol.json")
        and not seal["private_read"]
        and seal["predict_sha256"] == sha(Path(__file__).with_name("predict.py")),
        "Invalid prediction seal",
    )
    verify_files(work, inputs["files"])
    verify_files(ROOT, inputs["sources"])
    private, public, sealed, pairs = [
        rows(work / (k + ".csv")) for k in ("private", "public", "sealed", "pairs")
    ]
    need(
        [r["sample_id"] for r in private] == roster()["validation"]
        and len(pairs) == 9 * cfg["clips"],
        "Wrong split",
    )
    lookup = {(r["sample_id"], r["sampling"], int(r["draw"])): r for r in pairs}
    need(len(lookup) == len(pairs), "Duplicate pair")
    videos = {}
    for i, (a, b, c) in enumerate(zip(private, public, sealed, strict=True)):
        sid = a["sample_id"]
        video = sid.split("-")[0]
        need(a["index"] == b["index"] == c["index"] == str(i), "Unmatched clip index")
        private_file = work / "truth" / f"{i:04d}.npz"
        public_file = work / "public" / f"{i:04d}.npy"
        sealed_file = work / "sealed" / f"{i:04d}.npz"
        need(
            all(
                sha(p) == item["sha256"]
                for p, item in zip(
                    (private_file, public_file, sealed_file), (a, b, c), strict=True
                )
            ),
            "Changed input or prediction",
        )
        xy = np.load(public_file, allow_pickle=False)
        need(a["xy_sha256"] == bits(xy[0]), "Input source mismatch")
        with (
            np.load(private_file, allow_pickle=False) as data,
            np.load(sealed_file, allow_pickle=False) as z,
        ):
            target = check_match(
                xy,
                data,
                {(s, d): lookup[sid, s, d] for s in SAMPLING for d in (1, 2, 3)},
            )
            stats = tally(z, data["domain"], target)
        if video not in videos:
            videos[video] = np.zeros_like(stats)
        videos[video] += stats
        if i % 150 == 0 or i == len(private) - 1:
            print(now(), i + 1, flush=True)
    need(len(videos) == cfg["videos"], "Missing validation video")
    return cfg, videos, pairs


def aggregate(cfg, videos):
    overall = sum(videos.values())
    draws, by_joint, by_video = [], [], []
    for a, arm in enumerate(cfg["arms"]):
        for v, (s, c, d) in enumerate(VERSIONS):
            key = dict(
                sampling=s,
                condition=c,
                draw=d,
                method=arm["method"],
                alpha=arm["alpha"],
            )
            draws.append(dict(**key, **counts(overall[a, v].sum(0))))
            for j, name in enumerate(COCO):
                by_joint.append(dict(**key, joint=name, **counts(overall[a, v, j])))
            for vid, x in videos.items():
                by_video.append(dict(**key, video=vid, **counts(x[a, v].sum(0))))
    return draws, by_joint, by_video


def differences(draws):
    by_key = {
        (r["sampling"], r["condition"], r["draw"], r["alpha"]): r
        for r in draws
        if r["method"] == "G"
    }
    for r in draws:
        if r["method"] != "J":
            continue
        key = dict(
            sampling=r["sampling"],
            condition=r["condition"],
            draw=r["draw"],
            alpha=r["alpha"],
        )
        g = by_key[tuple(key.values())]
        need(
            r["targets"] == g["targets"] and r["domain"] == g["domain"],
            "Different populations",
        )
        yield dict(
            **key,
            **{
                k: (r[k] - g[k] if r[k] is not None and g[k] is not None else None)
                for k in METRICS
            },
        )


def score(work, out):
    cfg, videos, pairs = validate(work)
    draws, joints, vids = aggregate(cfg, videos)
    out.mkdir(parents=True)
    keys = ["sampling", "condition", "method", "alpha"]
    for name, data in (
        ("rounds", draws),
        ("joint_rounds", joints),
        ("videos", vids),
        ("summary", list(summarize(draws, keys))),
        ("joints", list(summarize(joints, keys + ["joint"]))),
        (
            "J_minus_G",
            list(summarize(differences(draws), ["sampling", "condition", "alpha"])),
        ),
    ):
        table(out / (name + ".csv"), data)
    save(
        out / "scored.json",
        dict(
            time=now(),
            version=sha(__file__),
            seal=sha(work / "seal.json"),
            paired=len(pairs),
            positions=sum(int(r["actual"]) for r in pairs),
            retries=sum(int(r["direction_retries"]) for r in pairs),
            hashes={p.name: sha(p) for p in out.glob("*.csv")},
        ),
    )


if __name__ == "__main__":
    score(*paths())
