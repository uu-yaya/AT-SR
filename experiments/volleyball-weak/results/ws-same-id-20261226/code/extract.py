"""训练集独立诊断。先以 WS-0 的完整窗口计算 D，再选同编号的三帧。"""

from contextlib import ExitStack
import argparse
import re
import numpy as np
from utils.io import bits, need, now, save, sha, read
from utils.experiment.volleyball_weak.archive import DATA, EXPERIMENT
from utils.experiment.volleyball_weak.roster import register
from utils.experiment.volleyball_weak.native import read_clip, window
from utils.experiment.volleyball_weak.statistics import _measure, _GROUPS
from utils.experiment.volleyball_weak.verify import rows, verify

BASE = EXPERIMENT / "workdir/ws-verify-20261226"
TRAIN = BASE / "train"
PIN = "5cf7c4f0ca33b77f7d9d609ed10ef0aeb6d02e7e71051d0c7308bc6b4fe509d5"
WINDOWS = ("WS-41", "WS-20", "WS-20-inner")


def run_path():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    name = parser.parse_args().run
    need(re.fullmatch(r"ws-same-id-[A-Za-z0-9_-]+", name), "Unexpected run")
    p = EXPERIMENT / "workdir" / name
    need(p.resolve() == p, "Unexpected workdir alias")
    return p


def crosscheck(clip, data):
    """独立推导中心位置和三帧掩码。尺度仍在原窗口算，ID 只过滤统计分子和分母。"""
    xy = clip.pose[..., :2].astype(np.float64)
    seen = (xy != 0).any(axis=-1)
    core = seen[..., [5, 6, 11, 12]].all(axis=-1)
    spine = (xy[:, :, 5] + xy[:, :, 6] - xy[:, :, 11] - xy[:, :, 12]) / 2
    dist = np.hypot(spine[..., 0], spine[..., 1])
    scale = np.zeros(12)
    for m in range(12):
        v = dist[core[:, m] & (dist[:, m] > 0), m]
        if len(v):
            scale[m] = np.median(v)
    valid = seen[1:-1] & seen[:-2] & seen[2:] & (scale[None, :, None] > 0)
    valid[[0, -1]] = False
    t, m, j = np.nonzero(valid)
    t += 1
    triple = clip.ids[t[:, None] + np.arange(-1, 2), m[:, None]]
    certain = ~np.lib.stride_tricks.sliding_window_view(clip.ambiguous, 3).any(axis=1)[
        t - 1
    ]
    same = certain & (triple >= 0).all(1) & (triple.min(1) == triple.max(1))
    delta = xy[t, m, j] - (xy[t - 1, m, j] + xy[t + 1, m, j]) / 2
    d = np.hypot(delta[:, 0], delta[:, 1]) / scale[m]
    need(
        np.array_equal(j, data["joint"])
        and np.allclose(d, data["D"], rtol=1e-12, atol=1e-12)
        and np.array_equal(same, data["group"] == _GROUPS.index("same")),
        "Independent center mismatch",
    )
    return t * 12 + m


def same_only(clip, expected, global_cutoff):
    counts, _, data = _measure(clip.pose, clip.ids, clip.ambiguous)
    need(
        all(n == int(expected[k]) for k, n in counts.items()),
        "Changed per-clip population",
    )
    keep = data["group"] == _GROUPS.index("same")
    need(int(keep.sum()) == counts["three_same"], "Incorrect ID filter")
    indices = crosscheck(clip, data)
    hits = indices[data["D"] > global_cutoff]
    sizes = np.unique(hits, return_counts=True)[1]
    return data[keep], indices[keep].astype("<u2"), np.bincount(sizes, minlength=18)


def extract(out):
    digest = sha(__file__)
    need(verify(BASE)["receipt_sha256"] == PIN, "Changed WS-0 evidence")
    groups, members = register(BASE / "import")
    train = groups["train"]
    pairs = rows(TRAIN / "pairing.csv")
    refs = {k: rows(TRAIN / k / "clip_summary.csv") for k in WINDOWS}
    cutoffs = {
        k: next(
            r["threshold_D"]
            for r in read(TRAIN / k / "summary.json")["tail_quantiles"]
            if r["quantile"] == "P99.9"
        )
        for k in WINDOWS
    }
    histograms = {k: np.zeros(18, dtype=np.int64) for k in WINDOWS}
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        targets = {
            k: stack.enter_context((out / f"{k}.bin").open("xb")) for k in WINDOWS
        }
        locations = {
            k: stack.enter_context((out / f"{k}.idx").open("xb")) for k in WINDOWS
        }
        for i, (key, pair) in enumerate(zip(train, pairs, strict=True)):
            need(key == pair["sample_id"], "Not training pair")
            raw = read_clip(DATA, *key.split("-"), hashes=members)
            for field in ("pose", "ids", "ball"):
                need(
                    bits(getattr(raw, field)) == pair[field + "_sha256"],
                    f"{key}: {field} changed",
                )
            for k, clip in zip(
                WINDOWS, (raw, window(raw), window(raw, reassign=True)), strict=True
            ):
                ref = refs[k][i]
                need(ref["sample_id"] == key, "Window order changed")
                data, positions, hist = same_only(clip, ref, cutoffs[k])
                data.tofile(targets[k])
                positions.tofile(locations[k])
                histograms[k] += hist
            if (i + 1) % 400 == 0:
                print(i + 1, "of", len(train))
    need(
        sha(__file__) == digest and verify(BASE)["receipt_sha256"] == PIN,
        "Sources changed",
    )
    receipt = dict(
        split="train",
        clips=len(train),
        source=PIN,
        extraction=digest,
        created=now(),
        whole_p999_hist={k: h.tolist() for k, h in histograms.items()},
        locations={k: sha(out / f"{k}.idx") for k in WINDOWS},
        records={k: sha(out / f"{k}.bin") for k in WINDOWS},
    )
    save(out / "extraction.json", receipt)
    print(receipt)


if __name__ == "__main__":
    extract(run_path())
