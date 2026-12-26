"""按完整分母确定秩，独立排序尾部并核对每个阈值、逐关节计数及留一结果。"""

from pathlib import Path
import numpy as np

from analyse import write
from extract import BASE, PIN, TRAIN, WINDOWS, run_path
from utils.experiment.volleyball_weak.statistics import _RECORD
from utils.experiment.volleyball_weak.verify import verify, rows
from utils.io import read, need, sha, save, now


def check_draw(counts, tail, item):
    bp = {
        "P99": 9900,
        "P99.5": 9950,
        "P99.8": 9980,
        "P99.9": 9990,
        "P99.95": 9995,
        "P99.99": 9999,
    }
    n = int(counts.sum())
    whole, rem = divmod((n - 1) * bp[item["level"]], 10000)
    rank = whole - (n - len(tail))
    need(
        0 <= rank < len(tail) - 1 and n == item["n"], "Tail does not cover target rank"
    )
    x, y = tail["D"][rank : rank + 2]
    cutoff = x + (y - x) * (rem / 10000)
    need(cutoff == item["threshold"], "Unmatched threshold")
    hits = np.bincount(tail["joint"][tail["D"] > cutoff], minlength=17)
    need(
        counts.tolist() == item["counts"] and hits.tolist() == item["exceed"],
        "Incorrect rates",
    )
    freq = hits / counts
    need(
        np.allclose(freq / freq.sum(), item["weights"], rtol=0, atol=1e-14),
        "Incorrect weights",
    )


def check_window(work, k, receipt):
    output = work / "analysis"
    clip_rows = rows(TRAIN / k / "clip_summary.csv")
    ext = receipt["source"]
    for suffix, key in [(".bin", "records"), (".idx", "locations")]:
        need(sha(work / (k + suffix)) == ext[key][k], "Cache changed")
    records = np.memmap(work / (k + ".bin"), mode="r", dtype=_RECORD)
    pos = np.memmap(work / (k + ".idx"), mode="r", dtype="<u2")
    loo = read(output / (k + ".json"))
    cutoff = next(r["threshold"] for r in loo["full"] if r["level"] == "P99.9")
    counts = {}
    hist = np.zeros(18, dtype=int)
    cursor = 0
    pool = []
    for row in clip_rows:
        v = int(row["sample_id"].split("-")[0])
        end = cursor + int(row["three_same"])
        a = records[cursor:end]
        idx = pos[cursor:end]
        counts.setdefault(v, np.zeros(17, dtype=np.int64))
        counts[v] += np.bincount(a["joint"], minlength=17)
        sizes = np.unique(idx[a["D"] > cutoff], return_counts=True)[1]
        hist += np.bincount(sizes, minlength=18)
        # 0.30 仅用于减少排序用内存，所有目标秩用全量分母，未覆盖时停止。
        mask = a["D"] > 0.30
        if mask.any():
            part = np.empty(
                mask.sum(), dtype=[("D", "<f8"), ("joint", "u1"), ("video", "u1")]
            )
            part["D"], part["joint"], part["video"] = a["D"][mask], a["joint"][mask], v
            pool.append(part)
        cursor = end
    need(cursor == len(records) == len(pos) and len(counts) == 31, "Partial records")
    data = np.concatenate(pool)
    data = data[np.argsort(data["D"])]
    all_counts = sum(counts.values())
    checks = 0
    for video in [None, *counts]:
        sub = data if video is None else data[data["video"] != video]
        denom = all_counts if video is None else all_counts - counts[video]
        group = (
            loo["full"]
            if video is None
            else [r for r in loo["leave_one_out"] if r["excluded"] == video]
        )
        need(
            len(group) == 6 and len({r["level"] for r in group}) == 6, "Missing levels"
        )
        for item in group:
            check_draw(denom, sub, item)
            checks += 1
    out = []
    for name, h in [("all", ext["whole_p999_hist"][k]), ("same", hist.tolist())]:
        n = sum(i * x for i, x in enumerate(h))
        ref = next(
            r
            for r in rows(output / "summary.csv")
            if r["window"] == k and r["level"] == "P99.9"
        )
        expected = (
            int(ref["above"])
            if name == "same"
            else next(
                int(r["above"])
                for r in rows(TRAIN / k / "deviation_tails.csv")
                if r["quantile"] == "P99.9"
            )
        )
        need(n == expected, "Incorrect co-occurrence totals")
        out.append(
            dict(
                window=k,
                subset=name,
                level="P99.9",
                centers=n,
                slot_frames=sum(h),
                all17_slot_frames=h[17],
                centers_in_all17_pct=1700 * h[17] / n,
                **{f"with_{j}_joints": h[j] for j in range(1, 18)},
            )
        )
    print(k, checks, "checks passed", flush=True)
    return out


def main(work):
    output = work / "analysis"
    receipt = read(output / "receipt.json")
    code = Path(__file__).parent
    need(
        verify(BASE)["receipt_sha256"] == PIN == receipt["source"]["source"]
        and receipt["source"]["extraction"] == sha(code / "extract.py")
        and receipt["code"] == sha(code / "analyse.py"),
        "Wrong run",
    )
    for filename, digest in receipt["outputs"].items():
        need(sha(output / filename) == digest, "Changed analysis artifact")
    hist = [r for k in WINDOWS for r in check_window(work, k, receipt)]
    dest = work / "checks"
    dest.mkdir()
    write(dest / "cooccurrence.csv", hist)
    save(
        dest / "verified.json",
        dict(
            at=now(),
            source=sha(output / "receipt.json"),
            script=sha(__file__),
            cooccurrence=sha(dest / "cooccurrence.csv"),
            windows=list(WINDOWS),
            full=18,
            leave_one_out=558,
            same_id_independently_checked=True,
            verified=True,
            selected_quantile=None,
        ),
    )


if __name__ == "__main__":
    main(run_path())
