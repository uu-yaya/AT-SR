"""验证集无标签回放。只写新目录，回执最后生成，不进入训练或正式预测。"""

import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import numpy as np

from mpgcn.dataset.atsr_feeders.nba import build_features
from utils.io import bits, need, now, read, save, sha
from . import c14
from .repair import repair, THRESHOLDS

WORK = Path("experiments/nba/workdir")
NATIVE = WORK / "nba-ofmr-rmfm-20261226/native"
PAD = WORK / "nba-pad-validation-20261226"
ROSTER = WORK / "nba-0.2-0.3-20261226/split/validation_clips.csv"
SELECTION = WORK / "nba-pad-selection-20261226/decision.json"
B = WORK / "nba-visibility-selection-20261226/decision.json"


def rows(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(*arrays):
    d = hashlib.sha256()
    for a in arrays:
        d.update(np.ascontiguousarray(a).view("u1"))
    return d.hexdigest()


def sources():
    data = read(NATIVE / "receipt.json")
    need(
        data["status"] == "verified"
        and data["split"] == "validation"
        and not data["official_test"]
        and not data["activity_labels"]
        and sha(NATIVE / "index.csv") == data["index_sha256"],
        "Unverified input",
    )
    for p in [
        ROSTER,
        PAD / "protocol.json",
        PAD / "inputs/receipt.json",
        PAD / "inputs/public.csv",
    ]:
        need(
            sha(p) == data["source_sha256"][str(p)], f"Changed validation reference {p}"
        )
    spec = read(PAD / "protocol.json")
    need(
        spec["version"] == c14.VERSION
        and tuple(spec["seeds"]) == c14.SEEDS
        and spec["split"] == "validation"
        and read(SELECTION)["threshold"] == THRESHOLDS["N"]
        and read(B)["arm"] == "B",
        "Prior decision mismatch",
    )
    roster = rows(ROSTER)
    native = rows(NATIVE / "index.csv")
    need(
        len(roster) == len(native) == len({r["sample_id"] for r in roster}) == 1528
        and len({r["video_id"] for r in roster}) == 30
        and all(
            n["sample_id"] == r["sample_id"] and int(n["index"]) == i
            for i, (n, r) in enumerate(zip(native, roster, strict=True))
        ),
        "Invalid validation roster",
    )
    files = [
        NATIVE / "receipt.json",
        NATIVE / "index.csv",
        ROSTER,
        PAD / "protocol.json",
        B,
        SELECTION,
        WORK / "nba-scg-selection-20261226/decision.json",
        WORK / "nba-itrc-selection-20261226/decision.json",
        Path("utils/experiment/inputs/whole_window.py"),
        Path("utils/experiment/inputs/streams.py"),
        Path("utils/experiment/sor_evidence.py"),
        Path("models/mpgcn/dataset/utils.py"),
        *(Path("models/mpgcn/dataset/atsr_feeders").glob("nba*.py")),
        *(
            Path("atsr") / k
            for k in ["pipeline.py", "resources/volleyball/atsr_1.0.0.yaml"]
        ),
        *(f for k in ("pad", "sor", "ofmr") for f in Path("atsr", k).glob("*.py")),
        *(
            Path("utils/experiment/nba") / k
            for k in ("c14.py", "repair.py", "verify_c14.py")
        ),
    ]
    return native, {str(p): sha(p) for p in sorted(files)}


def load_native(row):
    i = int(row["index"])
    path = NATIVE / f"{i:04d}.npz"
    old = PAD / f"inputs/public/{i:04d}.npy"
    need(
        sha(path) == row["sha256"] and sha(old) == row["public_sha256"],
        "Changed validation data",
    )
    xy = np.load(old, allow_pickle=False, mmap_mode="r")[0].copy()
    with np.load(path, allow_pickle=False) as f:
        v, obj = f["visible"], f["objects"]
    for name, a in (("xy", xy), ("visible", v), ("objects", obj)):
        need(bits(a) == row[name + "_sha256"], "Native input mismatch")
        a.flags.writeable = False
    return xy, v, obj


def check_one(row):
    x, v, obj = load_native(row)
    sample = row["sample_id"]
    observed = (x != 0).any(-1)
    results = []
    clean = None
    for draw in (1, 2, 3):
        y, w, mask, manifest = c14.prepare(
            x, v, split="validation", sample_id=sample, draw=draw
        )
        y.flags.writeable = w.flags.writeable = False
        rec = repair(y, w)
        after, vis, rem = rec["coordinates"], rec["visible"], rec["M_remain"]
        pre = build_features(after, vis, obj)
        post = build_features(after, vis, obj, rem)
        for a in (after, vis, rem, pre, post):
            a.flags.writeable = False
        frozen = digest(after, vis, rem, pre, post)
        # 至此上游处理完毕。清单和原参照仅用于后续核验。
        need(
            manifest["split"] == "validation"
            and manifest["draw"] == draw
            and (manifest["video"], manifest["anchor"])
            == (sample.split("-")[0], int(sample.split("-")[1])),
            "C14 assignment mismatch",
        )
        c14.verify_mask(x, mask, manifest)
        need(
            not np.any(y[mask])
            and not np.any(w[mask])
            and np.array_equal(y[~mask], x[~mask])
            and np.array_equal(w[~mask], v[~mask]),
            "XYV mismatch",
        )
        need(
            np.array_equal(rec["occupied"], observed.any((0, 2)))
            and np.array_equal(rec["observed"], observed & ~mask),
            "Unexpected occupancy",
        )
        missing_track = ~rec["observed"].any(0) & rec["occupied"][:, None]
        need(
            np.array_equal(rem, np.broadcast_to(missing_track, rem.shape))
            and not (mask & ~rem).any()
            and not after[rem].any()
            and not vis[rem].any(),
            "Unresolved mask mismatch",
        )
        held = mask[tuple(rec["idx"][:, 1:].T)]
        need(
            held.sum() == mask.sum()
            and not rec["written"][held].any()
            and (rec["left"][held] == -1).all()
            and (rec["right"][held] == -1).all(),
            "Endpoint mismatch",
        )
        need(
            not mask.any()
            or (
                rec["reject"] == 1
                and not rec["alarm"].any()
                and not rec["accepted"].any()
            ),
            "Incomplete PAD rejection",
        )
        if clean is None:
            clean = build_features(x, v, obj)
        result = c14.counts(x, obj, mask, rem, clean, pre, post)
        need(frozen == digest(after, vis, rem, pre, post), "Scoring modified features")
        meta = dict(
            sample_id=sample,
            draw=draw,
            observed=int(observed.sum()),
            added=int(mask.sum()),
            native=int((rem & ~mask).sum()),
            remaining=int(rem.sum()),
            retries=manifest["retries"],
            rejected=rec["reject"],
            filled=int(rec["written"].sum()),
            observable=digest(y, w, obj),
            sealed=frozen,
        )
        results.append((meta, manifest, result))
    return results


def run(output, workers):
    native, hashes = sources()
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        dataset="NBA",
        split="validation",
        mode="Verify",
        created=now(),
        seeds=c14.SEEDS,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256=hashes,
        training=False,
        official_test=False,
        activity_labels=False,
        formal=False,
        python=platform.python_version(),
        numpy=np.__version__,
        workers=workers,
        frames=72,
        threshold=THRESHOLDS["N"],
        groups=[g[0] for g in c14.GROUPS],
        columns=c14.COLUMNS,
    )
    save(output / "protocol.json", protocol)
    values = np.empty((len(native), 3, len(c14.GROUPS), len(c14.COLUMNS)))
    records = []
    with (
        (output / "attempts.jsonl").open("x") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for i, pack in enumerate(pool.map(check_one, native, chunksize=4)):
            for k, (r, m, a) in enumerate(pack):
                need(
                    r["sample_id"] == native[i]["sample_id"] and r["draw"] == k + 1,
                    "C14 order",
                )
                records.append(r)
                values[i, k] = a
                print(json.dumps(m, ensure_ascii=False, separators=(",", ":")), file=f)
            if i % 200 == 0:
                print(now(), i + 1, flush=True)
    with (output / "windows.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    np.save(output / "components.npy", values, allow_pickle=False)
    totals = values.sum((0, 1))
    need(
        len(records) == 4584
        and np.isfinite(values).all()
        and (values >= 0).all()
        and (values[..., 2] <= values[..., 1]).all()
        and (values[..., 3] <= values[..., 1]).all()
        and (values[..., 1] <= values[..., 0]).all(),
        "Invalid C14 counts",
    )
    need(sources()[1] == hashes, "Sources changed during validation")
    aggregate = {
        k: sum(r[k] for r in records)
        for k in (
            "observed",
            "added",
            "native",
            "remaining",
            "retries",
            "rejected",
            "filled",
        )
    }
    aggregate.update(dict(zip(c14.COLUMNS[:4], map(int, totals[:, :4].sum(0)))))
    details = []
    for k, block in enumerate(values.sum(0), 1):
        stats = c14.summarize(block)
        need(
            all(
                stats[name]["eligible"] > 0 for name in ("J_relative_xy", "B_vector_xy")
            ),
            "Missing primary H9 support",
        )
        details.append(dict(draw=k, counts=c14.summarize(block)))
    save(
        output / "receipt.json",
        dict(
            status="verified",
            finished=now(),
            windows=len(records),
            totals=aggregate,
            by_draw=details,
            files={p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()},
        ),
    )
    print(now(), aggregate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    run(args.output, args.workers)
