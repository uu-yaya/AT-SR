"""仅在 WS-41 预测封存完整后，重建参考和人工扰动并计算各轮充分统计量。"""

import argparse
from collections import Counter, defaultdict
import csv
import multiprocessing as mp
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from utils.io import bits, now, sha, read, save, need, observed
from utils.readers.anatomy import COCO, torso_scales
import local_seal as batch

RATES = {
    "pad": dict(
        Cov=("decidable", "input"),
        Rec=("hits", "offsets"),
        Prec=("hits", "alarms"),
        UAR=("false_alarms", "background"),
    ),
    "coordinates": dict(
        NME_off=("sum_off", "offsets"),
        GFR=("filled", "missing"),
        NME_miss_own=("sum_miss", "evaluable"),
        UMR=("modified", "untouched"),
        native_coverage=("native_filled", "native"),
        artificial_missing_rate=("missing", "original"),
        accepted_offset_rate=("accepted_offsets", "offsets"),
    ),
    "paired_missing": dict(
        NME_miss_A=("sum_a", "common"),
        NME_miss_B=("sum_b", "common"),
        delta_NME_miss=("sum_delta", "common"),
    ),
}


def unpack(data, shape):
    return np.unpackbits(data, count=int(np.prod(shape))).reshape(shape).view(bool)


def truth(plan, c, y):
    obs = plan.observed
    miss = (
        plan.masks[batch.perturb.MASKS[c]]
        if c in batch.perturb.MASKS
        else np.zeros_like(obs)
    )
    off = np.zeros_like(obs)
    if c in batch.perturb.FACTORS:
        points = plan.offsets(batch.perturb.SPECIAL.get(c, "ws_p999"))
        off[points.index] = True
        scale = plan.scale[points.index[1]]
        need(
            off.sum() == plan.plan["N"]
            and np.all(scale >= 5)
            and not off[[0, 1, -2, -1]].any()
            and not (off[1:] & off[:-1]).any()
            and np.allclose(
                np.linalg.norm((y[points.index] - plan.xy[points.index]), axis=-1),
                batch.perturb.FACTORS[c] * scale,
                atol=1e-9,
                rtol=1e-12,
            ),
            "Invalid offset population or magnitude",
        )
    need(
        not (miss & off).any()
        and not ((miss | off) & ~obs).any()
        and np.array_equal(observed(y), obs & ~miss)
        and np.array_equal((y != plan.xy).any(-1), off | miss),
        "Missing and offset masks differ from input",
    )
    return miss, off


def pad_counts(obs, miss, off, can, alarm, reject):
    centers = (obs & ~miss)[2:-2]
    targets = off[2:-2]
    need(
        not (can & ~centers).any() and not (alarm & ~can).any(),
        "Invalid alarm coverage",
    )
    hits = int((alarm & targets).sum())
    return dict(
        clips=1,
        input=int(centers.sum()),
        decidable=int(can.sum()),
        offsets=int(targets.sum()),
        hits=hits,
        alarms=int(alarm.sum()),
        false_alarms=int(alarm.sum()) - hits,
        background=int((centers & ~targets).sum()),
        rejected=int(reject),
    )


def coordinates(x, y, obs, miss, off, scale, update, values):
    raw_valid = obs & ~miss
    native = ~obs & obs.any(axis=(0, 2))[None, :, None]
    need(
        np.isfinite(values).all() and not (update & ~(raw_valid | native | miss)).any(),
        "Unexpected write",
    )
    final = y.copy()
    final[update] = values
    delta = np.linalg.norm(final - x, axis=-1)
    positive = np.isfinite(scale) & (scale > 0)
    need(not off[:, ~positive].any() and np.isfinite(delta).all(), "Invalid reference")
    norm = delta / np.where(positive, scale, 1.0)[None, :, None]
    filled = miss & update
    good = filled & positive[None, :, None]
    untouched = obs & ~(miss | off)
    changed = delta > batch.SPEC["local_evaluation"]["tolerance_px"]
    need(not (untouched & changed & ~update).any(), "Unrecorded modification")
    row = dict(
        clips=1,
        original=int(obs.sum()),
        missing=int(miss.sum()),
        filled=int(filled.sum()),
        evaluable=int(good.sum()),
        sum_miss=float(norm[good].sum()),
        offsets=int(off.sum()),
        sum_off=float(norm[off].sum()),
        untouched=int(untouched.sum()),
        modified=int((untouched & changed).sum()),
        accepted_offsets=int((off & update).sum()),
        native=int(native.sum()),
        native_filled=int((native & update).sum()),
    )
    return row, np.where(good[miss], norm[miss], np.nan)


def paired(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    return dict(
        clips=1,
        common=int(valid.sum()),
        sum_a=float(a[valid].sum()),
        sum_b=float(b[valid].sum()),
        sum_delta=float((b[valid] - a[valid]).sum()),
    )


def clip(key):
    h, flags, writes, xyz = batch.load(key, SEAL["files"][key])
    x, ball = batch.source(key)
    need(bits(x) == h["source"] and bits(ball) == h["ball"], "Reference changed")
    scale = torso_scales(x, observed(x), COCO)[0]
    rows = {}
    i = j = k = 0
    for row, (c, d, plan, y) in zip(h["rows"], batch.prepared(key, x), strict=True):
        need(row[:3] == [c, d, bits(y)], "Version or input changed")
        names, methods, rejected = row[3:]
        mask, offset = truth(plan, c, y)
        raw = plan.observed & ~mask
        models = batch.SPEC["recognition"].get(c, [])
        need(
            methods == [m for m in models if m not in batch.repair.RAW],
            "Method roster changed",
        )
        expected = ["can", *("PAD-" + a for a in batch.repair.THRESHOLDS)]
        if c in batch.PC:
            expected.extend("w/o " + m for m in batch.SPEC["controls"]["components"])
        need(
            set(names) == set(expected) and len(names) == len(expected),
            "Detector roster changed",
        )
        alarms = {
            name: unpack(flags[i + u], batch.CENTER) for u, name in enumerate(names)
        }
        i += len(names)
        can = alarms.pop("can")
        need(not rejected or not can.any(), "Rejected input still decidable")
        for name, a in alarms.items():
            rows["pad", c, d, name] = pad_counts(
                plan.observed, mask, offset, can, a, rejected
            )
        errors = {}
        for name in models:
            update = np.zeros_like(raw)
            if name not in batch.repair.RAW:
                update = unpack(writes[j], batch.SHAPE)
                j += 1
                accepted = update & raw
                if name == "Miss-Only":
                    need(not accepted.any(), "Miss-only changed observations")
                else:
                    arm = batch.repair.ARMS.get(name, "W")
                    need(
                        not accepted[[0, 1, -2, -1]].any()
                        and not (accepted[2:-2] & ~alarms["PAD-" + arm]).any(),
                        "Write without alarm",
                    )
            stop = k + int(update.sum())
            row, errors[name] = coordinates(
                x, y, plan.observed, mask, offset, scale, update, xyz[k:stop]
            )
            k = stop
            rows["coordinates", c, d, name] = row
        if c in batch.perturb.MASKS:
            for case, a, b in batch.SPEC["comparisons"]:
                if case == c and a in errors and b in errors:
                    rows["paired_missing", c, d, a + " → " + b] = paired(
                        errors[a], errors[b]
                    )
    need(
        (i, j, k) == (len(flags), len(writes), len(xyz)) and len(rows) == 593,
        "Output not consumed exactly once",
    )
    return rows


def rates(kind, q):
    return {
        m: q[n] / q[d] if q[d] and (m != "Prec" or q["offsets"]) else None
        for m, (n, d) in RATES[kind].items()
    }


def stats(values):
    good = [v for v in values if v is not None]
    return dict(
        defined=len(good),
        mean=mean(good) if good else None,
        sd=stdev(good) if len(good) > 1 else None,
    )


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(totals, folder):
    grouped = defaultdict(list)
    tables = defaultdict(list)
    for (kind, c, d, m), q in totals.items():
        need(q["clips"] == len(batch.KEYS), "Incomplete method row")
        results = rates(kind, q)
        grouped[kind, c, m].append((d, results))
        tables[kind + "_rounds"].append(
            dict(condition=c, draw=d, method=m, **dict(q), **results)
        )
    for (kind, c, m), rounds in grouped.items():
        need(
            [d for d, _ in rounds] == ([0] if c == "C0" else [1, 2, 3]), "Missing draw"
        )
        row = dict(condition=c, method=m)
        for metric in RATES[kind]:
            row.update(
                {
                    metric + "_" + k: v
                    for k, v in stats([res[metric] for _, res in rounds]).items()
                }
            )
        tables[kind + "_summary"].append(row)
    need(len(grouped) == 207 and len(totals) == 593, "Unexpected groups")
    for name, rows in tables.items():
        table(folder / (name + ".csv"), rows)
    return {n: len(r) for n, r in tables.items()}


def run(authorized, workers):
    global SEAL
    batch.initialize(authorized)
    need(not batch.OUT.exists(), "Completed run exists")
    seal = batch.WORK / "seal.json"
    initial = sha(seal)
    code = sha(__file__)
    SEAL = read(seal)
    need(
        SEAL["identity"] == batch.IDENTITY
        and SEAL["versions"] == list(map(list, batch.VERSIONS))
        and set(SEAL["files"]) == set(batch.KEYS)
        and all(sha(batch.path(k)) == v for k, v in SEAL["files"].items()),
        "Bad seal",
    )
    print(now(), "Verified all sealed outputs", flush=True)
    totals = defaultdict(Counter)
    with mp.get_context("fork").Pool(workers) as pool:
        for i, rows in enumerate(pool.imap(clip, batch.KEYS, chunksize=2), 1):
            if i <= 2:
                need(rows == clip(batch.KEYS[i - 1]), "Serial replay differs")
            for key, counts in rows.items():
                totals[key].update(counts)
            if i % 100 == 0 or i == len(batch.KEYS):
                print(now(), i, flush=True)
    need(
        sha(seal) == initial
        and sha(__file__) == code
        and batch.check(authorized)[2] == batch.IDENTITY,
        "Score dependencies changed",
    )
    with TemporaryDirectory(dir=batch.OUT.parent) as tmp:
        stage = Path(tmp) / "pending"
        stage.mkdir()
        counts = summarize(totals, stage)
        save(stage / "seal.json", SEAL)
        save(
            stage / "receipt.json",
            dict(
                **batch.IDENTITY,
                completed=now(),
                seal=initial,
                score=code,
                clips=len(batch.KEYS),
                versions_per_clip=49,
                rows=counts,
                units="fraction, reference torso length",
                summary="pooled within draw, equal draws, sample sd",
                files={p.name: sha(p) for p in stage.iterdir()},
            ),
        )
        need(
            not batch.OUT.exists() and sha(stage / "seal.json") == initial,
            "Result collision or changed seal",
        )
        stage.rename(batch.OUT)
    print(now(), "Verified WS-41", counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--authorize-local-test", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    a = p.parse_args()
    run(a.authorize_local_test, a.workers)
