"""整批封存后只读共同 20 帧输出。逐段核对后按视频、轮次和方法汇总。"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import groupby
from math import fsum, isclose, isfinite
from statistics import stdev
import platform

import numpy as np
from utils.io import bits, need, now, observed, read, save, sha, verify_files
from utils.readers.anatomy import COCO, torso_scales
import common_seal as batch


def proof():
    folder = batch.WORK
    seal = read(folder / "seal.json")
    cfg = batch.protocol()
    names, _ = batch.roster()
    need(
        seal["split"] == "test"
        and seal["freeze"] == batch.PIN
        and not any(seal[k] for k in ("training", "recognition", "labels"))
        and seal["code"] == sha(batch.__file__)
        and seal["common20"] == cfg
        and seal["index_sha256"] == sha(folder / "index.csv"),
        "Unverified common-window run",
    )
    with (folder / "index.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    need(
        [r["sample_id"] for r in rows] == names and len(names) == seal["clips"] == 1337,
        "Missing or repeated test IDs",
    )
    return rows


def unpack(z, source):
    """从稀疏坐标表重建输入和各方法输出，逐一核对封存时留下的 SHA-256。"""
    data = {
        k.removeprefix(source + "_"): z[k]
        for k in z.files
        if k.startswith(source + "_")
    }
    clean = data["xy"]
    obs = observed(clean)
    active = obs.any((0, 2))[None, :, None]
    scale = torso_scales(clean, obs, COCO)[0]
    masks = (
        np.unpackbits(data["masks"], axis=1).reshape(-1, 2, *batch.SHAPE).astype(bool)
    )
    flags = (
        np.unpackbits(data["flags"], axis=1).reshape(-1, 4, *batch.SHAPE).astype(bool)
    )
    methods = batch.methods(source)
    ptr = data["ptr"]
    n = 22 * len(methods)
    need(
        len(ptr) == n + 1
        and len(masks) == 22
        and len(flags) == len(data["reject"]) == n
        and len(data["hashes"]) == 22 + n
        and ptr[0] == 0
        and ptr[-1] == len(data["values"]) == len(data["pos"]),
        "Wrong lengths",
    )
    group = z["identity"] if source == "WS-20" else None
    hashes = iter(data["hashes"])
    base = 0
    # 每轮的 1L/2L 偏移必须复用点和方向。C5–C7 叠加同轮缺失。
    for k in (1, 8, 15):
        rand, part, offset = masks[k, 0], masks[k + 1, 0], masks[k + 2, 1]
        need(
            not masks[k : k + 2, 1].any()
            and not masks[k + 2 : k + 4, 0].any()
            and np.array_equal(masks[k + 4 : k + 7, 0], np.stack([rand, part, rand]))
            and (masks[k + 2 : k + 7, 1] == offset).all()
            and not (offset & (rand | part)).any(),
            "Unpaired masks",
        )
    need(not masks[0].any(), "C0 perturbed")
    expected_count = (int((obs[2:-2] & (scale[None, :, None] >= 5)).sum()) + 10) // 20
    for i, (condition, draw) in enumerate(batch.VERSIONS):
        miss, off = masks[i]
        raw = clean.copy()
        raw[miss] = 0
        end = base + int(off.sum())
        raw[off] = data["off"][base:end]
        base = end
        need(
            bits(raw) == next(hashes).decode() and not ((miss | off) & ~obs).any(),
            "Broken input or native target",
        )
        if condition in {"C3", "C4", "C5", "C6", "C7"}:
            t, p, j = np.nonzero(off)
            factor = 1 if condition in ("C3", "C7") else 2
            delta = (raw[t, p, j] - clean[t, p, j]) / factor
            need(
                len(t) == expected_count
                and not off[[0, 1, 18, 19]].any()
                and not (off[:-1] & off[1:]).any()
                and (scale[p] >= 5).all()
                and np.allclose(
                    np.linalg.norm(delta, axis=1), scale[p], atol=1e-10, rtol=0
                ),
                "Wrong offset plan",
            )
            if condition == "C3":
                previous = delta
            else:
                need(
                    np.allclose(delta, previous, atol=1e-10, rtol=0),
                    "Direction mismatch",
                )
        incoming = obs & ~miss
        explicit = ~incoming & active
        valid = np.broadcast_to(active & incoming.any(0)[None, :, :], obs.shape)
        scope = valid & miss & (np.isfinite(scale) & (scale > 0))[None, :, None]
        denominator = (
            int(miss.sum()),
            int((miss & valid).sum()),
            int(scope.sum()),
            int(off.sum()),
            int(obs.sum() - miss.sum() - off.sum()),
        )
        for h, method in enumerate(methods):
            ix = i * len(methods) + h
            sl = slice(ptr[ix], ptr[ix + 1])
            final = clean.copy()
            final.reshape(-1, 2)[data["pos"][sl]] = data["values"][sl]
            post, alarm, accepted, remaining = flags[ix]
            need(
                bits(final) == next(hashes).decode()
                and np.array_equal(post, valid)
                and np.array_equal(remaining, explicit & ~valid)
                and not (accepted & ~alarm).any()
                and not (alarm & ~incoming).any(),
                "Changed prediction or missing denominator",
            )
            state = dict(
                coordinates=final,
                observed=incoming,
                explicit_missing=explicit,
                post_valid=post,
                alarm=alarm,
                accepted=accepted,
                reject=data["reject"][ix],
            )
            row = batch.paired.score(clean, miss, off, scale, state, group)
            need(
                tuple(
                    row[k]
                    for k in (
                        "artificial",
                        "filled",
                        "evaluable",
                        "targets",
                        "background",
                    )
                )
                == denominator,
                "Wrong evaluation population",
            )
            if method == "Miss-Only":
                need(
                    not alarm.any()
                    and not row["modified"]
                    and isclose(
                        row["sum_off"],
                        row["targets"] * (1 if condition in ("C3", "C7") else 2),
                        abs_tol=1e-10,
                    ),
                    "Unexpected missing-only path",
                )
            if h % 2 == 1:
                naive_alarm = alarm
            elif h:
                need(np.array_equal(naive_alarm, alarm), "Mismatched PAD")
            yield (source, condition, draw, method), row
    need(base == len(data["off"]), "Unused offset records")


def clip(entry):
    sid = entry["sample_id"]
    path = batch.WORK / (sid + ".npz")
    need(
        path.resolve() == path and sha(path) == entry["sha256"],
        "Corrupt sealed predictions",
    )
    with np.load(path, allow_pickle=False) as z:
        entries = {
            key: row for source in batch.SOURCES for key, row in unpack(z, source)
        }
    need(len(entries) == 176, "Missing method")
    return sid.split("-")[0], entries


def totals(rows):
    return {
        k: (
            sum(r[k] for r in rows)
            if isinstance(value, int)
            else fsum(r[k] for r in rows)
        )
        for k, value in rows[0].items()
    }


def ratio(a, b):
    return a / b if b else None


def rates(r):
    out = dict(
        NME_off=ratio(r["sum_off"], r["targets"]),
        NME_miss=ratio(r["sum_miss"], r["evaluable"]),
        GFR=ratio(r["filled"], r["artificial"]),
        UMR=ratio(r["modified"], r["background"]),
        native_coverage=ratio(r["native_filled"], r["native"]),
    )
    for key in ("same", "changed", "unclear"):
        out[key + "_NME_off"] = ratio(r.get(key + "_sum_off"), r.get(key + "_targets"))
    return out


def round_stats(rows):
    quantities = rows[0].keys()
    out = dict()
    for k in quantities:
        values = [r[k] for r in rows if r[k] is not None]
        out[k + "_n"] = len(values)
        out[k] = fsum(values) / len(values) if values else None
        out[k + "_sd"] = stdev(values) if len(values) > 1 else None
    return out


def summarize(videos):
    rounds = []
    by_method = defaultdict(dict)
    for key in videos[0]:
        source, c, d, method = key
        row = totals([v[key] for v in videos])
        scores = rates(row)
        by_method[source, c, method][d] = scores
        rounds.append(
            dict(source=source, condition=c, draw=d, method=method, **row, **scores)
        )
    means = []
    contrasts = []
    for (source, c, method), series in by_method.items():
        need(set(series) == ({0} if c == "C0" else {1, 2, 3}), "Wrong draw coverage")
        means.append(
            dict(
                source=source,
                condition=c,
                method=method,
                **round_stats(list(series.values())),
            )
        )
        if not method.startswith("AT-SR"):
            continue
        refs = ["Miss-Only", "Naive-Rep-" + method[-1]]
        if method == "AT-SR-R":
            refs.append("AT-SR-V")
        for prior in refs:
            delta = []
            for draw, b in series.items():
                a = by_method[source, c, prior][draw]
                need(all((a[k] is None) == (b[k] is None) for k in b), "Unpaired means")
                delta.append({k: None if b[k] is None else b[k] - a[k] for k in b})
            contrasts.append(
                dict(
                    source=source, condition=c, A=prior, B=method, **round_stats(delta)
                )
            )
    return rounds, means, contrasts


def save_table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    need(
        all(
            not isinstance(x, float) or isfinite(x)
            for row in rows
            for x in row.values()
        ),
        "Nonfinite summary",
    )
    with path.open("x", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def calculate(entries):
    videos = []
    audit = []
    count = 0
    # 按视频归并后释放逐段统计，保留每轮分子与分母。
    with ProcessPoolExecutor(max_workers=2) as pool:
        groups = groupby(pool.map(clip, entries, chunksize=4), key=lambda x: x[0])
        for video, members in groups:
            raw = defaultdict(list)
            for n, (_, values) in enumerate(members, 1):
                for key, row in values.items():
                    raw[key].append(row)
            count += n
            rows = {key: totals(items) for key, items in raw.items()}
            videos.append(rows)
            for (source, c, d, m), row in rows.items():
                audit.append(
                    dict(
                        video=video,
                        clips=n,
                        source=source,
                        condition=c,
                        draw=d,
                        method=m,
                        **row,
                    )
                )
            print(now(), count, flush=True)
    need(len(videos) == 16 and count == 1337, "Incomplete common set")
    return audit, *summarize(videos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    seal = batch.WORK / "seal.json"
    entries = proof()
    evidence = dict(
        schema="atsr.common20.local.v1",
        scope="local_repair_only",
        split="test",
        freeze=batch.PIN,
        seal=sha(seal),
        code=sha(__file__),
        prediction_code=sha(batch.__file__),
        clips=len(entries),
        videos=16,
        versions=2 * 22 * len(entries),
        outputs=176 * len(entries),
        python=platform.python_version(),
        numpy=np.__version__,
        labels=False,
        training=False,
        recognition=False,
    )
    out = batch.OUT
    need(
        out.resolve() == out and (args.verify or not out.exists()),
        "Unsafe or existing output",
    )
    if args.verify:
        rec = read(out / "receipt.json")
        need(
            all(rec[k] == v for k, v in evidence.items()), "Different analysis protocol"
        )
        verify_files(out, rec["files"])
        need(sha(out / "seal.json") == evidence["seal"], "Missing seal")
        print(now(), "checked seal and result files")
        return
    names = ("videos.csv", "rounds.csv", "summary.csv", "paired.csv")
    tables = calculate(entries)
    need(
        entries == proof()
        and sha(seal) == evidence["seal"]
        and sha(__file__) == evidence["code"],
        "Batch changed",
    )
    out.mkdir()
    (out / "seal.json").write_bytes(seal.read_bytes())
    (out / "index.csv").write_bytes((batch.WORK / "index.csv").read_bytes())
    for name, rows in zip(names, tables, strict=True):
        save_table(out / name, rows)
    save(
        out / "receipt.json",
        dict(
            **evidence,
            time=now(),
            files={k: sha(out / k) for k in (*names, "seal.json", "index.csv")},
        ),
    )
    print(now(), "scored", out, sha(out / "receipt.json"))


if __name__ == "__main__":
    main()
