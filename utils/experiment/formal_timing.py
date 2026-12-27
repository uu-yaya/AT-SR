"""F13 实测。C5 分段与完整路径分别运行，实收输入与八类输出均须重现封存。"""

import argparse
import os
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

import numpy as np
import torch
from atsr.pipeline import repair_window, recognition_features
from utils.io import need, sha, bits, now
from . import formal_network as nw
from . import formal_predict as p
from . import formal_pairs as pairs
from .scoring.timing_events import BOUNDARIES
from .pad_contract import checked_json, key, ROOT
from .inputs.build import fingerprint


def repair(batch):
    return [
        repair_window(x["xy"], observed=x["observed"], occupied=x["occupied"])
        for x in batch
    ]


def build(batch, repaired):
    a = np.stack(
        [
            recognition_features(result, item["ball"][10:30])
            for item, result in zip(batch, repaired, strict=True)
        ]
    )
    return torch.from_numpy(np.asarray(a, dtype=np.float32, order="C"))


def predict(net, x):
    out = p.forward(net, x)
    classes = out.argmax(1)
    return out, classes


def full(net, batch):
    features = build(batch, repair(batch))
    return features, predict(net, features)


def window(fn, *args):
    torch.mps.synchronize()
    start = perf_counter_ns()
    result = fn(*args)
    torch.mps.synchronize()
    delta = perf_counter_ns() - start
    need(delta > 0, "Non-positive duration")
    return result, delta


def compare(expected, batch, results, x):
    n = len(batch)
    out, classes = results
    need(
        out.shape == (16, 8)
        and out.dtype == torch.float32
        and torch.isfinite(out).all()
        and x.shape == (16, *p.SHAPE)
        and x.dtype == torch.float32
        and bits(x.numpy()) == expected["input"]
        and [r["member"] for r in expected["rows"]] == [r["token"] for r in batch]
        and [r["scores"] for r in expected["rows"]] == out[:n].tolist()
        and [r["prediction"] for r in expected["rows"]] == classes[:n].tolist(),
        "Timing differs from seal",
    )


def measure(net, source, record):
    expected = []
    batches = []
    for j, n in enumerate(nw.SIZES):
        subset = source[16 * j : 16 * j + n]
        batches.append(subset + [subset[-1]] * (16 - n))
        expected.append(
            dict(
                input=record["physical_input"][j],
                rows=record["rows"][16 * j : 16 * j + n],
            )
        )
    need(
        len(source) == 1337
        and len(batches) == 84
        and sum(nw.SIZES) == 1337
        and all(len(r) == 16 for r in batches),
        "Batch boundary mismatch",
    )
    data = []
    for k in range(5):
        batch = batches[k]
        q, _ = window(repair, batch)
        x, _ = window(build, batch, q)
        result, _ = window(predict, net, x)
        combined, _ = window(full, net, batch)
        compare(expected[k], batch, result, x)
        compare(expected[k], batch, combined[1], combined[0])
    del q, x, result, combined
    with p.only(ROOT / "uv.lock"):
        for j, batch in enumerate(batches):
            q, a = window(repair, batch)
            x, b = window(build, batch, q)
            result, c = window(predict, net, x)
            compare(expected[j], batch[: nw.SIZES[j]], result, x)
            del q, x, result
            data.append(
                dict(
                    index=j,
                    members=nw.SIZES[j],
                    pad=16 - nw.SIZES[j],
                    input=expected[j]["input"],
                    repair_ms=a,
                    feature_and_mask_ms=b,
                    inference_ms=c,
                )
            )
        for j, batch in enumerate(batches):
            combined, d = window(full, net, batch)
            compare(expected[j], batch[: nw.SIZES[j]], combined[1], combined[0])
            data[j]["end_to_end_ms"] = d
            del combined
    for r in data:
        r["elapsed_ns"] = {key: r.pop(key) for key in BOUNDARIES}
    return data


def summarize(rows):
    need(
        [r["index"] for r in rows] == list(range(84))
        and [r["members"] for r in rows] == nw.SIZES
        and [r["pad"] for r in rows] == [0] * 83 + [7]
        and all(
            set(r["elapsed_ns"]) == set(BOUNDARIES)
            and all(type(v) is int and v > 0 for v in r["elapsed_ns"].values())
            for r in rows
        ),
        "Invalid timing series",
    )
    return {
        k: sum(r["elapsed_ns"][k] for r in rows) / (1337 * 1_000_000)
        for k in BOUNDARIES
    }


def aggregate(rounds):
    need(
        [q["draw"] for q in rounds] == [1, 2, 3]
        and all(q["per_clip_ms"] == summarize(q["batches"]) for q in rounds),
        "Incomplete timing evidence",
    )
    result = {}
    for k in BOUNDARIES:
        y = [q["per_clip_ms"][k] for q in rounds]
        result[k] = dict(mean=mean(y), sd=stdev(y))
    return result


def run(x, approval):
    folder = x / "network-output"
    path = x / "timing.json"
    need(not path.exists(), "No silent replacement of measured timings")
    ledger = checked_json(folder / "final.json", approval)
    meta, entries, doc, base, _ = nw.config(x, ledger["origin"]["transfer"])
    device = p.settings()
    cert = nw.verify_context(folder, ledger["validation"], meta, doc)
    need(ledger["origin"] == meta and device == cert["device"], "Wrong timing device")
    net, seal = nw.init(base, meta)
    need(seal == cert["stamp"], "Changed parameters or buffers")
    i = nw.obs.index(x)
    rounds = []
    for draw in (1, 2, 3):
        name = f"AT-SR:C5:{draw}"
        pub, _ = nw.obs.member(x, i, name)
        record = checked_json(nw.filename(folder, name), ledger["pins"][name])
        nw.validate_piece(record, meta, ledger["validation"], pub, entries[name])
        src = list(pairs.iter_public(x / "pairs", "test", "C5", draw))
        need([r["token"] for r in src] == pub["tokens"], "Not the same C5 members")
        started = now()
        with torch.inference_mode():
            rows = measure(net, src, record)
        need(p.snapshot(net) == seal, "Timing altered model")
        summary = summarize(rows)
        rounds.append(
            dict(
                draw=draw,
                started=started,
                finished=now(),
                members=fingerprint(pub["tokens"]),
                source=ledger["pins"][name],
                batches=rows,
                per_clip_ms=summary,
            )
        )
        print(now(), draw, summary, flush=True)
        del src, record
    result = dict(
        approval=approval,
        method="AT-SR",
        condition="C5",
        device=device,
        protocol=meta,
        executed=sha(Path(__file__)),
        warmup_batches_per_window_per_draw=5,
        real_per_draw=1337,
        physical_per_draw=1344,
        windows=BOUNDARIES,
        clock="perf_counter_ns; synchronize MPS before start and before stop",
        inference="FP32 CPU to MPS, eight scores to CPU and argmax",
        cache="fixed parameters and warmed runtime only. Raw windows in memory. No reuse across integrated and split execution.",
        excluded=["storage", "scoring", "drawing", "checks"],
        agreement="same real members, actual padded FP32 tensors and exact logits of all 4011 clips",
        rounds=rounds,
        per_clip_ms=aggregate(rounds),
    )
    print("TIMING", nw.write(path, result), result["per_clip_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("approval")
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root.resolve(), key(args.approval))
