"""仅对 WS-41 主组补齐未修复和朴素修复。与已封存的 218 个版本隔离。"""

import argparse
from pathlib import Path

import numpy as np
import torch

from utils.experiment.volleyball_weak.archive import EXPERIMENT
from utils.experiment.volleyball_weak.runner import matrix, perturb, repair
from utils.experiment.volleyball_weak.runner import recognition as rec
from utils.io import bits, need, read, sha, verify_files

CERT = EXPERIMENT / "frozen/verification.json"
STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
MODEL = "25e7cbea2967964d6bee53c0228bf0331c9b8d8be577e2e386049cbc91161810"
BASE = "48e195e61b7a901dd281edccda3a5fb2759349375e57a2ffcbb01cbc5942953e"
RAW, NAIVE, FULL = "Unrepaired", "Naive-Rep-W", "AT-SR-W"
CONDITIONS = ("C1", "C2", "C3", "C4", "C7", "C13", "C14", "WS-FS", "WS-S1")
ADDED = tuple(
    (c, d, m)
    for d in (1, 2, 3)
    for c in CONDITIONS
    for m in ((RAW, NAIVE) if c == "C14" else (NAIVE,))
)


def baseline(runs, inputs, device):
    """绑定原生识别运行，核对 30 项恰好是三方法表与原矩阵的差集。"""
    folder = runs / "predict"
    need(inputs.stamp == STAMP and sha(folder / "seal.json") == BASE, "Wrong WS-41 run")
    net, model = rec.selected(runs / "train", STAMP, device)
    need(model == MODEL, "Wrong selected model")
    spec, versions, pairs = matrix.load()
    table = {
        (c, d, m)
        for c in spec["recognition"]
        for d in rec._draws(c)
        for m in (("Clean-Ref" if c == "C0" else RAW), NAIVE, FULL)
    }
    need(len(table) == 111 and table.difference(versions) == set(ADDED), "Wrong scope")
    rows = rec._comparison_rows(versions, pairs)
    identity = rec._identity(
        STAMP, runs / "train", model, inputs.keys["test"], versions, rows
    )
    preds, _, flags = rec._verify(folder, identity, rows)
    need(not flags, "Unresolved original predictions")
    hashes = np.load(folder / "features.npy", allow_pickle=False)
    return (
        net,
        dict(zip(versions, preds, strict=True)),
        dict(zip(versions, hashes, strict=True)),
    )


def identity(keys):
    return dict(
        schema="ws41.supplement.predictions.v1",
        verification=STAMP,
        model=MODEL,
        original_seal=BASE,
        implementation=sha(__file__),
        keys=list(keys),
        versions=list(map(list, ADDED)),
        comparisons=[[c, d, m, FULL] for c, d, m in ADDED],
        tolerance=rec.TOL,
        activity_labels_opened=False,
    )


def received(xy, ball, method):
    return np.asarray(repair.features(xy, ball, method), dtype=np.float32)


class Additional:
    """每个片段共用一次原生分槽，每一轮共用一个完整的扰动计划。"""

    def __init__(self, inputs, folder):
        self.inputs = inputs
        self.keys = inputs.keys["test"]
        self.folder = folder
        self.reader = None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        if self.reader is None:
            self.reader = self.inputs.reader("test")
            self.old = dict(
                zip(
                    matrix.load()[1],
                    np.load(
                        self.folder / "features.npy", mmap_mode="r", allow_pickle=False
                    ),
                    strict=True,
                )
            )
        sid = self.keys[i]
        xy, ball = self.reader(sid)
        batch = np.empty((len(ADDED), *rec.STREAM_SHAPE), dtype=np.float32)
        different = np.empty(len(ADDED), dtype=bool)
        exceeds = np.empty_like(different)
        previous = None
        draw = 0
        for j, (c, d, m) in enumerate(ADDED):
            if d != draw:
                plan = perturb.prepare(xy, split="test", sample_id=sid, draw=d)
                draw = d
            if previous != (c, d):
                raw = plan.observable(c)
                full = received(raw, ball, FULL)
                need(
                    bits(full).encode() == self.old[c, d, FULL][i],
                    f"Full replay {sid} {c} {d}",
                )
                if c != "C14":
                    need(
                        bits(received(raw, ball, RAW)).encode()
                        == self.old[c, d, RAW][i],
                        f"Raw replay {sid} {c} {d}",
                    )
                previous = c, d
            batch[j] = received(raw, ball, m)
            different[j] = not np.array_equal(batch[j], full)
            exceeds[j] = different[j] and rec.changed(batch[j], full).any()
        return batch, exceeds, ~different


def verify(folder, keys, base, hashes):
    meta = read(folder / "seal.json")
    need(
        all(meta[k] == v for k, v in identity(keys).items())
        and set(meta["files"]) == set(rec.ARTIFACTS)
        and meta["device"] == "cuda",
        "Wrong supplement identity",
    )
    verify_files(folder, meta["files"])
    scores, digest, changes, same = [
        np.load(folder / name, allow_pickle=False) for name in rec.ARTIFACTS
    ]
    shape = (len(ADDED), len(keys))
    need(
        scores.shape == (*shape, 8)
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and digest.shape == shape
        and digest.dtype == "S64"
        and (np.char.str_len(digest) == 64).all()
        and same.shape == changes.shape == shape
        and same.dtype == changes.dtype == np.bool_
        and not (same & changes).any(),
        "Invalid supplement arrays",
    )
    predictions = dict(zip(ADDED, scores.argmax(-1), strict=True))
    for j, (c, d, m) in enumerate(ADDED):
        full = c, d, FULL
        need(
            not ((digest[j] == hashes[full]) & ~same[j]).any(),
            "Mismatch on equal inputs",
        )
        flips = predictions[c, d, m] != base[full]
        need(
            not (flips & ~changes[j]).any(),
            f"Prediction flip requires review: {c} {d} {m}",
        )
    return predictions, same, changes


@torch.inference_mode()
def run(runs, output, workers, authorize_predict):
    inputs = rec.Inputs(CERT, "predict", authorize_predict)
    keys = inputs.keys["test"]
    net, base, hashes = baseline(runs, inputs, "cuda")
    need(torch.cuda.get_device_name(0) == "NVIDIA A10", "Use the original A10")
    initial = identity(keys)
    output.mkdir(parents=True, exist_ok=False)
    # 对首批和末批重放原朴素修复，以同一设备、精度及批次形状核对类别。
    example = ("C5", 1, NAIVE)
    provider = matrix.provider(inputs.reader("test"), "test")
    n = len(keys)
    for start in (0, ((n - 1) // rec.BATCH) * rec.BATCH):
        subset = keys[start : start + rec.BATCH]
        logits, feats, _, _ = rec._forward(net, subset, [example], provider, "cuda", {})
        sl = slice(start, start + len(subset))
        need(
            np.array_equal(feats[0], hashes[example][sl])
            and np.array_equal(logits[0].argmax(-1), base[example][sl]),
            "Failed A10 replay",
        )
    print("A10 replay passed", flush=True)
    shape = (len(ADDED), n)
    scores = np.empty((*shape, 8), dtype=np.float32)
    features = np.empty(shape, dtype="S64")
    changes = np.empty(shape, dtype=bool)
    same = np.empty_like(changes)
    loader = torch.utils.data.DataLoader(
        Additional(inputs, runs / "predict"),
        batch_size=rec.BATCH,
        shuffle=False,
        num_workers=workers,
        multiprocessing_context="spawn",
        prefetch_factor=1,
    )
    start = 0
    for batch, changed, equal in loader:
        stop = start + len(batch)
        changes[:, start:stop] = changed.numpy().T
        same[:, start:stop] = equal.numpy().T
        for i, x in enumerate(batch.transpose(0, 1)):
            x = x.contiguous()
            features[i, start:stop] = [bits(a) for a in x.numpy()]
            logits, _ = net(x.to("cuda"))
            need(
                logits.shape == (len(batch), 8) and logits.dtype == torch.float32,
                "Unexpected logits",
            )
            scores[i, start:stop] = logits.cpu().numpy()
        start = stop
        print(f"clips={stop}/{n}", flush=True)
    need(
        start == n
        and identity(keys) == initial
        and sha(CERT) == STAMP
        and sha(runs / "predict/seal.json") == BASE
        and sha(runs / "train/model.pt") == MODEL,
        "Changed WS-41 inputs or incomplete predictions",
    )
    rec._seal(output, initial, (scores, features, changes, same), "cuda")
    verify(output, keys, base, hashes)
    print("verified", sha(output / "seal.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--authorize-predict", action="store_true", required=True)
    run(**vars(p.parse_args()))
