"""本地专用。盲取人球、监督列准备和交接验收分别在三个进程里执行。"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from utils.io import bits, need, now, sha
from utils.readers import volleyball_supervision, volleyball_validation
from utils.readers.volleyball_roster import CLASSES
from .inputs import mpgcn_fixed, mpgcn_roster
from .inputs.build import fingerprint
from .mpgcn_contract import contract
from .mpgcn_verify import ROOT, config, version
from .pad_contract import checked_bytes
from .predict import mpgcn_batch as batch

SPLITS = ("train", "validation")


def publish(path, value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as stream:
        stream.write(payload)
    return sha256(payload).hexdigest()


def validate_roster(root):
    roster = mpgcn_roster.verify(root)
    args = config()["dataset_args"]
    need(
        roster["seed"] == 1 and roster["classes"] == list(CLASSES)
        and args["transform"] is False and args.get("processing", "default") == "default"
        and args["input_dims"] == 2 and args["train_batch_size"] == args["eval_batch_size"] == 16,
        "Unexpected training configuration",
    )
    for split in SPLITS:
        mpgcn_fixed.select(roster, split)
    return roster["partitions"]


def window(pair, source):
    # 核对原档后只向解码器开放人球字节，不开放任何原包路径。
    human, ball = mpgcn_fixed.get(source, pair)
    with batch.only(ROOT / "uv.lock"), batch.direct.direct_only():
        x = batch.decode(pair["anchor"], human, ball)
        ref = batch.clean_ref(pair["anchor"], human, ball)
        batch.check_window(x, ref)
        features = batch.direct.mpgcn_direct.streams(**x)
        batch.check_window(x, ref)
        independent = batch.direct.check(ref, features)
        need(bits(features) == independent["sha256"], "Clean-Ref bytes differ")
        need(np.array_equal(x["frames"], x["ball_frames"][10:30]), "Frame mismatch")
        return x, features


def prepare_inputs(part, split, source, path):
    size = part["clips"]
    xy = np.empty((size, 20, 12, 17, 2), dtype="<f8")
    ball = np.empty((size, 41, 2), dtype="<i8")
    angles = np.empty((size, 2, 20, 216), dtype="<f4")
    keys, clean_ref = [], []
    for idx, row in enumerate(part["rows"]):
        v, a = row["video"], row["anchor"]
        pair = dict(split=split, video=v, anchor=a, **{k: row["hashes"][k] for k in ("human", "ball")})
        try:
            x, features = window(pair, source)
        except Exception as exc:
            raise ValueError(f"{split}/{v}-{a}: {exc}") from exc
        keys.append([v, a])
        clean_ref.append(bits(features))
        xy[idx], ball[idx], angles[idx] = x["xy"], x["ball"], features[2, 2:, :, :, 0]
        if (idx + 1) % 500 == 0:
            print(f"{split} checked {idx + 1}/{size}", flush=True)
    # HRNet 坐标仅在完整往返保持一致时缩窄。角度在本机封存，避免跨平台反余弦舍入不同。
    compact = xy.astype("<f4")
    if np.array_equal(compact, xy):
        xy = compact
    with path.open("xb") as stream:
        np.savez_compressed(stream, xy=xy, ball=ball, angles=angles)
    return dict(keys=keys, clean_ref=clean_ref, inputs_sha256=sha(path))


def prepare_labels(part, split, source, path):
    """独立制作最小标签文件。定位键，保留原始第二列，排除所有人物字段。"""
    groups = defaultdict(list)
    records, fields = [], []
    reader = volleyball_supervision if split == "train" else volleyball_validation
    for row in part["rows"]:
        groups[row["video"]].append(row["anchor"])
    expected = {r["video"]: r["hashes"]["labels"] for r in part["rows"]}
    need(all(r["hashes"]["labels"] == expected[r["video"]] for r in part["rows"]), "Source mismatch")
    for video, anchors in groups.items():
        origin = source / "videos" / str(video) / "annotations.txt"
        with batch.only(origin):
            raw = checked_bytes(origin, expected[video])
            found = reader.fields(raw, video, anchors)
        need(set(found) == set(anchors), "Group label keys differ")
        for anchor in anchors:
            f = found[anchor]
            token = raw[f["start"]:f["stop"]].decode("ascii")
            need(f["field"] == token and CLASSES[f["target"]] == token.replace("-", "_"), "Group field changed")
            fields.append([video, anchor, token])
            records.append([video, anchor, expected[video], f["start"], f["stop"]])
    need([r[:2] for r in fields] == [[r["video"], r["anchor"]] for r in part["rows"]], "Label order")
    digest = publish(path, fields)
    need(json.loads(checked_bytes(path, digest)) == fields, "Label packaging mismatch")
    return dict(labels_sha256=digest), records


def seal(out, parts, cfg):
    from . import cuda_data as reader

    bundle = out / "bundle"
    reports = {}
    for role in ("inputs", "labels"):
        ref = (out / f"{role}.sha256").read_text().strip()
        reports[role] = json.loads(checked_bytes(out / f"{role}.json", ref))
    item = {}
    for split, part in parts.items():
        need(
            all(r["registration"][split] == part["p0"] for r in reports.values()),
            "P0 registration changed",
        )
        item[split] = dict(
            sources=part["p0"]["sources"],
            **reports["inputs"]["partitions"][split],
            **reports["labels"]["partitions"][split],
        )
        for role, suffix in [("inputs", "npz"), ("labels", "json")]:
            target = bundle / f"{split}.{role}.{suffix}"
            need(sha(target) == item[split][role + "_sha256"], f"Changed {target.name}")
    need(reports["inputs"]["contract"] == cfg, "Input specification changed")
    record = dict(schema=reader.SCHEMA, contract=cfg, partitions=item)
    pin = publish(bundle / "manifest.json", record)
    train, x, val, y = reader.load_inputs(bundle, pin)
    for split, keys, data in (("train", train, x), ("validation", val, y)):
        need(keys == [batch.name(r) for r in parts[split]["rows"]], "Sample order changed")
        need(data.is_contiguous() and data.dtype == torch.float32 and data.device.type == "cpu", "Tensor mismatch")
    return dict(manifest_sha256=pin, entries=x.numel()+y.numel(), different=0,
                sizes={p.name:p.stat().st_size for p in bundle.iterdir()})


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("role", choices=("inputs", "labels", "seal"))
    p.add_argument("--p0", required=True, type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    os.umask(0o077)
    start = time.perf_counter()
    role, out = args.role, args.output.absolute()
    bundle = out / "bundle"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    bundle.mkdir(mode=0o700, exist_ok=True)
    need(out.resolve() == out and bundle.resolve() == bundle, "Use canonical private output")
    need((args.raw is None) == (role == "seal"), "Supply raw root only during preparation")
    parts = validate_roster(args.p0.absolute())
    report = dict(
        role=role, time=now(), python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
        environment=platform.platform(), registration={s:part["p0"] for s,part in parts.items()},
        version=version("utils/experiment/cuda_data_prepare.py", "utils/experiment/inputs/mpgcn_roster.py",
                        "utils/experiment/inputs/mpgcn_fixed.py", "utils/readers/volleyball_supervision.py",
                        "utils/readers/volleyball_validation.py", "utils/readers/volleyball_batch.py",
                        "utils/experiment/predict/mpgcn_batch.py", "utils/experiment/predict/mpgcn_direct.py"),
    )
    if role == "seal":
        report.update(seal(out, parts, contract()))
    else:
        raw = args.raw.absolute()
        need(raw.resolve() == raw, "Use canonical source")
        report["partitions"] = {}
        if role == "inputs":
            report.update(contract=contract(), label_reads=0, augmentations=[], forbidden_calls=[])
        for split, part in parts.items():
            if role == "inputs":
                info = prepare_inputs(part, split, raw, bundle / f"{split}.inputs.npz")
                report[split] = dict(
                    videos=part["videos"], clips=part["clips"], registry=part["registry"],
                    metadata=part["metadata"], order_sha256=part["order_sha256"], rows=part["rows"],
                    fixed_batch=mpgcn_fixed.IDS[split], different=0,
                )
            else:
                info, evidence = prepare_labels(part, split, raw, bundle / f"{split}.labels.json")
                report[split] = dict(videos=part["videos"], clips=part["clips"], byte_ranges=evidence)
            report["partitions"][split] = info
            print(f"{role}/{split} checked {part['videos']} videos, {part['clips']} clips", flush=True)
    report["seconds"] = round(time.perf_counter()-start, 3)
    digest = publish(out / f"{role}.json", report)
    with (out / f"{role}.sha256").open("x") as f:
        f.write(digest + "\n")
    print(role, "seconds", report["seconds"], "receipt", digest, "manifest", report.get("manifest_sha256"))


if __name__ == "__main__":
    main()
