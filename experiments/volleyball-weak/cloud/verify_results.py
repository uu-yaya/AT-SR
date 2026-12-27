"""弱监督 WS-41 回传复验。只在同时指定已封存的 --pred 和本地 --scores 后复读测试类别。"""

import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from utils.experiment.volleyball_weak import freeze
from utils.experiment.volleyball_weak.archive import protect
from utils.experiment.volleyball_weak.runner import (
    matrix,
    model_support,
    protocol,
    recognition as rec,
    training as tr,
)
from utils.io import bits, need, now, read, save, sha

STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"


def regular(folder, names):
    for name in names:
        p = folder / name
        need(p.is_file() and not p.is_symlink(), f"Missing or aliased file: {name}")


def checkpoint(folder, row, template, device):
    state = tr._load_checkpoint(
        folder, row
    )  # 摘要、文件身份、weights_only 与 map_location=cpu
    model = state["model"]
    rng = state["rng"]
    need(
        model.keys() == template.keys()
        and all(
            t.dtype == template[k].dtype
            and t.shape == template[k].shape
            and torch.isfinite(t).all().item()
            for k, t in model.items()
        )
        and state["scheduler"]["last_epoch"] == row["updates"]
        and state["optimizer"]["state"]
        and state["optimizer"]["param_groups"]
        and set(rng) == {"python", "numpy", "cpu", "gpu"}
        and rng["cpu"].dtype == torch.uint8
        and (device == "cpu" or rng["gpu"].dtype == torch.uint8),
        f"Invalid checkpoint at epoch {row['epoch']}",
    )


def verify_train(folder):
    regular(
        folder,
        [
            "setup.json",
            "epochs.json",
            "trained.json",
            "model.pt",
            "train.npy",
            "validation.npy",
        ],
    )
    train_sha = sha(folder / "trained.json")
    inputs = model_support.Inputs(protocol.FROZEN, "train", True)
    plan = tr.preflight()
    setup = read(folder / "setup.json")
    doc = read(folder / "trained.json")
    need(
        inputs.stamp == STAMP
        and setup["keys"] == {k: list(v) for k, v in inputs.keys.items()}
        and setup["train_labels"] == bits(inputs.labels("train"))
        and setup["plan"] == plan
        and setup["sources"] == tr.sources()
        and setup["verification"] == doc["verification"] == STAMP
        and doc["setup_sha256"] == sha(folder / "setup.json")
        and doc["epochs_sha256"] == sha(folder / "epochs.json")
        and doc["model_sha256"] == sha(folder / "model.pt"),
        "Training identity mismatch",
    )
    for split, keys in inputs.keys.items():
        path = folder / (split + ".npy")
        need(sha(path) == setup[split + "_sha256"], f"Cache digest differs: {split}")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        need(
            arr.dtype == np.float64
            and arr.shape == (len(keys), 41, 205, 2)
            and all(
                np.isfinite(arr[i : i + 64]).all() for i in range(0, len(keys), 64)
            ),
            f"Invalid coordinate cache: {split}",
        )

    for pat in ("epoch-*.pt", "validation-*.npy"):
        expected = {pat.replace("*", f"{i:02d}") for i in range(1, plan["epochs"] + 1)}
        need(
            {p.name for p in folder.glob(pat)} == expected,
            f"Incomplete or extra files for {pat}",
        )
        regular(folder, expected)
    rows = tr._history(folder, doc["setup_sha256"])
    need(len(rows) == plan["epochs"], "Unfinished training")
    labels = inputs.labels("validation")
    template = tr.network().state_dict()
    counts = []
    for i, row in enumerate(rows, 1):
        logits = np.load(folder / f"validation-{i:02d}.npy", allow_pickle=False)
        correct = int((logits.argmax(axis=1) == labels).sum())
        need(
            row["labels"] == bits(labels)
            and correct == row["correct"]
            and row["updates"] == i * plan["train_steps"]
            and isfinite(row["loss"])
            and row["loss"] >= 0,
            f"Validation or optimizer record differs at epoch {i}",
        )
        checkpoint(folder, row, template, setup["device"])
        counts.append(correct)

    # 按验证集判对数独立选择最早最佳轮，并逐张量比较导出权重。
    best = int(np.argmax(counts)) + 1
    need(
        type(doc["best_epoch"]) is int and doc["best_epoch"] == best,
        "Wrong selected epoch",
    )
    _, model_id = tr.selected(folder, STAMP, "cpu")
    need(sha(folder / "trained.json") == train_sha, "Training changed during audit")
    return dict(
        epochs=len(rows),
        best_epoch=best,
        validation_correct=counts[best - 1],
        validation_clips=len(labels),
        validation_MCA=100 * counts[best - 1] / len(labels),
        model_sha256=model_id,
        trained_sha256=train_sha,
        epochs_sha256=doc["epochs_sha256"],
        setup_sha256=doc["setup_sha256"],
    )


def compare(actual, expected, where):
    """整数、顺序和键精确匹配，允许统计量的浮点舍入。"""
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and actual.keys() == expected.keys(), where)
        for k, v in expected.items():
            compare(actual[k], v, where + "." + k)
    elif isinstance(expected, list):
        need(isinstance(actual, list) and len(actual) == len(expected), where)
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{where}[{i}]")
    elif isinstance(expected, float):
        need(
            type(actual) in (float, int)
            and isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11),
            where,
        )
    else:
        need(type(actual) is type(expected) and actual == expected, where)


def metric_rows(versions, pred, y):
    for (c, d, m), p in zip(versions, pred, strict=True):
        cm = np.zeros((8, 8), dtype=np.int64)
        np.add.at(cm, (y, p), 1)
        yield dict(
            condition=c,
            draw=d,
            method=m,
            n=len(y),
            correct=int(cm.trace()),
            MCA=float(np.mean(p == y) * 100),
            MPCA=float(np.mean(cm.diagonal() / cm.sum(1)) * 100),
            confusion=cm.tolist(),
        )


def comparison_rows(pairs, rows, pred, y, exceeds, group, draws):
    # 与正式评分的重数矩阵独立，直接索引每次重抽的各视频净判对数及片段数。
    den = np.bincount(group)[draws].sum(axis=1)
    indices = defaultdict(list)
    for j, (c, _, a, b) in enumerate(rows):
        indices[c, a, b].append(j)
    for c, a, b in pairs:
        ids = indices[c, a, b]
        left, right = zip(
            *(rows[c, d, a, b] for d in ((0,) if c == "C0" else (1, 2, 3))), strict=True
        )
        x, z = pred[list(left)], pred[list(right)]
        pf = ((x != y) & (z == y)).sum(axis=1)
        nf = ((x == y) & (z != y)).sum(axis=1)
        flips = (x != z).sum(axis=1)
        delta = (pf - nf) * 100.0 / len(y)
        net = (z == y).sum(axis=0) - (x == y).sum(axis=0)
        by_video = np.bincount(group, weights=net)
        diffs = by_video[draws].sum(axis=1) * 100 / (len(ids) * den)
        yield dict(
            condition=c,
            A=a,
            B=b,
            PF=pf.tolist(),
            NF=nf.tolist(),
            changed=flips.tolist(),
            wrong_to_different_wrong=(flips - pf - nf).tolist(),
            delta_MCA_pp=delta.tolist(),
            mean_pp=float(delta.mean()),
            std_pp=float(delta.std(ddof=1)) if len(ids) > 1 else None,
            CI95_pp=np.quantile(diffs, [0.025, 0.975]).tolist(),
            changed_features=exceeds[ids].sum(axis=1).tolist(),
        )


def states(versions, pred, y):
    by_version = dict(zip(versions, pred, strict=True))
    clean = by_version["C0", 0, "Clean-Ref"]
    for (c, d, m), p in by_version.items():
        if c in ("C0", "C14") or m == "Unrepaired":
            continue
        raw = by_version[c, d, "Unrepaired"]
        code = 4 * (clean == y) + 2 * (raw == y) + (p == y)
        n = np.bincount(code, minlength=8).tolist()

        def rate(i, j):
            den = n[i] + n[j]
            return dict(
                numerator=n[i],
                denominator=den,
                rate=n[i] / den if den else None,
                reason=None if den else "empty group",
            )

        yield dict(
            condition=c,
            draw=d,
            method=m,
            n=len(y),
            counts={f"{i:03b}": x for i, x in enumerate(n)},
            PF=n[1] + n[5],
            NF=n[2] + n[6],
            recovered=rate(5, 4),
            introduced=rate(6, 7),
        )


def verify_scores(
    folder, identity, seal, versions, pairs, rows, pred, exceeds, review, seed
):
    regular(folder, ["scores.json"])
    path = folder / "scores.json"
    digest = sha(path)
    data = read(path)
    keys = identity["keys"]
    _, group = np.unique([int(k.split("-")[0]) for k in keys], return_inverse=True)
    need(len(set(group)) == 16, "Wrong test videos")
    draws = np.random.default_rng(seed).integers(16, size=(10000, 16))
    weights = np.stack([(draws == j).sum(axis=1) for j in range(16)], axis=1)
    header = dict(
        schema="ws41.mpgcn.score.v1",
        verification=STAMP,
        seal=seal,
        model=identity["model"],
        classes=identity["classes"],
        bootstrap=10000,
        seed=seed,
        videos=16,
        bootstrap_weights=bits(weights),
        review_required=bool(review),
        flip_review=review,
    )
    compare({k: data[k] for k in header}, header, "score binding")
    need(
        len(data["versions"]) == len(versions) and len(data["pairs"]) == len(pairs),
        "Incomplete score",
    )
    # 调用本函数前已复核完整预测封存。在云端没有测试标注，禁止在该环境执行 --scores。
    inputs = model_support.Inputs(protocol.FROZEN, "score", True)
    need(
        inputs.stamp == STAMP and list(inputs.keys["test"]) == keys,
        "Changed scoring roster",
    )
    y = inputs.labels("test")
    need(
        bits(y) == data["test_labels"] and set(y) == set(range(8)),
        "Wrong scoring labels",
    )
    metrics = list(metric_rows(versions, pred, y))
    compare(data["versions"], metrics, "versions")
    compare(data["summary"], list(rec._summary(metrics)), "summary")
    compare(
        data["pairs"],
        list(comparison_rows(pairs, rows, pred, y, exceeds, group, draws)),
        "pairs",
    )
    compare(data["three_states"], list(states(versions, pred, y)), "three_states")
    need(sha(path) == digest, "Scores changed during audit")
    return dict(
        scores_sha256=digest,
        comparisons=len(pairs),
        summaries=len(data["summary"]),
        three_states=len(data["three_states"]),
        bootstrap=10000,
    )


def verify(train, pred=None, scores=None):
    need(scores is None or pred is not None, "--scores requires --pred")
    need(freeze.check(installed=True)["verification"] == STAMP, "Wrong WS-41 protocol")
    training = verify_train(train)
    report = dict(
        schema="ws41.cloud.audit.v1",
        time=now(),
        verification=STAMP,
        training=training,
        test_labels_opened=False,
        review_required=False,
    )
    if pred is None:
        return report
    regular(pred, ["seal.json", *rec.ARTIFACTS])
    inputs = model_support.Inputs(protocol.FROZEN, "predict", True)
    spec, versions, pairs = matrix.load()
    rows = rec._comparison_rows(versions, pairs)
    need(
        inputs.stamp == STAMP
        and (len(versions), len(pairs), len(rows)) == (218, 125, 351),
        "Unexpected WS-41 plan",
    )
    identity = rec._identity(
        STAMP, train, training["model_sha256"], inputs.keys["test"], versions, rows
    )
    seal = sha(pred / "seal.json")
    guesses, exceeds, review = rec._verify(pred, identity, rows)
    need(
        sha(pred / "seal.json") == seal
        and identity["training"] == training["trained_sha256"],
        "Changed seal",
    )
    report.update(
        predictions=dict(
            seal_sha256=seal,
            versions=len(versions),
            clips=guesses.shape[1],
            comparison_rows=len(rows),
            flip_review_count=len(review),
        ),
        review_required=bool(review),
    )
    if scores is not None:
        report["scoring"] = verify_scores(
            scores,
            identity,
            seal,
            versions,
            pairs,
            rows,
            guesses,
            exceeds,
            review,
            spec["bootstrap_seed"],
        )
        report["test_labels_opened"] = True
    return report


def run(train, output, pred=None, scores=None):
    protect(
        output,
        protocol.FROZEN.parent,
        train,
        *[p for p in (pred, scores) if p is not None],
    )
    need(not output.exists() and not output.is_symlink(), "Audit already exists")
    report = verify(train, pred, scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        artifact = Path(tmp) / "audit.json"
        save(artifact, report)
        os.link(artifact, output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("train", "pred", "scores", "output"):
        parser.add_argument(
            "--" + name, type=Path, required=name in ("train", "output")
        )
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    if result["review_required"]:
        raise SystemExit(2)
