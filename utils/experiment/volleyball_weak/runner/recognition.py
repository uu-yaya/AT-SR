"""WS-41 八类识别。predict 不读取测试类别，score 核对完整封存后方可关联类别。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from utils.experiment.scoring.recognition import measures, paired
from utils.experiment.scoring.recognition_ablation import TOL, changed
from utils.experiment.scoring.recognition_states import count
from utils.io import bits, need, now, read, save, sha, verify_files
from utils.readers.volleyball_roster import CLASSES
from ..archive import protect
from . import matrix
from .model_support import BATCH, Inputs, STREAM_SHAPE
from .training import selected


ARTIFACTS = ("scores.npy", "features.npy", "feature_changes.npy", "feature_equal.npy")


def _draws(c):
    return (0,) if c == "C0" else (1, 2, 3)


def _comparison_rows(versions, pairs):
    ids = {v: i for i, v in enumerate(versions)}
    need(
        len(ids) == len(versions) and ("C0", 0, "Clean-Ref") in ids,
        "Missing clean prediction or duplicate version",
    )
    for c, d, method in versions:
        need(
            type(d) is int
            and d in _draws(c)
            and (method != "Clean-Ref" or c == "C0")
            and all((c, k, method) in ids for k in _draws(c)),
            "Invalid prediction draws",
        )
    rows = {}
    for c, a, b in pairs:
        for d in _draws(c):
            key = c, d, a, b
            need(a != b and key not in rows, "Self or duplicate comparison")
            lookup = [("C0", 0, m) if m == "Clean-Ref" else (c, d, m) for m in (a, b)]
            need(all(v in ids for v in lookup), "Comparison outside prediction plan")
            rows[key] = tuple(ids[v] for v in lookup)
    need(
        {i for pair in rows.values() for i in pair} == set(range(len(ids))),
        "Version with no registered comparison",
    )
    return rows


@torch.inference_mode()
def _forward(net, keys, versions, provider, device, rows):
    """同一批片段依次构建各版本，比较模型实际接收的 float32，末批不补样本。"""
    shape = (len(versions), len(keys))
    scores = np.empty((*shape, 8), np.float32)
    features = np.empty(shape, "S64")
    exceeds = np.empty((len(rows), len(keys)), bool)
    equal = np.empty_like(exceeds)
    users = defaultdict(list)
    last = {}
    for k, pair in enumerate(rows.values()):
        early, late = sorted(pair)
        users[late].append((k, early))
        last[early] = max(last.get(early, -1), late)
    for start in range(0, len(keys), BATCH):
        names = keys[start : start + BATCH]
        stop = start + len(names)
        cache = {}
        for i, version in enumerate(versions):
            batch = np.empty((len(names), *STREAM_SHAPE), dtype=np.float32)
            for j, sid in enumerate(names):
                x = np.asarray(provider(sid, *version))
                need(
                    x.shape == STREAM_SHAPE and x.dtype.kind == "f",
                    "Wrong WS-41 features",
                )
                batch[j] = x
                features[i, start + j] = bits(batch[j])
            need(np.isfinite(batch).all(), "Non-finite WS-41 input")
            for k, earlier in users[i]:
                for j, (a, b) in enumerate(zip(cache[earlier], batch, strict=True)):
                    same = np.array_equal(a, b)
                    equal[k, start + j] = same
                    exceeds[k, start + j] = not same and changed(a, b).any()
            for earlier in {a for _, a in users[i] if last[a] == i}:
                del cache[earlier]
            if i in last:
                cache[i] = batch
            logits, _ = net(torch.from_numpy(batch).to(device))
            need(
                logits.shape == (len(names), 8) and logits.dtype == torch.float32,
                "Expected eight float32 logits",
            )
            scores[i, start:stop] = logits.cpu().numpy()
    need(np.isfinite(scores).all(), "Non-finite WS-41 scores")
    return scores, features, exceeds, equal


def _identity(stamp, training_dir, model_id, keys, versions, rows):
    return dict(
        schema="ws41.mpgcn.predictions.v1",
        verification=stamp,
        training=sha(Path(training_dir) / "trained.json"),
        model=model_id,
        implementation=sha(__file__),
        keys=list(keys),
        classes=list(CLASSES),
        versions=list(map(list, versions)),
        comparisons=list(map(list, rows)),
        activity_labels_opened=False,
        tolerance=TOL,
    )


def _seal(folder, identity, arrays, device):
    for name, value in zip(ARTIFACTS, arrays, strict=True):
        np.save(folder / name, value, allow_pickle=False)
    save(
        folder / "seal.json",
        dict(
            **identity,
            time=now(),
            device=str(device),
            files={k: sha(folder / k) for k in ARTIFACTS},
        ),
    )


def _verify(folder, identity, rows):
    rec = read(folder / "seal.json")
    need(
        all(rec[k] == v for k, v in identity.items())
        and set(rec["files"]) == set(ARTIFACTS),
        "WS-41 prediction identity mismatch",
    )
    verify_files(folder, rec["files"])
    scores, features, exceeds, equal = [
        np.load(folder / name, allow_pickle=False) for name in ARTIFACTS
    ]
    shape = (len(identity["versions"]), len(identity["keys"]))
    need(
        scores.shape == (*shape, 8)
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and features.shape == shape
        and features.dtype == "S64"
        and (np.char.str_len(features) == 64).all()
        and equal.shape == exceeds.shape == (len(rows), shape[1])
        and equal.dtype == exceeds.dtype == np.bool_
        and not (equal & exceeds).any(),
        "Invalid WS-41 scores, input digests or comparison masks",
    )
    pred = scores.argmax(-1)
    review = []
    for k, ((c, d, a, b), (i, j)) in enumerate(rows.items()):
        need(
            not ((features[i] == features[j]) & ~equal[k]).any(),
            "Input digests disagree with the comparison mask",
        )
        flip = pred[i] != pred[j]
        need(not (flip & equal[k]).any(), "Different predictions on identical input")
        for ix in np.flatnonzero(flip & ~exceeds[k]):
            review.append(
                dict(
                    key=identity["keys"][ix],
                    condition=c,
                    draw=d,
                    A=a,
                    B=b,
                    predicted_A=int(pred[i, ix]),
                    predicted_B=int(pred[j, ix]),
                    status="independent_replay_required",
                )
            )
    return pred, exceeds, review


def predict(*, verification, training_dir, output, device, authorize_predict=False):
    inputs = Inputs(verification, "predict", authorize_predict)
    folder = Path(output)
    protect(folder, Path(verification).parent, Path(training_dir))
    _, versions, pairs = matrix.load()
    rows = _comparison_rows(versions, pairs)
    keys = inputs.keys["test"]
    net, model_id = selected(training_dir, inputs.stamp, device)
    identity = _identity(inputs.stamp, training_dir, model_id, keys, versions, rows)
    folder.mkdir(parents=True, exist_ok=False)
    provider = matrix.provider(inputs.reader("test"), "test")
    arrays = _forward(net, keys, versions, provider, device, rows)
    need(
        _identity(sha(verification), training_dir, model_id, keys, versions, rows)
        == identity,
        "WS-41 protocol or training receipt changed",
    )
    _seal(folder, identity, arrays, device)
    _verify(folder, identity, rows)
    return folder / "seal.json"


def metrics(y, pred):
    result, cm = measures(y, pred, num_classes=8)
    need(result["n"] > 0, "Empty WS-41 evaluation")
    return dict(
        n=result["n"],
        correct=result["correct"],
        MCA=result["accuracy_pct"],
        MPCA=result["mpca_pct"],
        confusion=cm.tolist(),
    )


def _clusters(keys, seed):
    """整视频有放回抽样。所有方法、所有轮次复用同一组视频重数。"""
    videos = np.asarray([int(k.split("-")[0]) for k in keys])
    ids, group = np.unique(videos, return_inverse=True)
    n = len(ids)
    draws = np.random.default_rng(seed).integers(n, size=(10000, n))
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return group, weights


def _compare(y, a, b, clusters):
    group, weights = clusters
    need(
        a.shape == b.shape == (len(a), len(y)) and len(a) in (1, 3),
        "Unpaired WS-41 comparisons",
    )
    values = [paired(y, x, z) for x, z in zip(a, b, strict=True)]
    delta = (b == y).astype(np.int64) - (a == y).astype(np.int64)
    totals = np.zeros(weights.shape[1], dtype=np.int64)
    np.add.at(totals, group, delta.sum(0))
    den = len(a) * (weights @ np.bincount(group))
    ratios = (weights @ totals) * 100.0 / den
    changes = [v["delta_accuracy_pp"] for v in values]
    return dict(
        PF=[v["wrong_to_correct"] for v in values],
        NF=[v["correct_to_wrong"] for v in values],
        changed=[v["prediction_changed"] for v in values],
        wrong_to_different_wrong=[v["wrong_to_different_wrong"] for v in values],
        delta_MCA_pp=changes,
        mean_pp=float(np.mean(changes)),
        std_pp=float(np.std(changes, ddof=1)) if len(a) > 1 else None,
        CI95_pp=np.percentile(ratios, [2.5, 97.5], method="linear").tolist(),
    )


def _three_states(y, pred, versions):
    ids = {v: i for i, v in enumerate(versions)}
    clean = pred[ids["C0", 0, "Clean-Ref"]]
    for i, (c, d, m) in enumerate(versions):
        if c in ("C0", "C14") or m == "Unrepaired":
            continue
        raw = pred[ids[c, d, "Unrepaired"]]
        result = count(clean, raw, pred[i], y)
        yield dict(
            condition=c,
            draw=d,
            method=m,
            n=result["n"],
            counts=result["counts"],
            PF=result["pf"],
            NF=result["nf"],
            recovered=result["recovered"],
            introduced=result["introduced"],
        )


def _summary(results):
    groups = defaultdict(list)
    for r in results:
        groups[r["condition"], r["method"]].append(r)
    for (c, m), records in groups.items():
        summary = dict(condition=c, method=m, rounds=len(records))
        for name in ("MCA", "MPCA"):
            x = [r[name] for r in records if r[name] is not None]
            summary[name] = dict(
                n=len(x),
                mean=float(np.mean(x)) if x else None,
                sd=float(np.std(x, ddof=1)) if len(x) > 1 else None,
            )
        yield summary


def score(*, verification, training_dir, predictions, output, authorize_score=False):
    inputs = Inputs(verification, "score", authorize_score)
    folder, out = Path(predictions), Path(output)
    protect(out, Path(verification).parent, folder, Path(training_dir))
    spec, versions, pairs = matrix.load()
    rows = _comparison_rows(versions, pairs)
    keys = inputs.keys["test"]
    _, model_id = selected(training_dir, inputs.stamp, "cpu")
    identity = _identity(inputs.stamp, training_dir, model_id, keys, versions, rows)
    seal = sha(folder / "seal.json")
    pred, exceeds, review = _verify(folder, identity, rows)
    seed = spec["bootstrap_seed"]
    clusters = _clusters(keys, seed)
    need(
        clusters[1].shape == (10000, 16)
        and sha(folder / "seal.json") == seal
        and sha(verification) == inputs.stamp,
        "WS-41 seal or bootstrap mismatch",
    )
    out.mkdir(parents=True, exist_ok=False)
    # 只有所有版本、配对、模型及文件通过核验后才解析测试类别。
    y = inputs.labels("test")
    results = [
        dict(condition=c, draw=d, method=m, **metrics(y, p))
        for (c, d, m), p in zip(versions, pred, strict=True)
    ]
    row_ids = {key: k for k, key in enumerate(rows)}
    comparisons = []
    for c, a, b in pairs:
        keys_cd = [(c, d, a, b) for d in _draws(c)]
        ia, ib = zip(*(rows[key] for key in keys_cd))
        outcome = _compare(y, pred[list(ia)], pred[list(ib)], clusters)
        comparisons.append(
            dict(
                condition=c,
                A=a,
                B=b,
                **outcome,
                changed_features=[int(exceeds[row_ids[key]].sum()) for key in keys_cd],
            )
        )
    save(
        out / "scores.json",
        dict(
            schema="ws41.mpgcn.score.v1",
            time=now(),
            verification=inputs.stamp,
            model=model_id,
            classes=list(CLASSES),
            seal=seal,
            test_labels=bits(y),
            videos=16,
            seed=seed,
            bootstrap=10000,
            bootstrap_weights=bits(clusters[1]),
            versions=results,
            summary=list(_summary(results)),
            pairs=comparisons,
            three_states=list(_three_states(y, pred, versions)),
            review_required=bool(review),
            flip_review=review,
        ),
    )
    return out / "scores.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("predict", "score"):
        run = sub.add_parser(action, allow_abbrev=False)
        for name in ("verification", "training-dir", "output"):
            run.add_argument("--" + name, required=True, type=Path)
        run.add_argument("--authorize-" + action, action="store_true", required=True)
        if action == "predict":
            run.add_argument("--device", required=True)
        else:
            run.add_argument("--predictions", type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    print((predict if action == "predict" else score)(**args))


if __name__ == "__main__":
    main()
