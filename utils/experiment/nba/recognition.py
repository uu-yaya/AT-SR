"""NBA 正式识别。先按完整计划封存九类预测，验封后才读取活动标签。"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from utils.io import bits, need, now, read, save, sha, verify_files
from utils.experiment.scoring.recognition_ablation import TOL, changed
from .training import BATCH, CLASSES, SPLIT_ID, STREAM_SHAPE, _annotations, roster, selected


def _plan(versions):
    entries = tuple(tuple(v) for v in versions)
    need(entries and all(len(v) == 3 for v in entries), "Missing NBA prediction versions")
    for c, d, method in entries:
        need(
            type(c) is str
            and c
            and type(method) is str
            and method
            and type(d) is int
            and d in ((0,) if c == "C0" else (1, 2, 3)),
            "Invalid NBA condition or draw",
        )
    all_entries = set(entries)
    need(len(entries) == len(all_entries), "Duplicate NBA prediction")
    for c, _, method in entries:
        need(
            c == "C0" or all((c, i, method) in all_entries for i in (1, 2, 3)),
            "A paired prediction is missing a draw",
        )
    return entries


def _comparison_rows(indices):
    return {
        (c, d, a, b): (i, j)
        for (c, a, b), (left, right) in indices.items()
        for d, i, j in zip((0,) if c == "C0" else (1, 2, 3), left, right, strict=True)
    }


def _forward(net, keys, plan, feature_provider, device, rows):
    """Sample-major in batches so a provider can cache a single batch across methods."""
    result = np.empty((len(plan), len(keys), 9), dtype=np.float32)
    features = np.empty((len(plan), len(keys)), dtype="S64")
    exceeds = np.zeros((len(rows), len(keys)), dtype=bool)
    equal = np.zeros_like(exceeds)
    # Retain each received float32 batch only until its last dependent comparison.
    comparisons = defaultdict(list)
    last = {}
    for row, pair in enumerate(rows.values()):
        early, late = sorted(pair)
        comparisons[late].append((row, early))
        last[early] = max(last.get(early, -1), late)
    with torch.inference_mode():
        for start in range(0, len(keys), BATCH):
            names = keys[start : start + BATCH]
            cache = {}
            for i, version in enumerate(plan):
                batch = np.empty((len(names), *STREAM_SHAPE), dtype=np.float32)
                for j, key in enumerate(names):
                    x = np.asarray(feature_provider(key, *version))
                    need(
                        x.dtype.kind == "f" and x.shape == STREAM_SHAPE,
                        "Expected native NBA JVBM features",
                    )
                    batch[j] = x
                    features[i, start + j] = bits(batch[j])
                need(np.isfinite(batch).all(), "Nonfinite MP-GCN input")
                for row, early in comparisons[i]:
                    for j, (a, b) in enumerate(zip(cache[early], batch, strict=True)):
                        same = np.array_equal(a, b)
                        equal[row, start + j] = same
                        exceeds[row, start + j] = not same and changed(a, b).any()
                for early in {v for _, v in comparisons[i] if last[v] == i}:
                    del cache[early]
                if i in last:
                    cache[i] = batch
                scores, _ = net(torch.from_numpy(batch).to(device))
                need(tuple(scores.shape) == (len(names), 9), "Expected nine logits")
                result[i, start : start + len(names)] = scores.cpu().numpy()
    need(np.isfinite(result).all(), "Nonfinite NBA scores")
    return result, features, exceeds, equal


ARTIFACTS = ("scores.npy", "features.npy", "feature_changes.npy", "feature_equal.npy")


def _seal(folder, keys, versions, rows, scores, features, exceeds, equal, model_id, device):
    np.save(folder / "scores.npy", scores)
    np.save(folder / "features.npy", features)
    np.save(folder / "feature_changes.npy", exceeds)
    np.save(folder / "feature_equal.npy", equal)
    save(
        folder / "seal.json",
        dict(
            schema="nba9.seal.v2",
            split=SPLIT_ID,
            model=model_id,
            keys=list(keys),
            versions=versions,
            comparisons=list(rows),
            tolerance=TOL,
            classes=list(CLASSES),
            time=now(),
            device=str(device),
            implementation=sha(__file__),
            activity_labels_opened=False,
            files={n: sha(folder / n) for n in ARTIFACTS},
        ),
    )


def predict(*, training_dir, output, plan, pairs, feature_provider, device, authorize_test=False):
    need(authorize_test is True, "NBA official inference requires explicit authorization")
    versions = _plan(plan)
    rows = _comparison_rows(_comparison_indices(versions, pairs))
    net, model_id = selected(training_dir, device)
    keys = roster("test", authorize_test=True)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    data = _forward(net, keys, versions, feature_provider, device, rows)
    _seal(folder, keys, versions, rows, *data, model_id, device)
    return folder / "seal.json"


def _verify(folder, keys, versions, rows):
    rec = read(folder / "seal.json")
    need(
        rec["schema"] == "nba9.seal.v2"
        and rec["split"] == SPLIT_ID
        and rec["model"]
        and rec["keys"] == list(keys)
        and rec["classes"] == list(CLASSES)
        and rec["implementation"] == sha(__file__)
        and rec["activity_labels_opened"] is False
        and _plan(rec["versions"]) == versions
        and rec["comparisons"] == [list(k) for k in rows]
        and rec["tolerance"] == TOL
        and set(rec["files"]) == set(ARTIFACTS),
        "Unexpected NBA prediction seal",
    )
    verify_files(folder, rec["files"])
    scores = np.load(folder / "scores.npy", allow_pickle=False)
    features = np.load(folder / "features.npy", allow_pickle=False)
    exceeds = np.load(folder / "feature_changes.npy", allow_pickle=False)
    equal = np.load(folder / "feature_equal.npy", allow_pickle=False)
    need(
        exceeds.shape == equal.shape == (len(rows), len(keys))
        and exceeds.dtype == equal.dtype == np.bool_
        and not (exceeds & equal).any(),
        "Invalid NBA feature change masks",
    )
    dims = (len(versions), len(keys))
    need(
        scores.shape == (*dims, 9)
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and features.shape == dims
        and features.dtype == "S64"
        and (np.char.str_len(features) == 64).all(),
        "Invalid NBA prediction contents",
    )
    return scores.argmax(axis=-1), exceeds, equal


def _flip_review(keys, rows, pred, exceeds, equal):
    for r, ((condition, draw, a, b), (i, j)) in enumerate(rows.items()):
        for k in np.flatnonzero((pred[i] != pred[j]) & ~exceeds[r]):
            yield dict(
                condition=condition,
                draw=draw,
                A=a,
                B=b,
                key=keys[k],
                predicted_A=int(pred[i, k]),
                predicted_B=int(pred[j, k]),
                status="identical_input_error" if equal[r, k] else "independent_replay_required",
            )


def _labels(values):
    x = np.asarray(values)
    need(
        x.dtype.kind in "iu" and x.ndim == 1 and x.size and x.min() >= 0 and x.max() < 9,
        "Expected nine-class integer labels",
    )
    return x


def metrics(target, prediction):
    """Percent units. A class absent from a subset makes its nine-way MPCA undefined."""
    y, pred = _labels(target), _labels(prediction)
    need(pred.shape == y.shape, "Misaligned NBA labels")
    cm = np.zeros((9, 9), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    counts = cm.sum(1)
    return dict(
        n=int(y.size),
        correct=int(cm.trace()),
        confusion=cm.tolist(),
        MCA=float(100 * cm.trace() / y.size),
        MPCA=float(100 * (cm.diagonal() / counts).mean()) if counts.min() else None,
    )


def _clusters(keys, seed):
    games = [k.split("-")[0] for k in keys]
    labels, group = np.unique(games, return_inverse=True)
    size = len(labels)
    indices = np.random.default_rng(seed).integers(size, size=(10000, size))
    multiplicity = np.zeros_like(indices)
    np.add.at(multiplicity, (np.arange(len(indices))[:, None], indices), 1)
    return group, multiplicity


def _compare(y, a, b, clusters):
    """All rounds share the same 10,000 resamples of whole games."""
    right_a, right_b = a == y, b == y
    delta = right_b.astype(np.int64) - right_a.astype(np.int64)
    group, multiplicity = clusters
    sizes = np.bincount(group)
    net = np.zeros_like(sizes)
    np.add.at(net, group, delta.sum(axis=0))
    ratios = (multiplicity @ net) * 100.0 / (len(a) * (multiplicity @ sizes))
    changes = 100 * delta.mean(axis=1)
    pf = (delta == 1).sum(axis=1)
    nf = (delta == -1).sum(axis=1)
    return dict(
        PF=pf.tolist(),
        NF=nf.tolist(),
        changed=(a != b).sum(axis=1).tolist(),
        delta_MCA_pp=changes.tolist(),
        mean_pp=float(changes.mean()),
        std_pp=float(changes.std(ddof=1)) if len(a) > 1 else None,
        CI95_pp=np.percentile(ratios, [2.5, 97.5]).tolist(),
    )


def _comparison_indices(versions, pairs):
    indices = {v: i for i, v in enumerate(versions)}
    result = {}
    for c, a, b in pairs:
        need(a != b and (c, a, b) not in result, "Duplicate or self comparison")
        draws = (0,) if c == "C0" else (1, 2, 3)

        def index(method, d):
            key = ("C0", 0, method) if method == "Clean-Ref" else (c, d, method)
            need(key in indices, f"Unplanned comparison {key}")
            return indices[key]

        result[c, a, b] = ([index(a, d) for d in draws], [index(b, d) for d in draws])
    return result


def _three_states(y, pred, versions):
    """按原始、受扰、处理后顺序编码预测正误，仅计算同条件同轮有直接识别参照的版本。"""
    ids = {v: i for i, v in enumerate(versions)}
    clean = ids.get(("C0", 0, "Clean-Ref"))
    if clean is None:
        return
    right = np.asarray(pred) == y
    for i, (condition, draw, method) in enumerate(versions):
        base = ids.get((condition, draw, "Unrepaired"))
        if base is None or condition == "C0" or method in ("Clean-Ref", "Unrepaired"):
            continue
        codes = right[clean] * 4 + right[base] * 2 + right[i]
        counts = np.bincount(codes, minlength=8)
        pf = int(np.count_nonzero(~right[base] & right[i]))
        nf = int(np.count_nonzero(right[base] & ~right[i]))
        need(
            counts.sum() == len(y)
            and counts[1] + counts[5] == pf
            and counts[2] + counts[6] == nf
            and pf - nf == right[i].sum() - right[base].sum(),
            "NBA prediction state counts disagree with paired flips",
        )
        yield dict(
            condition=condition,
            draw=draw,
            method=method,
            n=len(y),
            PF=pf,
            NF=nf,
            counts={f"{k:03b}": int(value) for k, value in enumerate(counts)},
        )


def _summary(results):
    grouped = {}
    for row in results:
        grouped.setdefault((row["condition"], row["method"]), []).append(row)
    for (condition, method), rows in grouped.items():
        summary = dict(condition=condition, method=method, rounds=len(rows))
        for key in ("MCA", "MPCA"):
            values = [r[key] for r in rows if r[key] is not None]
            summary[key] = dict(
                n=len(values),
                mean=float(np.mean(values)) if values else None,
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            )
        yield summary


def score(*, predictions, output, plan, pairs, authorize_test=False, seed=20261226):
    need(authorize_test is True, "NBA test scoring requires explicit authorization")
    folder = Path(predictions)
    versions = _plan(plan)
    indices = _comparison_indices(versions, pairs)
    keys = roster("test", authorize_test=True)
    rows = _comparison_rows(indices)
    pred, exceeds, equal = _verify(folder, keys, versions, rows)
    review = list(_flip_review(keys, rows, pred, exceeds, equal))
    clusters = _clusters(keys, seed)
    need(clusters[1].shape == (10000, 30), "Expected 30 official test games")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if review:
        save(output / "flip_review.json", review)
        need(
            not any(x["status"] == "identical_input_error" for x in review),
            "Different predictions for identical input",
        )
    # This is the only point where the test annotations become available.
    truth = _annotations(keys)
    results = [
        dict(condition=c, draw=d, method=m, **metrics(truth, p))
        for (c, d, m), p in zip(versions, pred, strict=True)
    ]
    comparisons = []
    start = 0
    for (c, a, b), (ia, ib) in indices.items():
        answer = _compare(truth, pred[ia], pred[ib], clusters)
        comparisons.append(
            dict(
                condition=c,
                A=a,
                B=b,
                **answer,
                changed_features=exceeds[start : start + len(ia)].sum(axis=1).tolist(),
            )
        )
        start += len(ia)
    save(
        output / "scores.json",
        dict(
            schema="nba9.score.v2",
            review_required=bool(review),
            flip_review=review,
            seal=sha(folder / "seal.json"),
            time=now(),
            test_labels=bits(truth),
            games=30,
            seed=seed,
            bootstrap=10000,
            versions=results,
            summary=list(_summary(results)),
            pairs=comparisons,
            three_states=list(_three_states(truth, pred, versions)),
        ),
    )
    return output / "scores.json"
