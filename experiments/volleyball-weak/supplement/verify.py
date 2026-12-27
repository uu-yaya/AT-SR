"""WS-41 补测独立只读复核。参数为原 runs、补测预测目录、已导出的补测评分目录。"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np

from utils.experiment.volleyball_weak.archive import EXPERIMENT
from utils.experiment.volleyball_weak.roster import roster
from utils.experiment.volleyball_weak.runner.model_support import Inputs


STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
BASE = "48e195e61b7a901dd281edccda3a5fb2759349375e57a2ffcbb01cbc5942953e"
BASE_AUDIT = "acc1ed9544ffb1bbbf20bac7987061c5090575be5e2f8ae360040a99efcebfc2"
CERT = EXPERIMENT / "frozen/verification.json"
NAIVE, FULL = "Naive-Rep-W", "AT-SR-W"
FILES = ("scores.npy", "features.npy", "feature_equal.npy", "feature_changes.npy")
ROWS = dict(versions=111, summary=39, confusion=888, pair_rounds=74, pairs=26)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected=None):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked file {path}")
    raw = path.read_bytes()
    if expected is not None:
        require(digest(raw) == expected, f"Digest mismatch {path}")
    return raw


def tables(out):
    manifest = {}
    for line in read(out / "SHA256SUMS").decode().splitlines():
        h, name = line.split("  ")
        require(name not in manifest, "Duplicate entry in SHA256SUMS")
        manifest[name] = h
    require(
        set(manifest) == {"audit.json", *(f"{k}.csv" for k in ROWS)}, "Export inventory"
    )
    audit = json.loads(read(out / "audit.json", manifest["audit.json"]))
    data = {}
    for k, count in ROWS.items():
        filename = f"{k}.csv"
        raw = read(out / filename, manifest[filename])
        stream = csv.DictReader(io.StringIO(raw.decode("utf-8")))
        data[k] = list(stream)
        require(
            len(data[k]) == count
            and len(set(stream.fieldnames)) == len(stream.fieldnames),
            filename,
        )
    return audit, data


def draws(c):
    return (0,) if c == "C0" else (1, 2, 3)


def methods(c):
    return ("Clean-Ref" if c == "C0" else "Unrepaired", NAIVE, FULL)


def inspect(folder, seal, expected_versions, comparisons, keys, model):
    require(
        seal["model"] == model
        and seal["verification"] == STAMP
        and seal["activity_labels_opened"] is False
        and seal["keys"] == keys
        and seal["tolerance"] == 1e-6
        and set(seal["files"]) == set(FILES)
        and seal["versions"] == [list(v) for v in expected_versions]
        and seal["comparisons"] == [list(v) for v in comparisons]
        and all(type(v[1]) is int for v in seal["versions"]),
        f"Seal metadata mismatch {folder}",
    )
    scores, features, equal, changed = [
        np.load(
            io.BytesIO(read(folder / name, seal["files"][name])), allow_pickle=False
        )
        for name in FILES
    ]
    shape = (len(expected_versions), len(keys))
    require(
        scores.dtype == np.float32
        and scores.shape == shape + (8,)
        and np.isfinite(scores).all()
        and features.shape == shape
        and features.dtype == "S64"
        and re.fullmatch(rb"[0-9a-f]+", features.tobytes()) is not None
        and equal.shape == changed.shape == (len(comparisons), len(keys))
        and equal.dtype == changed.dtype == np.bool_
        and not (equal & changed).any(),
        f"Bad sealed arrays {folder}",
    )
    return (
        dict(zip(expected_versions, scores.argmax(axis=-1), strict=True)),
        dict(zip(expected_versions, features, strict=True)),
        equal,
        changed,
    )


def verify(runs, predictions, out):
    for folder in (runs, runs / "predict", predictions, out):
        require(
            folder.is_dir() and not folder.is_symlink(),
            f"Missing or linked directory {folder}",
        )
    audit, data = tables(out)
    original = json.loads(
        read(EXPERIMENT / "results/ws41-recognition-v1/audit.json", BASE_AUDIT)
    )
    read(CERT, STAMP)
    plan = json.loads(
        read(CERT.with_name("protocol.json"), original["protocol_sha256"])
    )
    model = original["training"]["model_sha256"]
    sources = {
        n: digest(read(EXPERIMENT / "supplement" / n))
        for n in ("predict.py", "score.py", "collect.py")
    }
    require(
        audit["schema"] == "ws41.supplement.archive.v1"
        and audit["status"] == "post_hoc_supplement"
        and audit["original_archive_audit_sha256"] == BASE_AUDIT
        and audit["original_seal_sha256"]
        == BASE
        == original["predictions"]["seal_sha256"]
        and audit["model_sha256"] == model
        and audit["verification"] == STAMP
        and audit["sources"] == sources
        and audit["device"] == "NVIDIA A10"
        and (audit["epochs"], audit["selected_epoch"]) == (65, 55)
        and (audit["clips"], audit["videos"], audit["new_predictions"])
        == (1337, 16, 40110)
        and (audit["matched_existing_versions"], audit["matched_existing_comparisons"])
        == (81, 16)
        and audit["draw_seeds"] == original["draw_seeds"]
        and audit["feature_tolerance"] == 1e-6
        and (audit["bootstrap_draws"], audit["bootstrap_seed"]) == (10000, 20261226),
        "Supplement receipt does not match frozen run",
    )
    base = json.loads(read(runs / "predict/seal.json", BASE))
    extra = json.loads(read(predictions / "seal.json", audit["supplement_seal_sha256"]))
    read(runs / "train/model.pt", model)
    read(runs / "train/trained.json", base["training"])
    require(
        base["classes"] == original["classes"]
        and extra["original_seal"] == BASE
        and extra["device"] == "cuda"
        and extra["implementation"] == sources["predict.py"]
        and extra["schema"] == "ws41.supplement.predictions.v1",
        "Model, class order or prediction identity mismatch",
    )
    keys = list(roster()["test"])
    require(len(keys) == len(set(keys)) == 1337, "Bad roster")
    conditions = [c for c in plan["conditions"] if c in plan["recognition"]]
    old = [tuple(v) for v in plan["versions"]]
    oldpairs = [(c, d, a, b) for c, a, b in plan["comparisons"] for d in draws(c)]
    target = [(c, d, m) for c in conditions for d in draws(c) for m in methods(c)]
    added = sorted(
        set(target) - set(old),
        key=lambda k: (k[1], conditions.index(k[0]), methods(k[0]).index(k[2])),
    )
    newpairs = [(c, d, m, FULL) for c, d, m in added]
    require(
        len(conditions) == 13
        and len(set(target)) == 111
        and len(set(old)) == 218
        and len(oldpairs) == 351
        and len(added) == 30
        and all(m == NAIVE or (c, m) == ("C14", "Unrepaired") for c, _, m in added),
        "Unexpected supplemental condition set",
    )
    pred, hashes = {}, {}
    for path, seal, versions, pairs in (
        (runs / "predict", base, old, oldpairs),
        (predictions, extra, added, newpairs),
    ):
        guesses, features, equal, changed = inspect(
            path, seal, versions, pairs, keys, model
        )
        pred.update(guesses)
        hashes.update(features)
        for j, (c, d, a, b) in enumerate(pairs):
            left = ("C0", 0, a) if a == "Clean-Ref" else (c, d, a)
            right = ("C0", 0, b) if b == "Clean-Ref" else (c, d, b)
            require(
                not ((hashes[left] == hashes[right]) & ~equal[j]).any()
                and not ((pred[left] != pred[right]) & ~changed[j]).any(),
                f"Unresolved feature or prediction mismatch {(c, d, a, b)}",
            )
    expected = [
        dict(
            condition=c,
            draw=d,
            method=m,
            reference=FULL,
            equal_inputs=int(equal[j].sum()),
            changed_features=int(changed[j].sum()),
        )
        for j, (c, d, m) in enumerate(added)
    ]
    require(audit["new_versions"] == expected, "Supplement feature counts mismatch")
    ids, group = np.unique([int(k.split("-")[0]) for k in keys], return_inverse=True)
    require(len(ids) == 16, "Wrong number of videos")
    samples = np.random.default_rng(20261226).integers(16, size=(10000, 16))
    weights = np.stack([(samples == i).sum(axis=1) for i in range(16)], axis=1)
    require(
        audit["bootstrap_weights_sha256"]
        == original["bootstrap_weights_sha256"]
        == digest(weights.tobytes()),
        "Resampling identity mismatch",
    )
    # 唯一的真实标签读取点。两组预测、名册和补测评分归档均已验证。
    inputs = Inputs(CERT, "score", True)
    require(
        inputs.stamp == STAMP and list(inputs.keys["test"]) == keys,
        "Scoring roster changed",
    )
    y = inputs.labels("test")
    require(
        digest(y.tobytes()) == audit["test_labels_sha256"]
        and np.array_equal(np.unique(y), np.arange(8)),
        "Test split label mismatch",
    )
    recompute(data, conditions, original["classes"], pred, y, group, samples)
    require(tables(out) == (audit, data), "Archive changed during audit")
    read(runs / "predict/seal.json", BASE)
    read(predictions / "seal.json", audit["supplement_seal_sha256"])
    return dict(
        status="verified",
        conditions=len(conditions),
        new_versions=len(added),
        original_seal_sha256=BASE,
        supplement_seal_sha256=audit["supplement_seal_sha256"],
        csv_rows=ROWS,
        bootstrap_samples=len(samples),
    )


def recompute(data, conditions, classes, pred, y, group, samples):
    """不调用正式评分函数。以混淆矩阵和各视频的判对数复算导出表格。"""
    n = len(y)
    support = np.bincount(y, minlength=8)
    sizes = np.bincount(group, minlength=16)
    sample_sizes = sizes[samples].sum(axis=1)
    cursor = dict.fromkeys(data, 0)

    def check(table, **values):
        i = cursor[table]
        cursor[table] += 1
        row = data[table][i]
        require(row.keys() == values.keys(), f"Wrong columns {table}")
        for field, expected in values.items():
            actual = row[field]
            if isinstance(expected, (float, np.floating)):
                ok = math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-10)
            else:
                ok = actual == ("" if expected is None else str(expected))
            require(
                ok, f"Mismatch in {table} row {i + 1} {field}: {actual} vs {expected}"
            )

    def sd(values):
        return np.std(values, ddof=1) if len(values) > 1 else None

    for c in conditions:
        ds = draws(c)
        arms = methods(c)
        accuracies = {m: [] for m in arms}
        for d in ds:
            for m in arms:
                key = dict(condition=c, draw=d, method=m)
                cm = np.bincount(y * 8 + pred[c, d, m], minlength=64).reshape(8, 8)
                mca = 100 * cm.trace() / n
                mpca = 100 * np.mean(cm.diagonal() / support)
                accuracies[m].append((mca, mpca))
                check(
                    "versions",
                    **key,
                    n=n,
                    correct=cm.trace(),
                    MCA_pct=mca,
                    MPCA_pct=mpca,
                )
                for label, counts in zip(classes, cm, strict=True):
                    check(
                        "confusion",
                        **key,
                        true_class=label,
                        n=counts.sum(),
                        **{
                            "predicted_" + name: k
                            for name, k in zip(classes, counts, strict=True)
                        },
                    )
        for m in arms:
            mca, mpca = np.asarray(accuracies[m]).T
            check(
                "summary",
                condition=c,
                method=m,
                rounds=len(ds),
                clips_per_round=n,
                MCA_mean_pct=mca.mean(),
                MCA_sd_pp=sd(mca),
                MPCA_mean_pct=mpca.mean(),
                MPCA_sd_pp=sd(mpca),
            )
        for method in arms[:2]:
            pair = dict(condition=c, A=method, B=FULL)
            diffs, gains, losses = [], [], []
            net = np.zeros(16, dtype=np.int64)
            for d in ds:
                a, b = pred[c, d, method], pred[c, d, FULL]
                right_a, right_b = a == y, b == y
                pf = np.count_nonzero(~right_a & right_b)
                nf = np.count_nonzero(right_a & ~right_b)
                other = np.count_nonzero((a != b) & ~right_a & ~right_b)
                delta = 100 * (pf - nf) / n
                check(
                    "pair_rounds",
                    **pair,
                    draw=d,
                    n=n,
                    A_MCA_pct=100 * right_a.mean(),
                    B_MCA_pct=100 * right_b.mean(),
                    delta_MCA_pp=delta,
                    PF=pf,
                    NF=nf,
                    changed=np.count_nonzero(a != b),
                    wrong_to_different_wrong=other,
                )
                diffs.append(delta)
                gains.append(pf)
                losses.append(nf)
                net += np.bincount(group[right_b], minlength=16) - np.bincount(
                    group[right_a], minlength=16
                )
            # 按抽中的视频编号直接汇总，避免依赖正式评分的重数矩阵实现。
            ratios = 100 * net[samples].sum(axis=1) / (len(ds) * sample_sizes)
            lo, hi = np.quantile(ratios, (0.025, 0.975), method="linear")
            check(
                "pairs",
                **pair,
                rounds=len(ds),
                clips_per_round=n,
                mean_pp=np.mean(diffs),
                std_pp=sd(diffs),
                CI95_low_pp=lo,
                CI95_high_pp=hi,
                PF_mean=np.mean(gains),
                NF_mean=np.mean(losses),
            )
    require(cursor == ROWS, "Not all exported rows were independently checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("runs", "predictions", "out"):
        parser.add_argument(name, type=Path)
    print(
        json.dumps(verify(**vars(parser.parse_args())), sort_keys=True, allow_nan=False)
    )
