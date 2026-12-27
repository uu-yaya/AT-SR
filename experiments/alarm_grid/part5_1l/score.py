"""只对完整封存的 231 个识别版本评分，不参与报警比例选择。"""

import csv
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
import numpy as np
from utils.io import need, read, sha
from utils.experiment import grid_audit, grid_validation, grid_review
from utils.experiment.pad_contract import checked_json
from inputs import (
    LEVELS,
    DRAWS,
    METHODS,
    N,
    CFG,
    K,
    CONFIG,
    WORK,
    RESULT,
    ROOT,
    pairs,
    public,
    publish,
    verify,
    su,
)


def write_csv(filename, records):
    data = StringIO()
    writer = csv.DictWriter(data, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    buf = data.getvalue().encode("utf-8-sig")
    RESULT.mkdir(exist_ok=True)
    path = RESULT / (filename + ".csv")
    if path.exists():
        need(path.read_bytes() == buf, "Output drift: " + filename)
    else:
        with path.open("xb") as f:
            f.write(buf)
    return sha(path)


def check_predictions(x):
    # 先验清单、原始模型、33 个分组、逐片段分数与输入，再允许读取评分材料。
    verify(x)
    sealed = read(WORK / "sealed.json")
    run = checked_json(WORK / "run.json", sealed["run"])
    inputs = checked_json(WORK / "inputs.json", run["inputs"])
    training = read(su.DEST / "training.json")
    need(
        run["plan"] == sha(CONFIG) == inputs["plan"]
        and run["epoch"] == 41
        and run["model"] == training["model"]
        and run["selection"] == CFG["selection"]
        and all(sha(ROOT / p) == h for p, h in run["sources"].items())
        and set(run["control"]) == set(METHODS)
        and sealed["n"] == N
        and sealed["versions"] == 231
        and set(sealed["groups"]) == {f"bp{k:03d}-{d}" for k in LEVELS for d in DRAWS},
        "Incomplete or changed run",
    )
    pred = {}
    seen = {}
    invariants = {}
    members = {
        d: checked_json(WORK / f"input-{d}/sealed.json", inputs["inputs"][str(d)])[
            "records"
        ]
        for d in DRAWS
    }
    for k in LEVELS:
        out, alpha, tau, idx = su.base(x, k)
        need(
            tau == training["levels"][str(k)]["tau"] and alpha == k / 10000, "Threshold"
        )
        for d in DRAWS:
            target = WORK / f"bp{k:03d}-{d}"
            ref = checked_json(target / "seal.json", sealed["groups"][target.name])
            info = checked_json(target / "ready.json", ref["origin"])
            need(
                ref["draw"] == info["draw"] == d
                and ref["bp"] == info["bp"] == k
                and ref["run"] == sealed["run"]
                and info["plan"] == run["plan"]
                and info["inputs"] == run["inputs"]
                and info["code"] == run["sources"]["prepare.py"]
                and info["tau"] == tau
                and sha(target / "trace.gz") == info["trace"]
                and set(ref["pins"])
                == set(info["control"])
                == set(info["features"])
                == set(METHODS),
                "Group mismatch",
            )
            tokens = [r["token"] for r in members[d]]
            with gzip.open(target / "trace.gz", "rt") as f:
                need([t["token"] for t in json.load(f)] == tokens, "Trace order")
            for j, m in enumerate(METHODS):
                doc = checked_json(target / f"pred-{j}.json", ref["pins"][m])
                need(
                    doc["method"] == m
                    and doc["origin"] == ref["origin"]
                    and len(doc["inputs"]) == N
                    and len(doc["physical_input"]) == 84,
                    "Prediction binding",
                )
                p = grid_audit.predictions(doc["rows"], tokens)
                for h, c in zip(doc["inputs"], p, strict=True):
                    need(
                        seen.setdefault(h, c) == c, "Same input classified differently"
                    )
                if m in ("Unrepaired", "Miss-Only"):
                    same = (
                        info["features"][m],
                        doc["physical_input"],
                        doc["inputs"],
                        doc["rows"],
                    )
                    need(
                        invariants.setdefault((m, d), same) == same,
                        "Threshold-independent method drift",
                    )
                pred[k, d, m] = p
    need(len(pred) == 231 and len(invariants) == 6, "Test coverage")
    return pred, members, training, len(seen)


def contrast(a, b, videos):
    """a、b 均为 3×1337 判对矩阵。以来源视频为单位重抽样。"""
    need(a.shape == b.shape == (3, N) and a.dtype == b.dtype == bool, "Pair dimensions")
    diff = b.astype(int) - a.astype(int)
    by = np.unique(videos)
    need(len(by) == 16 and videos.shape == (N,), "Video groups")
    take = np.random.default_rng(CFG["bootstrap_video_seed"]).integers(
        0, 16, size=(10000, 16)
    )
    count = np.array([(videos == v).sum() for v in by])
    net = np.array([diff[:, videos == v].sum() for v in by])
    boot = 100 * net[take].sum(axis=1) / (3 * count[take].sum(axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return dict(
        n=a.size,
        a_correct=int(a.sum()),
        b_correct=int(b.sum()),
        a_pct=100 * a.mean(),
        b_pct=100 * b.mean(),
        delta_pp=100 * int(diff.sum()) / a.size,
        PF=int((diff > 0).sum()),
        NF=int((diff < 0).sum()),
        low_pp=lo,
        high_pp=hi,
        **{f"delta_{d}_pp": 100 * diff[d - 1].mean() for d in DRAWS},
    )


def recognition(pred, y, videos):
    records = []
    summary = []
    pairs_out = []
    hits = {}
    for k in LEVELS:
        for m in METHODS:
            hit = np.stack([pred[k, d, m] == y for d in DRAWS])
            hits[k, m] = hit
            for d, row in zip(DRAWS, hit, strict=True):
                records.append(
                    dict(
                        bp=k,
                        condition=K,
                        draw=d,
                        method=m,
                        correct=int(row.sum()),
                        n=N,
                        source="part5_1l",
                    )
                )
            values = 100 * hit.mean(axis=1)
            macro = np.array([[r[y == c].mean() for c in range(8)] for r in hit]) * 100
            need(np.isfinite(macro).all(), "Missing class")
            summary.append(
                dict(
                    bp=k,
                    condition=CFG["display"],
                    method=m,
                    n=hit.size,
                    correct=int(hit.sum()),
                    mca_pct=100 * int(hit.sum()) / hit.size,
                    sd_pp=values.std(ddof=1),
                    mpca_pct=macro.mean(),
                    **{f"mca_{d}_pct": values[d - 1] for d in DRAWS},
                )
            )
        for m in METHODS[:-1]:
            pairs_out.append(
                dict(
                    a_bp=k,
                    b_bp=k,
                    a=m,
                    b=su.FULL,
                    **contrast(hits[k, m], hits[k, su.FULL], videos),
                )
            )
    pairs_out.append(
        dict(
            a_bp=50,
            b_bp=150,
            a=su.FULL,
            b=su.FULL,
            **contrast(hits[50, su.FULL], hits[150, su.FULL], videos),
        )
    )
    source = grid_review.rows(su.DEST / "recognition_rounds.csv")
    need(len(source) == 1320 and len(records) == 231 and len(pairs_out) == 67, "Counts")
    original = grid_review.rows(su.DEST / "table_C.csv")
    delta = {
        f"{r['a_bp'] / 100:g}%": r["delta_pp"] for r in pairs_out if r["a"] == su.NAIVE
    }
    need(len(delta) == 11 and len(original) == 6, "Naive comparison")
    order = next(
        i for i, r in enumerate(original) if r["condition"] == "Part-5f + Off-2L"
    )
    original.insert(order, dict(condition=CFG["display"], **delta))
    return dict(
        recognition_rounds=source + records,
        new_rounds=records,
        summary=summary,
        paired=pairs_out,
        table_C=original,
    )


def local_scores(x, keys, members, d):
    # 分母按轮汇集。评分真值以 C3 的偏移和 C2 的缺失独立重建。
    truth = [pairs.iter_truth(x / "pairs", "test", c, d) for c in ("C2", "C3", "C6")]
    observations = list(public(d))
    targets = []
    backgrounds = []
    for key, obs, rec, part, one, both in zip(
        keys, observations, members[d], *truth, strict=True
    ):
        for r, h in ((part, "c2"), (one, "c3"), (both, "c6")):
            need(
                (r["video"], r["anchor"]) == tuple(key)
                and r["token"] == rec[h]
                and all(
                    np.array_equal(r[f], one[f], equal_nan=True)
                    for f in ("reference", "reference_observed", "scale")
                ),
                "Test member mismatch",
            )
        valid = obs["observed"]
        off = one["offset"]
        miss = part["missing"]
        need(
            not (off & miss).any()
            and not one["missing"].any()
            and not part["offset"].any()
            and np.array_equal(valid, one["reference_observed"] & ~miss)
            and np.array_equal(both["missing"], miss)
            and np.array_equal(both["offset"], off)
            and np.array_equal(both["direction"], one["direction"], equal_nan=True)
            and off.sum() == rec["offsets"]
            and miss.sum() == rec["missing"]
            and np.array_equal(obs["xy"][valid & ~off], one["reference"][valid & ~off]),
            "Point truth mismatch",
        )
        length = np.linalg.norm(obs["xy"][off] - one["reference"][off], axis=-1)
        need(
            np.allclose(length, one["scale"][np.nonzero(off)[1]], rtol=0, atol=1e-9),
            "Not 1L",
        )
        backgrounds.append(int((valid & ~off).sum()))
        targets.append(one)
    for k in LEVELS:
        with gzip.open(WORK / f"bp{k:03d}-{d}/trace.gz", "rt") as log:
            traces = json.load(log)
        counts = []
        methods = (su.FULL, su.NAIVE)
        changed = {m: 0 for m in methods}
        errors = {m: [] for m in methods}
        for obs, t, r in zip(observations, targets, traces, strict=True):
            need(r["token"] == obs["token"], "Metric order")
            metric = grid_validation._point_metrics(obs, t, r)
            counts.append(metric[su.FULL])
            ii = np.asarray(r["alarm"], dtype=int)
            raw = obs["xy"].reshape(-1, 2)[ii]
            bg = ~t["offset"].ravel()[ii]
            for m in methods:
                out = np.asarray(r["methods"][m]["alarm_xy"]).reshape(-1, 2)
                changed[m] += int(
                    ((np.linalg.norm(out - raw, axis=-1) > 1e-6) & bg).sum()
                )
                errors[m].append(metric[m]["error_sum"])
        totals = {
            f: sum(row[f] for row in counts)
            for f in ("tp", "offsets", "alarms", "untouched", "untouched_alarms")
        }
        z = totals
        need(
            z["offsets"] == sum(i["offsets"] for i in members[d]) and z["alarms"] > 0,
            "Denominator",
        )
        yield dict(
            bp=k,
            draw=d,
            n=N,
            missing=sum(i["missing"] for i in members[d]),
            **totals,
            recall=z["tp"] / z["offsets"],
            precision=z["tp"] / z["alarms"],
            f1=2 * z["tp"] / (z["offsets"] + z["alarms"]),
            uar=z["untouched_alarms"] / z["untouched"],
            unperturbed_full_window=sum(backgrounds),
            changed=changed[su.FULL],
            changed_naive=changed[su.NAIVE],
            umr=changed[su.FULL] / sum(backgrounds),
            umr_naive=changed[su.NAIVE] / sum(backgrounds),
            nme_off=sum(errors[su.FULL]) / z["offsets"],
            nme_off_naive=sum(errors[su.NAIVE]) / z["offsets"],
        )


def main(x):
    pred, members, training, distinct = check_predictions(x)
    print(
        "All 231 versions verified. Joining activity labels and point references.",
        flush=True,
    )
    data = grid_audit.raw(x, "test", training)
    y = np.asarray(data["labels"])
    ref = checked_json(
        su.DEST / "bp050/review.json", read(su.DEST / "final.json")["reviews"]["bp050"]
    )
    binding = checked_json(su.scope(50)[0] / "recognition/binding.json", ref["binding"])
    need(
        [tuple(t) for t in binding["keys"]] == data["keys"]
        and binding["labels"] == y.tolist()
        and binding["classes"] == grid_audit.CLASSES,
        "Activity labels or order differ",
    )
    records = recognition(pred, y, np.asarray(data["keys"])[:, 0])
    details = []
    for d in DRAWS:
        details.extend(local_scores(x, data["keys"], members, d))
        print("verified points", d, flush=True)
    records["diagnostics"] = sorted(details, key=lambda t: (t["bp"], t["draw"]))
    need(len(details) == 33, "Missing diagnostic")
    files = {name + ".csv": write_csv(name, values) for name, values in records.items()}
    publish(
        RESULT / "receipt.json",
        dict(
            versions=len(pred),
            predictions=len(pred) * N,
            distinct_inputs=distinct,
            original_versions=1320,
            combined_versions=1551,
            split="test",
            rerank=False,
            run=read(WORK / "run.json"),
            seal=sha(WORK / "sealed.json"),
            inputs=read(WORK / "inputs.json"),
            sources={p: sha(ROOT / p) for p in ("score.py", "plan.json")},
            annotations=ref["binding"],
            groups=read(WORK / "sealed.json")["groups"],
            files=files,
        ),
    )
    print("scored", len(pred), len(pred) * N)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
