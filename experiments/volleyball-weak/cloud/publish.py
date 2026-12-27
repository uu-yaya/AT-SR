"""从已通过独立复验的 WS-41 回传导出统计表。仅读 JSON 和摘要，不再加载样本或模型。"""

import argparse
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import fmean, stdev

FROZEN = Path(__file__).resolve().parents[1] / "frozen"
STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
TEST = 1337
VALID = 773
CODES = [f"{i:03b}" for i in range(8)]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def same(x, y):
    return number(x) and isclose(x, y, abs_tol=1e-11, rel_tol=1e-11)


def count(x, n=TEST):
    return type(x) is int and 0 <= x <= n


def checked(path, expected):
    need(path.is_file() and not path.is_symlink(), f"Missing or aliased {path.name}")
    raw = path.read_bytes()
    stamp = sha256(raw).hexdigest()
    need(expected is None or stamp == expected, f"Digest mismatch: {path.name}")
    return json.loads(raw), stamp


def draws(c):
    return [0] if c == "C0" else [1, 2, 3]


def load(root, audit):
    need(re.fullmatch("[0-9a-f]{64}", root.name), "Invalid release ID")
    need(
        audit.parent.resolve() == root and audit.match("final-*.json"),
        "Expected local final audit",
    )
    freeze, _ = checked(FROZEN / "verification.json", STAMP)
    plan, _ = checked(FROZEN / "protocol.json", freeze["protocol_sha256"])
    report, audit_id = checked(audit, None)
    need(
        report["schema"] == "ws41.cloud.audit.v1"
        and report["verification"] == STAMP
        and report["test_labels_opened"] is True
        and report["review_required"] is False
        and report["predictions"]["flip_review_count"] == 0
        and "scoring" in report,
        "Final audit incomplete or review pending",
    )
    tr, pred, sc = (report[k] for k in ("training", "predictions", "scoring"))
    need(
        (
            tr["epochs"],
            tr["validation_clips"],
            pred["clips"],
            pred["versions"],
            pred["comparison_rows"],
            sc["comparisons"],
            sc["summaries"],
            sc["three_states"],
            sc["bootstrap"],
        )
        == (65, VALID, TEST, 218, 351, 125, 78, 171, 10000),
        "Audit coverage mismatch",
    )
    folder = root / "predict"
    runs = folder / "runs"
    for path in (folder, runs, runs / "train", runs / "predict", root / "score"):
        need(path.is_dir() and not path.is_symlink(), "Invalid return directory")
    marker = folder / "remote.sha256"
    need(marker.is_file() and not marker.is_symlink(), "Missing return digest")
    manifest, return_id = checked(
        folder / "predict-return.json", marker.read_text().strip()
    )
    need(
        manifest["schema"] == "ws41.return.v1"
        and manifest["core"] == root.name
        and manifest["phase"] == "predict",
        "Return belongs to another run",
    )
    files = manifest["files"]
    need(
        all(re.fullmatch("[0-9a-f]{64}", v) for v in files.values())
        and re.fullmatch("[0-9a-f]{64}", sc["scores_sha256"]),
        "Invalid return or scoring digest",
    )

    def receipt(name):
        return checked(runs / name, files[name])[0]

    cloud = receipt("predict-audit.json")
    need(
        cloud["test_labels_opened"] is False
        and cloud["review_required"] is False
        and all(
            cloud[k] == report[k]
            for k in ("schema", "verification", "training", "predictions")
        ),
        "Cloud and local audits differ",
    )
    trained = receipt("train/trained.json")
    setup = receipt("train/setup.json")
    epochs = receipt("train/epochs.json")
    seal = receipt("predict/seal.json")
    data, _ = checked(root / "score/scores.json", sc["scores_sha256"])
    need(
        tr["trained_sha256"] == files["train/trained.json"] == seal["training"]
        and tr["setup_sha256"] == files["train/setup.json"] == trained["setup_sha256"]
        and tr["epochs_sha256"]
        == files["train/epochs.json"]
        == trained["epochs_sha256"]
        and tr["best_epoch"] == trained["best_epoch"]
        and tr["model_sha256"]
        == files["train/model.pt"]
        == trained["model_sha256"]
        == seal["model"]
        == data["model"]
        and pred["seal_sha256"] == files["predict/seal.json"] == data["seal"]
        and setup["verification"]
        == trained["verification"]
        == seal["verification"]
        == data["verification"]
        == STAMP
        and setup["plan"] == plan["training"],
        "Inconsistent training or scoring identity",
    )
    # 大文件已由两端独立复验，这里仅比对清单中的摘要。
    need(
        set(seal["files"])
        == {"scores.npy", "features.npy", "feature_changes.npy", "feature_equal.npy"}
        and all(files["predict/" + k] == v for k, v in seal["files"].items())
        and all(
            files["train/" + k + ".npy"] == setup[k + "_sha256"]
            for k in ("train", "validation")
        )
        and all(
            files[f"train/epoch-{i:02d}.pt"] == e["checkpoint_sha256"]
            and files[f"train/validation-{i:02d}.npy"] == e["validation_sha256"]
            for i, e in enumerate(epochs, 1)
        ),
        "Manifest does not match audit artifacts",
    )
    classes = plan["training"]["classes"]
    need(
        data["schema"] == "ws41.mpgcn.score.v1"
        and data["review_required"] is False
        and data["flip_review"] == []
        and data["classes"] == seal["classes"] == classes
        and (data["videos"], data["bootstrap"], data["seed"])
        == (16, 10000, plan["controls"]["bootstrap_seed"])
        and seal["schema"] == "ws41.mpgcn.predictions.v1"
        and seal["activity_labels_opened"] is False
        and seal["implementation"]
        == freeze["sources"]["utils/experiment/volleyball_weak/runner/recognition.py"]
        and len(seal["keys"]) == len(set(seal["keys"])) == TEST
        and len({key.split("-")[0] for key in seal["keys"]}) == 16
        and seal["versions"] == plan["versions"]
        and seal["comparisons"]
        == [[c, d, a, b] for c, a, b in plan["comparisons"] for d in draws(c)],
        "Invalid prediction or scoring receipt",
    )
    summary = dict(
        schema="ws41.archive.v1",
        core_sha256=root.name,
        return_sha256=return_id,
        final_audit_sha256=audit_id,
        verification=STAMP,
        protocol=plan["id"],
        protocol_sha256=freeze["protocol_sha256"],
        audited_at=report["time"],
        training=tr,
        predictions=pred,
        scoring=sc,
        review_required=False,
        split=plan["training"]["split"],
        classes=classes,
        metrics=plan["metrics"],
        training_seed=plan["training"]["seed"],
        draw_seeds=plan["seeds"],
        bootstrap_weights_sha256=data["bootstrap_weights"],
    )
    return summary, plan, epochs, data


def curve(epochs, tr):
    need(len(epochs) == 65, "Incomplete training")
    result = []
    for i, entry in enumerate(epochs, 1):
        correct = entry["correct"]
        need(
            entry["setup"] == tr["setup_sha256"]
            and entry["epoch"] == i
            and entry["updates"] == i * 170
            and number(entry["loss"])
            and entry["loss"] >= 0
            and count(correct, VALID),
            "Invalid training curve",
        )
        result.append(
            dict(
                epoch=i,
                updates=entry["updates"],
                train_loss=entry["loss"],
                validation_clips=VALID,
                validation_correct=correct,
                validation_MCA_pct=100 * correct / VALID,
                selected=int(i == tr["best_epoch"]),
            )
        )
    best = max(result, key=lambda r: r["validation_correct"])
    need(
        best["selected"]
        and best["validation_correct"] == tr["validation_correct"]
        and same(tr["validation_MCA"], best["validation_MCA_pct"]),
        "Wrong validation selection",
    )
    return result


def check_distribution(values, mean, sd):
    need(
        same(mean, fmean(values))
        and (same(sd, stdev(values)) if len(values) > 1 else sd is None),
        "Wrong mean or sample standard deviation",
    )


def metrics(plan, data, tables):
    classes = plan["training"]["classes"]
    support = None
    lookup = {}
    for key, row in zip(plan["versions"], data["versions"], strict=True):
        c, d, m = key
        cm = row["confusion"]
        need(
            [row["condition"], row["draw"], row["method"]] == key
            and row["n"] == TEST
            and len(cm) == 8
            and all(len(r) == 8 and all(map(count, r)) for r in cm),
            "Invalid version or confusion matrix",
        )
        totals = list(map(sum, cm))
        support = support or totals
        diag = [cm[i][i] for i in range(8)]
        need(
            totals == support
            and all(totals)
            and sum(totals) == TEST
            and sum(diag) == row["correct"]
            and same(row["MCA"], 100 * sum(diag) / TEST)
            and same(
                row["MPCA"],
                100 * fmean(a / b for a, b in zip(diag, totals, strict=True)),
            ),
            "Inconsistent class support or accuracy",
        )
        lookup[c, d, m] = row
        version = dict(condition=c, draw=d, method=m)
        tables["versions"].append(
            dict(
                **version,
                n=TEST,
                correct=row["correct"],
                MCA_pct=row["MCA"],
                MPCA_pct=row["MPCA"],
            )
        )
        for name, n, cells in zip(classes, totals, cm, strict=True):
            tables["confusion"].append(
                dict(
                    **version,
                    true_class=name,
                    n=n,
                    **{
                        "predicted_" + k: v for k, v in zip(classes, cells, strict=True)
                    },
                )
            )
    groups = dict.fromkeys((c, m) for c, d, m in lookup)
    for (c, m), row in zip(groups, data["summary"], strict=True):
        ds = draws(c)
        need(
            (row["condition"], row["method"], row["rounds"]) == (c, m, len(ds)),
            "Summary mismatch",
        )
        result = dict(condition=c, method=m, rounds=len(ds), clips_per_round=TEST)
        for k in ("MCA", "MPCA"):
            s = row[k]
            need(s["n"] == len(ds), "Missing summary observations")
            check_distribution([lookup[c, d, m][k] for d in ds], s["mean"], s["sd"])
            result[k + "_mean_pct"], result[k + "_sd_pp"] = s["mean"], s["sd"]
        tables["summary"].append(result)
    return lookup


def comparisons(plan, data, lookup, tables):
    counts = ("PF", "NF", "changed", "wrong_to_different_wrong", "changed_features")
    for (c, a, b), row in zip(plan["comparisons"], data["pairs"], strict=True):
        ds = draws(c)
        need(
            (row["condition"], row["A"], row["B"]) == (c, a, b)
            and all(len(row[k]) == len(ds) for k in (*counts, "delta_MCA_pp")),
            "Incomplete pair",
        )
        pair = dict(condition=c, A=a, B=b)
        for i, d in enumerate(ds):
            x, y = [
                lookup[("C0", 0, m) if m == "Clean-Ref" else (c, d, m)] for m in (a, b)
            ]
            stats = {k: row[k][i] for k in counts}
            pf, nf, changed, other, features = stats.values()
            delta = row["delta_MCA_pp"][i]
            need(
                all(map(count, stats.values()))
                and pf + nf + other == changed <= features
                and nf <= x["correct"]
                and pf + other <= TEST - x["correct"]
                and pf - nf == y["correct"] - x["correct"]
                and same(delta, 100 * (pf - nf) / TEST),
                "Inconsistent paired counts",
            )
            tables["pair_rounds"].append(
                dict(
                    **pair,
                    draw=d,
                    n=TEST,
                    A_MCA_pct=x["MCA"],
                    B_MCA_pct=y["MCA"],
                    delta_MCA_pp=delta,
                    **stats,
                )
            )
        check_distribution(row["delta_MCA_pp"], row["mean_pp"], row["std_pp"])
        lo, hi = row["CI95_pp"]
        need(
            number(lo) and number(hi) and -100 <= lo <= hi <= 100,
            "Invalid paired confidence interval",
        )
        tables["pairs"].append(
            dict(
                **pair,
                rounds=len(ds),
                clips_per_round=TEST,
                mean_pp=row["mean_pp"],
                std_pp=row["std_pp"],
                CI95_low_pp=lo,
                CI95_high_pp=hi,
                PF_mean=fmean(row["PF"]),
                NF_mean=fmean(row["NF"]),
            )
        )


def states(data, lookup, tables):
    expected = [k for k in lookup if k[0] not in ("C0", "C14") and k[2] != "Unrepaired"]
    for (c, d, m), row in zip(expected, data["three_states"], strict=True):
        n = row["counts"]
        need(
            (c, d, m) == (row["condition"], row["draw"], row["method"])
            and row["n"] == TEST
            and set(n) == set(CODES)
            and all(map(count, n.values()))
            and sum(n.values()) == TEST
            and row["PF"] == n["001"] + n["101"]
            and row["NF"] == n["010"] + n["110"],
            "Invalid three-state counts",
        )
        for i, key in enumerate(
            (("C0", 0, "Clean-Ref"), (c, d, "Unrepaired"), (c, d, m))
        ):
            need(
                sum(n[k] for k in CODES if k[i] == "1") == lookup[key]["correct"],
                "Inconsistent three-state margins",
            )
        record = dict(condition=c, draw=d, method=m, n=TEST, PF=row["PF"], NF=row["NF"])
        record.update({"n" + k: n[k] for k in CODES})
        for name, k, j in (("recovered", "101", "100"), ("introduced", "110", "111")):
            den = n[k] + n[j]
            value = row[name]
            need(
                value["numerator"] == n[k]
                and value["denominator"] == den
                and (same(value["rate"], n[k] / den) if den else value["rate"] is None)
                and value["reason"] == (None if den else "empty group"),
                "Wrong three-state denominator",
            )
            for field in ("numerator", "denominator", "rate", "reason"):
                record[name + "_" + field] = value[field]
        tables["three_states"].append(record)


def publish(root, audit, output):
    root = root.resolve()
    need(not output.exists() and not output.is_symlink(), "Output already exists")
    need(
        not any(
            output.resolve().is_relative_to(p)
            for p in (root, FROZEN, FROZEN.parents[2] / "data")
        ),
        "Unsafe output directory",
    )
    summary, plan, epochs, data = load(root, audit)
    tables = {
        k: []
        for k in (
            "summary",
            "versions",
            "pairs",
            "pair_rounds",
            "confusion",
            "three_states",
        )
    }
    tables["training"] = curve(epochs, summary["training"])
    lookup = metrics(plan, data, tables)
    comparisons(plan, data, lookup, tables)
    states(data, lookup, tables)
    summary["csv_rows"] = {name: len(rows) for name, rows in tables.items()}
    payload = (
        json.dumps(
            summary, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n"
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (output / (name + ".csv")).open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (output / "audit.json").open("x", encoding="utf-8") as stream:
        stream.write(payload)
    files = ["audit.json", *(name + ".csv" for name in tables)]
    with (output / "SHA256SUMS").open("x", encoding="utf-8") as stream:
        for name in sorted(files):
            print(
                sha256((output / name).read_bytes()).hexdigest(),
                name,
                sep="  ",
                file=stream,
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("root", "audit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(publish(**vars(parser.parse_args())), ensure_ascii=False))
