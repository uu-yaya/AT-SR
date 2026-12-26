"""从封存分数、原始活动标注和 C0 观测独立核对 11 档。无模型调用。

python -B -m utils.experiment.grid_audit <原 Formal 归档> [--available]
--available 仅检查已有单档回执，不发布全量结论。
"""

import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np

from .formal_pairs import iter_public

ROOT = Path(__file__).resolve().parents[2] / "experiments/alarm_grid"
WORK, OUT = ROOT / "workdir", ROOT / "results"
CS = [f"C{i}" for i in range(3, 8)]
LEVELS = [10, 20, 35, 50, 60, 70, 80, 90, 100, 150, 200]
CLASSES = [
    "r_set",
    "l_set",
    "r_spike",
    "l_spike",
    "r_pass",
    "l_pass",
    "r_winpoint",
    "l_winpoint",
]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def binary(path, pin=None):
    body = path.read_bytes()
    if pin is not None:
        require(sha256(body).hexdigest() == pin, str(path))
    return body


def read(path, pin=None):
    return json.loads(binary(path, pin))


def digest(path):
    return sha256(binary(path)).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def compare(row, values, label):
    for key, x in values.items():
        require(isclose(float(row[key]), x, rel_tol=0, abs_tol=1e-10), f"{label} {key}")


def raw(x, split, training):
    """用清单定位原始标注、C0 窗口和分母，独立核对视频与片段次序。"""
    p = x / "pairs"
    pin = read(p / "pins" / f"{split}.json", training["pairs"][split])
    reg = read(p / "source/audit.json", pin["source"])
    desc = reg["splits"][split]
    roster = read(p / "source" / f"{split}.json", desc["roster"])
    keys = [(r["video"], r["anchor"]) for r in roster]
    truth = {}
    for v in sorted(desc["videos"]):
        path = Path(reg["raw"]) / "videos" / str(v) / "annotations.txt"
        for line in (
            binary(path, reg["annotation_keys"][str(v)]["sha256"]).decode().splitlines()
        ):
            name, action, *_ = line.split()
            key = v, int(name.removesuffix(".jpg"))
            require(key not in truth, "duplicated clip")
            truth[key] = CLASSES.index(action.replace("-", "_"))
    n = 773 if split == "validation" else 1337
    require(len(keys) == n and sorted(truth) == keys and not reg["synthetic"], split)
    obs = list(iter_public(p, split, "C0", None))
    for item, r in zip(obs, roster, strict=True):
        require(
            item["observed"].shape[0] == 20
            and item["anchor"] == r["anchor"]
            and item["observed"].sum() == r["observed"],
            "C0 observed",
        )
    return dict(
        keys=keys,
        labels=[truth[k] for k in keys],
        obs=obs,
        denominator=sum(r["observed"] for r in roster),
        n=n,
    )


def predictions(rows, tokens):
    a = np.asarray([r["scores"] for r in rows])
    y = a.argmax(axis=1)
    require(
        a.shape == (len(tokens), 8)
        and np.isfinite(a).all()
        and [r["member"] for r in rows] == tokens
        and len(set(tokens)) == len(tokens)
        and [r["prediction"] for r in rows] == y.tolist(),
        "argmax or token mismatch",
    )
    return y


def count_matrix(pred, data):
    y = np.asarray(data["labels"])
    cube = np.asarray([[pred[f"AT-SR:{c}:{d}"] == y for d in (1, 2, 3)] for c in CS])
    require(cube.shape == (5, 3, len(y)), "missing rounds")
    return cube, int((pred["AT-SR:C0"] == y).sum())


def validation(w, data, choice, bp, tau):
    pins = choice["arms"][str(bp)]
    for name, pin in pins.items():
        require(digest(w / name) == pin, name)
    v = w / "validation"
    seal = read(v / "sealed.json")
    summary = read(v / "summary.json")
    require(
        seal["tau"] == tau
        and seal["model"] == choice["identity"]["model"]
        and seal["epoch"] == 41
        and seal["classes"] == CLASSES,
        "validation setup",
    )
    pred = {}
    changed = 0
    for key, pin in seal["pins"].items():
        doc = read(v / "predictions" / f"{key}.json", pin)
        require(
            doc["inputs"] == choice["identity"]["versions"][key] and doc["tau"] == tau,
            key,
        )
        identities = read(v / "inputs" / f"{key}.json", doc["inputs"])
        tokens = [i["token"] for i in identities]
        require(
            len(tokens) == len(data["labels"])
            and tokens == [i["token"] for i in doc["traces"]],
            key,
        )
        for method, item in doc["predictions"].items():
            name = method + ":" + key.replace("-", ":")
            pred[name] = predictions(item["rows"], tokens)
            counts = summary["versions"][key][method]
            require(
                int((pred[name] == data["labels"]).sum()) == counts["correct"], name
            )
        if key == "C0":
            for tr, obs in zip(doc["traces"], data["obs"], strict=True):
                mask = np.asarray(tr["alarm"], dtype=int)
                target = tr["methods"]["AT-SR"]
                require(
                    obs["token"] == tr["token"] and obs["observed"].ravel()[mask].all(),
                    "C0 validation",
                )
                d = obs["xy"].reshape(-1, 2)[mask] - np.asarray(
                    target["alarm_xy"]
                ).reshape(-1, 2)
                moved = int((np.linalg.norm(d, axis=1) > 1e-6).sum())
                require(moved == target["changed"], "C0 validation distance")
                changed += moved
    require(len(pred) == 23, "wrong validation matrix")
    return (*count_matrix(pred, data), changed)


def test(w, data, selhash, model, pin=None):
    res = OUT / w.name
    report = read(res / "review.json", pin)
    net = read(
        res / "network-output/final.json",
        report["verified_files"]["network-output/final.json"],
    )
    require(
        report["selection"] == selhash
        and report["model"] == net["origin"]["model_sha256"] == model,
        "wrong test identity",
    )
    idx = read(w / "network-input/index.json", net["origin"]["input_index"])
    bound = read(w / "recognition/binding.json", report["binding"])
    require(
        bound["labels"] == data["labels"]
        and bound["classes"] == CLASSES
        and [tuple(k) for k in bound["keys"]] == data["keys"],
        "test labels",
    )
    directory = w / "network-input"
    seals = {k: read(directory / k / "seal.json", h) for k, h in idx["pins"].items()}
    rows = table(res / "汇总/02_全部识别版本.csv")
    correct = {r["输入版本"]: int(r["判对"]) for r in rows}
    require(
        len(rows) == len(correct) == 99 and correct.keys() == net["pins"].keys(),
        "test matrix",
    )
    pred = {}
    for name, h in net["pins"].items():
        key = sha256(json.dumps(name).encode()).hexdigest()
        doc = read(w / "network-output" / f"{key}.json", h)
        version = name.split(":", 1)[1].replace(":", "-")
        pred[name] = predictions(doc["rows"], seals[version]["tokens"])
        require(
            pred[name].tolist() == bound["pred"][name]
            and int((pred[name] == data["labels"]).sum()) == correct[name],
            name,
        )
    trace = directory / "C0/trace.jsonl.gz"
    require(digest(trace) == seals["C0"]["trace"], "C0 trace")
    changed = 0
    with gzip.open(trace, "rt") as traces:
        for line, obs in zip(traces, data["obs"], strict=True):
            r = json.loads(line)
            m = r["methods"]["AT-SR"]
            require(
                obs["token"] == r["token"]
                and sha256(obs["observed"].tobytes()).hexdigest() == r["observed"]
                and m["filled"] == 0
                and 0 <= m["moved"] <= m["accepted"]
                and (m["moved"] == 0 or m["xoff"] != r["window"]),
                "C0 test movements",
            )
            changed += m["moved"]
    u = next(
        q
        for q in table(res / "local-metrics/tables/unperturbed.csv")
        if q["method"] == "AT-SR"
    )
    compare(
        u,
        dict(changed=changed, n=data["denominator"], umr=changed / data["denominator"]),
        "C0 test",
    )
    return (*count_matrix(pred, data), changed)


def recalculate(rawdata, cube, c0, changed):
    return dict(
        correct=int(cube.sum()),
        n=cube.size,
        mca_pct=100 * cube.mean().item(),
        c0_mca_pct=100 * c0 / rawdata["n"],
        umr_pct=100 * changed / rawdata["denominator"],
        **{
            c + "_pct": 100 * piece.mean().item()
            for c, piece in zip(CS, cube, strict=True)
        },
    )


def contrasts(data, ref, best, path):
    rows = table(path)
    videos = np.array([v for v, _ in data["keys"]])
    groups = np.unique(videos)
    draws = np.random.default_rng(1945999976).integers(
        len(groups), size=(10000, len(groups))
    )
    frequency = (draws[:, :, None] == np.arange(len(groups))).sum(axis=1)
    require([r["condition"] for r in rows] == [*CS, "C3-C7"], "paired conditions")
    for j, row in enumerate(rows):
        index = j if j < len(CS) else slice(None)
        old, new = (
            ref[index].reshape(-1, len(videos)),
            best[index].reshape(-1, len(videos)),
        )
        pf, nf = int((~old & new).sum()), int((old & ~new).sum())
        by_video = [
            new[:, videos == v].sum() - old[:, videos == v].sum() for v in groups
        ]
        sizes = [old[:, videos == v].size for v in groups]
        bootstrap = 100 * (frequency @ by_video) / (frequency @ sizes)
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        compare(
            row,
            dict(
                base_pct=100 * old.mean(),
                selected_pct=100 * new.mean(),
                PF=pf,
                NF=nf,
                n=old.size,
                delta_pp=100 * (pf - nf) / old.size,
                low_pp=low,
                high_pp=high,
            ),
            row["condition"],
        )
    return dict(
        PF=pf,
        NF=nf,
        n=old.size,
        delta_pp=100 * (pf - nf) / old.size,
        low_pp=low,
        high_pp=high,
    )


def audit(x, partial):
    lock = read(OUT / "selection.lock")["sha256"]
    choice = read(OUT / "selection.json", lock)
    training = read(OUT / "training.json", choice["training"])
    plan = read(ROOT / "plan.json", choice["plan"])
    require(
        plan["levels_bp"] == LEVELS
        and plan["reference_bp"] == 50
        and choice["scope"] == "validation only"
        and training["model"] == choice["identity"]["model"],
        "selection source",
    )
    val = raw(x, "validation", training)
    vrows = {int(r["bp"]): r for r in table(OUT / "validation.csv")}
    totals = {}
    vdata = {}
    for bp in LEVELS:
        w = WORK / f"bp{bp:03d}"
        tau = training["levels"][str(bp)]["tau"]
        cube, c0, moved = validation(w, val, choice, bp, tau)
        vdata[bp] = cube
        metric = recalculate(val, cube, c0, moved)
        metric.update(
            c0_correct=c0, changed=moved, observed=val["denominator"], tau=tau
        )
        compare(vrows[bp], metric, w.name)
        totals[bp] = dict(validation=metric)

    def priority(bp):
        t = totals[bp]["validation"]
        return (t["correct"], t["c0_correct"], -Fraction(t["changed"], t["observed"]))

    top = max(LEVELS, key=priority)
    require(
        [k for k in LEVELS if priority(k) == priority(top)]
        == choice["tied_bp"]
        == [top]
        and top == choice["selected_bp"]
        and choice["selected_tau"] == totals[top]["validation"]["tau"],
        "selected threshold",
    )
    val_difference = contrasts(
        val, vdata[50], vdata[top], OUT / "validation_paired.csv"
    )
    print("Validation verified", top, val_difference, flush=True)
    final = None if partial else read(OUT / "final.json")
    if final:
        require(
            final["selection"] == lock
            and final["test"] == digest(OUT / "test.csv")
            and final["contrast"] == digest(OUT / "paired.csv"),
            "final selection",
        )
        trows = {int(r["bp"]): r for r in table(OUT / "test.csv")}
    data = raw(x, "test", training)
    require(
        {k[0] for k in val["keys"]}.isdisjoint(k[0] for k in data["keys"]),
        "split overlap",
    )
    tdata = {}
    for bp in LEVELS:
        w = WORK / f"bp{bp:03d}"
        if partial and not (OUT / w.name / "review.json").exists():
            continue
        pin = final["reviews"][w.name] if final else None
        cube, c0, moved = test(w, data, lock, training["model"], pin)
        metric = recalculate(data, cube, c0, moved)
        if final:
            compare(trows[bp], metric, w.name)
        totals[bp]["test"] = dict(
            metric, c0_correct=c0, changed=moved, observed=data["denominator"]
        )
        tdata[bp] = cube
        print("Test verified", bp, metric["correct"], moved, flush=True)
    if partial:
        print("Read-only partial audit", len(tdata))
        return
    diff = contrasts(data, tdata[50], tdata[top], OUT / "paired.csv")
    evidence = dict(
        status="passed",
        scope="Original 99 test versions and 23 validation versions per arm",
        source=digest(Path(__file__)),
        selection=lock,
        final=digest(OUT / "final.json"),
        validation_source="Original activity labels and argmax of sealed scores; C0 distance > 1e-6 pixels",
        test_source="Original activity labels and argmax of sealed scores; C0 moved from sealed per-clip traces",
        selected_bp=top,
        validation_difference=val_difference,
        test_difference=diff,
        validation_predictions=len(LEVELS) * 23 * val["n"],
        test_predictions=len(LEVELS) * 99 * data["n"],
        per_bp=totals,
    )
    path = OUT / "audit.json"
    if path.exists():
        require(read(path) == json.loads(json.dumps(evidence)), "conflicting audit")
    else:
        with path.open("x") as f:
            json.dump(evidence, f, indent=2, allow_nan=False)
            f.write("\n")
    print("Audit passed", diff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    audit(args.archive, args.available)
