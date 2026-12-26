"""只读验证集并锁定选档。全精度以计数和有理数排序。"""

import csv
from collections import Counter, defaultdict
from fractions import Fraction
from io import StringIO
from pathlib import Path
import statistics
from utils.io import read, sha, need
from .grid_entry import PLAN, WORK, HERE, scope, publish
from .pad_contract import checked_json
from .inputs.build import fingerprint

CFG = PLAN["select"]
CS = CFG["conditions"]
N = CFG["n"]
FULL = CFG["method"]
DEST = HERE / "results"
VERSIONS = ["C0"] + [f"{c}-{r}" for c in CS for r in CFG["draws"]]


def csvout(name, rows):
    DEST.mkdir(exist_ok=True)
    s = StringIO()
    w = csv.DictWriter(s, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    target = DEST / (name + ".csv")
    body = s.getvalue().encode("utf-8-sig")
    if target.exists():
        need(target.read_bytes() == body, "CSV content changed " + name)
    else:
        target.write_bytes(body)
    return sha(target)


def key(row):
    return row["correct"], row["c0_correct"], -Fraction(row["changed"], row["observed"])


def winner(rows):
    best = max(map(key, rows))
    return sorted(
        [r["bp"] for r in rows if key(r) == best],
        key=lambda k: (abs(k - PLAN["reference_bp"]), k),
    )


def verify_arm(k):
    out, a, t = scope(k)
    root = out / "validation"
    d = read(root / "summary.json")
    seal = checked_json(root / "sealed.json", d["seal"])
    registration = read(WORK / "registration.json")
    need(
        d["tau"] == seal["tau"] == t
        and seal["model"] == registration["model"]
        and seal["epoch"] == 41
        and seal["seeds"] == PLAN["fixed"]["protocol_seeds"]
        and seal["code"] == sha(Path(__file__).with_name("grid_validation.py"))
        and set(d["versions"]) == set(seal["pins"]) == set(VERSIONS)
        and sha(root / "clips.csv") == d["clips_sha256"]
        and d["predictions"] == 23 * N,
        "Wrong validation run",
    )
    ids = {}
    counts = Counter()
    changes = Counter()
    votes = defaultdict(list)
    clip_keys = set()
    with (root / "clips.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            v, m = r["version"], r["method"]
            ident = (int(r["video"]), int(r["anchor"]))
            need((v, m, ident) not in clip_keys, "Duplicated validation clip")
            clip_keys.add((v, m, ident))
            if m != FULL:
                continue
            outcome = int(r["prediction"] == r["label"])
            need(outcome == int(r["correct"]), "Wrong validation score")
            counts[v] += outcome
            if v == "C0":
                changes["changed"] += int(r["c0_changed"])
                changes["observed"] += int(r["c0_observed"])
            votes[v].append((ident, int(r["label"]), r["token"], int(r["prediction"])))
    need(
        len(clip_keys) == 23 * N and len(set(t[0][0] for t in votes["C0"])) == 8,
        "Validation coverage",
    )
    roster = [x[:2] for x in votes["C0"]]
    metrics = []
    for v in VERSIONS:
        doc = checked_json(root / "predictions" / (v + ".json"), seal["pins"][v])
        if v == "C0":
            tr = doc["traces"]
            need(
                len(tr) == N
                and changes["changed"] == sum(i["methods"][FULL]["changed"] for i in tr)
                and changes["observed"] == sum(i["observed"] for i in tr),
                "C0 sealed counts",
            )
        ids[v] = doc["inputs"]
        inputs = checked_json(root / "inputs" / (v + ".json"), ids[v])
        z = d["versions"][v][FULL]
        need(
            [q[:2] for q in votes[v]] == roster
            and len(votes[v]) == z["n"] == N
            and counts[v] == z["correct"]
            and doc["tau"] == t
            and len(inputs) == N,
            "Unpaired validation results",
        )
        for row, inp, (_, _, token, cls) in zip(
            doc["predictions"][FULL]["rows"], inputs, votes[v], strict=True
        ):
            need(
                row["member"] == token == inp["token"]
                and row["prediction"] == cls
                and max(range(8), key=row["scores"].__getitem__) == cls,
                "Wrong sealed validation prediction",
            )
        metrics.append(
            dict(
                bp=k,
                version=v,
                **{
                    j: z[j]
                    for j in [
                        "correct",
                        "n",
                        "accuracy",
                        "tp",
                        "offsets",
                        "alarms",
                        "untouched",
                        "untouched_alarms",
                        "recall",
                        "precision",
                        "f1",
                        "uar",
                        "nme_off",
                    ]
                },
            )
        )
    c0 = d["methods"][FULL]["C0"]
    need(
        changes["changed"] == c0["changed"]
        and changes["observed"] == c0["observed"] == 3147380,
        "C0 UMR",
    )
    total = sum(counts[v] for v in VERSIONS[1:])
    row = dict(
        bp=k,
        alpha_pct=k / 100,
        tau=t,
        correct=total,
        n=15 * N,
        mca_pct=100 * total / (15 * N),
        c0_correct=counts["C0"],
        c0_mca_pct=100 * counts["C0"] / N,
        changed=c0["changed"],
        observed=c0["observed"],
        umr_pct=c0["umr"] * 100,
        c0_uar_pct=c0["uar"] * 100,
    )
    row.update(
        {
            c + "_pct": sum(counts[f"{c}-{r}"] for r in (1, 2, 3)) * 100 / (3 * N)
            for c in CS
        }
    )
    for s in ("recall", "precision", "f1", "uar", "nme_off"):
        vals = [q[s] for q in metrics[1:] if q[s] is not None]
        row[s] = statistics.mean(vals) if vals else None
    ref = dict(
        versions=ids,
        roster=fingerprint([[list(i), y] for i, y in roster]),
        device=seal["device"],
        model=seal["model"],
        classes=seal["classes"],
        manifest=seal["manifest"],
    )
    return row, ref, metrics


def freeze():
    rows = []
    detail = []
    ref = None
    pins = {}
    for k in PLAN["levels_bp"]:
        row, identity, metrics = verify_arm(k)
        if ref is None:
            ref = identity
        need(ref == identity, "Inputs changed between arms")
        rows.append(row)
        detail.extend(metrics)
        out, _, _ = scope(k)
        pins[str(k)] = {
            f: sha(out / f)
            for f in (
                "validation/summary.json",
                "pad/calibration.json",
                "validation/sealed.json",
                "validation/clips.csv",
            )
        }
    chosen = winner(rows)
    rows.sort(
        key=lambda r: (*key(r), -abs(r["bp"] - PLAN["reference_bp"]), -r["bp"]),
        reverse=True,
    )
    base = next(r for r in rows if r["bp"] == PLAN["reference_bp"])
    for r in rows:
        r["vs_base_pp"] = 100 * (r["correct"] - base["correct"]) / r["n"]
    files = {
        "validation.csv": csvout("validation", rows),
        "validation_rounds.csv": csvout("validation_rounds", detail),
    }
    frozen = dict(
        scope="validation only",
        rule=CFG,
        plan=sha(HERE / "plan.json"),
        training=sha(WORK / "registration.json"),
        identity=ref,
        arms=pins,
        files=files,
        tied_bp=chosen,
        selected_bp=chosen[0],
        selected_tau=scope(chosen[0])[2],
        selection_code=sha(__file__),
    )
    pin = publish(DEST / "selection.json", frozen)
    publish(WORK / "selection.lock", {"sha256": pin})
    print("SELECTION", pin, chosen, rows[0], flush=True)


def locked(out):
    lock = read(WORK / "selection.lock")
    d = checked_json(DEST / "selection.json", lock["sha256"])
    need(
        sha(HERE / "plan.json") == d["plan"]
        and d["selection_code"] == sha(__file__)
        and d["training"] == sha(WORK / "registration.json")
        and all(sha(DEST / name) == h for name, h in d["files"].items()),
        "Selection changed",
    )
    k = int(out.name[2:])
    need(
        out == scope(k)[0]
        and all(sha(out / f) == h for f, h in d["arms"][str(k)].items()),
        "Unregistered arm",
    )
    return lock["sha256"]


if __name__ == "__main__":
    freeze()
