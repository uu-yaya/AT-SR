"""在全部补测预测封存后，按源输入和同一视频配对，形成三张对照表的数据源。"""

from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

from utils.io import need, read, sha
from .grid_entry import PLAN, publish, scope
from .grid_select import DEST, csvout, locked
from .grid_review import rows
from . import grid_supplement as su
from .inputs.build import fingerprint
from .pad_contract import checked_json

LEVELS = PLAN["levels_bp"]
N = su.N
TARGET = DEST / "supplement"
CONDITIONS = {
    "C0": "Clean",
    "C1": "Rand",
    "C2": "Part-5f",
    "C3": "Off-1L",
    "C4": "Off-2L",
    "C7": "Rand + Off-1L",
    "C5": "Rand + Off-2L",
    "C6": "Part-5f + Off-2L",
    "C13": "Off-2L(U)",
    "C14": "Part-20f",
}
DESIGN = {
    "C0": ["Naive-Rep"],
    "C3": ["Naive-Rep", "w/o SCG"],
    "C4": ["Naive-Rep", "w/o SCG"],
    **{c: ["Naive-Rep", "w/o ITRC", "w/o SCG", "w/o OFMR"] for c in ("C7", "C5", "C6")},
    "C14": ["w/o RMFM"],
}


def paired(pred, labels, videos):
    """每个视频一次抽中其全部片段和相同条件下的所有轮次。"""
    by = np.unique(videos)
    need(len(by) == 16, "Test video count")
    indices = np.random.Generator(
        np.random.PCG64(PLAN["fixed"]["bootstrap_video_seed"])
    ).integers(0, len(by), size=(10000, len(by)))
    denom = np.array([(videos == v).sum() for v in by])[indices].sum(axis=1)
    stats = []
    for c, methods in DESIGN.items():
        for m in methods:
            draws = [0] if c == "C0" else [1, 2, 3]
            b = np.array([pred[c, d, su.FULL] == labels for d in draws])
            a = np.array([pred[c, d, m] == labels for d in draws])
            diff = b.astype(int) - a.astype(int)
            counts = np.array([diff[:, videos == v].sum() for v in by])
            samples = 100 * counts[indices].sum(axis=1) / (denom * len(draws))
            lo, hi = np.quantile(samples, [0.025, 0.975], method="linear")
            stats.append(
                dict(
                    condition=CONDITIONS[c],
                    method=m,
                    draws=len(draws),
                    n=diff.size,
                    full_correct=int(b.sum()),
                    other_correct=int(a.sum()),
                    full_pct=100 * b.mean(),
                    other_pct=100 * a.mean(),
                    delta_pp=100 * int(diff.sum()) / diff.size,
                    PF=int((diff > 0).sum()),
                    NF=int((diff < 0).sum()),
                    low_pp=lo,
                    high_pp=hi,
                    **{
                        f"delta_{d}_pp": 100 * x.mean()
                        for d, x in zip(draws, diff, strict=True)
                    },
                )
            )
    return stats


def score_one(x, k, final, seal_sha):
    out, a, t, idx = su.base(x, k)
    saved = DEST / out.name
    review = checked_json(saved / "review.json", final["reviews"][out.name])
    table = "汇总/02_全部识别版本.csv"
    need(
        sha(saved / table) == review["verified_files"][table],
        "Modified original counts",
    )
    records = {q["输入版本"]: q for q in rows(saved / table)}
    ref = checked_json(out / "recognition/binding.json", review["binding"])
    scores = checked_json(
        saved / "network-output/final.json",
        review["verified_files"]["network-output/final.json"],
    )
    keys = ref["keys"]
    labels = np.asarray(ref["labels"])
    need(
        len(set(map(tuple, keys))) == len(labels) == N
        and len(records) == 99
        and ref["approval"] == review["verified_files"]["network-output/final.json"],
        "Reference",
    )
    versions = {}
    seen = {}
    tokens = {}
    counts = []

    def add(c, d, m, doc, source):
        pred = np.asarray([r["prediction"] for r in doc["rows"]])
        ids = [r["member"] for r in doc["rows"]]
        need(
            len(set(ids)) == N
            and tokens.setdefault((c, d), ids) == ids
            and (c, d, m) not in versions,
            "Member order",
        )
        need(
            np.array_equal(np.argmax([r["scores"] for r in doc["rows"]], axis=1), pred),
            "Argmax",
        )
        for hid, p in zip(doc["inputs"], pred, strict=True):
            need(
                seen.setdefault(hid, p) == p,
                "Inconsistent prediction for identical input",
            )
        versions[c, d, m] = pred
        counts.append(
            dict(
                bp=k,
                condition=c,
                draw=d,
                method=m,
                correct=int((labels == pred).sum()),
                n=N,
                source=source,
            )
        )

    for name, (m, c, d) in idx["allocation"]["all"].items():
        raw = checked_json(
            out / "network-output" / (fingerprint(name) + ".json"), scores["pins"][name]
        )
        add(c, d or 0, m, raw, "Formal")
        need(
            versions[c, d or 0, m].tolist() == ref["pred"][name]
            and counts[-1]["correct"] == int(records[name]["判对"]),
            "Formal pairing",
        )
    folder = out / "supplement"
    seal = checked_json(folder / "seal.json", seal_sha)
    need(
        seal["bp"] == k
        and seal["tau"] == t
        and seal["spec"] == sha(su.SPEC)
        and seal["code"] == sha(su.__file__)
        and seal["selection"] == locked(out) == final["selection"]
        and seal["epoch"] == 41
        and seal["model"] == scores["origin"]["model_sha256"]
        and seal["pairs"] == su.formal_pad.PAIRS["test"]
        and len(seal["pins"]) == 10,
        "Selection or source drift",
    )
    for c, d in [("C5", 1), *su.KEYS]:
        name = su.pairs.version_key(c, d)
        doc = checked_json(folder / (name + ".json"), seal["pins"][name])
        su.validate(doc, out, idx, c, d, t)
        for m, extra in doc["predictions"].items():
            add(c, d, m, extra, "supplement")
    need(len(versions) == 120 and len(counts) == 120, "Combined recognition matrix")
    stats = paired(versions, labels, np.asarray(keys)[:, 0])
    out_pin = publish(
        TARGET / (out.name + ".json"),
        dict(
            bp=k,
            selection=seal["selection"],
            formal_review=final["reviews"][out.name],
            roster=fingerprint([keys, ref["labels"]]),
            prediction_seal=seal_sha,
            reference=review["binding"],
            seal=seal,
            distinct_inputs=len(seen),
            counts=counts,
            contrasts=stats,
        ),
    )
    print("checked", k, len(counts), len(stats), flush=True)
    return out_pin, counts, stats, fingerprint([keys, ref["labels"]])


def aggregate(x):
    final = read(DEST / "final.json")
    pins = {k: sha(scope(k)[0] / "supplement/seal.json") for k in LEVELS}
    need(
        final["selection"] == su.CONF["selection"] and len(final["reviews"]) == 11,
        "Incomplete Formal",
    )
    counts = []
    comp = []
    roster = set()
    verified = {}
    for k in LEVELS:
        pin, rows_k, stats, identity = score_one(x, k, final, pins[k])
        counts.extend(rows_k)
        for r in stats:
            comp.append(
                {
                    "bp": k,
                    **r,
                    **{f"delta_{d}_pp": r.get(f"delta_{d}_pp") for d in range(4)},
                }
            )
        roster.add(identity)
        verified[str(k)] = pin
    need(len(roster) == 1 and len(counts) == 1320, "Cross-arm roster")
    matrices = defaultdict(dict)
    for r in comp:
        matrices[r["condition"], r["method"]][r["bp"]] = r
    delta = [
        dict(condition=c, **{f"{k / 100:g}%": r[k]["delta_pp"] for k in LEVELS})
        for (c, m), r in matrices.items()
        if m == "Naive-Rep"
    ]
    need(len(delta) == 6, "Table C")
    publish(
        TARGET / "final.json",
        dict(
            selection=final["selection"],
            base=sha(DEST / "final.json"),
            definition=sha(su.SPEC),
            arms=verified,
            test_clips=N,
            new_versions=len(su.JOBS) * len(LEVELS),
            new_predictions=N * len(su.JOBS) * len(LEVELS),
            counts=csvout("recognition_rounds", counts),
            paired=csvout("supplement_paired", comp),
            naive=csvout("table_C", delta),
            code=sha(__file__),
        ),
    )


if __name__ == "__main__":
    aggregate(Path(sys.argv[1]).resolve())
