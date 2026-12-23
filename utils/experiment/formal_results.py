"""F11。只读复评，先核对全部 99 份，再关联测试集群体活动，保留成员级依据。"""

import argparse
import os
from pathlib import Path
import re
from unittest.mock import patch
import numpy as np
import torch
from utils.io import bits, need, sha, now
from utils.readers.volleyball_roster import CLASSES
from utils.readers.volleyball_inventory import TEST
from . import formal_network as nw, formal_features as f, formal_pairs as pairs
from . import preflight_scoring_tables as tab
from . import preflight_scoring_cases as cases
from .scoring import recognition_bootstrap as boot
from .inputs.build import fingerprint
from .pad_contract import checked_bytes, checked_json, key


def protocol(x):
    pins = checked_json(x / "analysis-freeze.json", f.FREEZE)["pins"]
    registry = checked_json(x / "registration.json", pins["registration.json"])
    pin = checked_json(x / "pairs/pins/audit.json", pins["pairs/pins/audit.json"])
    reg = checked_json(x / "pairs/source/audit.json", pin["audit"])
    test = reg["splits"]["test"]
    roster = checked_json(x / "pairs/source/test.json", test["roster"])
    keys = [(z["video"], z["anchor"]) for z in roster]
    need(
        len(keys) == 1337
        and keys == sorted(set(keys))
        and {k[0] for k in keys} == set(TEST) == set(test["videos"])
        and all(
            r["split"] == "test" and r["name"] == f"{v}-{a}"
            for (v, a), r in zip(keys, roster, strict=True)
        )
        and reg["synthetic"] is False,
        "Unrecognized held-out members",
    )
    cfg = tab.config()
    plan = {k: cfg[k] for k in ("draws", "table59a", "table59b", "table61")}
    need(
        plan["draws"] == [1, 2, 3]
        and len(tab.comparisons(plan)) == 12
        and len(plan["table59b"]) == 8,
        "Incorrect paired comparisons",
    )
    return keys, reg, plan, registry["bootstrap"]


def labels(raw, reg, keys):
    need(Path(reg["raw"]).resolve() == raw, "Different scoring source")
    result = {}
    for v in sorted(TEST):
        expected = reg["annotation_keys"][str(v)]
        blob = checked_bytes(
            raw / "videos" / str(v) / "annotations.txt", expected["sha256"]
        )
        members = [a for video, a in keys if video == v]
        need(
            len(blob.splitlines()) == len(members) == expected["count"]
            and fingerprint(members) == expected["keys"],
            "Wrong video",
        )
        for line in blob.splitlines():
            match = re.match(rb"^(\d+)\.jpg\s+([^\s]+)(?:\s|$)", line)
            need(match is not None, "Invalid held-out row")
            anchor = int(match[1])
            label = match[2].decode("ascii").replace("-", "_")
            need(
                anchor in members and (v, anchor) not in result and label in CLASSES,
                "Wrong held-out binding",
            )
            result[v, anchor] = CLASSES.index(label)
    need(sorted(result) == keys, "Held-out coverage mismatch")
    return np.array([result[k] for k in keys], dtype=np.int64)


def sample(spec):
    need(
        spec
        == dict(
            draws=10000,
            generator="PCG64",
            numpy=np.__version__,
            quantile="linear",
            reuse="paired",
            seed=1945999976,
            tails=[0.025, 0.975],
            unit="video",
            videos=16,
        ),
        "Unregistered bootstrap",
    )
    indices = np.random.Generator(np.random.PCG64(spec["seed"])).integers(
        16, size=(10000, 16), dtype=np.int64
    )
    weight = np.stack([np.bincount(row, minlength=16) for row in indices])
    return indices, weight


def intervals(cfg, spec, y, pred, videos, tables):
    idx, mult = sample(spec)
    cols = sorted(set(videos))
    need(len(cols) == 16, "Wrong video count")
    rows = [r for r in tables["table59b"] if r["condition"] in ("C5", "C6")] + tables[
        "table62"
    ]
    need(
        [(r["condition"], r["method"]) for r in rows] == tab.comparisons(cfg),
        "Bad comparison list",
    )
    a = np.empty((len(y), 12, 3), bool)
    b = np.empty_like(a)
    for j, row in enumerate(rows):
        c, m = row["condition"], row["method"]
        for i, (d, q) in enumerate(zip([1, 2, 3], row["rounds"], strict=True)):
            need(
                q["draw"] == d
                and (q["a"], q["b"]) == (tab.name(m, c, d), tab.name(tab.FULL, c, d)),
                "Wrong direction or draw",
            )
            a[:, j, i] = pred[q["a"]] == y
            b[:, j, i] = pred[q["b"]] == y
    stats = boot.both(a, b, videos, idx, mult, cols)
    den = stats["sample_size"] * 3
    support = np.stack(
        [np.bincount(y[np.array(videos) == v], minlength=8) for v in cols]
    )
    for j, row in enumerate(rows):
        for i, q in enumerate(row["rounds"]):
            for side, field in [("a", "left"), ("b", "right")]:
                need(
                    stats[side + "_correct"][:, j, i].tolist()
                    == [v[field] for v in q["videos"]],
                    "Wrong video counts",
                )
        low, high = boot.endpoints(stats["clip_net"][:, j], den)
        need(
            (low, high) == boot.independent(stats["weighted_net"][:, j], den)
            and np.allclose(
                [float(low), float(high)],
                np.quantile(
                    stats["difference_pp"][:, j], [0.025, 0.975], method="linear"
                ),
                rtol=0,
                atol=1e-11,
            ),
            "Inconsistent paired interval",
        )
        row["ci95"] = dict(
            low=float(low),
            high=float(high),
            bounds=[str(low), str(high)],
            direction=boot.direction(low, high),
        )
    arrays = dict(indices=idx, multiplicities=mult, **stats)
    evidence = dict(
        settings=spec,
        videos=cols,
        order=[list(item) for item in tab.comparisons(cfg)],
        missing_classes=int(np.count_nonzero((mult @ support == 0).any(1))),
        digests={k: bits(v) for k, v in arrays.items()},
    )
    return arrays, evidence


def validate_totals(report, labels, pred):
    n = len(labels)
    need(
        len(pred) == 99
        and len(report["table60"]) == 24
        and len(report["table59a"]) == 9,
        "Incomplete results",
    )
    for row in report["table59b"] + report["table62"] + report["auxiliary"]:
        for r in row["rounds"]:
            a, b = pred[r["a"]], pred[r["b"]]
            need(
                r["pf"] - r["nf"]
                == r["net"]
                == int((b == labels).sum()) - int((a == labels).sum())
                and r["pf"] + r["nf"] + r["wrong_to_wrong"]
                == r["changed"]
                == int((a != b).sum())
                and abs(100 * r["net"] / n - r["pp"]) < 1e-11,
                "Wrong predictive flips",
            )
    for r in report["table60"]:
        need(sum(r["counts"].values()) == n, "Incomplete state decomposition")
    for r in report["table59a"]:
        for t in r["rounds"]:
            need(
                t["full_minus_raw"]["net"]
                == t["full_minus_raw"]["pf"] - t["full_minus_raw"]["nf"],
                "Inconsistent gain",
            )
    figures = report["figure17"]
    for panel in figures.values():
        need(
            all(r is None or abs(sum(r) - 1) < 1e-12 for r in panel["rows"]),
            "Invalid row percentages",
        )


def align(x, keys, sealed):
    alloc = nw.obs.index(x)["allocation"]
    for k, group in f.plan(x)[1].items():
        _, c, d = alloc["all"][group["AT-SR"]]
        members = list(group.values())
        for j, (q, z) in enumerate(
            zip(keys, pairs.iter_truth(x / "pairs", "test", c, d), strict=True)
        ):
            need(
                q == (z["video"], z["anchor"])
                and all(sealed[m][j]["member"] == z["token"] for m in members),
                "Wrong test key",
            )


def scores(x, approval):
    root = x / "recognition"
    root.mkdir(exist_ok=True)
    ledger, sealed, cert = nw.check(x, approval)
    keys, reg, cfg, spec = protocol(x)
    align(x, keys, sealed)
    raw = Path(reg["raw"]).resolve()
    y = labels(raw, reg, keys)
    videos = [v for v, a in keys]
    preds = {
        k: np.array([r["prediction"] for r in z], dtype=np.int64)
        for k, z in sealed.items()
    }
    report = tab.paired_tables(y, preds, videos, cfg, False)
    validate_totals(report, y, preds)
    arrays, evidence = intervals(cfg, spec, y, preds, videos, report)
    report.update(
        bootstrap=evidence,
        approval=approval,
        origin=ledger["origin"],
        device=cert["device"],
        classes=list(CLASSES),
    )
    report["figure18b"] = []
    for state in report["table60"]:
        c, d = state["condition"], state["draw"]
        if c in ("C5", "C6"):
            report["figure18b"].append(
                dict(
                    condition=c,
                    draw=d,
                    **cases._subset(state, preds[tab.name("w/o OFMR", c, d)], y),
                )
            )
    for r in report["sampling_compare"]["rounds"]:
        r["abs_gap_change_pp"] = abs(r["full_pp"]) - abs(r["raw_pp"])
    for s in ("full", "raw"):
        for r in report["table59a"]:
            if r["condition"] == "C5":
                report["figure17"][s]["measures"] = r["summary"][s]
    binding = dict(
        approval=approval,
        keys=[list(k) for k in keys],
        labels=y.tolist(),
        classes=list(CLASSES),
        pred={k: v.tolist() for k, v in preds.items()},
    )
    h = nw.write(root / "binding.json", binding)
    path = root / "bootstrap.npz"
    if not path.exists():
        with path.open("xb") as fh:
            np.savez_compressed(fh, **arrays)
        path.chmod(0o400)
    with np.load(path, allow_pickle=False) as v:
        need(
            set(v.files) == set(arrays)
            and all(np.array_equal(v[k], w) for k, w in arrays.items()),
            "Different bootstrap arrays",
        )
    report.update(binding=h, bootstrap_sha256=sha(path))
    pin = nw.write(root / "tables.json", report)
    print(now(), "tables", pin, "binding", h, "resampling", report["bootstrap_sha256"])
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("seal")
    args = p.parse_args()
    os.umask(0o077)
    with (
        patch.object(
            torch.nn.Module,
            "_call_impl",
            side_effect=RuntimeError("No model calls during scoring"),
        ),
        patch.object(torch, "load", side_effect=RuntimeError("No state loading")),
    ):
        scores(args.base.resolve(), key(args.seal))


if __name__ == "__main__":
    main()
