"""D4：同一位置逐轮核对七档偏移、两个复合条件和两种端点定义。"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np

from utils.io import need, now, save, sha, bits
from .formal_pad import G, CAL
from .formal_pad_d1 import verified
from .formal_pad_review import linked, compress
from .inputs.build import fingerprint
from .inputs.offset_inputs import AMPLITUDES
from .preflight_pad import _AMPLITUDE
from .preflight_pad_score import _rate
from .scoring import (
    pad_amplitude as amp,
    pad_endpoint_stats as stats,
    pad_endpoints,
    pad_transitions,
)
from .scoring.detection import aggregate_detection_metrics
from .scoring.pad_metrics import percent, series

LEVELS = list(_AMPLITUDE)
MIXED = ["C5", "C6"]
COLUMNS = [
    ("member", "<u2"),
    ("frame", "u1"),
    ("slot", "u1"),
    ("joint", "u1"),
    ("state", "u1"),
    ("scores", "<f8", (3,)),
    ("reasons", "u1", (3,)),
    ("endpoint", "?"),
    ("artificial_endpoint", "?"),
    ("window_skip", "u1"),
    ("primary", "u1"),
]


def classify(index, z, truth, include_endpoint):
    t, p, j = np.nonzero(truth["offset"])
    loc = (t - 2, p, j)
    points = np.zeros(len(t), dtype=COLUMNS)
    points["member"] = index
    points["frame"], points["slot"], points["joint"] = t, p, j
    points["window_skip"] = z["reject"].item()
    points["primary"] = z["primary_reason"][loc]
    for k in range(3):
        pos = (t - 2 + k, p, j)
        points["scores"][:, k] = z["pre_score"][pos]
        points["reasons"][:, k] = z["score_reason"][pos]
    need(
        np.array_equal(np.isfinite(points["scores"]), points["reasons"] == 0),
        "Wrong invalid score reason",
    )
    can, peaks, hits = [z[k][loc] for k in ("can", "peak", "alarm")]
    a, b, c = points["scores"].T
    need(
        np.array_equal(can, np.isfinite(points["scores"]).all(1))
        and np.array_equal(peaks, can & (b > a) & (b >= c))
        and np.array_equal(hits, peaks & (b > G)),
        "Different detection on offset",
    )
    points["state"] = can.astype(np.uint8) + peaks + hits
    if include_endpoint:
        points["endpoint"] = pad_transitions.endpoint_mask(z)[t, p, j]
        independent = np.zeros_like(z["observed"])
        for key in ("left_frame", "right_frame"):
            ref = z[key]
            i, m, k = np.nonzero(truth["missing"] & (ref >= 0))
            independent[ref[i, m, k], m, k] = True
        points["artificial_endpoint"] = independent[t, p, j]
    return points


def compare(base, other, rates, c, d, seed, first_row):
    need(
        all(
            np.array_equal(base[k], other[k])
            for k in ("member", "frame", "slot", "joint")
        ),
        "Offset identity",
    )
    groups = {g: [] for g in stats.GROUPS}
    more = {}
    for g in groups:
        mask = other["endpoint"] == (g == "endpoint")
        a, b = base[mask], other[mask]
        for left, old, src, right, new, dst in zip(
            a["scores"][:, 1].tolist(),
            a["state"].tolist(),
            a["reasons"][:, 1].tolist(),
            b["scores"][:, 1].tolist(),
            b["state"].tolist(),
            b["reasons"][:, 1].tolist(),
            strict=True,
        ):
            groups[g].append(
                stats.transition(
                    dict(score=left, state=old, reasons=(0, src, 0)),
                    dict(score=right, state=new, reasons=(0, dst, 0)),
                    G,
                )
            )
        sa, sb = a["state"], b["state"]
        more[g] = dict(
            eligibility_lost=int(((sa > 0) & (sb == 0)).sum()),
            peak_lost_among_decidable=int(((sa >= 2) & (sb == 1)).sum()),
            transition=np.bincount(4 * sa + sb, minlength=16).reshape(4, 4).tolist(),
            lost_primary_counts=dict(
                Counter(map(int, b["primary"][(sa == 3) & (sb == 0)]))
            ),
        )
    result = stats.round_data(groups, rates, c, d, seed, first_row)
    x, y = other["endpoint"], other["artificial_endpoint"]
    result.update(
        states=more,
        overlap=dict(
            shared=int((x & y).sum()),
            only_1_4=int((x & ~y).sum()),
            only_3_1=int((~x & y).sum()),
            count_1_4=int(x.sum()),
            count_3_1=int(y.sum()),
        ),
    )
    return result


def run(root):
    evidence = verified(root, "test")
    out = root / "evaluation" / "test" / "D4"
    out.mkdir(parents=True)
    rounds = {c: [] for c in LEVELS + MIXED}
    comparisons = {c: [] for c in MIXED}
    files = {}
    for d in (1, 2, 3):
        canonical = []
        positions = []
        rates = {}
        base = None
        for c in LEVELS + MIXED:
            records = []
            points = []
            first = np.zeros(3, dtype=np.int64)
            for i, (m, rec, y) in enumerate(linked(root, evidence, c, d)):
                z = rec["B"]
                identity = (m["source_id"], m["off_id"], m["direction_id"], m["seed"])
                if c == LEVELS[0]:
                    canonical.append(identity)
                else:
                    need(
                        canonical[i] == identity,
                        "Draw, offset, direction, scale or source changed",
                    )
                mask = y["offset"]
                t, p, j = np.nonzero(mask)
                if c in MIXED:
                    need(
                        np.array_equal(z["raw"][mask], positions[i]),
                        "C4 offset coordinates differ",
                    )
                elif c == "C4":
                    positions.append(z["raw"][mask].copy())
                x = classify(i, z, y, c in MIXED)
                if c in MIXED:
                    where = x["endpoint"]
                    need(
                        not rec["A"]["can"][t[where] - 2, p[where], j[where]].any(),
                        "A decidable endpoint",
                    )
                    first += np.bincount(
                        np.minimum(
                            2,
                            (x["state"][where] > 0).astype(np.uint8)
                            + (x["state"][where] == 3),
                        ),
                        minlength=3,
                    )
                points.append(x)
                result = _rate(z, y, z["alarm"])
                records.append(
                    dict(
                        m,
                        metrics=result,
                        human_positions_sha256=bits(z["raw"][mask]),
                        n=len(x),
                    )
                )
            key = f"{c}-{d}"
            files[key + ".jsonl.gz"] = compress(out / (key + ".jsonl.gz"), records)
            arr = np.concatenate(points)
            path = out / (key + ".npz")
            with path.open("xb") as stream:
                np.savez_compressed(stream, points=arr)
            files[path.name] = sha(path)
            count = np.bincount(arr["state"], minlength=4).tolist()
            m = rates[c] = aggregate_detection_metrics(x["metrics"] for x in records)
            n = len(arr)
            need(
                sum(count) == n == m["rec"]["denominator"]
                and count[3] == m["rec"]["numerator"],
                "Outcome conservation",
            )
            failed_peak = int(((arr["state"] == 1) & (arr["scores"][:, 1] > G)).sum())
            rounds[c].append(
                dict(
                    draw=d,
                    total=n,
                    counts=count,
                    metrics=m,
                    above_nonpeak=failed_peak,
                    precision_excess=m["prec"]["denominator"] - count[3],
                )
            )
            if c == "C4":
                base = arr
            elif c in MIXED:
                comparisons[c].append(
                    compare(base, arr, rates, c, d, records[0]["seed"], first.tolist())
                )
            print(now(), c, d, n, flush=True)
    curves = amp.curves(LEVELS, {k: rounds[k] for k in LEVELS})
    table = []
    for c in LEVELS:
        percentages = {
            k: series([percent(r["metrics"][k]) for r in rounds[c]])
            for k in ("cov", "rec", "prec", "uar")
        }
        table.append(
            dict(condition=c, multiplier=AMPLITUDES[c], metrics_pct=percentages)
        )
    paired = pad_endpoints.report({k: rounds[k] for k in ["C4", *MIXED]}, comparisons)
    path = out / "report.json"
    save(
        path,
        dict(
            mode="Formal",
            split="test",
            time=now(),
            evidence=fingerprint(evidence),
            implementation=sha(__file__),
            calibration=CAL,
            states=amp.STATES,
            metadata="member=zero-based video-anchor order; scores/reasons=previous,centre,next",
            files=files,
            D4a=curves,
            table_D4a=table,
            D4b=paired,
        ),
    )
    print(path, sha(path))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    run(args.root)
