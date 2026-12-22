"""F11。只用已核准的有序类别、判对记录和视频归属构成表格与逐项区间。"""

from statistics import fmean, stdev
import numpy as np
import yaml

from utils.io import need
from .preflight import digest
from .preflight_volleyball import ROOT, PINS, P6
from .pad_contract import checked_bytes
from .scoring import recognition as metrics, recognition_bootstrap as bootstrap

FULL = "AT-SR"
RAW = "Unrepaired"
CLEAN = "Clean-Ref:C0"


def name(method, c, draw):
    return f"{method}:{c}" + (f":{draw}" if draw is not None else "")


def config():
    return yaml.safe_load(checked_bytes(ROOT / P6, PINS[P6]))


def comparisons(cfg):
    return [(c, m) for c, m in cfg["table59b"] if c in ("C5", "C6")] + [
        (c, "w/o " + module) for module, cs in cfg["table61"].items() for c in cs
    ]


def summary(values):
    if any(x is None for x in values):
        return dict(mean=None, sd=None, reason="missing_class")
    return dict(mean=fmean(values), sd=stdev(values) if len(values) > 1 else None)


def compare(y, a, b):
    """有序两侧的类别变化。PF、NF 与错到另一错分别保留实际成员下标。"""
    p = metrics.paired(y, a, b)
    changes = dict(
        pf=(a != y) & (b == y),
        nf=(a == y) & (b != y),
        wrong_to_wrong=(a != y) & (b != y) & (a != b),
        prediction=a != b,
    )
    return dict(
        n=len(y),
        left=p["left_correct"],
        right=p["right_correct"],
        pf=p["wrong_to_correct"],
        nf=p["correct_to_wrong"],
        wrong_to_wrong=p["wrong_to_different_wrong"],
        changed=p["prediction_changed"],
        net=p["net_correct"],
        pp=p["delta_accuracy_pp"],
        indices={k: np.flatnonzero(v).tolist() for k, v in changes.items()},
    )


def states(y, original, raw, full):
    """位序为原始、受扰、完整。空分母给出明示原因。"""
    values = 4 * (original == y) + 2 * (raw == y) + (full == y)
    freq = np.bincount(values, minlength=8).tolist()
    counts = {format(i, "03b"): v for i, v in enumerate(freq)}
    p = compare(y, raw, full)
    need(
        sum(freq) == len(y)
        and p["pf"] == freq[5] + freq[1]
        and p["nf"] == freq[6] + freq[2],
        "Inconsistent eight-state transition",
    )

    def fraction(u, v):
        return dict(
            numerator=u,
            denominator=v,
            rate=u / v if v else None,
            reason=None if v else "empty_group",
        )

    return dict(
        p,
        codes=[format(i, "03b") for i in values.tolist()],
        counts=counts,
        recovered=fraction(freq[5], freq[4] + freq[5]),
        introduced=fraction(freq[6], freq[6] + freq[7]),
    )


def _measure(y, p):
    row, matrix = metrics.measures(y, p)
    support = matrix.sum(1)
    return dict(
        n=len(y),
        correct=row["correct"],
        mca=row["correct"] / len(y),
        mpca=row["mpca_pct"] / 100 if row["mpca_pct"] is not None else None,
        matrix=matrix.tolist(),
        support=support.tolist(),
        missing=np.flatnonzero(support == 0).tolist(),
    )


def _panel(metrics_by_key, keys):
    rows = [metrics_by_key[k] for k in keys]
    support = np.array(rows[0]["support"])
    matrices = np.array([r["matrix"] for r in rows])
    need(np.all(matrices.sum(2) == support), "Changed class support")
    norm = (matrices / np.maximum(1, support)[None, :, None]).mean(0)
    return dict(
        keys=keys,
        rounds=rows,
        rows=[
            row.tolist() if n else None for row, n in zip(norm, support, strict=True)
        ],
        support=support.tolist(),
    )


def main_tables(y, pred, measures, cfg):
    table59a = []
    table60 = []
    for c in cfg["table59a"]:
        rounds = []
        for d in [None] if c == "C0" else cfg["draws"]:
            raw = name(RAW, c, d) if d else CLEAN
            full = name(FULL, c, d)
            original, a, b = [pred[k] for k in (CLEAN, raw, full)]
            loss, gain, total = [
                compare(y, x, z) for x, z in ((original, a), (a, b), (original, b))
            ]
            need(loss["net"] + gain["net"] == total["net"], "Unpaired baseline")
            rounds.append(
                dict(
                    draw=d,
                    clean=CLEAN,
                    raw=raw,
                    full=full,
                    raw_minus_clean=loss,
                    full_minus_raw=gain,
                    full_minus_clean=total,
                    loss_pp=-loss["pp"],
                    gain_pp=gain["pp"],
                )
            )
            if d:
                table60.append(
                    dict(
                        condition=c,
                        draw=d,
                        clean=CLEAN,
                        raw=raw,
                        full=full,
                        **states(y, original, a, b),
                    )
                )
        stats = {k: summary([r[k] for r in rounds]) for k in ("gain_pp", "loss_pp")}
        for role in ("clean", "raw", "full"):
            stats[role] = {
                k: summary([measures[r[role]][k] for r in rounds])
                for k in ("mca", "mpca")
            }
        table59a.append(dict(condition=c, rounds=rounds, summary=stats))
    groups = {row["condition"]: row["rounds"] for row in table59a}
    changes = []
    for x, z in zip(groups["C4"], groups["C13"], strict=True):
        a, b = x["full_minus_raw"], z["full_minus_raw"]
        raw = a["left"] - b["left"]
        full = a["right"] - b["right"]
        need(full - raw == a["net"] - b["net"], "C4/C13 comparison direction")
        changes.append(
            dict(
                draw=x["draw"],
                raw_pp=100 * raw / len(y),
                full_pp=100 * full / len(y),
                delta_pp=100 * (full - raw) / len(y),
            )
        )
    cmp = dict(
        direction="C4-C13",
        rounds=changes,
        summary={
            k: summary([r[k] for r in changes])
            for k in ("raw_pp", "full_pp", "delta_pp")
        },
    )
    fig = dict(
        clean=_panel(measures, [CLEAN]),
        **{k: _panel(measures, [r[k] for r in groups["C5"]]) for k in ("raw", "full")},
    )
    return dict(table59a=table59a, table60=table60, figure17=fig, sampling_compare=cmp)


def _pair(y, pred, videos, measures, a, b, d):
    p, q = pred[a], pred[b]
    row = compare(y, p, q)
    cells = []
    for video in sorted(set(videos)):
        use = np.asarray(videos) == video
        left = int(((p == y) & use).sum())
        right = int(((q == y) & use).sum())
        cells.append(
            dict(
                video=video, n=int(use.sum()), left=left, right=right, net=right - left
            )
        )
    need(sum(x["net"] for x in cells) == row["net"], "Wrong video counts")
    x, z = measures[a], measures[b]
    return dict(
        row,
        draw=d,
        a=a,
        b=b,
        videos=cells,
        a_mca=x["mca"],
        b_mca=z["mca"],
        a_mpca=x["mpca"],
        b_mpca=z["mpca"],
        mpca_pp=None if x["missing"] else 100 * (z["mpca"] - x["mpca"]),
    )


def paired_tables(y, pred, videos, cfg, intervals_only):
    measures = {k: _measure(y, p) for k, p in pred.items()}

    def row(c, method, other=FULL):
        rounds = [
            _pair(y, pred, videos, measures, name(method, c, d), name(other, c, d), d)
            for d in ([None] if c == "C0" else cfg["draws"])
        ]
        return dict(
            condition=c,
            method=method,
            rounds=rounds,
            summary={
                k: summary([r[k] for r in rounds])
                for k in ("pp", "mpca_pp", "a_mca", "b_mca")
            },
        )

    main = [
        row(c, m) for c, m in cfg["table59b"] if not intervals_only or c in ("C5", "C6")
    ]
    ablations = [
        dict(row(c, "w/o " + module), module=module)
        for module, cs in cfg["table61"].items()
        for c in cs
    ]
    if intervals_only:
        return dict(table59b=main, table62=ablations)
    auxiliary = [row("C0", "Clean-Ref", m) for m in ("Naive-Rep", FULL)]
    auxiliary.extend(row(c, RAW, "Mask-Only") for c in ("C1", "C2"))
    return dict(
        table59b=main,
        table61=[dict(module=k, conditions=v) for k, v in cfg["table61"].items()],
        auxiliary=auxiliary,
        table62=ablations,
        metrics=measures,
        **main_tables(y, pred, measures, cfg),
    )


def intervals(y, pred, videos, tables, cfg):
    """F02 的有序名册替换历史计划探针名册，沿用 P6 两种独立算法核对 24 个端点。"""
    rows = [r for r in tables["table59b"] if r["condition"] in ("C5", "C6")] + tables[
        "table62"
    ]
    order = comparisons(cfg)
    need(
        len(order) == 12 and [(r["condition"], r["method"]) for r in rows] == order,
        "Wrong interval order or coverage",
    )
    cols = sorted(set(videos))
    left = np.empty((len(y), 12, 3), bool)
    right = np.empty_like(left)
    for j, r in enumerate(rows):
        c, m = order[j]
        for i, (d, t) in enumerate(zip(cfg["draws"], r["rounds"], strict=True)):
            need(
                t["draw"] == d
                and (t["a"], t["b"]) == (name(m, c, d), name(FULL, c, d)),
                "Wrong draw or direction",
            )
            left[:, j, i] = pred[t["a"]] == y
            right[:, j, i] = pred[t["b"]] == y
    settings, idx, weights = bootstrap.sample(cols)
    need(idx.shape == weights.shape == (10000, 16), "Incomplete video sampling")
    data = bootstrap.both(left, right, videos, idx, weights, cols)
    support = np.array(
        [np.bincount(y[np.asarray(videos) == v], minlength=8) for v in cols]
    )
    den = 3 * data["sample_size"]
    out = []
    for j, r in enumerate(rows):
        lo, hi = bootstrap.endpoints(data["clip_net"][:, j], den)
        need(
            (lo, hi) == bootstrap.independent(data["weighted_net"][:, j], den),
            "Inconsistent interval",
        )
        for i, t in enumerate(r["rounds"]):
            for side in ("a", "b"):
                column = "left" if side == "a" else "right"
                need(
                    data[side + "_correct"][:, j, i].tolist()
                    == [v[column] for v in t["videos"]],
                    "Wrong video attribution",
                )
        r["comparison"] = j
        out.append(
            dict(
                comparison=j,
                condition=r["condition"],
                method=r["method"],
                b=FULL,
                rounds=[
                    dict(draw=t["draw"], a=t["a"], b=t["b"], pp=t["pp"])
                    for t in r["rounds"]
                ],
                point_pp=100 * sum(t["net"] for t in r["rounds"]) / (3 * len(y)),
                round_sd_pp=r["summary"]["pp"]["sd"],
                bounds_pp=[float(lo), float(hi)],
                bounds_exact_pp=[str(lo), str(hi)],
                direction=bootstrap.direction(lo, hi),
            )
        )
    return dict(
        intervals=out,
        sampling=dict(
            settings=settings,
            columns=cols,
            indices=idx,
            counts=weights,
            missing_class=((weights @ support) == 0).any(1),
            comparison_order=[list(k) for k in order],
            paired_order_sha256=digest(
                [[t["a"], t["b"]] for r in rows for t in r["rounds"]]
            ),
            direction="full_minus_control",
            unit="pp",
            simultaneous=False,
            **data,
        ),
    )
