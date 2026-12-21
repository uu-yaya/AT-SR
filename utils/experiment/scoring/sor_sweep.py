"""V10。按相同位置和原始证据复核六份决定，独立汇总 D7-1。"""

from math import fsum
import numpy as np
from atsr.pipeline import _config
from utils.io import need, sha
from ..inputs.sor_sweep import complete
from ..predict.sor_sweep import MULTIPLIERS
from . import sor_blce
from .sor_quality import evaluation
from .sor_offsets import stats

FIELDS = {
    "decision",
    "branch",
    "accepted",
    "changed",
    "after_offsets",
    "observed",
    "occupied",
}


def check(z, alarm, d):
    need(FIELDS <= d.keys(), "Incomplete sweep")
    sor_blce.check(z, alarm, {k: v for k, v in d.items() if k not in FIELDS})
    valid = d["available"]
    limb = d["used"][:, :2].any(1)
    head = d["used"][:, 2]
    evidence = limb | head
    branch = np.select(
        [limb, head, valid], ["limb", "head_shoulders", "F1"], default="unavailable"
    )
    expected = np.stack(
        [
            valid & (~evidence | (d["ext"] > k * _config()["gate"]["threshold"]))
            for k in MULTIPLIERS
        ]
        + [valid]
    )
    masks = d["accepted"]
    need(
        d["decision"].dtype == bool
        and np.array_equal(d["decision"], expected)
        and np.array_equal(
            d["branch"],
            np.stack(
                [branch] * len(MULTIPLIERS) + [np.where(valid, "all", "unavailable")]
            ),
        )
        and masks.dtype == bool
        and masks.shape == (len(expected), *alarm.shape)
        and not masks[:, ~alarm].any()
        and np.array_equal(masks[:, alarm], expected)
        and not (masks[1:-1] & ~masks[:-2]).any(),
        "Sweep decisions or nesting differ",
    )
    raw = z["raw"]
    outputs = d["after_offsets"]
    need(
        outputs.shape == (*masks.shape, 2)
        and outputs.dtype == np.float64
        and all(
            d[k].dtype == bool and np.array_equal(d[k], z[k])
            for k in ("observed", "occupied")
        ),
        "Invalid sweep coordinates or observations",
    )
    for i, (x, mask) in enumerate(zip(outputs, masks, strict=True)):
        need(
            np.array_equal(x[mask], d["candidate_xy"][expected[i]])
            and np.array_equal(x[~mask], raw[~mask], equal_nan=True),
            f"Sweep Xoff differs at level {i}",
        )
    with np.errstate(invalid="ignore"):
        distances = np.linalg.norm(outputs - raw, axis=-1)
    need(
        np.isfinite(distances[masks]).all()
        and d["changed"].dtype == bool
        and np.array_equal(d["changed"], distances > 1e-6),
        "Sweep modification differs",
    )


def clip(info, d, z, truth, scales, dest):
    off = truth["offset"]
    obs = truth["reference_observed"] & ~off & ~truth["missing"]
    x = d["after_offsets"]
    ref = truth["reference"]
    t, p, j = np.nonzero(off)
    err = np.linalg.norm(x[:, off] - ref[off], axis=-1) / scales[p]
    modified = d["changed"][:, obs]
    need(
        np.isfinite(err).all()
        and np.array_equal(z["raw"][obs], ref[obs])
        and not (modified[1:-1] & ~modified[:-2]).any(),
        "Invalid sweep truth or modification",
    )
    path = dest / (info["token"] + ".npz")
    np.savez_compressed(
        path,
        idx=np.column_stack((t, p, j)),
        slots=z["persons"][p],
        scale=scales[p],
        errors=err,
    )
    return dict(
        info,
        offsets=len(t),
        untouched=int(obs.sum()),
        valid=int(d["available"].sum()),
        accepted=d["decision"].sum(axis=1).tolist(),
        modified=modified.sum(axis=1).tolist(),
        error_sum=[fsum(row) for row in err],
        error_sha256=sha(path),
    )


def summary(clips):
    groups: dict[tuple, list] = {}
    for c in clips:
        groups.setdefault((c["condition"], c["draw"]), []).append(c)
    rounds = []
    names = [*MULTIPLIERS, None]
    for (condition, draw), items in sorted(groups.items()):
        r = dict(
            condition=condition,
            draw=draw,
            seed=items[0]["seed"],
            members=len(items),
            group=items[0]["group"],
        )
        r.update(
            {k: sum(c[k] for c in items) for k in ("offsets", "untouched", "valid")}
        )
        need(
            condition != "C0"
            or (r["offsets"] == 0 and draw is None and r["seed"] is None),
            "Invalid C0 observations",
        )
        values: list[dict] = []
        for i, k in enumerate(names):
            modified = sum(c["modified"][i] for c in items)
            accepted = sum(c["accepted"][i] for c in items)
            need(
                0 <= modified <= accepted <= r["valid"]
                and (i == 0 or k is None or modified <= values[-1]["modified"]),
                "Inconsistent modification counts",
            )
            n = r["untouched"]
            value = dict(
                multiplier=k,
                modified=modified,
                accepted=accepted,
                umr=100 * modified / n if n else None,
            )
            if condition != "C0":
                error = fsum(c["error_sum"][i] for c in items)
                value.update(
                    error_sum=error,
                    nmeoff=error / r["offsets"] if r["offsets"] else None,
                )
            values.append(value)
        r.update(
            levels=values,
            undefined=[
                why
                for why, skip in (
                    ("empty unperturbed set", not r["untouched"]),
                    ("empty offsets", not r["offsets"] and condition != "C0"),
                )
                if skip
            ],
        )
        rounds.append(r)
    rows = []
    for i, k in enumerate(names):
        entry: dict = dict(
            method="G0" if k is None else "G2",
            multiplier=k,
            threshold=None if k is None else k * _config()["gate"]["threshold"],
            umr={},
            nmeoff={},
        )
        for condition in sorted({r["condition"] for r in rounds}):
            selected = [r for r in rounds if r["condition"] == condition]
            for metric in ("umr", "nmeoff"):
                if metric == "nmeoff" and condition == "C0":
                    continue
                entry[metric][condition] = stats(
                    selected, lambda r: r["levels"][i][metric]
                )
        rows.append(entry)
    return dict(
        D7_1=rows,
        rounds=rounds,
        figure_D7=dict(curve=rows[:-1], frozen=1.0, separate=rows[-1]),
    )


def summarize(base, prepared, members, runs, output, rec, dest):
    need(complete(prepared), "Incomplete A2 scope")
    run, index = runs["O-FB"]
    clips = []
    errors = dest / "errors"
    errors.mkdir()
    for m, info, z, truth, scales in evaluation(base, prepared, members, rec):
        d = output(run, m, "O-FB", index[m["token"]])
        clips.append(
            clip(dict(info, position=m["position"]), d, z, truth, scales, errors)
        )
    return clips, summary(clips)
