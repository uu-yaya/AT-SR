"""先核全部恢复封存，再按原请求投影实验。附加评分只读轨迹。"""

from pathlib import Path
import numpy as np
from utils.io import need, sha
from .. import recovery_contract
from ..inputs import ofmr_source, pad
from ..inputs.acceptance import compare
from ..pad_contract import arrays
from ..predict.handoff import _serial
from . import ofmr_recovery, ofmr_windows, sor_offsets


def select(runs, binding, rec, experiment):
    runs = [p.absolute() for p in runs]
    base = runs[0].parents[1]
    with _serial:
        doc, reg, valid = ofmr_recovery.unseal(runs, rec)
    methods = {"M-A", "M-B"} if experiment == "3.1" else {"M-B"}
    need(rec["seals"].keys() == methods, f"Expected {sorted(methods)} for {experiment}")
    src, cfg = ofmr_recovery.rebind(base, binding, doc, reg, rec)
    need(experiment in src["plan"]["experiments"], f"Not prepared for {experiment}")
    requests = ofmr_source.plan(
        dict(
            schema=ofmr_source.PLAN,
            adapter=cfg["adapter"],
            mode="Verify",
            experiments=[experiment],
        )
    )["requests"]
    groups = [
        g
        for g in src["groups"]
        if dict(condition=g["condition"], draw=g["draw"]) in requests
    ]
    wanted = {g["group"] for g in groups}
    rows = {k: m for k, m in valid.items() if m["group"] in wanted}
    need(
        rows and all(m["methods"].keys() == methods for m in rows.values()),
        "Incomplete method coverage",
    )
    rec.update(
        scope="synthetic-Verify",
        formal=False,
        experiment=experiment,
        sealed=len(valid),
        expected=len(rows),
        review=sha(__file__),
        checks=[sha(m.__file__) for m in (ofmr_recovery, ofmr_windows, sor_offsets)],
    )
    return base, src, cfg, groups, rows


def load(base, rec, row):
    with _serial:
        z = recovery_contract.window(base / "public", row)
    results = {
        k: arrays(Path(rec["seals"][k]["run"]) / (row["token"] + ".npz"), v["result"])
        for k, v in row["methods"].items()
    }
    return z, results


def members(rec, selection):
    base, src, cfg, groups, rows = selection
    with ofmr_source.registered(cfg, src["plan"]["requests"]) as (
        _,
        batch,
        inputs,
        originals,
        sparse,
    ):
        compare("review batch", batch, src["batch"])
        index = {pad.token(m): m for m in inputs}
    seen: set[str] = set()
    for info, truth, scale, _ in ofmr_windows.evaluation(src, cfg, rec, rows):
        token = info["token"]
        m = index[token]
        compare("input", info["input_id"], m["input_id"])
        row = rows[token]
        z, results = load(base, rec, row)
        need(
            token not in seen
            and np.array_equal(
                z["observed"], truth["reference_observed"] & ~truth["missing"]
            ),
            "Duplicate or mismatched member",
        )
        seen.add(token)
        mask = sparse["miss_id"][m["miss_id"]] if m.get("miss_id") else None
        yield (
            dict(row, **info, miss_id=m.get("miss_id")),
            z,
            results,
            truth,
            scale,
            originals[m["source_id"]],
            mask,
        )
    need(seen == rows.keys(), "Incomplete evaluation")
    rec["actual"] = len(seen)
