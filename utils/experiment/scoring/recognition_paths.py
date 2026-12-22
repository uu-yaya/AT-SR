"""逐件复核封存的局部决定、填补和实收张量，不运行预测。"""

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from utils.io import need
from .. import (
    recognition_comparison as cc,
    recognition_table as spec,
    recognition_evidence as ev,
    ofmr_contract as p4,
)
from ..inputs.paired_checks import equal
from ..predict.sor import full_alarm
from . import rmfm, ofmr_windows, sor_stage, sor_gates, sor_writeback

FEATURES = {"features", "logits", "pre", "post", "dependencies"}


def features(data, xy, valid, missing):
    dep = rmfm.dependencies(missing, data["occupied"])
    equal("dependency", data["dependencies"], dep)
    ref = build_features(np.where(valid[..., None], xy, 0.0), data["ball"][10:30])
    equal("pre", data["pre"], ref)
    ref[..., 0][dep] = 0
    ref[2, 2:, ..., 0][dep[2, 2:]] = np.pi / 2
    equal("post", data["post"], ref)
    equal("received", data["features"], ref.astype(np.float32))
    need(
        rmfm.audit(data["pre"], data["post"], missing, data["occupied"])["ok"],
        "Mask mismatch",
    )


def inspect(method, data):
    if method in cc.DIRECT:
        return ev.inspect(method, data)
    if method == "w/o RMFM":
        equal("unmasked received", data["features"], data["pre"].astype(np.float32))
        return ev.inspect("AT-SR", dict(data, features=data["post"].astype(np.float32)))
    x = ev.observable(data)
    if method == "w/o OFMR":
        from .ofmr_upstream import inspect as inspect_trace

        trace = p4.unpack(data, "trace_")
        root = ev.p4_window(x)
        counts = inspect_trace(root, trace)
        z, y, take = p4.recovery_args(root, trace)
        ev.check_pad(z)
        fill = p4.unpack(data, "fill_")
        ofmr_windows.validate(z, y, take, "M-A", fill)
        features(data, fill["coordinates"], fill["post_valid"], fill["M_remain"])
        need(
            data.keys()
            == spec.FIELDS
            | FEATURES
            | {"trace_" + k for k in trace}
            | {"fill_" + k for k in fill},
            "Unexpected recovery fields",
        )
        counts.update(
            filled=int(fill["write"].sum()), remaining=int(fill["M_remain"].sum())
        )
        return counts
    if method == "Mask-Only":
        missing = x["occupied"][None, :, None] & ~x["observed"]
        need(data.keys() == spec.FIELDS | FEATURES, "Unexpected Mask-Only fields")
        features(data, x["xy"], x["observed"], missing)
        return dict(explicit_missing=int(missing.sum()))
    root = ev.p4_window(x)
    z, rows, fill = (p4.unpack(data, k) for k in ("pad_", "sor_", "fill_"))
    need(z.keys() == p4.PADS, "Incomplete PAD")
    equal("PAD origin", z["raw"], p4.measured(root))
    for k in ("observed", "occupied"):
        equal(k, z[k], x[k])
    ev.check_pad(z)
    alarm = full_alarm(z)
    equal("alarm", data["alarm"], alarm)
    if method == "w/o ITRC":
        need(rows.keys() == p4.SOR_FIELDS, "Unexpected O0 SCG fields")
        sor_gates.check(z, alarm, rows, "full", reference="O0")
    elif method == "w/o SCG":
        need(
            rows.keys() == p4.SOR_FIELDS | sor_writeback.ALL_KEYS,
            "Unexpected G0 fields",
        )
        sor_writeback.check(z, alarm, rows)
    elif method == "Miss-Only":
        need(
            rows.keys() == {"accepted"} and not rows["accepted"].any(),
            "Unexpected offset write",
        )
    else:
        need(method == "Naive-Rep", "Unexpected method")
        sor_stage.validate(z, alarm, rows.copy(), "O0")
    take = data["accepted"]
    prefix = "all_" if method == "w/o SCG" else ""
    equal("accepted", take, rows[prefix + "accepted"])
    expected = x["xy"].copy()
    if take.any():
        expected[take] = rows[prefix + "after_offsets"][take]
    equal("Xoff", data["xoff"], expected)
    ofmr_windows.validate(
        dict(z, raw=x["xy"]),
        expected,
        take,
        "M-A" if method in cc.CONTROLS else "M-B",
        fill,
    )
    features(data, fill["coordinates"], fill["post_valid"], fill["M_remain"])
    need(
        data.keys()
        == spec.FIELDS
        | FEATURES
        | {"alarm", "xoff", "accepted"}
        | p4.pack(z, rows).keys()
        | {"fill_" + k for k in fill},
        "Unexpected fields",
    )
    return dict(
        alarms=int(alarm.sum()),
        accepted=int(take.sum()),
        filled=int(fill["write"].sum()),
        remaining=int(fill["M_remain"].sum()),
    )


def check_case(doc, ident, data):
    from ..inputs.build import fingerprint

    r = doc["cases"][ident]
    result = ev.record(r["method"], r["input"], data, audit=inspect)
    need(
        fingerprint(dict(result, file=r["file"], call=r["call"])) == fingerprint(r),
        f"Prediction mismatch at {ident}",
    )
