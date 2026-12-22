"""P6 逐件验封。按存档读数核对 P4 与网络输入，不运行预测或抽样。"""

from hashlib import sha256
import numpy as np
from atsr.pipeline import _config
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from .scoring.pad_case_trace import check_scores, ScoreReason
from utils.io import need
from . import recognition_contract as rc, recognition_table as spec, ofmr_contract as p4
from .inputs.build import fingerprint as fp
from .inputs.manifests import content
from .inputs.paired_checks import equal
from .pad_contract import key
from .predict import mpgcn_direct as direct
from .predict.mpgcn_frozen import wire
from .scoring import ofmr_upstream, ofmr_windows, rmfm


def observable(data):
    return {k: data[k] for k in spec.FIELDS}


def p4_window(x):
    return {k: x[k] if k != "ball" else x["ball"][10:30] for k in p4.FIELDS}


def task_ids(job):
    return [fp([job["method"], sid, job["basis"]]) for sid in job["inputs"]]


def tasks(ticket):
    result = {}
    for _, job in sorted(ticket["jobs"].items()):
        for ident, sid in zip(task_ids(job), job["inputs"], strict=True):
            result[ident] = (job["method"], sid)
    return result


def same(field, a, b):
    expected = np.asarray(b)
    need(
        a.dtype == expected.dtype and np.array_equal(a, expected, equal_nan=True),
        f"Frozen PAD {field} mismatch",
    )


def check_pad(z):
    # 从已封存临时坐标独立复算前后邻域。无资格中心的前置分数也需核对。
    scope = (np.arange(20) >= 2) & (np.arange(20) < 18)
    same("frames", z["frames"], np.flatnonzero(scope))
    same("frame_in_scope", z["frame_in_scope"], scope)
    same(
        "detection_domain", z["detection_domain"], z["observed"] & scope[:, None, None]
    )
    tmp = z["temporary"]
    current = tmp[:, z["occupied"]]
    invalid = not np.isfinite(current).all() or not (current != 0).any(-1).all()
    need(int(z["reject"]) == int(invalid), "Wrong complete-window status")
    anchors = tmp[:, :, [5, 6, 11, 12]]
    spans = np.linalg.norm(
        anchors[:, :, :2].mean(2) - anchors[:, :, 2:].mean(2), axis=-1
    )
    valid = (anchors != 0).any(-1).all(-1) & np.isfinite(spans) & (spans > 0)
    same("scale_valid_frames", z["scale_valid_frames"], valid)
    scale = np.array(
        [
            np.median(v[ok]) if ok.any() else np.nan
            for v, ok in zip(spans.T, valid.T, strict=True)
        ]
    )
    same("scale", z["scale"], scale)
    check_scores(z, _config()["detector"]["threshold"])
    same("score_frames", z["score_frames"], np.arange(1, 19))
    shape = (18, 12, 17)
    reference = np.full((18, 12, 2), np.nan)
    scores = np.full(shape, np.nan)
    reason = np.full(shape, ScoreReason.EMPTY_SLOT, dtype=np.uint8)
    present = z["occupied"]
    if z["reject"]:
        reason[:, present] = (
            ScoreReason.NONFINITE_INPUT
            if z["reject"] == 3
            else ScoreReason.INCOMPLETE_WINDOW
        )
    else:
        x = z["temporary"]
        second = x[:-2] - 2 * x[1:-1] + x[2:]
        reference[:, present] = np.median(second[:, present], axis=2)
        usable = present & np.isfinite(z["scale"]) & (z["scale"] > 0)
        reason[:, present] = ScoreReason.INVALID_SCALE
        scores[:, usable] = np.linalg.norm(
            second[:, usable] - reference[:, usable, None], axis=-1
        ) / (2 * z["scale"][None, usable, None])
        reason[:, usable] = ScoreReason.VALID
    same("pre_score", z["pre_score"], scores)
    same("reference_vector", z["reference_vector"], reference)
    same("score_reason", z["score_reason"], reason)


def inspect(method, data):
    x = observable(data)
    fields = spec.FIELDS | {"features", "logits"}
    if method == rc.FULL:
        root = p4_window(x)
        trace = p4.unpack(data, "trace_")
        recovered = p4.unpack(data, "fill_")
        fields = (
            fields
            | {"pre", "post", "dependencies"}
            | {"trace_" + k for k in trace}
            | {"fill_" + k for k in recovered}
        )
        counts = ofmr_upstream.inspect(root, trace)
        z, y, take = p4.recovery_args(root, trace)
        check_pad(z)
        ofmr_windows.validate(z, y, take, "M-B", recovered)
        remain = recovered["M_remain"]
        dependencies = rmfm.dependencies(remain, x["occupied"])
        equal("remaining dependencies", data["dependencies"], dependencies)
        check = rmfm.audit(data["pre"], data["post"], remain, x["occupied"])
        need(check["ok"], "RMFM mismatch")
        human = np.where(
            recovered["post_valid"][..., None], recovered["coordinates"], 0.0
        )
        equal("unquantized JVBM", data["pre"], build_features(human, root["ball"]))
        sample = dict(x, xy=recovered["coordinates"], observed=recovered["post_valid"])
        equal(
            "unmasked features",
            data["pre"].astype(np.float32),
            direct.reference(sample),
        )
        post = data["pre"].copy()
        post[..., 0][dependencies] = 0
        post[2, 2:, ..., 0][dependencies[2, 2:]] = np.pi / 2
        equal("masked features", post, data["post"])
        equal("actual masked network input", data["features"], post.astype(np.float32))
        counts.update(
            skipped=bool(z["reject"]),
            alarms=int(trace["alarm"].sum()),
            filled=int(recovered["written"].sum()),
            remaining=int(remain.sum()),
        )
    else:
        need(method in (rc.CLEAN, rc.RAW), "Unsupported direct method")
        direct.check(x, data["features"])
        counts = {}
    need(set(data) == fields, "Unexpected sealed fields")
    return counts


def record(method, sid, data, *, audit=inspect):
    score = data["logits"]
    need(
        score.dtype == np.float32
        and score.shape == (len(rc.CLASSES),)
        and np.isfinite(score).all(),
        "Expected eight finite logits",
    )
    need(
        spec.observable(observable(data)) == sid,
        "Current window does not match the request",
    )
    return dict(
        method=method,
        input=sid,
        tensor=content(data["features"]),
        scores=score.tolist(),
        prediction=int(score.argmax()),
        checks=audit(method, data),
    )


def header(
    doc,
    impl,
    grant_sha256=None,
    *,
    validate=spec.validate,
    order=(rc.CLEAN, rc.RAW, rc.FULL),
):
    need(
        set(doc)
        == {
            "grant",
            "ticket",
            "version",
            "cases",
            "batches",
            "computed",
            "reused",
            "previous",
            "before",
            "after",
        }
        and fp(doc["version"]) == fp(impl),
        "Invalid seal or implementation version",
    )
    if grant_sha256 is not None:
        need(
            sha256(wire(doc["grant"])).hexdigest() == key(grant_sha256),
            "Wrong controlled registration",
        )
    ticket = doc["ticket"]
    validate(doc["grant"], ticket)
    need(doc["before"] == doc["after"] == ticket["model"], "Model state drift")
    expected = tasks(ticket)
    need(set(doc["cases"]) == set(expected), "Inexact case coverage")
    need(
        fp(sorted(doc["computed"] + doc["reused"])) == fp(sorted(expected)),
        "Repeated or missing invocation",
    )
    need(
        (key(doc["previous"]) if doc["reused"] else doc["previous"] is None),
        "Missing previous prediction identity",
    )
    prior = set(doc["reused"])
    expected_order = [
        k
        for method in order
        for k, (m, _) in expected.items()
        if m == method and k not in prior
    ]
    need(
        doc["computed"] == expected_order and doc["reused"] == sorted(prior),
        "Invalid call order",
    )
    called = []
    for b in doc["batches"]:
        ids = b["keys"]
        n = len(ids)
        size = impl["network"]["batch_size"]
        need(
            0 < n <= size
            and set(b) == {"keys", "padding", "method", "inputs", "outputs"}
            and type(b["padding"]) is int
            and b["padding"] == size - n,
            "Batch or padding",
        )
        rows = [doc["cases"][k] for k in ids]
        need(
            all(expected[k][0] == b["method"] for k in ids)
            and fp(b["inputs"]) == fp([r["tensor"] for r in rows])
            and b["outputs"] == fp([r["scores"] for r in rows]),
            "Batch identity mismatch",
        )
        called.extend(ids)
    need(called == doc["computed"], "Missing or duplicate forward batch")
    for ident, (method, sid) in expected.items():
        r = doc["cases"][ident]
        need(
            r["method"] == method
            and r["input"] == sid
            and key(r["file"])
            and key(r["call"]),
            f"Method or input differs for {ident}",
        )
    for b in doc["batches"]:
        need(
            all(doc["cases"][k]["call"] == fp(b) for k in b["keys"]),
            "Mismatched call reference",
        )
    return expected


def check_case(doc, ident, data):
    row = doc["cases"][ident]
    record_fields = record(row["method"], row["input"], data)
    need(
        fp(row) == fp(dict(record_fields, file=row["file"], call=row["call"])),
        f"Prediction mismatch at {ident}",
    )
