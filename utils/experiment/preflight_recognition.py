"""F10。封存全名册的符号预测和逐件实算见证。验封不执行替身或重建上游。"""

from copy import deepcopy

import numpy as np

from utils.io import need
from . import preflight_pad as pad, preflight_selection as f9
from .preflight import digest
from .preflight_source_volleyball import ordered_members
from .preflight_recognition_inputs import prepare_recognition, matrix, version
from .preflight_recognition_stub import (
    RecognitionStub,
    check_stub,
    run_piece,
    tensor_id,
    symbol_ids,
    cold_pair,
    review_flip,
)

__all__ = [
    "prepare_recognition",
    "seal_recognition",
    "verify_recognition",
    "synthetic_recognition",
    "RecognitionStub",
    "cold_pair",
    "review_flip",
    "timing_plan",
]

_SOURCE = {
    "mode",
    "formal_eligible",
    "version",
    "members",
    "sample_size",
    "manifest_pin",
    "pad_pin",
    "sor_pin",
    "feature_pin",
    "counts",
}
_HEADER = _SOURCE | {
    "schema",
    "execution",
    "run_id",
    "ticket_pin",
    "identity",
    "identity_pin",
    "members_sha256",
    "new",
    "reused",
    "previous",
    "pins",
    "calls",
    "actual_records",
    "symbolic_records",
    "replays",
}
_CASE = set(
    """member token upstream_sha256 source_frames persons ball occupied raw observed coordinates
post_valid M_remain built features xoff accepted alarm candidate_idx candidate_xy available
evidence_sha256 write idx endpoints weights""".split()
)


def _source(doc):
    members = list(ordered_members("test"))
    n = doc["sample_size"]
    need(
        doc["mode"] == "synthetic-Verify"
        and doc["formal_eligible"] is False
        and doc["version"] == version()
        and type(n) is int
        and 1 <= n <= 3
        and doc["members"] == members
        and len(members) == 1337
        and doc["counts"] == dict(F07=19 * n, F06=6 * n, C13=3 * n),
        "Wrong protocol, members or upstream counts",
    )
    return members, n


def _layout(plan, scope):
    need(type(scope) is str and scope in plan, "Unregistered recognition scope")
    return plan[scope]


def _meta(doc, spec, cases):
    method, c, d = spec
    tokens = [x["token"] for x in cases]
    input_id = digest([doc["manifest_pin"], doc["members_sha256"], c, d, tokens])
    return dict(
        method=method,
        condition=c,
        draw=d,
        input_id=input_id,
        members_sha256=doc["members_sha256"],
        identity_pin=doc["identity_pin"],
        upstream_sha256=digest([x["upstream_sha256"] for x in cases]),
    )


def _check_cases(cases, members, n, c):
    need(type(cases) is list and len(cases) == n, "Missing actual windows")
    for i, x in enumerate(cases):
        need(
            type(x) is dict
            and set(x) == _CASE | ({"pre", "post"} if c == "C14" else set())
            and x["member"] == members[i],
            "Wrong case order or fields",
        )
        need(
            x["built"].dtype == np.float64
            and np.array_equal(x["built"].astype(np.float32), x["features"]),
            "Construction and actual input differ",
        )


def _check_piece(doc, name, spec, members, n):
    piece = doc["pieces"].get(name)
    need(
        type(piece) is dict and pad._pin(piece) == doc["pins"][name],
        f"Damaged prediction {name}",
    )
    cases = piece.get("cases")
    _check_cases(cases, members, n, spec[1])
    meta = _meta(doc, spec, cases)
    need(
        set(piece) == set(meta) | {"cases", "inputs", "scores"}
        and digest({k: piece[k] for k in meta}) == digest(meta),
        f"Misbound prediction {name}",
    )
    coords = [tensor_id(row["features"]) for row in cases]
    expected = coords + symbol_ids(members, meta["input_id"], spec[0], n)
    scores = piece["scores"]
    need(
        piece["inputs"] == expected
        and type(scores) is np.ndarray
        and scores.dtype == np.float32
        and scores.shape == (len(members), 8)
        and np.isfinite(scores).all(),
        f"Wrong input or scores {name}",
    )


def _paired(pieces, pin, replays):
    seen = {}
    for name, p in pieces.items():
        if p["method"] == "AT-SR":
            continue
        other = "AT-SR:" + name.split(":", 1)[1]
        if other not in pieces:
            continue
        full = pieces[other]
        need(p["input_id"] == full["input_id"], "Different paired source")
        for i, (a, b) in enumerate(zip(p["cases"], full["cases"], strict=True)):
            need(
                all(
                    np.array_equal(a[k], b[k])
                    for k in (
                        "token",
                        "raw",
                        "observed",
                        "persons",
                        "ball",
                        "source_frames",
                    )
                ),
                "Different common input",
            )
            if p["method"] == "w/o OFMR":
                need(
                    all(
                        np.array_equal(a[k], b[k])
                        for k in (
                            "xoff",
                            "accepted",
                            "idx",
                            "endpoints",
                            "weights",
                            "post_valid",
                            "M_remain",
                        )
                    ),
                    "OFMR ablation changed shared state",
                )
            if p["method"] == "w/o RMFM":
                need(
                    all(
                        np.array_equal(a[k], b[k])
                        for k in (
                            "coordinates",
                            "post_valid",
                            "M_remain",
                            "pre",
                            "post",
                        )
                    )
                    and np.array_equal(a["built"], a["pre"])
                    and np.array_equal(b["built"], b["post"]),
                    "RMFM ablation changed upstream",
                )
            key = f"{name}/{i}"
            if review_flip(
                a["features"],
                b["features"],
                np.stack((p["scores"][i], full["scores"][i])),
                pin,
                replay=replays.get(key),
            ):
                seen[key] = replays[key]
    return seen


def _root(doc):
    # 按份收存摘要。独立评分某个子集时不打开其它份的数组。
    return digest({k: v for k, v in doc.items() if k != "pieces"})


def _verify(seal, pin, plan, scope):
    need(
        type(seal) is dict
        and set(seal) == _HEADER | {"pieces"}
        and type(pin) is str
        and _root(seal) == pin,
        "Bad independent prediction pin or unexpected fields",
    )
    members, n = _source(seal)
    f9.verify_identity(seal["identity"], seal["identity_pin"], run_id=seal["run_id"])
    declared = set(seal["pins"])
    wanted = declared if scope is None else set(_layout(plan, scope))
    fresh = seal["new"]
    reused = seal["reused"]
    need(
        seal["schema"] == "atsr.preflight.synthetic.recognition.v1"
        and seal["execution"] is False
        and seal["members_sha256"] == digest(members)
        and declared
        and declared <= plan["all"].keys()
        and wanted <= declared
        and set(seal["pieces"]) <= declared
        and len(fresh) + len(reused) == len(declared)
        and set(fresh) | set(reused) == declared
        and (seal["previous"] is not None) == bool(reused)
        and seal["calls"] == len(fresh) * 84
        and seal["actual_records"] == n * len(declared)
        and seal["symbolic_records"] == (len(members) - n) * len(declared),
        "Missing or inconsistent coverage",
    )
    for name in sorted(wanted):
        _check_piece(seal, name, plan["all"][name], members, n)
    pieces = {name: seal["pieces"][name] for name in sorted(wanted)}
    used = _paired(pieces, seal["identity_pin"], seal["replays"])
    if wanted == declared:
        need(used.keys() == seal["replays"].keys(), "Unexpected replay credentials")
    return pieces


def verify_recognition(seal, pin, *, scope="all"):
    """只读验封全体、4.4、4.5、intervals 或 timing。只交付已核验的预测与来源。"""
    pieces = _verify(seal, pin, matrix(), scope)
    return dict(
        **{
            k: deepcopy(seal[k])
            for k in _SOURCE | {"identity", "identity_pin", "run_id", "members_sha256"}
        },
        pieces=deepcopy(pieces),
        seal_sha256=pin,
    )


def seal_recognition(
    ticket,
    ticket_pin,
    identity,
    identity_pin,
    *,
    run_id,
    stub,
    scope="all",
    previous=None,
    replays=None,
):
    """按需新增各份并保留已验前件。previous 为原封存和受控方另存的摘要。"""
    plan = matrix()
    request = _layout(plan, scope)
    verified = f9.verify_identity(identity, identity_pin, run_id=run_id)
    check_stub(stub, verified, fresh=True)
    need(
        type(ticket) is dict
        and set(ticket) == _SOURCE | {"cases"}
        and ticket["cases"].keys() == plan["all"].keys()
        and pad._pin(ticket) == ticket_pin,
        "Unverified synthetic window ticket",
    )
    members, n = _source(ticket)
    pieces = {}
    prior = None
    proofs = {}
    if previous is not None:
        need(
            type(previous) in (tuple, list) and len(previous) == 2,
            "Need previous seal and independent pin",
        )
        old, prior = previous
        # 新封存只拥有已核验前件的独立副本，避免评分或后续请求改写上代。
        pieces = deepcopy(_verify(old, prior, plan, None))
        need(
            old["identity_pin"] == identity_pin
            and old["ticket_pin"] == ticket_pin
            and all(old[k] == ticket[k] for k in _SOURCE),
            "Wrong prior admission or inputs",
        )
        proofs.update(deepcopy(old["replays"]))
    if replays is not None:
        need(
            type(replays) is dict and not proofs.keys() & replays.keys(),
            "Wrong replay set",
        )
        proofs.update(deepcopy(replays))
    requested = sorted(set(request) - pieces.keys())
    out = dict(
        **{k: deepcopy(ticket[k]) for k in _SOURCE},
        schema="atsr.preflight.synthetic.recognition.v1",
        execution=False,
        run_id=run_id,
        ticket_pin=ticket_pin,
        identity=verified,
        identity_pin=identity_pin,
        members_sha256=digest(members),
        new=requested,
        reused=sorted(pieces),
        previous=prior,
        pieces=pieces,
        replays=proofs,
    )
    for name in requested:
        spec = request[name]
        cases = deepcopy(ticket["cases"][name])
        _check_cases(cases, members, n, spec[1])
        meta = _meta(out, spec, cases)
        symbols = symbol_ids(members, meta["input_id"], spec[0], n)
        inputs, scores = run_piece(stub, verified, cases, symbols)
        pieces[name] = dict(**meta, cases=cases, inputs=inputs, scores=scores)
    check_stub(stub, verified)
    need(
        (stub.calls, stub.actual, stub.symbolic)
        == (
            84 * len(requested),
            n * len(requested),
            (len(members) - n) * len(requested),
        ),
        "Actual call or member count mismatch",
    )
    used = _paired(pieces, identity_pin, proofs)
    need(used.keys() == proofs.keys(), "Unexpected replay credentials")
    out.update(
        pins={key: pad._pin(row) for key, row in pieces.items()},
        calls=stub.calls,
        actual_records=n * len(pieces),
        symbolic_records=(len(members) - n) * len(pieces),
    )
    return out, _root(out)


def timing_plan(seal, pin):
    """向 P7 假时钟只交付三轮 C5、模型摘要和同序匿名成员。"""
    verified = verify_recognition(seal, pin, scope="timing")
    rounds = [
        dict(
            piece=k,
            draw=p["draw"],
            input_id=p["input_id"],
            members=verified["members"][:],
        )
        for k, p in verified["pieces"].items()
    ]
    return dict(
        batch_size=16,
        rounds=rounds,
        identity_pin=verified["identity_pin"],
        seal_sha256=pin,
    )


def synthetic_recognition(sample_size=1, *, with_sources=False):
    """隔离的集成夹具。控制方保管各层私有材料，禁止传给下游预测替身。"""
    from . import preflight_features as f7, preflight_sor as f6
    from .preflight_train_events import BatchRecorder, rehearse
    from .preflight_sources import synthetic_view

    run = "fixture-01"
    fit = pad.fit.seal_calibration(synthetic_view("calibrate", "train"))
    public, private, anchor = pad.prepare_pad("test", sample_size=sample_size)
    p = pad.seal_pad(public, anchor, *fit)
    s = f6.seal_sor(*p, supplement=True)
    f = f7.seal_features(*s, *p)
    ticket = prepare_recognition(*p, *s, *f, load_private=lambda: private)
    training = rehearse(
        synthetic_view("train", "train"), run_id=run, stub=BatchRecorder()
    )
    series = f9.seal_validation(
        synthetic_view("validate", "validation"),
        *training,
        run_id=run,
        stub=f9.ValidationStub(),
    )
    report, report_pin = f9.select(*series, *training, run_id=run)
    identity = f9.review(report, report_pin, *series, *training, run_id=run)
    receipt = seal_recognition(
        *ticket, *identity, run_id=run, stub=RecognitionStub(identity[0])
    )
    if with_sources:
        return *receipt, dict(
            pad=p,
            sor=s,
            features=f,
            private=private,
            identity=identity,
            run_id=run,
            ticket=ticket,
        )
    return receipt
