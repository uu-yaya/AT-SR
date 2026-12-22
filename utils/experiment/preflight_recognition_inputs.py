"""F10。准备侧核对 F03 的匿名对应关系，只在 F05–F07 已验公开输入上构建实际窗口。"""

from copy import deepcopy

import numpy as np
import yaml

from utils.io import need, sha
from . import preflight_features as f7, preflight_pad as pad, preflight_sor as f6
from . import preflight_feature_numpy as fv
from .preflight import digest
from .preflight_source_volleyball import ordered_members
from .preflight_volleyball import ROOT, P6, PINS, _methods
from .predict import ofmr, sor, sor_candidates, sor_gates, sor_blce, sor_stage


def version():
    return digest(
        [
            f7._version(),
            PINS[P6],
            sha(__file__),
            sha(ROOT / "utils/experiment/preflight_volleyball.py"),
            sha(ROOT / "utils/experiment/preflight_recognition.py"),
            sha(ROOT / "utils/experiment/preflight_recognition_stub.py"),
        ]
    )


def matrix():
    need(sha(ROOT / P6) == PINS[P6], "Different recognition matrix")
    cfg = yaml.safe_load((ROOT / P6).read_bytes())
    groups = {}
    for scope, pairs in _methods(cfg).items():
        groups[scope] = {}
        for method, c in sorted(pairs):
            for d in cfg["draws"] if c != "C0" else [None]:
                name = f"{method}:{c}" + (f":{d}" if d else "")
                groups[scope][name] = (method, c, d)
    groups["all"] = groups["4.4"] | groups["4.5"]
    groups["timing"] = {
        k: v for k, v in groups["all"].items() if v[:2] == ("AT-SR", "C5")
    }
    need(
        {k: len(v) for k, v in groups.items()}
        == {"4.4": 72, "4.5": 43, "all": 99, "intervals": 48, "timing": 3},
        "Recognition coverage differs",
    )
    return groups


def _adjacent_gate(z, alarm):
    # 与 P6 recognition_paths.offsets 的 O0 分支一致。不能沿用 O-FB 的骨段证据。
    rows = sor_candidates.candidate_rows(z, "O0")
    frozen = sor_blce.candidate_evidence(dict(z, alarm=alarm), rows)
    segments = sor_blce.segments(z, alarm, rows)
    scored = dict(
        rows,
        **segments,
        **sor_blce.reductions(segments),
        **{"frozen_" + k: v for k, v in frozen.items()},
    )
    return sor_gates.write(z, scored, "full")


def _case(method, c, member, item, r):
    z = dict(item["trace"], raw=item["trace"]["raw"].astype(np.float64))
    ball = item["ball"]
    xy, valid, slots = z["raw"], z["observed"], z["occupied"]
    remaining = slots[None, :, None] & ~valid
    xoff = xy
    accepted = np.zeros_like(valid)
    alarm = np.zeros_like(valid)
    evidence = {}
    fill = None
    if method in r["features"]:
        evidence = item["full"]
        alarm = sor.full_alarm(z)
        xoff, accepted = r["xoff"], r["accepted"]
        fill = r["A" if method == "w/o OFMR" else "B"]
    elif method in {"Clean-Ref", "Unrepaired", "Mask-Only"}:
        pass
    elif method == "Miss-Only":
        fill = ofmr.recover(z, xoff, accepted, "M-A")
    else:
        alarm = sor.full_alarm(z)
        if method == "w/o ITRC":
            evidence = _adjacent_gate(z, alarm)
        elif method == "w/o SCG":
            evidence = sor_stage.compute(z, alarm, "O-FB")
            need(
                np.array_equal(
                    evidence["candidate_xy"],
                    item["full"]["candidate_xy"],
                    equal_nan=True,
                ),
                "SCG ablation changed candidates",
            )
        else:
            need(method == "Naive-Rep", "Unknown recognition method")
            evidence = sor_stage.compute(z, alarm, "O0")
        accepted = evidence["accepted"]
        xoff = evidence["after_offsets"].astype(np.float64)
        fill = ofmr.recover(
            z, xoff, accepted, "M-A" if method == "Naive-Rep" else "M-B"
        )
    if fill is not None:
        xy, valid, remaining = fill["coordinates"], fill["post_valid"], fill["M_remain"]
    if method in {"Clean-Ref", "Unrepaired"}:
        built = fv.reference(xy, valid, ball[10:30])
    elif method == "AT-SR":
        built = r["post"]
    elif method == "w/o RMFM":
        built = r["pre"]
    else:
        built = fv.build_features(xy, valid, remaining, slots, ball[10:30])[1]
    features = built.astype(np.float32)
    if method in r["features"]:
        need(np.array_equal(features, r["features"][method]), "Wrong F07 actual input")
    extra = {}
    if c == "C14":
        extra = dict(pre=r["pre"], post=r["post"])
    recovery = fill if fill is not None else {}
    return dict(
        member=member,
        token=r["token"],
        upstream_sha256=r["upstream_sha256"],
        source_frames=r["source_frames"],
        persons=r["persons"],
        ball=ball,
        occupied=slots,
        raw=z["raw"],
        observed=z["observed"],
        coordinates=xy,
        post_valid=valid,
        M_remain=remaining,
        built=built,
        features=features,
        xoff=xoff,
        accepted=accepted,
        alarm=alarm,
        candidate_idx=evidence.get("idx", np.empty((0, 4), dtype=int)),
        candidate_xy=evidence.get("candidate_xy", np.empty((0, 2), dtype=float)),
        available=evidence.get("available", np.empty(0, dtype=bool)),
        evidence_sha256=pad._pin(evidence),
        write=recovery.get("write", np.zeros_like(valid)),
        idx=recovery.get("idx", np.empty((0, 4), dtype=int)),
        endpoints=recovery.get("endpoints", np.empty((0, 2), dtype=int)),
        weights=recovery.get("weights", np.empty((0, 2), dtype=float)),
        **extra,
    )


def _link(private, pad_seal, request, members):
    # 只在受控准备侧投影 manifest。预测侧既不收到清单，也不收到人工真值。
    rows = private["manifest"]
    need(
        digest(rows) == pad_seal["source"]["manifest_pin"]
        and rows["request"] == request,
        "Unverified F03 manifest",
    )
    size = request["sample_size"]
    versions = request["versions"]
    links = {}
    for i, (item, entry, version_row) in enumerate(
        zip(rows["rows"], pad_seal["rows"], versions * size, strict=True)
    ):
        member = members[i // len(versions)]
        need(
            [item["condition"], item["draw"]] == version_row
            and item["source_id"] == member
            and item["token"] == entry["token"]
            and item["token"]
            == digest({k: v for k, v in item.items() if k != "token"}),
            f"Wrong F03 member or version at {i}",
        )
        links.setdefault(tuple(version_row), []).append(entry["token"])
    return links


def prepare_recognition(
    pad_seal, pad_pin, sor_seal, sor_pin, feature_seal, feature_pin, *, load_private
):
    """一次性核对 28 个输入版本，准备 99 份方法各自的前 1–3 个实际合成窗口。"""
    need(
        feature_seal["sor_pin"] == sor_pin
        and feature_seal["pad_pin"] == pad_pin
        and sor_seal["supplement"] is True
        and sor_seal["split"] == "test",
        "Expected same test upstream and supplemented F06",
    )
    measured = f7.feature_handoff(feature_seal, feature_pin)
    source = f6.sor_handoff(sor_seal, sor_pin, pad_seal, pad_pin)
    request = pad.verify_pad(pad_seal, pad_pin)
    n = request["sample_size"]
    manifest = pad_seal["source"]["manifest_pin"]
    need(
        feature_seal["manifest_pin"] == sor_seal["manifest_pin"] == manifest
        and n == feature_seal["sample_size"] == sor_seal["sample_size"],
        "Different F03 registration",
    )
    members = list(ordered_members("test"))
    links = _link(load_private(), pad_seal, request, members)
    raw = {row["token"]: row for row in pad_seal["rows"]}
    plan = matrix()["all"]
    counts = {"F07": 0, "F06": 0, "C13": 0}
    for c, d in sorted({(c, d) for _, c, d in plan.values()}):
        for token in links[c, d]:
            if c == "C13":
                need(
                    token not in source and token not in measured,
                    "Unexpected C13 promotion",
                )
                z = deepcopy(raw[token]["B"])
                source[token] = dict(
                    trace=z, ball=raw[token]["ball"].copy(), full=f6.full_window(z)
                )
            item = source[token]
            if token in measured:
                group = "F07"
            else:
                need(c in ("C3", "C4", "C13"), "Missing required F07 source")
                group = "C13" if c == "C13" else "F06"
                measured[token] = f7.feature_window(**item)
            need(
                measured[token]["token"] == token
                and measured[token]["upstream_sha256"] == pad._pin(item),
                "Different F06 and F07 source window",
            )
            counts[group] += 1
    need(
        counts == dict(F07=19 * n, F06=6 * n, C13=3 * n), "Wrong upstream window counts"
    )
    cases = {}
    for name, (method, c, d) in plan.items():
        cases[name] = [
            _case(method, c, members[i], source[t], measured[t])
            for i, t in enumerate(links[c, d])
        ]
    ticket = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        version=version(),
        members=members,
        sample_size=n,
        manifest_pin=manifest,
        pad_pin=pad_pin,
        sor_pin=sor_pin,
        feature_pin=feature_pin,
        counts=counts,
        cases=cases,
    )
    return ticket, pad._pin(ticket)
