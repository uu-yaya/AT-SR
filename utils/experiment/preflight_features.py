"""F07。验封 F06 的完整写回，只在匿名观测上构建恢复结果和四路特征。"""

from copy import deepcopy

import numpy as np

from utils.io import need, sha
from . import (
    preflight_feature_numpy as fv,
    preflight_pad as pad,
    preflight_sor as sr,
)
from .inputs import ofmr_source
from .preflight import digest
from .pad_contract import key
from .predict import ofmr, sor
from .scoring import sor_gates


# 固定 P4 完整 SCG 字段，禁止同时携带全写回、直接写回或评分通道。
SOR_FIELDS = frozenset(
    """
L_obs abs accepted after after_offsets alt_abs alt_ext available before bilateral branch
candidate_xy changed decision edge_id evidence_status exceeded ext face fallback_attempted
fallback_used frozen_available frozen_head_abs frozen_head_ext frozen_head_reason
frozen_head_reference_n frozen_limb_abs frozen_limb_ext frozen_limb_n frozen_limb_reason
frozen_score has_evidence history idx is_g is_high_only left left_distance n_self neighbour
neighbour_alarm o0_available o0_n_self o0_self_ref observed observed_xy occupied ratio reason
ref_frames ref_kind ref_left ref_right ref_state ref_xy reference reference_lengths
reference_states right right_distance scheme score segment_reason selection_threshold self_ref
shoulder_alarm shoulder_observed source span threshold used
""".split()
)


def _version():
    return digest(
        [
            sha(__file__),
            sha(fv.__file__),
            sha(ofmr.__file__),
            sha(ofmr_source.__file__),
            fv.GRAPH,
            *[
                sha(pad.ROOT / k)
                for k in (
                    "atsr/ofmr/boundary_aware_linear_interpolator.py",
                    "atsr/ofmr/post_offset_endpoint_sampler.py",
                    "atsr/ofmr/residual_missing_tagger.py",
                    "atsr/msfe/residual_missing_feature_masking.py",
                    "atsr/observations.py",
                    "utils/readers/volleyball_features.py",
                )
            ],
            sr._version(),
            pad._version(),
        ]
    )


def _plan():
    def scope(*names):
        return ofmr_source.plan(
            dict(
                schema=ofmr_source.PLAN,
                mode="Verify",
                adapter=ofmr_source.ADAPTER,
                experiments=list(names),
            )
        )

    plan = scope("3.1", "3.2")
    need(
        plan["counts"]
        == dict(experiment31=15, experiment32=10, shared=6, union=19, p3=10, new=9),
        "Unexpected P4 matrix",
    )
    experiments = {name: scope(name)["requests"] for name in ofmr_source.EXPERIMENTS}
    return dict(
        counts=plan["counts"],
        matrix=plan["matrix"],
        groups=[
            dict(
                q, experiments=[name for name, rows in experiments.items() if q in rows]
            )
            for q in plan["requests"]
        ],
    )


def _state(trace, ball, full):
    need(
        trace.keys() == sor.TRACE_KEYS
        and trace["scheme"].item() == "B"
        and ball.shape == (41, 2)
        and np.isfinite(ball).all()
        and full.keys() == SOR_FIELDS
        and full["scheme"].item() == "full",
        "Expected PAD-G, complete SCG and original ball",
    )
    sor_gates.check(trace, sor.full_alarm(trace), full, "full")
    need(
        trace["persons"].shape == (12,)
        and np.unique(trace["persons"]).size == 12
        and np.array_equal(
            trace["source_frames"], int(trace["anchor"]) + np.arange(-10, 10)
        )
        and np.array_equal(trace["joints"], np.arange(17)),
        "Misaligned frames or slots",
    )
    z = dict(trace, raw=trace["raw"].astype(np.float64))
    return z, full["after_offsets"].copy()


def _render(trace, ball, full, *, paired):
    z, xoff = _state(trace, ball, full)
    take = full["accepted"]

    def build(r):
        return fv.build_features(
            r["coordinates"], r["post_valid"], r["M_remain"], z["occupied"], ball[10:30]
        )

    b = ofmr.recover(z, xoff, take, "M-B")
    pre, post = build(b)
    inputs = {
        "AT-SR": post.astype(np.float32),
        "w/o RMFM": pre.astype(np.float32),
    }
    a = None
    if paired:
        a = ofmr.recover(z, xoff, take, "M-A")
        ofmr.compare_recovery(a, b)
        inputs["w/o OFMR"] = build(a)[1].astype(np.float32)
    need(
        all(np.isfinite(v).all() for v in inputs.values()), "Invalid network precision"
    )
    return dict(
        token=trace["token"].item(),
        upstream_sha256=pad._pin(dict(trace=trace, ball=ball, full=full)),
        source_frames=trace["source_frames"].copy(),
        persons=trace["persons"].copy(),
        ball=ball.copy(),
        xoff=xoff,
        accepted=take.copy(),
        occupied=z["occupied"].copy(),
        A=a,
        B=b,
        pre=pre,
        post=post,
        features=inputs,
    )


def feature_window(trace, ball, full):
    """为额外的单窗对照构建三态，调用方须先验封 F05 轨迹及同件原球。"""
    return _render(trace, ball, full, paired=True)


def seal_features(sor_seal, sor_pin, pad_seal, pad_pin):
    """接收 supplement_sor 补齐后的 F06。复用十组完整写回，只构建一次 M-B。"""
    members = sr.sor_handoff(sor_seal, sor_pin, pad_seal, pad_pin)
    need(sor_seal["supplement"], "Missing C1/C2/C14 supplement")
    by_key = {
        (g["meta"]["condition"], g["meta"]["draw"]): g for g in sor_seal["groups"]
    }
    plan = _plan()
    rows = []
    ordered_groups = []
    for meta in plan["groups"]:
        g = by_key[meta["condition"], meta["draw"]]
        ordered_groups.append(g["meta"]["group"])
        for row in g["rows"]:
            src = members[row["token"]]
            result = _render(**src, paired="3.1" in meta["experiments"])
            rows.append(dict(trace=src["trace"], full=src["full"], result=result))
    seal = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        version=_version(),
        plan=plan,
        ordered_groups=ordered_groups,
        sample_size=sor_seal["sample_size"],
        manifest_pin=sor_seal["manifest_pin"],
        pad_pin=pad_pin,
        sor_pin=sor_pin,
        rows=rows,
    )
    return seal, pad._pin(seal)


def _validate(z, xoff, accepted, method, output):
    loc, sides, weights, gap = ofmr.endpoints(z)
    t, p, j = loc
    valid = (sides >= 0).any(1)
    written = np.zeros_like(z["observed"])
    written[loc] = valid
    take, col = np.nonzero(sides >= 0)
    lookup = sides[take, col], p[take], j[take]
    xy = np.full((*sides.shape, 2), np.nan)
    xy[take, col] = (z["raw"] if method == "A" else xoff)[lookup]
    expected = dict(
        scheme=np.asarray("M-" + method),
        idx=np.column_stack((np.zeros_like(t), t, p, j)).astype(np.int16),
        gap=gap,
        endpoints=sides,
        weights=weights,
        endpoint_xy=xy,
        write=written,
        written=valid,
        post_valid=z["observed"] | written,
        M_remain=z["explicit_missing"] & ~written,
        reason=(~valid).astype(np.uint8),
        filled=z["filled"][loc],
        gap_kind=z["gap_kind"][loc],
        temporary=z["temporary"][loc],
    )
    for name in ("left", "right"):
        expected[name] = expected["original_" + name] = z[name + "_frame"][loc]
    for k, mask in (
        ("endpoint_accepted", accepted),
        ("endpoint_alarm", sor.full_alarm(z)),
    ):
        v = expected[k] = np.zeros_like(sides, bool)
        v[take, col] = mask[lookup]
    need(
        output.keys() == expected.keys() | {"coordinates"}, "Unexpected recovery fields"
    )
    for k, v in expected.items():
        need(
            v.dtype == output[k].dtype
            and np.array_equal(v, output[k], equal_nan=v.dtype.kind == "f"),
            "Invalid recovery " + k,
        )
    coords = output["coordinates"]
    implied = (weights[..., None] * np.nan_to_num(xy)).sum(1)[valid]
    need(
        coords.dtype == np.float64
        and np.array_equal(coords[~written], xoff[~written])
        and np.allclose(coords[written], implied, atol=1e-10, rtol=1e-12),
        "Invalid filled coordinates",
    )


def _audit(item, paired):
    r = item["result"]
    trace, full = item["trace"], item["full"]
    z, xoff = _state(trace, r["ball"], full)
    need(
        r["token"] == trace["token"].item()
        and r["upstream_sha256"]
        == pad._pin(dict(trace=trace, ball=r["ball"], full=full))
        and np.array_equal(xoff, r["xoff"])
        and np.array_equal(full["accepted"], r["accepted"])
        and all(
            np.array_equal(r[k], trace[k])
            for k in ("source_frames", "persons", "occupied")
        )
        and (r["A"] is not None) == paired,
        "Mismatched P4 source or method",
    )
    inputs = r["features"]
    expected = {"AT-SR", "w/o RMFM"} | ({"w/o OFMR"} if paired else set())
    need(
        inputs.keys() == expected
        and all(
            v.dtype == np.float32 and v.shape == r["pre"].shape and np.isfinite(v).all()
            for v in inputs.values()
        )
        and np.array_equal(inputs["AT-SR"], r["post"].astype(np.float32))
        and np.array_equal(inputs["w/o RMFM"], r["pre"].astype(np.float32)),
        "Wrong network input",
    )
    _validate(z, xoff, r["accepted"], "B", r["B"])
    if paired:
        _validate(z, xoff, r["accepted"], "A", r["A"])
        fv.check_input(r, "A")
        ofmr.compare_recovery(r["A"], r["B"])
    return fv.check_input(r, "B")


def verify_features(seal, pin):
    """在任何私有回调之前验封全部成员，独立检查端点、图连接与屏蔽数值。"""
    need(
        type(seal) is dict and type(pin) is str and pad._pin(seal) == pin,
        "Damaged feature seal",
    )
    need(
        set(seal)
        == {
            "mode",
            "formal_eligible",
            "plan",
            "ordered_groups",
            "version",
            "sample_size",
            "manifest_pin",
            "pad_pin",
            "sor_pin",
            "rows",
        }
        and seal["mode"] == "synthetic-Verify"
        and seal["formal_eligible"] is False
        and seal["version"] == _version()
        and digest(seal["plan"]) == digest(_plan()),
        "Wrong feature binding",
    )
    n = seal["sample_size"]
    need(
        type(n) is int and 1 <= n <= 3 and len(seal["rows"]) == 19 * n,
        "Incomplete P4 scope",
    )
    for k in ("manifest_pin", "pad_pin", "sor_pin"):
        key(seal[k])
    need(
        all(
            set(row) == {"trace", "full", "result"}
            and set(row["result"])
            == {
                "token",
                "upstream_sha256",
                "source_frames",
                "persons",
                "ball",
                "xoff",
                "accepted",
                "occupied",
                "A",
                "B",
                "pre",
                "post",
                "features",
            }
            for row in seal["rows"]
        ),
        "Unexpected P4 input fields",
    )
    tokens = [key(row["result"]["token"]) for row in seal["rows"]]
    need(
        [digest(tokens[i : i + n]) for i in range(0, len(tokens), n)]
        == seal["ordered_groups"],
        "Wrong F06 member order",
    )
    audits = {}
    for i, row in enumerate(seal["rows"]):
        token = row["result"]["token"]
        need(token not in audits, "Duplicate P4 token")
        audits[token] = _audit(
            row, "3.1" in seal["plan"]["groups"][i // n]["experiments"]
        )
    return audits


def feature_handoff(seal, pin):
    """F10 只获得按 token 索引的独立副本，剔除条件、轮次、完整轨迹及评分字段。"""
    verify_features(seal, pin)
    return {row["result"]["token"]: deepcopy(row["result"]) for row in seal["rows"]}


def score_features(seal, pin, load_private):
    """先核公开快照，再读取 F03 私有评分材料，只另建评分专用的 Fclean。"""
    from .preflight_feature_score import evaluate

    snapshot = deepcopy(seal)
    audits = verify_features(snapshot, pin)
    return evaluate(snapshot, pin, audits, load_private())


def verify_report(report, seal, pin, load_private):
    """从可信封存重新汇总，拒绝错位成员、分母及逐分量差异。"""
    rebuilt = score_features(seal, pin, load_private)
    need(digest(report) == digest(rebuilt), "Mismatched P4 score or member")
    return rebuilt
