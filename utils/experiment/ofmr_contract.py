"""P4 的匿名窗口、静态版本和只读交接。预测和评分共同核对公开内容。"""

import codecs
from pathlib import Path

import numpy as np
from atsr.observations import observed_coordinates
from atsr.pad import get_parameters
from atsr.pipeline import _config
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph

from utils.io import need, sha
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .pad_contract import (
    ROOT,
    VISIBLE,
    detector,
    checked_json,
    checked_ref,
    key,
)
from .predict import ofmr, sor, sor_gates, sor_candidates
from .predict.handoff import only

PUBLIC = "atsr.ofmr.public.v1"
STAGE = "complete-SOR"
FIELDS = VISIBLE | {"ball"}
PADS = sor.TRACE_KEYS - {
    "token",
    "joints",
    "persons",
    "anchor",
    "scheme",
    "source_frames",
    "restricted_id",
}


# 只允许完整决定所需的公开轨迹。不能通过 sor_ 前缀夹带额外通道。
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


def version():
    """登记程序和冻结资源在读单件之前核验。清缓存使同进程调用也能发现资源变更。"""
    codecs.lookup("cp437")
    get_parameters.cache_clear()
    _config.cache_clear()
    volleyball_graph.cache_clear()
    graph = volleyball_graph()
    pad = detector("B")
    cfg = _config()
    gate = sor_gates.version("full")
    paths = (
        "atsr/observations.py",
        "atsr/ofmr/boundary_aware_linear_interpolator.py",
        "models/mpgcn/dataset/atsr_feeders/volleyball.py",
        "models/mpgcn/dataset/graphs.py",
        "atsr/resources/volleyball/effective_train_mps.yaml",
        "atsr/resources/volleyball/graph.json",
        "utils/experiment/ofmr_contract.py",
        "utils/experiment/inputs/ofmr_source.py",
        "utils/experiment/inputs/ofmr_input.py",
        "utils/experiment/inputs/sor_handoff.py",
        "utils/experiment/inputs/pad.py",
        "utils/experiment/inputs/sor.py",
        "utils/experiment/predict/ofmr.py",
        "utils/experiment/predict/ofmr_upstream.py",
    )
    need(
        cfg["detector"]["profile"] == "PAD-G"
        and cfg["offset"]["method"] == "O-FB"
        and len(graph.center) == 216,
        "Invalid frozen profile",
    )
    return dict(
        stage=STAGE, pad=pad, gate=gate, files={p: sha(ROOT / p) for p in paths}
    )


def unpack(data, prefix):
    return {k.removeprefix(prefix): v for k, v in data.items() if k.startswith(prefix)}


def pack(z, d):
    return {"pad_" + k: v for k, v in z.items()} | {"sor_" + k: v for k, v in d.items()}


def measured(x):
    need(
        x.keys() == FIELDS
        and x["xy"].shape == (20, 12, 17, 2)
        and x["observed"].shape == (20, 12, 17)
        and x["occupied"].shape == (12,)
        and x["observed"].dtype == x["occupied"].dtype == bool
        and x["ball"].shape == (20, 2)
        and x["anchor"].shape == ()
        and x["persons"].shape == (12,)
        and all(x[k].dtype.kind in "iu" for k in ("frames", "anchor", "persons"))
        and np.unique(x["persons"]).size == 12
        and np.array_equal(x["frames"], int(x["anchor"]) + np.arange(-10, 10))
        and np.isfinite(x["xy"]).all()
        and np.isfinite(x["ball"]).all(),
        "Invalid observable layout",
    )
    return observed_coordinates(x["xy"].astype(np.float64), x["observed"])


def restore(x, z, d):
    """只有接受决定可写入原样 Xin。单独核对投影前的有效坐标及所有未接受位置。"""
    need(d.keys() == SOR_FIELDS, "Invalid SOR fields")
    clean = measured(x)
    need(
        z.keys() == PADS
        and all(np.array_equal(z[k], x[k]) for k in ("observed", "occupied"))
        and np.array_equal(clean, z["raw"]),
        "Mismatched PAD input or conversion",
    )
    ofmr.endpoints(z)
    alarm = sor.full_alarm(z)
    need(
        np.array_equal(
            alarm, sor_candidates._alarms(z, _config()["detector"]["threshold"])
        ),
        "Invalid decision mask",
    )
    raw = x["xy"].astype(np.float64)
    take = d["accepted"]
    need(
        d["scheme"].item() == "full"
        and take.dtype == bool
        and take.shape == alarm.shape
        and not (take & ~alarm).any()
        and np.array_equal(d["idx"][:, 1:], np.argwhere(alarm))
        and d["decision"].dtype == bool
        and np.array_equal(take[alarm], d["decision"]),
        "Invalid SOR acceptance",
    )
    xoff = raw.copy()
    xoff[take] = d["candidate_xy"][d["decision"]]
    need(
        np.isfinite(xoff).all()
        and np.array_equal(xoff[~take], raw[~take])
        and np.array_equal(d["after_offsets"][~take], clean[~take])
        and np.array_equal(d["after_offsets"][take], xoff[take])
        and np.array_equal(d["changed"], np.linalg.norm(xoff - raw, axis=-1) > 1e-6),
        "Xoff mismatch",
    )
    return dict(xoff=xoff, converted=(raw != clean).any(-1), alarm=alarm)


def recovery_args(data, result):
    """限已验封同一成员。还原 OFMR 状态时同时换回原样输入和带占位的写回结果。"""
    x = {k: data[k] for k in FIELDS}
    z, d = unpack(result, "pad_"), unpack(result, "sor_")
    expected = restore(x, z, d)
    for k, value in expected.items():
        need(
            result[k].dtype == value.dtype and np.array_equal(result[k], value),
            f"Bad restored {k}",
        )
    return dict(z, raw=x["xy"].astype(np.float64)), result["xoff"], d["accepted"]


def public(ticket: Path, version_id):
    base = ticket.parents[1]
    need(
        ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and ticket.resolve() == ticket
        and ticket.name == key(ticket.stem) + ".json",
        "Invalid OFMR ticket",
    )
    path = base / "prepared.ref"
    with only(path):
        digest = checked_ref(path)
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
        need(
            reg.keys() == {"public_sha256", "private_sha256", "version"},
            "Invalid OFMR registration",
        )
        key(reg["private_sha256"])
        compare("P4 version", reg["version"], version_id)
    with only(ticket):
        doc = checked_json(ticket, reg["public_sha256"])
        need(
            doc.keys() == {"schema", "mode", "groups"}
            and doc["mode"] == "Verify"
            and doc["schema"] == PUBLIC
            and fingerprint(doc) == ticket.stem
            and doc["groups"],
            "Invalid public authorization",
        )
        seen = set()
        count = doc["groups"][0]["expected"]
        for g in doc["groups"]:
            items = g["members"]
            need(
                g.keys() == {"group", "members", "expected"}
                and type(count) is int
                and count > 0
                and len(items) == count == g["expected"]
                and fingerprint(items) == g["group"],
                "Incomplete P4 group",
            )
            for i, m in enumerate(items):
                need(
                    m.keys() == {"position", "token", "sha256"}
                    and type(m["position"]) is int
                    and m["position"] == i
                    and key(m["token"]) not in seen,
                    "Unexpected P4 member",
                )
                key(m["sha256"])
                seen.add(m["token"])
    return doc, reg, digest


def members(doc):
    for g in doc["groups"]:
        for m in g["members"]:
            yield dict(m, group=g["group"])
