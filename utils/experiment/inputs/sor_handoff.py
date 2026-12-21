"""只读交接 2.3 B 完整写回的 Xoff。验封与来源检查在输入端完成。"""

import codecs
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from utils.io import need
from .. import sor_topk
from ..pad_contract import arrays_id
from ..predict import sor_extra
from ..predict.handoff import _serial
from ..scoring import sor as audit
from ..scoring.sor_writeback import full_result
from . import sor_stage, sor_writeback
from .build import fingerprint


@dataclass(frozen=True, slots=True)
class OffsetWindow:
    group: str
    position: int
    token: str
    full_id: str
    anchor: int
    persons: np.ndarray
    source_frames: np.ndarray
    observed: np.ndarray
    occupied: np.ndarray
    accepted: np.ndarray
    changed: np.ndarray
    xoff: np.ndarray


def project(m, z, d):
    """只投影已验封的完整决定。接受与改动分别保留，缺失位置仍由观测掩码界定。"""
    slots, frames, anchor = z["persons"], z["source_frames"], z["anchor"]
    need(
        anchor.shape == ()
        and anchor.dtype.kind in "iu"
        and slots.dtype.kind in "iu"
        and slots.shape == d["occupied"].shape
        and np.unique(slots).size == slots.size
        and frames.dtype.kind in "iu"
        and np.array_equal(frames, int(anchor) + np.arange(-10, 10)),
        "Invalid Xoff slot or frame mapping",
    )
    fields = {k: d[k] for k in ("observed", "occupied", "accepted", "changed")}
    fields.update(xoff=d["after_offsets"], persons=slots, source_frames=frames)
    for v in fields.values():
        v.setflags(write=False)
    return OffsetWindow(
        m["group"],
        m["position"],
        m["token"],
        fingerprint([m["token"], m["sha256"], arrays_id(full_result(d))]),
        int(anchor),
        **fields,
    )


def read_xoff(run: Path) -> Iterator[OffsetWindow]:
    """先核对整批及实际引用的登记，再按匿名顺序从同一摘要的公开文件取数。"""
    run = run.absolute()
    rec: dict = {}
    with _serial:
        codecs.lookup("cp437")
        groups, reg, members, runs = sor_topk.parent(run, rec)
    private = run.parents[1] / "private.json"
    prepared = (
        sor_writeback.bind(
            private,
            groups,
            reg,
            producer_sha256=rec["writeback"]["writeback_input_sha256"],
        )
        if reg.get("schema") == sor_extra.PUBLIC
        else audit.bind(private, groups, reg)
    )
    need(prepared["config"]["purpose"] == sor_writeback.PURPOSE, "Expected 2.3B")
    sor_stage.check_source(prepared["source"])
    threshold = reg["detector"]["parameters"]["threshold"]
    index = runs["O-FB"][1]
    for m in members:
        with _serial:
            z, d = sor_topk.member(run, dict(m, result=index[m["token"]]), threshold)
        yield project(m, z, d)
