"""P3 单方案独立封存。每个成员只接收 PAD 公开窗口。"""

import codecs
from pathlib import Path
import re

import numpy as np

from atsr.pipeline import _config
from utils.io import need, sha, save
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import ROOT, attempt, checked_ref
from . import sor, sor_candidates
from .handoff import only, _serial

SCHEMA = "atsr.sor.stage.v1"
METHODS = ("O0", "O2", "O-FB")


def permission(base, stage, digest):
    path = base / "stage.ref"
    need(path.is_file(), "Missing SOR stage permission")
    with only(path):
        compare("stage permission", checked_ref(path), fingerprint([stage, digest]))


def version(stage):
    paths = [
        "atsr/pipeline.py",
        "atsr/resources/volleyball/atsr_1.0.0.yaml",
        "atsr/point_indices.py",
        "atsr/sor/reference_features.py",
        "atsr/sor/independent_temporal_reference_construction.py",
        "utils/experiment/inputs/sor_stage.py",
        "utils/experiment/predict/sor.py",
        "utils/experiment/predict/sor_candidates.py",
        "utils/experiment/predict/sor_stage.py",
    ]
    return dict(
        stage=stage,
        offset=_config()["offset"],
        implementation={k: sha(ROOT / k) for k in paths},
    )


def compute(z, alarm, method):
    rows = sor_candidates.candidate_rows(z, method)
    out = sor_candidates.write_direct(z, rows)
    return dict(
        rows,
        after_offsets=out.after_offsets,
        observed=out.observed,
        occupied=out.occupied,
        accepted=out.accepted,
        changed=out.changed,
    )


def predict(ticket: Path, name: str, method: str):
    need(method in METHODS, "Invalid SOR method")
    return seal_stage(ticket, name, method, "offsets", compute, version("offsets"))


def check_coordinates(z, alarm, rows, method):
    """在生产侧逐点核实坐标与实际参考。等骨长不能证明等坐标。"""
    idx = rows["idx"]
    mask = rows["available"]
    n = int(alarm.sum())
    need(
        idx.shape == (n, 4)
        and idx.dtype.kind == "i"
        and not idx[:, 0].any()
        and np.array_equal(idx[:, 1:], np.argwhere(alarm))
        and mask.shape == (n,)
        and mask.dtype == bool
        and rows["candidate_xy"].shape == (n, 2)
        and rows["candidate_xy"].dtype == np.float64
        and rows["ref_frames"].shape == (n, 2)
        and rows["ref_frames"].dtype.kind == "i"
        and rows["ref_xy"].shape == (n, 2, 2)
        and rows["source"].shape == (n,),
        "Invalid candidate_xy layout",
    )
    choices = {"O0": (1,), "O2": (3,), "O-FB": (3, 4), "BLCE": (3, 4)}
    need(
        np.array_equal(mask, np.isin(rows["source"], choices[method]))
        and np.isnan(rows["candidate_xy"][~mask]).all(),
        "Invalid candidate_xy availability",
    )
    for source in choices[method]:
        selected = np.flatnonzero(rows["source"] == source)
        if not len(selected):
            continue
        t, p, j = idx[selected, 1:].T
        a, b = rows["ref_frames"][selected].T
        need(np.all((0 <= a) & (a < t) & (t < b) & (b < 20)), "Invalid reference frame")
        if source == 3:
            need(
                np.array_equal(a, rows["left"][selected])
                and np.array_equal(b, rows["right"][selected]),
                "Wrong independent reference",
            )
            xy = z["raw"]
            left = xy[a, p, j].astype(np.float64)
            right = xy[b, p, j].astype(np.float64)
            weight = (t - a) / (b - a)
            expected = left + weight[:, None] * (right - left)
        else:
            need(
                np.array_equal(a, t - 1) and np.array_equal(b, t + 1),
                "Wrong adjacent reference",
            )
            left = z["temporary"][a, p, j]
            right = z["temporary"][b, p, j]
            expected = (left + right) / 2
        pairs = rows["ref_xy"][selected]
        bad = np.flatnonzero(
            ~np.isfinite(expected).all(1)
            | (expected != rows["candidate_xy"][selected]).any(1)
            | (pairs[:, 0] != left).any(1)
            | (pairs[:, 1] != right).any(1)
        )
        if len(bad):
            pos = selected[bad[0]]
            raise ValueError(
                f"candidate_xy {method} {idx[pos].tolist()} expected {expected[bad[0]].tolist()}, got {rows['candidate_xy'][pos].tolist()}"
            )


def seal_stage(
    ticket, name, method, stage, evaluate, dependencies, load_groups=sor.public_groups
):
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
        and ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and all((base / d).resolve() == base / d for d in ("runs", "seals")),
        "Invalid SOR destination",
    )
    run = base / "runs" / name
    run.mkdir(parents=True, exist_ok=False)
    with attempt(run, "atsr-predict") as rec, _serial:
        codecs.lookup("cp437")
        groups, digest, reg = load_groups(ticket)
        permission(base, stage, digest)
        rec.update(
            schema=SCHEMA,
            run=name,
            method=method,
            stage=stage,
            version=dependencies,
            preparation_sha256=digest,
            public=ticket.stem,
            detector=reg["detector"],
            expected=sum(g["expected"] for g in groups),
        )
        index = []
        for g in groups:
            for m in g["members"]:
                token = m["token"]
                rec["current"] = token
                z, alarm = sor.window(
                    ticket.parent, m, reg["detector"]["parameters"]["threshold"]
                )
                # 计算阶段也受同一读取限制，禁止回查私有清单。
                with only(ticket.parent / (token + ".npz")):
                    data = evaluate(z, alarm, method)
                    check_coordinates(z, alarm, data, method)
                file = run / (token + ".npz")
                np.savez_compressed(file, token=token, method=method, **data)
                index.append(dict(m, group=g["group"], result=sha(file)))
        rec.pop("current")
        need(len(index) == rec["expected"], "Incomplete SOR outputs")
        save(run / "predictions.json", index)
        seal = run / "predictions_frozen.json"
        save(
            seal,
            dict(rec, ok=True, actual=len(index), sha256=sha(run / "predictions.json")),
        )
        (base / "seals").mkdir(exist_ok=True)
        with (base / "seals" / (name + ".ref")).open("x") as f:
            f.write(sha(seal) + "\n")
        return run
