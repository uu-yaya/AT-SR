"""共同 20 帧。按来源分别抽样，V/R 与各修复方法在同一来源内共用输入。"""

from types import SimpleNamespace

import numpy as np
from atsr.pipeline import repair_window
from utils.experiment.inputs import manifests, paired_checks, selection
from utils.experiment.inputs.population import offset_plan, population
from utils.experiment.nba.perturb import _angles
from utils.experiment.volleyball_weak.runner.repair import repair
from utils.io import bits, need, observed
from utils.readers.anatomy import COCO


def inputs(xy, sample_id, source, cfg):
    """22 个版本。C3–C7 是相应异常组合，所有偏移均使用位置均匀抽样。"""
    need(
        xy.shape == (20, 12, 17, 2)
        and xy.dtype == np.float64
        and np.isfinite(xy).all()
        and source in ("FS-20", "WS-20"),
        "Bad paired source",
    )
    obs = observed(xy)
    clip = SimpleNamespace(
        xy=xy, observed=obs, occupied=obs.any((0, 2)), name=sample_id
    )
    pop = population(xy, obs, COCO)
    plan = offset_plan(pop["H"], pop["E"])
    scale = pop["scale"]
    empty = np.zeros_like(obs)
    yield "C0", 0, xy.copy(), empty, empty, scale
    video, anchor = sample_id.split("-")
    for draw, seed in enumerate(cfg["seeds"], 1):
        key = dict(
            protocol=cfg["schema"],
            data=cfg["source_domains"][source],
            split="validation",
            video=video,
            anchor=int(anchor),
            draw=draw,
        )
        masks = [
            manifests.manifest(clip, dict(key, purpose=k), seed)[1]
            for k in ("Rand", "Part-5f")
        ]
        sel = selection.select(
            pop["E"], masks, plan, dict(key, purpose="uniform-points"), seed, None
        )
        need(
            sel["actual"] == plan["N"]
            and sel["state"] in ("selected", "skipped")
            and not sel["retries"],
            "Unexpected uniform sampling shortage or retry",
        )
        paired_checks.check_selection(clip, pop, sel, masks)
        pts = np.asarray(sel["points"], dtype=np.int16).reshape(-1, 3)
        _, unit, _ = _angles(
            xy, scale, pts, dict(key, purpose="uniform-directions", seed=seed)
        )
        m, j, t = pts.T
        delta = empty.copy()
        delta[t, m, j] = True
        rand, part = masks
        for condition, miss, k in (
            ("C1", rand, 0),
            ("C2", part, 0),
            ("C3", empty, 1),
            ("C4", empty, 2),
            ("C5", rand, 2),
            ("C6", part, 2),
            ("C7", rand, 1),
        ):
            raw = xy.copy()
            raw[miss] = 0
            off = delta if k else empty
            if k:
                raw[t, m, j] += (k * scale[m, None]) * unit
                actual = np.linalg.norm(raw[t, m, j] - xy[t, m, j], axis=1)
                need(
                    np.allclose(actual, k * scale[m], atol=1e-10, rtol=0),
                    "Wrong offset magnitude",
                )
            need(
                np.array_equal(observed(raw), obs & ~miss)
                and np.array_equal(observed(raw).any((0, 2)), clip.occupied)
                and not (off & miss).any()
                and np.array_equal((raw != xy).any(-1), miss | off),
                "Wrong perturbation or changed slot occupancy",
            )
            yield condition, draw, raw, miss, off, scale


def predict(raw, cuts):
    """只把受扰的 20 帧交给修复器。共享 Miss-Only，V 档另与原冻结入口逐点核对。"""
    original = bits(raw)
    raw.setflags(write=False)
    observed_input = observed(raw)
    missing = ~observed_input & observed_input.any((0, 2))[None, :, None]
    frozen = repair_window(raw)
    output = {"Miss-Only": repair(raw, "Miss-Only")}
    need(not output["Miss-Only"]["alarm"].any(), "Miss-Only alarm")
    for tag, cutoff in cuts.items():
        naive, full = "Naive-Rep-" + tag, "AT-SR-" + tag
        for method in (naive, full):
            output[method] = repair(raw, method, cutoff=cutoff)
        p, q = output[naive], output[full]
        expected = frozen.pad.peak & (frozen.pad.score > cutoff)
        need(
            np.array_equal(p["alarm"], q["alarm"])
            and np.array_equal(p["alarm"][2:-2], expected)
            and not p["alarm"][[0, 1, 18, 19]].any()
            and np.array_equal(
                p["coordinates"][missing], output["Miss-Only"]["coordinates"][missing]
            ),
            "Different alerts or changed input endpoints",
        )
        if tag == "V":
            for field, target in (
                ("coordinates", frozen.coordinates),
                ("post_valid", frozen.post_valid),
                ("M_remain", frozen.M_remain),
                ("accepted", frozen.offset_accepted),
                ("after_offsets", frozen.after_offsets),
            ):
                need(np.array_equal(q[field], target), f"V parity failed for {field}")
    for state in output.values():
        need(
            np.array_equal(state["explicit_missing"], missing)
            and not (state["accepted"] & ~state["alarm"]).any()
            and np.array_equal(state["M_remain"], missing & ~state["post_valid"])
            and np.array_equal(state["post_valid"], output["Miss-Only"]["post_valid"])
            and not (observed_input & ~state["post_valid"]).any()
            and np.isfinite(state["coordinates"]).all(),
            "Different recovery scope or incorrect state",
        )
    need(original == bits(raw), "Modified input")
    return output


def identity(ids, ambiguous):
    """只对 WS 的内部中心按三帧跟踪编号分层，0 同号、1 变化、2 无法判定。"""
    known = (ids >= 0) & ~ambiguous[:, None]
    valid = known[:-2] & known[1:-1] & known[2:]
    changed = (ids[:-2] != ids[1:-1]) | (ids[1:-1] != ids[2:])
    group = np.full((20, 12), 2, dtype=np.uint8)
    group[1:-1] = np.where(valid, changed, 2)
    return group


def score(clean, missing, offset, scale, state, group=None):
    """只在封存结果后调用。原生缺失仅计覆盖，不用于配对误差。"""
    obs = observed(clean)
    native = ~obs & obs.any((0, 2))[None, :, None]
    bg = obs & ~missing & ~offset
    final = state["coordinates"]
    filled = missing & state["post_valid"]
    eligible = filled & (np.isfinite(scale) & (scale > 0))[None, :, None]
    need(
        not (missing & offset).any()
        and not ((missing | offset) & ~obs).any()
        and np.array_equal(state["explicit_missing"], native | missing)
        and np.array_equal(state["observed"], obs & ~missing),
        "Input/reference mismatch",
    )
    err = np.linalg.norm(final - clean, axis=-1)

    def error(mask):
        t, m, j = np.where(mask)
        values = err[t, m, j] / scale[m]
        need(np.isfinite(values).all(), "Scale not available")
        return float(values.sum())

    result = dict(
        native=int(native.sum()),
        native_filled=int((native & state["post_valid"]).sum()),
        artificial=int(missing.sum()),
        filled=int(filled.sum()),
        evaluable=int(eligible.sum()),
        sum_miss=error(eligible),
        targets=int(offset.sum()),
        sum_off=error(offset),
        background=int(bg.sum()),
        modified=int((bg & (err > 1e-6)).sum()),
        alarms=int(state["alarm"].sum()),
        accepted=int(state["accepted"].sum()),
        reject=int(state["reject"] != 0),
    )
    if group is not None:
        for i, name in enumerate(("same", "changed", "unclear")):
            mask = offset & (group == i)[..., None]
            result[name + "_targets"] = int(mask.sum())
            result[name + "_sum_off"] = error(mask)
        need(
            sum(result[k + "_targets"] for k in ("same", "changed", "unclear"))
            == result["targets"],
            "ID groups do not partition targets",
        )
    return result
