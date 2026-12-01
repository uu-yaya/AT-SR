"""Draw missing masks, eligible offset positions and directions once per sample and draw."""
import math
import numpy as np

from .missing import generate_mask
from .offset import draw_direction, ordered_positions, person_scale
from ..io import observed

MODES = {"均匀":"uniform","加权":"weighted"}
STREAMS = {"S10":1, "P20":2, "uniform":3, "weighted":4}


def draw_shared(xy, name, rep, group, conditions, cfg, weights, parts, modes):
    video, sample = map(int, name.split("-"))
    seed = [cfg["master_seed"], 0 if group == "calibration" else 1, video, sample, rep]
    masks = {}
    for rule in ("S10","P20"):
        cond = next(c for c in conditions.values() if c["missing"] == rule)
        old = {"mode":rule[0], "percent":cond["missing_pct"], "length":cond["length"]}
        masks[rule] = generate_mask(xy[None], old, [*seed,STREAMS[rule]], parts)[0][0]
    lo, hi = cfg["centres_inclusive"]
    gen = cfg["generation"]
    initial = observed(xy)
    people = initial.any(axis=(0,2))
    if not initial[:,people].all():
        raise ValueError("原输入有局部缺失，请复核抽样分母")
    for mask in masks.values():
        if (mask & ~initial).any() or not np.array_equal((initial & ~mask).any(axis=(0,2)),people):
            raise ValueError("缺失注入改变了人物身份或包含原本无坐标的位置")
    scale = person_scale(xy)
    eligible = initial[lo:hi+1] & (scale >= gen["min_injection_scale_px"])[None,:,None]
    candidates = (eligible & ~masks["S10"][lo:hi+1] & ~masks["P20"][lo:hi+1]).transpose(1,2,0)
    ratios = {c["ratio"] for c in conditions.values() if c["magnitude"]}
    if len(ratios) != 1:
        raise ValueError("共用错点集需要单一错点比例")
    n = math.floor(float(eligible.sum())*ratios.pop()/100 + .5)
    magnitudes = sorted({c["magnitude"] for c in conditions.values() if c["magnitude"]})
    directions = {}
    for mode in modes:
        code = STREAMS[mode]
        selected = ordered_positions(candidates, mode, np.random.default_rng([*seed,code,0]),
                                           weights,n,gen["gap"])
        direction_rng = np.random.default_rng([*seed,code,1])
        unit = np.zeros(xy.shape, dtype=np.float64)
        for person,joint,relative in selected:
            t = relative+lo
            lengths = [m*scale[person] for m in magnitudes]
            _, ux, uy, _ = draw_direction(direction_rng, xy[t,person,joint], lengths, gen["origin_guard_px"])
            unit[t,person,joint] = (ux,uy)
        directions[mode] = unit
        truth = unit.any(axis=-1)
        if truth.sum()!=n or (truth & (masks["S10"]|masks["P20"])).any():
            raise ValueError("错点数量或中心互斥失败")
        if any((truth[d:] & truth[:-d]).any() for d in range(1,gen["gap"])):
            raise ValueError("偏移间隔不符")
    return masks, directions


def reconstruct(xy, condition, masks, units):
    out = xy.copy()
    if condition["magnitude"]:
        direction = units[MODES[condition["mode"]]]
        hit = direction.any(axis=-1)
        scale = person_scale(xy)[None,:,None,None]
        moved = direction * (condition["magnitude"]*scale)
        out[hit] += moved[hit]
    if condition["missing"] != "原始":
        out[masks[condition["missing"]]] = 0
    return out
