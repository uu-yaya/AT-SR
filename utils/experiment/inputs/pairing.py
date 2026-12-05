"""One shared draw per clip and repeat, with missingness-specific observations."""

import math

import numpy as np

from utils.readers.anatomy import TORSO, require_joints
from utils.readers.registry import sample_seed
from . import PreparedPerturbation, percent
from .streams import anonymous_scope, domain_words
from .missing import check_inferred_occupancy, missing_mask
from .offset import draw_direction, ordered_positions, injection_population, require_scale


def members(spec, condition):
    return sorted(
        (
            c
            for c in spec["conditions"]
            if c.get("pair_group") == condition["pair_group"] and c["draw"] == condition["draw"]
        ),
        key=lambda c: c["id"],
    )


def validate_groups(spec, dataset, names):
    groups = spec.get("pair_groups", {})
    used = set()
    for c in spec["conditions"]:
        if "pair_group" not in c:
            continue
        key = c["pair_group"]
        if key not in groups or set(c) - {"id", "pair_group", "draw", "magnitude", "operations"}:
            raise ValueError(f"{c['id']}: invalid paired condition or group {key!r}")
        if type(c.get("draw")) is not int or c["draw"] < 1 or set(c.get("operations", {})) - {"missing"}:
            raise ValueError(f"{c['id']}: expected a positive draw and optional missing operation")
        if not positive(c.get("magnitude")):
            raise ValueError(f"{c['id']}: expected a finite positive offset magnitude")
        used.add(key)
    if used != set(groups):
        raise ValueError("Every pairing group must have member conditions")
    for key, rule in groups.items():
        allowed = {
            "seed",
            "unit",
            "percent",
            "sampling",
            "weights",
            "frame_range",
            "min_gap",
            "min_scale_px",
            "origin_guard_px",
            "guard_magnitudes",
            "split_stream",
        }
        if set(rule) - allowed or type(rule.get("seed")) is not int or rule["seed"] < 0:
            raise ValueError(f"{key}: invalid paired sampling rule or seed")
        percent(rule)
        if rule.get("unit") not in {"pixels", "torso_lengths"} or dataset["units"] != "pixels":
            raise ValueError(f"{key}: paired offsets require pixel coordinates and an explicit unit")
        if rule["unit"] == "torso_lengths" or "min_scale_px" in rule:
            require_joints(names, TORSO, key)
        mode = rule.get("sampling", "uniform")
        if mode not in {"uniform", "weighted"} or (mode == "weighted") != ("weights" in rule):
            raise ValueError(f"{key}: weighted sampling requires weights")
        if "weights" in rule:
            weights = np.asarray(rule["weights"], dtype=float)
            if weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError(f"{key}: expected finite nonnegative joint weights")
        if any(not positive(v) for v in rule.get("guard_magnitudes", [])):
            raise ValueError(f"{key}: invalid guard magnitude")
        for field in ("origin_guard_px", "min_scale_px"):
            if field in rule and not positive(rule[field], zero=True):
                raise ValueError(f"{key}: invalid {field}")
        if "split_stream" in rule and (type(rule["split_stream"]) is not int or rule["split_stream"] < 0):
            raise ValueError(f"{key}: invalid historical split stream")


def positive(value, *, zero=False):
    return type(value) in (float, int) and math.isfinite(value) and (value >= 0 if zero else value > 0)


def draw_group(exp, dataset, conditions, clip, raw, valid, names):
    c = conditions[0]
    key, draw = c["pair_group"], c["draw"]
    rule = exp.spec["pair_groups"][key]
    if "split_stream" in rule and exp.dataset.get("id"):
        # Historical PAD-Pilot registered a numeric split namespace before the clip ID.
        namespace = [rule["split_stream"]]
    else:
        dataset_scope = exp.dataset.get("id") or anonymous_scope(exp.dataset, dataset, clip)
        domain = [dataset_scope, exp.dataset["adapter"], exp.spec["split"], key]
        if "split_stream" in rule:
            domain.append(rule["split_stream"])
        namespace = domain_words(domain)
    master, *clip_words = sample_seed(dataset, clip.name, rule["seed"])
    seed = [master, *namespace, *clip_words, draw]
    masks = {}
    common = valid.copy()
    for member in conditions:
        gap = member.get("operations", {}).get("missing")
        stream = 2 if gap and gap["mode"] == "part" else 1
        mask = missing_mask(raw, valid, gap, [*seed, stream])
        masks[member["id"]] = mask
        common &= ~mask
    lo, stop = rule.get("frame_range", [2, len(raw) - 2])
    gap_size = rule.get("min_gap", 1)
    if (
        any(type(x) is not int for x in (lo, stop, gap_size))
        or not 0 <= lo < stop <= len(raw)
        or gap_size < 1
    ):
        raise ValueError(f"{key}: invalid offset frame range or spacing")
    scale, eligible, selectable, audit = injection_population(
        raw, valid, common, slice(lo, stop), names, rule, rule["unit"]
    )
    target = math.floor(int(eligible.sum()) * percent(rule) / 100 + 0.5)
    available = selectable.transpose(1, 2, 0)
    audit["target_denominator"] = int(eligible.sum())
    for member in conditions:
        check_inferred_occupancy(
            valid, masks[member["id"]], clip.occupied,
            f"{clip.name}/{member['id']} ({key}) draw {draw}: target {target}, common positions {audit['available_positions']}"
        )
    require_scale(audit, rule, f"{clip.name}/{key} draw {draw}")
    mode = rule.get("sampling", "uniform")
    stream = 4 if mode == "weighted" else 3
    if mode == "weighted" and len(rule["weights"]) != raw.shape[2]:
        raise ValueError(f"{key}: weight count differs from joint count")
    try:
        positions = ordered_positions(
            available, mode, np.random.default_rng([*seed, stream, 0]), rule.get("weights"), target, gap_size
        )
    except ValueError as exc:
        raise ValueError(
            f"{clip.name}/{key} draw {draw}: target {target}, common positions {audit['available_positions']}; {exc}"
        ) from exc
    magnitudes = sorted({m["magnitude"] for m in conditions} | set(rule.get("guard_magnitudes", [])))
    rng = np.random.default_rng([*seed, stream, 1])
    unit = np.zeros(raw.shape, dtype=np.float64)
    for person, joint, rel in positions:
        point = (rel + lo, person, joint)
        lengths = [m * scale[person] for m in magnitudes]
        _, dx, dy, _ = draw_direction(rng, raw[point], lengths, rule.get("origin_guard_px", 1e-8))
        unit[point] = dx, dy
    off = unit.any(axis=-1)
    for member in conditions:
        xy = raw.copy()
        delta = unit * (member["magnitude"] * scale[None, :, None, None])
        xy[off] += delta[off]
        mask = masks[member["id"]]
        xy[mask] = 0
        yield member, PreparedPerturbation(xy=xy, missing=mask, offset=off, direction=unit, audit=audit)
