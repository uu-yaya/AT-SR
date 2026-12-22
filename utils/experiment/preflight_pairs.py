"""F03。内存中生成受限小样本。由准备侧独立保管清单、评分参照和外部摘要。"""

from copy import deepcopy

import numpy as np

from utils.readers.anatomy import COCO
from utils.readers.clip import Clip
from .inputs import (
    direction_records,
    manifests,
    offset_inputs,
    reconstruction,
    selection,
    whole_window,
)
from .inputs.acceptance import compare
from .inputs.population import offset_plan, population
from .preflight import digest
from .preflight_pair_contract import (
    MODE,
    need,
    pair_plan,
    pair_request,
    stream_key,
    synthetic_b2,
    validate_b2,
    validate_request,
)
from .preflight_sources import verify_view

__all__ = [
    "pair_plan",
    "pair_request",
    "synthetic_b2",
    "prepare_pairs",
    "replay_pairs",
    "PairBlocked",
]


class PairBlocked(ValueError):
    """正计划短缺或重抽耗尽。保留原件身份、目标和失败记录，不发布部分结果。"""

    def __init__(self, row, reason, detail):
        self.failure = dict(
            mode=MODE,
            formal_eligible=False,
            state="blocked",
            source=deepcopy(row),
            reason=reason,
            detail=deepcopy(detail),
        )
        super().__init__(
            f"{row['source_id']} {row['condition']} draw {row['draw']}: {reason}"
        )


def _admit(view, request, b2):
    weighted = validate_request(request)
    binding = verify_view(view, "prepare", request["split"])["binding"]
    proof, weights = validate_b2(b2) if weighted else (None, None)
    return dict(request=deepcopy(request), binding=binding, b2=proof), weights


def _rows(view, request):
    # 本次只取合成名册前若干件。组内顺序、成员身份从外部视图重新取得。
    members = view["rows"][: request["sample_size"]]
    for source in members:
        clip = Clip(
            name=source["member"],
            anchor=source["anchor"],
            frames=np.array(source["frames"]),
            persons=np.array(source["persons"]),
            xy=source["xy"],
            observed=source["observed"],
            occupied=source["occupied"],
            ball=source["ball"],
            joint_types=None,
            boxes=None,
            sources={},
        )
        pop = population(clip.xy, clip.observed, COCO)
        for c, draw in request["versions"]:
            row = dict(**stream_key(source, request, draw), condition=c)
            yield clip, pop, row


def _mask(clip, row, purpose, cache, records):
    if purpose not in cache:
        key = dict({k: row[k] for k in reconstruction.AXES}, purpose=purpose)
        seed = key.pop("seed")
        generate = (
            whole_window.whole_window if purpose == "Part-20f" else manifests.manifest
        )
        try:
            item, mask = generate(clip, key, seed)
        except whole_window.Exhausted as err:
            raise PairBlocked(row, "C14 exhausted", err.attempts) from err
        records["miss_id"][item["miss_id"]] = item
        cache[purpose] = item["miss_id"], mask
    return cache[purpose]


def _offset(clip, pop, row, masks, cache, records, proof, weights):
    group = "uniform" if row["condition"] == "C13" else "weighted"
    if group not in cache:
        key = {k: row[k] for k in reconstruction.AXES}
        mass = None if group == "uniform" else weights
        plan = offset_plan(pop["H"], pop["E"])
        chosen = selection.select(
            pop["E"],
            masks,
            plan,
            dict(key, purpose=group + "-points"),
            key["seed"],
            mass,
        )
        chosen.update(
            key,
            purpose=group + "-points",
            screening=row["screening"],
            eligible=manifests.content(pop["E"]),
        )
        if mass is not None:
            chosen.update(weights=mass.tolist(), b2=proof)
        if (
            chosen["state"] not in ("selected", "skipped")
            or len(chosen["points"]) != plan["N"]
        ):
            raise PairBlocked(row, "point shortage", chosen)
        chosen["off_id"] = digest(chosen)
        binding = dict(
            key, group=group, purpose=group + "-directions", off_id=chosen["off_id"]
        )
        directions = direction_records.create(clip, chosen, binding, pop["scale"])
        if directions["failed"]:
            raise PairBlocked(
                row, "direction rejected", dict(selection=chosen, directions=directions)
            )
        records["off_id"][chosen["off_id"]] = chosen
        records["direction_id"][directions["direction_id"]] = directions
        cache[group] = directions
    directions = cache[group]
    k = offset_inputs.AMPLITUDES[row["condition"]]
    row.update(
        multiplier=k,
        off_id=directions["off_id"],
        direction_id=directions["direction_id"],
    )
    return directions


def _array_id(values):
    return digest(
        {k: v if k == "anchor" else manifests.content(v) for k, v in values.items()}
    )


def _generate(clip, pop, row, cache, records, proof, weights):
    condition = row["condition"]
    missing = np.zeros_like(clip.observed)
    row["miss_id"] = None
    if condition in reconstruction.MISSING:
        purpose = reconstruction.MISSING[condition]
        row["miss_id"], missing = _mask(clip, row, purpose, cache, records)
    obs = dict(
        persons=clip.persons,
        frames=clip.frames,
        occupied=clip.occupied,
        anchor=clip.anchor,
        observed=clip.observed & ~missing,
        ball=clip.ball,
    )
    truth = dict(reference=clip.xy, reference_observed=clip.observed, missing=missing)
    if condition in manifests.OFFSETS:
        screens = [_mask(clip, row, p, cache, records) for p in manifests.SCREENING]
        row["screening"] = [k for k, _ in screens]
        directions = _offset(
            clip, pop, row, [m for _, m in screens], cache, records, proof, weights
        )
        result = offset_inputs.materialize(clip, missing, row["multiplier"], directions)
        obs["xy"] = result.xy
        truth.update(direction=result.direction, offset=result.offset)
    else:
        obs["xy"] = clip.xy.copy()
        obs["xy"][missing] = 0
        truth["offset"] = np.zeros_like(missing)
    row.update(observable_id=_array_id(obs), truth_id=_array_id(truth))
    row["token"] = digest(row)
    return deepcopy(obs), deepcopy(truth)


def prepare_pairs(view, request, b2=None):
    """仅准备侧调用。返回私有三层材料与须独立留存的指纹，绝不传整包给预测。"""
    header, weights = _admit(view, request, b2)
    records = dict(miss_id={}, off_id={}, direction_id={})
    manifest = dict(**header, records=records, rows=[])
    bundle = dict(manifest=manifest, observable=[], evaluation=[])
    caches = {}
    for clip, pop, row in _rows(view, request):
        cache = caches.setdefault((clip.name, row["draw"]), {})
        obs, truth = _generate(clip, pop, row, cache, records, header["b2"], weights)
        manifest["rows"].append(row)
        bundle["observable"].append(obs)
        bundle["evaluation"].append(truth)
    return bundle, digest(manifest)


def _regions(clip, record, purpose):
    if purpose == "Rand":
        compare("Rand.regions", record["regions"], [])
        return
    slots = np.flatnonzero(clip.occupied).tolist()
    compare("slots", record["slots"], slots)
    regions = record["regions"]
    n = 5 if purpose == "Part-5f" else 20
    need(
        len(regions) == len({(r["slot"], r["part"]) for r in regions}) == len(slots),
        "Expected n distinct slot/part pairs",
    )
    for r in regions:
        need(
            r["slot"] in slots
            and r["part"] in manifests.PART_NAMES
            and r["length"] == n
            and 0 <= r["start"] <= 20 - n,
            "Invalid part or interval",
        )
    if n == 20:
        need(
            record["attempts"][-1]["regions"] == regions
            and not record["attempts"][-1]["lost"],
            "C14 lost original slot",
        )


def _check_record(clip, pop, row, records, links, proof, weights):
    def bind(kind, ref, purpose):
        item = records[kind][ref]
        need(
            item[kind] == ref == digest({k: v for k, v in item.items() if k != kind}),
            f"{kind}: damaged manifest",
        )
        compare(kind + ".purpose", item["purpose"], purpose)
        key = (clip.name, row["draw"], purpose)
        compare("paired identity", links.setdefault(key, ref), ref)
        return item

    c = row["condition"]
    purpose = reconstruction.MISSING.get(c)
    if purpose:
        _regions(clip, bind("miss_id", row["miss_id"], purpose), purpose)
    if c not in manifests.OFFSETS:
        return
    for key, ref in zip(manifests.SCREENING, row["screening"], strict=True):
        _regions(clip, bind("miss_id", ref, key), key)
    group = "uniform" if c == "C13" else "weighted"
    item = bind("off_id", row["off_id"], group + "-points")
    bind("direction_id", row["direction_id"], group + "-directions")
    plan = offset_plan(pop["H"], pop["E"])
    need(
        item["state"] in ("selected", "skipped")
        and item["N"] == item["actual"] == plan["N"]
        and item["e"] == plan["e"],
        "Invalid selection plan",
    )
    if group == "weighted":
        compare("B2 receipt", item["b2"], proof)
        compare("B2 weights", item["weights"], weights.tolist())
    else:
        need("weights" not in item and "b2" not in item, "C13 has weight dependency")
    key = (clip.name, row["draw"], "common")
    compare("C4/C13 pool", links.setdefault(key, item["pool"]), item["pool"])


def replay_pairs(view, request, bundle, pin, b2=None):
    """受控侧按当前 F02 来源独立重建并验三层，全部成功后只交付匿名观测。"""
    header, weights = _admit(view, request, b2)
    need(
        type(bundle) is dict
        and set(bundle) == {"manifest", "observable", "evaluation"},
        "Expected three layers",
    )
    manifest = bundle["manifest"]
    need(digest(manifest) == pin, "External manifest pin mismatch")
    compare(
        "batch",
        {k: v for k, v in manifest.items() if k not in ("rows", "records")},
        header,
    )
    public, links = [], {}
    iterator = zip(
        _rows(view, request),
        manifest["rows"],
        bundle["observable"],
        bundle["evaluation"],
        strict=True,
    )
    for (clip, pop, expected), row, visible, truth in iterator:
        for field, value in expected.items():
            compare(field, row[field], value)
        compare(
            "token",
            row["token"],
            digest({k: v for k, v in row.items() if k != "token"}),
        )
        _check_record(clip, pop, row, manifest["records"], links, header["b2"], weights)
        obs, score = reconstruction.reconstruct(clip, pop, row, manifest["records"])
        for layer, original, stored in (
            ("observable", obs, visible),
            ("evaluation", score, truth),
        ):
            need(set(stored) == set(original), f"{layer}: field mismatch")
            need(
                _array_id(stored) == _array_id(original),
                f"{row['token']} {layer}: changed content",
            )
        public.append(dict(token=row["token"], **deepcopy(obs)))
    return dict(mode=MODE, formal_eligible=False, rows=public)
