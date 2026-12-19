"""Verify 的 C3–C13 配对输入。按片段轮次复用 #34 清单，逐组单独核验。"""

from pathlib import Path

from filelock import FileLock
import numpy as np

from utils.io import read, save, sha
from . import PreparedPerturbation, directions, direction_records, paired_checks
from .build import fingerprint
from .direction_records import registered_directions
from .manifests import MASKS, SCREENING, original_id, publish, registered_mask
from .selection import selection_population


AMPLITUDES = dict(
    C3=1.0,
    C4=2.0,
    C5=2.0,
    C6=2.0,
    C7=1.0,
    C8=0.5,
    C9=0.75,
    C10=1.25,
    C11=1.5,
    C12=1.75,
    C13=2.0,
)


def materialize(clip, mask, k, row):
    xy = clip.xy.astype(np.float64)
    unit = np.zeros_like(xy)
    offset = np.zeros_like(mask)
    for point in row["points"]:
        m, j, t = point["point"]
        xy[t, m, j] = point["landings"][directions.MULTIPLIERS.index(k)]
        unit[t, m, j] = point["unit"]
        offset[t, m, j] = True
    xy[mask] = 0
    return PreparedPerturbation(xy=xy, missing=mask, offset=offset, direction=unit)


def publish_condition(artifacts, clip, input_row, masks, row):
    c = input_row["condition"]
    k = AMPLITUDES[c]
    idx = SCREENING.index(MASKS[c]) if c in MASKS else None
    mask = np.zeros_like(clip.observed) if idx is None else masks[idx].copy()
    miss_id = None if idx is None else input_row["screening"][idx]
    perturbation = materialize(clip, mask, k, row)
    paired_checks.equal("missing", perturbation.missing, mask)
    output = publish(artifacts, "Verify", clip, mask, record=perturbation)
    with (
        np.load(artifacts / output["observable"], allow_pickle=False) as obs,
        np.load(artifacts / output["evaluation_only"], allow_pickle=False) as truth,
    ):
        paired_checks.check_stored(clip, masks, c, row, k, obs, truth)
    input_row.update(
        multiplier=k,
        label_key=clip.name,
        seed=row["seed"],
        miss_id=miss_id,
        direction_id=row["direction_id"],
        state="verified",
    )
    # 以实际数组身份区分输入，避免目录、文件名或压缩细节进入身份。
    identity = dict(
        **input_row, observable_id=output["observable_id"], truth_id=output["truth_id"]
    )
    input_row.update(input_id=fingerprint(identity), **output)


def screening(store, clip, selection):
    records, masks = [], []
    for role, expected in zip(SCREENING, selection["screening"], strict=True):
        key = {
            k: selection[k]
            for k in (
                "protocol",
                "data",
                "split",
                "video",
                "anchor",
                "draw",
                "source_id",
                "synthetic",
            )
        }
        key["purpose"] = role
        item, mask = registered_mask(
            store, clip, key, selection["seed"], "resume", dict(generated=0, reused=0)
        )
        if item["miss_id"] != expected:
            raise ValueError(f"{role}: expected {expected}, got {item['miss_id']}")
        records.append(item)
        masks.append(mask)
    return masks, records


def prepare_pairs(
    source, options, artifacts, names, result, generation, *, uniform=None
):
    root = artifacts / "Verify"
    store = root / "directions"
    implementation = {
        p.name: sha(p)
        for p in (
            Path(__file__),
            Path(directions.__file__),
            Path(direction_records.__file__),
            Path(paired_checks.__file__),
        )
    }
    version = fingerprint(implementation)
    registration = (
        store / "protocols" / (fingerprint(result["protocol"]["version"]) + ".json")
    )
    registration.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(registration) + ".lock"):
        if registration.exists() and read(registration) != implementation:
            raise ValueError("Direction implementation differs from registered version")
        if not registration.exists():
            save(registration, implementation)
    generation.update(directions_generated=0, directions_reused=0)
    result.update(
        direction_generator=implementation,
        precision=directions.PRECISION,
        multipliers=list(directions.MULTIPLIERS),
        directions=[],
        failures=[],
        pairs=[],
    )
    pending: dict = {}
    for item in result["inputs"]:
        pending.setdefault(item["off_id"], []).append(item)
    groups: dict = {}
    for selection in result["selections"]:
        groups.setdefault(selection["source_id"], []).append(selection)
    for split, video, clip in source.clips():
        origin = original_id(source, split, video, clip)
        pop = selection_population(clip, names)
        for selection in groups.pop(origin):
            if "off_id" not in selection:
                continue
            rows = pending.pop(selection["off_id"])
            try:
                masks, records = screening(root / "missing", clip, selection)
                paired_checks.check_selection(clip, pop, selection, masks, records)
                row = registered_directions(
                    store,
                    clip,
                    selection,
                    pop["scale"],
                    version,
                    options.get("operation", "regenerate"),
                    generation,
                )
                result["directions"].append(row)
                if row["failed"]:
                    point = row["points"][row["failed"][0]]
                    raise ValueError(f"{point['point']}: {point['state']}")
                paired_checks.check_directions(clip, selection, pop["scale"], row)
                checked = []
                for item in rows:
                    candidate = item.copy()
                    if uniform is not None and item["condition"] == "C13":
                        candidate = uniform[(origin, item["draw"])]
                        if (
                            candidate["off_id"] != item["off_id"]
                            or candidate["direction_id"] != row["direction_id"]
                            or candidate["screening"] != item["screening"]
                        ):
                            raise ValueError(
                                "Uniform binding changed during weight-only update"
                            )
                    else:
                        publish_condition(artifacts, clip, candidate, masks, row)
                    checked.append(candidate)
                for item, candidate in zip(rows, checked, strict=True):
                    item.update(candidate)
            except (OSError, ValueError, KeyError) as error:
                result["failures"].append(
                    dict(
                        off_id=selection["off_id"],
                        sample=clip.name,
                        draw=selection["draw"],
                        reason=str(error),
                    )
                )
                for item in rows:
                    item["state"] = "blocked"
    if groups or set(pending) - {None}:
        raise ValueError("Incomplete pairing")
    result["coverage"] = dict(
        expected=len(result["originals"]) * len(options["conditions"]) * 3,
        verified=sum(i["state"] == "verified" for i in result["inputs"]),
        blocked=sum(i["state"] == "blocked" for i in result["inputs"]),
    )
    if (
        len({(i["source_id"], i["draw"], i["condition"]) for i in result["inputs"]})
        != result["coverage"]["expected"]
    ):
        raise ValueError("Missing or duplicate input identity")
    result["directions"].sort(
        key=lambda r: (r["split"], r["video"], r["anchor"], r["draw"], r["group"])
    )
    check_groups(result)
    result["ok"] = result["ok"] and not result["failures"]


def check_groups(result):
    selections = {s["off_id"]: s for s in result["selections"] if "off_id" in s}
    batches: dict = {}
    for row in result["inputs"]:
        batches.setdefault((row["source_id"], row["draw"]), {})[row["condition"]] = row
    for (source_id, draw), batch in batches.items():
        if "C4" not in batch or "C13" not in batch:
            continue
        a, b = batch["C4"], batch["C13"]
        state = "blocked"
        if a["state"] == b["state"] == "verified":
            left, right = selections[a["off_id"]], selections[b["off_id"]]
            if (
                any(
                    left[k] != right[k]
                    for k in ("pool", "N", "actual", "screening", "e")
                )
                or a["multiplier"] != b["multiplier"]
            ):
                raise ValueError(f"C4/C13 mismatch at {source_id} draw {draw}")
            state = "passed"
        result["pairs"].append(
            dict(
                source_id=source_id,
                draw=draw,
                state=state,
                C4=a.get("input_id"),
                C13=b.get("input_id"),
            )
        )
