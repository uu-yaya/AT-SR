"""从来源和稀疏记录重建，独立于生成、缓存读取和随机流。"""

import math
import numpy as np

from .acceptance import compare
from .build import fingerprint
from .manifests import content, PART_JOINTS, PART_NAMES, SCREENING, OFFSETS
from .paired_checks import check_selection, check_directions, check_stored, equal

MISSING = {
    "C1": "Rand",
    "C2": "Part-5f",
    "C5": "Rand",
    "C6": "Part-5f",
    "C7": "Rand",
    "C14": "Part-20f",
    "C15": "Part-10f",
}
AXES = ("split", "video", "anchor", "draw", "seed", "source_id", "data", "protocol")


def bound(record, row):
    for k in AXES:
        compare(k, record[k], row[k])


def restore_mask(clip, row, record, purpose):
    bound(record, row)
    compare("purpose", record["purpose"], purpose)
    mask = np.zeros_like(clip.observed)
    for m, j, t in record["added"]:
        if not clip.observed[t, m, j] or mask[t, m, j]:
            raise ValueError(
                f"missing at {(t, m, j)}: expected distinct observed position, got unavailable"
            )
        mask[t, m, j] = True
    if purpose != "Rand":
        expected = np.zeros_like(mask)
        for region in record["regions"]:
            start = region["start"]
            slot = region["slot"]
            joints = PART_JOINTS[PART_NAMES.index(region["part"])]
            zone = (slice(start, start + region["length"]), slot, joints)
            expected[zone] = clip.observed[zone]
            compare("region.added", region["added"], int(expected[zone].sum()))
        equal("region membership", mask, expected)
    return mask


def reconstruct(clip, pop, row, records):
    c = row["condition"]
    masks = {}
    if c in OFFSETS:
        for purpose, key in zip(SCREENING, row["screening"], strict=True):
            masks[purpose] = restore_mask(clip, row, records["miss_id"][key], purpose)
        expected_miss = dict(zip(SCREENING, row["screening"])).get(MISSING.get(c, ""))
        compare("miss_id", row["miss_id"], expected_miss)
    elif c != "C0":
        masks[MISSING[c]] = restore_mask(
            clip, row, records["miss_id"][row["miss_id"]], MISSING[c]
        )
    elif (
        row["miss_id"] is not None or row["draw"] is not None or row["seed"] is not None
    ):
        raise ValueError("C0 cannot contain a draw or a mask")
    mask = masks[MISSING[c]] if c in MISSING else np.zeros_like(clip.observed)
    xy = clip.xy.copy()
    offset = np.zeros_like(mask)
    truth = dict(
        reference=clip.xy, reference_observed=clip.observed, missing=mask, offset=offset
    )
    if c in OFFSETS:
        selection = records["off_id"][row["off_id"]]
        directions = records["direction_id"][row["direction_id"]]
        for item in (selection, directions):
            bound(item, row)
            compare("group", item["group"], "uniform" if c == "C13" else "weighted")
        compare("off_id", directions["off_id"], row["off_id"])
        compare("screening", selection["screening"], row["screening"])
        compare("E", selection["eligible"], content(pop["E"]))
        check_selection(
            clip,
            pop,
            selection,
            list(masks.values()),
            [records["miss_id"][k] for k in row["screening"]],
        )
        check_directions(clip, selection, pop["scale"], directions)
        xy = xy.astype(np.float64)
        unit = truth["direction"] = np.zeros_like(xy)
        for item in directions["points"]:
            m, j, t = item["point"]
            angle = item["angle"]
            unit[t, m, j] = math.cos(angle), math.sin(angle)
            offset[t, m, j] = True
            xy[t, m, j] += unit[t, m, j] * (row["multiplier"] * pop["scale"][m])
    xy[mask] = 0
    obs = dict(
        xy=xy,
        observed=clip.observed & ~mask,
        frames=clip.frames,
        persons=clip.persons,
        occupied=clip.occupied,
        anchor=clip.anchor,
        ball=clip.ball,
    )
    if clip.joint_types is not None:
        obs["joint_types"] = clip.joint_types
    if c in OFFSETS:
        check_stored(
            clip, list(masks.values()), c, directions, row["multiplier"], obs, truth
        )
    for key, arrays in (("observable_id", obs), ("truth_id", truth)):
        digest = fingerprint(
            {k: v if k == "anchor" else content(v) for k, v in arrays.items()}
        )
        compare(key, digest, row[key])
    return obs, truth


def verify_arrays(path, expected, digest):
    from utils.io import sha

    from zipfile import BadZipFile
    import zlib

    try:
        with np.load(path, allow_pickle=False) as arrays:
            compare("array fields", sorted(arrays.files), sorted(expected))
            for name, value in expected.items():
                equal(name, arrays[name], value)
    except (BadZipFile, zlib.error, EOFError) as exc:
        raise ValueError(f"Damaged archive {path}: {exc}") from exc
    compare(str(path), sha(path), digest)


def check_identity(clip, row):
    excluded = {"observable", "evaluation_only", "files", "input_id"}
    if row["state"] == "verified":
        compare("label_key", row["label_key"], clip.name)
        compare("verified condition", row["condition"] in OFFSETS, True)
    else:
        excluded.update({"state", "observable_id", "truth_id", "trace"})
        expected = (
            "awaiting_offset" if row["condition"] in OFFSETS else "verification_only"
        )
        compare("state", row["state"], expected)
        if expected == "awaiting_offset" and "observable_id" in row:
            raise ValueError("Pending input has arrays")
    compare(
        "input_id",
        row["input_id"],
        fingerprint({k: v for k, v in row.items() if k not in excluded}),
    )


def rebuild_batch(source, cfg, root, baseline, *, mode, from_seal=False, on_error=None):
    """逐片段复读原始输入与独立登记的稀疏记录。此路径不访问缓存或调用抽样器。"""
    from utils.readers.anatomy import joint_names
    from . import acceptance

    names = joint_names(cfg)
    grouped: dict = {}
    for row in baseline["inputs"]:
        grouped.setdefault(row["source_id"], []).append(row)
    compare("sources", sorted(grouped), sorted(baseline["sources"]))

    def skip(split, video, anchor, exc):
        if split is None:
            on_error(None, exc)
            return
        for key, info in baseline["sources"].items():
            if (split, video, anchor) == (info["split"], info["video"], info["anchor"]):
                for row in grouped.pop(key):
                    on_error(row, exc)
                return
        raise exc

    clips = source.clips() if on_error is None else source.clips(on_error=skip)
    for split, video, clip in clips:
        key, source_info, pop = acceptance.original(split, video, clip, source, names)
        if key not in grouped:
            raise ValueError(
                f"{clip.name}: expected unique registered original, got {key}"
            )
        rows = grouped.pop(key)
        try:
            compare(clip.name, source_info, baseline["sources"][key])
        except ValueError as exc:
            if on_error is None:
                raise
            for row in rows:
                on_error(row, exc)
            continue
        sparse = (
            baseline["sparse"]
            if from_seal
            else acceptance.records(root, rows, baseline["sparse"], mode=mode)
        )
        for row in rows:
            try:
                for axis in ("split", "video", "anchor"):
                    compare(axis, row[axis], source_info[axis])
                check_identity(clip, row)
                if row["state"] == "awaiting_offset":
                    continue
                obs, truth = reconstruct(clip, pop, row, sparse)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                if on_error is None:
                    raise
                on_error(row, exc)
                continue
            yield row, clip, obs, truth
    if grouped:
        raise ValueError(f"Missing original {next(iter(grouped))}")


def trace_arrays(source, row, obs):
    trace = row["trace"]
    info, arrays = source.check_window(
        obs["xy"], obs["observed"], obs["occupied"], obs["ball"]
    )
    compare(
        "trace", info, {k: v for k, v in trace.items() if k not in ("detail", "sha256")}
    )
    return arrays


def check_cache(artifacts, row, obs, truth):
    if "trace" in row:
        trace = row["trace"]
        file = artifacts / trace["detail"]
        from utils.io import sha

        if file.resolve() != file or sha(file) != trace["sha256"]:
            raise ValueError(f"Invalid C14 trace {file}")
    for field, role, arrays in (
        ("observable", "observable", obs),
        ("evaluation_only", "truth", truth),
    ):
        path = artifacts / row[field]
        if not path.resolve().is_relative_to(artifacts):
            raise ValueError("Unexpected cache path")
        try:
            verify_arrays(path, arrays, row["files"][role])
        except ValueError as exc:
            raise ValueError(
                f"{row['split']} {row['video']}-{row['anchor']} {row['condition']} draw {row['draw']}: {exc}"
            ) from exc


def verify_batch(source, cfg, root, baseline, *, mode):
    """首次验收入口。独立重建结果先匹配内容登记，再交给验收侧核对实际存储。"""
    for row, _, obs, truth in rebuild_batch(source, cfg, root, baseline, mode=mode):
        check_cache(root, row, obs, truth)
