"""按 #34 的有序清单绑定七档方向。各点保留独立重抽记录，失败清单不登记。"""

import math

from filelock import FileLock

from utils.io import read, save, sha
from . import directions
from .build import fingerprint
from .manifests import read_binding
from .streams import research_stream


def random_angle(key, point, attempt):
    rng = research_stream(key["seed"], key, position=point, attempt=attempt)
    return rng.uniform(0.0, math.tau)


def create(clip, selection, binding, scales):
    points = []
    for i, point in enumerate(selection["points"]):
        m, j, t = point
        r = directions.propose(
            clip.xy[t, m, j], scales[m], point, binding, random_angle
        )
        points.append(dict(order=i, frame=int(clip.frames[t]), **r))
    bad = [p["order"] for p in points if p["state"] != "accepted"]
    result = dict(
        **binding,
        points=points,
        failed=bad,
        attempts=sum(r["attempt_count"] for r in points),
        retries=sum(r["retries"] for r in points),
    )
    if not bad:
        result["direction_id"] = fingerprint(result)
    return result


def registered_directions(
    store, clip, selection, scales, version, operation, generation
):
    binding = {
        k: selection[k]
        for k in (
            "protocol",
            "data",
            "split",
            "video",
            "anchor",
            "draw",
            "seed",
            "source_id",
            "off_id",
            "group",
        )
    }
    binding.update(purpose=selection["group"] + "-directions", generator=version)
    index = store / "bindings" / (fingerprint(binding) + ".json")
    records = store / "records"
    index.parent.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index) + ".lock"):
        existing = read_binding(index, "direction_id")
        if existing is not None:
            path = records / (existing["direction_id"] + ".json")
            if (
                not path.resolve().is_relative_to(records)
                or sha(path) != existing["sha256"]
            ):
                raise ValueError(f"Damaged directions {path}")
            old = read(path)
            if (
                fingerprint({k: v for k, v in old.items() if k != "direction_id"})
                != existing["direction_id"]
                or old["direction_id"] != existing["direction_id"]
                or any(old[k] != v for k, v in binding.items())
            ):
                raise ValueError(f"Direction binding differs at {index}")
            if operation == "resume":
                generation["directions_reused"] += 1
                return old
        row = create(clip, selection, binding, scales)
        generation["directions_generated"] += 1
        if existing is not None and row != old:
            raise ValueError(f"Regenerated directions differ at {index}")
        if row["failed"]:
            return row
        record = records / (row["direction_id"] + ".json")
        if record.exists() and read(record) != row:
            raise ValueError(f"Conflicting direction record at {record}")
        if not record.exists():
            save(record, row)
        if existing is None:
            save(index, dict(direction_id=row["direction_id"], sha256=sha(record)))
        return row
