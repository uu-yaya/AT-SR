"""仅在独立的 Verify 合成观测上按位置绑定随机数。不能登记成随机生成的正式清单。"""

import numpy as np

from utils.io import read, sha
from .build import fingerprint
from .manifests import SCREENING, protocol, original_id
from .population import offset_plan
from .streams import research_stream


def position(row, shape):
    if (
        not isinstance(row, list)
        or len(row) != 3
        or any(type(i) is not int or i not in range(n) for i, n in zip(row, shape))
    ):
        raise ValueError("Invalid synthetic point")
    return tuple(row)


class FixedDraw:
    """选择器仍自行生成排序键、应用互斥。这里只提供按成员匹配的均匀数或排列。"""

    def __init__(self, points, rows):
        self.points = points
        self.rows = rows

    def permutation(self, n):
        order = [tuple(r) for r in self.rows]
        if len(order) != n or set(order) != set(self.points):
            raise ValueError("Permutation must cover exactly the current pool")
        mapping = {p: i for i, p in enumerate(self.points)}
        return np.array([mapping[p] for p in order], dtype=np.intp)

    def random(self, n):
        bound = {tuple(r[:-1]): r[-1] for r in self.rows}
        if (
            len(self.rows) != n
            or set(bound) != set(self.points)
            or any(type(u) not in (float, int) or not 0 <= u < 1 for u in bound.values())
        ):
            raise ValueError("Expected one uniform per available point")
        return np.array([bound[p] for p in self.points], dtype=float)


def prepare_probe(source, options, directory, names, group, vector, dependency):
    from .selection import select, selection_population

    if (
        not source.synthetic
        or "observations" not in options
        or options["mode"] != "Verify"
        or len(options["conditions"]) != 1
        or options.get("operation", "regenerate") != "regenerate"
    ):
        raise ValueError("Controlled selection requires one synthetic Verify condition without caching")
    config = protocol(directory / options["protocol"], clean_only=False)
    path = directory / options["selection_probe"]
    case = read(path)
    if set(case) - set(SCREENING) - {"attempts"}:
        raise ValueError("Unknown controlled selection setting")
    ((split, video, clip),) = source.clips()
    p = selection_population(clip, names)
    masks = []
    for role in SCREENING:
        mask = np.zeros_like(clip.observed)
        for row in case[role]:
            m, j, t = position(row, mask.transpose(1, 2, 0).shape)
            if not clip.observed[t, m, j] or mask[t, m, j]:
                raise ValueError("Probe masks must be unique subsets of raw observations")
            mask[t, m, j] = True
        masks.append(mask)
    key = dict(
        data=source.version,
        split=split,
        video=video,
        anchor=clip.anchor,
        protocol=config["version"],
        draw=1,
        purpose=group + "-points",
        source_id=original_id(source, split, video, clip),
    )
    available = p["E"] & ~(masks[0] | masks[1])
    if vector is not None:
        available &= vector[None, None, :] > 0
    points = list(map(tuple, np.argwhere(available.transpose(1, 2, 0)).tolist()))

    def stream(seed, key, *, attempt):
        if "attempts" not in case:
            return research_stream(seed, key, attempt=attempt)
        if attempt > len(case["attempts"]):
            raise ValueError("Missing controlled attempt")
        return FixedDraw(points, case["attempts"][attempt - 1])

    plan = offset_plan(p["H"], p["E"])
    r = select(p["E"], masks, plan, key, config["seeds"][0], vector, stream, trace=True)
    r.update(**dependency, **key, screening=[fingerprint(case[role]) for role in SCREENING])
    return dict(
        ok=r["state"] in ("selected", "skipped"),
        synthetic=True,
        controlled=True,
        probe_sha256=sha(path),
        protocol=config,
        case=case,
        selections=[r],
    ), {}
