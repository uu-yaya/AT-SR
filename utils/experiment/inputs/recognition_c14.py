"""合成整窗缺失，按 P0 登记抽取。复评只回放登记的区域和索引。"""

import numpy as np
from utils.io import need
from .. import recognition_contract as rc, recognition_table as spec
from ..scoring.recognition_pairing import point_coordinates
from . import recognition_cases as cases, whole_window, manifests, reconstruction
from .build import fingerprint as fp


def axes(base, i, source, draw):
    k = cases.base(base["protocol"], i, source, draw)
    seed = k.pop("seed")
    return dict(k, purpose="Part-20f"), seed


def masked(x, mask):
    xy = x["xy"].copy()
    xy[mask] = 0
    return dict(x, xy=xy, observed=x["observed"] & ~mask)


def generate(samples, base):
    windows = {}
    records = {}
    for draw in rc.config()["draws"]:
        rows = []
        for i, ref in enumerate(base["windows"]["C0"]):
            sid = ref["sample"]
            x = samples[sid]
            key, seed = axes(base, i, sid, draw)
            item, mask = whole_window.whole_window(cases.clip(x), key, seed)
            value = masked(x, mask)
            ident = spec.observable(value)
            samples[ident] = value
            records[item["miss_id"]] = item
            rows.append(
                dict(
                    sample=ident,
                    source_id=sid,
                    miss_id=item["miss_id"],
                    draw=draw,
                    condition="C14",
                )
            )
        windows[spec.window_name("C14", draw)] = rows
    return dict(windows=windows, records=records)


def region_mask(x, regions):
    slots = np.flatnonzero(x["occupied"]).tolist()
    need(
        len(regions) == len(slots)
        and len({(v["slot"], v["part"]) for v in regions}) == len(slots),
        "C14 duplicate or missing region",
    )
    mask = np.zeros_like(x["observed"])
    for r in regions:
        m = r["slot"]
        need(type(m) is int and m in slots, "Bad occupied slot")
        j = manifests.PART_JOINTS[manifests.PART_NAMES.index(r["part"])]
        mask[:, m, j] = x["observed"][:, m, j]
        need(
            fp(r)
            == fp(
                dict(
                    slot=m,
                    part=r["part"],
                    start=0,
                    length=20,
                    added=int(mask[:, m, j].sum()),
                )
            ),
            "C14 region mismatch",
        )
    return mask


def audit(samples, base, extra):
    seen = set()
    expected = {}
    for draw in rc.config()["draws"]:
        w = spec.window_name("C14", draw)
        checks = []
        for i, (ref, row) in enumerate(
            zip(base["windows"]["C0"], extra["windows"][w], strict=True)
        ):
            sid = ref["sample"]
            x = samples[sid]
            key, seed = axes(base, i, sid, draw)
            mid = row["miss_id"]
            record = extra["records"][mid]
            slots = np.flatnonzero(x["occupied"]).tolist()
            attempts = record["attempts"]
            n = len(attempts)
            need(
                (1 <= n <= whole_window.LIMIT) if slots else n == 0,
                "C14 invalid attempt count",
            )
            for number, a in enumerate(attempts, 1):
                trial = region_mask(x, a["regions"])
                lost = np.flatnonzero(
                    x["occupied"] & ~(x["observed"] & ~trial).any((0, 2))
                ).tolist()
                need(
                    bool(lost) == (number < n)
                    and fp(a)
                    == fp(dict(regions=a["regions"], lost=lost, attempt=number)),
                    "C14 invalid retry",
                )
            regions = attempts[-1]["regions"] if n else []
            mask = region_mask(x, regions)
            point_coordinates(record["added"], offset=False)
            item = dict(
                key,
                seed=seed,
                slots=slots,
                observations=int(x["observed"].sum()),
                regions=regions,
                skipped=not slots,
                attempt_count=n,
                attempts=attempts,
                retries=max(n - 1, 0),
                added=np.argwhere(mask.transpose(1, 2, 0)).tolist(),
            )
            need(
                fp(item) == mid and fp(dict(item, miss_id=mid)) == fp(record),
                "C14 manifest drift",
            )
            reconstruction.restore_mask(cases.clip(x), item, record, key["purpose"])
            ident = spec.observable(masked(x, mask))
            need(spec.observable(samples[ident]) == ident, "Invalid C14 observation")
            seen.add(mid)
            checks.append(
                dict(
                    sample=ident, source_id=sid, miss_id=mid, draw=draw, condition="C14"
                )
            )
        expected[w] = checks
    need(
        fp(extra["windows"]) == fp(expected) and extra["records"].keys() == seen,
        "C14 source mismatch",
    )
