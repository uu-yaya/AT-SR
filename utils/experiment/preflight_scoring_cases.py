"""F11 实算窗。局部与特征的分母取实算件数，判对变化取全体替身分数。"""

from base64 import b64encode
from math import fsum

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from . import preflight_feature_numpy as fv, preflight_pairs as pairs
from .preflight import digest
from .preflight_pad_score import snapshot_private
from .preflight_scoring_tables import CLEAN, name


def _bind(doc, private):
    snapshot = snapshot_private(private)
    m = snapshot["manifest"]
    n = doc["sample_size"]
    req = pairs.pair_request("test", sample_size=n)
    need(
        digest(m) == doc["manifest_pin"] and m["request"] == req, "Different F03 batch"
    )
    sources = {}
    for i, (row, x, t, version) in enumerate(
        zip(
            m["rows"],
            snapshot["observable"],
            snapshot["evaluation"],
            req["versions"] * n,
            strict=True,
        )
    ):
        need(
            [row["condition"], row["draw"]] == version
            and row["source_id"] == doc["members"][i // len(req["versions"])]
            and pairs._array_id(x) == row["observable_id"]
            and pairs._array_id(t) == row["truth_id"],
            "Wrong F03 row or truth",
        )
        sources[row["token"]] = (row, x, t)
    for piece in doc["pieces"].values():
        for case in piece["cases"]:
            need(case["token"] in sources, "Missing F03 case")
            row, x, truth = sources[case["token"]]
            need(
                (row["source_id"], row["condition"], row["draw"])
                == (case["member"], piece["condition"], piece["draw"])
                and all(
                    np.array_equal(case[a], x[b])
                    for a, b in (
                        ("raw", "xy"),
                        ("observed", "observed"),
                        ("source_frames", "frames"),
                        ("persons", "persons"),
                        ("ball", "ball"),
                        ("occupied", "occupied"),
                    )
                )
                and np.array_equal(
                    x["observed"], truth["reference_observed"] & ~truth["missing"]
                ),
                "Misbound F10 case",
            )
    return sources, m["records"]


def _bits(mask):
    return b64encode(np.packbits(mask, bitorder="little").tobytes()).decode("ascii")


def _difference(a, b):
    return (
        np.abs(
            a["features"][..., 0].astype(float) - b["features"][..., 0].astype(float)
        )
        > 1e-6
    )


def _distance(x, y):
    return np.linalg.norm(x - y, axis=-1) > 1e-6


def _positions(module, a, b):
    if module == "ITRC":
        need(
            np.array_equal(a["candidate_idx"], b["candidate_idx"]),
            "ITRC targets differ",
        )
        u, v = a["available"], b["available"]
        diff = u ^ v
        both = u & v
        diff[both] = _distance(a["candidate_xy"][both], b["candidate_xy"][both])
        return a["candidate_idx"][diff, 1:].tolist()
    if module == "SCG":
        need(
            np.array_equal(a["candidate_idx"], b["candidate_idx"])
            and np.array_equal(a["candidate_xy"], b["candidate_xy"], equal_nan=True),
            "SCG candidates differ",
        )
        return np.argwhere(_distance(a["xoff"], b["xoff"])).tolist()
    if module == "OFMR":
        need(np.array_equal(a["write"], b["write"]), "Mismatched fill status")
        return np.argwhere(
            b["write"] & _distance(a["coordinates"], b["coordinates"])
        ).tolist()
    need(module == "RMFM", "Unknown ablation")
    left, right = [b[k].astype(np.float32).astype(float) for k in ("pre", "post")]
    return np.argwhere(np.abs(left - right)[..., 0] > 1e-6).tolist()


def _endpoints(a, b, truth):
    ends = {}
    points = []
    for i, (_, t, p, j) in enumerate(b["idx"].tolist()):
        links = []
        moved = []
        for f in b["endpoints"][i].tolist():
            if f < 0:
                continue
            loc = f, p, j
            changed = bool(_distance(b["raw"][loc], b["xoff"][loc]))
            e = ends.setdefault(
                loc, dict(index=len(ends), point=list(loc), modified=changed, links=[])
            )
            e["links"].append(i)
            links.append(e["index"])
            if changed:
                moved.append(e["index"])
        loc = t, p, j
        points.append(
            dict(
                index=i,
                point=list(loc),
                slot=int(b["persons"][p]),
                frame=int(b["source_frames"][t]),
                native=not bool(truth["missing"][loc]),
                endpoints=links,
                modified=moved,
                frames=b["endpoints"][i].tolist(),
                weights=b["weights"][i].tolist(),
                written=bool(b["write"][loc]),
                changed=bool(_distance(a["coordinates"][loc], b["coordinates"][loc])),
                A=a["coordinates"][loc].tolist(),
                B=b["coordinates"][loc].tolist(),
            )
        )
    return dict(
        endpoints=list(ends.values()),
        missing=points,
        counts=dict(
            modified_endpoints=sum(e["modified"] for e in ends.values()),
            used=sum(bool(p["modified"]) and p["written"] for p in points),
            changed=sum(p["changed"] for p in points),
        ),
    )


def _ablations(doc, report, sources):
    pieces = doc["pieces"]
    for row in report["table62"]:
        module = row["module"]
        for rnd in row["rounds"]:
            rows = []
            a, b = pieces[rnd["a"]], pieces[rnd["b"]]
            for i, (x, z) in enumerate(zip(a["cases"], b["cases"], strict=True)):
                positions = _positions(module, x, z)
                changes = _difference(x, z)
                detail = dict(
                    index=i,
                    member=x["member"],
                    token=x["token"],
                    positions=positions,
                    components=int(changes.sum()),
                    changed_bits=_bits(changes),
                )
                if module == "RMFM":
                    need(
                        positions == np.argwhere(changes).tolist(),
                        "C14 precision disagreement",
                    )
                if module == "OFMR":
                    detail["figure18a"] = _endpoints(x, z, sources[x["token"]][2])
                rows.append(detail)
            rnd["cases"] = rows
            ids = rnd["indices"]
            ids.update(
                local=[r["index"] for r in rows if r["positions"]],
                input=[r["index"] for r in rows if r["components"]],
            )
            rnd["counts"] = {k: len(v) for k, v in ids.items()}
            rnd["denominators"] = {
                k: len(rows) if k in ("local", "input") else rnd["n"] for k in ids
            }
            rnd["symbolic_records"] = rnd["n"] - len(rows)


def _bias(clean, raw, full, truth):
    # 全部原始依赖有效的共同分量。单列仅依赖偏移而不依赖新增缺失者，不用 M_remain 筛分母。
    seen = clean["observed"]
    occupied = clean["occupied"]
    ball = clean["ball"][10:30]
    good_ball = np.isfinite(ball).all(1) & (ball != 0).any(1)
    valid = fv.defined(occupied) & ~fv.dependencies(~seen, occupied, ~good_ball)
    ref, x, y = [v["built"][..., 0] for v in (clean, raw, full)]
    valid &= np.isfinite(ref) & np.isfinite(x) & np.isfinite(y)
    off = (
        valid
        & fv.dependencies(truth["offset"], occupied)
        & ~fv.dependencies(truth["missing"], occupied)
    )
    groups = {}
    for k, label in enumerate(fv.LABELS):
        s, h = divmod(k, 2)
        loc = s, slice(2 * h, 2 * h + 2)
        use = valid[loc]
        a, b, c = [v[loc][use] for v in (ref, x, y)]
        n = len(a)
        pre, post = fsum(np.abs(b - a)), fsum(np.abs(c - a))
        groups[label] = dict(
            count=n,
            offset_only=int(off[loc].sum()),
            unchanged=int((np.abs(c - b) <= 1e-6).sum()),
            unit="rad" if label == "B_angle" else "px",
            sum_pre=pre,
            sum_post=post,
            mae_pre=pre / n if n else None,
            mae_post=post / n if n else None,
            delta=post / n - pre / n if n else None,
        )
    return dict(
        groups=groups,
        eligible_bits=_bits(valid),
        offset_only_bits=_bits(off),
        offset_only=int(off.sum()),
        count=int(valid.sum()),
    )


def _coordinates(i, clean, full, source, records):
    row, obs, t = source
    ref, seen = t["reference"], t["reference_observed"]
    need(
        np.array_equal(ref, clean["raw"]) and np.array_equal(seen, clean["observed"]),
        "Wrong C0 reference",
    )
    scales, _ = torso_scales(ref, seen, COCO)
    available = {
        tuple(p[1:]): bool(v)
        for p, v in zip(full["candidate_idx"].tolist(), full["available"], strict=True)
    }
    x, y = obs["xy"], full["coordinates"]
    points = []
    local = []
    for p, j, f in records["off_id"][row["off_id"]]["points"]:
        loc = f, p, j
        need(t["offset"][loc], "Wrong offset index")
        status = (
            "missed"
            if not full["alarm"][loc]
            else (
                "unavailable"
                if not available[loc]
                else "accepted" if full["accepted"][loc] else "rejected"
            )
        )
        scale = float(scales[p])
        dist = float(np.linalg.norm(y[loc] - x[loc]))
        before = after = gain = None
        if np.isfinite(scale) and scale > 0:
            before, after = [
                float(np.linalg.norm(a[loc] - ref[loc]) / scale) for a in (x, y)
            ]
            gain = before - after
            if status == "accepted" and dist > 1e-6 and gain > 1e-6:
                local.append(len(points))
        points.append(
            dict(
                point=[p, j, f],
                frame=int(full["source_frames"][f]),
                status=status,
                reference=ref[loc].tolist(),
                xin=x[loc].tolist(),
                xrep=y[loc].tolist(),
                displacement_px=dist,
                scale=scale if gain is not None else None,
                before=before,
                after=after,
                gain=gain,
            )
        )
    valid = [p for p in points if p["gain"] is not None]
    n = len(valid)
    need(len(points) == int(t["offset"].sum()), "Incomplete offset evidence")
    off = dict(
        points=points,
        count=n,
        total=len(points),
        local_indices=local,
        delta=fsum(-p["gain"] for p in valid) / n if n else None,
        **{
            k: fsum(p[k] for p in valid) / n if n else None for k in ("before", "after")
        },
    )
    miss = t["missing"]
    filled = miss & full["write"]
    usable = filled & (np.isfinite(scales) & (scales > 0))[None, :, None]
    errors = (
        np.linalg.norm(y[usable] - ref[usable], axis=1) / scales[np.nonzero(usable)[1]]
    )
    untouched = seen & ~(miss | t["offset"])
    moved = _distance(x, y) & obs["observed"]
    um = moved & untouched

    def rate(a, b):
        u, v = int(a.sum()), int(b.sum())
        return dict(numerator=u, denominator=v, rate=u / v if v else None)

    return dict(
        index=i,
        member=full["member"],
        token=full["token"],
        nme_off=off,
        nme_miss=dict(
            count=len(errors),
            mean=fsum(errors) / len(errors) if len(errors) else None,
            evaluated=np.argwhere(usable).tolist(),
            errors=errors.tolist(),
        ),
        gfr=rate(filled, miss),
        umr=rate(um, untouched),
        modified_indices=np.argwhere(um).tolist(),
        local=bool(moved.any() or full["write"].any()),
        source_frames=full["source_frames"].tolist(),
        persons=full["persons"].tolist(),
        miss_id=row["miss_id"],
        off_id=row["off_id"],
        direction_id=row["direction_id"],
    )


def _subset(state, ablated, y):
    cells = [[[], []], [[], []]]
    members = []
    for i, code in enumerate(state["codes"]):
        if code in ("101", "100"):
            members.append(i)
            cells[int(ablated[i] != y[i])][int(code == "100")].append(i)
    matrix = [[len(g) for g in row] for row in cells]
    need(
        [sum(col) for col in zip(*matrix)]
        == [state["counts"][c] for c in ("101", "100")],
        "Wrong figure 18(b) states",
    )
    return dict(
        members=members, matrix=matrix, cells=cells, pf=matrix[1][0], nf=matrix[0][1]
    )


def _population(codes, rows):
    out = {}
    for k, states in (("corrected", ("101", "001")), ("still_wrong", ("100", "000"))):
        ids = [i for i, c in enumerate(codes) if c in states]
        valid = [
            i for i in ids if i < len(rows) and rows[i]["nme_off"]["delta"] is not None
        ]
        selected = [i for i in valid if rows[i]["nme_off"]["delta"] < 0]
        out[k] = dict(
            indices=ids,
            evaluable_indices=valid,
            selected_indices=selected,
            total=len(ids),
            evaluable=len(valid),
            lower=len(selected),
        )
    return out


def details(doc, private, report, y, pred):
    """将 F03 小样本与已验 F10 同件对齐，给出表 62(b)、图 18 与图 20 的可回查成员。"""
    sources, records = _bind(doc, private)
    _ablations(doc, report, sources)
    pieces = doc["pieces"]
    clean = pieces[CLEAN]["cases"]
    fig18, fig20, association = [], [], []
    for state in report["table60"]:
        c, d = state["condition"], state["draw"]
        if c not in ("C5", "C6", "C7"):
            continue
        full = pieces[state["full"]]["cases"]
        raw = pieces[state["raw"]]["cases"]
        rows = []
        for i, (a, x, b) in enumerate(zip(clean, raw, full, strict=True)):
            source = sources[b["token"]]
            item = _coordinates(i, a, b, source, records)
            if c != "C7":
                diff = _difference(x, b)
                item.update(
                    bias=_bias(a, x, b, source[2]),
                    changed_bits=_bits(diff),
                    changed_count=int(diff.sum()),
                )
            rows.append(item)
        if c == "C7":
            next(
                t
                for r in report["table59b"]
                if r["condition"] == c
                for t in r["rounds"]
                if t["draw"] == d
            )["offsets"] = rows
            continue
        meta = dict(condition=c, draw=d)
        ids = dict(
            state["indices"],
            local=[r["index"] for r in rows if r["local"]],
            input=[r["index"] for r in rows if r["changed_count"]],
        )
        association.append(
            dict(
                **meta,
                cases=rows,
                codes=state["codes"],
                indices=ids,
                states=[CLEAN, state["raw"], state["full"]],
            )
        )
        fig18.append(dict(**meta, **_subset(state, pred[name("w/o OFMR", c, d)], y)))
        fig20.append(dict(**meta, **_population(state["codes"], rows)))
    return dict(association=association, figure18b=fig18, figure20=fig20)
