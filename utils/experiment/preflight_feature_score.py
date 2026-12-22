"""F07。只读核对同一批 F03 成员，按片段保留位置，按轮汇总各自的分子和分母。"""

from collections import defaultdict
from math import fsum

import numpy as np

from utils.io import need, sha
from utils.readers.anatomy import COCO, torso_scales
from . import preflight_feature_numpy as fv, preflight_pairs as pairs
from .inputs.manifests import content
from .pad_contract import arrays_id
from .preflight import digest
from .scoring import pad_endpoints
from .scoring.sor_offsets import direction, stats


def _bind(seal, private):
    need(
        type(private) is dict
        and set(private) == {"manifest", "observable", "evaluation"},
        "Expected F03 material",
    )
    manifest = private["manifest"]
    n = seal["sample_size"]
    request = pairs.pair_request("test", sample_size=n)
    need(
        digest(manifest) == seal["manifest_pin"] and request == manifest["request"],
        "Wrong manifest or batch",
    )
    versions = request["versions"]
    data = defaultdict(list)
    for row, obs, truth, key in zip(
        manifest["rows"],
        private["observable"],
        private["evaluation"],
        versions * n,
        strict=True,
    ):
        need(
            [row["condition"], row["draw"]] == key
            and pairs._array_id(obs) == row["observable_id"]
            and pairs._array_id(truth) == row["truth_id"],
            "Invalid private order or member",
        )
        data[tuple(key)].append((row, obs, truth))
    c0 = data["C0", None]
    for i, item in enumerate(seal["rows"]):
        meta = seal["plan"]["groups"][i // n]
        row, obs, truth = data[meta["condition"], meta["draw"]][i % n]
        c, clean, _ = c0[i % n]
        z = item["trace"]
        r = item["result"]
        need(
            row["token"] == r["token"]
            and row["source_id"] == c["source_id"]
            and np.array_equal(clean["xy"], truth["reference"])
            and np.array_equal(clean["observed"], truth["reference_observed"])
            and np.array_equal(
                obs["observed"], truth["reference_observed"] & ~truth["missing"]
            )
            and all(
                np.array_equal(obs[k], z[k])
                for k in ("persons", "anchor", "observed", "occupied")
            )
            and np.array_equal(obs["frames"], z["source_frames"])
            and np.array_equal(obs["ball"], r["ball"])
            and np.array_equal(obs["xy"], z["raw"]),
            "Wrong feature member or reference",
        )
        yield meta, row, item, truth, clean


def _fill(r, truth, scales):
    a, b = r["A"], r["B"]
    points = []
    for i, (_, t, p, j) in enumerate(a["idx"].tolist()):
        loc = t, p, j
        if not truth["missing"][loc]:
            continue
        sides = a["endpoints"][i].tolist()
        moved = [
            f >= 0 and bool(np.linalg.norm(y - x) > 1e-6)
            for f, x, y in zip(
                sides, a["endpoint_xy"][i], b["endpoint_xy"][i], strict=True
            )
        ]
        x, y = a["coordinates"][loc], b["coordinates"][loc]
        ref = truth["reference"][loc]
        written = bool(a["written"][i])
        modified = written and any(moved)
        scale = float(scales[p]) if np.isfinite(scales[p]) and scales[p] > 0 else None
        valid = written and scale is not None
        ea = float(np.linalg.norm(x - ref) / scale) if valid else None
        eb = float(np.linalg.norm(y - ref) / scale) if valid else None
        delta = eb - ea if valid else None
        category = None
        if modified and valid:
            category = (
                "lower" if delta < -1e-6 else "higher" if delta > 1e-6 else "same"
            )
        points.append(
            dict(
                index=i,
                t=t,
                frame=int(r["source_frames"][t]),
                slot=int(r["persons"][p]),
                slot_index=p,
                joint=j,
                reference=ref.tolist(),
                endpoints=sides,
                endpoint_frames=[
                    int(r["source_frames"][f]) if f >= 0 else None for f in sides
                ],
                weights=a["weights"][i].tolist(),
                moved=moved,
                written=written,
                modified=modified,
                changed=written and bool(np.linalg.norm(y - x) > 1e-6),
                scale=scale,
                A=x.tolist() if written else None,
                B=y.tolist() if written else None,
                error_a=ea,
                error_b=eb,
                delta=delta,
                category=category,
            )
        )
    need(len(points) == int(truth["missing"].sum()), "Missing artificial point")
    return points


def _fill_totals(points):
    common = [p for p in points if p["written"]]
    local = [p for p in common if p["modified"]]
    valid = [p for p in common if p["delta"] is not None]
    use = [p for p in local if p["delta"] is not None]

    def mean(rows, k):
        return fsum(p[k] for p in rows) / len(rows) if rows else None

    return dict(
        missing=len(points),
        common=len(common),
        modified=len(local),
        changed=sum(p["changed"] for p in common),
        common_valid=len(valid),
        share=len(local) / len(common) if common else None,
        nme_a=mean(valid, "error_a"),
        nme_b=mean(valid, "error_b"),
        delta=mean(valid, "delta"),
        local_valid=len(use),
        local_delta=mean(use, "delta"),
        classes={
            k: sum(p["category"] == k for p in use) for k in ("lower", "same", "higher")
        },
    )


def _endpoints(z, r, truth, ordered, scales):
    record = pad_endpoints.trace(z, truth["missing"], ordered)
    pad_endpoints.verify_index(record, z, truth, ordered)
    points = []
    for i, refs in sorted(record["artificial_references"].items()):
        p, j, t = ordered[i]
        loc = t, p, j
        x, y = z["raw"][loc], r["xoff"][loc]
        ref = truth["reference"][loc]
        need(scales[p] >= 5 and np.isfinite(scales[p]), "Invalid offset scale")
        points.append(
            dict(
                index=i,
                slot=int(r["persons"][p]),
                joint=j,
                t=t,
                frame=int(r["source_frames"][t]),
                links=refs,
                detected=bool(z["alarm"][t - 2, p, j]),
                accepted=bool(r["accepted"][loc]),
                changed=bool(np.linalg.norm(y - x) > 1e-6),
                input_error=float(np.linalg.norm(x - ref) / scales[p]),
                output_error=float(np.linalg.norm(y - ref) / scales[p]),
            )
        )
    return points


def precision(pre, post):
    """先舍入至各态，再以双精度相减。返回两种精度下严格超过 10⁻⁶ 的索引。"""
    need(
        pre.dtype == post.dtype == np.float64 and pre.shape == post.shape == fv.SHAPE,
        "Invalid pre/post",
    )
    report = {}
    masks = []
    for dtype in (np.float64, np.float32):
        x, y = (v.astype(dtype, copy=False) for v in (pre, post))
        need(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite feature input")
        mask = np.abs(x[..., 0].astype(float) - y[..., 0].astype(float)) > 1e-6
        masks.append(mask)
        report[np.dtype(dtype).name] = dict(
            pre=content(x), post=content(y), changed=np.argwhere(mask).tolist()
        )
    wide, narrow = masks
    return dict(
        **report,
        only_float64=np.argwhere(wide & ~narrow).tolist(),
        only_float32=np.argwhere(narrow & ~wide).tolist(),
    )


def _bias(r, truth, dep):
    ball = r["ball"][10:30]
    xy = truth["reference"]
    seen = truth["reference_observed"] & np.isfinite(xy).all(-1) & (xy != 0).any(-1)
    clean = fv.reference(np.where(seen[..., None], xy, 0.0), seen, ball)
    art = r["B"]["M_remain"] & truth["missing"]
    invalid = fv.dependencies(~seen, r["occupied"], ~(ball != 0).any(1))
    use = fv.dependencies(art, r["occupied"]) & ~invalid
    need(not (use & ~dep).any(), "D14 outside D13")
    pre, post, ref = [v[..., 0][use] for v in (r["pre"], r["post"], clean)]
    return dict(
        indices=np.argwhere(use).tolist(),
        reference=ref.tolist(),
        pre=pre.tolist(),
        post=post.tolist(),
        reference_id=arrays_id({"clean": clean}),
        artificial_remaining=np.argwhere(art).tolist(),
        count=len(ref),
        unchanged=int((np.abs(pre - post) <= 1e-6).sum()),
    )


def _groups(dep, defined, changed, bias):
    index = np.asarray(bias["indices"], dtype=int).reshape(-1, 4)
    out = {}
    for k, name in enumerate(fv.LABELS):
        stream, half = divmod(k, 2)
        loc = stream, slice(2 * half, 2 * half + 2)
        use = (index[:, 0] == stream) & (index[:, 1] // 2 == half)
        sums = [
            fsum(
                np.abs(
                    np.asarray(bias[state])[use] - np.asarray(bias["reference"])[use]
                )
            )
            for state in ("pre", "post")
        ]
        out[name] = dict(
            dependent=int(dep[loc].sum()),
            defined=int(defined[loc].sum()),
            changed=int(changed[loc].sum()),
            eligible=int(use.sum()),
            sum_pre=sums[0],
            sum_post=sums[1],
        )
    return out


def _round(meta, items):
    row = dict(meta, tokens=[r["token"] for r in items], clips=len(items))
    if "3.1" in meta["experiments"]:
        row["D11"] = _fill_totals([p for r in items for p in r["points"]])
    if "endpoints" in items[0]:
        ep = [p for r in items for p in r["endpoints"]]
        row["D12"] = dict(
            n=len(ep),
            detected=sum(p["detected"] for p in ep),
            modified=sum(p["changed"] for p in ep),
            associated=sum(
                len({i for p in r["endpoints"] for i in p["links"]}) for r in items
            ),
            **{
                k: fsum(p[k] for p in ep) / len(ep) if ep else None
                for k in ("input_error", "output_error")
            },
        )
    if "3.2" in meta["experiments"]:
        row["D13a"] = {
            k: sum(r["residual"][k] for r in items) for k in items[0]["residual"]
        }
        row["D13a"]["affected"] = sum(bool(r["residual"]["remaining"]) for r in items)
        row["D13a"]["ratio"] = row["D13a"]["affected"] / len(items)
        row["groups"] = {}
        for name in fv.LABELS:
            g = row["groups"][name] = {
                k: sum(r["groups"][name][k] for r in items)
                for k in items[0]["groups"][name]
            }
            n = g["eligible"]
            g.update(
                mae_pre=g["sum_pre"] / n if n else None,
                mae_post=g["sum_post"] / n if n else None,
                undefined=None if n else "empty_denominator",
            )
            g["delta"] = g["mae_post"] - g["mae_pre"] if n else None
    return row


def evaluate(seal, pin, audits, private):
    """D11–14 的逐窗成员和分轮报告。仅在完整验封后由 score_features 调用。"""
    members = []
    for meta, row, item, truth, clean in _bind(seal, private):
        z, r = item["trace"], item["result"]
        token = row["token"]
        c = row["condition"]
        m = {
            k: row[k]
            for k in (
                "token",
                "condition",
                "draw",
                "video",
                "anchor",
                "source_id",
                "miss_id",
            )
        }
        m.update(
            source_frames=r["source_frames"].tolist(),
            persons=r["persons"].tolist(),
            inputs={k: content(v) for k, v in r["features"].items()},
            methods={k: arrays_id(r[k]) for k in ("A", "B") if r[k] is not None},
        )
        if "3.1" in meta["experiments"]:
            scales, _ = torso_scales(
                truth["reference"], truth["reference_observed"], COCO
            )
            original, _ = torso_scales(clean["xy"], clean["observed"], COCO)
            need(np.array_equal(scales, original, equal_nan=True), "Wrong D11 scale")
            m["points"] = _fill(r, truth, scales)
            if c in ("C5", "C6", "C7"):
                ordered = private["manifest"]["records"]["off_id"][row["off_id"]][
                    "points"
                ]
                m["endpoints"] = _endpoints(z, r, truth, ordered, scales)
        if "3.2" in meta["experiments"]:
            b = r["B"]
            remain = b["M_remain"]
            art = truth["missing"]
            no_ends = z["explicit_missing"].all(0)
            need(
                not no_ends.any()
                or (
                    bool(z["reject"])
                    and not z["alarm"].any()
                    and not b["write"][:, no_ends].any()
                ),
                "Expected skip for whole track",
            )
            m["residual"] = dict(
                remaining=int(remain.sum()),
                native_remaining=int((remain & ~art).sum()),
                artificial_remaining=int((remain & art).sum()),
                no_endpoints=int(no_ends.sum() * 20),
            )
            dep = audits[token]
            m["precision"] = precision(r["pre"], r["post"])
            changed = np.abs(r["pre"][..., 0] - r["post"][..., 0]) > 1e-6
            need(not (changed & ~dep).any(), "Change outside remaining dependencies")
            m["dependent"] = np.argwhere(dep).tolist()
            bias = dict(indices=[], pre=[], post=[], reference=[])
            if c != "C0":
                bias = m["bias"] = _bias(r, truth, dep)
            m["groups"] = _groups(dep, fv.defined(r["occupied"]), changed, bias)
        members.append(m)
    n = seal["sample_size"]
    rounds = [
        _round(g, members[i * n : (i + 1) * n])
        for i, g in enumerate(seal["plan"]["groups"])
    ]
    d11 = {}
    for c in ("C1", "C2", "C5", "C6", "C7"):
        rows = [r for r in rounds if r["condition"] == c]
        d11[c] = {
            k: direction(rows, lambda x: x["D11"][k])
            for k in ("nme_a", "nme_b", "delta", "local_delta")
        }
    d14 = {}
    notes = {}
    for c in ("C14", "C2", "C6"):
        rows = [r for r in rounds if r["condition"] == c]
        summary = {
            name: dict(
                count=sum(r["groups"][name]["eligible"] for r in rows),
                delta=direction(rows, lambda x: x["groups"][name]["delta"]),
                **{
                    k: stats(rows, lambda x: x["groups"][name][k])
                    for k in ("mae_pre", "mae_post")
                },
            )
            for name in fv.LABELS
        }
        if c == "C14" or any(g["count"] for g in summary.values()):
            d14[c] = summary
        else:
            notes[c] = "no_evaluable_component"
    return dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        model_input="not_run",
        seal=pin,
        version=sha(__file__),
        members=members,
        rounds=rounds,
        D11=d11,
        D14=d14,
        D14_notes=notes,
    )
