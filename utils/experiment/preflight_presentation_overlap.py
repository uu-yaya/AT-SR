"""F12。对照同批 F07、F10 和 F11 的已验实算窗口，全部核对成功后才选例。"""

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from . import preflight_feature_numpy as fv, preflight_feature_score as scores
from . import preflight_scoring_cases as cases
from .inputs.manifests import content
from .pad_contract import arrays_id
from .preflight import digest
from .preflight_pad import _pin
from .preflight_recognition_stub import tensor_id
from .preflight_scoring_tables import FULL, RAW, name

PRIORITY = ("J_relative", "V_1", "M_1")


def _same(a, b, where):
    need(a.dtype == b.dtype and np.array_equal(a, b), f"F12 mismatch {where}")


def _case(doc, key, i, member, token):
    piece = doc["pieces"][key]
    x = piece["cases"][i]
    need(
        name(piece["method"], piece["condition"], piece["draw"]) == key
        and len(piece["cases"]) == doc["sample_size"]
        and x["member"] == doc["members"][i] == member
        and x["token"] == token
        and x["built"].dtype == np.float64
        and np.isfinite(x["built"]).all()
        and tensor_id(x["features"]) == piece["inputs"][i],
        "Wrong F10 case or received tensor",
    )
    _same(x["features"], x["built"].astype(np.float32), "network precision")
    return x


def _common(case, r, method, frame):
    for k in ("source_frames", "persons", "ball", "occupied"):
        _same(case[k], r[k], k)
    need(case["upstream_sha256"] == r["upstream_sha256"], "Different source window")
    for k in ("raw", "observed"):
        need(np.array_equal(case[k], frame[k]), "Wrong F05 observation")
    if method not in r["features"]:
        _same(case["coordinates"], case["raw"], "unrepaired coordinates")
        _same(case["post_valid"], case["observed"], "unrepaired validity")
        remaining = case["occupied"][None, :, None] & ~case["observed"]
        _same(case["M_remain"], remaining, "unrepaired remaining")
        return
    _same(case["features"], r["features"][method], method)
    recovery = r["A" if method == "w/o OFMR" else "B"]
    for k in ("xoff", "accepted"):
        _same(case[k], r[k], k)
    for k in (
        "idx",
        "write",
        "coordinates",
        "post_valid",
        "M_remain",
        "weights",
        "endpoints",
    ):
        _same(case[k], recovery[k], k)
    if method != "w/o OFMR":
        _same(
            case["built"], r["pre" if method == "w/o RMFM" else "post"], "construction"
        )


def _d11(report, r, truth):
    scales, _ = torso_scales(truth["reference"], truth["reference_observed"], COCO)
    expected = scores._fill(r, truth, scales)
    need(digest(report["points"]) == digest(expected), "Changed D11 point or weight")
    return expected


def _figure18(points, full, control, truth, detail):
    figure = cases._endpoints(control, full, truth)
    need(
        digest(detail["figure18a"]) == digest(figure),
        "Mismatched figure 18 endpoint or gap",
    )
    artificial = [x for x in figure["missing"] if not x["native"]]
    for p, m in zip(points, artificial, strict=True):
        need(
            m["point"] == [p["t"], p["slot_index"], p["joint"]]
            and m["frames"] == p["endpoints"]
            and m["weights"] == p["weights"]
            and all(
                m[k] == p[k] for k in ("index", "slot", "frame", "written", "changed")
            )
            and (m["written"] and bool(m["modified"])) == p["modified"]
            and (not p["written"] or (p["A"] == m["A"] and p["B"] == m["B"])),
            "Different D11/18 artificial position",
        )
    cancelled = []
    for m in figure["missing"]:
        if not m["written"]:
            continue
        _, s, j = m["point"]
        movement = np.zeros(2)
        for w, f in zip(m["weights"], m["frames"], strict=True):
            if f >= 0:
                loc = f, s, j
                movement += w * (full["xoff"][loc] - full["raw"][loc])
        need(
            np.allclose(movement, np.asarray(m["B"]) - m["A"], rtol=1e-12, atol=1e-10),
            "Wrong endpoint contributions",
        )
        if len(m["modified"]) == 2 and not m["changed"]:
            cancelled.append(m["index"])
    return dict(
        artificial=len(points),
        evaluable=sum(p["delta"] is not None for p in points),
        explicit=len(figure["missing"]),
        native=len(figure["missing"]) - len(points),
        **figure["counts"],
        cancelled=cancelled,
        positions_sha256=digest(figure),
    )


def _availability(clean):
    ball = clean["ball"][10:30]
    occupied = clean["occupied"]
    seen = (
        clean["observed"]
        & np.isfinite(clean["raw"]).all(-1)
        & (clean["raw"] != 0).any(-1)
    )
    invalid = ~np.isfinite(ball).all(1) | ~(ball != 0).any(1)
    return fv.defined(occupied) & ~fv.dependencies(~seen, occupied, invalid)


def _d14(report, clean, r, truth):
    occupied = r["occupied"]
    remain = r["B"]["M_remain"]
    art = remain & truth["missing"]
    valid = fv.dependencies(art, occupied) & _availability(clean)
    dep = fv.dependencies(remain, occupied)
    pre, post, ref = [x[..., 0][valid] for x in (r["pre"], r["post"], clean["built"])]
    # 以 F10 原始、关闭和开启三态独立定位所有标量，包含数值未变的项。
    expected = dict(
        indices=np.argwhere(valid).tolist(),
        reference=ref.tolist(),
        pre=pre.tolist(),
        post=post.tolist(),
        reference_id=arrays_id({"clean": clean["built"]}),
        artificial_remaining=np.argwhere(art).tolist(),
        count=len(ref),
        unchanged=int((np.abs(pre - post) <= 1e-6).sum()),
    )
    changed = np.abs(r["pre"][..., 0] - r["post"][..., 0]) > 1e-6
    need(
        digest(expected) == digest(report["bias"])
        and np.argwhere(dep).tolist() == report["dependent"]
        and digest(report["groups"])
        == digest(scores._groups(dep, fv.defined(occupied), changed, expected))
        and digest(report["precision"])
        == digest(scores.precision(r["pre"], r["post"])),
        "Wrong D14 index, reference, value or precision",
    )
    return valid, dict(
        dependent=int(dep.sum()),
        changed=int(changed.sum()),
        eligible=len(ref),
        unchanged=expected["unchanged"],
        components_sha256=digest(expected),
        group_counts={k: g["eligible"] for k, g in report["groups"].items()},
    )


def boundary_candidates(missing, observed, valid, persons):
    """C2 按原槽位、关节、起帧排序。两侧的 V、M 横向一步差分均须可评价。"""
    candidates = []
    excluded = []
    for s, j in np.argwhere(missing.any(0)).tolist():
        edges = np.diff(np.pad(missing[:, s, j].astype(int), 1))
        for a, b in zip(
            np.flatnonzero(edges == 1).tolist(),
            np.flatnonzero(edges == -1).tolist(),
            strict=True,
        ):
            point = [int(persons[s]), j, a]
            if b - a != 5:
                why = "length"
            elif not 1 <= a <= 13:
                why = "boundary_outside_0_17"
            elif not (observed[a - 1, s, j] and observed[b, s, j]):
                why = "unobserved_neighbor"
            elif not all(
                valid[k, 0, t, 18 * s + j] for k in (1, 3) for t in (a - 1, b - 1)
            ):
                why = "undefined_boundary"
            else:
                candidates.append(point)
                continue
            excluded.append(dict(point=point, length=b - a, reason=why))
    return sorted(candidates), excluded


def _check_reference(raw, mask=None):
    # 对参照仅核构建值。C2 同时核对屏蔽位置和实际入网值，不调用特征生成入口。
    result = dict(occupied=raw["occupied"], ball=raw["ball"], pre=raw["built"])
    state = (
        raw if mask is not None else dict(raw, M_remain=np.zeros_like(raw["observed"]))
    )
    after = raw if mask is None else mask
    result.update(B=state, post=after["built"], features={FULL: after["features"]})
    fv.check_input(result, "B")


def _boundary(clean, raw, mask, full, missing):
    _check_reference(raw, mask)
    values = dict(clean=clean, raw=raw, mask=mask, full=full)
    valid = _availability(clean)
    hit = fv.dependencies(missing, raw["occupied"]) & valid
    slots = clean["persons"].tolist()
    candidates, excluded = boundary_candidates(missing, raw["observed"], valid, slots)
    seen = clean["observed"]
    available = seen[:-1] & seen[1:]
    evidence = dict(
        candidates=candidates,
        excluded=excluded,
        pair_count=int(available.sum()),
        comparable={
            label: dict(available=int(valid[k, 0].sum()), hit=int(hit[k, 0].sum()))
            for label, k in (("V_1", 1), ("M_1", 3))
        },
    )
    if not candidates:
        return evidence, None
    slot, j, start = candidates[0]
    s = slots.index(slot)
    lengths = {}
    for key in ("clean", "raw", "full"):
        x = values[key]
        trajectory = np.where(
            x["post_valid"][:, s, j, None], x["coordinates"][:, s, j], 0.0
        )
        lengths[key] = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)
    pairs = []
    for t in range(19):
        motion = {}
        for label, k in (("V_1", 1), ("M_1", 3)):
            loc = k, 0, t, 18 * s + j
            if not valid[loc]:
                motion[label] = None
                continue
            x = {key: float(v["built"][(*loc, 0)]) for key, v in values.items()}
            motion[label] = dict(
                index=list(loc),
                hit=bool(hit[loc]),
                values=x,
                errors={
                    key: abs(z - x["clean"]) for key, z in x.items() if key != "clean"
                },
            )
        distance = (
            {k: float(v[t]) for k, v in lengths.items()} if available[t, s, j] else None
        )
        pairs.append(
            dict(start=t, mid=t + 0.5, displacement_px=distance, motion=motion)
        )
    frames = [start - 1, start, start + 2, start + 4, start + 5]
    return evidence, dict(
        point=candidates[0],
        slot_index=s,
        frames=frames,
        source_frames=clean["source_frames"][frames].tolist(),
        boundaries=[start - 1, start + 4],
        mask=missing[:, s, j].astype(int).tolist(),
        pairs=pairs,
    )


def _component(idx, clean, full, missing, graph):
    k, c, t, node = idx
    frames = [t, t + 1 + c // 2] if k in (1, 3) else [t]
    nodes = [node]
    if k in (2, 3):
        nodes.append(graph["connect_joint"][node])
    elif k == 0 and c >= 2:
        nodes.append(graph["center"][node])
    human = []
    ball = []
    for f in frames:
        frame = int(clean["source_frames"][f])
        for n in dict.fromkeys(nodes):
            s, j = divmod(n, 18)
            if j == 17:
                ball.append(dict(t=f, frame=frame, xy=clean["ball"][10 + f].tolist()))
                continue
            pos = f, s, j
            xy = full["coordinates"][pos].tolist()
            human.append(
                dict(
                    t=f,
                    frame=frame,
                    slot=int(clean["persons"][s]),
                    slot_index=s,
                    joint=j,
                    artificial=bool(missing[pos]),
                    remaining=bool(full["M_remain"][pos]),
                    reference=clean["raw"][pos].tolist(),
                    xrep=xy,
                    model=xy if full["post_valid"][pos] else [0.0, 0.0],
                )
            )
    ref, pre, post = [
        float(x[(*idx, 0)]) for x in (clean["built"], full["pre"], full["post"])
    ]
    return dict(
        index=list(idx),
        label=fv.LABELS[2 * k + c // 2],
        stream="JVBM"[k],
        channel=c,
        node=node,
        slot=int(clean["persons"][node // 18]),
        kind="ball" if ball else "joint",
        axis="xy"[c % 2],
        unit="rad" if k == 2 and c >= 2 else "px",
        window_frames=frames,
        source_frames=clean["source_frames"][frames].tolist(),
        human=human,
        ball=ball,
        clean=ref,
        pre=pre,
        post=post,
        ae_pre=abs(pre - ref),
        ae_post=abs(post - ref),
        changed=abs(pre - post) > 1e-6,
        masked=True,
    )


def _residual(clean, full, art, valid):
    ordered = sorted(
        (int(clean["persons"][s]), j, t, s) for t, s, j in np.argwhere(art).tolist()
    )
    graph = fv.layout()
    excluded = []
    for slot, j, t, s in ordered:
        one = np.zeros_like(art)
        one[t, s, j] = True
        use = valid & fv.dependencies(one, clean["occupied"])
        indices = []
        for label in dict.fromkeys((*PRIORITY, *fv.LABELS)):
            k, g = divmod(fv.LABELS.index(label), 2)
            found = np.argwhere(use[k, 2 * g : 2 * g + 2].transpose(2, 1, 0))
            if len(found):
                node, start, c = found[0].tolist()
                indices.append((k, c + 2 * g, start, node))
            if len(indices) == 3:
                break
        if not indices:
            excluded.append([slot, j, t])
            continue
        components = [_component(i, clean, full, art, graph) for i in indices]
        need(
            all(
                any(
                    (p["t"], p["slot_index"], p["joint"]) == (t, s, j)
                    for p in v["human"]
                )
                for v in components
            ),
            "Selected component misses residual",
        )
        return (
            dict(
                point=[slot, j, t],
                slot_index=s,
                frame=int(clean["source_frames"][t]),
                reference=clean["raw"][t, s, j].tolist(),
                xrep=full["coordinates"][t, s, j].tolist(),
                components=components,
            ),
            excluded,
        )
    need(not valid.any(), "Missing eligible residual")
    return None, excluded


def _rounds(report, n):
    rows = {}
    expected = {
        (c, d): ("RMFM" if c == "C14" else "OFMR")
        for c in ("C5", "C6", "C14")
        for d in (1, 2, 3)
    }
    for row in report["table62"]:
        module, c = row["module"], row["condition"]
        if module not in ("RMFM", "OFMR"):
            continue
        for rnd in row["rounds"]:
            d = rnd["draw"]
            need(
                (c, d) not in rows
                and expected.get((c, d)) == module
                and len(rnd["cases"]) == n
                and rnd["a"] == name("w/o " + module, c, d)
                and rnd["b"] == name(FULL, c, d),
                "Wrong ablation or scope",
            )
            rows[c, d] = rnd
    need(rows.keys() == expected.keys(), "Missing ablation round")
    return rows


def _detail(detail, module, i, control, full):
    changes = cases._difference(control, full)
    need(
        detail["index"] == i
        and detail["token"] == full["token"]
        and detail["member"] == full["member"]
        and detail["components"] == int(changes.sum())
        and detail["changed_bits"] == cases._bits(changes)
        and detail["positions"] == cases._positions(module, control, full),
        "Different ablation position or received component",
    )


def _counts18(links):
    return {
        k: sum(r[k] for r in links)
        for k in (
            "artificial",
            "evaluable",
            "explicit",
            "native",
            "modified_endpoints",
            "used",
            "changed",
        )
    }


def _rounds18(links, rnds, report11):
    rows = []
    for c in ("C5", "C6"):
        for d in (1, 2, 3):
            row = rnds[c, d]
            clips = [r for r in links if r["condition"] == c and r["draw"] == d]
            local = [r["index"] for r in clips if r["changed"]]
            inputs = [r["index"] for r in clips if r["input_changed"]]
            ids = row["indices"]
            n = len(report11["members"])
            need(
                local == ids["local"]
                and inputs == ids["input"]
                and row["n"] == n
                and all(
                    row["denominators"][k] == len(clips) for k in ("local", "input")
                )
                and all(
                    row["denominators"][k] == n for k in ("prediction", "pf", "nf")
                ),
                "Wrong 18(a) population",
            )
            rows.append(
                dict(
                    condition=c,
                    draw=d,
                    **_counts18(clips),
                    local_clips=len(local),
                    input_clips=len(inputs),
                    materialized=len(clips),
                    predictions=n,
                    prediction_changes=row["changed"],
                    pf=row["pf"],
                    nf=row["nf"],
                )
            )
    return rows


def _identity(row, r, m):
    need(
        all(
            row[k] == m[k]
            for k in (
                "condition",
                "draw",
                "token",
                "source_id",
                "video",
                "anchor",
                "miss_id",
            )
        )
        and r["persons"].tolist() == m["persons"]
        and r["source_frames"].tolist() == m["source_frames"]
        and m["inputs"] == {k: content(v) for k, v in r["features"].items()}
        and m["methods"]
        == {k: arrays_id(r[k]) for k in ("A", "B") if r[k] is not None},
        "Wrong F07 member, slot, frame, recovery or received features",
    )


def _finish(rows, reason):
    rows = sorted(rows, key=lambda q: (q[0]["draw"], q[0]["video"], q[0]["anchor"]))
    members = [r for r, _ in rows]
    selected = None
    candidates = []
    for r, sample in rows:
        if sample is None:
            continue
        key = {
            k: r[k]
            for k in (
                "token",
                "member",
                "video",
                "anchor",
                "condition",
                "draw",
                "index",
            )
        }
        candidates.append(dict(key, point=sample["point"]))
        if selected is None:
            selected = dict(key, **sample)
    return dict(
        members=members,
        candidates=candidates,
        selected=selected,
        reason=None if selected else reason,
        summary=dict(
            total=len(rows),
            eligible=len(candidates),
            excluded=len(rows) - len(candidates),
            by_draw=[
                dict(
                    draw=d,
                    total=sum(r["draw"] == d for r in members),
                    eligible=sum(r["draw"] == d for r in candidates),
                )
                for d in (1, 2, 3)
            ],
        ),
    )


def crosscheck(features, report7, recognition, report11, private):
    """只核对已验封的合成实算窗口，拒绝用空例掩盖缺件和损坏。"""
    try:
        return _crosscheck(features, report7, recognition, report11, private)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete F12 overlap material") from exc


def _crosscheck(features, report7, recognition, report11, private):
    """消费已验封的 F07、F10、F11 和同批 F03。仅比较实算窗，不重算预测。"""
    n = features["sample_size"]
    need(
        report11["scope"] == "all"
        and report11["recognition_pin"] == recognition["seal_sha256"]
        and report7["seal"] == _pin(features) == recognition["feature_pin"]
        and features["manifest_pin"] == recognition["manifest_pin"]
        and n == recognition["sample_size"]
        and all(
            report11[k] == recognition[k]
            for k in (
                "members",
                "sample_size",
                "manifest_pin",
                "feature_pin",
                "identity_pin",
            )
        ),
        "Different F07/F10/F11 scope or source",
    )
    rnds = _rounds(report11, n)
    refs, links, boundaries, residuals = {}, [], [], []
    groups = features["plan"]["groups"]
    need(
        len(groups) == len(report7["rounds"]) == 19
        and len(report7["members"]) == 19 * n,
        "Incomplete F07 population",
    )
    for g, meta in enumerate(groups):
        records = report7["members"][g * n : (g + 1) * n]
        need(
            digest(scores._round(meta, records)) == digest(report7["rounds"][g]),
            "Inconsistent F07 round totals",
        )
    for j, (entry, m) in enumerate(
        zip(scores._bind(features, private), report7["members"], strict=True)
    ):
        meta, row, item, truth, _, _ = entry
        c, d = meta["condition"], meta["draw"]
        if c not in ("C0", "C2", "C5", "C6", "C14"):
            continue
        i = j % n
        member, token = row["source_id"], row["token"]
        r = item["result"]
        _identity(row, r, m)
        base = dict(
            condition=c,
            draw=d,
            index=i,
            member=member,
            token=token,
            video=row["video"],
            anchor=row["anchor"],
        )

        def case(method):
            x = _case(recognition, name(method, c, d), i, member, token)
            _common(x, r, method, item["trace"])
            return x

        if c == "C0":
            refs[i] = case("Clean-Ref")
            _check_reference(refs[i])
            continue
        clean = refs[i]
        full = case(FULL)
        for key in ("source_frames", "persons", "ball", "occupied"):
            _same(clean[key], full[key], key)
        need(
            np.array_equal(clean["raw"], truth["reference"])
            and np.array_equal(clean["observed"], truth["reference_observed"]),
            "Wrong reference case",
        )
        if c in ("C2", "C6", "C14"):
            valid, base["d14"] = _d14(m, clean, r, truth)
        if c == "C2":
            evidence, sample = _boundary(
                clean, case(RAW), case("Mask-Only"), full, truth["missing"]
            )
            boundaries.append((dict(base, **evidence), sample))
            continue
        module = "RMFM" if c == "C14" else "OFMR"
        control = case("w/o " + module)
        detail = rnds[c, d]["cases"][i]
        _detail(detail, module, i, control, full)
        if c == "C14":
            for x in (control, full):
                for k in ("pre", "post"):
                    _same(x[k], r[k], k)
            art = truth["missing"] & full["M_remain"]
            _same(art, truth["missing"], "whole-window missing")
            sample, excluded = _residual(clean, full, art, valid)
            residuals.append(
                (
                    dict(base, artificial_remaining=int(art.sum()), excluded=excluded),
                    sample,
                )
            )
        else:
            _check_reference(case(RAW))
            base["input_changed"] = bool(detail["components"])
            points = _d11(m, r, truth)
            links.append(dict(base, **_figure18(points, full, control, truth, detail)))
    need(
        len(links) == 6 * n and len(boundaries) == len(residuals) == 3 * n,
        "Missing overlap",
    )
    for c, records in (
        ("C2", [r for r, _ in boundaries]),
        ("C14", [r for r, _ in residuals]),
        ("C6", [r for r in links if r["condition"] == "C6"]),
    ):
        count = sum(r["d14"]["eligible"] for r in records)
        if c in report7["D14"]:
            need(
                all(
                    report7["D14"][c][k]["count"]
                    == sum(r["d14"]["group_counts"][k] for r in records)
                    for k in fv.LABELS
                ),
                "Wrong D14 denominator",
            )
        else:
            need(
                not count and report7["D14_notes"][c] == "no_evaluable_component",
                "Missing D14",
            )
    return {
        "18": dict(
            members=links,
            rounds=_rounds18(links, rnds, report11),
            summary=dict(total=len(links), **_counts18(links)),
        ),
        "19a": _finish(boundaries, "no_double_boundary"),
        "19b": _finish(residuals, "no_evaluable_component"),
    }
