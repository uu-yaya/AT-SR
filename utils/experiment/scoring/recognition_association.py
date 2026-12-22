"""§4.4.4 逐片段关联与图 20 母集。只读验封记录，无选例或预测。"""

from math import fsum, isfinite
import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import build_features

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from .. import recognition_contract as rc
from ..inputs.paired_checks import equal
from . import recognition_comparison as cmp, recognition_ablation, rmfm, rmfm_bias
from .recognition_ablation import changed
from .recognition_states import count, fraction
from .rmfm_counts import packed, LABELS
from .sor_quality import EPS


def bias(available, clean, raw, post):
    need(
        available.shape == rmfm.SHAPE and available.dtype == bool, "Invalid eligibility"
    )
    valid = available.copy()
    for x in clean, raw, post:
        need(
            x.shape == (*rmfm.SHAPE, 1) and x.dtype == np.float64,
            "Expected float64 components",
        )
        valid &= np.isfinite(x[..., 0])
    groups = {}
    for i, name in enumerate(LABELS):
        stream, g = divmod(i, 2)
        k = (stream, slice(2 * g, 2 * g + 2))
        use = valid[k]
        ref = clean[..., 0][k][use]
        errors = [fsum(np.abs(x[..., 0][k][use] - ref)) for x in (raw, post)]
        groups[name] = dict(
            unit="rad" if name == "B_angle" else "px",
            **rmfm_bias.measures(int(use.sum()), *errors),
        )
    return dict(eligible_bits=packed(valid), groups=groups)


def offset_errors(original, raw, full, scales, points):
    available = cmp.decisions(full)
    rows = []
    local = []
    before = []
    after = []
    for i, (slot, joint, t) in enumerate(points):
        k = (t, slot, joint)
        ref, x, y = original["xy"][k], raw["xy"][k], full["fill_coordinates"][k]
        s = float(scales[slot])
        valid = isfinite(s) and s > 0
        displacement = float(np.linalg.norm(y - x))
        source = cmp.status(full, available, k)
        gain = None
        if valid:
            before.append(float(np.linalg.norm(x - ref) / s))
            after.append(float(np.linalg.norm(y - ref) / s))
            gain = before[-1] - after[-1]
            need(isfinite(gain), "Nonfinite offset error")
            if source == "accepted" and displacement > rmfm.TOL and gain > EPS:
                local.append(i)
        rows.append(
            dict(
                point=[slot, joint, t],
                frame=int(original["frames"][t]),
                reference=ref.tolist(),
                xin=x.tolist(),
                xrep=y.tolist(),
                status=source,
                scale=s if valid else None,
                displacement_px=displacement,
                before=before[-1] if valid else None,
                after=after[-1] if valid else None,
                gain=gain,
            )
        )
    n = len(before)
    # 同点相减再求均值，避免两个舍入后的均值相等而漏掉微小负差。
    delta = fsum(a - b for a, b in zip(after, before, strict=True)) / n if n else None
    return dict(
        total=len(rows),
        count=n,
        invalid_scale=len(rows) - n,
        points=rows,
        local_indices=local,
        before=fsum(before) / n if n else None,
        after=fsum(after) / n if n else None,
        delta=delta,
        reason=None if n else "no evaluable offset",
    )


def mask(shape, positions):
    out = np.zeros(shape, bool)
    for p, j, t in positions:
        need(
            all(
                type(v) is int and 0 <= v < limit
                for v, limit in zip((t, p, j), shape, strict=True)
            )
            and not out[t, p, j],
            "Invalid point",
        )
        out[t, p, j] = True
    return out


def coordinates(original, raw, full, scales, points, missing):
    obs = original["observed"]
    off, miss = (mask(obs.shape, positions) for positions in (points, missing))
    need(
        not ((off & miss) | ((off | miss) & ~obs)).any()
        and np.array_equal(raw["observed"], obs & ~miss),
        "Mismatched original and sparse observations",
    )
    fixed = full["fill_write"]
    need(not (fixed & raw["observed"]).any(), "Overlapping fill")
    dist = np.linalg.norm(full["fill_coordinates"] - raw["xy"], axis=-1)
    need(np.isfinite(dist[raw["observed"]]).all(), "Nonfinite changed position")
    modified = raw["observed"] & (dist > rmfm.TOL)
    untouched = obs & ~(miss | off)
    changed_unperturbed = modified & untouched
    filled = miss & fixed
    usable = filled & (np.isfinite(scales) & (scales > 0))[None, :, None]
    errors = (
        np.linalg.norm(
            full["fill_coordinates"][usable] - original["xy"][usable], axis=1
        )
        / scales[np.nonzero(usable)[1]]
    )
    need(np.isfinite(errors).all(), "Nonfinite recovered missing error")
    n = int(filled.sum())
    return dict(
        nme_off=offset_errors(original, raw, full, scales, points),
        gfr=fraction(n, len(missing)),
        nme_miss=dict(
            count=len(errors),
            mean=fsum(errors) / len(errors) if len(errors) else None,
            unfilled=len(missing) - n,
            invalid_scale=n - len(errors),
            evaluated=np.argwhere(usable).tolist(),
            errors=errors.tolist(),
            reason=None if len(errors) else "no evaluable filled point",
        ),
        umr=fraction(int(changed_unperturbed.sum()), int(untouched.sum())),
        modified_indices=np.argwhere(changed_unperturbed).tolist(),
        modified_distances_px=dist[changed_unperturbed].tolist(),
        modified=int(modified.sum()),
        filled=int(fixed.sum()),
        native_filled=int((fixed & ~miss).sum()),
        local=bool(modified.any() or fixed.any()),
    )


def template(original, raw, full, window, records, replayed):
    truth = dict(reference=original["xy"], reference_observed=original["observed"])
    obs = rmfm_bias.observed(truth)
    scales, _ = torso_scales(original["xy"], obs, COCO)
    points = [
        r["point"] for r in records["direction_id"][window["direction_id"]]["points"]
    ]
    missing = records["miss_id"][window["miss_id"]]["added"]
    coord = coordinates(original, raw, full, scales, points, missing)
    ball = raw["ball"][10:30]
    clean = rmfm_bias.reference(truth, ball)
    received = build_features(
        np.where(raw["observed"][..., None], raw["xy"], 0.0), ball
    )
    equal("Unrepaired received", raw["features"], received.astype(np.float32))
    eligible = rmfm.available(obs, original["occupied"], ball)
    diff = changed(raw["features"], full["features"])
    tiny = recognition_ablation.review(raw, full, replayed)
    detail = None
    if tiny:
        delta = full["features"].astype(float) - raw["features"]
        detail = dict(
            receipt=replayed.receipt,
            model=replayed.model,
            ticket=replayed.ticket,
            index=np.argwhere(delta != 0).tolist(),
            difference=delta[delta != 0].tolist(),
        )
    return dict(
        **coord,
        source_frames=original["frames"].tolist(),
        persons=original["persons"].tolist(),
        miss_id=window["miss_id"],
        direction_id=window["direction_id"],
        off_id=window["off_id"],
        bias=bias(eligible, clean, received, full["post"]),
        input=bool(diff.any()),
        changed_bits=packed(diff[..., 0]),
        changed_count=int(diff.sum()),
        replayed_flip=tiny,
        sub_tolerance=detail,
    )


def population(codes, deltas):
    need(
        len(codes) == len(deltas)
        and all(len(v) == 3 and set(v) <= {"0", "1"} for v in codes)
        and all(x is None or isfinite(x) for x in deltas),
        "Invalid paired clip record",
    )
    result = {}
    for name, states in (
        ("corrected", ("101", "001")),
        ("still_wrong", ("100", "000")),
    ):
        members = [i for i, v in enumerate(codes) if v in states]
        usable = [i for i in members if deltas[i] is not None]
        selected = [i for i in usable if deltas[i] < 0]
        result[name] = dict(
            states=states,
            total=len(members),
            evaluable=len(usable),
            lower=len(selected),
            indices=members,
            evaluable_indices=usable,
            selected_indices=selected,
        )
    return result


def evaluate(doc, data, plan, d, labels, samples, replayed):
    result, values, predictions = cmp.materialize(doc, data, plan, labels)
    for rows in result["records"].values():
        for row in rows:
            row["scores"] = doc["cases"][row["case"]]["scores"]
    base = d["base"]
    originals = [samples[w["sample"]] for w in base["windows"]["C0"]]
    clean = rc.name(rc.CLEAN, "C0", None)
    assignment = result["assignment"]
    rounds = []
    for condition in ("C5", "C6"):
        for draw in rc.config()["draws"]:
            a, b = [rc.name(m, condition, draw) for m in (rc.RAW, rc.FULL)]
            windows = base["windows"][f"{condition}/{draw}"]
            rows = [
                template(original, x, y, w, base["records"], replayed)
                for original, x, y, w in zip(
                    originals, values[a], values[b], windows, strict=True
                )
            ]
            states = count(predictions[clean], predictions[a], predictions[b], labels)
            codes = states["codes"]
            deltas = [rows[i]["nme_off"]["delta"] for i in assignment]
            scope = recognition_ablation.locations(
                "association", rows, assignment, predictions[a], predictions[b], labels
            )
            need(
                all(scope["counts"][k] == states[k] for k in ("pf", "nf")),
                "Flip indices mismatch",
            )
            rounds.append(
                dict(
                    condition=condition,
                    draw=draw,
                    states=[clean, a, b],
                    codes=codes,
                    delta_nme_off=deltas,
                    figure20=population(codes, deltas),
                    **scope,
                )
            )
    return dict(
        **result,
        association=rounds,
        figure20_rule=dict(
            clip="evaluated and mean(Xrep error - Xin error) < 0",
            point="accepted and displacement_px > epsilon_px and gain > epsilon_error",
            epsilon_px=rmfm.TOL,
            epsilon_error=EPS,
            point_order=["slot", "joint", "window_frame"],
            final_selection="P7",
        ),
    )


def score(
    source,
    *,
    seal_sha256,
    grant_sha256,
    binding,
    out,
    replay_receipt=None,
    replay_sha256=None,
):
    scopes = {c: rc.expand(["59a/" + c]) for c in ("C5", "C6")}
    doc, data = cmp.verify(source, seal_sha256, grant_sha256, scopes=scopes, out=out)
    replayed = cmp.replay(source, doc, replay_receipt, replay_sha256, grant_sha256)
    selection = {k: v for subset in scopes.values() for k, v in subset.items()}
    plan, d, labels, proof, samples = cmp.join(doc, data, binding, selection)
    result = evaluate(doc, data, plan, d, labels, samples, replayed)
    return cmp.publish(
        out,
        seal_sha256,
        grant_sha256,
        proof,
        plan,
        labels,
        result,
        replay_sha256,
        extra=("recognition_association", "sor_quality"),
    )
